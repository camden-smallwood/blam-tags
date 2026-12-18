//! The listener environment's persistent state: the background ambience
//! controller and the two reverb slots (Ares `game_sound.cpp` ambience and
//! environment updates; spec §8.1). [`crate::sound::sound_environment_definitions`]
//! says what the listener's location selects; this module turns each
//! selection into targets and moves the persistent state toward them a
//! step at a time, as the games do:
//!
//! - **Ambience** ([`AmbienceController`]): one logical loop per resolved
//!   `sound_looping` reference. A target keeps its handle across palette
//!   changes, transitions and a one-tick gap; its linear gain moves toward
//!   the target by at most `dt / interpolation time` per update; a loop
//!   that reaches zero with no target gets its stop and is forgotten, so a
//!   later target allocates a new handle (reach-ambience-reentry.md, Reach
//!   `0x1401F36C0`: 0.125 a tick at 125 ms over one second, the stop mark
//!   on tick 8; h2-camera.md: −12.02, −6.01, −2.49, 0 dB at half-second
//!   steps over the two-second default, and 0.75 → 0 then release).
//!   Primary and secondary targets naming the same loop collapse into one.
//!   Reach moves a scale and a dB level as two channels (`0x1401F36C0`,
//!   [`AmbienceLevel`]; research_w9 g0:71) and retires a loop on its
//!   amplitude.
//!   The inside-only layer is its own slot, started and stopped on a change
//!   of reference without touching the background (h2-camera.md).
//! - **Rooms** ([`RoomSlots`]): two physical slots matched to the targets
//!   by environment identity, not order; a target with no matching slot
//!   takes a slot whose gain is at most 0.001 and otherwise waits (so a
//!   slot fades to zero before it is given a new preset); an untargeted
//!   slot fades over its own interpolation time; allocation precedes the
//!   fades, so a slot reaching zero frees on the next update (Reach
//!   `0x1400CD7D0`, acoustic-dsp.md §3's `[1,2]`, `[2,1]`, `[2]`, `[2,3]`,
//!   `[2,3]` sequence; H2 `0x430e40`, h2-world.md; odst-reverb-handoff.md;
//!   m10-listener.md). Halo 2 claims as ODST does, target by target, and
//!   a target with no matching slot takes the *last* free one (`0x430E40`).
//!   Two targets with the same environment take two slots
//!   (reach-reverb-device.md: two `mountains` slots with different
//!   directional matrices). Halo 3 and ODST advance the slots in 50 ms
//!   updates (h3-guardian.md `0x1800aa580`: 1 → .75 → .5 → .25 → 0). Their
//!   slot advance (ODST `atlas_tag_test` `0x14033AF90`, Halo 3 `halo3.dll`
//!   `0x1800aa580`, the same code) also moves each claimed
//!   slot's directional image toward its target's: the arc's two angles by
//!   at most `π·dt·speed` (taken at once while the slot's weight is at most
//!   0.001), its pitch factor and fallback by at most `dt·speed`; a target
//!   with no matching slot takes the *last* free one (odst-reverb-handoff.md:
//!   city enters slot 1 while slot 0 stays silent). Halo CE has one
//!   environment block, stepped per 33 ms update by bounded per-parameter
//!   increments and copied when the mode (underwater) changes (`0x4B4A30`).
//! - **Reach's forced low-pass** ([`reach_filter_targets`], [`FilterSlew`]):
//!   the obstruction and occlusion filter pairs, forced by an environment's
//!   `lowpass settings`, blended by the secondary's distance and slewed in
//!   octaves and dB (`0x1401F49C0`, `0x1400C6260`).
//!   Halo 4 and H2AMP key the slots by Wwise aux bus and publish send rows
//!   `(bus, wet × slot gain)` in slot order (acoustic-dsp.md §4 aux
//!   preparation `0x14034D1D0`; valhalla-rooms.md; h2amp-rooms.md).
//!
//! The sound world executes the [`AmbienceEvent`]s (classic loops through
//! the looping sound controller, Halo 4 / H2AMP loops as Wwise posts) and
//! publishes the slots as [`SoundOp::SetRooms`] or [`SoundOp::SetAuxSends`].

use blam_tags::game::GameId;
use blam_tags::math::real_math::{cross, dot};

use crate::sound::sound_classes::UnderwaterPropagation;
use crate::sound::sound_commands::{ListenerState, RoomParams, RoomSlot, SoundOp};
use crate::sound::sound_environment_definitions::{CeSoundEnvironment, EnvironmentEntry, EnvironmentPlan, EnvironmentSelection, FilterPair, FilterPairs, ReverbImage, SoundArc, ambience_gain, reach_reverb_images};

/// The interpolation time when a palette stores none (Ares
/// `game_sound.cpp:5482–5494`; h2-world.md, h2amp-rooms.md: two seconds).
pub const DEFAULT_INTERPOLATION_S: f32 = 2.0;
/// A slot at or below this gain is free for another environment.
pub const SLOT_FREE_GAIN: f32 = 0.001;
/// Halo 3 / ODST's environment slot update period (h3-guardian.md).
pub const H3_SLOT_STEP_S: f32 = 0.05;
/// Halo CE's environment update period: `0x5394D0` runs the selection and
/// stepping (`0x4B4A30`) only once 33 ms (`cmp eax, 0x21`) have passed since
/// its last run, then restamps (`0x53995E`); read from the Sapien MCC
/// executable. The elapsed time is milliseconds: the performance counter
/// divided by `0x4918D0`, which returns the counter frequency / 1000.
pub const CE_ENVIRONMENT_PERIOD_S: f32 = 0.033;

/// An interpolation speed in 1/s (0: none stored) as seconds.
pub fn interpolation_seconds(speed: f32) -> f32 {
    if speed > 1e-4 && speed.is_finite() { 1.0 / speed } else { DEFAULT_INTERPOLATION_S }
}

/// A handle's linear gain as the dB a `SetGain` carries (−100 dB at and
/// below 1e-5).
pub fn gain_to_db(gain: f32) -> f32 {
    if gain > 1e-5 && gain.is_finite() { 20.0 * gain.log10() } else { -100.0 }
}

/// Move `from` toward `to` by at most `step`.
fn slew(from: f32, to: f32, step: f32) -> f32 {
    if from < to { (from + step).min(to) } else { (from - step).max(to) }
}

/// The per-update gain step for `dt` over `interpolation_s`; no
/// interpolation (0) is a jump, even in an update of no time.
fn step_of(dt: f32, interpolation_s: f32) -> f32 {
    if interpolation_s.is_nan() || interpolation_s <= 0.0 {
        f32::INFINITY
    } else if dt > 0.0 && dt.is_finite() {
        dt / interpolation_s.max(0.001)
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// Ambience

/// One background loop the listener's selection asks for.
#[derive(Debug, Clone, PartialEq)]
pub struct AmbienceTarget {
    /// The resolved `sound_looping` reference (the loop's identity).
    pub looping: String,
    /// Linear gain `0..=1` (with [`Self::level`], its scale times its
    /// level's amplitude, for display).
    pub gain: f32,
    pub interpolation_s: f32,
    /// Reach's two channels, slewed apart ([`AmbienceLevel`]); `None`: the
    /// single linear gain of the other titles.
    pub level: Option<AmbienceLevel>,
}

/// Reach's ambience entry as `0x1401F4280` hands it to the slew
/// `0x1401F36C0` (28-byte entries `{def, scale, speed, dB, …}`;
/// research_w9 g0:71): a scale and a dB level, two channels moved
/// separately at `dt · speed` (the scale linearly, the level linearly in
/// amplitude). The voice hears the level, `10^(dB/20)`; the scale is the
/// loop's sound scale, not a gain [traced: `game_looping_sound_get_source`
/// (360 `0x82FD73A0`) copies the game loop's `+8` into the sound source's
/// `scale` (`+4`) and its `+28` dB through `get_additional_gain_db` into
/// `+8`; `looping_sound_update_output_properties` (360 `0x8331DB20`) hands
/// the loop's scale to `sound_definition_map_gain_db` (`0x82D2C8A8`), which
/// interpolates the track sound's scale `gain modifier` by it, and adds the
/// dB. Here the scale reaches the voice as its scale input,
/// `SoundWorld`'s background placement, and the gain is the level].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmbienceLevel {
    pub scale: f32,
    /// dB, at most 0 (−64 is the floor).
    pub level_db: f32,
    /// Per second: `1 / interpolation time` (a time within 1e-4 of zero is
    /// two seconds), or 30 for the propagation bed.
    pub speed: f32,
}

impl AmbienceLevel {
    fn amplitude(&self) -> f32 {
        db_to_amplitude(self.level_db)
    }
}

/// `10^(dB/20)`, 0 for a non-finite or −∞ input.
fn db_to_amplitude(db: f32) -> f32 {
    let a = 10f32.powf(db / 20.0);
    if a.is_finite() { a.max(0.0) } else { 0.0 }
}

/// The amplitude below which Reach retires an unmatched ambience loop
/// (`0x1401F36C0`: `|amp| < 1e-4` sets flag 2).
pub const REACH_AMBIENCE_RETIRE: f32 = 1.0e-4;
/// Reach's propagation background bed's slew speed (`0x1401F4280` entry 1:
/// 30 per second).
pub const REACH_PROPAGATION_BED_SPEED: f32 = 30.0;

/// What the world must do for the ambience this update.
#[derive(Debug, Clone, PartialEq)]
pub enum AmbienceEvent {
    /// Start a new handle at `gain` (a background loop, or the inside layer
    /// at full gain).
    Start { id: u32, looping: String, gain: f32, inside: bool },
    /// Ramp a handle's gain to `gain` over `ramp_ms`.
    Gain { id: u32, gain: f32, ramp_ms: f32 },
    /// Stop a handle: a background loop has reached zero (its voices are
    /// silent), or the inside layer's reference changed (a normal stop).
    Stop { id: u32, inside: bool },
}

#[derive(Debug, Clone, PartialEq)]
struct AmbienceHandle {
    id: u32,
    looping: String,
    gain: f32,
    target: f32,
    interpolation_s: f32,
    /// Reach's two channels: current scale and amplitude, their targets
    /// (`None`: unmatched this update) and the stored speed.
    reach: Option<ReachChannels>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ReachChannels {
    scale: f32,
    amplitude: f32,
    target: Option<AmbienceLevel>,
    speed: f32,
}

/// See the module documentation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AmbienceController {
    handles: Vec<AmbienceHandle>,
    inside: Option<(u32, String)>,
    next: u32,
}

impl AmbienceController {
    fn allocate(&mut self) -> u32 {
        self.next = self.next.wrapping_add(1);
        self.next
    }

    /// Advance by `dt` seconds toward `targets` and the inside layer
    /// `inside`; push what the world must do.
    ///
    /// Targets carrying an [`AmbienceLevel`] (Reach) take `0x1401F36C0`'s
    /// rules: the first target of a loop wins (the builder already drops a
    /// secondary equal to its primary); a matched loop moves its scale by
    /// at most `dt·speed` and its amplitude likewise, then stores the
    /// entry's speed; a new loop starts at the full target scale and −64 dB
    /// and slews in the same update; an unmatched loop moves both toward 0
    /// at its stored speed and retires once its amplitude is under 1e-4.
    pub fn update(&mut self, targets: &[AmbienceTarget], inside: Option<&str>, dt: f32, out: &mut Vec<AmbienceEvent>) {
        // One target per loop reference: the louder wins for the classic
        // titles; Reach matches one loop per definition in entry order, so
        // its first entry wins.
        let mut merged: Vec<AmbienceTarget> = Vec::new();
        for t in targets {
            match merged.iter().position(|m| m.looping.eq_ignore_ascii_case(&t.looping)) {
                Some(i) if t.level.is_none() && merged[i].level.is_none() && t.gain > merged[i].gain => merged[i] = t.clone(),
                Some(_) => {}
                None => merged.push(t.clone()),
            }
        }
        for h in &mut self.handles {
            h.target = 0.0;
            if let Some(r) = &mut h.reach {
                r.target = None;
            }
        }
        let mut fresh = Vec::new();
        for t in merged {
            let gain = if t.gain.is_finite() { t.gain.clamp(0.0, 1.0) } else { 0.0 };
            let level = t.level.map(sanitize_level);
            match self.handles.iter().position(|h| h.looping.eq_ignore_ascii_case(&t.looping)) {
                Some(i) => {
                    let h = &mut self.handles[i];
                    h.target = gain;
                    h.interpolation_s = t.interpolation_s;
                    h.reach = match (h.reach, level) {
                        (Some(r), Some(l)) => Some(ReachChannels { target: Some(l), ..r }),
                        (None, Some(l)) => Some(ReachChannels { scale: h.gain, amplitude: 1.0, target: Some(l), speed: l.speed }),
                        (_, None) => None,
                    };
                }
                None => {
                    let id = self.allocate();
                    fresh.push(id);
                    // A new Reach loop: the full target scale at once, the
                    // level from −64 dB (`0x1401F36C0`, flag 0x400).
                    let reach = level.map(|l| ReachChannels { scale: l.scale, amplitude: crate::sound::sound_environment_definitions::AMBIENCE_FLOOR, target: Some(l), speed: l.speed });
                    self.handles.push(AmbienceHandle { id, looping: t.looping, gain: 0.0, target: gain, interpolation_s: t.interpolation_s, reach });
                }
            }
        }
        let ramp_ms = if dt > 0.0 && dt.is_finite() { dt * 1000.0 } else { 0.0 };
        let dt_step = if dt > 0.0 && dt.is_finite() { dt } else { 0.0 };
        let mut retired = Vec::new();
        for h in &mut self.handles {
            if let Some(r) = &mut h.reach {
                let (gain, retire) = r.step(dt_step);
                if fresh.contains(&h.id) {
                    h.gain = gain;
                    out.push(AmbienceEvent::Start { id: h.id, looping: h.looping.clone(), gain, inside: false });
                    continue;
                }
                if gain != h.gain {
                    h.gain = gain;
                    out.push(AmbienceEvent::Gain { id: h.id, gain, ramp_ms });
                }
                if retire {
                    out.push(AmbienceEvent::Stop { id: h.id, inside: false });
                    retired.push(h.id);
                }
                continue;
            }
            let gain = slew(h.gain, h.target, step_of(dt, h.interpolation_s));
            if fresh.contains(&h.id) {
                h.gain = gain;
                out.push(AmbienceEvent::Start { id: h.id, looping: h.looping.clone(), gain, inside: false });
                continue;
            }
            if gain != h.gain {
                h.gain = gain;
                out.push(AmbienceEvent::Gain { id: h.id, gain, ramp_ms });
            }
            if h.gain <= 0.0 && h.target <= 0.0 {
                out.push(AmbienceEvent::Stop { id: h.id, inside: false });
                retired.push(h.id);
            }
        }
        self.handles.retain(|h| !retired.contains(&h.id));

        // The inside layer: its own slot, compared by reference.
        let same = match (&self.inside, inside) {
            (Some((_, a)), Some(b)) => a.eq_ignore_ascii_case(b),
            (None, None) => true,
            _ => false,
        };
        if !same {
            if let Some((id, _)) = self.inside.take() {
                out.push(AmbienceEvent::Stop { id, inside: true });
            }
            if let Some(path) = inside {
                let id = self.allocate();
                self.inside = Some((id, path.to_owned()));
                out.push(AmbienceEvent::Start { id, looping: path.to_owned(), gain: 1.0, inside: true });
            }
        }
    }

    /// A live background handle's Reach channels: scale and amplitude
    /// (`None` for a classic handle or an unknown id).
    pub fn channels_of(&self, id: u32) -> Option<(f32, f32)> {
        self.handles.iter().find(|h| h.id == id).and_then(|h| h.reach.map(|r| (r.scale, r.amplitude)))
    }

    /// The live background handles: id, loop, current gain.
    pub fn handles(&self) -> impl Iterator<Item = (u32, &str, f32)> + '_ {
        self.handles.iter().map(|h| (h.id, h.looping.as_str(), h.gain))
    }

    /// A handle's current gain (the inside layer plays at 1).
    pub fn gain_of(&self, id: u32) -> Option<f32> {
        if self.inside.as_ref().is_some_and(|(i, _)| *i == id) {
            return Some(1.0);
        }
        self.handles.iter().find(|h| h.id == id).map(|h| h.gain)
    }
}

fn sanitize_level(l: AmbienceLevel) -> AmbienceLevel {
    AmbienceLevel {
        scale: if l.scale.is_finite() { l.scale.max(0.0) } else { 0.0 },
        level_db: if l.level_db.is_nan() { -64.0 } else { l.level_db.min(0.0) },
        speed: if l.speed.is_finite() && l.speed > 0.0 { l.speed } else { 1.0 / DEFAULT_INTERPOLATION_S },
    }
}

impl ReachChannels {
    /// One `0x1401F36C0` step: the gain the voice hears (the level's
    /// amplitude; the scale goes to the voice's scale input) and whether
    /// the loop retires.
    fn step(&mut self, dt: f32) -> (f32, bool) {
        match self.target {
            Some(t) => {
                let step = dt * t.speed;
                self.amplitude = slew(self.amplitude, t.amplitude(), step);
                self.scale = slew(self.scale, t.scale, step);
                self.speed = t.speed;
                (self.amplitude, false)
            }
            None => {
                let step = dt * self.speed;
                self.amplitude = slew(self.amplitude, 0.0, step);
                self.scale = slew(self.scale, 0.0, step);
                let retire = self.amplitude.abs() < REACH_AMBIENCE_RETIRE;
                (if retire { 0.0 } else { self.amplitude }, retire)
            }
        }
    }
}

/// The ambience targets and inside layer of `selection` for `game`: each
/// ambience palette's loop at [`ambience_gain`] of its cutoff and distance
/// (Halo 2: times [`halo2_background_scale`], the portal-to-interior or
/// portal-to-exterior blend of Sapien `0x5B68E0`; the other titles with
/// stored scales: the interior scale for the listener's own palette, the
/// portal scale for a neighbour's), with its interpolation time; the
/// inside layer of the
/// listener's own palette (distance 0, no arc: h2-camera.md's "tracked entry
/// zero only when the current cluster is the primary").
pub fn ambience_targets(game: GameId, plan: &EnvironmentPlan, selection: &EnvironmentSelection) -> (Vec<AmbienceTarget>, Option<String>) {
    ambience_targets_with_weather(game, plan, selection, None)
}

/// Halo 2's weather multiplier on a background row's scales: a row flagged
/// `scale with weather intensity` follows the current intensity, read
/// before the frame's weather step (H2 `0x4521B9` reads current
/// `0xE953E4`, not the target; weather-writers.md, weather-order.md: Delta
/// Control's `weather_change_intensity 60 0.4` gave 1.00, 0.85, 0.70, 0.40
/// at the audio entries); unflagged rows and the other titles are 1.
/// `weather` is the host's last published intensity `0..=1`; `None`
/// (unknown) is the game's initial state, intensity 1 (`0x6AAC59` sets
/// current and target to 1). A flagged row that also overrides its
/// default scales multiplies them by the intensity **[traced:
/// `halo2_tag_test` `0x451D10`: an entry's three scales are the row's
/// `+92/+96/+100` under `override default scale` (`+88 & 1`), else 1, then
/// each times the current intensity under `+88 & 8`]**.
pub fn weather_scale(game: GameId, background: &crate::sound::sound_environment_definitions::BackgroundSound, weather: Option<f32>) -> f32 {
    if game != GameId::Halo2 || !background.scale_with_weather {
        return 1.0;
    }
    match weather {
        Some(w) if w.is_finite() => w.clamp(0.0, 1.0),
        Some(_) => 0.0,
        None => 1.0,
    }
}

/// Halo 2's background scale for one tracked entry (Sapien `0x5B68E0`,
/// game_sound.cpp; acoustics.md H2 row): the row's `interior`, `portal`
/// and `exterior` scales (`[1, 1, 1]` without `override default scale`,
/// flag `0x1` at +88; +92/+96/+100), the cutoff (+84) and the entry's
/// portal distance `d`. `t = clamp(d / cutoff, 0, 1)` (a cutoff within
/// 0.0001 of zero is degenerate: `t = 1`, or 0 for a negative distance),
/// `s = clamp(3t² − 2t³, 0, 1)`, and the scale runs **from the portal
/// scale** (at the portal) to the interior scale when the listener's
/// cluster is the primary tracked cluster, else to the exterior scale:
/// `portal + (far − portal)·s`. The caller passes the scales the weather
/// multiplier (flag `0x8`, [`weather_scale`]) and the primary's adjacent
/// scales already applied.
pub fn halo2_background_scale(scales: [f32; 3], cutoff: f32, distance: f32, primary_inside: bool) -> f32 {
    let [interior, portal, exterior] = scales;
    let t = if (0.0 - cutoff).abs() < 0.0001 {
        if distance < 0.0 { 0.0 } else { 1.0 }
    } else {
        let v = (distance - 0.0) / (cutoff - 0.0);
        if v >= 0.0 { v.min(1.0) } else { 0.0 }
    };
    let s = (t * t * 3.0) - ((t * t + t * t) * t);
    let s = if s >= 0.0 { s.min(1.0) } else { 0.0 };
    let far = if primary_inside { interior } else { exterior };
    (far - portal) * s + portal
}

/// [`ambience_targets`] with the listener's weather intensity (Halo 2's
/// weather-scaled rows: [`weather_scale`]; Reach's rain amount:
/// [`reach_rain_amount`]), for a dry listener (an underwater one:
/// [`ambience_targets_with_propagation`]).
pub fn ambience_targets_with_weather(game: GameId, plan: &EnvironmentPlan, selection: &EnvironmentSelection, weather: Option<f32>) -> (Vec<AmbienceTarget>, Option<String>) {
    ambience_targets_with_propagation(game, plan, selection, weather, None)
}

/// [`ambience_targets_with_weather`] with the underwater propagation:
/// `propagation` is the globals' `sound_global_propagation` `underwater
/// propagation` while the listener's propagation is active (Reach
/// `0x1400D0060`: listener byte +77 set and one view; Halo 3 / ODST Ares
/// `sound_try_to_get_global_propagation` `0x1801B78A0`: one output user
/// and `listener->underwater`), else `None`. The world passes it while its
/// listener is underwater ([`crate::sound::sound_world::listener_underwater`]).
///
/// - Reach: `reach_ambience_targets`' bed and ducking.
/// - Halo 3 / ODST (Ares `game_sound_update_background_sound`
///   `0x180316040`, the tail): every background already chosen takes the
///   propagation's `environment ducking` dB on top of its own gain (−3 dB
///   with ducking −6 gives −9, environment-producers.md), and the
///   propagation's `background sound`, when named, is added last at scale
///   1, its `background sound gain` dB and gain speed 1/s (the "water
///   target: scale 1, rate 1").
/// - Every other title ignores it.
pub fn ambience_targets_with_propagation(
    game: GameId,
    plan: &EnvironmentPlan,
    selection: &EnvironmentSelection,
    weather: Option<f32>,
    propagation: Option<&UnderwaterPropagation>,
) -> (Vec<AmbienceTarget>, Option<String>) {
    if game == GameId::HaloReach {
        return reach_ambience_targets(plan, selection, weather, propagation);
    }
    let mut targets = Vec::new();
    let mut inside = None;
    for (i, s) in selection.ambiences.iter().enumerate() {
        let Some(b) = plan.backgrounds.get(usize::from(s.palette)) else { continue };
        let own = s.arc.is_none() && s.distance <= 0.0;
        let halo2 = selection.halo2.as_ref().filter(|_| game == GameId::Halo2);
        // Halo 2: the first entry's inside layer when the query's first
        // palette is the listener's own (`0x451D10` `v137`, `+60`).
        if i == 0 && halo2.map_or(own, |h| h.inside) {
            inside.clone_from(&b.inside);
        }
        let Some(looping) = b.looping.clone() else { continue };
        let scale = match game {
            // Halo 2 blends between the portal scale and the interior
            // (listener in the primary cluster) or exterior scale by the
            // entry's portal distance (`halo2_tag_test` `0x451D10`, Sapien
            // `0x5B68E0`): the weather multiplies the row's three scales
            // first, then the primary's `use adjacent cluster as …` scales
            // replace its portal or exterior scale unmultiplied.
            GameId::Halo2 => {
                let intensity = weather_scale(game, b, weather);
                let [interior, portal, exterior] = b.scales.unwrap_or([1.0; 3]).map(|v| v * intensity);
                match halo2 {
                    Some(h) => {
                        let entry = h.entries.get(i).copied().unwrap_or_default();
                        let scales = [interior, entry.portal_scale.unwrap_or(portal), entry.exterior_scale.unwrap_or(exterior)];
                        halo2_background_scale(scales, b.cutoff_distance, entry.portal_distance, h.inside)
                    }
                    // A selection made without the cluster query.
                    None => {
                        let primary_inside = selection.ambiences.first().is_some_and(|p| p.arc.is_none() && p.distance <= 0.0);
                        let distance = if i == 0 && own { 0.0 } else { s.distance };
                        halo2_background_scale([interior, portal, exterior], b.cutoff_distance, distance, primary_inside)
                    }
                }
            }
            _ => b.scales.map_or(1.0, |[interior, portal, _]| if own { interior } else { portal }) * weather_scale(game, b, weather),
        };
        // Halo CE has no interpolation: its winning background is swapped.
        let interpolation_s = if game == GameId::HaloCe { 0.0 } else { interpolation_seconds(b.interpolation_speed) };
        let gain = ambience_gain(game, b.cutoff_distance, s.distance);
        targets.push(AmbienceTarget { looping, gain: gain * scale, interpolation_s, level: None });
        // Reach: the row's weather layer plays while rain is active, its
        // scale the published rain amount (`weather sound`: "plays when
        // rain is active, weather rate gets applied to scale";
        // weather-order.md "Reach M10": interior, then interior + rain on
        // the next audio pass, back to interior when rain stops). It is its
        // own handle, keyed by its loop: a changed visual with the same
        // loop does not restart it (weather-writers.md M10).
        if let Some(weather_sound) = b.weather_sound.clone() {
            let amount = reach_rain_amount(game, weather);
            if amount > 0.0 {
                targets.push(AmbienceTarget { looping: weather_sound, gain: gain * amount, interpolation_s, level: None });
            }
        }
    }
    if matches!(game, GameId::Halo3 | GameId::Halo3Odst)
        && let Some(p) = propagation
    {
        let ducking = if p.environment_ducking_db.is_finite() { p.environment_ducking_db } else { 0.0 };
        let duck = db_to_amplitude(ducking);
        for target in &mut targets {
            target.gain = (target.gain * duck).clamp(0.0, 1.0);
        }
        if let Some(bed) = p.background_sound.clone().filter(|b| !b.trim().is_empty()) {
            let db = if p.background_sound_gain_db.is_finite() { p.background_sound_gain_db } else { 0.0 };
            targets.push(AmbienceTarget { looping: bed, gain: db_to_amplitude(db).clamp(0.0, 1.0), interpolation_s: UNDERWATER_BED_INTERPOLATION_S, level: None });
        }
    }
    (targets, inside)
}

/// Halo 3 / ODST's underwater bed gain speed: `max_gain_speed = 1.0f` (Ares
/// `game_sound.cpp`, `game_sound_update_background_sound`'s fog sound), one
/// second from silence to full.
const UNDERWATER_BED_INTERPOLATION_S: f32 = 1.0;

/// The rooms an underwater listener hears: the propagation's `sound
/// environment` (`underwater`, [`EnvironmentPlan::underwater`]) ahead of
/// the palette's targets, keeping at most two (Ares `game_sound.cpp:
/// 4551-4568`: the active propagation's reverb is added first at speed
/// 10000, gain 1, the full azimuth; then the palette's fill the remaining
/// one of `k_number_of_simultaneous_sound_environments`). Halo 3 and ODST
/// from Ares. Reach (traced: the publication `0x1401F49C0`): when the
/// listener's propagation (`0x1400D0060`) names a `sound environment`
/// (`+12`), that environment is the **only** reverb entry, at interpolation
/// time 0.0001 s (`0x38D1B717`), gain 1 and the full image
/// (`xmmword_141631AE8` = `(0, 2π, 1, 0)`, [`ReverbImage::FULL`]); the
/// palette's primary and secondary are not published. A dry listener,
/// another title, or a propagation room that did not read leaves `targets`
/// as they are.
pub fn with_underwater_room(game: GameId, underwater: Option<&EnvironmentEntry>, targets: Vec<RoomTarget>) -> Vec<RoomTarget> {
    if !crate::sound::sound_classes::underwater_propagation_applies(game) {
        return targets;
    }
    let Some(room) = underwater.and_then(|e| e.room.clone()) else { return targets };
    if game == GameId::HaloReach {
        return vec![RoomTarget { preset: RoomPreset::Classic(room), interpolation_s: UNDERWATER_INTERPOLATION_S, arc: None, image: Some(ReverbImage::FULL), ce: None }];
    }
    let speed = underwater.map_or(crate::sound::sound_environment_definitions::UNDERWATER_REVERB_SPEED, |e| e.interpolation_speed);
    let mut out = Vec::with_capacity(2);
    out.push(RoomTarget { preset: RoomPreset::Classic(room), interpolation_s: interpolation_seconds(speed), arc: None, image: None, ce: None });
    out.extend(targets.into_iter().take(1));
    out
}

/// Reach's ambience entries (`reach_tag_test` `0x1401F4070` →
/// `0x1401F4280`; research_w9 g0:71), at most five, in order:
///
/// 1. while propagation is active, the `sound_global_propagation`
///    `background sound` at scale 1, its `background sound gain` dB, speed
///    30/s;
/// 2. the primary background: scale `0x1401EEA30(row, d₁, primary)`, level
///    0 dB ([`ambience_gain`] at distance 0: −64 dB for a zero cutoff)
///    plus the propagation's `environment ducking`;
/// 3. the primary's `weather sound`: the primary's scale × the rain
///    amount, the primary's level, while the amount is over 1e-4;
/// 4. the secondary background: scale `0x1401EEA30(row, d₂, secondary)`,
///    level [`ambience_gain`] at its distance plus the ducking; **dropped
///    when it is the primary's loop**;
/// 5. the secondary's weather sound, likewise (dropped when it is the
///    primary's weather sound).
///
/// `d₁` is the listener's distance to a selected transition; inside a
/// sector FLT_MAX (`state[1] = 0x7F7FFFFF`, the interior scale); for the
/// cluster fallback (`0x14015C460`, the third builder `0x1401F4070`
/// tries) the distance to the nearest portal of the listener's cluster
/// that does not block sound, FLT_MAX without one
/// ([`EnvironmentSelection::reach_portal_distance`], traced 2026-12-18).
/// `d₂` is the secondary's distance. Speed is `1 / interpolation time`
/// (two seconds within 1e-4 of zero).
fn reach_ambience_targets(plan: &EnvironmentPlan, selection: &EnvironmentSelection, weather: Option<f32>, propagation: Option<&UnderwaterPropagation>) -> (Vec<AmbienceTarget>, Option<String>) {
    let game = GameId::HaloReach;
    let mut targets: Vec<AmbienceTarget> = Vec::new();
    let mut inside = None;
    let ducking = propagation.map_or(0.0, |p| if p.environment_ducking_db.is_finite() { p.environment_ducking_db } else { 0.0 });
    let push = |targets: &mut Vec<AmbienceTarget>, looping: String, level: AmbienceLevel| {
        let level = sanitize_level(level);
        let gain = (level.scale * level.amplitude()).clamp(0.0, 1.0);
        targets.push(AmbienceTarget { looping, gain, interpolation_s: 1.0 / level.speed, level: Some(level) });
    };
    if let Some(p) = propagation
        && let Some(bed) = p.background_sound.clone().filter(|b| !b.is_empty())
    {
        let db = if p.background_sound_gain_db.is_finite() { p.background_sound_gain_db } else { 0.0 };
        push(&mut targets, bed, AmbienceLevel { scale: 1.0, level_db: db, speed: REACH_PROPAGATION_BED_SPEED });
    }
    let rain = reach_rain_amount(game, weather);
    let mut primary: Option<(Option<String>, Option<String>)> = None;
    for (i, s) in selection.ambiences.iter().take(2).enumerate() {
        let Some(b) = plan.backgrounds.get(usize::from(s.palette)) else { continue };
        let is_primary = i == 0;
        if is_primary && s.arc.is_none() && s.distance <= 0.0 {
            inside.clone_from(&b.inside);
        }
        let distance = if is_primary { selection.transition.map_or(selection.reach_portal_distance.unwrap_or(f32::MAX), |t| t.distance) } else { s.distance };
        let scale = reach_ambience_scale(b.scales, b.cutoff_distance, distance, is_primary);
        let level_db = gain_to_db(ambience_gain(game, b.cutoff_distance, if is_primary { 0.0 } else { s.distance })).max(-64.0) + ducking;
        let speed = 1.0 / interpolation_seconds(b.interpolation_speed);
        let same = |a: &Option<String>, b: &Option<String>| match (a, b) {
            (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
            _ => false,
        };
        let (background_dup, weather_dup) = match &primary {
            Some((pb, pw)) if !is_primary => (same(pb, &b.looping), same(pw, &b.weather_sound)),
            _ => (false, false),
        };
        if let Some(looping) = b.looping.clone()
            && !background_dup
        {
            push(&mut targets, looping, AmbienceLevel { scale, level_db, speed });
        }
        if let Some(weather_sound) = b.weather_sound.clone()
            && !weather_dup
            && rain > 1.0e-4
        {
            push(&mut targets, weather_sound, AmbienceLevel { scale: scale * rain, level_db, speed });
        }
        if is_primary {
            primary = Some((b.looping.clone(), b.weather_sound.clone()));
        }
    }
    (targets, inside)
}

/// Reach's ambience scale (`0x1401EEA30(entry, d, primary)`): 1 unless
/// the row sets `override default scale`; otherwise `t = norm(0, cutoff,
/// d)`, `s = clamp(3t² − 2t³)`, from the portal scale toward the interior
/// (primary) or exterior (secondary) scale: `portal + (far − portal)·s` —
/// the same blend as Halo 2's ([`halo2_background_scale`]).
pub fn reach_ambience_scale(scales: Option<[f32; 3]>, cutoff: f32, distance: f32, primary: bool) -> f32 {
    match scales {
        None => 1.0,
        Some(scales) => halo2_background_scale(scales, cutoff, distance, primary),
    }
}

/// Reach's rain amount the weather layer reads: the scene's last published
/// `RainParameters.amount` (`0x144D8D7D4`; weather-writers.md "Reach: use
/// `RainParameters.amount`": weighted, over a 0.0001 floor, clamped to
/// `[0, 1]`, `crate::effects::rain_reach::rain_sample`), clamped again
/// here; `None` (no published sample) is dry (the empty-palette control
/// was dry). 0 for every other title.
///
/// Halo 4 and H2AMP read a weather scalar too (H4 `0x145560844`, H2AMP
/// `0x143BC90A4`; a seeded 0.375 admitted `m10_crash_audio` row 14's
/// `ics_m10_wind_loop_03` at scale 0.375), but nothing in those builds
/// writes it: the game tick (H4 `0x140142563` → `0x140891190`) advanced
/// simulated rain to 1 while the audio value stayed 0, both render calls
/// passing its block hit a return stub, and a PE scan found no store or
/// stored pointer (weather-writers.md "H4 and H2AMP", weather-order.md
/// "indirect publication check"). The game's value is therefore 0 and the
/// layer stays inactive whatever the host's rain sample is; a host
/// weather input for these titles would diverge from the game until a
/// writer is found.
pub fn reach_rain_amount(game: GameId, weather: Option<f32>) -> f32 {
    if game != GameId::HaloReach {
        return 0.0;
    }
    match weather {
        Some(w) if w.is_finite() => w.clamp(0.0, 1.0),
        _ => 0.0,
    }
}

// ---------------------------------------------------------------------------
// Rooms

/// What a reverb slot holds: a classic room's parameters, or (Halo 4,
/// H2AMP) a Wwise aux bus and its wet level.
#[derive(Debug, Clone, PartialEq)]
pub enum RoomPreset {
    Classic(RoomParams),
    /// `player_wet`: the environment's player send level (see
    /// [`RoomSlots::player_wet_scalar`]). `environment`: the
    /// `sound_environment` tag it came from, which keys the slot.
    Aux { bus: u32, wet: f32, player_wet: f32, environment: String },
}

impl RoomPreset {
    /// The identity slots are matched by: the environment tag, for a
    /// classic room and a Wwise aux alike (h2amp-fades.md keys the fade by
    /// tag; two environment tags on one bus are two slots, two send rows
    /// into one mixer, h2amp-rooms.md / grind-post.md #5: "a map keyed by
    /// bus ID loses one"). An aux with no tag path falls back to its bus.
    pub fn key(&self) -> String {
        match self {
            RoomPreset::Classic(r) => r.environment.to_ascii_lowercase(),
            RoomPreset::Aux { environment, .. } if !environment.is_empty() => environment.to_ascii_lowercase(),
            RoomPreset::Aux { bus, .. } => format!("bus {bus}"),
        }
    }
}

/// A room the selection asks for.
#[derive(Debug, Clone, PartialEq)]
pub struct RoomTarget {
    pub preset: RoomPreset,
    pub interpolation_s: f32,
    /// The disc a secondary room is heard through (`None`: the listener is
    /// in it).
    pub arc: Option<SoundArc>,
    /// Reach: the slot's measured directional image
    /// ([`reach_reverb_images`]: both slots image the secondary's disc at
    /// its distance and its palette's reverb cutoff, the primary pointing
    /// away from it); Halo 3 and ODST: [`odst_reverb_image`], which their
    /// slots slew toward; `None` for the other titles.
    pub image: Option<ReverbImage>,
    /// Halo CE: the environment block in tag units and the selection's mode
    /// (`underwater`), which [`RoomSlots::update`] steps toward
    /// (`0x4B4A30`); `None` for the other titles (and a CE tag that did not
    /// read: its room is copied).
    pub ce: Option<CeRoomTarget>,
}

/// What Halo CE's environment stepping moves toward.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CeRoomTarget {
    pub block: CeSoundEnvironment,
    /// The winning fog `is water` ([`EnvironmentSelection::underwater`]).
    pub underwater: bool,
}

/// One physical reverb slot's state.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RoomSlotState {
    pub preset: Option<RoomPreset>,
    pub gain: f32,
    pub interpolation_s: f32,
    pub arc: Option<SoundArc>,
    /// The claiming target's Reach image (see [`RoomTarget::image`]).
    pub image: Option<ReverbImage>,
}

/// See the module documentation.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RoomSlots {
    pub slots: [RoomSlotState; 2],
    /// Halo 3 / ODST: time not yet spent on a 50 ms update.
    pending: f32,
    /// What was last published (to publish only changes).
    published: Option<SoundOp>,
    /// Halo CE: the stepped environment block and its mode, once a block
    /// was given.
    ce: Option<(CeSoundEnvironment, bool)>,
}

impl RoomSlots {
    /// Advance by `dt` seconds toward `targets` (in priority order) for
    /// `game`. Whether any slot changed.
    pub fn update(&mut self, game: GameId, targets: &[RoomTarget], dt: f32) -> bool {
        let before = self.slots.clone();
        match game {
            GameId::HaloCe => self.update_ce(targets.first(), dt),
            GameId::Halo3 | GameId::Halo3Odst => {
                // `0x14033AF90` (ODST) and `halo3.dll` `0x1800aa580` (Halo 3,
                // the same advance: match by environment, else the last slot
                // at weight ≤ 0.001; image angles by π·dt·speed, snapped on a
                // free slot; pitch factor, fallback and weight by dt·speed)
                // run once per 50 ms update; nothing moves, and no claim is
                // made, between updates.
                if dt > 0.0 && dt.is_finite() {
                    self.pending += dt;
                }
                while self.pending >= H3_SLOT_STEP_S - 1e-6 {
                    self.pending -= H3_SLOT_STEP_S;
                    self.step_odst(targets, H3_SLOT_STEP_S);
                }
            }
            // `halo2_tag_test` `0x430E40`, called each listener update by
            // `0x4537A0` with that update's time: the same advance as
            // ODST's, without the fixed period.
            GameId::Halo2 => self.step_odst(targets, dt),
            _ => self.step(targets, dt),
        }
        self.slots != before
    }

    /// Halo CE's one environment (Sapien MCC `0x4B4A30`, read from the
    /// executable): once per [`CE_ENVIRONMENT_PERIOD_S`] update, the winner's
    /// block (no winner: [`CeSoundEnvironment::DEFAULT`], mode dry) is
    /// copied when the mode (`underwater`) changed, else each value moves
    /// toward it by at most [`CeSoundEnvironment::STEPS`]. Slot 0 holds the
    /// stepped block's room at weight 1; with no winner it goes silent (0)
    /// once the block has reached the default (whose intensities are 0, a
    /// −100 dB room). Each map starts from [`CeSoundEnvironment::DEFAULT`],
    /// mode dry (the per-map initializer `0x4BCBC0` copies `0x91DF80` and
    /// clears the mode byte), and the first run waits for a full period:
    /// a dry first winner is stepped toward from the default, an underwater
    /// one copied. A target without a block (a tag that did not read) is
    /// copied, and the stepping starts again from the default.
    fn update_ce(&mut self, target: Option<&RoomTarget>, dt: f32) {
        let block = target.and_then(|t| t.ce);
        if target.is_some() && block.is_none() {
            let slot = &mut self.slots[0];
            if let Some(t) = target {
                slot.preset = Some(t.preset.clone());
            }
            slot.gain = 1.0;
            slot.arc = None;
            slot.image = None;
            self.ce = None;
            return;
        }
        if dt > 0.0 && dt.is_finite() {
            self.pending += dt;
        }
        let due = self.pending >= CE_ENVIRONMENT_PERIOD_S - 1e-6;
        // Nothing stepped yet: the start-of-map block, the default, dry.
        let Some((current, mode)) = self.ce.or_else(|| block.map(|_| (CeSoundEnvironment::DEFAULT, false))) else {
            // With no winner either, a run steps the default to itself: the
            // slot stays silent, and the run still restamps.
            if due {
                self.pending = 0.0;
            }
            self.slots[0].gain = 0.0;
            return;
        };
        if !due {
            return;
        }
        // `0x5394D0` restamps after a run: no catching up.
        self.pending = 0.0;
        let (goal, underwater) = block.map_or((CeSoundEnvironment::DEFAULT, false), |b| (b.block, b.underwater));
        let next = if underwater != mode {
            goal
        } else {
            let mut next = current;
            next.step_toward(&goal);
            next
        };
        self.ce = Some((next, underwater));
        self.publish_ce(target, next, block.is_some());
    }

    /// Slot 0 holding the stepped CE block `block` (named after the
    /// target's environment, else the slot's last one).
    fn publish_ce(&mut self, target: Option<&RoomTarget>, block: CeSoundEnvironment, won: bool) {
        let slot = &mut self.slots[0];
        let named = match (target.map(|t| &t.preset), &slot.preset) {
            (Some(RoomPreset::Classic(r)), _) | (None, Some(RoomPreset::Classic(r))) => Some((r.environment.clone(), r.transition_ms)),
            _ => None,
        };
        let (name, transition_ms) = named.unwrap_or_default();
        slot.preset = Some(RoomPreset::Classic(block.room_params(&name, transition_ms)));
        slot.gain = if won || block.values != CeSoundEnvironment::DEFAULT.values { 1.0 } else { 0.0 };
        slot.arc = None;
        slot.image = None;
    }

    /// Match the targets to the slots: by identity among unclaimed slots,
    /// else a free slot (gain ≤ 0.001). Returns the per-slot target gain
    /// (`None`: untargeted).
    fn claim(&mut self, targets: &[RoomTarget]) -> [Option<f32>; 2] {
        let mut claimed = [None; 2];
        let mut waiting = Vec::new();
        for t in targets {
            let key = t.preset.key();
            match (0..2).find(|&i| claimed[i].is_none() && self.slots[i].preset.as_ref().is_some_and(|p| p.key() == key)) {
                Some(i) => {
                    claimed[i] = Some(1.0);
                    let slot = &mut self.slots[i];
                    slot.preset = Some(t.preset.clone());
                    slot.interpolation_s = t.interpolation_s;
                    slot.arc = t.arc;
                    slot.image = t.image;
                }
                None => waiting.push(t),
            }
        }
        for t in waiting {
            if let Some(i) = (0..2).find(|&i| claimed[i].is_none() && self.slots[i].gain <= SLOT_FREE_GAIN) {
                claimed[i] = Some(1.0);
                self.slots[i] = RoomSlotState { preset: Some(t.preset.clone()), gain: self.slots[i].gain, interpolation_s: t.interpolation_s, arc: t.arc, image: t.image };
            }
            // Otherwise the target waits for a slot to fade out.
        }
        claimed
    }

    /// One update: allocate, then move every slot's gain toward 1 (claimed)
    /// or 0 by `dt / its interpolation time`.
    fn step(&mut self, targets: &[RoomTarget], dt: f32) {
        let claimed = self.claim(targets);
        for (slot, target) in self.slots.iter_mut().zip(claimed) {
            slot.gain = slew(slot.gain, target.unwrap_or(0.0), step_of(dt, slot.interpolation_s));
        }
    }

    /// ODST's slot advance (`atlas_tag_test` `0x14033AF90`, the targets
    /// copied by `0x14033AEF0`), one update of `dt` seconds. Halo 2's is the
    /// same (`halo2_tag_test` `0x430E40`, read whole: slots of 28 bytes at
    /// the sound manager's `+456`: time, weight, environment, two angles,
    /// two factors; the step `dt / max(time, 0.001)` with `dt` at `+512`). Each target in
    /// order takes the unclaimed slot holding its environment, else the last
    /// unclaimed slot whose weight is at most 0.001 (else it waits). With
    /// `step = dt · speed` (`speed`: the target's `1 / interpolation`), the
    /// claimed slot's image moves toward the target's — `start` and `end` by
    /// at most `π · step` each, taken outright when the slot's weight (before
    /// this update) is at most 0.001; `pitch_factor` and `fallback` by at most
    /// `step` — and then its weight toward 1 by at most `step`. An unclaimed
    /// slot's weight falls toward 0 by `dt` times its own stored speed. A
    /// target with no image moves toward [`ReverbImage::FULL`].
    fn step_odst(&mut self, targets: &[RoomTarget], dt: f32) {
        let mut claimed = [false; 2];
        for t in targets {
            let key = t.preset.key();
            let mut pick = None;
            for (i, slot) in self.slots.iter().enumerate() {
                if claimed[i] {
                    continue;
                }
                if slot.preset.as_ref().is_some_and(|p| p.key() == key) {
                    pick = Some(i);
                    break;
                }
                if slot.gain <= SLOT_FREE_GAIN {
                    // The scan keeps the last free slot it passes.
                    pick = Some(i);
                }
            }
            let Some(i) = pick else { continue };
            claimed[i] = true;
            let step = step_of(dt, t.interpolation_s);
            let angle_step = std::f32::consts::PI * step;
            let target = t.image.unwrap_or(ReverbImage::FULL);
            let slot = &mut self.slots[i];
            let current = slot.image.unwrap_or(ReverbImage { start: 0.0, end: 0.0, pitch_factor: 0.0, fallback: 0.0 });
            let snap = slot.gain <= SLOT_FREE_GAIN;
            slot.image = Some(ReverbImage {
                start: if snap { target.start } else { slew(current.start, target.start, angle_step) },
                end: if snap { target.end } else { slew(current.end, target.end, angle_step) },
                pitch_factor: slew(current.pitch_factor, target.pitch_factor, step),
                fallback: slew(current.fallback, target.fallback, step),
            });
            slot.gain = slew(slot.gain, 1.0, step);
            slot.preset = Some(t.preset.clone());
            slot.interpolation_s = t.interpolation_s;
            slot.arc = t.arc;
        }
        for (slot, claimed) in self.slots.iter_mut().zip(claimed) {
            if !claimed {
                slot.gain = slew(slot.gain, 0.0, step_of(dt, slot.interpolation_s));
            }
        }
    }

    /// The op publishing the slots for `game` heard from `listener`:
    ///
    /// - Halo 4 / H2AMP: [`SoundOp::SetAuxSends`] with the shared list (the
    ///   rows of slots holding a bus: the send count is two when any bus is
    ///   set, zero when none) on **every** update, changed or not. Each
    ///   publication is that update's emitter refresh: the runtime
    ///   registers the list on every emitter whose play count is above 0,
    ///   and an emitter at 0 keeps its last rows (H2AMP `0x1403473ba`;
    ///   h2amp-relic-emitter-refresh.md: the dormant player emitter kept
    ///   hallway `1.0`, and on resuming took the current cave `0.75` /
    ///   hallway `0.25` at the next refresh). An emitter that wakes after
    ///   the rows stopped changing still needs that next refresh, so an
    ///   unchanged list is published too.
    /// - The others: [`SoundOp::SetRooms`] when it differs from the last
    ///   one published, every slot with its weight reached over `ramp_ms`.
    pub fn publish(&mut self, game: GameId, listener: &ListenerState, ramp_ms: f32) -> Option<SoundOp> {
        let op = if matches!(game, GameId::Halo4 | GameId::Halo2Amp) {
            let op = SoundOp::SetAuxSends { owner: None, sends: self.aux_rows() };
            self.published = Some(op.clone());
            return Some(op);
        } else {
            let slots = self
                .slots
                .iter()
                .enumerate()
                .map(|(i, s)| RoomSlot {
                    slot: i as u8,
                    room: match &s.preset {
                        Some(RoomPreset::Classic(r)) => Some(r.clone()),
                        _ => None,
                    },
                    weight: s.gain,
                    ramp_ms: if game == GameId::HaloCe { 0.0 } else { ramp_ms.max(0.0) },
                    // Halo 2 is nondirectional: its azimuth image
                    // (`halo2_tag_test` `0x430e40`, copied by `0x42CCB0`
                    // into `0x48F310`) is stored and never read; the Miles
                    // path drives one master reverb (`0x48DB60`;
                    // research_w9 g1:260).
                    directional: if game == GameId::Halo2 { [1.0; 4] } else { directional_gains(listener, s.arc.as_ref(), s.image.as_ref()) },
                })
                .collect();
            SoundOp::SetRooms { slots }
        };
        let same = match (&self.published, &op) {
            (Some(SoundOp::SetRooms { slots: a }), SoundOp::SetRooms { slots: b }) => {
                a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.room == b.room && a.weight == b.weight && a.directional.iter().zip(&b.directional).all(|(x, y)| (x - y).abs() < 1e-4))
            }
            (Some(previous), op) => previous == op,
            (None, _) => false,
        };
        if same {
            return None;
        }
        self.published = Some(op.clone());
        Some(op)
    }

    /// Halo 4 / H2AMP send rows: `(bus, environment wet × slot gain)` for
    /// each slot holding a bus, in slot order (acoustic-dsp.md §4 aux
    /// preparation `0x14034D1D0` / `0x14034A380`).
    pub fn aux_rows(&self) -> Vec<(u32, f32)> {
        self.slots
            .iter()
            .filter_map(|s| match &s.preset {
                Some(RoomPreset::Aux { bus, wet, .. }) if *bus != 0 => Some((*bus, wet * s.gain)),
                _ => None,
            })
            .collect()
    }

    /// Halo 4 / H2AMP's player scalar: the largest `player wet mix value`
    /// of the environments the slots hold, falling back to one when that is
    /// not positive (acoustic-dsp.md §4: H4 `0x14034D1D0`, H2AMP
    /// `0x14034A380`). A slot keeps its environment after its gain reaches
    /// zero, and so does the scalar (h2amp-relic-emitter-refresh.md: at the
    /// dry point the cached tags still supply 0.3; after the slots are
    /// reset the player pair equals the ordinary one).
    pub fn player_wet_scalar(&self) -> f32 {
        let largest = self
            .slots
            .iter()
            .filter_map(|s| match &s.preset {
                Some(RoomPreset::Aux { player_wet, .. }) if player_wet.is_finite() => Some(*player_wet),
                _ => None,
            })
            .fold(f32::NEG_INFINITY, f32::max);
        if largest > 0.0 { largest } else { 1.0 }
    }

    /// Whether any slot is audible or targeted (the voices' wet send).
    pub fn active(&self) -> bool {
        self.slots.iter().any(|s| s.gain > SLOT_FREE_GAIN)
    }
}

/// The room targets of `selection` for `game`: each reverb palette's
/// environment (Halo 4 / H2AMP: its Wwise aux; the others: its classic
/// parameters) with its interpolation time and arc; a palette whose
/// environment did not read is skipped.
pub fn room_targets(game: GameId, plan: &EnvironmentPlan, selection: &EnvironmentSelection) -> Vec<RoomTarget> {
    let wwise = matches!(game, GameId::Halo4 | GameId::Halo2Amp);
    selection
        .reverbs
        .iter()
        .filter_map(|s| {
            let e = plan.environments.get(usize::from(s.palette))?;
            let preset = if wwise { e.aux.as_ref().map(|a| RoomPreset::Aux { bus: a.bus, wet: a.wet, player_wet: a.player_wet, environment: e.environment.clone().unwrap_or_else(|| e.name.clone()) })? } else { RoomPreset::Classic(e.room.clone()?) };
            // Halo CE steps its one block toward the winner's, in the
            // selection's mode (`0x4B4A30`).
            let ce = (game == GameId::HaloCe).then_some(e.ce).flatten().map(|block| CeRoomTarget { block, underwater: selection.underwater });
            Some(RoomTarget { preset, interpolation_s: interpolation_seconds(e.interpolation_speed), arc: s.arc, image: None, ce })
        })
        .collect()
}

/// [`room_targets`] heard from `listener`: Reach's targets carry their
/// slot images from [`reach_reverb_images`] (in `selection.reverbs` order,
/// before a palette whose environment did not read is skipped: the image
/// belongs to the palette's position, `0x1401F49C0`); the other titles' are
/// [`room_targets`]' own.
pub fn room_targets_heard(game: GameId, plan: &EnvironmentPlan, selection: &EnvironmentSelection, listener: &ListenerState) -> Vec<RoomTarget> {
    if matches!(game, GameId::Halo3 | GameId::Halo3Odst) {
        return odst_room_targets(plan, selection, listener);
    }
    if game != GameId::HaloReach {
        return room_targets(game, plan, selection);
    }
    let images = reach_reverb_images(game, plan, selection, listener);
    selection
        .reverbs
        .iter()
        .zip(images)
        .filter_map(|(s, image)| {
            let e = plan.environments.get(usize::from(s.palette))?;
            Some(RoomTarget { preset: RoomPreset::Classic(e.room.clone()?), interpolation_s: interpolation_seconds(e.interpolation_speed), arc: s.arc, image: Some(image), ce: None })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Reach's forced low-pass

/// Reach's listener filter targets for one update: the obstruction and
/// occlusion pairs, whether an environment forced them, and the
/// interpolation time the slew uses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilterTargets {
    pub pairs: FilterPairs,
    pub forced: bool,
    pub interpolation_s: f32,
}

/// The interpolation time Reach takes for the underwater override
/// (`0x1401F49C0`: `0x38D1B717`, 0.0001 s: a jump).
const UNDERWATER_INTERPOLATION_S: f32 = 0.0001;

/// Reach's filter targets (environment publication `0x1401F49C0`, read
/// from `reach_tag_test`; acoustic-dsp.md §3, reach-reverb-device.md
/// "Controlled secondary `space` substitution"). `defaults` is the globals'
/// `sound_mix` pairs ([`EnvironmentPlan::mix_filters`], else
/// [`FilterPairs::FALLBACK`]). An environment *forces* both pairs to its
/// `lowpass settings` when there is one window and its cutoff is positive;
/// otherwise it contributes `defaults`.
///
/// - `underwater` (the single-window underwater propagation environment;
///   `None` with more than one window or no water): it alone decides, at
///   interpolation 0.0001 s.
/// - Otherwise the primary reverb palette (the listener's own: distance 0,
///   no disc) sets the pairs and the interpolation time (its own, 2 s when
///   it stores none); without one, `defaults` at 2 s. A secondary palette
///   then blends its pairs in by `w = 1 − clamp(distance / (its reverb
///   cutoff + 0.0001), 0, 1)`, each value linearly (Hz and dB), keeping the
///   primary's interpolation time and forced flag: `space` (500 Hz / 0 dB)
///   at `w = 0.8125` over the fallback gives 593.75 Hz / −1.125 dB and
///   500 Hz / −1.875 dB.
///
/// A palette counts when its row names a `sound_environment`.
pub fn reach_filter_targets(plan: &EnvironmentPlan, selection: &EnvironmentSelection, underwater: Option<&EnvironmentEntry>, windows: u32) -> FilterTargets {
    let defaults = plan.mix_filters.unwrap_or(FilterPairs::FALLBACK);
    let forced_of = |e: &EnvironmentEntry| -> Option<FilterPairs> {
        let pair: FilterPair = e.forced_lowpass?;
        (windows <= 1 && pair.cutoff_hz > 0.0).then(|| FilterPairs::both(pair))
    };
    if windows <= 1
        && let Some(e) = underwater.filter(|e| e.environment.is_some())
    {
        let forced = forced_of(e);
        return FilterTargets { pairs: forced.unwrap_or(defaults), forced: forced.is_some(), interpolation_s: UNDERWATER_INTERPOLATION_S };
    }
    let entry = |palette: u16| plan.environments.get(usize::from(palette)).filter(|e| e.environment.is_some());
    let primary_index = selection.reverbs.iter().position(|s| s.arc.is_none() && s.distance <= 0.0);
    let mut targets = FilterTargets { pairs: defaults, forced: false, interpolation_s: DEFAULT_INTERPOLATION_S };
    if let Some(e) = primary_index.and_then(|i| entry(selection.reverbs[i].palette)) {
        let forced = forced_of(e);
        targets = FilterTargets { pairs: forced.unwrap_or(defaults), forced: forced.is_some(), interpolation_s: interpolation_seconds(e.interpolation_speed) };
    }
    let secondary = selection.reverbs.iter().enumerate().find(|(i, _)| Some(*i) != primary_index).map(|(_, s)| s);
    if let Some(s) = secondary
        && let Some(e) = entry(s.palette)
    {
        let other = forced_of(e).unwrap_or(defaults).values();
        let distance = if s.distance.is_finite() { s.distance } else { f32::INFINITY };
        let w = 1.0 - (distance / (e.cutoff_distance + 0.0001)).clamp(0.0, 1.0);
        let w = if w.is_finite() { w } else { 0.0 };
        let mut v = targets.pairs.values();
        for (v, o) in v.iter_mut().zip(other) {
            *v += (o - *v) * w;
        }
        targets.pairs = FilterPairs::from_values(v);
    }
    targets
}

/// Reach's two filter pairs as the device receives them, slewed toward
/// their targets each update (`0x1400CD7D0` → `0x1400C6260`; acoustic-dsp.md
/// §3, all 27 frequency vectors): with `step = dt / interpolation time`, a
/// cutoff moves within `[old · 2^−step, old · 2^step]` (octaves, not linear
/// Hz) and a gain by at most `64 · step` dB. Starts at the fallback pairs
/// (the verifier's seeded state; [`Self::new`] for a `sound_mix`'s).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilterSlew {
    pub pairs: FilterPairs,
}

impl Default for FilterSlew {
    fn default() -> FilterSlew {
        FilterSlew { pairs: FilterPairs::FALLBACK }
    }
}

impl FilterSlew {
    pub fn new(pairs: FilterPairs) -> FilterSlew {
        FilterSlew { pairs }
    }

    /// Advance by `dt` seconds toward `target`; whether the pairs changed
    /// (the obstruction and occlusion filter parameters to submit).
    pub fn update(&mut self, target: &FilterTargets, dt: f32) -> bool {
        let step = step_of(dt, target.interpolation_s);
        let before = self.pairs;
        let mut v = self.pairs.values();
        for (i, (a, b)) in v.iter_mut().zip(target.pairs.values()).enumerate() {
            if !b.is_finite() {
                continue;
            }
            *a = if !a.is_finite() || step.is_infinite() {
                b
            } else if i % 2 == 0 {
                (*a * (-step).exp2()).max(b.min(*a * step.exp2()))
            } else {
                (*a - 64.0 * step).max(b.min(*a + 64.0 * step))
            };
        }
        self.pairs = FilterPairs::from_values(v);
        self.pairs != before
    }
}

/// Halo 3's and ODST's room targets heard from `listener`: each palette's
/// classic room with its [`odst_reverb_image`]. Halo 3 builds the same
/// image (`halo3.dll` `0x180159f0c`, called from `0x18015ace8` with the
/// target's portal, below, the target
/// palette's cutoff at `+0x14`, and whether the palette's cluster is the
/// listener's; read instruction by instruction, constants 0.001, −1, 0 and
/// −2π as ODST's), and its slots slew it as ODST's (`0x1800aa580`). Each
/// target is imaged through its own portal, except that a first target with
/// none (the listener's own cluster) takes the second's (traced 2026-12-18:
/// ODST `0x1404B63B0` and Halo 3 `0x18015ACE8` read the selection's two
/// portal indices, replace the first with the second when it is `NONE`, and
/// pass target `i` its entry `i`, `0x1404B28F0` / `0x180159F0C`); so the
/// own room is imaged through the one portal toward the secondary, as
/// Reach's `0x1401F49C0` (odst-reverb-handoff.md: hallway's gains change
/// from `(0.3485, 0.0985, …)` on approach to `(0.7802, 0.2813, …)` once it
/// is the primary), each against its own palette's cutoff (the native
/// reads the target environment's `+0x14`). A first target reached
/// through a portal of its own (the listener's cluster has no palette)
/// keeps that portal.
fn odst_room_targets(plan: &EnvironmentPlan, selection: &EnvironmentSelection, listener: &ListenerState) -> Vec<RoomTarget> {
    let secondary = selection.reverbs.get(1).and_then(|s| s.arc.map(|arc| (arc, s.distance)));
    selection
        .reverbs
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            let e = plan.environments.get(usize::from(s.palette))?;
            // The listener's own cluster: the native compares the palette's
            // cluster with the listener's (`a7`).
            let own = s.arc.is_none() && s.distance <= 0.0;
            let (arc, distance) = match (i, s.arc, secondary) {
                (0, None, Some((arc, distance))) => (Some(arc), distance),
                _ => (s.arc, s.distance),
            };
            let image = odst_reverb_image(listener, arc.as_ref(), distance, e.cutoff_distance, own);
            Some(RoomTarget { preset: RoomPreset::Classic(e.room.clone()?), interpolation_s: interpolation_seconds(e.interpolation_speed), arc: s.arc, image: Some(image), ce: None })
        })
        .collect()
}

/// ODST's azimuth image of a reverb target (`atlas_tag_test` `0x1404B28F0`,
/// called from the environment update `0x1404B63B0`): `own` is whether the
/// palette is the listener's own cluster's, `arc` the portal disc it is
/// heard through, `distance` the listener's distance from it, `cutoff` the
/// palette environment's cutoff distance.
///
/// - No disc, or `cutoff <= distance`: the whole circle `(0, 2π)`, pitch
///   factor 1 for the own room and 0 otherwise, fallback 0 (unity gains for
///   the own room, silence for a neighbour).
/// - Otherwise, with `d` the unit vector from the disc's center to the
///   listener in listener space (forward, left, up), negated for a
///   neighbour, `depth = −distance` for the own room and `+distance`
///   otherwise, and `f = clamp(depth / max(cutoff, 0.001), −1, 1)`: the half
///   width is `acos(f)`, a neighbour's `max(atan2(radius, distance),
///   acos(f)) · clamp(1 − |f|, 0, 1)`; the arc is `atan2(d.y, d.x) ∓ width`,
///   moved by a turn when it leaves `[−2π, 2π]`; `pitch_factor = 1 − |d.z|`,
///   `fallback = |d.z| · (1 ± |f|) / 2` (plus for the own room).
///
/// The same construction as Reach's ([`ReverbImage::reach`]) but in the
/// listener's full frame and with the cutoff test. Halo 3's
/// `halo3.dll` `0x180159f0c` is the same function (portal NONE or
/// `cutoff <= distance`: `(0, 2π)`, pitch factor 1 for the primary and 0
/// otherwise, fallback 0; else the arc, `pitch_factor = 1 − |z|`,
/// `fallback = 0.5·(1 ± |f|)·|z|`).
pub fn odst_reverb_image(listener: &ListenerState, arc: Option<&SoundArc>, distance: f32, cutoff: f32, own: bool) -> ReverbImage {
    use std::f32::consts::TAU;
    let whole = ReverbImage { start: 0.0, end: TAU, pitch_factor: if own { 1.0 } else { 0.0 }, fallback: 0.0 };
    let finite = |x: f32| if x.is_finite() { x } else { 0.0 };
    let Some(arc) = arc else { return whole };
    let (distance, cutoff) = (finite(distance), finite(cutoff));
    if cutoff <= distance {
        return whole;
    }
    let p = listener.position.map(finite);
    let d = [p[0] - arc.center[0], p[1] - arc.center[1], p[2] - arc.center[2]];
    let mut length = dot(d, d).sqrt();
    if length.is_nan() || length < 0.0001 {
        length = 1.0;
    }
    let d = d.map(|c| c / length);
    let left = cross(listener.up, listener.forward);
    let (mut x, mut y, mut z) = (dot(d, listener.forward), dot(d, left), dot(d, listener.up));
    let depth = if own { -distance } else { distance };
    if !own {
        (x, y, z) = (-x, -y, -z);
    }
    let fraction = (depth / cutoff.max(0.001)).clamp(-1.0, 1.0);
    let mut width = fraction.acos();
    if !own {
        width = finite(arc.radius).atan2(distance).max(width) * (1.0 - fraction.abs()).clamp(0.0, 1.0);
    }
    let angle = finite(y.atan2(x));
    let (mut start, mut end) = (angle - width, angle + width);
    if start < -TAU {
        start += TAU;
        end += TAU;
    } else if end > TAU {
        start -= TAU;
        end -= TAU;
    }
    let height = finite(z).abs().min(1.0);
    let fallback = 0.5 * height * if own { 1.0 + fraction.abs() } else { 1.0 - fraction.abs() };
    ReverbImage { start, end, pitch_factor: 1.0 - height, fallback }
}

/// A room's four post-reverb speaker gains (front left, front right, rear
/// left, rear right). With an `image` ([`room_targets_heard`]: Halo 3,
/// ODST and Reach) they are the image's measured gains
/// ([`ReverbImage::gains`]: each speaker's half-circle window overlapping
/// the image's arc, blended toward the nondirectional fallback gain by the
/// pitch factor; Reach `0x1405BEA60`, ODST `0x140788410`, Halo 3
/// `halo3.dll` `0x1801d9210`, h3-guardian-wet.md; a slot with no secondary
/// is [`ReverbImage::FULL`], unity). Every Halo 3, ODST and Reach slot
/// carries an image, and Halo CE, Halo 2 and the Wwise titles publish no
/// directional gains from here, so the arc path below is only a fallback
/// for a caller with no image: a slot heard through `arc` gets the overlap
/// of the arc the disc subtends around the listener with the same windows
/// (listener space, +x forward, +y left), divided by π; a room the listener
/// is in is heard all around: 1 everywhere. **\[inferred: no title reaches
/// this path, so no game rule stands behind it: the one caller
/// (`RoomSlots::publish`) gives Halo 2 `[1; 4]` without calling it,
/// Halo 3, ODST and Reach targets always carry an image
/// (`odst_room_targets`, `room_targets_heard`), Halo CE's selection has
/// no arcs (`select_ce`, and `update_ce` clears them), Halo 4 and H2AMP
/// publish aux sends instead, and Campaign Evolved and Halo 5 have no
/// environment reader; the arc is the disc's angular width
/// `2·atan(radius / horizontal distance)` about the direction to its
/// center, with no fallback blend\]**.
pub fn directional_gains(listener: &ListenerState, arc: Option<&SoundArc>, image: Option<&ReverbImage>) -> [f32; 4] {
    if let Some(image) = image {
        return image.gains();
    }
    let Some(arc) = arc else { return [1.0; 4] };
    let rel = [arc.center[0] - listener.position[0], arc.center[1] - listener.position[1], arc.center[2] - listener.position[2]];
    let left = cross(listener.up, listener.forward);
    let (x, y) = (dot(rel, listener.forward), dot(rel, left));
    let horizontal = (x * x + y * y).sqrt();
    if horizontal <= 1e-6 || !horizontal.is_finite() {
        // Over the disc's center: the far room is all around.
        return [1.0; 4];
    }
    let azimuth = y.atan2(x);
    let half = arc.radius.max(0.0).atan2(horizontal);
    let windows = [45f32, -45.0, 135.0, -135.0].map(f32::to_radians);
    windows.map(|c| {
        let mut d = (azimuth - c).rem_euclid(std::f32::consts::TAU);
        if d > std::f32::consts::PI {
            d = std::f32::consts::TAU - d;
        }
        // Arcs of half-widths `half` (≤ π/2) and π/2 about centers `d`
        // apart overlap by this much.
        let overlap = (half + std::f32::consts::FRAC_PI_2 - d).clamp(0.0, 2.0 * half.min(std::f32::consts::FRAC_PI_2));
        overlap / std::f32::consts::PI
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sound::sound_environment_definitions::{BackgroundSound, EnvironmentEntry, SelectedPalette, WwiseAux};

    fn target(looping: &str, gain: f32, interpolation_s: f32) -> AmbienceTarget {
        AmbienceTarget { looping: looping.into(), gain, interpolation_s, level: None }
    }

    /// research_w9 g1:260: Halo 2's slots publish unity on every speaker
    /// even with an arc (the MCC azimuth image drives nothing audible).
    #[test]
    fn halo2_rooms_are_nondirectional() {
        let mut t = room("hall");
        t.arc = Some(SoundArc { center: [10.0, 0.0, 0.0], radius: 1.0 });
        let listener = ListenerState { position: [0.0; 3], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], ..Default::default() };
        let mut h2 = RoomSlots::default();
        h2.update(GameId::Halo2, std::slice::from_ref(&t), 0.5);
        let Some(SoundOp::SetRooms { slots }) = h2.publish(GameId::Halo2, &listener, 500.0) else { panic!("rooms") };
        assert!(slots.iter().all(|s| s.directional == [1.0; 4]), "{slots:?}");
        // Another title with the same arc is directional.
        assert!(directional_gains(&listener, t.arc.as_ref(), None) != [1.0; 4]);
    }

    fn reach_target(looping: &str, scale: f32, level_db: f32, speed: f32) -> AmbienceTarget {
        AmbienceTarget { looping: looping.into(), gain: scale * db_to_amplitude(level_db), interpolation_s: 1.0 / speed, level: Some(AmbienceLevel { scale, level_db, speed }) }
    }

    fn reach_row(name: &str, cutoff: f32, scales: Option<[f32; 3]>, weather: Option<&str>) -> BackgroundSound {
        BackgroundSound {
            name: name.into(),
            looping: Some(format!("{name}_loop")),
            inside: None,
            cutoff_distance: cutoff,
            interpolation_speed: 0.0,
            scale_with_distance: cutoff > 0.0,
            scales,
            scale_with_weather: false,
            adjacent_scales: [false; 2],
            weather_sound: weather.map(str::to_owned),
            entry: None,
            exit: None,
        }
    }

    fn by_loop<'a>(t: &'a [AmbienceTarget], looping: &str) -> Option<&'a AmbienceTarget> {
        t.iter().find(|t| t.looping == looping)
    }

    /// research_w9 g0:71 (a), (b): the primary's level is 0 dB whatever
    /// the distance (distance 0 in `0x1401F4280`), the secondary's follows
    /// its distance; a zero cutoff is −64 dB in either slot.
    #[test]
    fn reach_primary_level_ignores_distance_and_zero_cutoff_is_the_floor() {
        let plan = EnvironmentPlan { game: Some(GameId::HaloReach), backgrounds: vec![reach_row("a", 2.0, None, None), reach_row("b", 2.0, None, None), reach_row("z", 0.0, None, None)], ..Default::default() };
        let arc = SoundArc { center: [0.0; 3], radius: 1.0 };
        let handoff = crate::sound::sound_environment_definitions::TransitionHandoff { index: 0, distance: 1.0, center: [0.0; 3], radius: 1.0 };
        let list = vec![SelectedPalette { palette: 0, distance: 0.0, arc: None }, SelectedPalette { palette: 1, distance: 1.0, arc: Some(arc) }];
        let selection = EnvironmentSelection { ambiences: list, transition: Some(handoff), ..Default::default() };
        let (t, _) = ambience_targets(GameId::HaloReach, &plan, &selection);
        let a = by_loop(&t, "a_loop").and_then(|t| t.level).unwrap();
        assert!(a.level_db.abs() < 1e-4, "primary: 0 dB at transition distance 1");
        let b = by_loop(&t, "b_loop").and_then(|t| t.level).unwrap();
        let expected = gain_to_db(ambience_gain(GameId::HaloReach, 2.0, 1.0));
        assert!((b.level_db - expected).abs() < 1e-4 && b.level_db < -1.0, "secondary: by its distance");
        assert!((a.speed - 0.5).abs() < 1e-6, "no interpolation time: two seconds");
        let zero = EnvironmentSelection { ambiences: vec![SelectedPalette { palette: 2, distance: 0.0, arc: None }], ..Default::default() };
        let (t, _) = ambience_targets(GameId::HaloReach, &plan, &zero);
        assert!((t[0].level.unwrap().level_db + 64.0).abs() < 1e-3, "zero cutoff: −64 dB");
    }

    /// (c) `0x1401EEA30`: portal → interior (primary) / exterior
    /// (secondary) by `smoothstep(clamp(d / cutoff))`; inside a sector the
    /// primary's distance is FLT_MAX (interior); no override: 1.
    #[test]
    fn reach_scales_blend_from_the_portal_scale() {
        let scales = Some([0.2, 0.6, 1.0]);
        assert_eq!(reach_ambience_scale(None, 4.0, 2.0, true), 1.0);
        assert!((reach_ambience_scale(scales, 4.0, 0.0, true) - 0.6).abs() < 1e-6, "at the transition: portal");
        assert!((reach_ambience_scale(scales, 4.0, 2.0, true) - 0.4).abs() < 1e-6, "halfway toward interior");
        assert!((reach_ambience_scale(scales, 4.0, 2.0, false) - 0.8).abs() < 1e-6, "halfway toward exterior");
        assert!((reach_ambience_scale(scales, 4.0, f32::MAX, true) - 0.2).abs() < 1e-6, "sector: interior");
        let plan = EnvironmentPlan { game: Some(GameId::HaloReach), backgrounds: vec![reach_row("a", 4.0, scales, None)], ..Default::default() };
        let sector = EnvironmentSelection { ambiences: vec![SelectedPalette { palette: 0, distance: 0.0, arc: None }], ..Default::default() };
        let (t, _) = ambience_targets(GameId::HaloReach, &plan, &sector);
        assert!((t[0].level.unwrap().scale - 0.2).abs() < 1e-6);
        // The cluster fallback (0x14015C460): d₁ is the nearest open
        // portal's distance, 2 here: halfway toward the interior.
        let cluster = EnvironmentSelection { reach_portal_distance: Some(2.0), ..sector };
        let (t, _) = ambience_targets(GameId::HaloReach, &plan, &cluster);
        assert!((t[0].level.unwrap().scale - 0.4).abs() < 1e-6);
    }

    /// (d) Two channels: the scale linear, the level linear in amplitude,
    /// both at `dt·speed`; a new loop starts at the full scale and −64 dB;
    /// an unmatched loop retires once its amplitude is under 1e-4.
    #[test]
    fn reach_channels_slew_apart_and_retire_on_amplitude() {
        let mut c = AmbienceController::default();
        let mut out = Vec::new();
        c.update(&[reach_target("x", 0.5, 0.0, 1.0)], None, 0.25, &mut out);
        let AmbienceEvent::Start { id, gain, .. } = out[0].clone() else { panic!("{out:?}") };
        let floor = crate::sound::sound_environment_definitions::AMBIENCE_FLOOR;
        let (scale, amp) = c.channels_of(id).unwrap();
        assert_eq!(scale, 0.5, "the full target scale at once");
        assert!((amp - (floor + 0.25)).abs() < 1e-6, "from −64 dB, slewed in the same update");
        assert!((gain - (floor + 0.25)).abs() < 1e-6, "the level alone: the scale is the sound's scale input (0x8331DB20)");
        // The scale target moves: linear at dt·speed, the amplitude too.
        out.clear();
        c.update(&[reach_target("x", 1.0, 0.0, 1.0)], None, 0.25, &mut out);
        let (scale, amp) = c.channels_of(id).unwrap();
        assert!((scale - 0.75).abs() < 1e-6 && (amp - (floor + 0.5)).abs() < 1e-6);
        // A level target of −6.0206 dB is amplitude 0.5: reached linearly.
        for _ in 0..4 {
            c.update(&[reach_target("x", 1.0, -6.0206, 1.0)], None, 0.25, &mut out);
        }
        let (_, amp) = c.channels_of(id).unwrap();
        assert!((amp - 0.5).abs() < 1e-4);
        // Unmatched: toward 0 at the stored speed (1/s): 0.25, then 0 → stop.
        out.clear();
        c.update(&[], None, 0.25, &mut out);
        assert!(!out.iter().any(|e| matches!(e, AmbienceEvent::Stop { .. })));
        out.clear();
        c.update(&[], None, 0.25, &mut out);
        assert!(out.iter().any(|e| matches!(e, AmbienceEvent::Stop { .. })), "{out:?}");
        assert_eq!(c.handles().count(), 0);
    }

    /// (e) The secondary is dropped when it is the primary's loop (no
    /// "louder wins"); its weather layer likewise.
    #[test]
    fn reach_drops_a_secondary_equal_to_the_primary() {
        let mut same = reach_row("a", 2.0, None, Some("rain"));
        same.name = "a2".into();
        let plan = EnvironmentPlan { game: Some(GameId::HaloReach), backgrounds: vec![reach_row("a", 2.0, None, Some("rain")), same], ..Default::default() };
        let list = vec![SelectedPalette { palette: 0, distance: 0.0, arc: None }, SelectedPalette { palette: 1, distance: 0.5, arc: None }];
        let selection = EnvironmentSelection { ambiences: list, ..Default::default() };
        let (t, _) = ambience_targets_with_weather(GameId::HaloReach, &plan, &selection, Some(1.0));
        assert_eq!(t.iter().map(|t| t.looping.as_str()).collect::<Vec<_>>(), vec!["a_loop", "rain"]);
        assert!(t[0].level.unwrap().level_db.abs() < 1e-4, "the primary's 0 dB, not the secondary's");
        // The controller keeps the first entry of a loop for Reach.
        let mut c = AmbienceController::default();
        let mut out = Vec::new();
        c.update(&[reach_target("x", 0.2, 0.0, 100.0), reach_target("x", 1.0, 0.0, 100.0)], None, 1.0, &mut out);
        let (id, _, _) = c.handles().next().unwrap();
        let (scale, _) = c.channels_of(id).unwrap();
        assert!((scale - 0.2).abs() < 1e-6, "first wins, not the louder");
    }

    /// Halo 3 / ODST (Ares `game_sound_update_background_sound`, the
    /// tail): an underwater listener's backgrounds take the propagation's
    /// ducking on their own gain (−3 dB ducked −6 is −9 dB), and the bed is
    /// added last at scale 1, its own gain, rate 1/s. Dry, nothing changes.
    #[test]
    fn halo3_propagation_ducks_and_adds_the_bed_last() {
        for game in [GameId::Halo3, GameId::Halo3Odst] {
            let plan = EnvironmentPlan { game: Some(game), backgrounds: vec![reach_row("a", 0.0, None, None)], ..Default::default() };
            let selection = EnvironmentSelection { ambiences: vec![SelectedPalette { palette: 0, distance: 0.0, arc: None }], ..Default::default() };
            let sgp = UnderwaterPropagation { background_sound: Some("under".into()), background_sound_gain_db: 0.0, environment_ducking_db: -6.0, ..Default::default() };
            let (dry, _) = ambience_targets_with_propagation(game, &plan, &selection, None, None);
            let (wet, _) = ambience_targets_with_propagation(game, &plan, &selection, None, Some(&sgp));
            assert_eq!(wet.len(), dry.len() + 1);
            let before = gain_to_db(by_loop(&dry, "a_loop").unwrap().gain);
            let after = gain_to_db(by_loop(&wet, "a_loop").unwrap().gain);
            assert!((after - (before - 6.0)).abs() < 1e-3, "{game:?}: {before} → {after}");
            let bed = wet.last().unwrap();
            assert_eq!((bed.looping.as_str(), bed.interpolation_s), ("under", 1.0));
            assert!((bed.gain - 1.0).abs() < 1e-6);
            // Halo 2 ignores the propagation.
            let (h2, _) = ambience_targets_with_propagation(GameId::Halo2, &plan, &selection, None, Some(&sgp));
            assert!(by_loop(&h2, "under").is_none());
        }
    }

    /// Ares `game_sound.cpp:4551-4568`: the underwater room goes first, the
    /// palette's first room keeps the second slot; dry or another title
    /// changes nothing.
    #[test]
    fn the_underwater_room_takes_the_first_slot() {
        let palette = vec![room("hall"), room("cave")];
        let RoomPreset::Classic(params) = room("underwater").preset else { panic!("classic") };
        let entry = EnvironmentEntry {
            name: "underwater propagation".into(),
            environment: Some("underwater".into()),
            room: Some(params),
            aux: None,
            cutoff_distance: 0.0,
            interpolation_speed: crate::sound::sound_environment_definitions::UNDERWATER_REVERB_SPEED,
            ce: None,
            forced_lowpass: None,
        };
        let wet = with_underwater_room(GameId::Halo3, Some(&entry), palette.clone());
        let keys: Vec<String> = wet.iter().map(|t| t.preset.key()).collect();
        assert_eq!(keys, ["underwater", "hall"]);
        assert!(wet[0].interpolation_s < 0.001);
        assert_eq!(with_underwater_room(GameId::Halo3, None, palette.clone()), palette);
        assert_eq!(with_underwater_room(GameId::Halo2, Some(&entry), palette.clone()), palette);
        // Reach 0x1401F49C0: the propagation's environment alone, 0.0001 s,
        // the full image; the palette is not published.
        let reach = with_underwater_room(GameId::HaloReach, Some(&entry), palette.clone());
        assert_eq!(reach.iter().map(|t| t.preset.key()).collect::<Vec<_>>(), ["underwater"]);
        assert_eq!((reach[0].interpolation_s, reach[0].image), (UNDERWATER_INTERPOLATION_S, Some(ReverbImage::FULL)));
        assert_eq!(with_underwater_room(GameId::HaloReach, None, palette.clone()), palette);
    }

    /// (f) While propagation is active: the bed first (scale 1, its gain,
    /// 30/s) and the ducking added to both slots' levels.
    #[test]
    fn reach_propagation_adds_the_bed_and_ducks() {
        let plan = EnvironmentPlan { game: Some(GameId::HaloReach), backgrounds: vec![reach_row("a", 2.0, None, None), reach_row("b", 2.0, None, None)], ..Default::default() };
        let list = vec![SelectedPalette { palette: 0, distance: 0.0, arc: None }, SelectedPalette { palette: 1, distance: 1.0, arc: None }];
        let selection = EnvironmentSelection { ambiences: list, ..Default::default() };
        let sgp = UnderwaterPropagation { background_sound: Some("under".into()), background_sound_gain_db: -3.0, environment_ducking_db: -12.0, ..Default::default() };
        let (dry, _) = ambience_targets_with_propagation(GameId::HaloReach, &plan, &selection, None, None);
        let (wet, _) = ambience_targets_with_propagation(GameId::HaloReach, &plan, &selection, None, Some(&sgp));
        assert_eq!(wet[0].level, Some(AmbienceLevel { scale: 1.0, level_db: -3.0, speed: 30.0 }));
        assert_eq!(wet[0].looping, "under");
        for name in ["a_loop", "b_loop"] {
            let d = by_loop(&dry, name).unwrap().level.unwrap().level_db;
            let w = by_loop(&wet, name).unwrap().level.unwrap().level_db;
            assert!((w - (d - 12.0)).abs() < 1e-4, "{name}: ducked");
        }
    }

    /// (g) The weather loop's scale is the slot's scale × the rain amount,
    /// present only over 1e-4.
    #[test]
    fn reach_weather_scales_the_slot_scale() {
        let plan = EnvironmentPlan { game: Some(GameId::HaloReach), backgrounds: vec![reach_row("a", 4.0, Some([0.2, 0.6, 1.0]), Some("rain"))], ..Default::default() };
        let selection = EnvironmentSelection { ambiences: vec![SelectedPalette { palette: 0, distance: 0.0, arc: None }], ..Default::default() };
        let (t, _) = ambience_targets_with_weather(GameId::HaloReach, &plan, &selection, Some(0.5));
        assert!((by_loop(&t, "rain").unwrap().level.unwrap().scale - 0.1).abs() < 1e-6);
        let (t, _) = ambience_targets_with_weather(GameId::HaloReach, &plan, &selection, Some(0.00005));
        assert!(by_loop(&t, "rain").is_none(), "a rate at or under 1e-4 plays no layer");
    }

    fn gains(c: &AmbienceController) -> Vec<(String, f32)> {
        c.handles().map(|(_, l, g)| (l.to_owned(), (g * 1000.0).round() / 1000.0)).collect()
    }

    #[test]
    fn a_background_ramps_in_and_out_on_one_handle() {
        // h2-camera.md: two-second default at half-second steps.
        let mut c = AmbienceController::default();
        let mut out = Vec::new();
        let t = [target("bigroom", 1.0, 2.0)];
        c.update(&t, None, 0.5, &mut out);
        assert!(matches!(&out[..], [AmbienceEvent::Start { gain, .. }] if *gain == 0.25), "{out:?}");
        for expected in [0.5, 0.75, 1.0] {
            out.clear();
            c.update(&t, None, 0.5, &mut out);
            assert!(matches!(&out[..], [AmbienceEvent::Gain { gain, ramp_ms, .. }] if *gain == expected && *ramp_ms == 500.0), "{out:?}");
        }
        out.clear();
        c.update(&t, None, 0.5, &mut out);
        assert!(out.is_empty(), "steady");
        // Unassigned: 0.75, 0.5, 0.25, 0 and the stop on the fourth step.
        for expected in [0.75, 0.5, 0.25] {
            out.clear();
            c.update(&[], None, 0.5, &mut out);
            assert!(matches!(&out[..], [AmbienceEvent::Gain { gain, .. }] if *gain == expected));
        }
        out.clear();
        c.update(&[], None, 0.5, &mut out);
        assert!(matches!(&out[..], [AmbienceEvent::Gain { gain, .. }, AmbienceEvent::Stop { inside: false, .. }] if *gain == 0.0), "{out:?}");
        assert_eq!(c.handles().count(), 0);
    }

    #[test]
    fn reach_outside_fades_eight_ticks_and_reentry_is_a_new_handle() {
        // reach-ambience-reentry.md: one-second interpolation, 125 ms ticks.
        let mut c = AmbienceController::default();
        let mut out = Vec::new();
        let t = [target("halo_ext", 1.0, 1.0)];
        for _ in 0..8 {
            c.update(&t, None, 0.125, &mut out);
        }
        let first = c.handles().next().map(|h| h.0);
        assert_eq!(gains(&c), vec![("halo_ext".to_owned(), 1.0)]);
        // A one-tick masked palette: 0.875, no stop, back to 1 on the same handle.
        out.clear();
        c.update(&[], None, 0.125, &mut out);
        assert_eq!(gains(&c), vec![("halo_ext".to_owned(), 0.875)]);
        c.update(&t, None, 0.125, &mut out);
        assert_eq!((c.handles().next().map(|h| h.0), gains(&c)), (first, vec![("halo_ext".to_owned(), 1.0)]));
        // Eight ticks outside: the stop mark on tick 8.
        for tick in 1..=8 {
            out.clear();
            c.update(&[], None, 0.125, &mut out);
            let stopped = out.iter().any(|e| matches!(e, AmbienceEvent::Stop { .. }));
            assert_eq!(stopped, tick == 8, "tick {tick}");
        }
        out.clear();
        c.update(&t, None, 0.125, &mut out);
        let AmbienceEvent::Start { id, gain, .. } = &out[0] else { panic!("{out:?}") };
        assert!(Some(*id) != first && *gain == 0.125, "a new handle ramping from zero");
    }

    #[test]
    fn same_loop_targets_collapse_and_keep_their_handle() {
        let mut c = AmbienceController::default();
        let mut out = Vec::new();
        c.update(&[target("halo_ext", 1.0, 1.0), target("riverworld", 0.9, 1.0), target("HALO_EXT", 0.5, 1.0)], None, 10.0, &mut out);
        assert_eq!(gains(&c), vec![("halo_ext".to_owned(), 1.0), ("riverworld".to_owned(), 0.9)]);
        let ids: Vec<u32> = c.handles().map(|h| h.0).collect();
        // The secondary's target changes: same handle, slewed.
        out.clear();
        c.update(&[target("halo_ext", 1.0, 1.0), target("riverworld", 0.5, 1.0)], None, 0.125, &mut out);
        assert_eq!(c.handles().map(|h| h.0).collect::<Vec<_>>(), ids);
        assert_eq!(gains(&c)[1].1, 0.775);
        assert!(!out.iter().any(|e| matches!(e, AmbienceEvent::Start { .. } | AmbienceEvent::Stop { .. })));
    }

    #[test]
    fn the_inside_layer_is_its_own_slot() {
        let mut c = AmbienceController::default();
        let mut out = Vec::new();
        let bg = [target("bg", 1.0, 2.0)];
        c.update(&bg, Some("a"), 0.5, &mut out);
        assert!(out.iter().any(|e| matches!(e, AmbienceEvent::Start { inside: true, looping, gain, .. } if looping == "a" && *gain == 1.0)));
        out.clear();
        c.update(&bg, Some("a"), 0.5, &mut out);
        assert!(!out.iter().any(|e| matches!(e, AmbienceEvent::Start { .. } | AmbienceEvent::Stop { .. })));
        // A → B: stop A and start B in the same pass; the background stays.
        out.clear();
        c.update(&bg, Some("b"), 0.5, &mut out);
        let kinds: Vec<_> = out.iter().filter(|e| !matches!(e, AmbienceEvent::Gain { .. })).cloned().collect();
        assert!(matches!(&kinds[..], [AmbienceEvent::Stop { inside: true, .. }, AmbienceEvent::Start { inside: true, .. }]), "{kinds:?}");
        assert_eq!(c.handles().count(), 1);
    }

    fn room(name: &str) -> RoomTarget {
        let params = RoomParams {
            environment: name.into(),
            room_db: 0.0,
            room_hf_db: 0.0,
            decay_time_s: 1.0,
            decay_hf_ratio: 1.0,
            reflections_db: 0.0,
            reflections_delay_s: 0.0,
            reverb_db: 0.0,
            reverb_delay_s: 0.0,
            diffusion: 1.0,
            density: 1.0,
            hf_reference_hz: 5000.0,
            transition_ms: 500.0,
        };
        RoomTarget { preset: RoomPreset::Classic(params), interpolation_s: 0.5, arc: None, image: None, ce: None }
    }

    fn slot_view(s: &RoomSlots) -> Vec<(Option<String>, f32)> {
        s.slots.iter().map(|s| (s.preset.as_ref().map(RoomPreset::key), (s.gain * 1000.0).round() / 1000.0)).collect()
    }

    #[test]
    fn slots_match_by_identity_and_wait_for_a_free_slot() {
        // acoustic-dsp.md §3: dt .125, interpolation .5.
        let mut s = RoomSlots::default();
        let (one, two, three) = (room("1"), room("2"), room("3"));
        let k = |n: &str| Some(n.to_owned());
        s.update(GameId::HaloReach, &[one.clone(), two.clone()], 0.125);
        assert_eq!(slot_view(&s), vec![(k("1"), 0.25), (k("2"), 0.25)]);
        s.update(GameId::HaloReach, &[two.clone(), one], 0.125);
        assert_eq!(slot_view(&s), vec![(k("1"), 0.5), (k("2"), 0.5)], "reordering keeps the slots");
        s.update(GameId::HaloReach, std::slice::from_ref(&two), 0.125);
        assert_eq!(slot_view(&s), vec![(k("1"), 0.25), (k("2"), 0.75)]);
        s.update(GameId::HaloReach, &[two.clone(), three.clone()], 0.125);
        assert_eq!(slot_view(&s), vec![(k("1"), 0.0), (k("2"), 1.0)], "3 waits while 1 fades");
        s.update(GameId::HaloReach, &[two.clone(), three], 0.125);
        assert_eq!(slot_view(&s), vec![(k("3"), 0.25), (k("2"), 1.0)]);
        // Nothing selected (outside): both fade over their own times.
        for _ in 0..8 {
            s.update(GameId::HaloReach, &[], 0.125);
        }
        assert!(!s.active());
    }

    /// `halo2_tag_test` `0x430E40`: each target in turn takes the unclaimed
    /// slot holding its environment, else the *last* unclaimed slot at
    /// weight ≤ 0.001, so a new environment can take a silent slot that a
    /// later target's environment still holds.
    #[test]
    fn halo2_slots_claim_target_by_target_and_take_the_last_free_one() {
        let mut s = RoomSlots::default();
        let (a, c) = (room("a"), room("c"));
        let k = |n: &str| Some(n.to_owned());
        s.update(GameId::Halo2, std::slice::from_ref(&a), 0.125);
        assert_eq!(slot_view(&s), vec![(None, 0.0), (k("a"), 0.25)], "the last free slot is taken");
        for _ in 0..3 {
            s.update(GameId::Halo2, std::slice::from_ref(&a), 0.125);
        }
        for _ in 0..4 {
            s.update(GameId::Halo2, &[], 0.125);
        }
        assert_eq!(slot_view(&s), vec![(None, 0.0), (k("a"), 0.0)]);
        // `c` scans first: slot 1 still holds `a` but is free, and is the
        // last free slot; `a` then takes slot 0.
        s.update(GameId::Halo2, &[c, a], 0.125);
        assert_eq!(slot_view(&s), vec![(k("a"), 0.25), (k("c"), 0.25)]);
    }

    #[test]
    fn two_slots_may_hold_the_same_environment() {
        // reach-reverb-device.md: portal 1 publishes `mountains` twice.
        let mut s = RoomSlots::default();
        let arc = SoundArc { center: [5.0, 5.0, 0.0], radius: 1.0 };
        let secondary = RoomTarget { arc: Some(arc), ..room("mountains") };
        s.update(GameId::HaloReach, &[room("mountains"), secondary], 0.125);
        assert_eq!(slot_view(&s), vec![(Some("mountains".into()), 0.25), (Some("mountains".into()), 0.25)]);
        let listener = ListenerState::default();
        let Some(SoundOp::SetRooms { slots }) = s.publish(GameId::HaloReach, &listener, 125.0) else { panic!() };
        assert_eq!(slots[0].directional, [1.0; 4]);
        assert_ne!(slots[0].directional, slots[1].directional, "the secondary is directional");
        assert!(s.publish(GameId::HaloReach, &listener, 125.0).is_none(), "unchanged: nothing published");
    }

    /// `halo3.dll` `0x1800aa580` (h3-guardian-wet.md: 1 → .75 → .5 → .25
    /// → 0): a new target takes the last free slot, as ODST's.
    #[test]
    fn halo3_slots_move_in_fifty_millisecond_updates() {
        let mut s = RoomSlots::default();
        let hallway = RoomTarget { interpolation_s: 0.2, ..room("hallway") };
        s.update(GameId::Halo3, std::slice::from_ref(&hallway), 0.2);
        assert_eq!(slot_view(&s)[1].1, 1.0);
        assert_eq!(slot_view(&s)[0], (None, 0.0), "the last free slot is taken");
        let mut seen = Vec::new();
        for _ in 0..4 {
            s.update(GameId::Halo3, &[], 0.05);
            seen.push(slot_view(&s)[1].1);
        }
        assert_eq!(seen, vec![0.75, 0.5, 0.25, 0.0]);
        // Less than one update's time moves nothing, claims included.
        s.update(GameId::Halo3, std::slice::from_ref(&hallway), 0.03);
        assert_eq!(slot_view(&s)[1].1, 0.0);
        s.update(GameId::Halo3, std::slice::from_ref(&hallway), 0.03);
        assert_eq!(slot_view(&s)[1].1, 0.25);
    }

    /// Halo 3's directional reverb (`halo3.dll` `0x180159f0c` image,
    /// `0x1800aa580` slew, `0x1801d9210` gains): the targets carry ODST's
    /// image, and a listener above the disc's level hears the blend toward
    /// the nondirectional fallback gain, not the bare window overlap.
    #[test]
    fn halo3_rooms_blend_toward_the_nondirectional_gain() {
        let entry = |name: &str| EnvironmentEntry { name: name.into(), environment: Some(name.into()), room: match room(name).preset { RoomPreset::Classic(r) => Some(r), _ => None }, aux: None, cutoff_distance: 5.0, interpolation_speed: 2.0, ce: None, forced_lowpass: None };
        let plan = EnvironmentPlan { game: Some(GameId::Halo3), environments: vec![entry("jungle"), entry("hallway")], ..Default::default() };
        // The disc ahead and below: |z| of the unit vector is 0.6.
        let arc = SoundArc { center: [4.0, 0.0, -3.0], radius: 1.0 };
        let selection = EnvironmentSelection { reverbs: vec![SelectedPalette { palette: 0, distance: 0.0, arc: None }, SelectedPalette { palette: 1, distance: 1.0, arc: Some(arc) }], ..Default::default() };
        let listener = ListenerState { position: [0.0; 3], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], ..Default::default() };
        let h3 = room_targets_heard(GameId::Halo3, &plan, &selection, &listener);
        let odst = room_targets_heard(GameId::Halo3Odst, &plan, &selection, &listener);
        assert_eq!(h3, odst, "the same image construction");
        let image = h3[1].image.expect("the secondary is imaged");
        assert!((image.pitch_factor - 0.4).abs() < 1e-5, "{image:?}");
        // fallback = 0.5·(1 − |f|)·|z| with f = 1/5.
        assert!((image.fallback - 0.5 * 0.8 * 0.6).abs() < 1e-5, "{image:?}");
        let blended = directional_gains(&listener, h3[1].arc.as_ref(), Some(&image));
        let bare = ReverbImage { pitch_factor: 1.0, fallback: 0.0, ..image }.gains();
        for (g, b) in blended.iter().zip(bare) {
            assert!((g - (image.fallback + (b - image.fallback) * image.pitch_factor)).abs() < 1e-5, "{blended:?} {bare:?}");
        }
        assert!(blended.iter().zip(bare).any(|(g, b)| (g - b).abs() > 0.05), "the blend changes the gains: {blended:?} {bare:?}");
        // The slots publish the slewed image's gains.
        let mut s = RoomSlots::default();
        s.update(GameId::Halo3, &h3, 5.0);
        let Some(SoundOp::SetRooms { slots }) = s.publish(GameId::Halo3, &listener, 50.0) else { panic!("rooms") };
        let held = slots.iter().find(|x| x.room.as_ref().is_some_and(|r| r.environment == "hallway")).expect("hallway slot");
        for (g, b) in held.directional.iter().zip(blended) {
            assert!((g - b).abs() < 1e-4, "{:?} {blended:?}", held.directional);
        }
    }

    /// odst-reverb-handoff.md: city enters slot 1 (the last free slot)
    /// while slot 0 stays silent; the hallway then takes slot 0.
    #[test]
    fn odst_targets_take_the_last_free_slot() {
        let mut s = RoomSlots::default();
        let city = RoomTarget { interpolation_s: 1.0, ..room("city") };
        let hallway = RoomTarget { interpolation_s: 1.0, ..room("hallway") };
        s.update(GameId::Halo3Odst, std::slice::from_ref(&city), 0.03);
        assert_eq!(slot_view(&s), vec![(None, 0.0), (None, 0.0)], "nothing between 50 ms updates");
        s.update(GameId::Halo3Odst, std::slice::from_ref(&city), 0.02);
        assert_eq!(slot_view(&s), vec![(None, 0.0), (Some("city".into()), 0.05)]);
        s.update(GameId::Halo3Odst, &[city.clone(), hallway], 0.05);
        assert_eq!(slot_view(&s), vec![(Some("hallway".into()), 0.05), (Some("city".into()), 0.1)]);
    }

    /// `0x14033AF90`: a claimed slot's arc angles move by at most π·dt·speed
    /// and its pitch factor and fallback by dt·speed; a slot at weight ≤ 0.001
    /// takes the target's angles at once.
    #[test]
    fn odst_slot_images_slew() {
        use std::f32::consts::PI;
        let first = ReverbImage { start: -0.5, end: 0.5, pitch_factor: 1.0, fallback: 0.0 };
        let second = ReverbImage { start: 1.5, end: 2.5, pitch_factor: 0.0, fallback: 1.0 };
        let target = |image| RoomTarget { interpolation_s: 0.5, image: Some(image), ..room("hallway") };
        let mut s = RoomSlots::default();
        s.update(GameId::Halo3Odst, &[target(first)], 0.05);
        let slot = &s.slots[1];
        assert_eq!((slot.image.map(|i| (i.start, i.end)), (slot.gain * 1000.0).round()), (Some((-0.5, 0.5)), 100.0), "a free slot snaps its angles");
        // pitch factor and fallback slew from the slot's zeroed fields.
        assert!((slot.image.unwrap().pitch_factor - 0.1).abs() < 1e-6);
        s.update(GameId::Halo3Odst, &[target(second)], 0.05);
        let image = s.slots[1].image.unwrap();
        let step = 0.05 / 0.5;
        assert!((image.start - (-0.5 + PI * step)).abs() < 1e-5 && (image.end - (0.5 + PI * step)).abs() < 1e-5, "{image:?}");
        assert!(image.pitch_factor.abs() < 1e-5 && (image.fallback - step).abs() < 1e-5, "{image:?}");
        for _ in 0..20 {
            s.update(GameId::Halo3Odst, &[target(second)], 0.05);
        }
        assert_eq!(s.slots[1].image, Some(second));
        assert_eq!(s.slots[1].gain, 1.0);
        // Unclaimed: the weight falls by dt / interpolation, the image stays.
        s.update(GameId::Halo3Odst, &[], 0.05);
        assert!((s.slots[1].gain - 0.9).abs() < 1e-6 && s.slots[1].image == Some(second));
    }

    /// `0x1404B28F0`: the own room with no disc is heard all around, a
    /// neighbour beyond its cutoff not at all; within the cutoff a
    /// neighbour's disc ahead is loudest in front.
    #[test]
    fn odst_images() {
        let listener = ListenerState::default();
        assert!(odst_reverb_image(&listener, None, 0.0, 5.0, true).gains().iter().all(|g| (g - 1.0).abs() < 1e-5));
        let arc = SoundArc { center: [2.0, 0.0, 0.0], radius: 1.0 };
        assert_eq!(odst_reverb_image(&listener, Some(&arc), 6.0, 5.0, false).gains(), [0.0; 4], "beyond the cutoff");
        let near = odst_reverb_image(&listener, Some(&arc), 1.0, 5.0, false).gains();
        assert!(near[0] > near[2] && (near[0] - near[1]).abs() < 1e-5, "{near:?}");
        let own = odst_reverb_image(&listener, Some(&arc), 1.0, 5.0, true).gains();
        assert!(own[2] > own[0], "the own room points away from the disc: {own:?}");
        let entry = EnvironmentEntry { name: "b".into(), environment: Some("b".into()), room: match room("b").preset { RoomPreset::Classic(r) => Some(r), _ => None }, aux: None, cutoff_distance: 5.0, interpolation_speed: 2.0, ce: None, forced_lowpass: None };
        let plan = EnvironmentPlan { game: Some(GameId::Halo3Odst), environments: vec![entry.clone(), entry], ..Default::default() };
        let selection = EnvironmentSelection { reverbs: vec![SelectedPalette { palette: 0, distance: 0.0, arc: None }, SelectedPalette { palette: 1, distance: 1.0, arc: Some(arc) }], ..Default::default() };
        let targets = room_targets_heard(GameId::Halo3Odst, &plan, &selection, &listener);
        assert_eq!(targets.iter().map(|t| t.image.map(|i| i.gains())).collect::<Vec<_>>(), vec![Some(own), Some(near)]);
    }

    /// ODST `0x1404B63B0` / Halo 3 `0x18015ACE8`: each target is imaged
    /// through its own portal; only a first target with none takes the
    /// second's. A listener whose cluster has no palette hears its first
    /// palette through a disc behind it and its second through one ahead:
    /// each image is its own disc's.
    #[test]
    fn each_room_target_is_imaged_through_its_own_portal() {
        let entry = EnvironmentEntry { name: "b".into(), environment: Some("b".into()), room: match room("b").preset { RoomPreset::Classic(r) => Some(r), _ => None }, aux: None, cutoff_distance: 5.0, interpolation_speed: 2.0, ce: None, forced_lowpass: None };
        let listener = ListenerState::default();
        let behind = SoundArc { center: [-2.0, 0.0, 0.0], radius: 1.0 };
        let ahead = SoundArc { center: [2.0, 0.0, 0.0], radius: 1.0 };
        let selection = EnvironmentSelection { reverbs: vec![SelectedPalette { palette: 0, distance: 1.0, arc: Some(behind) }, SelectedPalette { palette: 1, distance: 2.0, arc: Some(ahead) }], ..Default::default() };
        for game in [GameId::Halo3, GameId::Halo3Odst] {
            let plan = EnvironmentPlan { game: Some(game), environments: vec![entry.clone(), entry.clone()], ..Default::default() };
            let targets = room_targets_heard(game, &plan, &selection, &listener);
            let images: Vec<_> = targets.iter().map(|t| t.image.expect("imaged")).collect();
            assert_eq!(images[0], odst_reverb_image(&listener, Some(&behind), 1.0, 5.0, false), "{game:?}: the first target's own disc");
            assert_eq!(images[1], odst_reverb_image(&listener, Some(&ahead), 2.0, 5.0, false), "{game:?}");
            let first = images[0].gains();
            assert!(first[2] > first[0], "{game:?}: heard from behind: {first:?}");
        }
    }

    #[test]
    fn wwise_slots_publish_ordered_send_rows() {
        let aux = |bus: u32| RoomTarget { preset: RoomPreset::Aux { bus, wet: 1.0, player_wet: 0.3, environment: format!("env\\{bus}") }, interpolation_s: 1.0, arc: None, image: None, ce: None };
        let mut s = RoomSlots::default();
        let listener = ListenerState::default();
        // valhalla-rooms.md: hallway 0.25 → 1 over four 0.25 s updates.
        for _ in 0..4 {
            s.update(GameId::Halo4, &[aux(632_662_379)], 0.25);
        }
        assert_eq!(s.publish(GameId::Halo4, &listener, 250.0), Some(SoundOp::SetAuxSends { owner: None, sends: vec![(632_662_379, 1.0)] }));
        // Half-open takes the other slot; the hallway fades.
        s.update(GameId::Halo4, &[aux(1_094_293_695)], 0.25);
        assert_eq!(s.publish(GameId::Halo4, &listener, 250.0), Some(SoundOp::SetAuxSends { owner: None, sends: vec![(632_662_379, 0.75), (1_094_293_695, 0.25)] }));
    }

    /// h2amp-relic-emitter-refresh.md: the shared list goes out on every
    /// update, changed or not, as that update's emitter refresh (H2AMP
    /// `0x1403473ba`): an emitter that wakes after the fade settled is
    /// refreshed at the next update. The classic titles still publish
    /// only changes.
    #[test]
    fn wwise_rows_are_published_every_update() {
        let hallway = RoomTarget { preset: RoomPreset::Aux { bus: 4_078_223_070, wet: 1.0, player_wet: 0.3, environment: "env\\hallway".into() }, interpolation_s: 2.0, arc: None, image: None, ce: None };
        let listener = ListenerState::default();
        for game in [GameId::Halo2Amp, GameId::Halo4] {
            let mut s = RoomSlots::default();
            for _ in 0..4 {
                s.update(game, std::slice::from_ref(&hallway), 0.5);
            }
            let first = s.publish(game, &listener, 500.0);
            assert_eq!(first, Some(SoundOp::SetAuxSends { owner: None, sends: vec![(4_078_223_070, 1.0)] }), "{game:?}");
            s.update(game, std::slice::from_ref(&hallway), 0.5);
            assert_eq!(s.publish(game, &listener, 500.0), first, "{game:?}: unchanged rows are the next refresh");
        }
    }

    /// grind-post.md #5, h2amp-rooms.md: two environment tags on one bus
    /// are two slots (two rows into one mixer), not one keyed by the bus.
    #[test]
    fn two_environments_on_one_bus_keep_two_slots() {
        let on = |environment: &str| RoomTarget { preset: RoomPreset::Aux { bus: 7, wet: 1.0, player_wet: 0.3, environment: environment.into() }, interpolation_s: 1.0, arc: None, image: None, ce: None };
        assert_ne!(on("env\\a").preset.key(), on("env\\b").preset.key());
        let mut s = RoomSlots::default();
        let listener = ListenerState::default();
        for _ in 0..4 {
            s.update(GameId::Halo4, &[on("env\\a")], 0.25);
        }
        s.update(GameId::Halo4, &[on("env\\b")], 0.25);
        let Some(SoundOp::SetAuxSends { sends, .. }) = s.publish(GameId::Halo4, &listener, 250.0) else { panic!("rows") };
        assert_eq!(sends.len(), 2, "{sends:?}");
        assert!(sends.iter().all(|(bus, _)| *bus == 7));
    }

    #[test]
    fn halo_ce_copies_its_one_environment() {
        let mut s = RoomSlots::default();
        s.update(GameId::HaloCe, &[room("a")], 0.0);
        assert_eq!(slot_view(&s), vec![(Some("a".into()), 1.0), (None, 0.0)]);
        s.update(GameId::HaloCe, &[room("b")], 0.0);
        assert_eq!(slot_view(&s)[0], (Some("b".into()), 1.0));
        s.update(GameId::HaloCe, &[], 0.0);
        assert!(!s.active());
    }

    fn ce_target(name: &str, room_intensity: f32, underwater: bool) -> RoomTarget {
        let mut block = CeSoundEnvironment::DEFAULT;
        block.values[0] = room_intensity;
        RoomTarget { ce: Some(CeRoomTarget { block, underwater }), ..room(name) }
    }

    fn ce_room(s: &RoomSlots) -> f32 {
        match &s.slots[0].preset {
            Some(RoomPreset::Classic(r)) => r.room_db,
            _ => f32::NAN,
        }
    }

    /// Each map starts at the default block, dry (`0x4BCBC0`), and the first
    /// run comes once a 33 ms period has passed (`0x5394D0`): a dry first
    /// winner is stepped toward from the default, not copied; an underwater
    /// one is a mode change and is copied.
    #[test]
    fn halo_ce_starts_from_the_default_block_dry() {
        let mut s = RoomSlots::default();
        s.update(GameId::HaloCe, &[ce_target("mountains", 0.5, false)], 0.0);
        assert_eq!(s.slots[0].gain, 0.0, "no run before a full period");
        assert!(s.slots[0].preset.is_none());
        s.update(GameId::HaloCe, &[ce_target("mountains", 0.5, false)], 0.02);
        assert_eq!(s.slots[0].gain, 0.0);
        s.update(GameId::HaloCe, &[ce_target("mountains", 0.5, false)], 0.02);
        assert!((ce_room(&s) - -96.4).abs() < 0.011, "one step up from the default: {}", ce_room(&s));
        assert_eq!(s.slots[0].gain, 1.0);
        assert_eq!(s.slots[0].preset.as_ref().map(RoomPreset::key), Some("mountains".into()));

        let mut s = RoomSlots::default();
        s.update(GameId::HaloCe, &[ce_target("underwater", 0.5, true)], 0.0);
        assert_eq!(s.slots[0].gain, 0.0);
        s.update(GameId::HaloCe, &[ce_target("underwater", 0.5, true)], 0.04);
        assert_eq!((ce_room(&s), s.slots[0].gain), (-40.0, 1.0), "a mode change from dry copies");

        // No winner at the start: the default block, silent.
        let mut s = RoomSlots::default();
        s.update(GameId::HaloCe, &[], 0.04);
        assert!(!s.active());
    }

    /// `0x4B4A30`: an unchanged mode steps (room intensity by 0.03, i.e.
    /// 3.6 dB, per 33 ms update); a mode change copies; no winner steps to
    /// the default block and then goes silent.
    #[test]
    fn halo_ce_steps_its_environment_and_copies_on_a_mode_change() {
        let mut s = RoomSlots::default();
        // From the start-of-map default (intensity 0) to 0.5: 17 updates.
        for _ in 0..17 {
            s.update(GameId::HaloCe, &[ce_target("mountains", 0.5, false)], 0.04);
        }
        assert_eq!((ce_room(&s), s.slots[0].gain), (-40.0, 1.0));
        // Less than one update's time: nothing moves.
        s.update(GameId::HaloCe, &[ce_target("cave", 0.8, false)], 0.02);
        assert_eq!(ce_room(&s), -40.0);
        s.update(GameId::HaloCe, &[ce_target("cave", 0.8, false)], 0.02);
        assert!((ce_room(&s) - -36.4).abs() < 0.011, "one bounded step: {}", ce_room(&s));
        // A long frame is still one update (no catching up).
        s.update(GameId::HaloCe, &[ce_target("cave", 0.8, false)], 0.5);
        assert!((ce_room(&s) - -32.8).abs() < 0.011, "{}", ce_room(&s));
        assert_eq!(s.slots[0].preset.as_ref().map(RoomPreset::key), Some("cave".into()));
        // Entering water: the mode changes, the block is copied.
        s.update(GameId::HaloCe, &[ce_target("underwater", 0.1, true)], 0.04);
        assert!((ce_room(&s) - -88.0).abs() < 0.011, "{}", ce_room(&s));
        // Leaving water with no winner: a mode change again, the default at once.
        s.update(GameId::HaloCe, &[], 0.04);
        assert_eq!((ce_room(&s), s.slots[0].gain), (-100.0, 0.0));
        // No winner in the same (dry) mode: steps down, audible until it lands.
        s.update(GameId::HaloCe, &[ce_target("cave", 0.06, false)], 0.04);
        assert!((ce_room(&s) - -96.4).abs() < 0.011);
        s.update(GameId::HaloCe, &[ce_target("cave", 0.06, false)], 0.04);
        assert!((ce_room(&s) - -92.8).abs() < 0.011);
        s.update(GameId::HaloCe, &[], 0.04);
        assert_eq!(s.slots[0].gain, 1.0);
        s.update(GameId::HaloCe, &[], 0.04);
        assert_eq!((ce_room(&s), s.slots[0].gain), (-100.0, 0.0));
    }

    fn reach_filter_plan(cutoff: f32) -> EnvironmentPlan {
        let entry = |name: &str, forced: Option<FilterPair>| EnvironmentEntry {
            name: name.into(),
            environment: Some(name.into()),
            room: None,
            aux: None,
            cutoff_distance: cutoff,
            interpolation_speed: 1.0,
            ce: None,
            forced_lowpass: forced,
        };
        EnvironmentPlan {
            game: Some(GameId::HaloReach),
            environments: vec![entry("mountains", None), entry("space", Some(FilterPair { cutoff_hz: 500.0, gain_db: 0.0 })), entry("underwater", None)],
            ..Default::default()
        }
    }

    fn reverbs(list: &[(u16, f32, bool)]) -> EnvironmentSelection {
        let arc = SoundArc { center: [0.0; 3], radius: 1.0 };
        EnvironmentSelection { reverbs: list.iter().map(|&(palette, distance, disc)| SelectedPalette { palette, distance, arc: disc.then_some(arc) }).collect(), ..Default::default() }
    }

    fn near_pairs(a: FilterPairs, b: [f32; 4]) {
        assert!(a.values().iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3), "{:?} vs {b:?}", a.values());
    }

    /// reach-reverb-device.md: `space`'s 500 Hz / 0 dB on the secondary,
    /// blended by `1 − d / (cutoff + .0001)` over the fallback pairs.
    #[test]
    fn reach_forced_filter_blends_by_the_secondary_distance() {
        let plan = reach_filter_plan(2.0);
        // w = 0.8125: d = 0.1875 · 2.0001.
        let selection = reverbs(&[(0, 0.0, false), (1, 0.1875 * 2.0001, true)]);
        let t = reach_filter_targets(&plan, &selection, None, 1);
        near_pairs(t.pairs, [593.75, -1.125, 500.0, -1.875]);
        assert!(!t.forced && (t.interpolation_s - 1.0).abs() < 1e-6, "the primary's time and flag");
        // Two windows restore the defaults.
        near_pairs(reach_filter_targets(&plan, &selection, None, 2).pairs, FilterPairs::FALLBACK.values());
        // Beyond the secondary's cutoff it adds nothing; at the disc all of it.
        near_pairs(reach_filter_targets(&plan, &reverbs(&[(0, 0.0, false), (1, 5.0, true)]), None, 1).pairs, FilterPairs::FALLBACK.values());
        near_pairs(reach_filter_targets(&plan, &reverbs(&[(0, 0.0, false), (1, 0.0, true)]), None, 1).pairs, [500.0, 0.0, 500.0, 0.0]);
        // A forcing primary sets both pairs.
        let t = reach_filter_targets(&plan, &reverbs(&[(1, 0.0, false)]), None, 1);
        assert!(t.forced);
        near_pairs(t.pairs, [500.0, 0.0, 500.0, 0.0]);
        // A `sound_mix` replaces the fallback.
        let mix = FilterPairs::from_values([2000.0, -3.0, 800.0, -5.0]);
        let with_mix = EnvironmentPlan { mix_filters: Some(mix), ..plan.clone() };
        near_pairs(reach_filter_targets(&with_mix, &reverbs(&[(0, 0.0, false)]), None, 1).pairs, mix.values());
        // The single-window underwater environment decides alone, at once.
        let water = plan.environments[2].clone();
        let t = reach_filter_targets(&plan, &selection, Some(&water), 1);
        assert_eq!((t.pairs, t.interpolation_s), (FilterPairs::FALLBACK, 0.0001));
    }

    /// `0x1400C6260`: cutoffs move by octaves (`2^±step`), gains by `64·step`
    /// dB, `step = dt / interpolation`.
    #[test]
    fn reach_filters_slew_in_octaves_and_decibels() {
        let target = FilterTargets { pairs: FilterPairs::from_values([593.75, -1.125, 500.0, -1.875]), forced: false, interpolation_s: 1.0 };
        let mut f = FilterSlew::default();
        assert!(f.update(&target, 0.125));
        let step = 0.125f32;
        let expected = [(1000.0 * (-step).exp2()).max(593.75), (-6.0 + 64.0 * step).min(-1.125), 500.0, (-10.0 + 64.0 * step).min(-1.875)];
        near_pairs(f.pairs, expected);
        assert!((f.pairs.obstruction.cutoff_hz - 917.004).abs() < 1e-2, "an eighth of an octave, not linear Hz");
        for _ in 0..10 {
            f.update(&target, 0.125);
        }
        near_pairs(f.pairs, target.pairs.values());
        assert!(!f.update(&target, 0.125), "settled");
        // No time, no movement; the underwater interpolation jumps.
        let jump = FilterTargets { interpolation_s: 0.0001, ..target };
        let mut g = FilterSlew::default();
        assert!(!g.update(&jump, 0.0));
        g.update(&jump, 0.125);
        near_pairs(g.pairs, target.pairs.values());
    }

    #[test]
    fn directional_windows() {
        let listener = ListenerState::default();
        // A wide disc straight ahead: the front windows hear most of it.
        let g = directional_gains(&listener, Some(&SoundArc { center: [1.0, 0.0, 0.0], radius: 1000.0 }), None);
        assert!((g[0] - 0.75).abs() < 1e-3 && (g[1] - 0.75).abs() < 1e-3, "{g:?}");
        assert!((g[2] - 0.25).abs() < 1e-3 && (g[3] - 0.25).abs() < 1e-3, "{g:?}");
        // To the left: front-left and rear-left.
        let g = directional_gains(&listener, Some(&SoundArc { center: [0.0, 10.0, 0.0], radius: 1.0 }), None);
        assert!(g[0] > 0.0 && g[2] > 0.0 && g[1] == 0.0 && g[3] == 0.0, "{g:?}");
        assert_eq!(directional_gains(&listener, None, None), [1.0; 4]);
    }

    /// Reach's slots publish their measured images' gains (acoustic-dsp.md
    /// §3, `0x1405BEA60` via `reach_reverb_images`): with a secondary heard
    /// through a disc ahead, the secondary is loud in front and the primary
    /// behind; the other titles keep the arc approximation.
    #[test]
    fn reach_slots_publish_their_images() {
        let entry = |name: &str, cutoff: f32| EnvironmentEntry { name: name.into(), environment: Some(name.into()), room: match room(name).preset { RoomPreset::Classic(r) => Some(r), _ => None }, aux: None, cutoff_distance: cutoff, interpolation_speed: 8.0, ce: None, forced_lowpass: None };
        let plan = EnvironmentPlan { game: Some(GameId::HaloReach), environments: vec![entry("inside", 0.0), entry("outside", 2.0)], ..Default::default() };
        let arc = SoundArc { center: [2.0, 0.0, 0.0], radius: 1.0 };
        let selection = EnvironmentSelection { reverbs: vec![SelectedPalette { palette: 0, distance: 0.0, arc: None }, SelectedPalette { palette: 1, distance: 0.5, arc: Some(arc) }], ..Default::default() };
        let listener = ListenerState::default();
        let targets = room_targets_heard(GameId::HaloReach, &plan, &selection, &listener);
        let images = reach_reverb_images(GameId::HaloReach, &plan, &selection, &listener);
        assert_eq!(targets.iter().map(|t| t.image).collect::<Vec<_>>(), images.iter().copied().map(Some).collect::<Vec<_>>());
        let mut s = RoomSlots::default();
        s.update(GameId::HaloReach, &targets, 1.0);
        let Some(SoundOp::SetRooms { slots }) = s.publish(GameId::HaloReach, &listener, 125.0) else { panic!() };
        assert_eq!(slots[0].directional, images[0].gains());
        assert_eq!(slots[1].directional, images[1].gains());
        assert!(slots[1].directional[0] > slots[1].directional[2], "the secondary is ahead");
        assert!(slots[0].directional[2] > slots[0].directional[0], "the primary points away from the disc");
        // Halo 3: ODST's image (`halo3.dll` `0x180159f0c`).
        let h3 = room_targets_heard(GameId::Halo3, &plan, &selection, &listener);
        assert!(h3.iter().all(|t| t.image.is_some()));
        // A Reach selection with no secondary images every slot in full.
        let alone = EnvironmentSelection { reverbs: vec![SelectedPalette { palette: 0, distance: 0.0, arc: None }], ..Default::default() };
        let full = room_targets_heard(GameId::HaloReach, &plan, &alone, &listener);
        assert!(directional_gains(&listener, None, full[0].image.as_ref()).iter().all(|g| (g - 1.0).abs() < 1e-5));
    }

    #[test]
    fn targets_from_a_selection() {
        let plan = EnvironmentPlan {
            game: Some(GameId::Halo4),
            backgrounds: vec![
                BackgroundSound { name: "a".into(), looping: Some("a_loop".into()), inside: Some("a_inside".into()), cutoff_distance: 0.0, interpolation_speed: 0.0, scale_with_distance: false, scales: None, scale_with_weather: false, adjacent_scales: [false; 2], weather_sound: None, entry: None, exit: None },
                BackgroundSound { name: "b".into(), looping: Some("b_loop".into()), inside: None, cutoff_distance: 2.0, interpolation_speed: 4.0, scale_with_distance: true, scales: None, scale_with_weather: false, adjacent_scales: [false; 2], weather_sound: None, entry: None, exit: None },
            ],
            environments: vec![
                EnvironmentEntry { name: "a".into(), environment: Some("a".into()), room: None, aux: Some(WwiseAux { name: "hall".into(), bus: 7, wet: 0.5, player_wet: 0.3 }), cutoff_distance: 0.0, interpolation_speed: 0.0, ce: None, forced_lowpass: None },
                EnvironmentEntry { name: "b".into(), environment: Some("b".into()), room: None, aux: None, cutoff_distance: 0.0, interpolation_speed: 0.0, ce: None, forced_lowpass: None },
            ],
            ..Default::default()
        };
        let arc = SoundArc { center: [0.0; 3], radius: 1.0 };
        let list = vec![SelectedPalette { palette: 0, distance: 0.0, arc: None }, SelectedPalette { palette: 1, distance: 1.0, arc: Some(arc) }];
        let selection = EnvironmentSelection { ambiences: list.clone(), reverbs: list, ..Default::default() };
        let (targets, inside) = ambience_targets(GameId::Halo4, &plan, &selection);
        assert_eq!(inside.as_deref(), Some("a_inside"));
        assert!(targets[0].gain < 0.001, "Halo 4: a zero cutoff is −64 dB");
        assert!((targets[1].gain - 0.5).abs() < 1e-3 && targets[1].interpolation_s == 0.25);
        assert_eq!(targets[0].interpolation_s, DEFAULT_INTERPOLATION_S);
        let rooms = room_targets(GameId::Halo4, &plan, &selection);
        assert_eq!(rooms.len(), 1, "a palette without a Wwise environment is skipped");
        assert_eq!(rooms[0].preset, RoomPreset::Aux { bus: 7, wet: 0.5, player_wet: 0.3, environment: "a".into() });
    }

    #[test]
    fn the_player_scalar_is_the_largest_player_wet_else_one() {
        let aux = |bus: u32, player_wet: f32| RoomTarget { preset: RoomPreset::Aux { bus, wet: 1.0, player_wet, environment: format!("env\\{bus}") }, interpolation_s: 1.0, arc: None, image: None, ce: None };
        let mut s = RoomSlots::default();
        assert_eq!(s.player_wet_scalar(), 1.0, "no environment: one");
        s.update(GameId::Halo2Amp, &[aux(4_078_223_070, 0.3)], 0.5);
        assert_eq!(s.player_wet_scalar(), 0.3);
        s.update(GameId::Halo2Amp, &[aux(4_078_223_070, 0.3), aux(419_791_304, 0.5)], 0.5);
        assert_eq!(s.player_wet_scalar(), 0.5, "a maximum, not a sum");
        // Dry: the gains reach zero, the cached environments still answer.
        for _ in 0..8 {
            s.update(GameId::Halo2Amp, &[], 0.5);
        }
        assert!(!s.active());
        assert_eq!(s.player_wet_scalar(), 0.5);
        let mut zero = RoomSlots::default();
        zero.update(GameId::Halo4, &[aux(7, 0.0)], 0.5);
        assert_eq!(zero.player_wet_scalar(), 1.0, "a nonpositive player wet falls back to one");
    }

    #[test]
    fn halo_2_weather_scales_flagged_backgrounds() {
        let row = |name: &str, flagged: bool| BackgroundSound {
            name: name.into(),
            looping: Some(format!("{name}_loop")),
            inside: None,
            cutoff_distance: 0.0,
            interpolation_speed: 0.0,
            scale_with_distance: false,
            scales: None,
            scale_with_weather: flagged,
            adjacent_scales: [false; 2],
            weather_sound: None,
            entry: None,
            exit: None,
        };
        let plan = EnvironmentPlan { game: Some(GameId::Halo2), backgrounds: vec![row("rain", true), row("dry", false)], ..Default::default() };
        let list = vec![SelectedPalette { palette: 0, distance: 0.0, arc: None }, SelectedPalette { palette: 1, distance: 0.0, arc: None }];
        let selection = EnvironmentSelection { ambiences: list, ..Default::default() };
        // weather-writers.md: Delta Control's fade samples 0.85, 0.70, 0.40.
        for w in [0.85, 0.7, 0.4] {
            let (targets, _) = ambience_targets_with_weather(GameId::Halo2, &plan, &selection, Some(w));
            assert!((targets[0].gain - w).abs() < 1e-6, "flagged row follows the intensity");
            assert!((targets[1].gain - 1.0).abs() < 1e-6, "an unflagged row stays at 1");
        }
        let (unknown, _) = ambience_targets_with_weather(GameId::Halo2, &plan, &selection, None);
        assert!((unknown[0].gain - 1.0).abs() < 1e-6, "no input: the initial intensity 1");
        let (stopped, _) = ambience_targets_with_weather(GameId::Halo2, &plan, &selection, Some(0.0));
        assert!(stopped[0].gain.abs() < 1e-6);
        let (reach, _) = ambience_targets_with_weather(GameId::Halo3, &plan, &selection, Some(0.0));
        assert!((reach[0].gain - 1.0).abs() < 1e-6, "the H2 flag only");
    }

    /// weather-writers.md "H4 and H2AMP": the audio weather value is never
    /// written, so a Halo 4 / H2AMP row's weather sound stays silent even
    /// when the host has rain; its ordinary background still plays.
    #[test]
    fn halo4_weather_layer_stays_inactive() {
        let row = reach_row("m10_crash", 2.0, None, Some("ics_m10_wind_loop_03"));
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            assert_eq!(reach_rain_amount(game, Some(0.375)), 0.0);
            let plan = EnvironmentPlan { game: Some(game), backgrounds: vec![row.clone()], ..Default::default() };
            let selection = EnvironmentSelection { ambiences: vec![SelectedPalette { palette: 0, distance: 0.0, arc: None }], ..Default::default() };
            let (targets, _) = ambience_targets_with_weather(game, &plan, &selection, Some(1.0));
            assert_eq!(targets.iter().map(|t| t.looping.as_str()).collect::<Vec<_>>(), vec!["m10_crash_loop"], "{game:?}");
        }
        assert_eq!(reach_rain_amount(GameId::HaloReach, Some(0.375)), 0.375);
    }

    /// Sapien `0x5B68E0`: from the portal scale at the portal to the
    /// interior (listener in the primary cluster) or exterior scale at the
    /// cutoff, by `3t² − 2t³`; a degenerate cutoff takes the far scale.
    #[test]
    fn halo2_scales_blend_from_the_portal_scale() {
        let scales = [0.2, 0.6, 1.0];
        assert!((halo2_background_scale(scales, 4.0, 0.0, true) - 0.6).abs() < 1e-6, "at the portal");
        assert!((halo2_background_scale(scales, 4.0, 4.0, true) - 0.2).abs() < 1e-6, "inside: interior");
        assert!((halo2_background_scale(scales, 4.0, 9.0, false) - 1.0).abs() < 1e-6, "outside: exterior");
        // Halfway: s = 0.5.
        assert!((halo2_background_scale(scales, 4.0, 2.0, true) - 0.4).abs() < 1e-6);
        assert!((halo2_background_scale(scales, 4.0, 1.0, false) - (0.6 + 0.4 * 0.15625)).abs() < 1e-6, "t = 0.25: s = 0.15625");
        assert!((halo2_background_scale(scales, 0.0, 0.0, true) - 0.2).abs() < 1e-6, "degenerate cutoff: the far scale");
        assert!((halo2_background_scale([1.0; 3], 4.0, 2.0, false) - 1.0).abs() < 1e-6, "default scales stay 1");
    }

    /// `halo2_tag_test` `0x451D10`: an entry's scale blends from its
    /// portal disc distance (not its gain distance), the weather multiplies
    /// the row's own scales, an adjacent palette's scale replaces the
    /// primary's portal scale unmultiplied, and the first entry's inside
    /// layer plays when the query's first palette is the listener's own,
    /// even a neighbour's entry.
    #[test]
    fn halo2_entries_drive_the_background_scale() {
        use crate::sound::sound_environment_definitions::{Halo2Backgrounds, Halo2TrackedBackground};
        let row = BackgroundSound {
            name: "a".into(),
            looping: Some("a_loop".into()),
            inside: Some("a_inside".into()),
            cutoff_distance: 4.0,
            interpolation_speed: 0.0,
            scale_with_distance: true,
            scales: Some([0.2, 0.6, 1.0]),
            scale_with_weather: true,
            adjacent_scales: [true, false],
            weather_sound: None,
            entry: None,
            exit: None,
        };
        let plan = EnvironmentPlan { game: Some(GameId::Halo2), backgrounds: vec![row], ..Default::default() };
        // A neighbour's entry first (the listener's own palette names no
        // background): gain distance 0.5, portal disc 2.
        let arc = SoundArc { center: [0.0; 3], radius: 1.0 };
        let entry = Halo2TrackedBackground { portal_distance: 2.0, portal_scale: Some(0.5), exterior_scale: None };
        let selection = EnvironmentSelection {
            ambiences: vec![SelectedPalette { palette: 0, distance: 0.5, arc: Some(arc) }],
            halo2: Some(Halo2Backgrounds { inside: true, entries: vec![entry] }),
            ..Default::default()
        };
        let (targets, inside) = ambience_targets_with_weather(GameId::Halo2, &plan, &selection, Some(0.5));
        assert_eq!(inside.as_deref(), Some("a_inside"));
        // Interior 0.2 × 0.5 = 0.1, portal 0.5 (adjacent, unmultiplied):
        // t = 2 / 4, s = 0.5: 0.5 + (0.1 − 0.5) · 0.5 = 0.3.
        let gain = crate::sound::sound_environment_definitions::ambience_gain(GameId::Halo2, 4.0, 0.5);
        assert!((targets[0].gain - 0.3 * gain).abs() < 1e-5, "{targets:?}");
        // Outside: toward the exterior, 1 × 0.5.
        let outside = EnvironmentSelection { halo2: Some(Halo2Backgrounds { inside: false, entries: vec![entry] }), ..selection };
        let (targets, inside) = ambience_targets_with_weather(GameId::Halo2, &plan, &outside, Some(0.5));
        assert_eq!(inside, None);
        assert!((targets[0].gain - 0.5 * gain).abs() < 1e-5, "{targets:?}");
    }

    /// weather-order.md "Reach M10": interior alone dry, interior + rain
    /// while the published amount is positive, scaled by it; H4 leaves the
    /// layer inactive.
    #[test]
    fn reach_rows_play_their_weather_layer_at_the_rain_amount() {
        let row = BackgroundSound {
            name: "m10_int".into(),
            looping: Some("m10_int".into()),
            inside: None,
            // A positive cutoff: Reach's zero cutoff is −64 dB (g0:71 (b)).
            cutoff_distance: 2.0,
            interpolation_speed: 0.0,
            scale_with_distance: false,
            scales: None,
            scale_with_weather: false,
            adjacent_scales: [false; 2],
            weather_sound: Some("m10_rain_int1".into()),
            entry: None,
            exit: None,
        };
        let plan = EnvironmentPlan { game: Some(GameId::HaloReach), backgrounds: vec![row], ..Default::default() };
        let selection = EnvironmentSelection { ambiences: vec![SelectedPalette { palette: 0, distance: 0.0, arc: None }], ..Default::default() };
        let loops = |t: &[AmbienceTarget]| t.iter().map(|t| (t.looping.clone(), (t.gain * 1000.0).round() / 1000.0)).collect::<Vec<_>>();
        let (dry, _) = ambience_targets_with_weather(GameId::HaloReach, &plan, &selection, None);
        assert_eq!(loops(&dry), vec![("m10_int".to_owned(), 1.0)]);
        let (zero, _) = ambience_targets_with_weather(GameId::HaloReach, &plan, &selection, Some(0.0));
        assert_eq!(zero.len(), 1);
        let (wet, _) = ambience_targets_with_weather(GameId::HaloReach, &plan, &selection, Some(0.375));
        assert_eq!(loops(&wet), vec![("m10_int".to_owned(), 1.0), ("m10_rain_int1".to_owned(), 0.375)]);
        let (halo4, _) = ambience_targets_with_weather(GameId::Halo4, &plan, &selection, Some(1.0));
        assert_eq!(halo4.len(), 1, "H4: no published rain, no layer");
    }
}
