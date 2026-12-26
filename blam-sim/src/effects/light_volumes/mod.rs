//! Halo 3's light volumes: a row of camera-facing profiles along a direction.
//! The game works these out on the card every frame, but nothing in one
//! depends on the last, so they are worked out here a frame at a time.
//! Halo 4 draws them through their material from each profile's packed
//! state (`h4_light_volume_pass`), which is worked out here the same way.

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::math::real_math::{BoundingSphere, clamped_unit, cross, length};

use crate::effects::effect_world::{CarriedNow, PartKey, PartLocation, RunningPart, WorldStep};
use crate::effects::effects::definition::{EffectDefinition, EffectPartKind};
use crate::effects::effects::started::{EffectHost, PartAt};
use crate::game::game_clock::{TimeWrap, game_time_input};
use crate::math::random_math::Random;
use crate::objects::object_attachments::{Carried, CarriedThings, Scales};
use crate::objects::object_functions::names::{FunctionName, FunctionValue, FunctionsAt};
use crate::objects::object_placement::ObjectIndex;
use crate::render::render_view::{View, view_frame_of};

use self::light_volume_definitions::ProfileCache;
use self::light_volume_definitions_reach::lod_amount;

pub mod light_volume_properties;
pub use light_volume_properties::*;
pub mod light_volume_definitions;
pub mod light_volume_definitions_reach;
pub mod light_volumes_halo4;
pub use light_volume_definitions::*;
pub use light_volumes_halo4::{H4ProfileState, VolumeFrame};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolumeQuad {
    pub corners: [([f32; 3], [f32; 2]); 4],
    pub color: [f32; 4],
    pub image: u16,
}

/// Sampled at the world step so several views can use the same marker and scales.
#[derive(Clone, Copy)]
pub(super) struct VolumeLocation {
    object: Option<ObjectIndex>,
    frame: [f32; 12],
    functions: [(FunctionName, f32); 2],
    change_color: Option<[f32; 3]>,
    scales: [FunctionValue; 2],
    time: f64,
    age: f32,
    made_by_effect: bool,
    pub(super) location: PartLocation,
    /// Its effect can be seen through walls.
    through_walls: bool,
}

impl VolumeLocation {
    fn new(now: CarriedNow<'_>, names: Scales, location: PartLocation) -> Self {
        let CarriedNow { object, frame, functions, change_color, scales, time, age, made_by_effect } = now;
        let functions = [names.primary, names.secondary].map(|name| (name, functions.get(name).or_zero()));
        Self { object, frame, functions, change_color, scales, time, age, made_by_effect, location, through_walls: false }
    }

    pub(super) fn attached<D>(carried: &Carried<D>, cx: &WorldStep<'_>) -> Option<Self> {
        let row = cx.states.row(carried.at.object);
        row.shown.then(|| Self::new(cx.states.now(carried), carried.scales, PartLocation::known(row.cluster)))
    }

    pub(super) fn event(part: &PartAt<'_>, cx: &WorldStep<'_>) -> Self {
        let mut now = cx.started.now(part, cx.states);
        now.frame = part.left.unwrap_or(now.frame);
        let known = match &part.run.host {
            EffectHost::Object(at) => {
                now.object = Some(at.object);
                cx.started.strip_location(at.object, cx.states)
            }
            EffectHost::World { cluster, .. } => PartLocation::known(*cluster),
            EffectHost::Flight { .. } => PartLocation::Unknown,
        };
        let location = match known {
            PartLocation::Cluster(_) | PartLocation::Outside => known,
            PartLocation::Unknown => PartLocation::found(cx.around.cluster([now.frame[9], now.frame[10], now.frame[11]])),
        };
        let through_walls = part.run.definition.flags.through_walls || runs_hidden(&part.run.definition, &part.run.host, part.run.placed);
        Self { through_walls, ..Self::new(now, part.run.scales, location) }
    }

    pub(super) fn now(&self) -> CarriedNow<'_> {
        let &Self { object, frame, ref functions, change_color, scales, time, age, made_by_effect, location: _, through_walls: _ } = self;
        CarriedNow { object, frame, functions: FunctionsAt::fixed(functions), change_color, scales, time, age, made_by_effect }
    }

    pub(super) fn set_time(&mut self, time: f64) {
        self.time = time;
    }

    pub(super) fn part<'a, D>(&'a self, key: PartKey, definition: &'a Arc<D>, radius: f32) -> RunningPart<'a, D> {
        RunningPart {
            key,
            definition,
            now: self.now(),
            location: self.location,
            bounds: BoundingSphere { center: origin(&self.frame), radius },
            through_walls: self.through_walls,
        }
    }
}

/// Whether an effect of Halo 4 or Halo 2 Anniversary runs on while the PVS hides
/// it. Its light volumes and tracers are then still drawn: their submits read
/// that it was stopped, never that it is hidden (Halo 4 Sapien 0x14064CD50). One
/// that may `play even on hidden objects` is not stopped with its object
/// (0x140652E00, Halo 2 Anniversary 0x140650CE0), and one of the structure meta
/// is on no object and is made looping (0x140648120), so hiding does not delete
/// it (0x140653A90, Halo 2 Anniversary 0x140651970).
fn runs_hidden(definition: &EffectDefinition, host: &EffectHost, placed: Option<u32>) -> bool {
    matches!(definition.game, GameId::Halo4 | GameId::Halo2Amp)
        && match host {
            EffectHost::Object(_) => definition.flags.on_hidden_objects,
            EffectHost::World { .. } => placed.is_some(),
            EffectHost::Flight { .. } => false,
        }
}

pub(super) fn origin(frame: &[f32; 12]) -> [f32; 3] {
    [frame[9], frame[10], frame[11]]
}

pub(super) fn attachment_key(object: ObjectIndex, slot: u32) -> PartKey {
    PartKey { run: 0x8000_0000 | object.0, slot }
}

struct VolumeRun {
    definition: Arc<LightVolumeDefinition>,
    location: VolumeLocation,
    seeds: [f32; SEEDS],
    progress: Option<f32>,
    radius: f32,
    touched: bool,
}

#[derive(Default)]
pub struct VolumeWorld {
    attached: Vec<Carried<LightVolumeDefinition>>,
    runs: BTreeMap<PartKey, VolumeRun>,
}

impl VolumeWorld {
    pub(crate) fn new(carried: &CarriedThings) -> Self {
        Self { attached: carried.volumes.clone(), ..Self::default() }
    }

    pub(crate) fn replace_objects(&mut self, family: &[ObjectIndex], carried: &CarriedThings) {
        self.attached.retain(|item| !family.contains(&item.at.object));
        self.attached.extend(carried.volumes.iter().filter(|item| family.contains(&item.at.object)).cloned());
        self.runs.retain(|_, run| run.location.object.is_none_or(|object| !family.contains(&object)));
    }

    /// What `family` hangs on itself is now `volumes`: it draws other
    /// permutations. What its effects made stays.
    pub(crate) fn rehang(&mut self, family: &[ObjectIndex], volumes: Vec<Carried<LightVolumeDefinition>>) {
        self.attached.retain(|item| !family.contains(&item.at.object));
        self.attached.extend(volumes);
        self.runs.retain(|key, _| !family.iter().any(|object| key.run == attachment_key(*object, 0).run));
    }

    pub(crate) fn step(&mut self, cx: &WorldStep<'_>) {
        for run in self.runs.values_mut() {
            run.touched = false;
        }
        let mut slots = BTreeMap::<ObjectIndex, u32>::new();
        for item in &self.attached {
            for definition in LightVolumeDefinition::elements(&item.definition) {
                let slot = slots.entry(item.at.object).or_default();
                let key = attachment_key(item.at.object, *slot);
                *slot += 1;
                if let Some(location) = VolumeLocation::attached(item, cx) {
                    Self::update(&mut self.runs, key, definition, location, None);
                }
            }
        }
        for part in cx.started.parts() {
            let EffectPartKind::Volume(definition) = &part.part.kind else { continue };
            let Some(progress) = part.age(cx.moment.time) else { continue };
            let mut location = VolumeLocation::event(&part, cx);
            let progress = if let LightVolumeDefinition::Halo2(_) = &**definition {
                if location.scales[0].or_zero() <= 0.0 { continue; }
                // Halo 2's 0x515280 uses the A and B scales only where the
                // part flags ask, and leaves short events at full tint.
                for (scale, selected) in location.scales.iter_mut().zip(part.part.type_specific) {
                    if !selected { *scale = FunctionValue::ON; }
                }
                halo2_progress(part.run.times.duration(part.event), progress)
            } else {
                progress
            };
            for (slot, definition) in (0..).zip(LightVolumeDefinition::elements(definition)) {
                let key = PartKey { slot: part.key.slot | (slot << 28), ..part.key };
                Self::update(&mut self.runs, key, definition, location, Some(progress));
            }
        }
        self.runs.retain(|_, run| run.touched);
    }

    fn update(runs: &mut BTreeMap<PartKey, VolumeRun>, key: PartKey, definition: &Arc<LightVolumeDefinition>, location: VolumeLocation, progress: Option<f32>) {
        let run = runs.entry(key).or_insert_with(|| VolumeRun {
            definition: Arc::clone(definition), location,
            seeds: volume_seeds(Random::seeded(&[key.run, key.slot])),
            progress, radius: 0.0, touched: true,
        });
        // Each update stores the evaluated length at +24, and the submission
        // tests a sphere of that radius at the marker: Halo 3 0x1406E70E0, ODST
        // 0x140778E90, Reach 0x140937C60, Halo 4 0x1409C4440 and 0x1409C4FE0.
        run.radius = match &**definition {
            LightVolumeDefinition::Later(volume) =>
                volume.length.scalar(&volume_state(&location.now(), progress, run.seeds)).max(0.0),
            LightVolumeDefinition::Halo2(_) => 0.0,
        };
        (run.location, run.progress, run.touched) = (location, progress, true);
    }

    pub fn moves(&self) -> bool {
        self.runs.values().any(|run| run.progress.is_some() || match &*run.definition {
            LightVolumeDefinition::Halo2(_) => false,
            LightVolumeDefinition::Later(volume) => volume.animates(),
        })
    }

    pub fn parts(&self) -> impl Iterator<Item = RunningPart<'_, LightVolumeDefinition>> {
        self.runs.iter().map(|(&key, run)| run.location.part(key, &run.definition, run.radius))
    }

    pub fn quads(&self, key: PartKey, view: &View, stops: f32, out: &mut Vec<VolumeQuad>) {
        let Some(run) = self.runs.get(&key) else { return };
        let now = run.location.now();
        match &*run.definition {
            LightVolumeDefinition::Halo2(volume) => volume.quads(&now, run.progress, &view_frame_of(view), out),
            LightVolumeDefinition::Later(volume) => volume.quads(&now, run.progress, run.seeds, view, stops, out),
        }
    }

    pub fn frame(&self, key: PartKey, view: &View) -> Option<VolumeFrame> {
        let run = self.runs.get(&key)?;
        let LightVolumeDefinition::Later(volume) = &*run.definition else { return None };
        volume.frame(&run.location.now(), run.progress, run.seeds, view)
    }
}

fn volume_state(now: &CarriedNow<'_>, progress: Option<f32>, seeds: [f32; SEEDS]) -> Gen3VolumeState {
    let [effect_a, effect_b] = now.scales.map(FunctionValue::or_zero);
    Gen3VolumeState {
        game_time: game_time_input(TimeWrap::Fraction, now.time),
        age: progress.unwrap_or(0.0),
        seeds,
        effect_a,
        effect_b,
        ..Gen3VolumeState::default()
    }
}

/// What a volume's frame lays out before its profiles.
pub struct VolumeLayout {
    pub state: Gen3VolumeState,
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    pub count: i32,
    /// `length × density`, whole or not.
    pub profiles: f32,
    /// `1 / density`.
    pub distance: f32,
    pub offset: f32,
    pub side_length: f32,
}

/// `c_light_volume_gpu::render`'s count, and the two sizes the shaders get.
/// Halo 3 draws `trunc(length × density)` (0x14084EE16..0x14084EE20), and
/// the profiles past the 8 rows the shader is given are not drawn
/// ([`MOST_PROFILES`]).
pub fn profile_layout(length: f32, density: f32) -> (i32, f32, f32) {
    if length <= 0.0 || density <= 0.0 {
        return (0, 0.0, 0.0);
    }
    let count = length * density;
    ((count as i32).min(MOST_PROFILES), count, 1.0 / density)
}

/// `light_volume_update`'s place along the row. A row of one sits at its start.
pub fn percentile(index: i32, profiles: f32) -> f32 {
    if profiles > 1.0 {
        index as f32 / (profiles - 1.0)
    } else {
        0.0
    }
}

/// What `light_volume.fx` divides alpha by to hold a volume's brightness at
/// any angle. Head on the spacing vanishes, and every profile stacks.
pub fn overdraw(profiles: f32, profile_length: f32, spacing: f32) -> f32 {
    if spacing > 0.0 {
        profiles.min(profile_length / spacing)
    } else {
        profiles
    }
    .max(1e-6)
}

impl Gen3VolumeDefinition {
    /// What `c_light_volume_gpu::render` works out once a frame, or none
    /// while it draws nothing.
    fn layout(
        &self,
        now: &CarriedNow<'_>,
        progress: Option<f32>,
        seeds: [f32; SEEDS],
        view: &View,
    ) -> Option<VolumeLayout> {
        let mut state = volume_state(now, progress, seeds);
        if state.effect_a <= 0.0 { return None; }
        let origin = origin(&now.frame);
        let direction = [now.frame[0], now.frame[1], now.frame[2]];
        if self.own_terms {
            // `c_light_volume_gpu::render` (Reach: the 360's 0x826B80B8, MCC
            // sub_140887B70; Halo 4: MCC 0x1408ECFD0): by the eye's whole
            // distance from the location, nothing at no amount, and the
            // amount is state 6.
            let from_eye = std::array::from_fn(|axis| origin[axis] - view.position[axis]);
            let amount = lod_amount(self.lod.as_ref(), length(from_eye));
            if amount <= 0.0 {
                return None;
            }
            state.lod = amount;
        }
        let length = self.length.scalar(&state);
        let density = self.density.scalar(&state);
        let (count, profiles, distance) = profile_layout(length, density);
        Some(VolumeLayout {
            state,
            origin,
            direction: clamped_unit(direction),
            count,
            profiles,
            distance,
            offset: self.offset.scalar(&state),
            side_length: self.profile_length.scalar(&state),
        })
    }

    /// Each profile's quad this frame, nearest the marker first, at the area
    /// screen effects' exposure `stops`.
    fn quads(
        &self,
        now: &CarriedNow<'_>,
        progress: Option<f32>,
        seeds: [f32; SEEDS],
        view: &View,
        stops: f32,
        quads: &mut Vec<VolumeQuad>,
    ) {
        let Some(VolumeLayout {
            mut state,
            origin,
            direction,
            count,
            profiles,
            distance,
            offset,
            side_length,
        }) = self.layout(now, progress, seeds, view)
        else {
            return;
        };
        // A baked volume draws `max profile count` rows, spaced and overdrawn
        // by the live settings; that it draws none where they make none was
        // not traced.
        let baked = self.precompiled.as_deref().filter(|_| count > 0);
        let count = baked.map_or(count, |rows| rows.len() as i32);
        let exposure = self.exposure(stops);
        let mut cache = ProfileCache::default();
        for index in 0..count {
            state.percentile = percentile(index, profiles);
            let along = offset + distance * index as f32;
            let place: [f32; 3] =
                std::array::from_fn(|axis| origin[axis] + direction[axis] * along);
            let row = baked.map(|rows| rows[index as usize]);
            let (color, thickness) = match row {
                Some(([r, g, b], thickness)) => ([r, g, b, 1.0], thickness),
                None => {
                    let profile = self.profile(index, &state, &mut cache);
                    let [r, g, b] = profile.color.map(|channel| channel.clamp(0.0, 1.0) * profile.intensity);
                    ([r, g, b, profile.alpha.clamp(0.0, 1.0) * profile.intensity], profile.thickness)
                }
            };
            let to_profile = clamped_unit(std::array::from_fn(|axis| place[axis] - view.position[axis]));
            let sine = length(cross(direction, to_profile)).min(1.0);
            let drawn_length = thickness + (side_length - thickness) * sine;
            let up = clamped_unit(cross(to_profile, direction));
            let across = cross(to_profile, up);
            let corner = |u: f32, v: f32| {
                let (x, y) = ((u - 0.5) * drawn_length, (v - 0.5) * thickness);
                let [a, b, c] =
                    std::array::from_fn(|axis| place[axis] + across[axis] * x + up[axis] * y);
                ([a, b, c], [u, v])
            };
            let ratio = self.brightness_ratio + (1.0 - self.brightness_ratio) * sine;
            let overdrawn = overdraw(profiles, drawn_length, distance * sine);
            let [red, green, blue, alpha] = color;
            quads.push(VolumeQuad {
                corners: [
                    corner(0.0, 0.0),
                    corner(1.0, 0.0),
                    corner(0.0, 1.0),
                    corner(1.0, 1.0),
                ],
                color: [red * exposure, green * exposure, blue * exposure, alpha * ratio / overdrawn],
                image: 0,
            });
        }
    }
}

/// How far through its event Halo 2 dims an effect's light volume, its tint
/// then times 1 less this (H2 MCC Sapien 0x6FCDD0: the fade at 0x6FD045,
/// shared with the lens flares; the volume's color times it at 0x6FD1B5,
/// skipped for an event of no duration at 0x6FD17F). An event longer than a
/// tick, or one that is through, fades as it ages; a shorter one and one of no
/// duration stay whole.
fn halo2_progress(duration: Option<f32>, progress: f32) -> f32 {
    let fades = duration.is_some_and(|seconds| seconds != 0.0 && (seconds > 0.033_433_337 || progress >= 1.0));
    if fades { progress.clamp(0.0, 1.0) } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::effects::definition::EffectFlags;
    use crate::objects::object_markers::{Follow, MarkerAt};
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
    use blam_tags_definitions::runtime::TagReference;

    /// What of a hidden effect keeps its light volumes and tracers on the
    /// screen; the controls: an effect on an object without the flag, one that
    /// nothing placed, and the same in Halo 3.
    #[test]
    fn a_hidden_effect_that_is_not_stopped_runs_on() {
        let effect = |game, on_hidden_objects| EffectDefinition {
            tag: TagReference { group: Some(u32::from_be_bytes(*b"effe")), path: r"fx\beam".to_owned() },
            game,
            flags: EffectFlags { on_hidden_objects, ..EffectFlags::default() },
            death_delay: [0.0; 2],
            loop_start: None,
            always_visible_distance: 0.0,
            size_scale: 1.0,
            locations: Vec::new(),
            events: Vec::new(),
        };
        let object = EffectHost::Object(MarkerAt { object: ObjectIndex(0), marker: None, node: 0, local: IDENTITY_TRANSFORM, follow: Follow::Node });
        let world = EffectHost::World { frame: IDENTITY_TRANSFORM, cluster: None };
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            assert!(runs_hidden(&effect(game, true), &object, None), "{game:?}");
            assert!(!runs_hidden(&effect(game, false), &object, None), "{game:?}");
            assert!(runs_hidden(&effect(game, false), &world, Some(0)), "{game:?}");
            assert!(!runs_hidden(&effect(game, true), &world, None), "{game:?}");
        }
        assert!(!runs_hidden(&effect(GameId::Halo3, true), &object, None));
        assert!(!runs_hidden(&effect(GameId::Halo3, false), &world, Some(0)));
    }

    /// A Halo 2 volume of an event of two seconds is at three quarters of its
    /// tint a quarter of the way in and out at its end; an event of a tick
    /// stays whole while it runs, and one of no duration always.
    #[test]
    fn a_halo2_light_volume_fades_over_its_event() {
        assert_eq!(halo2_progress(Some(2.0), 0.0), 0.0);
        assert_eq!(halo2_progress(Some(2.0), 0.25), 0.25);
        assert_eq!(halo2_progress(Some(2.0), 1.0), 1.0);
        assert_eq!(halo2_progress(Some(0.02), 0.5), 0.0, "a tick's event is not faded while it runs");
        assert_eq!(halo2_progress(Some(0.02), 1.0), 1.0, "but is once it is through");
        assert_eq!(halo2_progress(Some(0.0), 1.0), 0.0, "no duration, no fade");
        assert_eq!(halo2_progress(None, 0.5), 0.0);
    }

    /// `c_light_volume_gpu::render`: the count truncates, while the shaders
    /// keep the whole product; at most 128, none at no length or density.
    #[test]
    fn the_count_truncates_while_the_shaders_keep_the_whole_product() {
        assert_eq!(profile_layout(1.5, 5.0), (7, 7.5, 0.2));
        assert_eq!(profile_layout(0.0, 5.0).0, 0);
        assert_eq!(profile_layout(1.0, 0.0).0, 0);
        assert_eq!(profile_layout(-1.0, 5.0).0, 0);
        assert_eq!(profile_layout(100.0, 100.0).0, MOST_PROFILES);
        assert_eq!(profile_layout(100.0, 100.0).1, 10_000.0, "the product is not held");
    }

    #[test]
    fn the_last_profile_can_fall_short_of_the_end() {
        let (count, profiles, _) = profile_layout(1.5, 5.0);
        assert!(percentile(count - 1, profiles) < 1.0);
        assert_eq!(percentile(0, profiles), 0.0);
        assert_eq!(percentile(0, 1.0), 0.0, "a row of one divides by nothing");
        assert_eq!(percentile(3, 4.0), 1.0, "a whole row ends at 1");
    }

    /// Head on the spacing vanishes and every profile stacks; from the side,
    /// as many as overlap.
    #[test]
    fn overdraw_is_every_profile_head_on_and_what_overlaps_from_the_side() {
        assert_eq!(overdraw(10.0, 0.5, 0.0), 10.0);
        assert_eq!(overdraw(10.0, 0.5, 0.1), 5.0);
        assert_eq!(overdraw(4.0, 0.5, 0.1), 4.0);
    }
}
