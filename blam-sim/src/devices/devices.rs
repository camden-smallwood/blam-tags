//! Devices (Ares `devices/devices.cpp`): what a device definition says of its
//! motion, and where a placed device sits and whether it is powered before
//! anything moves it.
//!
//! A device has two values, position and power, each driven by a device group
//! of the scenario or by a private one made from the placement's flags. The
//! position plays the clip `device:position` at its ratio, the power plays
//! `device:power` over it
//! ([`RestBase::Device`](crate::objects::object_rest_pose::RestBase::Device)).

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;

use crate::animations::animation_playback::PlaybackClock;
use crate::game::world_clock::{DeviceMotionEdge, DevicePowerEdge};
use crate::objects::object_placement::ObjectType;
use crate::scenario::scenario::{DeviceGroup, Placement, ScenarioModel};

/// What the flags of a machine's placement make of its `locked` function.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MachineLock {
    /// Locked while it has no power.
    #[default]
    ByPower,
    /// `does not operate automatically`, `one-sided`, `one-sided for player`
    /// or `ignores player`.
    Always,
    /// `never appears locked`, over all of the above.
    Never,
}

/// A device's position and power at rest, and whether its position reads
/// reversed (the pose applies `1 - position`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeviceRest {
    pub position: f32,
    pub power: f32,
    pub reversed: bool,
    /// `None` for a device that is no machine.
    pub machine: Option<MachineLock>,
}

impl DeviceRest {
    /// Its `locked` function: no power, or for a machine what its placement
    /// says; a machine wholly open never is (`device_compute_function_value`:
    /// Halo 2 tag test `0x8A83F0`, Halo 3 `0x1409D7C50`, Reach `0x1411414B0`,
    /// Halo 4 `0x1412BBD00`, H2A `0x1412BA6D0`). A group that `can change only
    /// once` locks its machines too, but only after it changed.
    pub fn locked(self) -> bool {
        match self.machine {
            Some(_) if self.position == 1.0 => false,
            Some(MachineLock::Never) => false,
            Some(MachineLock::Always) => true,
            Some(MachineLock::ByPower) | None => self.power == 0.0,
        }
    }

    /// With its power taken from the group the placement names for it;
    /// without one it stays as the placement's flags have it.
    pub fn with_power_group(self, group: Option<&DeviceGroup>) -> Self {
        Self { power: group.map_or(self.power, |group| group.initial_value), ..self }
    }

    /// The share of the position clip it stands at.
    pub fn ratio(self) -> f32 {
        if self.reversed { 1.0 - self.position } else { self.position }
    }
}

/// What the exported functions tell of a device on its way
/// (`device_compute_function_value`, addresses at [`DeviceRest::locked`]).
/// Nothing for one that stands.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DeviceChange {
    /// `change_in_position` and `change_in_power`: the speed as a share of the
    /// definition's powered one, at most 1.
    pub position: f32,
    pub power: f32,
    /// The share of the delay time that has passed, whole from its end until
    /// the device stands again.
    pub delay: f32,
    /// Its position falls.
    pub closes: bool,
}

/// `velocity` as a share of `rate`; none of a rate the games take for 0.
pub fn share_of_rate(velocity: f32, rate: f32) -> f32 {
    if rate.abs() < 0.000_1 { 0.0 } else { (velocity.abs() / rate).clamp(0.0, 1.0) }
}

/// A placed device at rest: its position is the `initial value` of `group`,
/// its position group, else 1 when `initially open` and 0 otherwise (Halo CE
/// `0x51C6E0`, Halo 2 M `0x8A9160`, Halo 3 `0x1409D8A80`, ODST M
/// `0x140B3AC10`); its power is 1, or 0 when `initially off` (Halo 3
/// `0x1409D8420`), until [`DeviceRest::with_power_group`]. Nothing of the
/// definition changes a value at rest. A placement without device data reads
/// position 0 and power 1.
pub fn device_rest(placement: &Placement, _definition: &DeviceDefinition, group: Option<&DeviceGroup>) -> DeviceRest {
    let Some(device) = &placement.device else {
        return DeviceRest { position: 0.0, power: 1.0, reversed: false, machine: None };
    };
    DeviceRest {
        position: group.map_or(if device.initially_open { 1.0 } else { 0.0 }, |group| group.initial_value),
        power: if device.initially_off { 0.0 } else { 1.0 },
        reversed: device.position_reversed,
        machine: (placement.kind == ObjectType::Machine).then_some(device.machine_lock),
    }
}

/// [`device_rest`] with both groups the placement names looked up in `m`;
/// none for a placement that is no device.
pub fn placed_device_rest(m: &ScenarioModel, p: &Placement, definition: &DeviceDefinition) -> Option<DeviceRest> {
    let device = p.device.as_ref().filter(|_| p.kind.is_device())?;
    Some(device_rest(p, definition, device_group(m, device.position_group)).with_power_group(device_group(m, device.power_group)))
}

/// A device placement's position at rest, by [`device_rest`]'s rule; none for
/// a placement that is no device.
pub fn device_position(m: &ScenarioModel, p: &Placement) -> Option<f32> {
    let device = p.device.as_ref().filter(|_| p.kind.is_device())?;
    Some(device_group(m, device.position_group).map_or(if device.initially_open { 1.0 } else { 0.0 }, |group| group.initial_value))
}

/// The scenario's group `index`, where a group drives a device in the editor.
///
/// Halo 2 Anniversary's does not: Sapien `0x1412BBAA0` starts both handles at
/// NONE, and `0x1412BBC40` → `0x1412B90C0` makes private groups from the
/// placement's flags. Only a map variant (`0x1407D1960` → `0x1412BB920`, game
/// mode 4) binds them again, by its multiplayer indices.
fn device_group(m: &ScenarioModel, index: Option<u16>) -> Option<&DeviceGroup> {
    if m.game == GameId::Halo2Amp {
        return None;
    }
    m.device_groups.get(usize::from(index?))
}

/// How fast a gear machine turns, in turns a second.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GearRates {
    pub powered: f32,
    pub depowered: f32,
    /// Halo 2 Anniversary's machine flag `gears remove last from of repeating
    /// animation`: the clip's last frame repeats its first.
    pub drops_last_frame: bool,
}

/// The speed a gear must pass before it moves (`k_real_epsilon`).
const GEAR_SPEED_EPSILON: f32 = 0.000_1;

impl GearRates {
    /// Its speed at `power`, 0 when too slow to move it (`machine_update`,
    /// Ares `device_machines.cpp:386`).
    pub fn velocity(self, power: f32) -> f32 {
        let velocity = power * self.powered + (1.0 - power) * self.depowered;
        if velocity.abs() <= GEAR_SPEED_EPSILON { 0.0 } else { velocity }
    }

    /// Where its position starts over in a clip of `frames` frames: 1, or one
    /// frame short of it when it drops the last (H2A Sapien `0x1412CC4B9`).
    pub fn wrap(self, frames: u16) -> f32 {
        if self.drops_last_frame && frames > 1 { 1.0 - 1.0 / f32::from(frames) } else { 1.0 }
    }
}

/// How a device lays its position clip at its position. Halo CE Sapien's
/// device node pass (0x63CC40) takes frame `(frame count − 1) · position`, or
/// `frame count · position` when the device tag's `position loops` is set
/// (`[+0x17C]` bit 0, 0x63CD3C), so position 1 comes round to frame 0
/// through the sampler's wrap (0x58E240). With `position not interpolated`
/// (bit 1, 0x63CD52) the frame is cut to a whole number (0x63CD57) and laid
/// alone (0x58D9A0), which lays nothing for a frame past the last
/// (0x58D9EC). The clip is laid over the nodes the object pass
/// (0x4A7930) has already set before it calls the device hook (type
/// definition +0x48, 0x4A7C80): the object's own animation when it has one
/// (0x58D310), else the model's default node orientations (0x5822C0); the
/// power clip is still laid over them after (0x63CD71). A device has no
/// animation of its own at rest, so a frame past the last shows the default
/// pose under the power clip. The other games are not read here and keep the
/// default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PositionClipRule {
    pub loops: bool,
    pub whole_frames: bool,
}

impl PositionClipRule {
    /// Whether some position lays nothing ([`PositionClipRule::clock`] gives
    /// `None`): only a looping whole-frame clip reaches a frame past its last,
    /// at position 1. Such a device keeps the default pose to stand in.
    pub fn may_lay_nothing(self) -> bool {
        self.whole_frames && self.loops
    }

    /// The clock of a position clip of `frames` frames at `ratio` (the
    /// position, reversed as the device reads it); `None` where the game lays
    /// nothing.
    pub fn clock(self, ratio: f32, frames: u16) -> Option<PlaybackClock> {
        if self.whole_frames {
            let span = if self.loops { frames } else { frames.saturating_sub(1) };
            let frame = (f32::from(span) * ratio) as i32;
            return u16::try_from(frame).ok().filter(|&frame| frame < frames).map(|frame| PlaybackClock::WholeTicks { offset: u32::from(frame) });
        }
        Some(if self.loops { PlaybackClock::SkyOverlay { phase: ratio } } else { PlaybackClock::Ratio(ratio) })
    }
}

/// What a device definition says of its motion. Pairs are `[powered,
/// depowered]`; the game blends them by the device's power. Speeds are in
/// shares of the whole way a second, accelerations in those a second.
#[derive(Debug, Clone)]
pub struct DeviceDefinition {
    pub kind: ObjectType,
    pub position_rate: [f32; 2],
    pub position_acceleration: [f32; 2],
    /// The tags have one time for both states.
    pub power_rate: [f32; 2],
    pub power_acceleration: [f32; 2],
    /// Seconds between the order and the motion.
    pub delay: f32,
    /// Seconds a door stays open; 0 for other devices.
    pub door_open_time: f32,
    /// A machine of type `gear`.
    pub gear: Option<GearRates>,
    /// The effect each edge of the position plays. Sounds named in the same
    /// fields are the sound engine's.
    pub effects: Vec<(DeviceMotionEdge, TagReference)>,
    /// The effect each edge of the power plays.
    pub power_effects: Vec<(DevicePowerEdge, TagReference)>,
    /// The effect played when the delay starts.
    pub delay_effect: Option<TagReference>,
    pub position_clip: PositionClipRule,
    /// Whole seconds until a dispenser can be used; `None` for other devices.
    pub use_cooldown: Option<u8>,
}

impl DeviceDefinition {
    /// How far a dispenser made `age` seconds ago has got through its
    /// cooldown: it counts whole seconds, and one without a cooldown reads 0
    /// (0 over 0; Halo 4 Sapien `0x141344010`, H2A `0x141325E70`).
    pub fn cooldown_at(&self, age: f64) -> Option<f32> {
        let seconds = f64::from(self.use_cooldown?);
        Some(if seconds == 0.0 { 0.0 } else { (age.max(0.0).floor() / seconds).min(1.0) as f32 })
    }

    /// From the whole tag of a device of `kind`. The times become rates as
    /// the games' load step makes them (devices: Halo CE `0x5A5750`, Halo 2
    /// `0xA522E0`, Halo 3 `0x1409E0EF0`, ODST `0x140A877C0`, Reach
    /// `0x141158650`, Halo 4 `0x1412F2B40`, H2A `0x1412F16C0`; machines: Halo
    /// CE `0x5A58C0`, Halo 2 `0xA52420`, Halo 3 `0x1409E0FF0`, ODST
    /// `0x140A878C0`, Reach `0x141158750`, Halo 4 `0x1412F2C40`, H2A
    /// `0x1412F17C0`).
    pub fn read(root: &TagStruct<'_>, kind: ObjectType, game: GameId) -> Self {
        let device = root.holder_of("position transition time").unwrap_or(*root);
        let speed = |name: &str| transition_rate(game, device.real(name));
        let acceleration = |name: &str| acceleration_rate(game, device.real(name));
        let effect = |name: &str| {
            let at = device.reference(name).filter(|at| at.group == u32::from_be_bytes(*b"effe"))?;
            Some(TagReference { group: Some(at.group), path: at.name.to_owned() })
        };

        let position_rate = [speed("position transition time"), speed("depowered position transition time")];
        let machine = if kind == ObjectType::Machine { root.holder_of("door open time") } else { None };
        let gear = machine.filter(|machine| machine.option("type") == "gear").map(|machine| GearRates {
            powered: position_rate[0],
            depowered: position_rate[1],
            drops_last_frame: game == GameId::Halo2Amp && machine.has_flag("flags", "gears remove last from of repeating animation"),
        });
        Self {
            kind,
            position_rate,
            position_acceleration: [acceleration("position acceleration time"), acceleration("depowered position acceleration time")],
            power_rate: [speed("power transition time"); 2],
            power_acceleration: [acceleration("power acceleration time"); 2],
            delay: device.real("delay time"),
            door_open_time: machine.map_or(0.0, |machine| machine.real("door open time")),
            gear,
            effects: [
                (DeviceMotionEdge::OpeningStarted, "open (up)"),
                (DeviceMotionEdge::ClosingStarted, "close (down)"),
                (DeviceMotionEdge::ArrivedOpen, "opened"),
                (DeviceMotionEdge::ArrivedClosed, "closed"),
            ]
            .into_iter()
            .filter_map(|(edge, name)| Some((edge, effect(name)?)))
            .collect(),
            power_effects: [(DevicePowerEdge::Depowered, "depowered"), (DevicePowerEdge::Repowered, "repowered")]
                .into_iter()
                .filter_map(|(edge, name)| Some((edge, effect(name)?)))
                .collect(),
            delay_effect: effect("delay effect"),
            position_clip: PositionClipRule {
                loops: game == GameId::HaloCe && device.has_flag("flags", "position loops"),
                whole_frames: game == GameId::HaloCe && device.has_flag("flags", "position not interpolated"),
            },
            use_cooldown: (kind == ObjectType::Dispenser)
                .then(|| root.holder_of("use cooldown").and_then(|holder| u8::try_from(holder.int("use cooldown")).ok()).unwrap_or(0)),
        }
    }
}

/// A transition time in seconds as a speed: 0 stays 0, any other is at least
/// a tick long. Halo CE divides by the time as it stands (`0x5A57A1`).
fn transition_rate(game: GameId, seconds: f32) -> f32 {
    if seconds == 0.0 {
        return 0.0;
    }
    match game {
        GameId::HaloCe => 1.0 / seconds,
        GameId::Halo2
        | GameId::Halo2Amp
        | GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => 1.0 / seconds.max(1.0 / 30.0),
    }
}

/// An acceleration time in seconds as an acceleration. From Halo 2 on a time
/// of 0 is the shortest one, 1/900 s. Halo CE's step makes `1 / (time x 30)`
/// a tick for each tick (`0x5A57A1` to `0x5A58B9`), which is `30 / time` in
/// seconds, and leaves 0 at 0.
fn acceleration_rate(game: GameId, seconds: f32) -> f32 {
    match game {
        GameId::HaloCe => {
            if seconds == 0.0 {
                0.0
            } else {
                30.0 / seconds
            }
        }
        GameId::Halo2
        | GameId::Halo2Amp
        | GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => 1.0 / seconds.max(1.0 / 900.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A time becomes its rate, at least a tick (1/30 s) long; 0 stays 0. The
    /// cyberdyne fan's 0.6 s is 5/3 a second. An acceleration time of 0 is
    /// the shortest from Halo 2 on, and none in Halo CE.
    #[test]
    fn times_become_rates() {
        assert!((transition_rate(GameId::Halo3, 0.6) - 1.0 / 0.6).abs() < 1e-6);
        assert_eq!(transition_rate(GameId::Halo3, 0.0), 0.0);
        assert!((transition_rate(GameId::Halo3, 0.01) - 30.0).abs() < 1e-3, "at least a tick");
        assert!((transition_rate(GameId::HaloCe, 0.01) - 100.0).abs() < 1e-3, "Halo CE has no shortest time");
        assert!((acceleration_rate(GameId::Halo2, 0.0) - 900.0).abs() < 1e-2);
        assert_eq!(acceleration_rate(GameId::HaloCe, 0.0), 0.0);
        assert!((acceleration_rate(GameId::HaloCe, 1.0) - 30.0).abs() < 1e-4);
    }

    /// A gear's speed follows its power, and one too slow to move it is none.
    /// Halo 2 Anniversary's flag wraps it a frame short.
    #[test]
    fn a_gear_turns_by_its_power() {
        let gear = GearRates { powered: 2.0, depowered: 0.5, drops_last_frame: false };
        assert!((gear.velocity(1.0) - 2.0).abs() < 1e-6);
        assert!((gear.velocity(0.0) - 0.5).abs() < 1e-6);
        assert_eq!(GearRates { powered: 0.000_05, ..gear }.velocity(1.0), 0.0, "too slow to move");
        assert_eq!(gear.wrap(4), 1.0);
        let short = GearRates { drops_last_frame: true, ..gear };
        assert_eq!(short.wrap(4), 0.75);
        assert_eq!(short.wrap(1), 1.0, "a clip of one frame has no last one to drop");
    }

    /// A reversed device shows the other end of its clip; a power group's
    /// value stands before the placement's flag.
    #[test]
    fn a_device_at_rest_reads_its_groups() {
        let rest = DeviceRest { position: 0.25, power: 1.0, reversed: false, machine: None };
        assert_eq!(rest.ratio(), 0.25);
        assert_eq!(DeviceRest { reversed: true, ..rest }.ratio(), 0.75);
        let group = DeviceGroup { name: "lift".to_owned(), initial_value: 0.0, can_change_only_once: false };
        assert_eq!(rest.with_power_group(Some(&group)).power, 0.0);
        assert_eq!(rest.with_power_group(None).power, 1.0);
    }

    /// A door that does not operate by itself shows its lock with power on,
    /// and none once it is wholly open; `never appears locked` hides even the
    /// missing power.
    #[test]
    fn a_machines_placement_says_whether_it_looks_locked() {
        let at = |position: f32, power: f32, machine| DeviceRest { position, power, reversed: false, machine }.locked();
        assert!(!at(0.0, 1.0, Some(MachineLock::ByPower)) && at(0.0, 0.0, Some(MachineLock::ByPower)));
        assert!(at(0.0, 1.0, Some(MachineLock::Always)) && at(0.5, 1.0, Some(MachineLock::Always)));
        assert!(!at(0.0, 0.0, Some(MachineLock::Never)));
        assert!(!at(1.0, 0.0, Some(MachineLock::ByPower)) && !at(1.0, 1.0, Some(MachineLock::Always)), "open");
        assert!(at(1.0, 0.0, None), "a control looks at its power alone");
    }

    /// Halo CE Sapien 0x63CD3C: a position clip spans `frame count − 1`, or
    /// the whole count when it loops, so position 1 comes round to frame 0;
    /// `position not interpolated` (0x63CD52) cuts it to a whole frame, and
    /// a frame past the last lays nothing (0x58D9EC).
    #[test]
    fn a_halo_ce_position_clip_spans_its_count_by_its_flags() {
        let plain = PositionClipRule::default();
        assert_eq!(plain.clock(0.5, 10), Some(PlaybackClock::Ratio(0.5)));
        let loops = PositionClipRule { loops: true, whole_frames: false };
        assert_eq!(loops.clock(0.5, 10), Some(PlaybackClock::SkyOverlay { phase: 0.5 }));
        let whole = PositionClipRule { loops: false, whole_frames: true };
        // 9 · 0.5 = 4.5: frame 4; 9 · 1 = 9, the last.
        assert_eq!(whole.clock(0.5, 10), Some(PlaybackClock::WholeTicks { offset: 4 }));
        assert_eq!(whole.clock(1.0, 10), Some(PlaybackClock::WholeTicks { offset: 9 }));
        let both = PositionClipRule { loops: true, whole_frames: true };
        // 10 · 0.5 = 5; 10 · 1 = 10, past the last.
        assert_eq!(both.clock(0.5, 10), Some(PlaybackClock::WholeTicks { offset: 5 }));
        assert_eq!(both.clock(1.0, 10), None);
        assert!(both.may_lay_nothing());
        assert!(!whole.may_lay_nothing() && !loops.may_lay_nothing() && !plain.may_lay_nothing());
    }
}
