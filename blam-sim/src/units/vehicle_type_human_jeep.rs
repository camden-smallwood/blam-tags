//! H3 through H2AMP `c_vehicle_type_human_jeep::compute_function_value`.
//! The host supplies motion samples; the engine exports feed the object's
//! authored functions, including its `sound_engine_power` mapping.

use crate::game::game_time::AUTHORED_TICK_RATE;
use crate::tag_files::LoadedTag;
use crate::tag_files::tag_fields::elements;
use blam_tags::TagStruct;

const SHIFT_SECONDS: f32 = 0.45;

#[derive(Clone, Debug, PartialEq)]
pub struct JeepEngine {
    pub maximum_angular_velocity: f32,
    /// Halo 4 and H2AMP, whose vehicles all export `fake_audio_speed`.
    pub audio_speed: Option<FakeAudioSpeed>,
    pub gear_ratios: Vec<f32>,
    /// Whether the vehicle exports `abs_throttle` and `in_reverse`: Reach
    /// (Sapien 0x1410F6A20), Halo 4 and H2AMP do, Halo 3 (Sapien
    /// 0x14099D220) and ODST (tag_test 0x140B1E3D0) don't.
    pub exports_throttle: bool,
}

/// Halo 4 and H2AMP vehicle definition's `fake audio speed` parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FakeAudioSpeed {
    pub increase: f32,
    pub boost_increase: f32,
    pub decrease: f32,
    pub non_boost_limit: f32,
    pub max_speed_scale: f32,
}

impl FakeAudioSpeed {
    /// A field an older layout lacks reads 0, as in a tag made without it.
    fn read(root: TagStruct<'_>) -> Self {
        let read = |name| root.read_real(name).filter(|v| v.is_finite()).unwrap_or(0.0);
        Self {
            increase: read("fake audio speed - speed increase amount"),
            boost_increase: read("fake audio speed - boost speed increase amount"),
            decrease: read("fake audio speed - speed decrease amount"),
            non_boost_limit: read("fake audio speed - non-boost limit"),
            max_speed_scale: read("fake audio speed - max speed scale"),
        }
    }

    /// Whether the vehicle has a fake speed at all. Without a max speed
    /// scale the engine skips only this accumulator, which stays 0; the
    /// jeep's other exports go on (H4 Sapien 0x14124C540, H2AMP Sapien
    /// 0x14123CD74).
    pub fn runs(self) -> bool {
        self.max_speed_scale > 0.0
    }

    /// H4 tag_test 0x140F211A2 → 0x140F22027 (Sapien 0x14124C030), H2AMP
    /// tag_test 0x140F200B4 → 0x140F20F37 (Sapien 0x14123C880).
    /// One update per accepted game tick. Equality takes the falling branch;
    /// the accumulator can cross its target and only clamps to the unit range.
    pub fn advance(self, drive: &mut JeepDrive, ticks: u64) {
        if !self.runs() { return; }
        let [x, y, z] = drive.velocity;
        let speed = (x*x + y*y + z*z).sqrt() / self.max_speed_scale;
        let (target, rise) = if drive.boost {
            (speed, self.boost_increase)
        } else {
            (speed.min(self.non_boost_limit), self.increase)
        };
        for _ in 0..ticks {
            drive.rtpc_audio_speed = drive.fake_audio_speed;
            let delta = if target > drive.fake_audio_speed { rise } else { -self.decrease };
            drive.fake_audio_speed = (drive.fake_audio_speed + delta).clamp(0.0, 1.0);
        }
    }
}

/// Motion and seat inputs for one vehicle. The counter is time since the
/// last shift, in game ticks. A newly previewed vehicle is outside a shift.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JeepDrive {
    pub controlled: bool,
    pub seat_power: f32,
    pub angular_velocity: f32,
    pub shift_counter: Option<u32>,
    pub velocity: [f32; 3],
    pub boost: bool,
    pub fake_audio_speed: f32,
    /// The vehicle RTPC pass precedes the accumulator write each tick.
    pub rtpc_audio_speed: f32,
    pub throttle: [f32; 2],
    pub gear: Option<usize>,
    pub cruising_to_loaded: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JeepExports {
    pub controlled: bool,
    pub seat_power: f32,
    pub rpm: f32,
    pub engine_power: f32,
    pub force_active: bool,
    pub audio_speed: Option<f32>,
    pub rtpc_audio_speed: f32,
    pub speed_absolute: f32,
    /// None where the game's vehicles export no throttle.
    pub signed_throttle: Option<f32>,
    pub cruising: f32,
}

impl JeepExports {
    pub const POWER: &'static str = "engine_power";
    pub const RPM: &'static str = "engine_rpm";
    pub const CONTROL: &'static str = "driver_seat_occupied";
    pub const SEAT: &'static str = "driver_seat_power";
    pub const AUDIO_SPEED: &'static str = "fake_audio_speed";
    pub const ABS_THROTTLE: &'static str = "abs_throttle";
    pub const IN_REVERSE: &'static str = "in_reverse";
    pub const SPEED: &'static str = "speed_absolute";
    pub const CRUISING: &'static str = "engine_cruising";

    /// Every gen3 jeep exports its engine's names (H3 Sapien 0x140A15BB0,
    /// ODST tag_test 0x140BA4D70, Reach Sapien 0x1411A6950).
    pub fn value(self, name: &str) -> Option<f32> {
        match name {
            Self::CONTROL => Some(f32::from(self.controlled)),
            Self::SEAT => Some(self.seat_power),
            Self::RPM => Some(self.rpm),
            Self::POWER => Some(self.engine_power),
            Self::SPEED => Some(self.speed_absolute),
            Self::CRUISING => Some(self.cruising),
            Self::AUDIO_SPEED => self.audio_speed,
            Self::ABS_THROTTLE => self.signed_throttle.map(f32::abs),
            Self::IN_REVERSE => self.signed_throttle.map(|throttle| f32::from(throttle < 0.0)),
            _ => None,
        }
    }
}

impl JeepEngine {
    pub fn read(tag: &LoadedTag) -> Option<Self> {
        if tag.header.group_tag != u32::from_be_bytes(*b"vehi") {
            return None;
        }
        Self::read_vehicle(tag.root())
    }

    fn read_vehicle(root: TagStruct<'_>) -> Option<Self> {
        // Halo 2 stores the type and maximum on the vehicle itself and its
        // preview feeds normalized RPM directly, without Gen3 powered seats.
        if let Some(kind) = root.read_enum_option("type") {
            if kind != "human jeep" {
                return None;
            }
            let maximum_angular_velocity = root.read_real("engine max angular velocity")?;
            return (maximum_angular_velocity.is_finite() && maximum_angular_velocity >= 0.0).then_some(Self {
                maximum_angular_velocity,
                audio_speed: None,
                gear_ratios: Vec::new(),
                exports_throttle: false,
            });
        }
        if elements(root.descend("unit")?, "powered seats").is_empty() {
            return None;
        }
        let types = root.descend("physics types")?;
        let jeeps = elements(types, "type-human_jeep");
        let [jeep] = jeeps.as_slice() else { return None };
        let definition = jeep.descend("engine")?;
        let maximum_angular_velocity = definition.read_real("engine max angular velocity")?;
        let audio_speed = root.field("fake audio speed - max speed scale").map(|_| FakeAudioSpeed::read(root));
        // Reach adds this field to the engine struct in the same layout that
        // first exports throttle (Sapien 0x1410F6A20).
        let exports_throttle = definition.field("load and cruise sound").is_some();
        let gear_ratios = elements(definition, "gears").iter()
            .map(|gear| gear.read_real("gear ratio").filter(|v| v.is_finite()).unwrap_or(0.0)).collect();
        (maximum_angular_velocity.is_finite() && maximum_angular_velocity >= 0.0)
            .then_some(Self { maximum_angular_velocity, audio_speed, gear_ratios, exports_throttle })
    }

    /// Whether `name` is one of the exports this engine drives, so a
    /// function that imports it follows the simulation.
    pub fn drives(&self, name: &str) -> bool {
        !matches!(name, JeepExports::CONTROL | JeepExports::SEAT)
            && self.sample(JeepDrive::default(), AUTHORED_TICK_RATE).value(name).is_some()
    }

    /// MCC H3 0x1803BCAD3, ODST tag_test 0x140BA4DE9, Reach tag_test
    /// 0x140E6B7EC.
    /// Positive seat power enables the full value and forces activity even
    /// at zero speed. The separate controller gate belongs to the tag.
    pub fn sample(&self, drive: JeepDrive, tick_rate: f32) -> JeepExports {
        // tag_test: H4 0x140FC6490, H2AMP 0x140FC2E90. Transmission uses wheel
        // speed, cruising uses unshifted RPM. Neither is chassis velocity.
        let divide = |a: f32, b: f32| if b.abs() > 0.001 { a/b } else { 0.0 };
        let ratio = divide(drive.angular_velocity, self.maximum_angular_velocity);
        let rpm = (ratio * drive.rpm_scale(tick_rate)).clamp(0.0, 1.0);
        let gear = drive.gear.and_then(|i| self.gear_ratios.get(i)).copied().unwrap_or(0.0);
        let top = self.gear_ratios.last().copied().unwrap_or(0.0);
        let speed_absolute = divide((gear * drive.angular_velocity).abs(), (top * self.maximum_angular_velocity).abs()).clamp(0.0, 1.0);
        // tag_test: H4 0x140FB4790, H2AMP 0x140FBE960; Reach Sapien
        // 0x1411A2AC0. Reverse is a powered throttle condition, independent
        // of wheel direction or gear.
        let [forward, side] = drive.throttle;
        let signed_throttle = if forward == 0.0 { 0.0 } else {
            forward.signum() * forward.hypot(side).min(1.0) * drive.seat_power
        };
        let force_active = drive.seat_power > 0.0;
        let fake_speed_runs = self.audio_speed.is_some_and(FakeAudioSpeed::runs);
        JeepExports {
            controlled: drive.controlled,
            seat_power: drive.seat_power,
            rpm,
            engine_power: if force_active { rpm } else { 0.0 },
            force_active,
            audio_speed: self.audio_speed.map(|_| if fake_speed_runs { drive.fake_audio_speed } else { 0.0 }),
            rtpc_audio_speed: if fake_speed_runs { drive.rtpc_audio_speed } else { 0.0 },
            speed_absolute,
            signed_throttle: self.exports_throttle.then_some(signed_throttle),
            cruising: (ratio * (1.0-drive.cruising_to_loaded).clamp(0.0, 1.0)).clamp(0.0, 1.0),
        }
    }
}

impl JeepDrive {
    fn shift_ticks(rate: f32) -> u32 {
        ((SHIFT_SECONDS * AUTHORED_TICK_RATE).ceil() * rate / AUTHORED_TICK_RATE) as u32
    }

    /// `vehicle_engine_get_rpm_function_scale`: the cutoff is aligned to
    /// the authored clock; the curve uses the unrounded duration.
    fn rpm_scale(self, rate: f32) -> f32 {
        let Some(ticks) = self.shift_counter.filter(|&ticks| ticks < Self::shift_ticks(rate)) else { return 1.0 };
        let t = ticks as f32 / rate / SHIFT_SECONDS;
        0.5 + 0.5 * (1.0 - 2.0 * t).abs()
    }

    pub fn advance(&mut self, ticks: u64, rate: f32) {
        if let Some(counter) = self.shift_counter {
            let elapsed = u64::from(counter).saturating_add(ticks);
            self.shift_counter = (elapsed <= u64::from(Self::shift_ticks(rate))).then_some(elapsed as u32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::{TagFile, game::GameId};

    #[test]
    fn jeep_seat_gates_power_without_scaling_or_claiming_control() {
        let engine = JeepEngine { maximum_angular_velocity: 9.5, audio_speed: None, gear_ratios: vec![], exports_throttle: false };
        let mut drive = JeepDrive { angular_velocity: 4.75, ..Default::default() };
        let off = engine.sample(drive, 30.0);
        assert_eq!((off.rpm, off.engine_power, off.force_active), (0.5, 0.0, false));
        drive.seat_power = 0.01;
        let on = engine.sample(drive, 30.0);
        assert_eq!((on.controlled, on.engine_power, on.force_active), (false, 0.5, true));
        drive.angular_velocity = 0.0;
        let idle = engine.sample(drive, 30.0);
        assert_eq!((idle.engine_power, idle.force_active), (0.0, true));
        drive.angular_velocity = 1.0;
        assert_eq!(JeepEngine { maximum_angular_velocity: 0.0, ..engine }.sample(drive, 60.0).rpm, 0.0);
    }

    #[test]
    fn jeep_shift_matches_native_samples_and_elapsed_ticks() {
        let engine = JeepEngine { maximum_angular_velocity: 9.5, audio_speed: None, gear_ratios: vec![], exports_throttle: false };
        for rate in [30.0,60.0] {
            let mut drive = JeepDrive { controlled:true, seat_power:1.0, angular_velocity:4.75, shift_counter:Some(0), ..Default::default() };
            for (ticks, expected) in [(0,0.5),(3,0.3888889),(4,0.25925925),(7,0.5)] {
                drive.advance(ticks * (rate as u64 / 30),rate);
                assert!((engine.sample(drive,rate).engine_power - expected).abs() < 1e-6);
            }
            drive.advance(1,rate);
            assert_eq!(drive.shift_counter,None);
        }
    }

    #[test]
    fn fake_audio_speed_follows_native_warthog_updates() {
        let params = FakeAudioSpeed { increase: 0.002, boost_increase: 0.002, decrease: 0.02, non_boost_limit: 1.0, max_speed_scale: 5.0 };
        let mut drive = JeepDrive { velocity: [0.0, 3.0, 4.0], ..Default::default() };
        params.advance(&mut drive, 100);
        assert!((drive.fake_audio_speed-0.2).abs() < 1e-6);
        drive.boost = true;
        params.advance(&mut drive, 50);
        assert_eq!(drive.fake_audio_speed, 0.30000025);
        drive.velocity = [0.0; 3];
        drive.boost = false;
        params.advance(&mut drive, 20);
        assert_eq!(drive.fake_audio_speed, 0.0);
        drive.velocity = [-2.5, 0.0, 0.0];
        drive.fake_audio_speed = 0.5;
        params.advance(&mut drive, 1);
        assert_eq!(drive.fake_audio_speed, 0.48);
    }

    #[test]
    fn boost_bypasses_the_normal_cap_and_selects_its_own_increment() {
        let params = FakeAudioSpeed { increase: 0.125, boost_increase: 0.25, decrease: 0.0625, non_boost_limit: 0.5, max_speed_scale: 5.0 };
        let mut drive = JeepDrive { velocity: [5.0, 0.0, 0.0], ..Default::default() };
        params.advance(&mut drive, 5);
        assert_eq!(drive.fake_audio_speed, 0.4375);
        drive.boost = true;
        params.advance(&mut drive, 1);
        assert_eq!(drive.fake_audio_speed, 0.6875);
        params.advance(&mut drive, 2);
        assert_eq!(drive.fake_audio_speed, 1.0);
    }

    #[test]
    fn wwise_jeep_throttle_reverse_and_cruise_are_independent_of_boost() {
        let params = FakeAudioSpeed { increase: 0.002, boost_increase: 0.002, decrease: 0.02, non_boost_limit: 1.0, max_speed_scale: 5.0 };
        let jeep = JeepEngine { maximum_angular_velocity: 9.5, audio_speed: Some(params), gear_ratios: vec![-0.5, 0.75, 1.0, 1.2], exports_throttle: true };
        let mut drive = JeepDrive {
            velocity: [5.0,0.0,0.0], angular_velocity: 4.75, throttle: [-0.6,0.8],
            seat_power: 0.5, gear: Some(1), cruising_to_loaded: 0.25, ..Default::default()
        };
        params.advance(&mut drive, 2);
        let forward = jeep.sample(drive,60.0);
        assert_eq!(forward.value("abs_throttle"), Some(0.5));
        assert_eq!(forward.value("in_reverse"), Some(1.0));
        assert_eq!(forward.value("engine_cruising"), Some(0.375));
        assert!((forward.speed_absolute - 0.3125).abs() < f32::EPSILON);
        assert_eq!((forward.rtpc_audio_speed,forward.audio_speed), (0.002,Some(0.004)));
        drive.boost = true;
        drive.velocity[0] = -5.0;
        drive.gear = Some(0);
        drive.throttle = [0.0, 1.0];
        let reverse = jeep.sample(drive,60.0);
        assert_eq!(reverse.value("in_reverse"), Some(0.0));
        assert_eq!(reverse.value("abs_throttle"), Some(0.0));
        assert_eq!(reverse.cruising,forward.cruising);
        drive.seat_power = 0.0;
        drive.throttle = [-1.0,0.0];
        drive.gear = None;
        let coast = jeep.sample(drive,60.0);
        assert_eq!((coast.speed_absolute, coast.signed_throttle, coast.rpm), (0.0,Some(0.0),0.5));
        let disabled = FakeAudioSpeed { max_speed_scale: 0.0, ..params };
        let previous = drive;
        disabled.advance(&mut drive, 20);
        assert_eq!(drive,previous);
    }

    #[test]
    fn a_reloaded_engine_resamples_the_same_drive() {
        let running = FakeAudioSpeed { max_speed_scale: 4.0, ..Default::default() };
        let before = JeepEngine { maximum_angular_velocity: 8.0, audio_speed: Some(running), gear_ratios: vec![], exports_throttle: true };
        let after = JeepEngine {
            maximum_angular_velocity: 4.0,
            audio_speed: Some(FakeAudioSpeed { max_speed_scale: 0.0, ..running }),
            ..before.clone()
        };
        let drive = JeepDrive { angular_velocity: 2.0, seat_power: 0.75, fake_audio_speed: 0.4, rtpc_audio_speed: 0.3, ..Default::default() };
        let old = before.sample(drive, 60.0);
        let new = after.sample(drive, 60.0);
        assert_eq!((old.rpm, old.audio_speed), (0.25, Some(0.4)));
        assert_eq!((new.rpm, new.engine_power, new.audio_speed, new.rtpc_audio_speed), (0.5, 0.5, Some(0.0), 0.0));
    }

    /// A vehicle of `game` with one powered seat and a two-gear jeep engine.
    fn jeep_tag(game: GameId) -> TagFile {
        let mut tag = TagFile::new(blam_tags::test_kits::definitions_root().join(game.as_str()).join("vehicle.json")).expect("the vehicle definition loads");
        for path in ["unit/powered seats", "physics types/type-human_jeep", "physics types/type-human_jeep[0]/engine/gears", "physics types/type-human_jeep[0]/engine/gears"] {
            tag.root_mut().field_path_mut(path).expect(path).as_block_mut().expect(path).add_element();
        }
        for (path, value) in [
            ("physics types/type-human_jeep[0]/engine/engine max angular velocity", 9.5),
            ("physics types/type-human_jeep[0]/engine/gears[0]/gear ratio", -0.5),
            ("physics types/type-human_jeep[0]/engine/gears[1]/gear ratio", 1.25),
        ] {
            set_real(&mut tag, path, value);
        }
        tag
    }

    fn set_real(tag: &mut TagFile, path: &str, value: f32) {
        tag.root_mut().field_path_mut(path).expect(path).set(blam_tags::TagFieldData::Real(value)).expect(path);
    }

    #[test]
    fn halo2_uses_the_root_jeep_type_and_maximum_without_powered_seats() {
        let mut vehicle = TagFile::new(blam_tags::test_kits::definitions_root().join("halo2_mcc").join("vehicle.json"))
            .expect("the Halo 2 vehicle definition");
        let set_type = |vehicle: &mut TagFile, value| {
            vehicle.root_mut().field_path_mut("type").expect("vehicle type")
                .set(blam_tags::TagFieldData::ShortEnum { value, name: None }).expect("set vehicle type");
        };
        set_real(&mut vehicle, "engine max angular velocity", 9.5);
        set_type(&mut vehicle, 0);
        assert!(JeepEngine::read_vehicle(vehicle.root()).is_none(), "a human tank is not a jeep");
        set_type(&mut vehicle, 1);
        let jeep = JeepEngine::read_vehicle(vehicle.root()).expect("human jeep");
        assert_eq!(jeep.maximum_angular_velocity, 9.5);
        assert!(jeep.audio_speed.is_none() && !jeep.exports_throttle && jeep.gear_ratios.is_empty());
    }

    /// The names each game's jeep exports while driven, whatever its fake
    /// audio speed: a mongoose or a mammoth has no max speed scale.
    #[test]
    fn every_game_drives_its_own_jeep_exports() {
        let drive = JeepDrive {
            controlled: true, seat_power: 1.0, angular_velocity: 4.75, throttle: [-0.5, 0.0], gear: Some(1),
            cruising_to_loaded: 0.5, fake_audio_speed: 0.0, ..Default::default()
        };
        for (game, throttle, fakes_speed) in [
            (GameId::Halo3, false, false),
            (GameId::Halo3Odst, false, false),
            (GameId::HaloReach, true, false),
            (GameId::Halo4, true, true),
            (GameId::Halo2Amp, true, true),
        ] {
            let mut tag = jeep_tag(game);
            let engine = JeepEngine::read_vehicle(tag.root()).unwrap_or_else(|| panic!("{game:?}: a jeep with no fake audio speed settings"));
            assert_eq!(engine.audio_speed, fakes_speed.then_some(FakeAudioSpeed::default()), "{game:?}");
            let sample = engine.sample(drive, 60.0);
            for (name, value) in [
                (JeepExports::RPM, Some(0.5)),
                (JeepExports::POWER, Some(0.5)),
                (JeepExports::SPEED, Some(0.5)),
                (JeepExports::CRUISING, Some(0.25)),
                (JeepExports::AUDIO_SPEED, fakes_speed.then_some(0.0)),
                (JeepExports::ABS_THROTTLE, throttle.then_some(0.5)),
                (JeepExports::IN_REVERSE, throttle.then_some(1.0)),
            ] {
                assert_eq!(sample.value(name), value, "{game:?}: {name}");
                assert_eq!(engine.drives(name), value.is_some(), "{game:?}: {name}");
            }
            for name in [JeepExports::CONTROL, JeepExports::SEAT, "jump"] {
                assert!(!engine.drives(name), "{game:?}: {name} is not the engine's");
            }
            if fakes_speed {
                assert!(!engine.audio_speed.is_some_and(FakeAudioSpeed::runs), "{game:?}");
                set_real(&mut tag, "fake audio speed - max speed scale", 5.0);
                let engine = JeepEngine::read_vehicle(tag.root()).expect("a jeep");
                assert!(engine.audio_speed.is_some_and(FakeAudioSpeed::runs), "{game:?}");
            }
        }
    }
}
