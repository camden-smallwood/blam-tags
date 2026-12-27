//! What each type of object exports to its functions, from Halo 2 on, and what
//! a model's damage info makes of the vitalities.
//!
//! `object_get_function_value` (Ares `objects/objects.cpp:4022`; MCC
//! `halo3.dll` `sub_1803463B0`) asks the type's exporters before any function
//! of the tag (`object_type_compute_function_value`, `object_types.cpp:1726`:
//! each part of the type in turn, the object's first). An exporter's value is
//! clamped to [0, 1] and on when above 0.
//!
//! Reach and Halo 4 ask in the same order (the 360's symbolled builds:
//! Reach `object_get_function_value` 0x82B4B2C0, Halo 4 0x82A92870, which
//! asks its `function switches` after the functions, before the parent) and
//! hash `random_constant` the same way; their object parts claim names of
//! their own (Reach `object_compute_function_value` 0x82B52C00, Halo 4
//! 0x82BD95E0). Their unit parts gate the seat powers as
//! Halo 3's does (Reach `unit_compute_function_value` 0x82BA2670, Halo 4
//! 0x82A7B660: claimed only with the seat's power-valid bit) and their
//! device parts read as Halo 3's (Reach `device_compute_function_value`
//! 0x82C30C88). Their other type parts keep Halo 3's tables: every name
//! they claim reads 0 at rest in either game, so a name one claims and the
//! other does not differs only for an object whose own function block
//! makes it. Halo 2's parts are in
//! [`function_exports_halo2`].
//!
//! "At rest" is an object just placed and settled: alive, undamaged, nobody
//! in it or holding it, devices where their groups leave them, a few seconds
//! of game time gone (an equipment's `age` has run out).

use std::sync::{Arc, LazyLock};

use blam_tags::TagStruct;
use blam_tags::game::GameId;

use crate::game::game_time::STILL_TIME;
use crate::objects::function_exports_halo2;
use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_functions::read::FunctionInputs;
#[cfg(any(test, feature = "test-support"))]
use crate::objects::object_functions::read::{FunctionFlags, NamedObjectFunctions, ObjectFunction, ObjectFunctions};
use crate::objects::object_functions::state::mine_death;
use crate::objects::object_placement::ObjectType;

/// One part of a type: the names its exporter claims, with what an object at
/// rest gives each.
pub(crate) type ExportTable = &'static [(&'static str, f32)];

/// Whose exporters an object's type runs through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Exporters {
    Halo2,
    Halo3,
    Reach,
    Halo4,
}

impl Exporters {
    /// Campaign Evolved's tags are Reach's and Halo 5's come closest to Halo
    /// 4's; neither engine's exporters were read.
    fn of(game: GameId) -> Self {
        match game {
            // Halo CE's functions have no names to export.
            GameId::HaloCe | GameId::Halo3 | GameId::Halo3Odst => Self::Halo3,
            GameId::Halo2 => Self::Halo2,
            GameId::HaloReach | GameId::CampaignEvolved => Self::Reach,
            GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 | GameId::HaloCeSpeartest => Self::Halo4,
        }
    }

    /// The parts of `kind`, in the order the game asks them
    /// (`object_types.cpp`, each type's `part_definitions`).
    ///
    /// Scenery, crates, effect and sound scenery have the object part alone
    /// (`crate_compute_function_value` and `machine_compute_function_value`
    /// claim nothing). A terminal's own part (string ids 1002 to 1012) and a
    /// giant's (its buckling, claimed only above 0) are not followed.
    fn parts(self, kind: ObjectType) -> Vec<ExportTable> {
        let object = match self {
            Self::Halo2 => return function_exports_halo2::parts(kind).to_vec(),
            Self::Halo3 => OBJECT_REST,
            Self::Reach => REACH_OBJECT_REST,
            Self::Halo4 => HALO4_OBJECT_REST,
        };
        let mut parts = vec![object];
        if is_unit(kind) {
            parts.push(UNIT_REST);
        }
        if self == Self::Halo4 && matches!(kind, ObjectType::Weapon | ObjectType::Equipment) {
            parts.push(HALO4_ITEM_REST);
        }
        match kind {
            ObjectType::Biped => {
                parts.push(BIPED_REST);
                if self != Self::Halo3 {
                    parts.push(REACH_BIPED_EXTRA);
                }
            }
            ObjectType::Vehicle => parts.push(VEHICLE_REST),
            ObjectType::Weapon => parts.push(WEAPON_REST),
            ObjectType::Equipment => {
                parts.push(EQUIPMENT_REST);
                match self {
                    Self::Reach => parts.push(REACH_EQUIPMENT_EXTRA),
                    Self::Halo4 => parts.push(HALO4_EQUIPMENT_EXTRA),
                    Self::Halo2 | Self::Halo3 => {}
                }
            }
            ObjectType::Creature => parts.push(CREATURE_REST),
            ObjectType::Machine | ObjectType::Control | ObjectType::Terminal => parts.push(DEVICE_REST),
            ObjectType::Dispenser => parts.extend([DEVICE_REST, DISPENSER_EXTRA]),
            ObjectType::Scenery
            | ObjectType::SoundScenery
            | ObjectType::Crate
            | ObjectType::Giant
            | ObjectType::EffectScenery
            | ObjectType::LightFixture
            | ObjectType::ArgDevice
            | ObjectType::Spawner
            | ObjectType::Garbage
            | ObjectType::Projectile
            | ObjectType::Placeholder => {}
        }
        parts
    }

    /// Every name some type of the game exports, by number.
    fn known(self) -> &'static [FunctionName] {
        const KINDS: [ObjectType; 13] = [
            ObjectType::Biped,
            ObjectType::Vehicle,
            ObjectType::Weapon,
            ObjectType::Equipment,
            ObjectType::Scenery,
            ObjectType::Machine,
            ObjectType::Control,
            ObjectType::Terminal,
            ObjectType::Dispenser,
            ObjectType::Creature,
            ObjectType::Giant,
            ObjectType::LightFixture,
            ObjectType::Projectile,
        ];
        fn found(exporters: Exporters) -> Box<[FunctionName]> {
            let parts = KINDS.into_iter().flat_map(|kind| exporters.parts(kind)).flat_map(|part| part.iter());
            let mut names: Vec<FunctionName> = parts.map(|(name, _)| FunctionName::of(name)).collect();
            names.extend(SEAT_POWERS.map(FunctionName::of));
            if exporters != Exporters::Halo2 {
                names.push(FunctionName::DEATH);
            }
            names.sort_unstable_by_key(|name| name.number());
            names.dedup();
            names.into()
        }
        static HALO2: LazyLock<Box<[FunctionName]>> = LazyLock::new(|| found(Exporters::Halo2));
        static HALO3: LazyLock<Box<[FunctionName]>> = LazyLock::new(|| found(Exporters::Halo3));
        static REACH: LazyLock<Box<[FunctionName]>> = LazyLock::new(|| found(Exporters::Reach));
        static HALO4: LazyLock<Box<[FunctionName]>> = LazyLock::new(|| found(Exporters::Halo4));
        match self {
            Self::Halo2 => &HALO2,
            Self::Halo3 => &HALO3,
            Self::Reach => &REACH,
            Self::Halo4 => &HALO4,
        }
    }
}

fn is_unit(kind: ObjectType) -> bool {
    matches!(kind, ObjectType::Biped | ObjectType::Vehicle | ObjectType::Giant)
}

/// The type of an object by the root struct of its tag, whose name begins with
/// its group's (`vehicle_group`, `device_machine_struct_definition`).
fn kind_of(object: &TagStruct<'_>) -> ObjectType {
    const KINDS: [(&str, ObjectType); 19] = [
        ("biped", ObjectType::Biped),
        ("vehicle", ObjectType::Vehicle),
        ("weapon", ObjectType::Weapon),
        ("equipment", ObjectType::Equipment),
        ("scenery", ObjectType::Scenery),
        ("device_machine", ObjectType::Machine),
        ("device_control", ObjectType::Control),
        ("device_terminal", ObjectType::Terminal),
        ("device_light_fixture", ObjectType::LightFixture),
        ("device_arg_device", ObjectType::ArgDevice),
        ("device_dispenser", ObjectType::Dispenser),
        ("sound_scenery", ObjectType::SoundScenery),
        ("effect_scenery", ObjectType::EffectScenery),
        ("crate", ObjectType::Crate),
        ("creature", ObjectType::Creature),
        ("giant", ObjectType::Giant),
        ("garbage", ObjectType::Garbage),
        ("projectile", ObjectType::Projectile),
        ("spawner", ObjectType::Spawner),
    ];
    let name = object.name();
    // The object part alone for a struct that is none of them.
    KINDS.iter().find(|(group, _)| name.starts_with(group)).map_or(ObjectType::Placeholder, |(_, kind)| *kind)
}

/// `driver_seat_power` and `gunner_seat_power`: 0 with nobody in the seat, and
/// claimed only by a unit with that many `powered seats`.
const SEAT_POWERS: [&str; 2] = ["driver_seat_power", "gunner_seat_power"];

/// `object_compute_function_value` (Ares `objects.cpp:5507`): every name it
/// claims, with its value at rest. The vitalities, `shield_depleted`,
/// `variant` and `random_constant` are the object's own
/// ([`TypeExports::value`], [`FunctionInputs::at_rest`]), and so are `compass`
/// ([`FunctionInputs::set_compass`]) and the PC's `time_*` and `holiday`
/// ([`FunctionInputs::set_wall_clock`]). The game engine's `oddball_effect`,
/// `mp_goal_active` and teleporter values are 0 (no game engine runs), and so
/// is `flashlights_allowed`, as `game_flashlight_magnitude` gives with the
/// flashlight not allowed.
const OBJECT_REST: ExportTable = &[
    ("zero", 0.0),
    ("one", 1.0),
    ("current_body_damage", 0.0),
    ("current_shield_damage", 0.0),
    ("body_vitality", 1.0),
    ("shield_depleted", 0.0),
    ("shield_vitality", 1.0),
    ("random_constant", 0.0),
    ("alive", 1.0),
    ("compass", 0.0),
    ("variant", 0.0),
    // `shield_vitality − 1`, clamped: 0 for a shield at full.
    ("object_overshield_amount", 0.0),
    // `compute_electrical_power`: always 1.
    ("electrical_power", 1.0),
    // `compute_all_quiet`: 1 with no loud noise yet.
    ("all_quiet", 1.0),
    ("time_hours", 0.0),
    ("time_minutes", 0.0),
    ("time_seconds", 0.0),
    // `compute_morse_code`: always 1.
    ("morse_code", 1.0),
    ("flashlights_allowed", 0.0),
    ("holiday", 0.0),
    ("oddball_effect", 0.0),
    ("mp_goal_active", 0.0),
    ("scripted_object_function_a", 0.0),
    ("scripted_object_function_b", 0.0),
    ("scripted_object_function_c", 0.0),
    ("scripted_object_function_d", 0.0),
    ("phantom_power", 0.0),
    ("phantom_speed", 0.0),
    ("phantom_on", 0.0),
    ("jetpack_exhaust", 0.0),
    ("teleporter_active", 0.0),
    ("teleporter_blocked", 0.0),
    ("teleporter_cannot_send", 0.0),
    ("teleporter_sent", 0.0),
];

/// Reach's `object_compute_function_value` (the 360's 0x82B52C00, names by
/// its constant string-id table): Halo 3's names but `jetpack_exhaust`
/// (Reach's biped part claims it), with `active_shield_vitality` (the
/// object's own), `cinematic_in_progress`, `in_phantom`,
/// `impending_reinforcement`, `rain_intensity` (the weather's, read 0 [no
/// weather runs]) and the animation functions (no animation plays at
/// rest).
const REACH_OBJECT_REST: ExportTable = &[
    ("zero", 0.0),
    ("one", 1.0),
    ("current_body_damage", 0.0),
    ("current_shield_damage", 0.0),
    ("body_vitality", 1.0),
    ("shield_vitality", 1.0),
    ("active_shield_vitality", 1.0),
    ("object_overshield_amount", 0.0),
    ("alive", 1.0),
    ("compass", 0.0),
    ("variant", 0.0),
    ("random_constant", 0.0),
    ("cinematic_in_progress", 0.0),
    ("shield_depleted", 0.0),
    ("phantom_speed", 0.0),
    ("phantom_power", 0.0),
    ("phantom_on", 0.0),
    ("in_phantom", 0.0),
    ("impending_reinforcement", 0.0),
    ("electrical_power", 1.0),
    ("all_quiet", 1.0),
    ("time_hours", 0.0),
    ("time_minutes", 0.0),
    ("time_seconds", 0.0),
    ("morse_code", 1.0),
    ("holiday", 0.0),
    ("rain_intensity", 0.0),
    ("flashlights_allowed", 0.0),
    ("scripted_object_function_a", 0.0),
    ("scripted_object_function_b", 0.0),
    ("scripted_object_function_c", 0.0),
    ("scripted_object_function_d", 0.0),
    ("animation_event_function_a", 0.0),
    ("animation_event_function_b", 0.0),
    ("animation_event_function_c", 0.0),
    ("animation_event_function_d", 0.0),
    ("animation_object_function_a", 0.0),
    ("animation_object_function_b", 0.0),
    ("animation_object_function_c", 0.0),
    ("animation_object_function_d", 0.0),
    ("oddball_effect", 0.0),
    ("mp_goal_active", 0.0),
    ("teleporter_active", 0.0),
    ("teleporter_blocked", 0.0),
    ("teleporter_cannot_send", 0.0),
    ("teleporter_sent", 0.0),
];

/// Halo 4's `object_compute_function_value` (the 360's 0x82BD95E0, names by
/// its constant string-id table): Reach's, less the game engine's
/// `oddball_effect` and `mp_goal_active` (Halo 4's engine values take
/// their place), with `age` for every object (seconds since its creation
/// over 5: [`RestFacts::own`]), the dissolve and Megalo values (no
/// dissolve, no Megalo script at rest), `language_over_50` (the visual
/// language's index over 50: 0, English), the clocks `time`, `render_time`
/// and `parent_time` (not followed: 0) and `self_illum_intensity` (the
/// object's self-illumination controller's, none at rest).
const HALO4_OBJECT_REST: ExportTable = &[
    ("zero", 0.0),
    ("one", 1.0),
    ("dissolving_amount", 0.0),
    ("dissolving_or_camo", 0.0),
    ("megalo_object_function_0", 0.0),
    ("megalo_object_function_1", 0.0),
    ("megalo_object_function_2", 0.0),
    ("megalo_object_function_3", 0.0),
    ("megalo_object_function_4", 0.0),
    ("megalo_object_function_5", 0.0),
    ("megalo_object_function_6", 0.0),
    ("megalo_object_function_7", 0.0),
    ("megalo_timer_object_function", 0.0),
    ("megalo_timer_object_function_ones", 0.0),
    ("megalo_timer_object_function_tens", 0.0),
    ("megalo_timer_object_function_hundreds", 0.0),
    ("megalo_timer_object_function_present", 0.0),
    ("language_over_50", 0.0),
    ("time", 0.0),
    ("render_time", 0.0),
    ("parent_time", 0.0),
    ("current_body_damage", 0.0),
    ("current_shield_damage", 0.0),
    ("body_vitality", 1.0),
    ("shield_vitality", 1.0),
    ("active_shield_vitality", 1.0),
    ("object_overshield_amount", 0.0),
    ("alive", 1.0),
    ("compass", 0.0),
    ("variant", 0.0),
    ("age", 0.0),
    ("random_constant", 0.0),
    ("cinematic_in_progress", 0.0),
    ("shield_depleted", 0.0),
    ("phantom_speed", 0.0),
    ("phantom_power", 0.0),
    ("phantom_on", 0.0),
    ("in_phantom", 0.0),
    ("impending_reinforcement", 0.0),
    ("electrical_power", 1.0),
    ("all_quiet", 1.0),
    ("time_hours", 0.0),
    ("time_minutes", 0.0),
    ("time_seconds", 0.0),
    ("morse_code", 1.0),
    ("holiday", 0.0),
    ("rain_intensity", 0.0),
    ("flashlights_allowed", 0.0),
    ("self_illum_intensity", 0.0),
    ("scripted_object_function_a", 0.0),
    ("scripted_object_function_b", 0.0),
    ("scripted_object_function_c", 0.0),
    ("scripted_object_function_d", 0.0),
    ("animation_object_function_a", 0.0),
    ("animation_object_function_b", 0.0),
    ("animation_object_function_c", 0.0),
    ("animation_object_function_d", 0.0),
    ("engine_value_a", 0.0),
    ("engine_value_b", 0.0),
    ("engine_value_c", 0.0),
    ("engine_value_d", 0.0),
    ("teleporter_active", 0.0),
    ("teleporter_blocked", 0.0),
    ("teleporter_cannot_send", 0.0),
    ("teleporter_sent", 0.0),
];

/// Reach's and Halo 4's biped parts also claim `jetpack_exhaust` (1 while
/// the gravity scale is under 1: 0 at rest) and `flight_animation_mode`
/// (Reach `biped_compute_function_value` 0x82C04760).
const REACH_BIPED_EXTRA: ExportTable = &[("jetpack_exhaust", 0.0), ("flight_animation_mode", 0.0)];

/// `unit_compute_function_value` (Ares `units/units.cpp:952`) for a unit
/// nobody controls. `driver_seat_power` and `gunner_seat_power` it claims
/// only for a unit with that many `powered seats` (`unit_new` sets
/// `seat_power_valid_flags`), so they are not here ([`SEAT_POWERS`]).
/// `weapon_illumination`, `barrel_spin` and `barrel_spin_rate` it passes to
/// a weapon in hand, and no initial weapon is created; the emblem names
/// need a player or the UI shell.
const UNIT_REST: ExportTable = &[
    ("crouch", 0.0),
    ("active_camouflage", 0.0),
    ("emp_disabled", 0.0),
    ("boost", 0.0),
    ("aiming_change", 0.0),
    ("horizontal_aiming_change", 0.0),
    ("mouth_aperture", 0.0),
    ("integrated_light_power", 0.0),
    // Alive, and not told it cannot.
    ("can_blink", 1.0),
    ("driver_seat_occupied", 0.0),
    ("gunner_seat_occupied", 0.0),
    // `unit_get_open_amount`: 1 unless opening or closing. A placed vehicle
    // brings its own two ([`FunctionInputs::at_rest`]).
    ("unit_open", 1.0),
    ("unit_closed", 0.0),
    ("vertical_thrust", 0.0),
];

/// `biped_compute_function_value` (Ares `units/bipeds.cpp:768`): `flight`
/// and `combat_status` it always claims. `stunned` only while stunned, and
/// `flying_speed` only for a biped that flies (not followed: not claimed).
const BIPED_REST: ExportTable = &[("flight", 0.0), ("combat_status", 0.0)];

/// `vehicle_compute_function_value` (Ares `units/vehicles.cpp:869`), after
/// its physics type's own (`c_vehicle_type_*::compute_function_value`): all
/// at rest with the engine off and no seat powered (a jeep's, tank's or
/// chopper's `engine_power` is off with `seat_power[0]` at 0). The type
/// names are claimed here whatever the vehicle's physics type; a ghost's
/// `anti_gravity_engine_position` runs with the game clock and a hornet's
/// `gear_position` starts where its physics leaves it, both read 0
/// (not followed). `boost` the unit part claims first.
const VEHICLE_REST: ExportTable = &[
    ("mean_antigrav", 0.0),
    ("jump", 0.0),
    ("wingtip_contrail", 0.0),
    ("emitting", 0.0),
    ("surge", 0.0),
    ("phase", 0.0),
    ("engine_power", 0.0),
    ("engine_power_left", 0.0),
    ("engine_power_right", 0.0),
    ("engine_rpm", 0.0),
    ("engine_cruising", 0.0),
    ("speed_absolute", 0.0),
    ("tread_grind", 0.0),
    ("left_tread_position", 0.0),
    ("right_tread_position", 0.0),
    ("left_tread_velocity", 0.0),
    ("right_tread_velocity", 0.0),
    ("front_left_tire_position", 0.0),
    ("front_right_tire_position", 0.0),
    ("back_left_tire_position", 0.0),
    ("back_right_tire_position", 0.0),
    ("front_left_tire_velocity", 0.0),
    ("front_right_tire_velocity", 0.0),
    ("back_left_tire_velocity", 0.0),
    ("back_right_tire_velocity", 0.0),
    ("turn_absolute", 0.0),
    ("thrust", 0.0),
    ("hover", 0.0),
    ("anti_gravity_strength", 0.0),
    ("anti_gravity_engine_position", 0.0),
    ("gear_position", 0.0),
    ("wingtip_contrail_new", 0.0),
];

/// `weapon_compute_function_value` (Ares `items/weapons.cpp:1827`) for a
/// weapon lying where it was placed: unpowered (`weapon_new` leaves
/// `current_power` 0), cold, not fired, not in a hand nor stowed, age 0, so
/// `turned_on`. Its ammunition is the magazines' ([`RestFacts::own`]).
const WEAPON_REST: ExportTable = &[
    ("ready", 0.0),
    ("overheated", 0.0),
    ("power", 0.0),
    ("active_camouflage", 0.0),
    ("flashlight_intensity", 0.0),
    ("heat", 0.0),
    ("turned_on", 1.0),
    ("turning_on", 0.0),
    ("illumination", 0.0),
    ("primary_ammunition", 0.0),
    ("secondary_ammunition", 0.0),
    ("primary_ammunition_ones", 0.0),
    ("primary_ammunition_tens", 0.0),
    ("primary_ejection_port", 0.0),
    ("secondary_ejection_port", 0.0),
    ("primary_rate_of_fire", 0.0),
    ("secondary_rate_of_fire", 0.0),
    ("primary_barrel_firing", 0.0),
    ("secondary_barrel_firing", 0.0),
    ("primary_barrel_firing_single", 0.0),
    ("primary_barrel_firing_dual_left", 0.0),
    ("primary_barrel_firing_dual_right", 0.0),
    ("primary_firing", 0.0),
    ("secondary_firing", 0.0),
    ("primary_charged", 0.0),
    ("secondary_charged", 0.0),
    ("age", 0.0),
    ("primary_trigger_down", 0.0),
    ("secondary_trigger_down", 0.0),
    ("barrel_spin", 0.0),
    ("barrel_spin_rate", 0.0),
    ("weapon_battery_empty", 0.0),
    ("bomb_arming_amount", 0.0),
    ("bomb_is_unarmed", 0.0),
    ("bomb_is_arming", 0.0),
    ("bomb_is_armed", 0.0),
    ("warthog_chaingun_illumination", 0.0),
    ("stowed", 0.0),
];

/// `equipment_compute_function_value` (Ares `items/equipment.cpp:460`):
/// `age` is the seconds since creation over the birth period, run out at
/// rest. `death` only a proximity mine claims.
const EQUIPMENT_REST: ExportTable = &[("age", 1.0)];

/// What Reach's exporter adds (Sapien 0x14112B2A0): the equipment's own
/// ([`RestFacts::energy`]).
const REACH_EQUIPMENT_EXTRA: ExportTable = &[("on", 0.0), ("energy", 0.0), ("energy_burned", 0.0)];

/// Halo 4's and H2A's (H4 Sapien 0x141273670, H2A Sapien 0x1412529D0):
/// Reach's and the height of a jet pack nobody wears.
const HALO4_EQUIPMENT_EXTRA: ExportTable = &[("on", 0.0), ("energy", 0.0), ("energy_burned", 0.0), ("jetpack_height", 0.0)];

/// Halo 4's and H2A's item part (H4 Sapien 0x141280910, H2A Sapien
/// 0x141281450): 1 while a unit's inventory holds it.
const HALO4_ITEM_REST: ExportTable = &[("in_inventory", 0.0)];

/// `device_compute_function_value` (Ares `devices/devices.cpp:439`) for a
/// device standing still at its groups' values: `position`, `power`,
/// `locked` and `loop` follow them ([`FunctionInputs::at_rest`]); these are what
/// a placement with neither `initially open` nor `initially off` gives.
const DEVICE_REST: ExportTable = &[
    ("position", 0.0),
    ("power", 1.0),
    ("change_in_power", 0.0),
    ("change_in_position", 0.0),
    ("locked", 0.0),
    ("delay", 0.0),
    ("loop", 1.0),
];

/// What the device part adds for a dispenser (Halo 4 Sapien `0x1412BBD00`,
/// H2A `0x1412BA6D0`): its cooldown, which starts as it is made, and whether
/// that is over ([`FunctionInputs::set_cooldown`]).
const DISPENSER_EXTRA: ExportTable = &[("cooldown", 0.0), ("ready", 0.0)];

/// `creature_compute_function_value` (Ares `creatures/creatures.cpp:323`).
const CREATURE_REST: ExportTable = &[("shooting", 0.0)];

/// What an object's type exports to its functions, all games from Halo 2 on.
#[derive(Debug, Clone)]
pub struct TypeExports {
    pub game: GameId,
    pub kind: ObjectType,
    pub damage: DamageExports,
    /// Every name its parts claim with the value at rest, by the name's
    /// number; of a name two parts claim, the first's.
    rest: Arc<[(FunctionName, f32)]>,
}

/// What of a definition decides the exports beside its type.
#[derive(Debug, Clone, Copy, Default)]
struct RestFacts {
    /// The model's variants.
    variants: usize,
    /// The unit's `powered seats`.
    powered_seats: usize,
    /// A weapon's first two magazines: rounds loaded at creation
    /// (`weapon_new`: `min(rounds total initial, rounds loaded maximum)`)
    /// and the maximum.
    magazines: [Option<(i32, i32)>; 2],
    /// An equipment's proximity mine: its `self destruct time`.
    mine_timeout: Option<f32>,
    /// From Reach on, the energy that equipment nobody used holds.
    energy: f32,
}

impl RestFacts {
    fn read(object: &TagStruct<'_>, model: Option<&TagStruct<'_>>, exporters: Exporters) -> Self {
        let magazines = object.holder_of("magazines").map(|holder| holder.elements("magazines")).unwrap_or_default();
        let magazine = |index: usize| {
            let magazine = magazines.get(index)?;
            let maximum = magazine.int("rounds loaded maximum") as i32;
            Some(((magazine.int("rounds total initial") as i32).min(maximum), maximum))
        };
        // Reach equipment is created full (Sapien 0x14112C480), Halo 4's at
        // its `initial energy` (Sapien 0x141274150).
        let created = if exporters == Exporters::Reach { 1.0 } else { object.real("initial energy") };
        // An ability holds the mine's fields from Halo 4 on.
        let abilities = object.elements("abilities");
        let mine = std::iter::once(object).chain(&abilities).find_map(|holder| holder.elements("proximity mine").into_iter().next());
        Self {
            variants: model.map_or(0, |model| model.elements("variants").len()),
            powered_seats: object.holder_of("powered seats").map_or(0, |holder| holder.elements("powered seats").len()),
            magazines: [magazine(0), magazine(1)],
            mine_timeout: mine.map(|mine| mine.real("self destruct time")),
            energy: (created + object.real("inactive energy rate") * STILL_TIME).clamp(0.0, 1.0),
        }
    }

    /// What `name` reads at rest where that is not the table's constant.
    fn own(&self, name: &str, kind: ObjectType, exporters: Exporters) -> Option<f32> {
        // `variant_index` 0: `(0 + 1) / count`.
        if name == "variant" && self.variants > 0 {
            return Some(1.0 / self.variants as f32);
        }
        // Halo 2's weapon part reads new and full (`sub_8A0000`).
        if exporters == Exporters::Halo2 {
            return None;
        }
        let ammunition = |magazine: Option<(i32, i32)>| match magazine {
            Some((loaded, maximum)) if maximum != 0 => loaded as f32 / maximum as f32,
            _ => 0.0,
        };
        let digit = |divisor: i32| self.magazines[0].map_or(0.0, |(loaded, _)| (loaded / divisor).rem_euclid(10) as f32 * 0.1);
        let weapon = kind == ObjectType::Weapon;
        Some(match name {
            // Halo 4's object part: seconds since creation over 5. Its
            // equipment's `age` is this one: the object part answers first.
            "age" if exporters == Exporters::Halo4 => STILL_TIME / 5.0,
            // Reach's `weapon_compute_function_value` (reach_tag_test
            // 0x140DEC1B0, string id 474): `turned_on` is 1 only while the
            // weapon is in a unit's inventory (`sub_140E26470`: item state
            // 1, `inventory_unit_index` set), not holstered and done turning
            // on; a weapon lying where it was placed reads 0 (Halo 3's
            // `weapon_compute_function_value` gives it 1).
            "turned_on" if weapon && exporters == Exporters::Reach => 0.0,
            "primary_ammunition" if weapon => ammunition(self.magazines[0]),
            "secondary_ammunition" if weapon => ammunition(self.magazines[1]),
            "primary_ammunition_ones" if weapon => digit(1),
            "primary_ammunition_tens" if weapon => digit(10),
            "energy" if kind == ObjectType::Equipment => self.energy,
            _ => return None,
        })
    }
}

impl TypeExports {
    pub(super) fn read(object: &TagStruct<'_>, model: Option<&TagStruct<'_>>, game: GameId) -> Self {
        let facts = RestFacts::read(object, model, Exporters::of(game));
        Self::new(game, kind_of(object), DamageExports::read(game, model), &facts)
    }

    fn new(game: GameId, kind: ObjectType, damage: DamageExports, facts: &RestFacts) -> Self {
        let exporters = Exporters::of(game);
        let mut rest: Vec<(FunctionName, f32)> = Vec::new();
        for (name, constant) in exporters.parts(kind).into_iter().flat_map(|part| part.iter()) {
            let value = damage.at_rest(name, exporters).or_else(|| facts.own(name, kind, exporters)).unwrap_or(*constant);
            rest.push((FunctionName::of(name), value.clamp(0.0, 1.0)));
        }
        if is_unit(kind) && exporters != Exporters::Halo2 {
            rest.extend(SEAT_POWERS.iter().take(facts.powered_seats).map(|name| (FunctionName::of(name), 0.0)));
        }
        if let Some(timeout) = facts.mine_timeout.filter(|_| kind == ObjectType::Equipment) {
            rest.push((FunctionName::DEATH, mine_death(timeout, STILL_TIME)));
        }
        if game == GameId::Halo2Amp && kind.is_device() {
            rest.push((FunctionName::POSITION_WITH_DIRECTION, 0.0));
        }
        // Stable, so the first part's stays the first of a name.
        rest.sort_by_key(|(name, _)| name.number());
        rest.dedup_by_key(|(name, _)| *name);
        Self { game, kind, damage, rest: rest.into() }
    }

    fn at_rest(&self, name: FunctionName) -> Option<f32> {
        let at = self.rest.binary_search_by_key(&name.number(), |(held, _)| held.number()).ok()?;
        Some(self.rest[at].1)
    }

    /// Whether an exporter of the type answers `name`.
    pub(crate) fn claims(&self, name: FunctionName) -> bool {
        self.at_rest(name).is_some()
    }

    /// Whether another type of the game, or another definition of this one,
    /// exports `name` and this does not.
    pub(super) fn forbids(&self, name: FunctionName) -> bool {
        let known = Exporters::of(self.game).known();
        !self.claims(name) && known.binary_search_by_key(&name.number(), |held| held.number()).is_ok()
    }

    /// What the type exports for `name` with `inputs` set; none for a name it
    /// does not claim. The shield's other names follow its vitality, and all
    /// of them the object's death.
    pub(super) fn value(&self, name: FunctionName, inputs: &FunctionInputs) -> Option<f32> {
        let rest = self.at_rest(name)?;
        if let Some(value) = inputs.get(name) {
            return Some(value);
        }
        let alive = inputs.get(FunctionName::ALIVE).is_none_or(|alive| alive > 0.0);
        let shield = || inputs.get(FunctionName::SHIELD_VITALITY);
        Some(match name {
            FunctionName::SHIELD_DEPLETED => {
                let left = shield().unwrap_or(f32::from(u8::from(alive && self.damage.shield)));
                let empty = left == 0.0 && (self.damage.shield_capacity || self.game == GameId::Halo2);
                f32::from(u8::from(empty))
            }
            FunctionName::ACTIVE_SHIELD_VITALITY if !alive => f32::from(u8::from(self.damage.active_shield_after_death)),
            FunctionName::ACTIVE_SHIELD_VITALITY if self.damage.active_shield => shield().unwrap_or(rest),
            FunctionName::BODY_VITALITY | FunctionName::SHIELD_VITALITY if !alive => 0.0,
            _ => rest,
        })
    }
}

/// The damage state an object's exporter reads. From Reach on, the primary
/// shield and the last eligible active shield can be different sections.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DamageExports {
    /// The model's damage info has a body and a shield
    /// (`object_initialize_vitality`, Ares `damage.cpp:636`).
    pub body: bool,
    pub shield: bool,
    /// The shield has a maximum above 0, whether or not it is switched on.
    pub shield_capacity: bool,
    pub active_shield: bool,
    pub active_shield_after_death: bool,
    pub cannot_die: bool,
}

impl DamageExports {
    /// Halo 2, Halo 3 and ODST read `new damage info`; Reach, Halo 4 and H2A
    /// read the inline `damage info` and leave the older block alone. `model`
    /// is the root of a `.model`; Halo CE has none.
    pub(crate) fn read(game: GameId, model: Option<&TagStruct<'_>>) -> Self {
        let Some(model) = model else {
            return Self::default();
        };
        match Exporters::of(game) {
            Exporters::Reach | Exporters::Halo4 => Self::of_sections(model),
            Exporters::Halo2 | Exporters::Halo3 => Self::of_body_and_shield(model),
        }
    }

    /// `object_initialize_vitality` (Ares `damage.cpp:636`): one maximum for
    /// the body and one for the shield. Depletion takes both, and asks no
    /// flag first (H3 Sapien 0x14099AE00, ODST Sapien 0x140A3A960). Halo 2
    /// keeps the two beside each other, the later two in a struct each.
    fn of_body_and_shield(model: &TagStruct<'_>) -> Self {
        let damage = model.elements("new damage info").first().copied();
        let has = |field: &str| damage.and_then(|damage| damage.holder_of(field)).is_some_and(|holder| holder.real(field) > 0.0);
        let shield = has("maximum shield vitality");
        Self {
            body: has("maximum vitality"),
            shield,
            shield_capacity: shield,
            active_shield: shield,
            active_shield_after_death: false,
            cannot_die: false,
        }
    }

    /// Reach Sapien: the primary shield 0x1410F5CA0, the body 0x1410F5B70,
    /// the shield 0x1410F5F70, the active shield 0x1410F58A0; death
    /// 0x1410F56E0 → 0x141173BE0, refused by 0x1411750C0.
    ///
    /// H4 360 `object_get_damage_info` 0x82964588 uses the inline struct at
    /// model +256. Its legacy block is read only by the separate `_old`
    /// accessor (0x84BCA690). Creation (0x84B43360, 0x84B38F48) initializes
    /// every section to one, disables `starts inactive` sections, then writes
    /// the primary body and shield to one only for positive initial capacity.
    fn of_sections(model: &TagStruct<'_>) -> Self {
        let Some(info) = model.descend("damage info").filter(|info| info.real("maximum vitality") > 0.0) else {
            return Self::default();
        };
        let sections = info.elements("damage sections");
        let has_material = |section: &TagStruct<'_>| !section.string_id("shield material name").is_empty();
        let has_capacity = |section: &TagStruct<'_>| section.real("vitality percentage") > 0.0;
        let enabled = |section: &TagStruct<'_>| !section.has_flag("flags", "starts inactive");
        let primary = sections.iter().position(has_material);
        let shield = primary.and_then(|at| sections.get(at)).filter(|section| has_capacity(section));
        let is_active_shield = |section: &TagStruct<'_>| has_material(section) && has_capacity(section) && enabled(section);
        Self {
            body: sections.first().is_some_and(has_capacity),
            shield: shield.is_some_and(enabled),
            shield_capacity: shield.is_some(),
            active_shield: sections.iter().any(is_active_shield),
            // Body depletion also clears the primary shield and the sections
            // flagged to take full damage when the object dies (H4 360
            // 0x84B259F0, Reach Sapien 0x141169B40).
            active_shield_after_death: sections.iter().enumerate().any(|(at, section)| {
                at != 0 && Some(at) != primary && is_active_shield(section) && !section.has_flag("flags", "takes full dmg when object dies")
            }),
            cannot_die: info.has_flag("flags", "cannot die from damage"),
        }
    }

    /// The vitality names while the object lives.
    fn at_rest(self, name: &str, exporters: Exporters) -> Option<f32> {
        let on = match name {
            "body_vitality" => self.body,
            "shield_vitality" => self.shield,
            "active_shield_vitality" => self.active_shield,
            // H4 360 0x82BD95E0, string 0x2AF, and Reach Sapien 0x1410797D0:
            // no capacity means no depletion. Halo 2 (`sub_86A360`) reads a
            // shield that is not there as an empty one.
            "shield_depleted" => !self.shield && (self.shield_capacity || exporters == Exporters::Halo2),
            _ => return None,
        };
        Some(f32::from(u8::from(on)))
    }

    /// What the names that follow the vitality read of loose equipment, while
    /// it lives or once it is depleted; none for any other name.
    pub(super) fn value(self, name: FunctionName, alive: bool) -> Option<f32> {
        let on = match name {
            FunctionName::ALIVE => alive,
            FunctionName::BODY_VITALITY => alive && self.body,
            FunctionName::SHIELD_VITALITY => alive && self.shield,
            FunctionName::ACTIVE_SHIELD_VITALITY if alive => self.active_shield,
            FunctionName::ACTIVE_SHIELD_VITALITY => self.active_shield_after_death,
            FunctionName::SHIELD_DEPLETED => self.shield_capacity && !(alive && self.shield),
            _ => return None,
        };
        Some(f32::from(u8::from(on)))
    }
}

/// For tests: make function `at` of `functions` run up from 0 to 1 over each
/// second of the clock (`slide`), on for the second's later half.
/// The table's bytes keep it to within 0.004 of that, so it starts as far
/// past its wrap: at a whole second it has always begun again.
#[cfg(any(test, feature = "test-support"))]
pub fn blink_test_function(functions: &mut ObjectFunctions, at: usize) {
    use blam_tags::tag_function::{FunctionEncoding, FunctionType, H2Function, h2::PERIODIC_FUNCTION_NAMES};
    let ObjectFunctions::Named(functions) = functions else { panic!("a Halo CE object's functions have no names") };
    let slide = PERIODIC_FUNCTION_NAMES.iter().position(|name| *name == "slide").expect("a slide");
    let mut function = H2Function::new(FunctionType::Periodic);
    function.set_function_index(0, slide as u8).expect("a periodic function");
    let (frequency, _) = function.periodic_frequency_phase(0).expect("a periodic function");
    function.set_periodic_frequency_phase(0, frequency, 0.004).expect("a periodic function");
    function.set_clamp_range(0.0, 1.0).expect("a scalar function");
    let parsed = blam_tags::TagFunction::parse_encoded(FunctionEncoding::H2, &function.to_bytes()).expect("a slide parses");
    let function = &mut functions.functions[at];
    function.function = Arc::new(parsed);
    function.min_value = 0.5;
}

/// For tests: a Halo 3 object of group `group` (its powered seats
/// `powered_seats`, one variant, a body and no shield) whose functions are
/// each `(import, export, constant)`, a constant curve of its import.
#[cfg(any(test, feature = "test-support"))]
pub fn halo3_test_functions(group: [u8; 4], powered_seats: usize, functions: &[(&str, &str, f32)]) -> ObjectFunctions {
    let kind = match &group {
        b"bipd" => ObjectType::Biped,
        b"vehi" => ObjectType::Vehicle,
        b"weap" => ObjectType::Weapon,
        b"eqip" => ObjectType::Equipment,
        b"mach" => ObjectType::Machine,
        b"ctrl" => ObjectType::Control,
        b"term" => ObjectType::Terminal,
        b"crea" => ObjectType::Creature,
        b"gint" => ObjectType::Giant,
        _ => ObjectType::Scenery,
    };
    let functions = functions.iter().map(|(import, export, value)| test_function(import, export, *value)).collect();
    ObjectFunctions::Named(NamedObjectFunctions::new(functions, Vec::new(), Some(test_exports(GameId::Halo3, kind, powered_seats))))
}

/// For tests: `export` as the constant `value`, whatever its `import` reads.
#[cfg(any(test, feature = "test-support"))]
pub(super) fn test_function(import: &str, export: &str, value: f32) -> ObjectFunction {
    let function = blam_tags::tag_function::H2Function::new_constant(value);
    let encoding = blam_tags::tag_function::FunctionEncoding::H2;
    ObjectFunction {
        flags: FunctionFlags::default(),
        import: FunctionName::of(import),
        export: FunctionName::of(export),
        turn_off_with: FunctionName::NONE,
        range: FunctionName::NONE,
        min_value: 0.0,
        function: Arc::new(blam_tags::TagFunction::parse_encoded(encoding, &function.to_bytes()).expect("a constant parses")),
        scale_by: FunctionName::NONE,
    }
}

/// For tests: the exports of a `kind` with a body, no shield and one variant.
#[cfg(any(test, feature = "test-support"))]
pub(super) fn test_exports(game: GameId, kind: ObjectType, powered_seats: usize) -> TypeExports {
    let damage = DamageExports { body: true, ..DamageExports::default() };
    TypeExports::new(game, kind, damage, &RestFacts { variants: 1, powered_seats, ..RestFacts::default() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::object_placement::ObjectIndex;
    use crate::objects::placed_state::{Life, PlacedState};

    fn read(exports: &TypeExports, name: &str, inputs: &FunctionInputs) -> Option<f32> {
        exports.value(FunctionName::of(name), inputs)
    }

    #[test]
    fn the_root_struct_says_the_type() {
        let games = ["halo2_mcc", "halo3_mcc", "halo3odst_mcc", "haloreach_mcc", "halo4_mcc", "halo2amp_mcc"];
        let groups = [
            ("biped", ObjectType::Biped),
            ("vehicle", ObjectType::Vehicle),
            ("weapon", ObjectType::Weapon),
            ("equipment", ObjectType::Equipment),
            ("device_machine", ObjectType::Machine),
            ("device_control", ObjectType::Control),
            ("scenery", ObjectType::Scenery),
            ("sound_scenery", ObjectType::SoundScenery),
            ("crate", ObjectType::Crate),
            ("creature", ObjectType::Creature),
            ("projectile", ObjectType::Projectile),
        ];
        for game in games {
            for (group, kind) in groups {
                let definition = blam_tags::test_kits::definitions_root().join(game).join(format!("{group}.json"));
                let tag = blam_tags::TagFile::new(&definition).expect("a definition");
                assert_eq!(kind_of(&tag.root()), kind, "{game} {group}: {}", tag.root().name());
            }
        }
    }

    #[test]
    fn a_seat_powers_only_a_unit_that_has_it() {
        let inputs = FunctionInputs::default();
        let [none, one] = [0, 1].map(|seats| test_exports(GameId::Halo3, ObjectType::Vehicle, seats));
        assert_eq!([read(&none, "driver_seat_power", &inputs), read(&one, "driver_seat_power", &inputs)], [None, Some(0.0)]);
        assert_eq!(read(&one, "gunner_seat_power", &inputs), None);
        assert!(one.forbids(FunctionName::of("gunner_seat_power")) && !one.forbids(FunctionName::of("driver_seat_power")));
        assert!(!one.forbids(FunctionName::of("a_name_of_no_game")));
    }

    #[test]
    fn the_dead_have_no_vitality() {
        let damage = DamageExports { body: true, shield: true, shield_capacity: true, active_shield: true, ..DamageExports::default() };
        for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            let exports = TypeExports::new(game, ObjectType::Biped, damage, &RestFacts::default());
            let at_rest = |life| {
                let placed = PlacedState { life, ..PlacedState::default() };
                FunctionInputs::at_rest(ObjectIndex(0), ObjectType::Biped, placed, None, None, game)
            };
            let names = ["alive", "can_blink", "body_vitality", "shield_vitality", "shield_depleted"];
            let values = |life| names.map(|name| read(&exports, name, &at_rest(life)));
            assert_eq!(values(Life::Alive), [Some(1.0), Some(1.0), Some(1.0), Some(1.0), Some(0.0)], "{game:?}");
            assert_eq!(values(Life::PlacedDead), [Some(0.0), Some(0.0), Some(0.0), Some(0.0), Some(1.0)], "{game:?}");
        }
    }

    #[test]
    fn a_missing_shield_is_an_empty_one_in_halo_2_alone() {
        let inputs = FunctionInputs::default();
        let depleted = |game| read(&test_exports(game, ObjectType::Biped, 0), "shield_depleted", &inputs);
        assert_eq!([GameId::Halo2, GameId::Halo3, GameId::HaloReach].map(depleted), [Some(1.0), Some(0.0), Some(0.0)]);
    }

    #[test]
    fn a_weapon_on_the_ground_is_turned_on_but_in_reach() {
        let inputs = FunctionInputs::default();
        let facts = RestFacts { magazines: [Some((32, 64)), None], ..RestFacts::default() };
        let read = |game, name| read(&TypeExports::new(game, ObjectType::Weapon, DamageExports::default(), &facts), name, &inputs);
        assert_eq!([GameId::Halo3, GameId::HaloReach, GameId::Halo4].map(|game| read(game, "turned_on")), [Some(1.0), Some(0.0), Some(1.0)]);
        assert_eq!([read(GameId::Halo3, "primary_ammunition"), read(GameId::Halo2, "primary_ammunition")], [Some(0.5), Some(1.0)]);
        let [ones, tens] = ["primary_ammunition_ones", "primary_ammunition_tens"].map(|name| read(GameId::Halo3, name).unwrap_or(-1.0));
        assert!((ones - 0.2).abs() < 1e-6 && (tens - 0.3).abs() < 1e-6, "{ones} {tens}");
    }

    /// Halo 2's device at rest: powered, at the loop's start, and the first of
    /// its model's four variants; a name of another type (a weapon's
    /// `turned_on`) it does not export.
    #[test]
    fn an_idle_object_reads_what_its_type_and_model_give() {
        let facts = RestFacts { variants: 4, ..RestFacts::default() };
        let damage = DamageExports { body: true, ..DamageExports::default() };
        let device = TypeExports::new(GameId::Halo2, ObjectType::Machine, damage, &facts);
        let inputs = FunctionInputs::default();
        assert_eq!(read(&device, "power", &inputs), Some(1.0), "a device starts powered");
        assert_eq!(read(&device, "loop", &inputs), Some(1.0));
        assert_eq!(read(&device, "variant", &inputs), Some(0.25), "the first of four");
        assert_eq!(read(&device, "turned_on", &inputs), None, "a weapon's");
    }

    /// `object_compute_function_value` and the parts after it, at rest:
    /// powered, a unit that can blink with its doors open, a powered device,
    /// scenery that exports no power, an equipment's age.
    #[test]
    fn a_halo_3_object_at_rest_reads_what_its_type_parts_give() {
        let inputs = FunctionInputs::default();
        let at_rest = |kind, name| read(&test_exports(GameId::Halo3, kind, 0), name, &inputs);
        assert_eq!(at_rest(ObjectType::Scenery, "electrical_power"), Some(1.0));
        assert_eq!(at_rest(ObjectType::Vehicle, "can_blink"), Some(1.0));
        assert_eq!(at_rest(ObjectType::Vehicle, "unit_open"), Some(1.0));
        assert_eq!(at_rest(ObjectType::Machine, "power"), Some(1.0));
        assert_eq!(at_rest(ObjectType::Scenery, "power"), None, "scenery exports no power");
        assert_eq!(at_rest(ObjectType::Equipment, "age"), Some(1.0));
    }

    /// What one placement adds reaches a device's exporter: its variant, its
    /// device state, its object's random constant.
    #[test]
    fn a_placement_gives_its_variant_device_and_random_constant() {
        use crate::devices::devices::DeviceRest;
        let device = Some(DeviceRest { position: 1.0, power: 0.0, reversed: false, machine: None });
        let at = |object: u32, variant, device| FunctionInputs::at_rest(ObjectIndex(object), ObjectType::Machine, PlacedState::default(), variant, device, GameId::Halo3);
        let inputs = at(5, Some((1, 2)), device);
        let exports = test_exports(GameId::Halo3, ObjectType::Machine, 0);
        assert_eq!(read(&exports, "variant", &inputs), Some(1.0));
        assert_eq!(read(&exports, "power", &inputs), Some(0.0));
        assert_eq!(read(&exports, "locked", &inputs), Some(1.0), "unpowered");
        assert_eq!(read(&exports, "loop", &inputs), Some(0.0), "open past 0.9");
        let random = inputs.get(FunctionName::RANDOM_CONSTANT).expect("its random constant");
        assert_eq!(random, ((1_664_525u32.wrapping_mul(ObjectIndex(5).handle()).wrapping_add(1_013_904_223)) >> 16) as f32 / 65_535.0);
        assert_ne!(Some(random), at(6, None, None).get(FunctionName::RANDOM_CONSTANT));
    }

    /// A dispenser is a device with a cooldown, in the games that have one.
    /// Only Halo 2 Anniversary's devices tell their direction.
    #[test]
    fn a_dispenser_exports_its_device_part_and_its_cooldown() {
        let claims = |game, kind, name| test_exports(game, kind, 0).claims(FunctionName::of(name));
        for name in ["position", "power", "locked", "cooldown", "ready"] {
            assert!(claims(GameId::Halo4, ObjectType::Dispenser, name), "{name}");
        }
        assert!(!claims(GameId::Halo4, ObjectType::Machine, "cooldown"));
        assert!(claims(GameId::Halo2Amp, ObjectType::Machine, "position_with_direction"));
        assert!(!claims(GameId::Halo4, ObjectType::Machine, "position_with_direction"));
    }

    /// Reach's and Halo 4's object parts claim their own names: both claim
    /// `active_shield_vitality` (Halo 3 does not, the control) and
    /// `cinematic_in_progress`; Halo 4 alone claims `age` for every object
    /// (seconds over 5: 0.4 at the still's 2 s) and the dissolve; Reach's
    /// object part does not claim `jetpack_exhaust`, which Halo 3's does, but
    /// its biped part does. A seat's power stays unclaimed with no powered seat.
    #[test]
    fn reach_and_halo_4_objects_read_their_own_object_parts() {
        let inputs = FunctionInputs::default();
        let exports = |game, kind, active_shield| {
            let damage = DamageExports { body: true, shield: active_shield, shield_capacity: active_shield, active_shield, ..DamageExports::default() };
            TypeExports::new(game, kind, damage, &RestFacts::default())
        };
        let claims = |game, kind, name| exports(game, kind, false).claims(FunctionName::of(name));
        for game in [GameId::HaloReach, GameId::Halo4] {
            assert_eq!(read(&exports(game, ObjectType::Scenery, true), "active_shield_vitality", &inputs), Some(1.0), "{game:?}");
            assert_eq!(read(&exports(game, ObjectType::Scenery, false), "active_shield_vitality", &inputs), Some(0.0), "{game:?}");
            assert_eq!(read(&exports(game, ObjectType::Scenery, false), "alive", &inputs), Some(1.0), "{game:?}");
            assert!(claims(game, ObjectType::Scenery, "cinematic_in_progress"), "{game:?}");
            assert!(!claims(game, ObjectType::Vehicle, "driver_seat_power"), "{game:?}: no powered seat, unclaimed");
        }
        assert!(!claims(GameId::Halo3, ObjectType::Scenery, "active_shield_vitality"), "Halo 3 claims no active shield");
        let age = read(&exports(GameId::Halo4, ObjectType::Scenery, false), "age", &inputs).expect("Halo 4's age");
        assert!((age - 0.4).abs() < 1e-6, "{age}");
        assert!(!claims(GameId::HaloReach, ObjectType::Scenery, "age"), "Reach's scenery claims no age");
        assert!(claims(GameId::Halo4, ObjectType::Scenery, "dissolving_amount"));
        assert!(claims(GameId::Halo3, ObjectType::Scenery, "jetpack_exhaust"));
        assert!(!claims(GameId::HaloReach, ObjectType::Scenery, "jetpack_exhaust"));
        assert!(claims(GameId::HaloReach, ObjectType::Biped, "jetpack_exhaust"));
    }
}
