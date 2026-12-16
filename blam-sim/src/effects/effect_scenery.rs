//! Effect scenery and the objects whose attachments start effects (Ares
//! `effects/effect_scenery.cpp`): an object definition's group by the name a
//! scenario's palettes reference it by.

/// An object definition group's tag, by the group name the scenario's
/// palettes reference.
pub fn object_group_tag(group: &str) -> Option<[u8; 4]> {
    Some(match group {
        "biped" => *b"bipd",
        "vehicle" => *b"vehi",
        "weapon" => *b"weap",
        "equipment" => *b"eqip",
        "scenery" => *b"scen",
        "crate" => *b"bloc",
        "creature" => *b"crea",
        "giant" => *b"gint",
        "effect_scenery" => *b"efsc",
        "sound_scenery" => *b"ssce",
        "device_machine" => *b"mach",
        "device_control" => *b"ctrl",
        "device_terminal" => *b"term",
        "device_light_fixture" => *b"lifi",
        "device_arg_device" => *b"argd",
        "garbage" => *b"garb",
        _ => return None,
    })
}

use std::sync::{Arc, Mutex, PoisonError};
use crate::physics::collisions::LeafLocator as _;
use crate::scenario::scenario::Placement;
use crate::scenario::scenario_zone_state::Level;
use crate::objects::object_attachments::attachment_refs;
use {crate::camera::flying_camera::FlyingCamera, crate::render::render_view::View};
use crate::objects::object_placement::placement_transform;
use blam_tags::game::GameId;

/// A placement's matrix in its game's rule: Halo 2's `rotate_euler` frame
/// (Sapien `0x5C3F60`, the same rotation as `euler_basis`, with Halo 2's
/// scale-or-one), else Halo 3's (`euler_basis`, which Reach and Halo CE's
/// composes place by too).
pub fn placement_transform_of(game: GameId, placement: &Placement) -> [f32; 12] {
    if game == GameId::Halo2 {
        let p = placement.position;
        crate::objects::object_placement_halo2::placement_transform([p.x, p.y, p.z], placement.rotation, placement.scale_or_one())
    } else {
        placement_transform(placement)
    }
}

/// Whether a created object's attachments run in the level at rest. Halo
/// CE: not for a placement flagged `not placed / automatically`. The game
/// does not create it at load (`object_new_from_scenario` MCC `0x804AE0`
/// returns none for an initial placement with that bit, 2-ce §1.4, §1.6).
/// A script creates it later (`object_create`, `object_new_by_name` MCC
/// `0x804A60`), and its attachments start then: a10's cryotube steam
/// (`cryotube_1_steam_1`.., `help_a10.hsc`) plays only while a pod opens.
/// Sapien's sync still creates it (S `0x4DC800`), so its model draws; its
/// effects, and its dynamic lights and their flares (`level_objects`), are
/// the game's at rest, as every other effect here is: a10's alert lights
/// (`cryo_explosion_light_2`..) stay dark.
///
/// Halo 3, ODST, Reach and Halo 4 the same (RH-FX): their creation at load
/// skips a placement with `not automatically` (placement flags bit 0) in
/// both passes, editor or not (the test is not under `game_in_editor`):
/// Halo 3 `object_placement_create_active_zone_set_objects` (halo3.dll
/// 0x18037915C, `!(flags & 1)`) and `object_placement_create_global_objects`
/// (0x180378DC0); ODST atlas_tag_test 0x140AF9620 and 0x140AF9C90; Reach
/// reach_tag_test 0x140D31560 and `scenario_object_is_placed_globally`
/// 0x140D34D90; Halo 4 halo4_tag_test 0x140E290E0 (0x140E2951F–37) and
/// 0x140E2C980. `Level::objects` leaves such placements out unless the
/// creation options ask for them (Sapien's option); when they are made,
/// their models draw and their effects wait on the script that would
/// create them. Halo 2 the same (H2-FX-AUDIT): its creation at load
/// (MCC halo2_mcc_tool 0xA69800) asks `sub_A6B4B0(type, placement, 0)`
/// (`object_placement.cpp` l.1185), which refuses `flags & 1` unless its
/// third argument says otherwise; only the script's `object_create`
/// (0xA6AB60) passes 1.
pub fn runs_at_rest(_game: GameId, placement: &Placement) -> bool {
    !placement.flags.not_automatically
}

/// Whether `object` attaches something it starts at rest: an `effect`
/// (Halo CE: or a `particle_system`) whose `primary scale` is unset (a
/// string id from Halo 2 on; Halo CE's `none` of `A out`..`D out`).
pub fn starts_effects_at_rest(object: &blam_tags::TagFile, game: GameId) -> bool {
    let effect = u32::from_be_bytes(*b"effe");
    let system = u32::from_be_bytes(*b"pctl");
    let contrail = u32::from_be_bytes(*b"cont");
    attachment_refs(object).any(|(group, _, attachment)| {
        let wanted = group == effect || (game == GameId::HaloCe && (group == system || group == contrail));
        let scale = attachment.read_string_id("primary scale").or_else(|| attachment.read_enum_option("primary scale"));
        wanted && scale.is_none_or(|name| name.is_empty() || name == "one" || name.eq_ignore_ascii_case("none"))
    })
}

/// A gen3 definition's object functions and what of it one placement's
/// values depend on: `attachments_update` (Ares
/// `objects.cpp:10586`) starts an effect attachment (`effect_new_looping`)
/// while its primary scale is unset or on (`object_get_function_value`'s
/// active), and the effect reads the scale's value as its scale A.
#[derive(Default)]
pub struct SceneryFunctions {
    /// None for a definition with no `functions` block: only an unset
    /// scale (`""`, `one`) reads on.
    pub functions: Option<Arc<crate::objects::object_functions::ObjectFunctions>>,
    /// Each effect attachment's primary scale.
    pub scales: Vec<String>,
    /// The model's variant names, and the definition's default variant.
    pub variants: Vec<String>,
    pub default_variant: String,
}

impl SceneryFunctions {
    /// For `object` (its `model`'s variants, damage info), `game`'s rules.
    pub fn read(game: crate::objects::object_functions::RestGame, object: &blam_tags::TagFile, model: Option<&blam_tags::TagFile>) -> Self {
        use crate::tag_files::tag_fields::elements;
        let effect = u32::from_be_bytes(*b"effe");
        Self {
            functions: crate::objects::object_functions::read_gen3_object_functions(game, object, model).map(Arc::new),
            scales: attachment_refs(object).filter(|(group, ..)| *group == effect).map(|(_, _, a)| a.read_string_id("primary scale").unwrap_or_default()).collect(),
            variants: model.map(|m| elements(m.root(), "variants").iter().map(|v| v.read_string_id("name").unwrap_or_default()).collect()).unwrap_or_default(),
            default_variant: crate::tag_files::tag_fields::object_default_variant(object).unwrap_or_default(),
        }
    }

    /// Halo 2's: the object's functions with its type's exports
    /// (`read_object_functions`, which takes `h2::function_exports`).
    pub fn read_halo2(object: &blam_tags::TagFile, model: Option<&blam_tags::TagFile>) -> Self {
        use crate::tag_files::tag_fields::elements;
        let effect = u32::from_be_bytes(*b"effe");
        Self {
            functions: crate::objects::object_functions::read_object_functions(object, model).map(Arc::new),
            scales: attachment_refs(object).filter(|(group, ..)| *group == effect).map(|(_, _, a)| a.read_string_id("primary scale").unwrap_or_default()).collect(),
            variants: model.map(|m| elements(m.root(), "variants").iter().map(|v| v.read_string_id("name").unwrap_or_default()).collect()).unwrap_or_default(),
            default_variant: crate::tag_files::tag_fields::object_default_variant(object).unwrap_or_default(),
        }
    }

    /// Whether any placement could start one of its effect attachments: one
    /// is unset, or one is on for a placement with nothing of its own, or
    /// one depends on what placements differ by (their hash, variant or
    /// device state), so each placement is asked. Loading the systems is
    /// what this saves for every vehicle and weapon whose effects wait on
    /// a driver or a trigger.
    pub fn may_start(&self) -> bool {
        if self.scales.iter().any(|name| name.is_empty() || name == "one") {
            return true;
        }
        let Some(functions) = &self.functions else { return false };
        const PER_PLACEMENT: [&str; 6] = ["random_constant", "variant", "position", "power", "locked", "loop"];
        if functions.reads_any(&self.scales, &PER_PLACEMENT) {
            return !self.scales.is_empty();
        }
        let variant = (!self.variants.is_empty()).then_some((0, self.variants.len()));
        let inputs = crate::objects::object_functions::halo3_rest_inputs(0, variant, None);
        self.scales.iter().any(|name| functions.at_rest(name, &inputs, crate::game::game_time::STILL_TIME, 0).1)
    }

    /// What one placement gives the functions (`halo3_rest_inputs`): `object`
    /// its `Level::objects` index, its variant (`model_find_variant_by_name`:
    /// an empty name the default, still empty the first) and device state.
    pub fn inputs(&self, level: &Level, object: usize, placement: &Placement) -> crate::objects::object_functions::FunctionValues {
        use crate::objects::object_functions::DeviceRestValues;
        use crate::objects::object_functions::halo3_rest_inputs;
        let name = placement.variant.as_deref().filter(|v| !v.is_empty()).unwrap_or(self.default_variant.as_str());
        let variant = if name.is_empty() { (!self.variants.is_empty()).then_some(0) } else { self.variants.iter().position(|v| v == name) };
        let device_position = level.objects.get(object).and_then(|o| o.device_position);
        let device = crate::devices::devices::device_rest(&level.scenario, placement, device_position)
            .map(|d| DeviceRestValues { position: d.position, power: d.power });
        halo3_rest_inputs(object as u32, variant.map(|v| (v, self.variants.len())), device)
    }

    /// Each scale's value and whether it is on, at `time`.
    pub fn scale(&self, name: &str, inputs: &crate::objects::object_functions::FunctionValues, time: f32, object: usize) -> (f32, bool) {
        match &self.functions {
            Some(functions) => functions.at_rest(name, inputs, time, object as u32),
            None if name.is_empty() || name == "one" => (1.0, true),
            None => (0.0, false),
        }
    }

    /// The function values the placement's systems read, if any of its
    /// effect attachments starts: every name the functions make or read and
    /// every scale, a scale that is off read as 0 (its effect never
    /// started).
    pub fn values_if_started(&self, level: &Level, object: usize, placement: &Placement, time: f32) -> Option<crate::objects::object_functions::FunctionValues> {
        let inputs = self.inputs(level, object, placement);
        let states: Vec<(f32, bool)> = self.scales.iter().map(|name| self.scale(name, &inputs, time, object)).collect();
        if !states.iter().any(|(_, on)| *on) {
            return None;
        }
        let mut values = self.functions.as_ref().map(|f| f.values_at_rest(&inputs, &[], time, object as u32)).unwrap_or_default();
        for (name, (value, on)) in self.scales.iter().zip(states) {
            if !name.is_empty() {
                values.insert(name.clone(), if on { value } else { 0.0 });
            }
        }
        Some(values)
    }
}
