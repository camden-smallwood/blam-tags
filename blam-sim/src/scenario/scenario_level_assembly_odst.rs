//! ODST's own part of a [`LevelAssembly`](crate::scenario::scenario_level_assembly::LevelAssembly):
//! Halo 3's ([`Halo3LevelAssembly`]), and VISR: the vision mode's settings
//! (the scenario's `vision mode override`, else the rasterizer globals'
//! `Vision Mode Settings`), its `camera fx overlay`, and each object's VISR
//! class (`c_hud_camera_view::render` `0x14093D7D0`).
//!
//! The camera effects source order in VISR is ODST's `choose_valid_parameter`
//! (`0x14091B950`): script, vision-mode overlay (only while the screen
//! effect's `vision mode` > 0.9), cluster palette tag, scenario, globals
//! default. Outside VISR it is Halo 3's chain. ODST never applies the
//! palette's bloom overrides.
//!
//! No scripts run: a level is what its scenario places automatically, and
//! teams keep their map-load allegiances. ODST's hub (`h100`) creates almost
//! everything by script (266 of 3,934 placements are automatic), so it opens
//! nearly empty, as the game would with its scripts stopped.

use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::tag_function::TagFunction;
use blam_tags_definitions::runtime::TagReference;

use crate::objects::object_placement::ObjectType;
use crate::scenario::scenario_layers::reference;
use crate::scenario::scenario_level_assembly::{AssemblyJob, Halo3LevelAssembly};
use crate::scenario::scenario_zone_state::{Level, LevelError};
use crate::tag_files::Tags;

/// What drawing an ODST level needs beyond the [`Level`] and the common
/// assembly.
#[derive(Debug, Clone, Default)]
pub struct OdstLevelAssembly {
    /// The atmosphere and the patchy fog, as Halo 3's.
    pub assembly: Halo3LevelAssembly,
    /// `None` when neither the scenario nor the rasterizer globals name a
    /// vision mode, or it would not read.
    pub vision_mode: Option<VisionModeInUse>,
    /// Per [`Level::objects`] index: its VISR class.
    pub visr_classes: Vec<VisrClass>,
}

// ---------------------------------------------------------------- VISR

/// The level's vision mode.
#[derive(Debug, Clone)]
pub struct VisionModeInUse {
    pub tag: TagReference,
    /// The scenario's `vision mode override` (else the rasterizer globals').
    pub from_scenario: bool,
    /// Read as `vision_mode_set_shader_constants` reads it ([`VisionMode`]).
    pub settings: VisionMode,
    /// Its `camera fx overlay`: a `camera_fx_settings`.
    pub camera_fx_overlay: Option<TagReference>,
}

/// An object's VISR class: `None` when the object pass skips it (it then
/// keeps the world's 254, class 4), else the class whose stencil value is
/// `class × 63.75`.
pub type VisrClass = Option<u8>;

/// Campaign teams (`global_campaign_team_names`, Ares
/// `game/game_allegiance.cpp:117`): `default` is 0, `player` 1.
pub const CAMPAIGN_TEAMS: [&str; 16] = [
    "default", "player", "human", "covenant", "flood", "sentinel", "heretic", "prophet", "guilty", "unused9", "unused10", "unused11", "unused12",
    "unused13", "unused14", "unused15",
];

/// The class of one object (`c_hud_camera_view::render` `0x14093D7D0`):
///
/// - dead objects and placements flagged `render as default in vision mode`
///   (object byte `+202`) are skipped;
/// - by ODST type (table `0x141965398`): biped, vehicle, weapon, creature,
///   giant → by team; equipment, machine, control → 0; arg device, terminal
///   → 3; scenery, crate, sound scenery, effect scenery → skipped (the
///   scavenger-hunt case of scenery and crates, `0x140B3E550`, lost its
///   value in the decompile and is not modeled);
/// - by team (`object_get_team` `0x1404A3E30`): no team → 0; friend of the
///   player team (the same team, or an allegiance set by script) → 1; else
///   2 (`game_team_is_friend` / `_is_enemy` `0x1404A4410` / `0x1404A42C0`:
///   at map load only a team is its own friend, Ares
///   `game_allegiance_initialize_for_new_map`).
///
/// `team` is the object's team (`None`: no team): a placed unit's is its
/// definition's `default team` (Ares `units.cpp:543`); an empty vehicle and
/// an unheld weapon have none (`object_get_team` falls to the driver and the
/// parent). The weapon-only skip (`0x140B13A70`) is not modeled.
pub fn odst_visr_class(kind: ObjectType, dead: bool, render_default: bool, team: Option<u8>, allies: &[(u8, u8)]) -> VisrClass {
    if dead || render_default {
        return None;
    }
    match kind {
        ObjectType::Biped | ObjectType::Vehicle | ObjectType::Weapon | ObjectType::Creature | ObjectType::Giant => Some(match team {
            None => 0,
            Some(1) => 1,
            Some(t) if allies.iter().any(|&(a, b)| (a == 1 && b == t) || (b == 1 && a == t)) => 1,
            Some(_) => 2,
        }),
        ObjectType::Equipment | ObjectType::Machine | ObjectType::Control => Some(0),
        ObjectType::ArgDevice | ObjectType::Terminal => Some(3),
        _ => None,
    }
}

/// A unit or creature definition's `default team`, as a campaign team index.
fn definition_team(definition: &TagReference, tags: &Tags) -> Option<u8> {
    let tag = tags.noted(tags.tag(definition))?;
    let team = tag.root().holder_of("default team")?.option("default team").into_owned();
    CAMPAIGN_TEAMS.iter().position(|name| name.eq_ignore_ascii_case(&team)).map(|index| index as u8)
}

/// Every object's VISR class. No script sets an allegiance: each team is only
/// its own friend.
fn visr_classes(level: &Level, tags: &Tags) -> Vec<VisrClass> {
    let mut teams: HashMap<(Option<u32>, String), Option<u8>> = HashMap::new();
    level
        .objects
        .iter()
        .map(|object| {
            let placement = level.scenario.placements.get(object.placement as usize).filter(|_| !object.gone)?;
            let team = match placement.kind {
                ObjectType::Biped | ObjectType::Giant | ObjectType::Creature => placement.definition.as_ref().and_then(|definition| {
                    let key = (definition.group, definition.path.to_ascii_lowercase());
                    *teams.entry(key).or_insert_with(|| definition_team(definition, tags))
                }),
                _ => None,
            };
            odst_visr_class(placement.kind, placement.flags.dead, placement.flags.render_as_default_in_vision_mode, team, &[])
        })
        .collect()
}

/// The level's vision mode: the scenario's `vision mode override`, else
/// globals, `rasterizer_globals_ref`, `Vision Mode Settings`
/// (`vision_mode_get_globals`).
fn vision_mode(level: &Level, tags: &Tags) -> Option<VisionModeInUse> {
    let (tag, from_scenario) = match &level.scenario.settings.vision_mode {
        Some(of_scenario) => (of_scenario.clone(), true),
        None => {
            let globals = tags.noted(tags.tag((b"matg", r"globals\globals")))?;
            let rasterizer = tags.noted(tags.tag(&reference(globals.root(), "rasterizer_globals_ref")?))?;
            (reference(rasterizer.root(), "Vision Mode Settings")?, false)
        }
    };
    let settings = tags.noted(tags.tag(&tag))?;
    let root = settings.root();
    Some(VisionModeInUse { settings: VisionMode::from_root(root), camera_fx_overlay: reference(root, "camera fx overlay"), tag, from_scenario })
}

/// ODST's own part. `patchy`: the scenario's throttles leave the patchy fog
/// on.
pub(super) fn odst_level_assembly(job: &mut AssemblyJob<'_>, patchy: bool) -> Result<OdstLevelAssembly, LevelError> {
    let (level, tags) = (job.level, job.tags);
    let assembly = Halo3LevelAssembly::read(level, patchy, tags);
    job.done("atmosphere")?;
    let vision_mode = vision_mode(level, tags);
    let visr_classes = visr_classes(level, tags);
    job.done("vision mode")?;
    Ok(OdstLevelAssembly { assembly, vision_mode, visr_classes })
}

// ---------------------------------------------------------------- VISR constants
//
// The constants the engine gives the VISR composite
// (`vision_mode_set_shader_constants`, ODST `atlas_tag_test.exe`
// `0x14059C370`): the ping block by camera (`vision_mode_get_ping_settings`,
// `0x14059B8A0`: 0 on foot, 1 in a vehicle seat, 2 a flying camera),
// `falloff = (8^(1/8) / radius)`; with the ping cycle `C = speed·delay +
// width + radius` and the phase `p`, `ping = (C·frac(p), min(C·p, radius),
// −1/width, falloff power)`; per class `i`, with the color functions at
// `frac(p)` and `s` the vision intensity, `colors[i][0] = (default ·
// intensity · s, alpha · s)`, `colors[i][1] = (ping · ping intensity · s,
// overlapping dimming factor)`. The composite itself is the renderer's.

/// The ping block a camera reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisrCamera {
    OnFoot,
    InVehicle,
    /// A flying camera (the viewer's free camera).
    Flying,
}

impl VisrCamera {
    fn prefix(self) -> &'static str {
        match self {
            Self::OnFoot => "on_foot",
            Self::InVehicle => "in_vehicle",
            Self::Flying => "flying_camera",
        }
    }
}

/// One ping block.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PingSettings {
    pub radius: f32,
    pub speed: f32,
    pub width: f32,
    pub falloff: f32,
    pub delay: f32,
}

impl PingSettings {
    /// `C = speed·delay + (width + radius)`: the distance one cycle covers,
    /// added in the game's order (atlas_tag_test `0x14059C370`).
    pub fn cycle(&self) -> f32 {
        self.speed * self.delay + (self.width + self.radius)
    }

    /// The phase a still view holds: past the first ping (`[1, 2)`), the
    /// second's wavefront just beyond the radius and its width, so no pulse
    /// lights the world and the clip is the whole radius [inferred: a still
    /// view's choice; the engine advances the phase every frame].
    pub fn settled_phase(&self) -> f32 {
        let c = self.cycle();
        if c <= 0.0 {
            return 1.0;
        }
        (1.0 + (self.radius + self.width) / c).min(1.999)
    }
}

/// One class's colors, as the tag states them.
#[derive(Clone, Default)]
pub struct VisionModeClass {
    pub default_color: Option<Arc<TagFunction>>,
    pub ping_color: Option<Arc<TagFunction>>,
    pub alpha: f32,
    pub intensity: f32,
    pub ping_intensity: f32,
    pub dimming: f32,
}

impl std::fmt::Debug for VisionModeClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VisionModeClass")
            .field("alpha", &self.alpha)
            .field("intensity", &self.intensity)
            .field("ping_intensity", &self.ping_intensity)
            .field("dimming", &self.dimming)
            .finish()
    }
}

/// A `vision_mode` tag's settings as the composite's constants read them
/// (the color functions parsed): the game's read
/// (`vision_mode_set_shader_constants`, atlas_tag_test `0x14059C370`), the
/// overlapping dimming factor included. The ODST definitions name some
/// fields with a trailing `!` (`overlapping dimming factor n!`), the layout's
/// markup, so each real is read by its clean name or with the `!`.
#[derive(Debug, Clone, Default)]
pub struct VisionMode {
    /// On foot, in a vehicle, flying camera.
    pub pings: [PingSettings; 3],
    /// Weapons/equipment/vehicles/devices, friendly bipeds, enemy bipeds,
    /// terminals, everything else.
    pub classes: [VisionModeClass; 5],
    pub mask_bitmap: Option<String>,
    pub camera_fx_overlay: Option<String>,
}

/// A real by its clean name, or the same name with the `!` the layout may
/// keep on it.
fn real(root: TagStruct<'_>, name: &str) -> f32 {
    root.read_real(name).or_else(|| root.read_real(&format!("{name}!"))).unwrap_or(0.0)
}

fn color_function(root: TagStruct<'_>, name: &str) -> Option<Arc<TagFunction>> {
    let holder = root.field(name)?.as_struct()?;
    let mapping = holder.field("Mapping")?.as_struct()?;
    let data = mapping.field("data")?.as_data()?;
    TagFunction::parse(data).ok().map(Arc::new)
}

impl VisionMode {
    /// The settings from a `vision_mode` tag's root.
    pub fn from_root(root: TagStruct<'_>) -> Self {
        let ping = |camera: VisrCamera| {
            let p = camera.prefix();
            PingSettings {
                radius: real(root, &format!("{p}_radius")),
                speed: real(root, &format!("{p} ping speed")),
                width: real(root, &format!("{p} ping width")),
                falloff: real(root, &format!("{p} ping falloff")),
                delay: real(root, &format!("{p} ping delay")),
            }
        };
        let class = |i: usize| VisionModeClass {
            default_color: color_function(root, &format!("default color {i}")),
            ping_color: color_function(root, &format!("ping color {i}")),
            alpha: real(root, &format!("alpha {i}")),
            intensity: real(root, &format!("intensity {i}")),
            ping_intensity: real(root, &format!("ping intensity {i}")),
            dimming: real(root, &format!("overlapping dimming factor {i}")),
        };
        Self {
            pings: [ping(VisrCamera::OnFoot), ping(VisrCamera::InVehicle), ping(VisrCamera::Flying)],
            classes: std::array::from_fn(class),
            mask_bitmap: root.read_tag_ref_path("mask bitmap").filter(|p| !p.is_empty()),
            camera_fx_overlay: root.read_tag_ref_path("camera fx overlay").filter(|p| !p.is_empty()),
        }
    }

    pub fn ping(&self, camera: VisrCamera) -> PingSettings {
        self.pings[camera as usize]
    }
}

/// The `vision_mode` tag a scenario draws with: its `vision mode override`,
/// else `rasterizer_globals`' `Vision Mode Settings`.
#[cfg(any(test, feature = "test-support"))]
pub fn vision_mode_path(scenario: TagStruct<'_>, rasterizer_globals: Option<TagStruct<'_>>) -> Option<String> {
    scenario
        .read_tag_ref_path("vision mode override")
        .filter(|p| !p.is_empty())
        .or_else(|| rasterizer_globals?.read_tag_ref_path("Vision Mode Settings").filter(|p| !p.is_empty()))
}

/// What the composite reads (`vision_mode_set_shader_constants`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisrConstants {
    pub falloff: [f32; 4],
    pub ping: [f32; 4],
    /// `colors[5][2]`.
    pub colors: [[[f32; 4]; 2]; 5],
}

/// The constants for `settings` on `camera` at phase `phase` (cycles) and
/// vision intensity `intensity`.
pub fn visr_constants(settings: &VisionMode, camera: VisrCamera, phase: f32, intensity: f32) -> VisrConstants {
    let ping = settings.ping(camera);
    let cycle = ping.cycle();
    let at = cycle * phase;
    let distance = if cycle > 0.0 { at - (at / cycle).floor() * cycle } else { 0.0 };
    let width = if ping.width != 0.0 { ping.width } else { f32::MIN_POSITIVE };
    let t = phase - phase.trunc();
    let rgb = |function: &Option<Arc<TagFunction>>| {
        function.as_ref().map_or([0.0; 3], |f| {
            let c = f.evaluate_color(t, 0.0);
            [c.red, c.green, c.blue]
        })
    };
    let colors = std::array::from_fn(|i| {
        let class = &settings.classes[i];
        let (d, p) = (rgb(&class.default_color), rgb(&class.ping_color));
        let (a, b) = (intensity * class.intensity, intensity * class.ping_intensity);
        [[d[0] * a, d[1] * a, d[2] * a, intensity * class.alpha], [p[0] * b, p[1] * b, p[2] * b, class.dimming]]
    });
    let radius = if ping.radius > 0.0 { ping.radius } else { f32::MAX };
    VisrConstants {
        falloff: [8f32.powf(0.125) / radius, 0.0, 0.0, 0.0],
        ping: [distance, at.min(ping.radius), -1.0 / width, ping.falloff],
        colors,
    }
}

/// The CPU twin of the composite's distance terms: `(mask, pulse)` at
/// distance `d`.
#[cfg(any(test, feature = "test-support"))]
pub fn visr_mask_and_pulse(constants: &VisrConstants, d: f32) -> (f32, f32) {
    let q = d * constants.falloff[0];
    let mut mask = (-(q.powi(8))).exp2();
    let after = constants.ping[0] - d;
    let pulse = (1.0 + constants.ping[2] * after).clamp(0.0, 1.0).powi(4) * f32::from(u8::from(constants.ping[0] >= d));
    mask *= f32::from(u8::from(constants.ping[1] >= d));
    (mask, pulse)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visr_classes_follow_the_type_table_and_teams() {
        let none: &[(u8, u8)] = &[];
        assert_eq!(odst_visr_class(ObjectType::Biped, false, false, Some(1), none), Some(1));
        // At map load only the player team is the player's friend: human is
        // an enemy until a script sets the allegiance.
        assert_eq!(odst_visr_class(ObjectType::Biped, false, false, Some(2), none), Some(2));
        assert_eq!(odst_visr_class(ObjectType::Biped, false, false, Some(2), &[(2, 1)]), Some(1));
        assert_eq!(odst_visr_class(ObjectType::Vehicle, false, false, None, none), Some(0));
        assert_eq!(odst_visr_class(ObjectType::Terminal, false, false, None, none), Some(3));
        assert_eq!(odst_visr_class(ObjectType::ArgDevice, false, false, None, none), Some(3));
        assert_eq!(odst_visr_class(ObjectType::Machine, false, false, None, none), Some(0));
        assert_eq!(odst_visr_class(ObjectType::Scenery, false, false, None, none), None);
        assert_eq!(odst_visr_class(ObjectType::Crate, false, false, None, none), None);
        // Dead or flagged objects keep the world's class.
        assert_eq!(odst_visr_class(ObjectType::Biped, true, false, Some(1), none), None);
        assert_eq!(odst_visr_class(ObjectType::Machine, false, true, None, none), None);
    }
}
