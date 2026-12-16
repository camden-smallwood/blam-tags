//! An ODST level assembled for drawing: Halo 3's assembly
//! ([`crate::scenario::scenario_level_assembly`]) with ODST's differences,
//! plus what only ODST has. Package O-E.
//!
//! [`odst_level_assembly`] runs Halo 3's palettes, cubemaps, atmosphere and
//! camera effects unchanged (the same rules in ODST: E-F's notes), then
//! ODST's own steps:
//!
//! 1. object lighting with the sideways rays scaled by the bounding radius
//!    ([`crate::render::render_objects_static_lighting_odst`], ODST
//!    `0x140B8EBA0`);
//! 2. the runtime decals by E-G's bake (ODST tool `0x140B51280` is Halo 3's,
//!    5-odst C.1);
//! 3. the decorators by ODST's runtime build
//!    ([`crate::decorators::decorator_build_odst`], `0x140504580`): grouped
//!    and packed ODST's way, then lit and sorted by mesh as the game does
//!    when the BSP's lightmap activates
//!    ([`crate::decorators::decorator_build_odst::odst_decorators_light`],
//!    `0x14092AF80`; `light_decorators` as Halo 3's);
//! 4. VISR: the vision-mode settings (scenario `vision mode override`, else
//!    `rasterizer_globals` `Vision Mode Settings`), its `camera fx overlay`
//!    through tool's cfxs postprocess, and each object's VISR class
//!    (`c_hud_camera_view::render` `0x14093D7D0`; 1-odst §5.1).
//!
//! The camera effects source order in VISR is ODST's `choose_valid_parameter`
//! (`0x14091B950`): script → vision-mode overlay (only while the screen
//! effect's `vision mode` > 0.9) → cluster palette tag → scenario → globals
//! default; [`OdstLevelAssembly::choose_camera_fx`]. Outside VISR it is
//! Halo 3's chain. ODST never applies the palette's bloom overrides (E-H's
//! [`CameraFxPaletteEntry::bloom_override_applies`]).
//!
//! No scripts run: a level is what its scenario places automatically, and
//! teams keep their map-load allegiances (the owner's decision, 2026-12-10).
//! ODST's hub (`h100`) creates almost everything by script (266 of 3,934
//! placements are automatic; 5-odst B.3), so it opens nearly empty, as the
//! game would with its scripts stopped.

use std::time::Instant;

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagStructDecode;

use crate::decorators::decorator_build_odst::{odst_decorator_build, odst_decorator_inputs_load, odst_decorators_light};
use crate::geometry::geometry_sampling::{level_sampling_load, read_tag};
use crate::objects::object_placement::ObjectType;
use crate::render::camera_fx_settings::{CameraFxSettings, camera_fx_settings_postprocess};
use crate::render::render_objects_static_lighting::object_lighting_inputs_load;
use crate::render::render_objects_static_lighting_odst::odst_object_lighting_sampled;
use crate::scenario::scenario_level_assembly::{
    AssemblyOptions, CameraFxLevel, CameraFxPaletteEntry, CameraFxTag, Halo3LevelAssembly, ObjectLight, halo3_level_assembly_with,
};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_runtime_decals::{runtime_decal_inputs_load, runtime_decals};
use crate::structures::structures::tag_ref_field;
use crate::tag_files::{BackendTags, TagRef};

/// The globals tag every ODST map carries.
const GLOBALS: (&str, &str) = ("globals", "globals\\globals");

/// What drawing an ODST level needs: Halo 3's assembly with ODST's object
/// lights and decorators in it, and VISR.
#[derive(Debug, Clone)]
pub struct OdstLevelAssembly {
    /// Palettes, cubemaps, atmosphere, camera effects, decals as Halo 3's;
    /// `object_lights` and `decorators` by ODST's rules.
    pub assembly: Halo3LevelAssembly,
    /// `None` when neither the scenario nor the rasterizer globals name a
    /// vision mode, or it would not read.
    pub vision_mode: Option<VisionModeInUse>,
    /// Per [`Level::objects`] index: its VISR class.
    pub visr_classes: Vec<VisrClass>,
}

// The assembly is built on a worker and handed back.
const _: fn() = || {
    fn send<T: Send>() {}
    send::<OdstLevelAssembly>();
};

/// Where a camera effects parameter came from in ODST.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OdstCameraFxLevel {
    /// The vision mode's `camera fx overlay`, in VISR only.
    VisionOverlay,
    Cluster,
    Scenario,
    Default,
}

impl From<CameraFxLevel> for OdstCameraFxLevel {
    fn from(l: CameraFxLevel) -> Self {
        match l {
            CameraFxLevel::Cluster => OdstCameraFxLevel::Cluster,
            CameraFxLevel::Scenario => OdstCameraFxLevel::Scenario,
            CameraFxLevel::Default => OdstCameraFxLevel::Default,
        }
    }
}

impl OdstLevelAssembly {
    /// One camera effects parameter for a view whose camera is in `cluster`:
    /// with `visr` on, the overlay first unless its parameter has `use
    /// default` set; then Halo 3's chain (`choose_valid_parameter`
    /// `0x14091B950`, 1-odst §4.6).
    pub fn choose_camera_fx<'a, P: 'a>(
        &'a self,
        cluster: Option<ClusterReference>,
        visr: bool,
        get: impl Fn(&'a CameraFxSettings) -> &'a P,
        use_default: impl Fn(&P) -> bool,
    ) -> Option<(OdstCameraFxLevel, &'a P)> {
        if visr
            && let Some(o) = self.vision_mode.as_ref().and_then(|v| v.camera_fx_overlay.as_ref())
        {
            let p = get(&o.settings);
            if !use_default(p) {
                return Some((OdstCameraFxLevel::VisionOverlay, p));
            }
        }
        self.assembly.camera_fx_chain(cluster).choose(get, use_default).map(|(l, p)| (l.into(), p))
    }

    /// The palette entry of `cluster`; its bloom overrides never apply in
    /// ODST.
    pub fn camera_fx_palette_entry(&self, cluster: ClusterReference) -> Option<&CameraFxPaletteEntry> {
        self.assembly.camera_fx_chain(Some(cluster)).palette_entry
    }
}

// ---------------------------------------------------------------- VISR

/// One VISR distance setting (`falloff for on_foot` …).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VisionFalloff {
    pub radius: f32,
    pub ping_speed: f32,
    pub ping_width: f32,
    pub ping_falloff: f32,
    pub ping_delay: f32,
}

/// One VISR class's colours: 0 weapons, equipment, vehicles and devices; 1
/// friendly bipeds; 2 enemy bipeds; 3 terminals; 4 everything else (the
/// world: stencil 254 → index 4).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VisionClassColors {
    /// `default color n/Mapping/data`: a function's bytes, for the function
    /// reader.
    pub default_color: Vec<u8>,
    /// `ping color n/Mapping/data`.
    pub ping_color: Vec<u8>,
    pub alpha: f32,
    pub intensity: f32,
    pub ping_intensity: f32,
}

/// A `vision_mode` tag's values.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VisionModeSettings {
    pub global_flags: u16,
    /// On foot, in a vehicle, flying camera.
    pub falloffs: [VisionFalloff; 3],
    pub classes: [VisionClassColors; 5],
    pub mask_bitmap: Option<TagRef>,
}

/// The level's vision mode.
#[derive(Debug, Clone)]
pub struct VisionModeInUse {
    pub tag: TagRef,
    /// The scenario's `vision mode override` (else the rasterizer globals').
    pub from_scenario: bool,
    pub settings: VisionModeSettings,
    /// Its `camera fx overlay`, through tool's cfxs postprocess.
    pub camera_fx_overlay: Option<CameraFxTag>,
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
///   value in the decompile and is not modelled);
/// - by team (`object_get_team` `0x1404A3E30`): no team → 0; friend of the
///   player team (the same team, or an allegiance set by script) → 1; else
///   2 (`game_team_is_friend` / `_is_enemy` `0x1404A4410` / `0x1404A42C0`:
///   at map load only a team is its own friend, Ares
///   `game_allegiance_initialize_for_new_map`).
///
/// `team` is the object's team (`None`: no team): a placed unit's is its
/// definition's `default team` (Ares `units.cpp:543`); an empty vehicle and
/// an unheld weapon have none (`object_get_team` falls to the driver and the
/// parent). The weapon-only skip (`0x140B13A70`) is not modelled.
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

fn find_enum_name(s: &TagStruct<'_>, name: &str, depth: u32) -> Option<String> {
    if let Some(v) = s.read_enum_name(name) {
        return Some(v);
    }
    if depth >= 4 {
        return None;
    }
    s.fields().filter_map(|f| f.as_struct()).find_map(|inner| find_enum_name(&inner, name, depth + 1))
}

/// A unit or creature definition's `default team`, as a campaign team index.
fn definition_team(p: &BackendTags, definition: &TagRef, warnings: &mut Vec<String>) -> Option<u8> {
    let tag = read_tag(p, definition, warnings)?;
    let name = find_enum_name(&tag.root(), "default team", 0)?;
    CAMPAIGN_TEAMS.iter().position(|t| t.eq_ignore_ascii_case(&name)).map(|i| i as u8)
}

/// Every object's VISR class.
pub fn odst_visr_classes(p: &BackendTags, level: &Level, allies: &[(u8, u8)], warnings: &mut Vec<String>) -> Vec<VisrClass> {
    let m = &level.scenario;
    let mut teams: std::collections::HashMap<String, Option<u8>> = std::collections::HashMap::new();
    level
        .objects
        .iter()
        .map(|o| {
            let pl = m.placements.get(o.placement as usize)?;
            let team = match pl.kind {
                ObjectType::Biped | ObjectType::Giant | ObjectType::Creature => pl.definition.as_ref().and_then(|d| {
                    let key = format!("{}:{}", d.group, d.path.to_ascii_lowercase());
                    match teams.get(&key) {
                        Some(&t) => t,
                        None => {
                            let t = definition_team(p, d, warnings);
                            teams.insert(key, t);
                            t
                        }
                    }
                }),
                _ => None,
            };
            odst_visr_class(pl.kind, pl.flags.dead, pl.flags.render_as_default_in_vision_mode, team, allies)
        })
        .collect()
}

fn read_vision_mode(root: &TagStruct<'_>) -> VisionModeSettings {
    let real = |n: &str| root.read_real(n).unwrap_or(0.0);
    let falloff = |k: &str| VisionFalloff {
        radius: real(&format!("{k}_radius")),
        ping_speed: real(&format!("{k} ping speed")),
        ping_width: real(&format!("{k} ping width")),
        ping_falloff: real(&format!("{k} ping falloff")),
        ping_delay: real(&format!("{k} ping delay")),
    };
    let data = |path: String| root.field_path(&path).and_then(|f| f.as_data()).map(<[u8]>::to_vec).unwrap_or_default();
    let class = |n: usize| VisionClassColors {
        default_color: data(format!("default color {n}/Mapping/data")),
        ping_color: data(format!("ping color {n}/Mapping/data")),
        alpha: real(&format!("alpha {n}")),
        intensity: real(&format!("intensity {n}")),
        ping_intensity: real(&format!("ping intensity {n}")),
    };
    VisionModeSettings {
        global_flags: root.read_int_any("global flags").unwrap_or(0) as u16,
        falloffs: [falloff("on_foot"), falloff("in_vehicle"), falloff("flying_camera")],
        classes: [class(0), class(1), class(2), class(3), class(4)],
        mask_bitmap: tag_ref_field(root, "mask bitmap"),
    }
}

/// The level's vision mode: the scenario's `vision mode override`, else
/// globals → `rasterizer_globals_ref` → `Vision Mode Settings`
/// (`vision_mode_get_globals`; 1-odst §5.1).
pub fn odst_vision_mode_load(p: &BackendTags, scenario_path: &str, game: GameId, warnings: &mut Vec<String>) -> Option<VisionModeInUse> {
    let scenario = read_tag(p, &TagRef { group: "scenario".into(), path: scenario_path.to_owned() }, warnings);
    let over = scenario.as_ref().and_then(|t| tag_ref_field(&t.root(), "vision mode override"));
    drop(scenario);
    let (tag, from_scenario) = match over {
        Some(r) => (r, true),
        None => {
            let globals = read_tag(p, &TagRef { group: GLOBALS.0.into(), path: GLOBALS.1.into() }, warnings)?;
            let rasg = tag_ref_field(&globals.root(), "rasterizer_globals_ref")?;
            drop(globals);
            let rasg = read_tag(p, &rasg, warnings)?;
            (tag_ref_field(&rasg.root(), "Vision Mode Settings")?, false)
        }
    };
    let vm = read_tag(p, &tag, warnings)?;
    let settings = read_vision_mode(&vm.root());
    let overlay_ref = tag_ref_field(&vm.root(), "camera fx overlay");
    drop(vm);
    let camera_fx_overlay = overlay_ref.and_then(|r| {
        let t = read_tag(p, &r, warnings)?;
        let (mut settings, _) = CameraFxSettings::decode_root(t.root(), game);
        let done = camera_fx_settings_postprocess(&mut settings);
        Some(CameraFxTag { tag: r, settings, filled: done.filled })
    });
    Some(VisionModeInUse { tag, from_scenario, settings, camera_fx_overlay })
}

// ---------------------------------------------------------------- assembly

/// [`odst_level_assembly_with`] with every builder on.
pub fn odst_level_assembly(level: &Level, p: &BackendTags) -> OdstLevelAssembly {
    odst_level_assembly_with(level, p, &AssemblyOptions::default())
}

/// Run the ODST builders over `level` (module doc). `light_decorators`
/// lights the decorators where a BSP has lightmap data (the game's
/// `light_decorators`, on by default); off, each keeps its tint.
pub fn odst_level_assembly_with(level: &Level, p: &BackendTags, options: &AssemblyOptions) -> OdstLevelAssembly {
    let shared = AssemblyOptions { object_lighting: false, decals: false, decorators: false, ..*options };
    let mut a = halo3_level_assembly_with(level, p, &shared);
    if level.scenario.game != GameId::Halo3Odst {
        a.warnings.push(format!("{:?} is not an ODST level: only Halo 3's shared steps ran", level.scenario.game));
        return OdstLevelAssembly { assembly: a, vision_mode: None, visr_classes: Vec::new() };
    }
    let mut clock = Instant::now();
    let mut step = |a: &mut Halo3LevelAssembly, name: &'static str| {
        a.steps.push((name, clock.elapsed().as_secs_f64() * 1000.0));
        clock = Instant::now();
    };

    if options.object_lighting || options.decals || options.decorators {
        let sampling = level_sampling_load(p, level, options.sampling);
        a.warnings.extend_from_slice(&sampling.warnings);
        step(&mut a, "sampling");
        if options.object_lighting {
            let inputs = object_lighting_inputs_load(p, level);
            a.warnings.extend_from_slice(&inputs.warnings);
            a.object_lights = level
                .objects
                .iter()
                .map(|o| {
                    let (light, source, diffuse) = odst_object_lighting_sampled(level, &sampling, &inputs, o);
                    ObjectLight { light, source, diffuse }
                })
                .collect();
            step(&mut a, "object lighting (ODST)");
        }
        if options.decals {
            let inputs = runtime_decal_inputs_load(p, level);
            a.warnings.extend_from_slice(&inputs.warnings);
            a.decals = runtime_decals(level, &sampling, &inputs);
            let mut outside = 0;
            for (i, d) in a.decals.iter().enumerate() {
                match a.bsps.iter_mut().find(|b| b.index == d.bsp).and_then(|b| b.decals.get_mut(usize::from(d.cluster))) {
                    Some(list) => list.push(i as u32),
                    None => outside += 1,
                }
            }
            if outside > 0 {
                a.warnings.push(format!("{outside} decal meshes name a cluster their BSP does not have"));
            }
            step(&mut a, "decals");
        }
        if options.decorators {
            let inputs = odst_decorator_inputs_load(p, level);
            a.warnings.extend_from_slice(&inputs.warnings);
            a.decorators = odst_decorator_build(level, &inputs);
            odst_decorators_light(level, &sampling, &inputs, &mut a.decorators, options.light_decorators);
            step(&mut a, "decorators (ODST)");
        }
    }


    let mut warnings = Vec::new();
    let vision_mode = odst_vision_mode_load(p, &level.scenario.path, level.scenario.game, &mut warnings);
    // No script sets an allegiance: each team is only its own friend.
    let visr_classes = odst_visr_classes(p, level, &[], &mut warnings);
    a.warnings.extend(warnings);
    step(&mut a, "vision mode");
    OdstLevelAssembly { assembly: a, vision_mode, visr_classes }
}

// ---------------------------------------------------------------- VISR constants
//
// The constants the engine gives the VISR composite
// (`vision_mode_set_shader_constants`, ODST `atlas_tag_test.exe`
// `0x14059C370`): the ping block by camera (`vision_mode_get_ping_settings`,
// `0x14059B8A0`: 0 on foot, 1 in a vehicle seat, 2 a flying camera),
// `falloff = (8^(1/8) / radius)`; with the ping cycle `C = speed·delay +
// width + radius` and the phase `p`, `ping = (C·frac(p), min(C·p, radius),
// −1/width, falloff power)`; per class `i`, with the colour functions at
// `frac(p)` and `s` the vision intensity, `colors[i][0] = (default ·
// intensity · s, alpha · s)`, `colors[i][1] = (ping · ping intensity · s,
// overlapping dimming factor)`. The composite itself is the renderer's.

use std::sync::Arc;

use blam_tags::tag_function::TagFunction;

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
    /// `C = speed·delay + width + radius`: the distance one cycle covers.
    pub fn cycle(&self) -> f32 {
        self.speed * self.delay + self.width + self.radius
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

/// One class's colours, as the tag states them.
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
/// (the colour functions parsed; [`VisionModeSettings`] is the assembly's
/// raw read of the same tag).
#[derive(Debug, Clone, Default)]
pub struct VisionMode {
    /// On foot, in a vehicle, flying camera.
    pub pings: [PingSettings; 3],
    /// Weapons/equipment/vehicles/devices, friendly bipeds, enemy bipeds,
    /// terminals, everything else.
    pub classes: [VisionModeClass; 5],
    // Unread outside its Debug report, or kept as the game lays it out
    // (GL removal P5 dead-code sweep).
    #[allow(dead_code)]
    pub mask_bitmap: Option<String>,
    #[allow(dead_code)]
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
