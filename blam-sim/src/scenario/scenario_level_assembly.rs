//! A loaded Halo 3 or ODST level assembled for drawing: what tool bakes into
//! a cache build when it loads each BSP, rebuilt from the loose tags, plus
//! the lighting the game computes at object creation. Package E-H.
//!
//! [`halo3_level_assembly`] runs the builders over a [`Level`] in this order:
//!
//! 1. per active BSP, the cluster palette selections (tool
//!    `structure_bsp_build_cluster_data_from_scenario` `0x140938200`) and the
//!    cluster cubemap lists (tool `structure_bsp_build_cubemaps_from_scenario`
//!    `0x140AB84B0`), both called from tool's BSP-load wrapper `0x140938160`;
//! 2. the atmosphere in use: the scenario's `atmospheric` `sky_atm_parameters`
//!    through tool's postprocess (`0x140A86270`, which bakes the β vectors),
//!    the scenario's `atmosphere` palette, and each cluster's setting by the
//!    game's `get_atmosphere_setting` (halo3.dll `0x1801C4DE0`, Ares
//!    `atmosphere.cpp:421-474`; 1-h3 D.2.1);
//! 3. the camera effects in use: the scenario's `camera effects`, the globals'
//!    `default camera fx settings` and every `camera fx palette` entry's tag,
//!    each through tool's postprocess (`0x140C711E0`), with the palette
//!    entries' overrides; the precedence of `choose_valid_parameter` (MCC
//!    `0x180287798`, Ares `camera_fx_settings.cpp:585-614`; 1-h3 C.2.1) is
//!    [`CameraFxChain::choose`];
//! 4. each created object's lighting (`lights_prepare_for_object_static_new`,
//!    Ares `object_lights.cpp:178`), the runtime decal meshes (tool
//!    `0x140ADB9C0`, Ares `decals.cpp`) and the decorator groups (2-h3 §5),
//!    all through one
//!    [`LevelSampling`](crate::geometry::geometry_sampling::LevelSampling).
//!
//! The palettes come from the layer that owns the scenario's cluster data:
//! the `scenario_cluster_data_resource` when the scenario names one and it
//! was read (2-h3 §1.8: the resource replaces the inline blocks), else the
//! scenario itself. The cluster indices [`cluster_palettes`] builds index
//! that layer's palettes (tool copies them whole into the sbsp).
//!
//! ODST's differences (E-F's and E-G's notes, 1-odst §4.6, 2-odst §1, §6):
//! the cfxs and skya postprocesses, the palette copy and the cubemap lists
//! are the same rule; a palette entry's `override inherent bloom` is never
//! read by ODST's `c_camera_fx_values::update` (`0x14091C830`), see
//! [`CameraFxPaletteEntry::bloom_override_applies`]; ODST's decorators carry
//! the placement's tint with no light rays (`0x140504580`), so they are
//! baked unlit. What is not ported is listed in [`Halo3LevelAssembly::warnings`].

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags_definitions::runtime::{TagStructDecode, fold};

use crate::cubemaps::cubemap::{ClusterCubemaps, structure_bsp_build_cubemaps_from_scenario};
use crate::decorators::decorator_bake::{DecoratorBakeOptions, DecoratorGroups, decorator_bake, decorator_bake_inputs_load};
use crate::geometry::geometry_sampling::{SamplingOptions, Sh9Light, level_sampling_load};
use crate::physics::collisions::ObjectColliders;
use crate::render::camera_fx_settings::{CameraFxSettings, camera_fx_settings_postprocess};
use crate::render::render_objects_static_lighting::{LightingSource, object_lighting_inputs_load, objects_lighting_sampled};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::{Level, LoadedBsp};
use crate::sky_atm::atmosphere::{AtmosphereSetting, SkyAtmParameters, sky_atm_parameters_postprocess};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_cluster_palettes::{ClusterBounds, ClusterPalettes, cluster_palettes};
use crate::structures::structure_runtime_decals::{DecalMesh, runtime_decal_inputs_load, runtime_decals};
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

/// The resource group whose palettes replace the scenario's.
const CLUSTER_DATA_RESOURCE: &str = "scenario_cluster_data_resource";

/// The globals tag every Halo 3 and ODST map carries.
const GLOBALS: (&str, &str) = ("globals", "globals\\globals");

/// What drawing a Halo 3 or ODST level needs beyond the [`Level`], owned and
/// `Send`.
#[derive(Debug, Clone)]
pub struct Halo3LevelAssembly {
    pub game: GameId,
    /// Per active BSP, in [`Level::bsps`] order.
    pub bsps: Vec<BspAssembly>,
    /// The scenario's `atmosphere` palette (the cluster data resource's
    /// `atmosphere palette` where it owns the cluster data).
    pub atmosphere_palette: Vec<AtmospherePaletteEntry>,
    /// The scenario's `atmospheric` tag after tool's postprocess; `None` when
    /// the scenario names none or it would not read (the game then fogs
    /// nothing: `get_atmosphere_setting` returns NULL).
    pub atmosphere: Option<AtmosphereInUse>,
    pub camera_fx: CameraFxInUse,
    /// Per [`Level::objects`] index: its lighting and the rule that gave it.
    pub object_lights: Vec<ObjectLight>,
    /// Every active BSP's runtime decal meshes; [`BspAssembly::decals`]
    /// groups them by cluster.
    pub decals: Vec<DecalMesh>,
    pub decorators: DecoratorGroups,
    /// What could not be read or is not ported, and what the builders
    /// reported.
    pub warnings: Vec<String>,
    /// `(step, milliseconds)`, in order.
    pub steps: Vec<(&'static str, f64)>,
    /// The placed objects' collision the object lighting rays met, when the
    /// caller handed it.
    pub object_colliders: Option<Arc<dyn ObjectColliders>>,
}

/// One active BSP's cluster data.
#[derive(Debug, Clone)]
pub struct BspAssembly {
    pub index: BspIndex,
    /// Per cluster: the palette selections tool copies into the sbsp.
    pub palettes: ClusterPalettes,
    /// Per cluster: its cubemap list; `None` when the scenario has no
    /// cubemaps (tool then leaves the sbsp's lists, empty in loose tags).
    pub cubemaps: Option<ClusterCubemaps>,
    /// The BSP's `cubemap bitmap group reference`: image *n* is the cubemap
    /// whose `cubemap_bitmap_index` is *n*.
    pub cubemap_bitmap: Option<TagReference>,
    /// Per cluster: its [`AtmosphereInUse::parameters`] setting index
    /// ([`atmosphere_setting_index`]); all `None` without an atmosphere.
    pub atmosphere_settings: Vec<Option<u16>>,
    /// Per cluster: its [`CameraFxInUse::palette`] index.
    pub camera_fx: Vec<Option<u16>>,
    /// Per cluster: indices into [`Halo3LevelAssembly::decals`] of the decals
    /// baked into it (`c_decal_system::add_cluster_to_pvs` places a cluster's
    /// runtime decals when it enters the PVS; 2-odst §7, Ares
    /// `decals.cpp:2363`).
    pub decals: Vec<Vec<u32>>,
}

/// One `atmosphere` palette entry.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AtmospherePaletteEntry {
    pub name: Option<String>,
    /// `Atmosphere Setting Index`: an index into the `skya`'s `atmosphere
    /// settings`; `None` when negative.
    pub setting: Option<u16>,
}

/// The level's `sky_atm_parameters`.
#[derive(Debug, Clone)]
pub struct AtmosphereInUse {
    pub tag: TagReference,
    /// After tool's postprocess (defaults, clamps, β vectors).
    pub parameters: SkyAtmParameters,
}

/// One `camera_fx_settings` tag the level reads.
#[derive(Debug, Clone)]
pub struct CameraFxTag {
    pub tag: TagReference,
    /// After tool's postprocess (`log2` brightness, fixed fills).
    pub settings: CameraFxSettings,
    /// The parameter structs the postprocess filled.
    pub filled: Vec<&'static str>,
}

/// One `camera fx palette` entry.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CameraFxPaletteEntry {
    pub name: Option<String>,
    /// `cluster camera_fx tag`, as a [`CameraFxInUse::tags`] index; `None`
    /// for a null or unreadable reference.
    pub settings: Option<usize>,
    /// Flag `force exposure`: the exposure target is `forced exposure` and
    /// the auto bit is cleared.
    pub force_exposure: bool,
    /// Flag `force auto-exposure`: the auto bit is set and the auto
    /// brightness term is `forced exposure` (the `forced auto-exposure screen
    /// brightness` field is never read); applied after `force exposure`.
    pub force_auto_exposure: bool,
    /// Flag `override exposure bounds`: min/max are [`Self::exposure_bounds`].
    pub override_exposure_bounds: bool,
    /// Flag `override inherent bloom`: the inherent bloom and bloom intensity
    /// targets are this entry's (Halo 3 only).
    pub override_inherent_bloom: bool,
    /// Flag `override bloom intensity`: never tested by either game.
    pub override_bloom_intensity: bool,
    pub forced_exposure: f32,
    /// `(exposure min, exposure max)`.
    pub exposure_bounds: (f32, f32),
    pub inherent_bloom: f32,
    pub bloom_intensity: f32,
}

impl CameraFxPaletteEntry {
    /// Whether the entry's inherent bloom and bloom intensity replace the
    /// parameters' targets: Halo 3 reads bit 3 (MCC `0x1802877EC`, Ares
    /// `camera_fx_settings.cpp:681, 693`); ODST's update (`0x14091C830`)
    /// never reads it (1-odst §4.6).
    pub fn bloom_override_applies(&self, game: GameId) -> bool {
        self.override_inherent_bloom && game == GameId::Halo3
    }
}

/// The camera effects tags of the level and their palette.
#[derive(Debug, Clone, Default)]
pub struct CameraFxInUse {
    /// Each tag read once, postprocessed.
    pub tags: Vec<CameraFxTag>,
    /// The scenario's `camera effects`, a [`Self::tags`] index.
    pub scenario: Option<usize>,
    /// The globals' `default camera fx settings`, a [`Self::tags`] index.
    pub default: Option<usize>,
    pub palette: Vec<CameraFxPaletteEntry>,
}

/// Which source a camera effects parameter came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraFxLevel {
    /// The camera cluster's palette entry's tag.
    Cluster,
    /// The scenario's `camera effects`.
    Scenario,
    /// The globals' `default camera fx settings`.
    Default,
}

/// The sources one view's camera effects choose from, highest first.
///
/// The game's first source, the window's scripted settings, is left out:
/// every parameter of it has `use default` set and nothing else writes it,
/// so it never wins in the shipped game (1-h3 C.2.1, MCC `0x180287088`).
/// ODST's vision-mode overlay (1-odst §4.6) applies only in VISR and is left
/// out too.
#[derive(Debug, Clone, Copy, Default)]
pub struct CameraFxChain<'a> {
    pub palette_entry: Option<&'a CameraFxPaletteEntry>,
    pub cluster: Option<&'a CameraFxSettings>,
    pub scenario: Option<&'a CameraFxSettings>,
    pub default: Option<&'a CameraFxSettings>,
}

impl<'a> CameraFxChain<'a> {
    /// `choose_valid_parameter` (MCC `0x180287798`, Ares
    /// `camera_fx_settings.cpp:585-614`) for one parameter struct: `get`
    /// picks it from a tag, `use_default` reads its `use default (ignore
    /// these values)` bit. Cluster, then scenario, then default; a missing
    /// source is skipped; a source whose parameter has `use default` passes
    /// on to the next; the default is taken whatever its own bit says, and
    /// the last source reached is used even with its bit set. `None` when
    /// there is no source at all.
    pub fn choose<P: 'a>(&self, get: impl Fn(&'a CameraFxSettings) -> &'a P, use_default: impl Fn(&P) -> bool) -> Option<(CameraFxLevel, &'a P)> {
        let mut chosen = None;
        for (level, source) in [(CameraFxLevel::Cluster, self.cluster), (CameraFxLevel::Scenario, self.scenario), (CameraFxLevel::Default, self.default)] {
            let Some(s) = source else { continue };
            let p = get(s);
            chosen = Some((level, p));
            if level == CameraFxLevel::Default || !use_default(p) {
                break;
            }
        }
        chosen
    }
}

/// One created object's lighting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectLight {
    pub light: Sh9Light,
    pub source: LightingSource,
    /// The lighting sample's diffuse (`s_geometry_sample::m_diffuse`):
    /// what `tint from diffuse texture` multiplies an effect's particles by
    /// (`effect_lightprobe_get_diffuse_tint`).
    pub diffuse: [f32; 3],
}

/// Which builders [`halo3_level_assembly_with`] runs.
#[derive(Debug, Clone, Copy)]
pub struct AssemblyOptions {
    /// What the sampler reads (albedo for the bounce lobe).
    pub sampling: SamplingOptions,
    pub object_lighting: bool,
    pub decals: bool,
    pub decorators: bool,
    /// Light the decorators by their rays (`light_decorators`): Halo 3's in
    /// the bake, ODST's after its runtime build
    /// (`decorator_build_odst::odst_decorators_light`).
    pub light_decorators: bool,
}

impl Default for AssemblyOptions {
    fn default() -> Self {
        AssemblyOptions { sampling: SamplingOptions::default(), object_lighting: true, decals: true, decorators: true, light_decorators: true }
    }
}

// The assembly is built on a worker with the level and handed back.
const _: fn() = || {
    fn send<T: Send>() {}
    send::<Halo3LevelAssembly>();
};

impl Halo3LevelAssembly {
    /// Active BSP `index`'s data.
    pub fn bsp(&self, index: BspIndex) -> Option<&BspAssembly> {
        self.bsps.iter().find(|b| b.index == index)
    }

    /// The atmosphere setting of `cluster` (`get_atmosphere_setting`); `None`
    /// where the game fogs nothing.
    pub fn atmosphere_setting(&self, cluster: ClusterReference) -> Option<&AtmosphereSetting> {
        let k = self.bsp(cluster.bsp)?.atmosphere_settings.get(usize::from(cluster.cluster)).copied().flatten()?;
        self.atmosphere.as_ref()?.parameters.atmosphere_settings.get(usize::from(k))
    }

    /// Whether it rains in `cluster`: its atmosphere setting's `Raining`
    /// flag (ODST's `atmosphere_flags` option 3, mask `0x8`), the flag
    /// footfalls.md's ODST test set to swap concrete 104 for wet concrete
    /// 247. A cluster with no setting is dry. Read by option name, so a
    /// title whose flags name no `Raining` (Halo 3) is always dry.
    pub fn raining(&self, cluster: ClusterReference) -> bool {
        self.atmosphere_setting(cluster).is_some_and(|s| crate::render::camera_fx_settings::parameter_flag(&s.flags, "Raining"))
    }

    /// The camera effects sources of a view whose camera is in `cluster`
    /// (`None`: outside every cluster, so no palette entry).
    pub fn camera_fx_chain(&self, cluster: Option<ClusterReference>) -> CameraFxChain<'_> {
        let tag = |i: Option<usize>| i.and_then(|i| self.camera_fx.tags.get(i)).map(|t| &t.settings);
        let palette_entry = cluster
            .and_then(|c| self.bsp(c.bsp)?.camera_fx.get(usize::from(c.cluster)).copied().flatten())
            .and_then(|i| self.camera_fx.palette.get(usize::from(i)));
        CameraFxChain {
            palette_entry,
            cluster: tag(palette_entry.and_then(|e| e.settings)),
            scenario: tag(self.camera_fx.scenario),
            default: tag(self.camera_fx.default),
        }
    }
}

/// `get_atmosphere_setting`'s choice for one cluster (halo3.dll
/// `0x1801C4DE0`, Ares `atmosphere.cpp:421-474`; 1-h3 D.2.1), given the
/// cluster's `atmosphere index` (NONE = `None`), the palette and the number
/// of `atmosphere settings`:
///
/// - NONE: setting 0 when there is one ("global_default"), else none;
/// - `i`: palette entry `i`'s `Atmosphere Setting Index` `k` when `k` is
///   below the count, else none (also for a palette entry that does not
///   exist).
pub fn atmosphere_setting_index(cluster_atmosphere: Option<u8>, palette: &[AtmospherePaletteEntry], setting_count: usize) -> Option<u16> {
    match cluster_atmosphere {
        None => (setting_count > 0).then_some(0),
        Some(i) => palette.get(usize::from(i))?.setting.filter(|&k| usize::from(k) < setting_count),
    }
}

/// [`halo3_level_assembly_with`] with every builder on.
pub fn halo3_level_assembly(level: &Level, p: &BackendTags) -> Halo3LevelAssembly {
    halo3_level_assembly_with(level, p, &AssemblyOptions::default())
}

/// Run the Halo 3 / ODST builders over `level` (module doc), reading what
/// they need through `p`, each tag once and dropped.
pub fn halo3_level_assembly_with(level: &Level, p: &BackendTags, options: &AssemblyOptions) -> Halo3LevelAssembly {
    halo3_level_assembly_with_objects(level, p, options, None)
}

/// [`halo3_level_assembly_with`] whose object lighting rays meet the placed
/// objects' collision `objects` (`lights_distant_lighting_at_point_new` does
/// not ignore objects); the assembly keeps them
/// ([`Halo3LevelAssembly::object_colliders`]).
pub fn halo3_level_assembly_with_objects(level: &Level, p: &BackendTags, options: &AssemblyOptions, objects: Option<Arc<dyn ObjectColliders>>) -> Halo3LevelAssembly {
    let game = level.scenario.game;
    let mut out = Halo3LevelAssembly {
        game,
        bsps: Vec::new(),
        atmosphere_palette: Vec::new(),
        atmosphere: None,
        camera_fx: CameraFxInUse::default(),
        object_lights: Vec::new(),
        decals: Vec::new(),
        decorators: DecoratorGroups::default(),
        warnings: Vec::new(),
        steps: Vec::new(),
        object_colliders: objects.clone(),
    };
    if !matches!(game, GameId::Halo3 | GameId::Halo3Odst) {
        out.warnings.push(format!("{game:?} is not a Halo 3 or ODST level: nothing assembled"));
        return out;
    }
    let mut clock = Instant::now();
    let mut step = |out: &mut Halo3LevelAssembly, name: &'static str| {
        out.steps.push((name, clock.elapsed().as_secs_f64() * 1000.0));
        clock = Instant::now();
    };

    // 1. Per BSP: palettes and cubemaps.
    let cubemap_positions: Vec<RealPoint3d> = level.scenario.cubemaps.iter().map(|c| c.position).collect();
    out.bsps = level.bsps.iter().map(|b| bsp_cluster_data(level, b, &cubemap_positions)).collect();
    step(&mut out, "palettes and cubemaps");

    // 2–3. The scenario's atmosphere and camera effects, and their palettes.
    let side = read_scenario_side(p, level, &mut out.warnings);
    out.atmosphere_palette = side.atmosphere_palette;
    if out.atmosphere_palette.len() != level.scenario.atmosphere_palette.len() {
        out.warnings.push(format!(
            "atmosphere palette: {} entries read, the scenario model holds {}",
            out.atmosphere_palette.len(),
            level.scenario.atmosphere_palette.len()
        ));
    }
    if side.camera_fx_palette.len() != level.scenario.camera_fx_palette.len() {
        out.warnings.push(format!(
            "camera fx palette: {} entries read, the scenario model holds {}",
            side.camera_fx_palette.len(),
            level.scenario.camera_fx_palette.len()
        ));
    }
    out.atmosphere = side.atmospheric.and_then(|r| read_atmosphere(p, &r, game, &mut out.warnings));
    let setting_count = out.atmosphere.as_ref().map_or(0, |a| a.parameters.atmosphere_settings.len());
    for b in &mut out.bsps {
        b.atmosphere_settings = if out.atmosphere.is_some() {
            b.palettes.clusters.iter().map(|c| atmosphere_setting_index(c.atmosphere, &out.atmosphere_palette, setting_count)).collect()
        } else {
            vec![None; b.palettes.clusters.len()]
        };
    }
    out.camera_fx = read_camera_fx(p, side.camera_effects, side.camera_fx_palette, game, &mut out.warnings);
    let palette_len = out.camera_fx.palette.len();
    for b in &mut out.bsps {
        b.camera_fx = b.palettes.clusters.iter().map(|c| c.camera_fx.map(u16::from).filter(|&i| usize::from(i) < palette_len)).collect();
    }
    step(&mut out, "atmosphere and camera fx");

    // 4. Object lighting, decals, decorators through one sampler.
    if !(options.object_lighting || options.decals || options.decorators) {
        return out;
    }
    let sampling = level_sampling_load(p, level, options.sampling);
    out.warnings.extend_from_slice(&sampling.warnings);
    step(&mut out, "sampling");

    if options.object_lighting {
        let mut inputs = object_lighting_inputs_load(p, level);
        inputs.objects = objects;
        out.warnings.extend_from_slice(&inputs.warnings);
        out.object_lights = objects_lighting_sampled(level, &sampling, &inputs)
            .into_iter()
            .map(|(light, source, diffuse)| ObjectLight { light, source, diffuse })
            .collect();
        if game == GameId::Halo3Odst {
            out.warnings.push("ODST object lighting: the sideways rays are not scaled by the bounding radius (2-odst §1 item 6); Halo 3's fixed table is used".into());
        }
        step(&mut out, "object lighting");
    }

    if options.decals {
        let inputs = runtime_decal_inputs_load(p, level);
        out.warnings.extend_from_slice(&inputs.warnings);
        out.decals = runtime_decals(level, &sampling, &inputs);
        let mut outside = 0;
        for (i, d) in out.decals.iter().enumerate() {
            match out.bsps.iter_mut().find(|b| b.index == d.bsp).and_then(|b| b.decals.get_mut(usize::from(d.cluster))) {
                Some(list) => list.push(i as u32),
                None => outside += 1,
            }
        }
        if outside > 0 {
            out.warnings.push(format!("{outside} decal meshes name a cluster their BSP does not have"));
        }
        step(&mut out, "decals");
    }

    if options.decorators {
        let inputs = decorator_bake_inputs_load(p, level);
        out.warnings.extend_from_slice(&inputs.warnings);
        // ODST bakes no light into decorators: the placement's tint, the sun
        // from the cluster's visible sky (2-odst §6, `0x140504580`).
        let light = options.light_decorators && game == GameId::Halo3;
        out.decorators = decorator_bake(level, &sampling, &inputs, DecoratorBakeOptions { light });
        if game == GameId::Halo3Odst {
            out.warnings.push(
                "ODST decorators: grouped and packed by Halo 3's bake (unlit); ODST's own build (`0x140504580`, grouping by the placements' \
                 stored cluster, tint conversion `0x14062E4B0`) is not ported"
                    .into(),
            );
        }
        step(&mut out, "decorators");
    }
    out
}

/// One BSP's palettes and cubemap lists; the per-cluster selections that
/// need the scenario's tags are filled later.
fn bsp_cluster_data(level: &Level, b: &LoadedBsp, cubemap_positions: &[RealPoint3d]) -> BspAssembly {
    let structure = &b.structure;
    let palettes = cluster_palettes(&level.scenario, structure);
    let bounds: Vec<ClusterBounds> = structure
        .clusters
        .iter()
        .map(|c| ClusterBounds {
            x: (c.bounds[0].lower, c.bounds[0].upper),
            y: (c.bounds[1].lower, c.bounds[1].upper),
            z: (c.bounds[2].lower, c.bounds[2].upper),
        })
        .collect();
    // The BSP's own point query: the leaf from node 0 of its collision BSP,
    // then that leaf's cluster (tool `0x140AB84B0`).
    let collision = level.collision.bsp(b.index);
    let cluster_at = |p: RealPoint3d| collision.and_then(|c| c.structure.bsp3d_test_point(p).and_then(|leaf| c.cluster_of_leaf(leaf)));
    let cubemaps = structure_bsp_build_cubemaps_from_scenario(cubemap_positions, &bounds, &cluster_at);
    let n = structure.clusters.len();
    BspAssembly {
        index: b.index,
        palettes,
        cubemaps,
        cubemap_bitmap: level.scenario.bsps.get(usize::from(b.index)).and_then(|x| x.cubemap_bitmaps.clone()),
        atmosphere_settings: vec![None; n],
        camera_fx: vec![None; n],
        decals: vec![Vec::new(); n],
    }
}

/// A camera fx palette entry as read, before its tag is.
struct RawCameraFxEntry {
    entry: CameraFxPaletteEntry,
    tag: Option<TagReference>,
}

/// What the scenario (and its cluster data resource) say about the
/// atmosphere and camera effects.
struct ScenarioSide {
    atmospheric: Option<TagReference>,
    camera_effects: Option<TagReference>,
    atmosphere_palette: Vec<AtmospherePaletteEntry>,
    camera_fx_palette: Vec<RawCameraFxEntry>,
}

fn read_scenario_side(p: &BackendTags, level: &Level, warnings: &mut Vec<String>) -> ScenarioSide {
    let mut side = ScenarioSide { atmospheric: None, camera_effects: None, atmosphere_palette: Vec::new(), camera_fx_palette: Vec::new() };
    // The layer that owns the cluster data (E-A's merge: a loaded primary
    // resource takes the category from the scenario).
    let resource = level.scenario.merges.sources.iter().find(|s| s.group == CLUSTER_DATA_RESOURCE).map(|s| s.path.clone());
    match p.read_tag_shared("scenario", &level.scenario.path) {
        Ok(t) => {
            let root = t.root();
            side.atmospheric = tag_ref_field(&root, "atmospheric");
            side.camera_effects = tag_ref_field(&root, "camera effects");
            if resource.is_none() {
                side.atmosphere_palette = read_atmosphere_palette(root, "atmosphere");
                side.camera_fx_palette = read_camera_fx_palette(root);
            }
        }
        Err(e) => warnings.push(format!("scenario {}: {e}", level.scenario.path)),
    }
    if let Some(path) = resource {
        match p.read_tag_shared(CLUSTER_DATA_RESOURCE, &path) {
            Ok(t) => {
                side.atmosphere_palette = read_atmosphere_palette(t.root(), "atmosphere palette");
                side.camera_fx_palette = read_camera_fx_palette(t.root());
            }
            Err(e) => warnings.push(format!("{CLUSTER_DATA_RESOURCE} {path}: {e}")),
        }
    }
    side
}

/// The `atmosphere` palette (`structure_bsp_atmosphere_palette_block`: name,
/// `Atmosphere Setting Index`; 1-h3 D.1.3).
fn read_atmosphere_palette(root: TagStruct<'_>, block: &str) -> Vec<AtmospherePaletteEntry> {
    let Some(b) = root.field(block).and_then(|f| f.as_block()) else { return Vec::new() };
    b.iter()
        .map(|e| AtmospherePaletteEntry {
            name: e.read_string_id("name"),
            setting: e.read_int_any("Atmosphere Setting Index").and_then(|v| u16::try_from(v).ok()),
        })
        .collect()
}

/// The `camera fx palette` (1-h3 C.2.2), flags read by option name.
fn read_camera_fx_palette(root: TagStruct<'_>) -> Vec<RawCameraFxEntry> {
    let Some(b) = root.field("camera fx palette").and_then(|f| f.as_block()) else { return Vec::new() };
    b.iter()
        .map(|e| {
            let set: Vec<String> = e.read_flag_names("flags").unwrap_or_default().iter().map(|(_, n)| fold(n)).collect();
            let has = |name: &str| set.contains(&fold(name));
            let real = |name: &str| e.read_real(name).unwrap_or(0.0);
            RawCameraFxEntry {
                entry: CameraFxPaletteEntry {
                    name: e.read_string_id("name"),
                    settings: None,
                    force_exposure: has("force exposure"),
                    force_auto_exposure: has("force auto-exposure"),
                    override_exposure_bounds: has("override exposure bounds"),
                    override_inherent_bloom: has("override inherent bloom"),
                    override_bloom_intensity: has("override bloom intensity"),
                    forced_exposure: real("forced exposure"),
                    exposure_bounds: (real("exposure min"), real("exposure max")),
                    inherent_bloom: real("inherent bloom"),
                    bloom_intensity: real("bloom intensity"),
                },
                tag: tag_ref_field(&e, "cluster camera_fx tag"),
            }
        })
        .collect()
}

/// The `skya` decoded and run through tool's postprocess.
fn read_atmosphere(p: &BackendTags, r: &TagReference, game: GameId, warnings: &mut Vec<String>) -> Option<AtmosphereInUse> {
    match p.read_reference_shared(r) {
        Ok(t) => {
            let (mut parameters, _) = SkyAtmParameters::decode_root(t.root(), game);
            sky_atm_parameters_postprocess(&mut parameters);
            Some(AtmosphereInUse { tag: r.clone(), parameters })
        }
        Err(e) => {
            warnings.push(format!("atmosphere {} {}: {e}", crate::tag_files::reference_group_name(r), r.path));
            None
        }
    }
}

/// Every camera effects tag the level reads, each once: the scenario's, the
/// globals' default and the palette entries'.
fn read_camera_fx(p: &BackendTags, scenario: Option<TagReference>, palette: Vec<RawCameraFxEntry>, game: GameId, warnings: &mut Vec<String>) -> CameraFxInUse {
    let default = match p.read_tag_shared(GLOBALS.0, GLOBALS.1) {
        Ok(t) => tag_ref_field(&t.root(), "default camera fx settings"),
        Err(e) => {
            warnings.push(format!("globals {}: {e}", GLOBALS.1));
            None
        }
    };
    let mut reader = CameraFxReader { game, seen: HashMap::new(), out: CameraFxInUse::default(), warnings };
    let scenario_index = scenario.and_then(|r| reader.read(p, &r));
    let default_index = default.and_then(|r| reader.read(p, &r));
    for raw in palette {
        let settings = raw.tag.and_then(|r| reader.read(p, &r));
        reader.out.palette.push(CameraFxPaletteEntry { settings, ..raw.entry });
    }
    let mut out = reader.out;
    out.scenario = scenario_index;
    out.default = default_index;
    out
}

/// Reads each camera effects tag once, by path.
struct CameraFxReader<'w> {
    game: GameId,
    seen: HashMap<String, Option<usize>>,
    out: CameraFxInUse,
    warnings: &'w mut Vec<String>,
}

impl CameraFxReader<'_> {
    fn read(&mut self, p: &BackendTags, r: &TagReference) -> Option<usize> {
        let key = r.path.to_ascii_lowercase();
        if let Some(&i) = self.seen.get(&key) {
            return i;
        }
        let i = match p.read_reference_shared(r) {
            Ok(t) => {
                let (mut settings, _) = CameraFxSettings::decode_root(t.root(), self.game);
                let done = camera_fx_settings_postprocess(&mut settings);
                self.out.tags.push(CameraFxTag { tag: r.clone(), settings, filled: done.filled });
                Some(self.out.tags.len() - 1)
            }
            Err(e) => {
                self.warnings.push(format!("camera fx {} {}: {e}", crate::tag_files::reference_group_name(r), r.path));
                None
            }
        };
        self.seen.insert(key, i);
        i
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn palette(settings: &[Option<u16>]) -> Vec<AtmospherePaletteEntry> {
        settings.iter().map(|&setting| AtmospherePaletteEntry { name: None, setting }).collect()
    }

    #[test]
    fn atmosphere_setting_follows_get_atmosphere_setting() {
        // 040_voi's palette: basic_haze → 0, rain → 3.
        let p = palette(&[Some(0), Some(3)]);
        assert_eq!(atmosphere_setting_index(Some(1), &p, 7), Some(3));
        assert_eq!(atmosphere_setting_index(Some(0), &p, 7), Some(0));
        // NONE → setting 0 when there is one, else nothing.
        assert_eq!(atmosphere_setting_index(None, &p, 7), Some(0));
        assert_eq!(atmosphere_setting_index(None, &p, 0), None);
        // A setting past the count, a palette entry past the palette, a
        // negative setting: nothing.
        assert_eq!(atmosphere_setting_index(Some(1), &p, 3), None);
        assert_eq!(atmosphere_setting_index(Some(2), &p, 7), None);
        assert_eq!(atmosphere_setting_index(Some(0), &palette(&[None]), 7), None);
    }

    #[test]
    fn camera_fx_choice_falls_through_use_default() {
        let (c, s, d) = (CameraFxSettings::default(), CameraFxSettings::default(), CameraFxSettings::default());
        // Which sources' exposure has `use default` set, by identity.
        let level = |chain: CameraFxChain<'_>, defaulted: &[&CameraFxSettings]| {
            chain.choose(|x| &x.exposure, |e|defaulted.iter().any(|t| std::ptr::eq(e, &t.exposure))).map(|(l, _)| l)
        };
        let all = CameraFxChain { palette_entry: None, cluster: Some(&c), scenario: Some(&s), default: Some(&d) };
        assert_eq!(level(all, &[]), Some(CameraFxLevel::Cluster));
        assert_eq!(level(all, &[&c]), Some(CameraFxLevel::Scenario));
        // The default is taken whatever its own bit says.
        assert_eq!(level(all, &[&c, &s, &d]), Some(CameraFxLevel::Default));
        // A missing source is skipped.
        assert_eq!(level(CameraFxChain { scenario: None, ..all }, &[&c]), Some(CameraFxLevel::Default));
        // The last source reached is used even with its bit set.
        assert_eq!(level(CameraFxChain { scenario: None, default: None, ..all }, &[&c]), Some(CameraFxLevel::Cluster));
        assert_eq!(level(CameraFxChain::default(), &[]), None);
    }

    #[test]
    fn odst_ignores_the_bloom_override() {
        let e = CameraFxPaletteEntry { override_inherent_bloom: true, ..CameraFxPaletteEntry::default() };
        assert!(e.bloom_override_applies(GameId::Halo3));
        assert!(!e.bloom_override_applies(GameId::Halo3Odst));
    }
}
