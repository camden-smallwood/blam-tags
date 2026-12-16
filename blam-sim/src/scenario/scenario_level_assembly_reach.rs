//! A loaded Reach level assembled for drawing: what the engine builds when
//! it connects each BSP (`structure_bsp_connect_to_scenario_resources_locked`
//! M `0x140128A20`), rebuilt from the loose tags, plus each object's light at
//! creation. Package R-E; Halo 3's assembly
//! ([`super::scenario_level_assembly`]) is the model.
//!
//! [`reach_level_assembly`] runs, in order:
//!
//! 1. per active BSP: the cluster palette selections (the copy of
//!    `scenario cluster data[bsp]` into the sbsp, X `0x82fec0a8`; 1-reach
//!    §2.9), the cluster cubemap lists by checksum and each instance's
//!    `cubemap sample 0` (M `0x140356DF0`, `0x14081F390`; 3-reach §1), the
//!    `stli` runtime lights and flares (3-reach §3), the water parts as
//!    instanced patches (3-reach §4.5);
//! 2. the atmosphere: the scenario's `atmosphere_fog` palette postprocessed,
//!    the dumplings, and per cluster the stored index the per-view blend
//!    starts from (`sample_atmosphere`, M `0x140803F60`; the blend is per
//!    view, [`ReachAtmosphere::sample`]);
//! 3. the camera effects: palette, scenario `camera effects`, globals
//!    default, each postprocessed once (`c_camera_fx_values::update` M
//!    `0x1407E89C0`; 3-reach §4.6);
//! 4. the dual-vMF lightmap's draw bindings and the samplers
//!    ([`reach_sampling_load`]), then each object's light, the runtime decals
//!    and the decorator blocks.
//!
//! What is not ported is in [`ReachLevelAssembly::warnings`].

use std::collections::HashMap;
use std::time::Instant;

use blam_tags::tag_files::tag_fields::TagFieldData;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags_definitions::runtime::{TagStructDecode, fold};

use crate::cubemaps::cubemap_reach::{ReachClusterCubemaps, ReachCubemapSample, ReachCubemapSource, instance_cubemap_sample, structure_bsp_build_cubemaps_from_scenario_reach};
use crate::decorators::decorator_bake_reach::{ReachDecoratorLighting, ReachDecorators, reach_decorator_bake, reach_decorator_inputs_load};
use crate::geometry::geometry_sampling::{SamplingOptions, level_sampling_load};
use crate::geometry::geometry_sampling_reach::reach_sampling_load;
use crate::geometry::water_reach::{WaterPart, reach_water_load};
use crate::render::camera_fx_settings::{CameraFxSettings, camera_fx_settings_postprocess};
use crate::render::render_objects_static_lighting_reach::{ReachObjectLight, reach_object_lighting, reach_object_lighting_inputs_load};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_level_assembly::{CameraFxChain, CameraFxInUse, CameraFxPaletteEntry, CameraFxTag};
use crate::scenario::scenario_lightmap_reach::{ReachBspLighting, ReachSkyLighting};
use crate::scenario::scenario_zone_state::{Level, LoadedBsp};
use crate::sky_atm::atmosphere_fog_reach::{ReachAtmosphere, reach_atmosphere_load};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_cluster_palettes::{ClusterBounds, ClusterPalettes, cluster_palettes};
use crate::structures::structure_lighting_info_reach::{AnalyticalLightIndex, MaxLight, StructureLightingInfo, lights_add_max_light_in_lighting_info, reach_lighting_info_load, uber_light};
use crate::structures::structure_runtime_decals::{DecalMesh, runtime_decal_inputs_load, runtime_decals};
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

const CLUSTER_DATA_RESOURCE: &str = "scenario_cluster_data_resource";
const CUBEMAP_RESOURCE: &str = "scenario_cubemap_resource";
const GLOBALS: (&str, &str) = ("globals", "globals\\globals");

/// What drawing a Reach level needs beyond the [`Level`], owned and `Send`.
#[derive(Debug, Clone)]
pub struct ReachLevelAssembly {
    /// Per active BSP, in [`Level::bsps`] order.
    pub bsps: Vec<ReachBspAssembly>,
    /// The fog palette, dumplings and globals; [`ReachAtmosphere::sample`]
    /// blends one setting per view.
    pub atmosphere: ReachAtmosphere,
    /// Halo 3's shapes; [`reach_bloom_override_applies`] replaces
    /// [`CameraFxPaletteEntry::bloom_override_applies`] for Reach.
    pub camera_fx: CameraFxInUse,
    /// Per active BSP: its `stli`, postprocessed.
    pub lighting_info: Vec<(BspIndex, StructureLightingInfo)>,
    /// Per scenario sky: `default dual vmf` and sun.
    pub skies: Vec<ReachSkyLighting>,
    /// `rasterizer\direction_lut_1002`, decoded.
    pub direction_lut: Vec<[f32; 3]>,
    /// Per [`Level::objects`] index.
    pub object_lights: Vec<ReachObjectLight>,
    /// Every active BSP's runtime decal meshes.
    pub decals: Vec<DecalMesh>,
    pub decorators: ReachDecorators,
    pub warnings: Vec<String>,
    /// `(step, milliseconds)`.
    pub steps: Vec<(&'static str, f64)>,
}

/// One active BSP's data.
#[derive(Debug, Clone)]
pub struct ReachBspAssembly {
    pub index: BspIndex,
    pub palettes: ClusterPalettes,
    /// Per cluster: the stored `atmosphere index` the per-view blend starts
    /// from (`None` = NONE).
    pub atmosphere: Vec<Option<i16>>,
    /// Per cluster: a [`CameraFxInUse::palette`] index.
    pub camera_fx: Vec<Option<u16>>,
    /// Per cluster: a `weather palette` index.
    pub weather: Vec<Option<u32>>,
    pub cubemaps: ReachClusterCubemaps,
    pub cubemap_bitmap: Option<TagReference>,
    /// Per sbsp instance: its `cubemap sample 0`.
    pub instance_cubemaps: Vec<Option<ReachCubemapSample>>,
    /// The dual-vMF lightmap's draw bindings.
    pub lighting: ReachBspLighting,
    /// The `stli` lights the game creates (bake-only lights only for their
    /// flare or rain volume).
    pub lights: Vec<MaxLight>,
    pub water: Vec<WaterPart>,
    /// Per cluster: indices into [`ReachLevelAssembly::decals`].
    pub decals: Vec<Vec<u32>>,
}

/// An analytical light as a draw binds it: direction (directional) or
/// position, and colour.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnalyticalLight {
    pub vector: [f32; 3],
    pub colour: [f32; 3],
    pub directional: bool,
}

/// Which builders run.
#[derive(Debug, Clone, Copy)]
pub struct ReachAssemblyOptions {
    pub object_lighting: bool,
    pub decals: bool,
    pub decorators: bool,
    /// Bake the decorators' light (else the unlit tint stays in the bytes).
    pub light_decorators: bool,
    pub water: bool,
}

impl Default for ReachAssemblyOptions {
    fn default() -> Self {
        ReachAssemblyOptions { object_lighting: true, decals: true, decorators: true, light_decorators: true, water: true }
    }
}

const _: fn() = || {
    fn send<T: Send>() {}
    send::<ReachLevelAssembly>();
};

/// Whether a palette entry's `inherent bloom` and `bloom intensity` replace
/// the targets: Reach reads the bit in both builds (MCC verified in
/// disassembly `0x1407E8A74–0x1407E8BA2`, 3-reach §4.6).
pub fn reach_bloom_override_applies(e: &CameraFxPaletteEntry) -> bool {
    e.override_inherent_bloom
}

impl ReachLevelAssembly {
    pub fn bsp(&self, index: BspIndex) -> Option<&ReachBspAssembly> {
        self.bsps.iter().find(|b| b.index == index)
    }

    /// The camera effects sources of a view in `cluster`. Reach's chain also
    /// has the rain tag and the vision mode above the cluster (1-reach §7);
    /// neither applies to a still preview without weather or a vision mode.
    pub fn camera_fx_chain(&self, cluster: Option<ClusterReference>) -> CameraFxChain<'_> {
        let tag = |i: Option<usize>| i.and_then(|i| self.camera_fx.tags.get(i)).map(|t| &t.settings);
        let palette_entry = cluster
            .and_then(|c| self.bsp(c.bsp)?.camera_fx.get(usize::from(c.cluster)).copied().flatten())
            .and_then(|i| self.camera_fx.palette.get(usize::from(i)));
        CameraFxChain { palette_entry, cluster: tag(palette_entry.and_then(|e| e.settings)), scenario: tag(self.camera_fx.scenario), default: tag(self.camera_fx.default) }
    }

    /// The stored atmosphere index of `cluster`, for [`ReachAtmosphere::sample`].
    pub fn cluster_atmosphere(&self, cluster: ClusterReference) -> Option<i16> {
        self.bsp(cluster.bsp)?.atmosphere.get(usize::from(cluster.cluster)).copied().flatten()
    }

    /// The light an `analytical light index` names
    /// (`c_lighting_interface::get_lightmap_analytical_light`, X
    /// `0x826df298`, M `0x14087D370`): sky `k mod count`'s sun, an `stli`
    /// uber light, or none.
    pub fn analytical_light(&self, index: i32) -> Option<AnalyticalLight> {
        match AnalyticalLightIndex::from_raw(index) {
            AnalyticalLightIndex::None => None,
            AnalyticalLightIndex::Sky(k) => {
                let n = self.skies.len();
                let (d, c) = self.skies.get(usize::from(k) % n.max(1))?.sun?;
                Some(AnalyticalLight { vector: d, colour: c, directional: true })
            }
            AnalyticalLightIndex::Uber { bsp, instance } => {
                let info = &self.lighting_info.iter().find(|(b, _)| *b == bsp)?.1;
                let (vector, colour, directional) = uber_light(info, instance)?;
                Some(AnalyticalLight { vector, colour, directional })
            }
        }
    }
}

/// [`reach_level_assembly_with`] with every builder on.
pub fn reach_level_assembly(level: &Level, p: &BackendTags) -> ReachLevelAssembly {
    reach_level_assembly_with(level, p, &ReachAssemblyOptions::default())
}

/// Run the Reach builders over `level`, each tag read once and dropped.
pub fn reach_level_assembly_with(level: &Level, p: &BackendTags, options: &ReachAssemblyOptions) -> ReachLevelAssembly {
    let game = level.scenario.game;
    let mut out = ReachLevelAssembly {
        bsps: Vec::new(),
        atmosphere: ReachAtmosphere::default(),
        camera_fx: CameraFxInUse::default(),
        lighting_info: Vec::new(),
        skies: Vec::new(),
        direction_lut: Vec::new(),
        object_lights: Vec::new(),
        decals: Vec::new(),
        decorators: ReachDecorators::default(),
        warnings: Vec::new(),
        steps: Vec::new(),
    };
    if game != GameId::HaloReach {
        out.warnings.push(format!("{game:?} is not a Reach level: nothing assembled"));
        return out;
    }
    let mut clock = Instant::now();
    let mut step = |out: &mut ReachLevelAssembly, name: &'static str| {
        out.steps.push((name, clock.elapsed().as_secs_f64() * 1000.0));
        clock = Instant::now();
    };

    // 1. Per BSP: palettes, cubemaps, lights, water.
    let cubemaps = read_cubemap_sources(p, level, &mut out.warnings);
    out.lighting_info = reach_lighting_info_load(p, level, &mut out.warnings);
    for b in &level.bsps {
        let assembled = bsp_assembly(p, level, b, &cubemaps, &mut out.warnings);
        out.bsps.push(assembled);
    }
    for (bsp, info) in &out.lighting_info {
        if let Some(a) = out.bsps.iter_mut().find(|a| a.index == *bsp) {
            a.lights = lights_add_max_light_in_lighting_info(*bsp, info);
        }
    }
    if options.water {
        for (bsp, parts) in reach_water_load(p, level, &mut out.warnings) {
            if let Some(a) = out.bsps.iter_mut().find(|a| a.index == bsp) {
                a.water = parts;
            }
        }
    }
    step(&mut out, "palettes, cubemaps, lights and water");

    // 2–3. Atmosphere and camera effects.
    out.atmosphere = reach_atmosphere_load(p, level, &mut out.warnings);
    if out.atmosphere.palette.len() != level.scenario.atmosphere_palette.len() {
        out.warnings.push(format!("atmosphere palette: {} entries read, the scenario model holds {}", out.atmosphere.palette.len(), level.scenario.atmosphere_palette.len()));
    }
    out.camera_fx = read_camera_fx(p, level, game, &mut out.warnings);
    let palette_len = out.camera_fx.palette.len();
    for b in &mut out.bsps {
        b.camera_fx = b.palettes.clusters.iter().map(|c| c.camera_fx.map(u16::from).filter(|&i| usize::from(i) < palette_len)).collect();
    }
    out.warnings.push("camera fx: the rain tag and the vision-mode sources of Reach's chain are left out (no weather or vision in a still preview)".into());
    step(&mut out, "atmosphere and camera fx");

    // 4. The samplers, then objects, decals, decorators.
    let sampling = reach_sampling_load(p, level);
    out.warnings.extend_from_slice(&sampling.warnings);
    out.skies.clone_from(&sampling.skies);
    out.direction_lut.clone_from(&sampling.lut);
    if out.direction_lut.is_empty() {
        out.warnings.push("rasterizer\\direction_lut_1002 would not read: per-vertex lighting has no directions".into());
    }
    for (a, s) in out.bsps.iter_mut().zip(&sampling.bsps) {
        a.lighting = s.lighting.clone();
    }
    step(&mut out, "lightmap and samplers");
    if !(options.object_lighting || options.decals || options.decorators) {
        return out;
    }
    // The materials' albedo: the decorators' ground colour (`light_placement`).
    let mappings = level_sampling_load(p, level, SamplingOptions { albedo: true });
    out.warnings.extend_from_slice(&mappings.warnings);
    step(&mut out, "surface mappings");

    if options.object_lighting {
        let inputs = reach_object_lighting_inputs_load(p, level);
        out.warnings.extend_from_slice(&inputs.warnings);
        out.object_lights = level.objects.iter().map(|o| reach_object_lighting(level, &mappings, &sampling, &inputs, o)).collect();
        out.warnings.push("object lighting: rays meet only the level (another object's cached light is not sampled)".into());
        step(&mut out, "object lighting");
    }

    if options.decals {
        let inputs = runtime_decal_inputs_load(p, level);
        out.warnings.extend_from_slice(&inputs.warnings);
        out.decals = runtime_decals(level, &mappings, &inputs);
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
        out.warnings.push(
            "decals: Reach's `collide` and `build_mesh` are unread (2-reach §6); Halo 3's projector (the same bin-by-cluster rule, +0.1 test point) builds them"
                .into(),
        );
        step(&mut out, "decals");
    }

    if options.decorators {
        let inputs = reach_decorator_inputs_load(p, level);
        out.warnings.extend_from_slice(&inputs.warnings);
        let lighting = ReachDecoratorLighting { mappings: &mappings, sampling: &sampling, light: options.light_decorators };
        out.decorators = reach_decorator_bake(level, &inputs, Some(&lighting));
        step(&mut out, "decorators");
    }
    out
}

/// The scenario's cubemaps with their reference points: positions and
/// manual flags from the model (already merged and remapped), reference
/// points from the layer that owns the cubemaps (the
/// `scenario_cubemap_resource` when merged, else the scenario), by index.
fn read_cubemap_sources(p: &BackendTags, level: &Level, warnings: &mut Vec<String>) -> Vec<ReachCubemapSource> {
    let m = &level.scenario;
    let mut out: Vec<ReachCubemapSource> = m.cubemaps.iter().map(|c| ReachCubemapSource { position: c.position, reference_points: Vec::new(), manual_bsps: c.manual_bsps }).collect();
    let layer = match m.merges.sources.iter().find(|s| s.group == CUBEMAP_RESOURCE) {
        Some(s) => (s.group.clone(), s.path.clone()),
        None => ("scenario".to_owned(), m.path.clone()),
    };
    match p.read_tag_shared(&layer.0, &layer.1) {
        Ok(t) => {
            let Some(b) = t.root().field("cubemaps").and_then(|f| f.as_block()) else { return out };
            if b.len() != out.len() {
                warnings.push(format!("cubemaps: {} in {} {}, the scenario model holds {}; reference points not read", b.len(), layer.0, layer.1, out.len()));
                return out;
            }
            for (c, e) in out.iter_mut().zip(b.iter()) {
                c.reference_points = e.field("reference points").and_then(|f| f.as_block()).map(|r| r.iter().map(|x| x.read_point3d("reference point")).collect()).unwrap_or_default();
            }
        }
        Err(e) => warnings.push(format!("cubemaps: {} {}: {e}", layer.0, layer.1)),
    }
    out
}

/// A cubemap bitmap's images' `registration point`s.
fn registration_points(p: &BackendTags, r: &TagReference, warnings: &mut Vec<String>) -> Option<Vec<(i16, i16)>> {
    let t = match p.read_reference_shared(r) {
        Ok(t) => t,
        Err(e) => {
            warnings.push(format!("cubemap bitmap {}: {e}", r.path));
            return None;
        }
    };
    let b = t.root().field("bitmaps").and_then(|f| f.as_block())?;
    Some(
        b.iter()
            .map(|e| match e.field("registration point").and_then(|f| f.value()) {
                Some(TagFieldData::Point2d(q)) => (q.x, q.y),
                _ => (i16::MIN, i16::MIN),
            })
            .collect(),
    )
}

fn bsp_assembly(p: &BackendTags, level: &Level, b: &LoadedBsp, cubemaps: &[ReachCubemapSource], warnings: &mut Vec<String>) -> ReachBspAssembly {
    let structure = &b.structure;
    let palettes = cluster_palettes(&level.scenario, structure);
    let bounds: Vec<ClusterBounds> = structure
        .clusters
        .iter()
        .map(|c| ClusterBounds { x: (c.bounds[0].lower, c.bounds[0].upper), y: (c.bounds[1].lower, c.bounds[1].upper), z: (c.bounds[2].lower, c.bounds[2].upper) })
        .collect();
    let collision = level.collision.bsp(b.index);
    let cluster_at = |q: RealPoint3d| collision.and_then(|c| c.structure.bsp3d_test_point(q).and_then(|leaf| c.cluster_of_leaf(leaf)));
    let cubemap_bitmap = level.scenario.bsps.get(usize::from(b.index)).and_then(|x| x.cubemap_bitmaps.clone());
    let registrations = cubemap_bitmap.as_ref().and_then(|r| registration_points(p, r, warnings));
    let lists = structure_bsp_build_cubemaps_from_scenario_reach(b.index, cubemaps, registrations.as_deref(), &bounds, &cluster_at);
    // The cluster an instance's centre misses: the first whose mesh lists it
    // in its instance buckets `[inferred]` (the game walks the cluster's
    // instance-group spheres).
    let mut walked: HashMap<u16, u16> = HashMap::new();
    for (ci, c) in structure.clusters.iter().enumerate() {
        for bucket in &c.instance_buckets {
            for &i in &bucket.instances {
                walked.entry(i).or_insert(ci as u16);
            }
        }
    }
    let instance_cubemaps = structure
        .instances
        .iter()
        .enumerate()
        .map(|(i, inst)| instance_cubemap_sample(&lists, inst.world_sphere_center, cluster_at(inst.world_sphere_center), walked.get(&(i as u16)).copied()))
        .collect();
    let n = structure.clusters.len();
    let atmosphere = palettes.clusters.iter().map(|c| c.atmosphere.map(i16::from)).collect();
    let weather = palettes.clusters.iter().map(|c| c.weather).collect();
    ReachBspAssembly {
        index: b.index,
        palettes,
        atmosphere,
        camera_fx: vec![None; n],
        weather,
        cubemaps: lists,
        cubemap_bitmap,
        instance_cubemaps,
        lighting: ReachBspLighting::default(),
        lights: Vec::new(),
        water: Vec::new(),
        decals: vec![Vec::new(); n],
    }
}

/// A camera fx palette entry as read, before its tag is.
struct RawCameraFxEntry {
    entry: CameraFxPaletteEntry,
    tag: Option<TagReference>,
}

fn read_camera_fx_palette(root: blam_tags::TagStruct<'_>) -> Vec<RawCameraFxEntry> {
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

/// One camera effects tag, read once by path and postprocessed.
fn read_camera_fx_tag(
    p: &BackendTags,
    r: &TagReference,
    game: GameId,
    seen: &mut HashMap<String, Option<usize>>,
    out: &mut CameraFxInUse,
    warnings: &mut Vec<String>,
) -> Option<usize> {
    let key = r.path.to_ascii_lowercase();
    if let Some(&i) = seen.get(&key) {
        return i;
    }
    let i = match p.read_reference_shared(r) {
        Ok(t) => {
            let (mut settings, _) = CameraFxSettings::decode_root(t.root(), game);
            let done = camera_fx_settings_postprocess(&mut settings);
            out.tags.push(CameraFxTag { tag: r.clone(), settings, filled: done.filled });
            Some(out.tags.len() - 1)
        }
        Err(e) => {
            warnings.push(format!("camera fx {} {}: {e}", crate::tag_files::reference_group_name(r), r.path));
            None
        }
    };
    seen.insert(key, i);
    i
}

/// The palette (from the cluster data resource when merged), the scenario's
/// `camera effects` and the globals' default, each tag read once.
fn read_camera_fx(p: &BackendTags, level: &Level, game: GameId, warnings: &mut Vec<String>) -> CameraFxInUse {
    let mut scenario_ref = None;
    let mut palette = Vec::new();
    let resource = level.scenario.merges.sources.iter().find(|s| s.group == CLUSTER_DATA_RESOURCE).map(|s| s.path.clone());
    match p.read_tag_shared("scenario", &level.scenario.path) {
        Ok(t) => {
            scenario_ref = tag_ref_field(&t.root(), "camera effects");
            if resource.is_none() {
                palette = read_camera_fx_palette(t.root());
            }
        }
        Err(e) => warnings.push(format!("scenario {}: {e}", level.scenario.path)),
    }
    if let Some(path) = resource {
        match p.read_tag_shared(CLUSTER_DATA_RESOURCE, &path) {
            Ok(t) => palette = read_camera_fx_palette(t.root()),
            Err(e) => warnings.push(format!("{CLUSTER_DATA_RESOURCE} {path}: {e}")),
        }
    }
    let default_ref = match p.read_tag_shared(GLOBALS.0, GLOBALS.1) {
        Ok(t) => tag_ref_field(&t.root(), "default camera fx settings"),
        Err(e) => {
            warnings.push(format!("globals {}: {e}", GLOBALS.1));
            None
        }
    };
    let mut out = CameraFxInUse::default();
    let mut seen: HashMap<String, Option<usize>> = HashMap::new();
    let scenario_index = scenario_ref.and_then(|r| read_camera_fx_tag(p, &r, game, &mut seen, &mut out, warnings));
    let default_index = default_ref.and_then(|r| read_camera_fx_tag(p, &r, game, &mut seen, &mut out, warnings));
    out.scenario = scenario_index;
    out.default = default_index;
    for raw in palette {
        let settings = raw.tag.and_then(|r| read_camera_fx_tag(p, &r, game, &mut seen, &mut out, warnings));
        out.palette.push(CameraFxPaletteEntry { settings, ..raw.entry });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reach_applies_the_bloom_override_where_odst_does_not() {
        let e = CameraFxPaletteEntry { override_inherent_bloom: true, ..CameraFxPaletteEntry::default() };
        assert!(reach_bloom_override_applies(&e));
        // Halo 3's helper answers for Halo 3 only; Reach must not go
        // through it.
        assert!(!e.bloom_override_applies(GameId::HaloReach));
        assert!(!reach_bloom_override_applies(&CameraFxPaletteEntry::default()));
    }
}
