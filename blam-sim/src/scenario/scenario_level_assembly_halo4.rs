//! A loaded Halo 4 level assembled for drawing: what the engine builds when
//! it connects each BSP (`structure_bsp_connect_to_scenario_resources_unlocked`
//! M `0x14015A540`; decorators `structure_bsp_build_decorators_from_scenario`
//! M `0x1401572A0`; lights `lights_initialize_for_new_structure_bsp` M
//! `0x140E62590`), rebuilt from the loose tags, plus each object's light at
//! creation. Package H4-A; Reach's assembly
//! ([`super::scenario_level_assembly_reach`]) is the model. Sources:
//! 4-h4-digest, 1-h4 §3, §5, §7, §9; 2-h4 §2, §6, §8, §9.
//!
//! [`halo4_level_assembly`] runs, in order:
//!
//! 1. the scenario's BSP entries (authored light probes, decorator sunlight,
//!    flags, static shadow sharpening, `bsp specific cubemap`);
//! 2. per active BSP: the cluster palette selections by nearest centroid
//!    (the cluster data is stale in 260 of 280 kit rows, 2-h4 §9), the vMF
//!    lightmap bindings with the baked sun and each instance's entry, the
//!    `stli` Dynamic lights;
//! 3. the atmosphere (palette and dumplings over the scenario tree; the
//!    per-view blend is [`Halo4Atmosphere::sample`]) and the camera effects
//!    (cluster palette → scenario → globals default, each postprocessed
//!    once; 1-h4 §7.1);
//! 4. the `structure_meta` light cones and attached flares at their flags;
//! 5. the sampler, then each object's light (2-h4 §2.3), then the
//!    decorators rebuilt and lit (2-h4 §6).
//!
//! A loose material can request the BSP cube through its bitmap flags even
//! when the shader's extern mode is zero. The renderer uses the instance's
//! stored image index or the cluster's first entry (H4 MCC `0x14088CAC0`,
//! `0x14088C6F0`), independently of the presence of scenario cubemap points.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::{TagFile, TagStruct};
use blam_tags_definitions::runtime::{TagStructDecode, fold};

use crate::cubemaps::cubemap_reach::{ReachClusterCubemaps, build_bsp_cubemaps, cubemap_sources};
use crate::geometry::material_albedo_halo4::halo4_albedo_load;
use crate::decorators::decorator_bake_halo4::{Halo4DecoratorBspEntry, Halo4DecoratorLighting, Halo4Decorators, halo4_decorator_bake, halo4_decorator_inputs_load};
use crate::geometry::geometry_sampling::{SamplingOptions, level_sampling_load};
use crate::geometry::geometry_sampling_halo4::{
    Halo4AirProbe, Halo4Sample, Halo4SampleOutcome, Halo4Sampling, halo4_air_probes, halo4_blend_air_probes, halo4_sample, halo4_sampling_load,
};
use crate::render::camera_fx_settings::{CameraFxSettings, halo4_camera_fx_settings_postprocess};
use crate::render::render_objects_static_lighting_halo4::{
    Halo4AuthoredProbe, Halo4ObjectLight, Halo4ObjectLightingContext, halo4_authored_probe_read, halo4_object_lighting, halo4_object_lighting_inputs_load,
};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_level_assembly::{CameraFxChain, CameraFxInUse, CameraFxPaletteEntry, CameraFxTag};
use crate::scenario::scenario_lightmap_halo4::{Halo4BspEntryLighting, Halo4BspLighting};
use crate::scenario::scenario_zone_state::{Level, LoadedBsp};
use crate::sky_atm::atmosphere_fog_halo4::{Halo4Atmosphere, halo4_atmosphere_load};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_cluster_palettes::{ClusterPalettes, cluster_palettes};
use crate::structures::structure_lighting_info_halo4::{Halo4DynamicLight, Halo4LightingInfo, halo4_dynamic_lights};
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

const GLOBALS: (&str, &str) = ("globals", "globals\\globals");

/// One scenario `structure bsps[i]` entry, as the lighting reads it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo4BspEntry {
    pub authored_light_probe: Option<TagReference>,
    pub vehicle_authored_light_probe: Option<TagReference>,
    /// `decorator sunlight minimum` (+140).
    pub decorator_sunlight_minimum: f32,
    /// Flag `do not desaturate decorators`.
    pub do_not_desaturate_decorators: bool,
    /// Flag `make all shadows blob` (object shadows, 2-h4 §3).
    pub make_all_shadows_blob: bool,
    /// `floating shadow settings/static shadow sharpening` (+184).
    pub static_shadow_sharpening: f32,
    /// `bsp specific cubemap` (+72).
    pub cubemap: Option<TagReference>,
}

/// One active BSP's data.
#[derive(Debug, Clone)]
pub struct Halo4BspAssembly {
    pub index: BspIndex,
    pub palettes: ClusterPalettes,
    /// Per cluster: an [`Halo4Atmosphere::palette`] index (`None` = −1: the
    /// per-view selection's palette-0 fallback).
    pub atmosphere: Vec<Option<u16>>,
    /// Per cluster: a [`CameraFxInUse::palette`] index (`None` = −1: the
    /// scenario's `camera effects` applies).
    pub camera_fx: Vec<Option<u16>>,
    /// The active BSP's rebuilt cluster cubemap lists.
    pub cubemaps: Arc<ReachClusterCubemaps>,
    /// The vMF lightmap's bindings: constants, textures, sun, per-instance
    /// entries.
    pub lighting: Halo4BspLighting,
    /// The `stli` Dynamic lights.
    pub lights: Vec<Halo4DynamicLight>,
    pub entry: Halo4BspEntry,
}

/// A `structure_meta` light cone at its flag (`LightConeInstance::SubmitAll`
/// M `0x1403AE540`; 2-h4 §8.6).
#[derive(Debug, Clone, PartialEq)]
pub struct Halo4LightCone {
    pub bsp: BspIndex,
    pub position: [f32; 3],
    /// The flag's facing (yaw, pitch, roll), radians.
    pub facing: [f32; 3],
    pub light_cone: Option<TagReference>,
    pub color: [f32; 4],
    pub length: f32,
    pub width: f32,
    pub intensity: f32,
    pub intensity_curve: Option<TagReference>,
}

/// An attached lens flare or effect at its flag (2-h4 §8.6, §10).
#[derive(Debug, Clone, PartialEq)]
pub struct Halo4AttachedAtFlag {
    pub bsp: BspIndex,
    pub position: [f32; 3],
    pub facing: [f32; 3],
    pub tag: TagReference,
}

/// What drawing a Halo 4 level needs beyond the [`Level`], owned and `Send`.
#[derive(Debug, Clone)]
pub struct Halo4LevelAssembly {
    pub bsps: Vec<Halo4BspAssembly>,
    pub atmosphere: Halo4Atmosphere,
    /// Halo 3's shapes; [`halo4_bloom_override_applies`] decides the palette's
    /// bloom override.
    pub camera_fx: CameraFxInUse,
    /// Per active BSP with one: its `stli`.
    pub lighting_info: Vec<(BspIndex, Halo4LightingInfo)>,
    /// Per scenario BSP: the authored probe and the vehicle one.
    pub authored_probes: Vec<(Option<Halo4AuthoredProbe>, Option<Halo4AuthoredProbe>)>,
    /// Per [`Level::objects`] index.
    pub object_lights: Vec<Halo4ObjectLight>,
    /// Per [`Self::effects`] entry: the lightprobe sample of the effect the
    /// flag spawns ([`halo4_effect_sample`]); `None` where nothing lit it or
    /// object lighting was not run.
    pub effect_samples: Vec<Option<Halo4Sample>>,
    pub decorators: Halo4Decorators,
    pub light_cones: Vec<Halo4LightCone>,
    pub lens_flares: Vec<Halo4AttachedAtFlag>,
    pub effects: Vec<Halo4AttachedAtFlag>,
    pub warnings: Vec<String>,
    /// `(step, milliseconds)`.
    pub steps: Vec<(&'static str, f64)>,
}

/// Which builders run.
#[derive(Debug, Clone, Copy)]
pub struct Halo4AssemblyOptions {
    pub object_lighting: bool,
    pub decorators: bool,
    /// Light the decorators through the sampler (else the no-lightmap rule).
    pub light_decorators: bool,
}

impl Default for Halo4AssemblyOptions {
    fn default() -> Self {
        Halo4AssemblyOptions { object_lighting: true, decorators: true, light_decorators: true }
    }
}

const _: fn() = || {
    fn send<T: Send>() {}
    send::<Halo4LevelAssembly>();
};

/// Whether a palette entry's `inherent bloom` and `bloom intensity` replace
/// the targets: Halo 4 reads flag bit 3 for both (`c_camera_fx_values::update`
/// M `0x140875C40`, 1-h4 §7.1), as Reach does.
pub fn halo4_bloom_override_applies(e: &CameraFxPaletteEntry) -> bool {
    e.override_inherent_bloom
}

impl Halo4LevelAssembly {
    pub fn bsp(&self, index: BspIndex) -> Option<&Halo4BspAssembly> {
        self.bsps.iter().find(|b| b.index == index)
    }

    /// The camera effects sources of a view in `cluster` (the cinematic,
    /// script and rain sources above the cluster do not apply to a still
    /// view; 1-h4 §7.1).
    pub fn camera_fx_chain(&self, cluster: Option<ClusterReference>) -> CameraFxChain<'_> {
        let tag = |i: Option<usize>| i.and_then(|i| self.camera_fx.tags.get(i)).map(|t| &t.settings);
        let palette_entry = cluster
            .and_then(|c| self.bsp(c.bsp)?.camera_fx.get(usize::from(c.cluster)).copied().flatten())
            .and_then(|i| self.camera_fx.palette.get(usize::from(i)));
        CameraFxChain { palette_entry, cluster: tag(palette_entry.and_then(|e| e.settings)), scenario: tag(self.camera_fx.scenario), default: tag(self.camera_fx.default) }
    }

    /// The camera cluster's atmosphere index, for [`Halo4Atmosphere::sample`].
    pub fn cluster_atmosphere(&self, cluster: ClusterReference) -> Option<u16> {
        self.bsp(cluster.bsp)?.atmosphere.get(usize::from(cluster.cluster)).copied().flatten()
    }

    /// The baked sun of a BSP (direction, intensity), for fog lights and
    /// light shafts.
    pub fn sun(&self, bsp: BspIndex) -> Option<([f32; 3], [f32; 3])> {
        self.bsp(bsp)?.lighting.sun
    }
}

/// The root scenario then each merged child, in merge (pre-) order.
pub fn scenario_layers(p: &BackendTags, level: &Level, warnings: &mut Vec<String>) -> Vec<std::sync::Arc<TagFile>> {
    let mut paths = vec![level.scenario.path.clone()];
    paths.extend(level.scenario.merges.sources.iter().filter(|s| s.group == "scenario").map(|s| s.path.clone()));
    let mut out = Vec::new();
    for path in paths {
        match p.read_tag_shared("scenario", &path) {
            Ok(t) => out.push(t),
            Err(e) => warnings.push(format!("scenario {path}: {e}")),
        }
    }
    out
}

fn read_bsp_entries(root: TagStruct<'_>) -> Vec<Halo4BspEntry> {
    let Some(b) = root.field("structure bsps").and_then(|f| f.as_block()) else { return Vec::new() };
    b.iter()
        .map(|e| {
            let flags: Vec<String> = e.read_flag_names("flags").unwrap_or_default().into_iter().map(|(_, n)| n.to_ascii_lowercase()).collect();
            let has = |n: &str| flags.iter().any(|f| f.starts_with(n));
            Halo4BspEntry {
                authored_light_probe: tag_ref_field(&e, "authored light probe"),
                vehicle_authored_light_probe: tag_ref_field(&e, "vehicle authored light probe"),
                decorator_sunlight_minimum: e.read_real("decorator sunlight minimum").unwrap_or(0.0),
                do_not_desaturate_decorators: has("do not desaturate decorators"),
                make_all_shadows_blob: has("make all shadows blob"),
                static_shadow_sharpening: e.field("floating shadow settings").and_then(|f| f.as_struct()).and_then(|s| s.read_real("static shadow sharpening")).unwrap_or(0.0),
                cubemap: tag_ref_field(&e, "bsp specific cubemap"),
            }
        })
        .collect()
}

/// [`halo4_level_assembly_with`] with every builder on.
pub fn halo4_level_assembly(level: &Level, p: &BackendTags) -> Halo4LevelAssembly {
    halo4_level_assembly_with(level, p, &Halo4AssemblyOptions::default())
}

/// Run the Halo 4 builders over `level`, each tag read once and dropped.
pub fn halo4_level_assembly_with(level: &Level, p: &BackendTags, options: &Halo4AssemblyOptions) -> Halo4LevelAssembly {
    let game = level.scenario.game;
    let mut out = Halo4LevelAssembly {
        bsps: Vec::new(),
        atmosphere: Halo4Atmosphere::default(),
        camera_fx: CameraFxInUse::default(),
        lighting_info: Vec::new(),
        authored_probes: Vec::new(),
        object_lights: Vec::new(),
        effect_samples: Vec::new(),
        decorators: Halo4Decorators::default(),
        light_cones: Vec::new(),
        lens_flares: Vec::new(),
        effects: Vec::new(),
        warnings: Vec::new(),
        steps: Vec::new(),
    };
    // Halo 2 Anniversary multiplayer is Halo 4's engine: its level assembly
    // (prefab merge, child merge, lightmaps, camera fx) is Halo 4's, instruction
    // for instruction (`docs/scenario-preview-research/3-h2a-delta.md` §3).
    if !matches!(game, GameId::Halo4 | GameId::Halo2Amp) {
        out.warnings.push(format!("{game:?} is not a Halo 4 level: nothing assembled"));
        return out;
    }
    let mut clock = Instant::now();
    let mut step = |out: &mut Halo4LevelAssembly, name: &'static str| {
        out.steps.push((name, clock.elapsed().as_secs_f64() * 1000.0));
        clock = Instant::now();
    };

    // 1. The scenario tree and its BSP entries.
    let layers = scenario_layers(p, level, &mut out.warnings);
    let entries = layers.first().map(|t| read_bsp_entries(t.root())).unwrap_or_default();
    let mut aulp: HashMap<String, Option<Halo4AuthoredProbe>> = HashMap::new();
    let mut read_aulp = |p: &BackendTags, r: &Option<TagReference>, warnings: &mut Vec<String>| -> Option<Halo4AuthoredProbe> {
        let r = r.as_ref()?;
        *aulp.entry(r.path.to_ascii_lowercase()).or_insert_with(|| match p.read_reference_shared(r) {
            Ok(t) => Some(halo4_authored_probe_read(t.root())),
            Err(e) => {
                warnings.push(format!("authored light probe {}: {e}", r.path));
                None
            }
        })
    };
    for e in &entries {
        let plain = read_aulp(p, &e.authored_light_probe, &mut out.warnings);
        let vehicle = read_aulp(p, &e.vehicle_authored_light_probe, &mut out.warnings);
        out.authored_probes.push((plain, vehicle));
    }
    let lighting_entries: Vec<Halo4BspEntryLighting> = entries
        .iter()
        .zip(&out.authored_probes)
        .map(|(e, (plain, _))| Halo4BspEntryLighting { authored_minimum_direct: plain.map(|a| a.minimum_direct), static_shadow_sharpening: e.static_shadow_sharpening })
        .collect();
    if out.authored_probes.iter().any(|(a, b)| a.is_some_and(|x| x.camera_space) || b.is_some_and(|x| x.camera_space)) {
        out.warnings.push("authored light probe: `Is Camera-space` probes are blended unrotated (a still view has no camera at assembly)".into());
    }
    step(&mut out, "scenario entries and authored probes");

    // 2. The sampler (lightmap bindings, textures, stli), then per BSP
    // including the cubemap lists rebuilt at BSP connect.
    let mut sampling = halo4_sampling_load(p, level, &lighting_entries);
    out.warnings.extend_from_slice(&sampling.warnings);
    out.lighting_info.clone_from(&sampling.lighting_info);
    let cubemaps = cubemap_sources(&level.scenario.cubemaps);
    for b in &level.bsps {
        let entry = entries.get(usize::from(b.index)).cloned().unwrap_or_default();
        let bitmap = level.scenario.bsps.get(usize::from(b.index)).and_then(|r| r.cubemap_bitmaps.as_ref());
        let lists = build_bsp_cubemaps(p, level, b, &cubemaps, bitmap, &mut out.warnings);
        let assembled = bsp_assembly(level, b, &sampling, entry, Arc::new(lists));
        out.bsps.push(assembled);
    }
    let stale = out.bsps.iter().filter(|b| b.palettes.stale).count();
    if stale > 0 {
        out.warnings.push(format!("{stale} BSPs' scenario cluster data is stale: clusters take the nearest centroid's values (M 0x14015A540)"));
    }
    step(&mut out, "palettes, lightmap bindings and lights");

    // 3. Atmosphere and camera effects.
    out.atmosphere = halo4_atmosphere_load(p, &layers, &mut out.warnings);
    out.camera_fx = read_camera_fx(p, &layers, game, &mut out.warnings);
    let (atm_len, fx_len) = (out.atmosphere.palette.len(), out.camera_fx.palette.len());
    for b in &mut out.bsps {
        b.atmosphere = b.palettes.clusters.iter().map(|c| c.atmosphere.map(u16::from).filter(|&i| usize::from(i) < atm_len)).collect();
        b.camera_fx = b.palettes.clusters.iter().map(|c| c.camera_fx.map(u16::from).filter(|&i| usize::from(i) < fx_len)).collect();
    }
    if out.atmosphere.palette.len() != level.scenario.atmosphere_palette.len() {
        out.warnings.push(format!("atmosphere palette: {} entries read, the scenario model holds {}", out.atmosphere.palette.len(), level.scenario.atmosphere_palette.len()));
    }
    if out.camera_fx.palette.len() != level.scenario.camera_fx_palette.len() {
        out.warnings.push(format!("camera fx palette: {} entries read over the scenario tree, the scenario model holds {}", out.camera_fx.palette.len(), level.scenario.camera_fx_palette.len()));
    }
    out.warnings.push("camera fx: the shared postprocess is tool's (Halo 3); Halo 4's brightness-to-stops fix-up (1-h4 §7.1) is assumed equal".into());
    step(&mut out, "atmosphere and camera fx");

    // 4. structure_meta cones, flares, effects at their flags.
    if let Some(smet) = &level.scenario.structure_meta {
        let flag = |i: u32| level.scenario.cutscene_flags.get(i as usize).map(|f| ([f.position.x, f.position.y, f.position.z], [f.facing.yaw, f.facing.pitch, f.facing.roll]));
        for c in smet.light_cones.iter().filter(|c| level.active.contains(c.bsp)) {
            let Some((position, facing)) = flag(c.flag) else { continue };
            out.light_cones.push(Halo4LightCone {
                bsp: c.bsp,
                position,
                facing,
                light_cone: c.light_cone.clone(),
                color: [c.color.alpha, c.color.red, c.color.green, c.color.blue],
                length: c.length,
                width: c.width,
                intensity: c.intensity,
                intensity_curve: c.intensity_curve.clone(),
            });
        }
        for (list, dest) in [(&smet.attached_lens_flares, &mut out.lens_flares), (&smet.attached_effects, &mut out.effects)] {
            for m in list.iter().filter(|m| level.active.contains(m.bsp)) {
                let Some((position, facing)) = flag(m.flag) else { continue };
                dest.push(Halo4AttachedAtFlag { bsp: m.bsp, position, facing, tag: m.tag.clone() });
            }
        }
    }
    step(&mut out, "structure_meta cones and flares");

    // 5. Objects and decorators.
    if !(options.object_lighting || options.decorators) {
        return out;
    }
    let mappings = level_sampling_load(p, level, SamplingOptions { albedo: false });
    out.warnings.extend_from_slice(&mappings.warnings);
    step(&mut out, "surface mappings");

    if options.object_lighting {
        let inputs = halo4_object_lighting_inputs_load(p, level);
        out.warnings.extend_from_slice(&inputs.warnings);
        let ctx = Halo4ObjectLightingContext::new(level, &mappings, &sampling, &inputs, out.authored_probes.clone());
        let sky_names: Vec<u16> = level.scenario.skies.iter().filter_map(|s| s.name).collect();
        out.object_lights = level
            .objects
            .iter()
            .map(|o| {
                let sky = level.scenario.placements.get(o.placement as usize).and_then(|pl| pl.name).is_some_and(|n| sky_names.contains(&n));
                halo4_object_lighting(&ctx, o, sky)
            })
            .collect();
        out.warnings.push(
            "object lighting: the multiplayer no-sample bit, the reserved airprobe name 506, the scenario airprobes fallback and bipeds' accurate-sun field are not ported; SH packing into ps_model_sh_lighting is the renderer's"
                .into(),
        );
        step(&mut out, "object lighting");
        let probes = halo4_air_probes(level);
        out.effect_samples = out
            .effects
            .iter()
            .map(|flag| {
                let airprobes_only = p.read_reference_shared(&flag.tag).ok().is_some_and(|t| effect_flag(&t.root(), "lightprobe only sample airprobes"));
                let at = RealPoint3d { x: flag.position[0], y: flag.position[1], z: flag.position[2] };
                halo4_effect_sample(level, &mappings, &sampling, &probes, at, airprobes_only)
            })
            .collect();
        step(&mut out, "flagged effect lightprobes");
    }

    if options.decorators {
        if options.light_decorators {
            // The materials' albedo, which `light_placement` weighs.
            let albedo = halo4_albedo_load(p, level);
            out.warnings.extend(albedo.warnings.iter().map(|w| format!("decorator albedo: {w}")));
            sampling.albedo = Some(albedo);
        }
        let inputs = halo4_decorator_inputs_load(p, &layers);
        out.warnings.extend_from_slice(&inputs.warnings);
        let decorator_entries: Vec<Halo4DecoratorBspEntry> =
            entries.iter().map(|e| Halo4DecoratorBspEntry { sunlight_minimum: e.decorator_sunlight_minimum, do_not_desaturate: e.do_not_desaturate_decorators }).collect();
        let lighting = Halo4DecoratorLighting { mappings: &mappings, sampling: &sampling, entries: &decorator_entries };
        out.decorators = halo4_decorator_bake(level, &inputs, options.light_decorators.then_some(&lighting));
        out.warnings.extend_from_slice(&out.decorators.warnings);
        step(&mut out, "decorators");
    }
    out
}

/// Whether the effect's `flags` hold `name` (compared up to the option's
/// `#` note).
fn effect_flag(root: &TagStruct<'_>, name: &str) -> bool {
    let want = fold(name);
    root.read_flag_names("flags").unwrap_or_default().iter().any(|(_, n)| fold(n.split('#').next().unwrap_or(n)) == want)
}

/// Distance `effect_lightprobe_update_from_effect` raises an unattached
/// effect's first location before sampling (`point_from_line3d(p, up, 0.2)`).
pub const EFFECT_SAMPLE_RAISE: f32 = 0.2;

/// `c_geometry_sampler::sample_surface_or_air_probe`'s air-probe radius and
/// the `lightprobe only sample airprobes` radius of
/// `effect_lightprobe_update_from_effect` (X `0x82A65A48`).
pub const EFFECT_AIR_PROBE_RADIUS: f32 = 60.0;

/// The lightprobe sample of an unattached effect whose first location is
/// `at` (a `structure_meta` flag's effect: no object, no creation vector), as
/// `effect_lightprobe_update_from_effect` (X `0x82A65A48`) takes it: the
/// location raised [`EFFECT_SAMPLE_RAISE`] along up, then with `lightprobe
/// only sample airprobes` (effect flag 11) `c_geometry_sampler::
/// sample_air_probes(p, 60)`, else `sample_surface_or_air_probe(p,
/// global_down)` (X `0x82B0E6B0`, read in disassembly: `sample` along the
/// unit down vector, and on any outcome but success `sample_air_probes(p,
/// 60)`). An air-probe miss after a sample that hit keeps the hit `[inferred:
/// sample_air_probes' writes on a miss are not read]`.
pub fn halo4_effect_sample(
    level: &Level,
    mappings: &crate::geometry::geometry_sampling::LevelSampling,
    sampling: &Halo4Sampling,
    probes: &[Halo4AirProbe],
    at: RealPoint3d,
    airprobes_only: bool,
) -> Option<Halo4Sample> {
    let p = RealPoint3d { x: at.x, y: at.y, z: at.z + EFFECT_SAMPLE_RAISE };
    let air = || halo4_blend_air_probes(probes, p, EFFECT_AIR_PROBE_RADIUS, sampling).0;
    if airprobes_only {
        return air();
    }
    let (outcome, surface) = halo4_sample(level, mappings, sampling, p, RealVector3d { i: 0.0, j: 0.0, k: -1.0 });
    if outcome == Halo4SampleOutcome::Success && surface.is_some() {
        return surface;
    }
    air().or(surface)
}

fn bsp_assembly(level: &Level, b: &LoadedBsp, sampling: &Halo4Sampling, entry: Halo4BspEntry, cubemaps: Arc<ReachClusterCubemaps>) -> Halo4BspAssembly {
    let palettes = cluster_palettes(&level.scenario, &b.structure);
    let n = b.structure.clusters.len();
    Halo4BspAssembly {
        index: b.index,
        palettes,
        atmosphere: vec![None; n],
        camera_fx: vec![None; n],
        cubemaps,
        lighting: sampling.bsp(b.index).map(|s| s.lighting.clone()).unwrap_or_default(),
        lights: sampling.info(b.index).map(|i| halo4_dynamic_lights(b.index, i)).unwrap_or_default(),
        entry,
    }
}

/// A camera fx palette entry as read, before its tag is.
struct RawCameraFxEntry {
    entry: CameraFxPaletteEntry,
    tag: Option<TagReference>,
}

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
            // Halo 4's own postprocess (H2AMP's is the same): a `fixed2!`
            // tag's brightness is stored shifted, not raw.
            let done = halo4_camera_fx_settings_postprocess(&mut settings);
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

/// The palette appended over the scenario tree, the root's `camera
/// effects` (the first layer that sets one) and the globals' default, each
/// tag read once.
fn read_camera_fx(p: &BackendTags, layers: &[std::sync::Arc<TagFile>], game: GameId, warnings: &mut Vec<String>) -> CameraFxInUse {
    let mut palette = Vec::new();
    let mut scenario_ref = None;
    for t in layers {
        palette.extend(read_camera_fx_palette(t.root()));
        if scenario_ref.is_none() {
            scenario_ref = tag_ref_field(&t.root(), "camera effects");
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

/// What Halo 4's object lighting reads (step 5 of [`halo4_level_assembly_with`]), kept so one
/// moved object can be sampled again (Baboon P3-F2); loaded as the assembly loads it.
pub struct Halo4ObjectLightingSampler {
    mappings: crate::geometry::geometry_sampling::LevelSampling,
    sampling: Halo4Sampling,
    inputs: crate::render::render_objects_static_lighting_halo4::Halo4ObjectLightingInputs,
    authored: Vec<(Option<Halo4AuthoredProbe>, Option<Halo4AuthoredProbe>)>,
    pub warnings: Vec<String>,
}

impl Halo4ObjectLightingSampler {
    pub fn load(level: &Level, p: &BackendTags) -> Self {
        let mut warnings = Vec::new();
        let layers = scenario_layers(p, level, &mut warnings);
        let entries = layers.first().map(|t| read_bsp_entries(t.root())).unwrap_or_default();
        drop(layers);
        let read = |p: &BackendTags, r: &Option<TagReference>, warnings: &mut Vec<String>| -> Option<Halo4AuthoredProbe> {
            let r = r.as_ref()?;
            match p.read_reference_shared(r) {
                Ok(t) => Some(halo4_authored_probe_read(t.root())),
                Err(e) => {
                    warnings.push(format!("authored light probe {}: {e}", r.path));
                    None
                }
            }
        };
        let authored: Vec<(Option<Halo4AuthoredProbe>, Option<Halo4AuthoredProbe>)> = entries
            .iter()
            .map(|e| (read(p, &e.authored_light_probe, &mut warnings), read(p, &e.vehicle_authored_light_probe, &mut warnings)))
            .collect();
        let lighting_entries: Vec<Halo4BspEntryLighting> = entries
            .iter()
            .zip(&authored)
            .map(|(e, (plain, _))| Halo4BspEntryLighting { authored_minimum_direct: plain.map(|a| a.minimum_direct), static_shadow_sharpening: e.static_shadow_sharpening })
            .collect();
        let sampling = halo4_sampling_load(p, level, &lighting_entries);
        let mappings = level_sampling_load(p, level, SamplingOptions { albedo: false });
        let inputs = halo4_object_lighting_inputs_load(p, level);
        warnings.extend_from_slice(&sampling.warnings);
        warnings.extend_from_slice(&mappings.warnings);
        warnings.extend_from_slice(&inputs.warnings);
        Self { mappings, sampling, inputs, authored, warnings }
    }

    /// Created object `created`'s light, as the assembly's `object_lights` holds it.
    pub fn sample(&self, level: &Level, created: u32) -> Option<Halo4ObjectLight> {
        let object = level.objects.get(created as usize)?;
        let ctx = Halo4ObjectLightingContext::new(level, &self.mappings, &self.sampling, &self.inputs, self.authored.clone());
        let sky = level.scenario.placements.get(object.placement as usize).and_then(|pl| pl.name).is_some_and(|n| level.scenario.skies.iter().any(|s| s.name == Some(n)));
        Some(halo4_object_lighting(&ctx, object, sky))
    }
}

// ---------------------------------------------------------------------------
// A light cone's draw values (`LightConeInstance::RenderCallback`, M
// `0x1403AE0F0`; the host's light cone layer draws them)

/// What a cone's `licn` gives its draw (`light_cone_struct_definition`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LightConeFades {
    /// `angle fade range`, `angle fade cutoff`, degrees.
    pub angle_range: f32,
    pub angle_cutoff: f32,
    /// `far fade range`, `far fade cutoff`, world units.
    pub far_range: f32,
    pub far_cutoff: f32,
}

impl LightConeFades {
    /// A `licn`'s fades (`light_cone_struct_definition`).
    pub fn read(root: &TagStruct<'_>) -> Self {
        let real = |name: &str| root.read_real(name).unwrap_or(0.0);
        Self { angle_range: real("angle fade range"), angle_cutoff: real("angle fade cutoff"), far_range: real("far fade range"), far_cutoff: real("far fade cutoff") }
    }
}

/// The forward of a flag's facing (yaw, pitch, roll), as
/// `RenderCallback`'s call (M `0x1400A8660`) builds it [the body is not
/// read: the engine's yaw–pitch convention].
pub fn cone_forward(facing: [f32; 3]) -> [f32; 3] {
    let [yaw, pitch, _] = facing;
    [yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin()]
}

/// `I` for a camera `distance` from the flag (module doc), `curve` the
/// intensity curve's value (1 without one); at or under 1e-4 the cone draws
/// nothing.
pub fn cone_intensity(intensity: f32, curve: f32, fades: &LightConeFades, distance: f32) -> f32 {
    let mut i = (if intensity <= 1e-4 { 1.0 } else { intensity }) * curve;
    if fades.far_cutoff > 1e-4 {
        i *= ((fades.far_cutoff - distance) / fades.far_range).clamp(0.0, 1.0);
    }
    i
}

/// The five vectors at id 0x790000 for `cone` seen from `eye`; `None` when
/// it draws nothing.
pub fn cone_constants(cone: &Halo4LightCone, curve: f32, fades: &LightConeFades, eye: [f32; 3]) -> Option<[[f32; 4]; 5]> {
    let [x, y, z] = cone.position;
    let distance = ((eye[0] - x).powi(2) + (eye[1] - y).powi(2) + (eye[2] - z).powi(2)).sqrt();
    let i = cone_intensity(cone.intensity, curve, fades, distance);
    if i <= 1e-4 {
        return None;
    }
    let [a, r, g, b] = cone.color;
    let f = cone_forward(cone.facing);
    let radians = std::f32::consts::PI / 180.0;
    Some([
        [x, y, z, 0.0],
        [f[0], f[1], f[2], 0.0],
        [i * r, i * g, i * b, a],
        [cone.width, cone.length, 0.0, 0.0],
        [fades.angle_range * radians, fades.angle_cutoff * radians, 0.0, 0.0],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halo4_reads_the_bloom_override_bit() {
        let e = CameraFxPaletteEntry { override_inherent_bloom: true, ..CameraFxPaletteEntry::default() };
        assert!(halo4_bloom_override_applies(&e));
        // Halo 3's helper answers for Halo 3 only.
        assert!(!e.bloom_override_applies(GameId::Halo4));
        assert!(!halo4_bloom_override_applies(&CameraFxPaletteEntry::default()));
    }

    fn cone(intensity: f32) -> Halo4LightCone {
        Halo4LightCone {
            bsp: 0,
            position: [10.0, 0.0, 0.0],
            facing: [0.0, 0.0, 0.0],
            light_cone: None,
            color: [0.5, 1.0, 0.5, 0.25],
            length: 4.0,
            width: 2.0,
            intensity,
            intensity_curve: None,
        }
    }

    /// The constants as `RenderCallback` lays them: position, forward,
    /// colour × I with alpha unscaled, (width, length), the angles in
    /// radians; a zero intensity reads as 1 (the control: 0.5 halves it).
    #[test]
    fn constants_follow_the_render_callback() {
        let fades = LightConeFades { angle_range: 90.0, angle_cutoff: 45.0, ..LightConeFades::default() };
        let c = cone_constants(&cone(0.0), 1.0, &fades, [0.0; 3]).unwrap();
        assert_eq!(c[0], [10.0, 0.0, 0.0, 0.0]);
        assert_eq!(c[1], [1.0, 0.0, 0.0, 0.0], "yaw 0, pitch 0 looks down x");
        assert_eq!(c[2], [1.0, 0.5, 0.25, 0.5], "a ≤ 1e-4 intensity is 1; alpha unscaled");
        assert_eq!(c[3], [2.0, 4.0, 0.0, 0.0], "size = (width, length)");
        assert!((c[4][0] - std::f32::consts::FRAC_PI_2).abs() < 1e-6 && (c[4][1] - std::f32::consts::FRAC_PI_4).abs() < 1e-6);
        let half = cone_constants(&cone(0.5), 1.0, &fades, [0.0; 3]).unwrap();
        assert_eq!(half[2][0], 0.5);
        let up = cone_forward([0.0, std::f32::consts::FRAC_PI_2, 0.0]);
        assert!(up[2] > 0.999, "pitch up looks up");
        let turned = cone_forward([std::f32::consts::FRAC_PI_2, 0.0, 0.0]);
        assert!(turned[0].abs() < 1e-6 && (turned[1] - 1.0).abs() < 1e-6, "yaw 90° faces +y: {turned:?}");
    }

    /// The far fade: whole inside `cutoff − range`, none past the cutoff
    /// (the cone draws nothing), off when the cutoff is 0 (the control).
    #[test]
    fn the_far_fade_cuts_distant_cones() {
        let fades = LightConeFades { far_range: 10.0, far_cutoff: 50.0, ..LightConeFades::default() };
        assert_eq!(cone_intensity(2.0, 1.0, &fades, 30.0), 2.0);
        assert_eq!(cone_intensity(2.0, 1.0, &fades, 45.0), 1.0);
        assert_eq!(cone_intensity(2.0, 0.25, &fades, 30.0), 0.5, "the curve scales it");
        assert_eq!(cone_intensity(0.0, 0.25, &fades, 30.0), 0.25, "a ≤ 1e-4 intensity is 1 before the curve");
        assert!(cone_constants(&cone(2.0), 0.0, &fades, [10.0, 0.0, 0.0]).is_none(), "a curve at 0 draws nothing");
        assert!(cone_constants(&cone(2.0), 1.0, &fades, [70.0, 0.0, 0.0]).is_none(), "60 wu away: past the cutoff");
        assert_eq!(cone_intensity(2.0, 1.0, &LightConeFades::default(), 1e6), 2.0);
    }
}
