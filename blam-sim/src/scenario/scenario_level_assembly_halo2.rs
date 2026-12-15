//! A loaded Halo 2 level assembled for drawing: what the game builds when a
//! BSP becomes active, rebuilt from the loose tags, plus each object's light.
//! Package H2-E; Halo 3's assembly ([`super::scenario_level_assembly`]) is the
//! model.
//!
//! [`halo2_level_assembly`] runs, in order:
//!
//! 1. per active BSP, its sbsp read once more for what E-B's model does not
//!    carry: the drawable parts with their shaders' render layers, lightmap
//!    mode and image (the lightmap tag's geometry is already swapped in by
//!    E-B, `scenario_structure_bsp_merge_lightmap_geometry` M `0x410320`),
//!    the transparent planes, the fog data (cluster fog and sky indices,
//!    portals, fog planes), the drawn water definition, the render-surface
//!    lookup the object light sample walks, and the environment objects;
//! 2. the environment-object sync (`scenario_structure_objects_sync` /
//!    `_create`, run on a copy of the scenario model: [`Level::objects`] is
//!    E-A's and created before this runs);
//! 3. the scenario side: the atmospheric fog palette (the cluster data
//!    resource's when it owns it), the planar fog palette, the skies, `always
//!    draw sky`, the decorators (the decorators resource's when named);
//! 4. each object's light through the level's `chocolate_mountain`, then the
//!    runtime decals.
//!
//! What a view computes per frame (the fog gather, the sky, the decorator
//! cells near the camera, the water constants, the layer lists) is in the
//! modules this assembly feeds: [`Halo2FogLevel::render_fog`],
//! [`Halo2Decorators::visible_cells`], [`Halo2Water::view`], [`layer_list`],
//! [`transparent_order`].
//!
//! [`layer_list`]: crate::render::render_primitive_halo2::layer_list
//! [`transparent_order`]: crate::render::render_primitive_halo2::transparent_order

use std::time::Instant;

use blam_tags::game::GameId;

use crate::decorators::decorators_halo2::Halo2Decorators;
use crate::render::render_objects_static_lighting_halo2::{
    ChocolateMountain, Halo2ObjectLight, Halo2Sampling, chocolate_mountain_load, halo2_object_definitions_load, halo2_object_light, halo2_sampling_load, lightmaps_available,
    shader_diffuse_map,
};
use crate::render::render_primitive_halo2::{Halo2ShaderCache, Halo2ShaderInfo, SectionPartDraw, read_transparent_planes, section_part_draws};
use crate::render::render_water_halo2::Halo2Water;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_fog_halo2::{ClusterFogData, Halo2FogBsp, Halo2FogLevel, Halo2Sky, PlanarFog, read_cluster_fog_data, read_fog_palette};
use crate::scenario::scenario_structure_objects_halo2::{EnvironmentSync, read_environment_objects_halo2, scenario_structure_objects_sync_halo2};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_runtime_decals_halo2::{Halo2DecalMesh, halo2_decal_definitions_load, halo2_runtime_decals};
use crate::structures::structures::tag_ref_field;
use crate::tag_files::TagProvider;

const CLUSTER_DATA_RESOURCE: &str = "scenario_cluster_data_resource";
const DECORATORS_RESOURCE: &str = "scenario_decorators_resource";

/// What drawing a Halo 2 level needs beyond the [`Level`], owned and `Send`.
#[derive(Debug, Clone)]
pub struct Halo2LevelAssembly {
    /// Per active BSP, in [`Level::bsps`] order.
    pub bsps: Vec<Halo2BspAssembly>,
    /// Every shader the structure draws, indexed by [`SectionPartDraw::shader`].
    pub shaders: Vec<Halo2ShaderInfo>,
    /// The fog palettes, skies and per-BSP fog data.
    pub fog: Halo2FogLevel,
    pub global_lighting: Option<ChocolateMountain>,
    /// Per [`Level::objects`] index.
    pub object_lights: Vec<Halo2ObjectLight>,
    pub decorators: Option<Halo2Decorators>,
    /// Every runtime decal's mesh; [`Halo2BspAssembly::decals`] groups them
    /// by cluster.
    pub decals: Vec<Halo2DecalMesh>,
    /// Per active BSP: what the environment-object sync did on a copy of
    /// the scenario model.
    pub environment: Vec<EnvironmentSync>,
    pub warnings: Vec<String>,
    /// `(step, milliseconds)`, in order.
    pub steps: Vec<(&'static str, f64)>,
}

/// One active BSP's drawing data.
#[derive(Debug, Clone)]
pub struct Halo2BspAssembly {
    pub index: BspIndex,
    /// `render_lightmaps_available` for this BSP.
    pub lightmaps_available: bool,
    /// Every drawable cluster and instance part.
    pub draws: Vec<SectionPartDraw>,
    /// The drawn water definition, if any.
    pub water: Option<Halo2Water>,
    /// Per cluster: indices into [`Halo2LevelAssembly::decals`] (a cluster
    /// entering the PVS creates its runtime decals,
    /// `structure_runtime_decals_update_for_pvs` M `0x5F8E20`).
    pub decals: Vec<Vec<u32>>,
    /// Environment objects in the sbsp.
    pub environment_objects: usize,
}

/// Which builders [`halo2_level_assembly_with`] runs.
#[derive(Debug, Clone, Copy)]
pub struct Halo2AssemblyOptions {
    pub object_lighting: bool,
    /// Sample the shaders' diffuse maps for the object light (else 0.5 grey,
    /// the game's value when a map is unavailable).
    pub diffuse: bool,
    pub decals: bool,
    pub decorators: bool,
}

impl Default for Halo2AssemblyOptions {
    fn default() -> Self {
        Halo2AssemblyOptions { object_lighting: true, diffuse: true, decals: true, decorators: true }
    }
}

const _: fn() = || {
    fn send<T: Send>() {}
    send::<Halo2LevelAssembly>();
};

impl Halo2LevelAssembly {
    pub fn bsp(&self, index: BspIndex) -> Option<&Halo2BspAssembly> {
        self.bsps.iter().find(|b| b.index == index)
    }
}

/// [`halo2_level_assembly_with`] with every builder on.
pub fn halo2_level_assembly(level: &Level, p: &mut dyn TagProvider) -> Halo2LevelAssembly {
    halo2_level_assembly_with(level, p, &Halo2AssemblyOptions::default())
}

/// Run the Halo 2 builders over `level` (module doc).
pub fn halo2_level_assembly_with(level: &Level, p: &mut dyn TagProvider, options: &Halo2AssemblyOptions) -> Halo2LevelAssembly {
    let mut out = Halo2LevelAssembly {
        bsps: Vec::new(),
        shaders: Vec::new(),
        fog: Halo2FogLevel::default(),
        global_lighting: None,
        object_lights: Vec::new(),
        decorators: None,
        decals: Vec::new(),
        environment: Vec::new(),
        warnings: Vec::new(),
        steps: Vec::new(),
    };
    if level.scenario.game != GameId::Halo2 {
        out.warnings.push(format!("{:?} is not a Halo 2 level: nothing assembled", level.scenario.game));
        return out;
    }
    let mut clock = Instant::now();
    let mut step = |out: &mut Halo2LevelAssembly, name: &'static str| {
        out.steps.push((name, clock.elapsed().as_secs_f64() * 1000.0));
        clock = Instant::now();
    };

    // 1. Per BSP, from its sbsp.
    let mut shaders = Halo2ShaderCache::default();
    let mut sampling = Halo2Sampling::default();
    let mut model = level.scenario.clone();
    for b in &level.bsps {
        let Some(r) = level.scenario.bsps.get(usize::from(b.index)).and_then(|x| x.structure.clone()) else { continue };
        let tag = match p.read_tag_shared(&r.group, &r.path) {
            Ok(t) => t,
            Err(e) => {
                out.warnings.push(format!("bsp {} {}: {e}", b.index, r.path));
                continue;
            }
        };
        let root = tag.root();
        let planes = level.collision.bsp(b.index).map(|c| c.structure.planes.as_slice()).unwrap_or(&[]);
        let scenario_bsp = level.scenario.bsps.get(usize::from(b.index));
        let default_sky = scenario_bsp.filter(|x| x.default_sky_enabled).and_then(|x| x.default_sky);
        out.fog.bsps.push(Halo2FogBsp::read(b.index, &root, planes, default_sky));
        let transparent_planes = read_transparent_planes(&root);
        let draws = section_part_draws(p, b, &mut shaders, &transparent_planes);
        let water = Halo2Water::read(&root);
        if water.as_ref().is_some_and(|w| !w.has_section) {
            out.warnings.push(format!("bsp {}: water definition 0 has no section in the loose tag (the game builds it around the camera)", b.index));
        }
        let environment = read_environment_objects_halo2(&root);
        out.environment.push(scenario_structure_objects_sync_halo2(&mut model, b.index, &environment));
        let one = halo2_sampling_load(p, level, &[(b.index, &tag)]);
        sampling.bsps.extend(one.bsps);
        sampling.warnings.extend(one.warnings);
        out.bsps.push(Halo2BspAssembly {
            index: b.index,
            lightmaps_available: lightmaps_available(b.lightmap.as_ref()),
            draws,
            water,
            decals: vec![Vec::new(); b.structure.clusters.len()],
            environment_objects: environment.len(),
        });
    }
    out.warnings.append(&mut shaders.warnings);
    out.warnings.append(&mut sampling.warnings);
    out.shaders = std::mem::take(&mut shaders.shaders);
    step(&mut out, "bsps");

    // 3. The scenario side.
    let cluster_resource = level.scenario.merges.sources.iter().find(|s| s.group == CLUSTER_DATA_RESOURCE).map(|s| s.path.clone());
    let decorator_resource = level.scenario.merges.sources.iter().find(|s| s.group == DECORATORS_RESOURCE).map(|s| s.path.clone());
    let mut planar_refs = Vec::new();
    let mut cluster_fog: Vec<ClusterFogData> = Vec::new();
    match p.read_tag_shared("scenario", &level.scenario.path) {
        Ok(t) => {
            let root = t.root();
            out.fog.always_draw_sky = root.read_flag_names("flags").unwrap_or_default().iter().any(|(_, n)| n.to_ascii_lowercase().starts_with("always draw sky"));
            if cluster_resource.is_none() {
                out.fog.palette = read_fog_palette(&root);
                cluster_fog = read_cluster_fog_data(&root);
            }
            planar_refs = root
                .field("planar fog palette")
                .and_then(|f| f.as_block())
                .map(|b| b.iter().map(|e| tag_ref_field(&e, "planar fog")).collect())
                .unwrap_or_default();
            if options.decorators && decorator_resource.is_none() {
                out.decorators = Halo2Decorators::read(&root, "decorators", "decorator palette", &level.scenario.path);
            }
        }
        Err(e) => out.warnings.push(format!("scenario {}: {e}", level.scenario.path)),
    }
    if let Some(path) = &cluster_resource {
        match p.read_tag_shared(CLUSTER_DATA_RESOURCE, path) {
            Ok(t) => {
                out.fog.palette = read_fog_palette(&t.root());
                cluster_fog = read_cluster_fog_data(&t.root());
            }
            Err(e) => out.warnings.push(format!("{CLUSTER_DATA_RESOURCE} {path}: {e}")),
        }
    }
    // Sapien copies each BSP's stored cluster data into its clusters on load
    // (`Halo2FogBsp::apply_cluster_data`): the cluster's palette index lives
    // there, not in the loose sbsp.
    for bsp in &mut out.fog.bsps {
        let path = level.scenario.bsps.get(usize::from(bsp.index)).and_then(|b| b.structure.as_ref()).map(|r| r.path.as_str());
        if let Some(data) = path.and_then(|path| cluster_fog.iter().find(|d| d.bsp.as_ref().is_some_and(|r| r.path.eq_ignore_ascii_case(path)))) {
            bsp.apply_cluster_data(data);
        }
    }
    if options.decorators
        && let Some(path) = &decorator_resource
    {
        match p.read_tag_shared(DECORATORS_RESOURCE, path) {
            Ok(t) => out.decorators = Halo2Decorators::read(&t.root(), "decorator", "decorator palette", path),
            Err(e) => out.warnings.push(format!("{DECORATORS_RESOURCE} {path}: {e}")),
        }
    }
    let mixers = out.fog.palette.iter().filter(|e| e.mixers > 0).count();
    if mixers > 0 {
        out.warnings.push(format!("{mixers} fog palette entries have mixers: not applied (they follow script interpolators)"));
    }
    out.fog.planar_palette = planar_refs
        .into_iter()
        .map(|r| {
            let r = r?;
            match p.read_tag_shared(&r.group, &r.path) {
                Ok(t) => Some(PlanarFog::from_tag(&r, &t.root())),
                Err(e) => {
                    out.warnings.push(format!("planar fog {}: {e}", r.path));
                    None
                }
            }
        })
        .collect();
    out.fog.skies = level
        .scenario
        .skies
        .iter()
        .map(|s| {
            let r = s.sky.as_ref()?;
            match p.read_tag_shared(&r.group, &r.path) {
                Ok(t) => Some(Halo2Sky::from_tag(r, &t.root())),
                Err(e) => {
                    out.warnings.push(format!("sky {}: {e}", r.path));
                    None
                }
            }
        })
        .collect();
    step(&mut out, "scenario side");

    // 4. Object lights.
    if options.object_lighting {
        out.global_lighting = chocolate_mountain_load(p, level, &mut out.warnings);
        let definitions = halo2_object_definitions_load(p, level, &mut out.warnings);
        let diffuse_on = options.diffuse;
        let mut diffuse = |r: &crate::tag_files::TagRef| if diffuse_on { shader_diffuse_map(p, r) } else { None };
        let global = out.global_lighting.as_ref();
        out.object_lights = level.objects.iter().map(|o| halo2_object_light(level, &mut sampling, &mut diffuse, &definitions, global, o)).collect();
        out.warnings.push("object lighting: the sky fallback, fake lightprobes and object-on-object samples are not ported".into());
        step(&mut out, "object lighting");
    }

    // Decals.
    if options.decals {
        let definitions = halo2_decal_definitions_load(p, level, &mut out.warnings);
        out.decals = halo2_runtime_decals(level, &definitions);
        for (i, d) in out.decals.iter().enumerate() {
            if let Some(list) = out.bsps.iter_mut().find(|b| b.index == d.bsp).and_then(|b| b.decals.get_mut(usize::from(d.cluster))) {
                list.push(i as u32);
            }
        }
        step(&mut out, "decals");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_default_to_everything() {
        let o = Halo2AssemblyOptions::default();
        assert!(o.object_lighting && o.diffuse && o.decals && o.decorators);
    }
}
