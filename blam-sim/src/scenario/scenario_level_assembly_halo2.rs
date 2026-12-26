//! Halo 2's own part of a [`LevelAssembly`](crate::scenario::scenario_level_assembly::LevelAssembly):
//! what the game builds when a BSP becomes active, made again from the loose
//! tags.
//!
//! - the fog of its clusters, skies and palettes ([`Halo2FogLevel`]);
//! - the parts its structure draws, the shaders they are drawn with, each
//!   once, and its water;
//! - the `global lighting` its objects are lit by;
//! - the scenario's decorators (the decorators resource's when named);
//! - every runtime decal, and per BSP which of them each cluster brings;
//! - the screen effects of the scenario that draw while no script runs.
//!
//! What a view works out per frame (the fog gather, the sky, the decorator
//! cells near the camera) is in the modules this feeds:
//! [`Halo2FogLevel::render_fog`], [`Halo2Decorators::visible_cells`].

use std::collections::HashSet;
use std::sync::Arc;

use blam_tags::TagReferenceAt;

use crate::decorators::decorators_halo2::Halo2Decorators;
use crate::decorators::decorators_halo2::projected_decals::{ProjectedDecalMesh, projected_decal_meshes};
use crate::effects::screen_effect_halo2::{Halo2ScreenEffect, screen_effects_at_rest};
use crate::geometry::geometry_sampling_halo2::lightmaps_available;
use crate::render::chocolate_mountain_definitions::ChocolateMountain;
use crate::render::render_primitive_halo2::{Halo2LevelShader, SectionPartDraw, section_part_draws};
use crate::render::render_objects_static_lighting_halo2::level_global_lighting;
use crate::render::render_water_halo2::Halo2WaterDefinition;
use crate::render_methods::surface_shader::{SurfaceShader, surface_shader};
use crate::scenario::par_map::par_map;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_fog_halo2::Halo2FogLevel;
use crate::scenario::scenario_level_assembly::AssemblyJob;
use crate::scenario::scenario_zone_state::{Level, LevelError, LoadedBsp};
use crate::structures::structure_runtime_decals_halo2::{Halo2DecalMesh, halo2_decal_definitions_load, halo2_runtime_decals};
use crate::structures::structures::StructureOwn;
use crate::tag_files::Tags;

/// What drawing a Halo 2 level needs beyond the [`Level`] and the common
/// assembly.
#[derive(Debug, Clone, Default)]
pub struct Halo2LevelAssembly {
    /// By [`Level::bsps`].
    pub bsps: Vec<Halo2BspAssembly>,
    /// Every shader the active BSPs' structures draw with, once
    /// ([`SectionPartDraw::shader`]).
    pub shaders: Vec<Halo2LevelShader>,
    /// The fog palettes, skies and per-BSP fog data.
    pub fog: Halo2FogLevel,
    /// The scenario's `global lighting`, else the globals' `default global
    /// lighting`.
    pub global_lighting: Option<Arc<ChocolateMountain>>,
    pub decorators: Option<Arc<Halo2Decorators>>,
    /// What the decorators' projected decals cut out of the level.
    pub projected_decals: Vec<ProjectedDecalMesh>,
    /// Every runtime decal's mesh; [`Halo2BspAssembly::decals`] groups them
    /// by cluster.
    pub decals: Vec<Halo2DecalMesh>,
    /// Full-screen passes, in the order they are drawn.
    pub screen_effects: Vec<Halo2ScreenEffect>,
}

/// One active BSP's drawing data.
#[derive(Debug, Clone, Default)]
pub struct Halo2BspAssembly {
    pub index: BspIndex,
    /// `render_lightmaps_available` (M `0x91F550`) for this BSP.
    pub lightmaps_available: bool,
    /// Every drawable part of its clusters, then of its instances.
    pub draws: Vec<SectionPartDraw>,
    /// The water it draws, if any.
    pub water: Option<Halo2WaterDefinition>,
    /// Per cluster: indices into [`Halo2LevelAssembly::decals`] (a cluster
    /// entering the PVS creates its runtime decals,
    /// `structure_runtime_decals_update_for_pvs` M `0x5F8E20`).
    pub decals: Vec<Vec<u32>>,
}

impl Halo2LevelAssembly {
    pub fn bsp(&self, index: BspIndex) -> Option<&Halo2BspAssembly> {
        self.bsps.iter().find(|b| b.index == index)
    }

    /// Deals [`Self::decals`] out to their clusters.
    fn sort_decals(&mut self) {
        for (i, decal) in (0u32..).zip(&self.decals) {
            let bsp = self.bsps.iter_mut().find(|b| b.index == decal.bsp);
            if let Some(cluster) = bsp.and_then(|b| b.decals.get_mut(usize::from(decal.cluster))) {
                cluster.push(i);
            }
        }
    }
}

/// Every shader the BSPs' materials name, made on the workers. While they are
/// held, [`section_part_draws`] finds them finished.
fn structure_shaders(level: &Level, tags: &Tags, threads: usize) -> Vec<SurfaceShader> {
    let mut seen = HashSet::new();
    let shaders: Vec<TagReferenceAt<'_>> = level
        .bsps
        .iter()
        .flat_map(|bsp| &bsp.structure.materials)
        .filter(|shader| !shader.path.is_empty() && seen.insert((shader.group, shader.path.to_ascii_lowercase())))
        .filter_map(|shader| Some(TagReferenceAt { group: shader.group?, name: &shader.path }))
        .collect();
    par_map(&shaders, threads, |shader| surface_shader(tags, Some(*shader)))
}

/// The water a BSP draws. Its finished structure keeps the numbers of a
/// surface; those of the grid that follows the camera are read here, of the
/// few BSPs that have one.
fn water(level: &Level, bsp: &LoadedBsp, tags: &Tags) -> Option<Halo2WaterDefinition> {
    bsp.structure.water_definitions.first()?;
    let reference = level.scenario.bsps.get(usize::from(bsp.index))?.structure.as_ref()?;
    let tag = tags.noted(tags.skim(reference))?;
    Halo2WaterDefinition::read(&tag.root())
}

/// Halo 2's own part.
pub(super) fn halo2_level_assembly(job: &mut AssemblyJob<'_>) -> Result<Halo2LevelAssembly, LevelError> {
    let (level, tags) = (job.level, job.tags);
    let steps = tags.rules().scenario.steps;
    let bsps = level.bsps.iter().map(|bsp| Halo2BspAssembly {
        index: bsp.index,
        lightmaps_available: lightmaps_available(bsp.lightmap.as_deref()),
        draws: Vec::new(),
        water: water(level, bsp, tags),
        decals: vec![Vec::new(); bsp.structure.clusters.len()],
    });
    let mut out = Halo2LevelAssembly { bsps: bsps.collect(), fog: Halo2FogLevel::read(level, tags), ..Halo2LevelAssembly::default() };
    if let Some(scenario) = tags.noted(tags.skim((b"scnr", level.scenario.path.as_str()))) {
        out.screen_effects = screen_effects_at_rest(&scenario.root(), tags);
    }
    job.done("fog, skies, water and screen effects")?;

    let shaders = structure_shaders(level, tags, job.threads);
    job.done("structure shaders")?;
    for (own, bsp) in out.bsps.iter_mut().zip(&level.bsps) {
        if let StructureOwn::Halo2(structure) = &bsp.structure.own {
            own.draws = section_part_draws(tags, bsp, &mut out.shaders, &structure.transparent_planes);
        }
    }
    drop(shaders);
    job.done("structure parts")?;

    out.global_lighting = level_global_lighting(level, tags);
    if steps.decorators {
        out.decorators.clone_from(&level.scenario.halo2_decorators);
        if let Some(decorators) = &out.decorators {
            out.projected_decals = projected_decal_meshes(level, decorators, tags);
        }
    }
    job.done("global lighting and decorators")?;

    if steps.decals {
        let definitions = halo2_decal_definitions_load(tags, level, &mut job.notes);
        out.decals = halo2_runtime_decals(level, &definitions);
        out.sort_decals();
    }
    job.done("decals")?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decals_are_dealt_out_to_the_clusters_of_their_bsp() {
        let bsp = |index, clusters| Halo2BspAssembly { index, decals: vec![Vec::new(); clusters], ..Halo2BspAssembly::default() };
        let decal = |bsp, cluster| Halo2DecalMesh { bsp, cluster, ..Halo2DecalMesh::default() };
        let mut level = Halo2LevelAssembly {
            bsps: vec![bsp(0, 1), bsp(3, 2)],
            // The last two stand in no cluster and in a BSP that is not active.
            decals: vec![decal(3, 1), decal(0, 0), decal(3, 1), decal(3, u16::MAX), decal(2, 0)],
            ..Halo2LevelAssembly::default()
        };
        level.sort_decals();
        assert_eq!(level.bsp(0).map(|b| b.decals.as_slice()), Some([vec![1]].as_slice()));
        assert_eq!(level.bsp(3).map(|b| b.decals.as_slice()), Some([vec![], vec![0, 2]].as_slice()));
        assert!(level.bsp(2).is_none());
    }
}
