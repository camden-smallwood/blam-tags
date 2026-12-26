//! Reach's own part of a [`LevelAssembly`](crate::scenario::scenario_level_assembly::LevelAssembly):
//! what the engine builds when it connects each BSP
//! (`structure_bsp_connect_to_scenario_resources_locked` M `0x140128A20`),
//! made again from the loose tags.
//!
//! - per active BSP: the cluster cube map lists by checksum and each
//!   instance's `cubemap sample 0` (M `0x140356DF0`, `0x14081F390`), the draw
//!   bindings of its dual-vMF lightmap, its water;
//! - the atmosphere: the scenario's `atmosphere_fog` palette postprocessed
//!   and its dumplings, which every view blends for itself (M
//!   `0x140803F60`), the patchy fog's globals and the planar fogs;
//! - what each sky lights a place without a lightmap with, and the table that
//!   decodes the directions of per-vertex light.

use std::sync::Arc;

use blam_tags::bitmap::BitmapHeader;
use blam_tags_definitions::runtime::TagReference;

use crate::cubemaps::cubemap::ClusterCubemaps;
use crate::cubemaps::cubemap_reach::{ReachClusterCubemaps, ReachCubemapSample, instance_cubemap_samples};
use crate::geometry::water::{WaterPart, reach_water_parts};
use crate::scenario::par_map::par_map;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_layers::reference;
use crate::scenario::scenario_level_assembly::AssemblyJob;
use crate::scenario::scenario_lightmap_reach::{DIRECTION_LUT, ReachBspLighting, ReachSkyLighting, direction_lut_read, reach_sky_lighting};
use crate::scenario::scenario_zone_state::{BspLightingInfo, Level, LevelError, LoadedBsp};
use crate::sky_atm::atmosphere_fog_reach::{ReachAtmosphere, reach_atmosphere_load};
use crate::sky_atm::patchy_fog::{PatchyFogGlobals, PlanarFog, planar_fogs};
use crate::structures::structure_lighting_info_reach::{AnalyticalLightIndex, StructureLightingInfo, uber_light};
use crate::tag_files::Tags;

/// What drawing a Reach level needs beyond the [`Level`] and the common
/// assembly.
#[derive(Debug, Clone, Default)]
pub struct ReachLevelAssembly {
    /// By [`Level::bsps`].
    pub bsps: Vec<ReachBspAssembly>,
    /// The fog palette, dumplings and globals; [`ReachAtmosphere::blend`]
    /// blends one setting per view.
    pub atmosphere: Arc<ReachAtmosphere>,
    /// The `atmosphere globals`' patchy fog; `None` without the tag.
    pub patchy: Option<PatchyFogGlobals>,
    pub planar_fogs: Vec<PlanarFog>,
    /// Per scenario sky: `default dual vmf` and sun.
    pub skies: Vec<ReachSkyLighting>,
    /// `rasterizer\direction_lut_1002`, decoded.
    pub direction_lut: Vec<[f32; 3]>,
}

/// One active BSP's data.
#[derive(Debug, Clone, Default)]
pub struct ReachBspAssembly {
    pub index: BspIndex,
    pub cubemaps: Arc<ReachClusterCubemaps>,
    /// Per sbsp instance: its `cubemap sample 0`.
    pub instance_cubemaps: Vec<Option<ReachCubemapSample>>,
    /// The dual-vMF lightmap's draw bindings.
    pub lighting: Arc<ReachBspLighting>,
    pub water: Vec<WaterPart>,
    /// Its lighting info, whose uber lights the lightmap names.
    pub uber_lights: Option<Arc<StructureLightingInfo>>,
}

/// An analytical light as a draw binds it: direction (directional) or
/// position, and color.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnalyticalLight {
    pub vector: [f32; 3],
    pub color: [f32; 3],
    pub directional: bool,
}

impl ReachLevelAssembly {
    pub fn bsp(&self, index: BspIndex) -> Option<&ReachBspAssembly> {
        self.bsps.iter().find(|b| b.index == index)
    }

    /// The light an `analytical light index` names
    /// (`c_lighting_interface::get_lightmap_analytical_light`, X
    /// `0x826df298`, M `0x14087D370`): sky `k mod count`'s sun, an uber light
    /// of a BSP's lighting info, or none.
    pub fn analytical_light(&self, index: i32) -> Option<AnalyticalLight> {
        match AnalyticalLightIndex::from_raw(index) {
            AnalyticalLightIndex::None => None,
            AnalyticalLightIndex::Sky(k) => {
                let sky = usize::from(k).checked_rem(self.skies.len())?;
                let (vector, color) = self.skies.get(sky)?.sun?;
                Some(AnalyticalLight { vector, color, directional: true })
            }
            AnalyticalLightIndex::Uber { bsp, instance } => {
                let (vector, color, directional) = uber_light(self.bsp(bsp)?.uber_lights.as_ref()?, instance)?;
                Some(AnalyticalLight { vector, color, directional })
            }
        }
    }
}

impl ReachBspAssembly {
    /// All but the water, which is read for the level at once.
    fn build(level: &Level, bsp: &LoadedBsp, cubemaps: Arc<ReachClusterCubemaps>, tags: &Tags) -> Self {
        let lighting = bsp.reach_lighting.as_ref().expect("Reach BSP")
            .get(bsp.index, bsp.lightmap.as_deref(), bsp.structure.instances.len(), tags);
        Self {
            index: bsp.index,
            instance_cubemaps: instance_cubemap_samples(level, bsp, &cubemaps),
            cubemaps,
            lighting,
            water: Vec::new(),
            uber_lights: match &bsp.lighting_info {
                BspLightingInfo::Reach(info) => Some(Arc::clone(info)),
                BspLightingInfo::None | BspLightingInfo::Halo4(_) => None,
            },
        }
    }
}

/// What a sky's render model lights with; dark for one that does not read.
fn sky_lighting(sky: &TagReference, tags: &Tags) -> Option<ReachSkyLighting> {
    let scenery = tags.noted(tags.tag(sky))?;
    let model = tags.noted(tags.tag(&reference(scenery.root().holder_of("model")?, "model")?))?;
    // The light is stored in inline arrays, independent of the model's mesh
    // payloads. Use the job's skim so an edited sky still reads its snapshot.
    let render_model = tags.noted(tags.skim(&reference(model.root(), "render model")?))?;
    Some(reach_sky_lighting(&render_model.root()))
}

fn direction_lut(tags: &Tags) -> Vec<[f32; 3]> {
    let header = tags.noted(tags.runtime::<BitmapHeader>((b"bitm", DIRECTION_LUT), &()));
    let lut = header.and_then(|header| direction_lut_read(tags, &header));
    if lut.is_none() && !tags.is_cancelled() {
        tags.note(format!("{DIRECTION_LUT} would not read: per-vertex lighting has no directions"));
    }
    lut.unwrap_or_default()
}

/// Reach's own part.
pub(super) fn reach_level_assembly(job: &mut AssemblyJob<'_>, cubemaps: &[Option<ClusterCubemaps>], patchy: bool) -> Result<ReachLevelAssembly, LevelError> {
    let (level, tags) = (job.level, job.tags);
    let inputs: Vec<_> = level.bsps.iter().enumerate().collect();
    let mut bsps = par_map(&inputs, job.threads, |&(index, bsp)| {
        let lists = cubemaps.get(index).and_then(Option::as_ref).and_then(|cubemaps| cubemaps.reach.clone())
            .unwrap_or_else(|| Arc::new(ReachClusterCubemaps::build(level, bsp, tags)));
        ReachBspAssembly::build(level, bsp, lists, tags)
    });
    job.done("cubemaps and lightmap bindings")?;

    for (assembly, bsp) in bsps.iter_mut().zip(&level.bsps) {
        assembly.water = reach_water_parts(level, bsp, tags);
    }
    job.done("water")?;

    let atmosphere = Arc::new(reach_atmosphere_load(tags, level));
    let patchy = patchy.then(|| PatchyFogGlobals::read(tags, level.scenario.settings.atmosphere_globals.as_ref())).flatten();
    let planar_fogs = planar_fogs(level, tags);
    job.done("atmosphere")?;

    let skies = level.scenario.skies.iter().map(|sky| sky.sky.as_ref().and_then(|sky| sky_lighting(sky, tags)).unwrap_or_default()).collect();
    let direction_lut = direction_lut(tags);
    job.done("skies' light")?;
    Ok(ReachLevelAssembly { bsps, atmosphere, patchy, planar_fogs, skies, direction_lut })
}

#[cfg(test)]
mod tests {
    use blam_tags::game::GameId;
    use blam_tags::{TagFieldData, TagFile, TagReferenceData};

    use super::*;
    use crate::geometry::geometry_sampling::sampled_bsps;
    use crate::geometry::geometry_sampling_reach::reach_sampling_load;
    use crate::scenario::scenario_zone_sets::BspSelection;
    use crate::scenario::scenario_zone_state::{LevelInputs, LoadedLevel};
    use crate::structures::structure_lighting_info_reach::SKY_ANALYTICAL_LIGHT;
    use crate::tag_files::test_kits::{definitions_root, documents, kit};

    #[test]
    fn sky_lighting_uses_the_render_models_inline_light() {
        let new = |file| TagFile::new(definitions_root().join("haloreach_mcc").join(file)).unwrap();
        let named = |group: &[u8; 4], name: &str| {
            TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*group), name.into())) })
        };
        let mut scenery = new("scenery.json");
        scenery.root_mut().field_path_mut("object/model").unwrap().set(named(b"hlmt", "sky model")).unwrap();
        let mut model = new("model.json");
        model.root_mut().field_mut("render model").unwrap().set(named(b"mode", "sky render")).unwrap();
        let mut render = new("render_model.json");
        render.root_mut().field_path_mut("sun[0]/sun dir or intensity").unwrap().set(TagFieldData::Real(0.5)).unwrap();
        let expected = reach_sky_lighting(&render.root());
        assert_eq!(expected.sun.unwrap().0[0], 0.5);
        let kit = documents(GameId::HaloReach, vec![(b"scen", "sky", scenery), (b"hlmt", "sky model", model), (b"mode", "sky render", render)]);
        let sky = TagReference { group: Some(u32::from_be_bytes(*b"scen")), path: "sky".into() };
        let tags = kit.tags_with_load_stats();
        assert_eq!(sky_lighting(&sky, &tags), Some(expected));
        assert_eq!(tags.load_stats().unwrap().skim_requests, 1);
        let key = tags.key((b"mode", "sky render")).unwrap();
        assert!(matches!(tags.finish().get(&key), Some(blam_tags::TagVersion::Document { .. })));
    }

    #[test]
    fn a_sky_light_index_wraps_at_the_number_of_skies() {
        let sky = |x| ReachSkyLighting { sun: Some(([x, 0.0, 0.0], [1.0; 3])), ..ReachSkyLighting::default() };
        let level = ReachLevelAssembly { skies: vec![sky(0.0), sky(1.0), ReachSkyLighting::default()], ..ReachLevelAssembly::default() };
        let sun = |sky: u32| level.analytical_light((SKY_ANALYTICAL_LIGHT | sky) as i32).map(|light| (light.vector[0], light.directional));
        assert_eq!(sun(1), Some((1.0, true)));
        assert_eq!(sun(4), Some((1.0, true)));
        // A sky without a sun, no light, and a BSP that is not active.
        assert_eq!(sun(2), None);
        assert_eq!(level.analytical_light(0), None);
        assert_eq!(level.analytical_light(0x0100_0000), None);
        assert_eq!(ReachLevelAssembly::default().analytical_light(SKY_ANALYTICAL_LIGHT as i32), None);
    }

    #[test]
    fn reach_lighting_is_shared_with_sampling_and_the_next_zone() {
        let Some(kit) = kit(GameId::HaloReach) else { return };
        let inputs = LevelInputs {
            scenario: r"levels\multi\forge_halo\forge_halo",
            selection: None,
            creation: Default::default(),
            previous: None,
            threads: 1,
        };
        let tags = kit.tags_with_load_stats();
        let first = LoadedLevel::load(&tags, &inputs).unwrap();
        let drawn = first.assembly.reach().unwrap();
        let lit = drawn.bsps.iter().find(|bsp| bsp.lighting.per_vertex.is_some()).expect("a BSP with packed probes");
        let sampling = reach_sampling_load(sampled_bsps(&first), &tags);
        assert!(Arc::ptr_eq(&lit.lighting, &sampling.bsp(lit.index).unwrap().lighting));
        let stats = tags.load_stats().unwrap();
        assert_eq!(stats.reach_bsp_lighting_builds, first.bsps.len() as u64);
        assert!(stats.reach_bsp_lighting_bytes_avoided > 0);

        let tags = kit.tags_with_load_stats();
        let next = LoadedLevel::load(
            &tags,
            &LevelInputs { selection: Some(BspSelection::SingleBsp(lit.index)), previous: Some(&first), ..inputs },
        )
        .unwrap();
        let next_lighting = &next.assembly.reach().unwrap().bsp(lit.index).unwrap().lighting;
        assert!(Arc::ptr_eq(&lit.lighting, next_lighting));
        assert_eq!(tags.load_stats().unwrap().reach_bsp_lighting_builds, 0);
    }
}
