//! The scenario's skies and the sky attached to each cluster (Ares
//! `scenario/scenario_sky.cpp`).
//!
//! Halo CE and Halo 2 skies are `.sky` tags drawn by the structure; from
//! Halo 3 on a sky is a scenery object, created per zone set when its
//! `active on bsps` meets the active BSPs
//! (`object_placement_create_active_zone_set_skies`, Reach X `0x82BD7ED0`,
//! M `0x140D31560`; ODST `object_can_exist_in_new_bsp_zone_set` M
//! `0x140AF8E70`). The tools fill `active on bsps` from the BSPs' clusters
//! when a BSP is attached (H3 T `0x140D27C30` step 1); loose tags may hold a
//! stale or zero value, which a level load recomputes from the clusters'
//! `scenario sky index` once the BSPs are read.

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags_definitions::scenario::scenario_definitions::ScenarioSkyReference;

use crate::scenario::scenario::ScenarioModel;
use crate::scenario::scenario_constants::{BspIndex, BspMask, ZoneSetIndex};
use crate::scenario::scenario_layers::reference;
use crate::scenario::scenario_pvs::BspSkies;
use crate::tag_files::decode_block;
use blam_tags_definitions::runtime::TagReference;
use crate::objects::object_placement::{LevelObjects, ObjectOrigin};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_bsp_constants::ClusterReference;

/// One of the scenario's skies.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ScenarioSky {
    /// The `.sky` (Halo CE, Halo 2) or the sky's scenery (Halo 3 on).
    pub sky: Option<TagReference>,
    /// The sky object's [`ScenarioModel::object_names`] index (Halo 3 on):
    /// placements parent to a sky by this name.
    pub name: Option<u16>,
    /// `active on bsp flags` as stored (Halo 3 on).
    pub active_on_bsps: BspMask,
    /// The cloud shadow of this sky's sun (Reach on). Everything but the
    /// texture is taken from the scenario's first sky, whichever is drawn
    /// (Reach 0x140B1D450).
    pub cloud: Option<SkyCloud>,
}

/// The shadow of drifting clouds that a sky's sun throws, as stored.
#[derive(Debug, Clone, PartialEq)]
pub struct SkyCloud {
    /// World units the texture covers.
    pub scale: f32,
    pub speed: f32,
    /// Degrees.
    pub direction: f32,
    /// Its red channel is the shadow.
    pub texture: Option<TagReference>,
}

impl SkyCloud {
    fn read(sky: TagStruct<'_>, game: GameId) -> Option<SkyCloud> {
        match game {
            GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => Some(SkyCloud {
                scale: sky.real("cloud scale"),
                speed: sky.real("cloud speed"),
                direction: sky.real("cloud direction"),
                texture: reference(sky, "cloud texture"),
            }),
            GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        }
    }
}

/// Append the `skies` block of a layer's root to `out`; `name` maps the
/// layer's object-name indices into the merged model's. Returns the count.
pub(crate) fn read_skies(root: TagStruct<'_>, game: GameId, out: &mut Vec<ScenarioSky>, name: &dyn Fn(Option<u32>) -> Option<u16>) -> usize {
    let (skies, _) = decode_block::<ScenarioSkyReference>(root, "skies", game);
    let elements = root.elements("skies");
    out.extend(skies.iter().enumerate().map(|(i, s)| {
        let element = elements.get(i).copied();
        ScenarioSky {
            sky: element.and_then(|sky| reference(sky, "sky")),
            name: s.object_name_index.and_then(|i| name(i.index)),
            active_on_bsps: BspMask(s.active_on_bsp_flags.unwrap_or(0)),
            cloud: element.and_then(|sky| SkyCloud::read(sky, game)),
        }
    }));
    skies.len()
}

/// The sky visible from `cluster` by the stored PVS (Ares
/// `scenario_zone_set_structure_bsp_cluster_visible_sky_index_get`,
/// `scenario_definitions.cpp:71`, G `0x18049EB90`).
pub fn cluster_visible_sky(m: &ScenarioModel, zone_set: ZoneSetIndex, bsp: BspIndex, cluster: u16) -> Option<u16> {
    let (_, _, visible) = zone_set_bsp_skies(m, zone_set, bsp)?;
    visible.get(usize::from(cluster)).copied().flatten().and_then(|sky| u16::try_from(sky).ok())
}

fn zone_set_bsp_skies(m: &ScenarioModel, zone_set: ZoneSetIndex, bsp: BspIndex) -> Option<&BspSkies> {
    let z = m.zone_sets.get(usize::from(zone_set))?;
    if !z.bsps.contains(bsp) {
        return None;
    }
    m.zone_set_pvs.get(usize::from(z.pvs_index?))?.skies.iter().find(|(index, ..)| *index == bsp)
}

// ---------------------------------------------------------------------------
// The sky a view draws and the objects that hang from a sky

/// The frame's `skies[0]`, as a `ScenarioModel::skies` index: the attached
/// sky of the first cluster, in the walk's order, that has one. The sky
/// object lives only in its attached clusters, and the camera collection
/// keeps the first sky object it meets walking the region's clusters
/// (`collect_objects_and_lights_from_regions`, MCC `0x180252100`). A
/// cluster's visible sky index (which tool widens over every cluster that
/// can see a sky cluster) does not make the sky draw.
pub fn visible_sky(level: &Level, clusters: &[ClusterReference]) -> Option<u16> {
    let count = level.scenario.skies.len();
    clusters.iter().find_map(|c| {
        let cluster = level.portals.bsp(c.bsp)?.clusters.get(usize::from(c.cluster))?;
        cluster.attached_sky.and_then(|s| u16::try_from(s).ok()).filter(|s| usize::from(*s) < count)
    })
}

/// The placed objects that hang from a sky object, each with that sky's
/// index: every object whose ultimate parent's placement names a scenario
/// sky as its `parent object` (`build_objects` attached it at the sky's
/// marker; no created object holds the name). Construct's waterfalls
/// (`070_waste\sky\waterfall`) hang from its sky's `waterfall` marker.
///
/// The game draws them with the sky, not as objects of the level's
/// clusters: `scenario_objects_synchronize_parent_placement` attaches them
/// to the sky object; the cluster walk never lists them (a child is no
/// root of the cluster partition); `expand_sky_object` adds the sky as a
/// root, never faded (`lod_transparency` 255, radius 999999), and
/// `object_add_to_items` walks its `first_child_object_index` chain with
/// the sky's per-child frustum test (Ares
/// `visibility_collection_objects.cpp:240-560`); `submit_object_hierarchy`
/// takes `is_sky` from the root, so every part of the hierarchy draws in
/// the sky's passes with the `+100000` transparent offset, under the
/// root's lighting (`render_context->lighting = root_object_lighting`,
/// `render_objects.cpp:719-750`).
pub fn sky_children(level: &Level, objects: &LevelObjects) -> Vec<(u32, u16)> {
    let skies = &level.scenario.skies;
    let mut out = Vec::new();
    for (index, object) in objects.objects.iter().enumerate() {
        let Some(root) = objects.objects.get(object.root.at()) else { continue };
        // A sky parent resolves to no object: the root keeps `parent` None.
        if root.parent.is_some() {
            continue;
        }
        let ObjectOrigin::Placed { placement, .. } = root.origin else { continue };
        let Some(parent) = level.scenario.placements.get(placement as usize).and_then(|p| p.parent.as_ref()) else { continue };
        let Some(sky) = skies.iter().position(|s| s.name == Some(parent.name)).and_then(|k| u16::try_from(k).ok()) else { continue };
        out.push((index as u32, sky));
    }
    out
}

/// The sky whose sun a structure draw of `bsp` reads (CAVE-SUN): MCC Reach
/// Sapien `render_cluster_mesh_part` (`0x140B65910`) and the fallback of
/// `0x140B67CA0` pass `*(u16 *)(scenario structure bsps[bsp] + 82) |
/// 0xFFBEEF00` (+82 is the reference's `default sky`, a short block index,
/// −1 for none); `set_lightmap_analytical_light_by_id` (`0x140B7DAC0`)
/// keeps its low byte and `sky_analytical_light_and_dual_vmf_get`
/// (`0x140B7BD50`) takes skies[`byte % sky count`] (X360
/// `update_current_gel_texture` reads the gel by the same rule). So a BSP
/// with no default sky reads sky `255 % count`, not sky 0. `None` with no
/// skies.
pub fn structure_sky_index(level: &Level, bsp: u8) -> Option<usize> {
    let count = level.scenario.skies.len();
    if count == 0 {
        return None;
    }
    let word = level.scenario.bsps.get(usize::from(bsp)).and_then(|b| b.default_sky).unwrap_or(u16::MAX);
    Some(usize::from(word & 0xFF) % count)
}

// ---------------------------------------------------------------------------
// The sky that lights what the lightmap does not

/// Whose light a place without lightmap data takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DefaultSkyRule {
    /// Halo CE, Halo 2: no such light.
    None,
    /// Halo 3: the first visible sky (0x14082C570); no light when none is.
    FirstVisible,
    /// ODST: the scenario's first entry, never the view (0x1408B9420).
    FirstEntry,
    /// Reach: the cluster's visible sky (0x14044A0B0), then the BSP's
    /// `default sky` (0x140B7BFB0), then the first sky, then
    /// [`REACH_BUILTIN_LIGHT`]. The game asks for the sky the view collected
    /// before all of these; a sample outlives a view, so it is left out.
    ClusterThenBsp,
    /// Halo 4, Halo 2 Anniversary: the BSP's `default sky`.
    Bsp,
}

/// The light Reach keeps for a level without a sky: the direction to it and
/// its color (0x1421BC69C, 0x1421BC6DC).
#[allow(clippy::approx_constant, reason = "preserve the original fallback direction's exact components")]
pub const REACH_BUILTIN_LIGHT: ([f32; 3], [f32; 3]) = ([-0.1228, -0.6964, 0.7071], [4.660, 3.947, 3.601]);

/// The sky whose light a place in `cluster` of `bsp` takes without a
/// lightmap, an index into `ScenarioModel::skies`. `visible`: the sky a view
/// sees, where a view asks; what samples a place for good passes `None`.
pub fn default_light_sky(level: &Level, rule: DefaultSkyRule, bsp: BspIndex, cluster: Option<ClusterReference>, visible: Option<u16>) -> Option<u16> {
    let scenario = &level.scenario;
    let of_cluster = cluster.and_then(|cluster| level.portals.visible_sky(cluster)).and_then(|sky| u16::try_from(sky).ok());
    let of_bsp = scenario.bsps.get(usize::from(bsp)).and_then(|row| row.default_sky);
    light_sky(rule, scenario.skies.len(), of_cluster, of_bsp, visible)
}

fn light_sky(rule: DefaultSkyRule, count: usize, of_cluster: Option<u16>, of_bsp: Option<u16>, visible: Option<u16>) -> Option<u16> {
    let exists = |sky: &u16| usize::from(*sky) < count;
    let first = Some(0).filter(exists);
    match rule {
        DefaultSkyRule::None => None,
        DefaultSkyRule::FirstVisible => visible.filter(exists),
        DefaultSkyRule::FirstEntry => first,
        DefaultSkyRule::ClusterThenBsp => of_cluster.filter(exists).or_else(|| of_bsp.filter(exists)).or(first),
        DefaultSkyRule::Bsp => of_bsp.filter(exists),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each game's order, with an index past the skies passed over.
    #[test]
    fn a_place_without_a_lightmap_takes_its_games_sky() {
        let sky = |rule, count, cluster, bsp, view| light_sky(rule, count, cluster, bsp, view);
        assert_eq!(sky(DefaultSkyRule::None, 3, Some(1), Some(2), Some(1)), None);
        assert_eq!(sky(DefaultSkyRule::FirstVisible, 3, Some(1), Some(2), None), None, "no sky in view, no light");
        assert_eq!(sky(DefaultSkyRule::FirstVisible, 3, Some(1), Some(2), Some(1)), Some(1));
        assert_eq!(sky(DefaultSkyRule::FirstEntry, 3, Some(1), Some(2), Some(1)), Some(0), "never the view's");
        assert_eq!(sky(DefaultSkyRule::FirstEntry, 0, None, None, None), None);
        assert_eq!(sky(DefaultSkyRule::ClusterThenBsp, 3, Some(1), Some(2), Some(0)), Some(1));
        assert_eq!(sky(DefaultSkyRule::ClusterThenBsp, 3, Some(9), Some(2), None), Some(2));
        assert_eq!(sky(DefaultSkyRule::ClusterThenBsp, 3, None, None, None), Some(0));
        assert_eq!(sky(DefaultSkyRule::ClusterThenBsp, 0, None, None, None), None, "the built-in light");
        assert_eq!(sky(DefaultSkyRule::Bsp, 3, Some(1), Some(2), Some(1)), Some(2));
        assert_eq!(sky(DefaultSkyRule::Bsp, 3, Some(1), None, Some(1)), None);
    }
}

