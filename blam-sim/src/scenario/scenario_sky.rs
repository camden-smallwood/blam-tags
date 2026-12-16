//! The scenario's skies and the sky attached to each cluster (Ares
//! `scenario/scenario_sky.cpp`). Owned by package E-A.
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

use crate::scenario::scenario::{ScenarioModel, tag_ref};
use crate::scenario::scenario_constants::{BspIndex, BspMask, ZoneSetIndex};
use blam_tags::game::GameFamily;
use crate::tag_files::decode_block;
use blam_tags_definitions::runtime::TagReference;
use crate::objects::object_placement::LevelObjects;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_bsp_constants::ClusterReference;

/// One of the scenario's skies.
#[derive(Debug, Clone, Default)]
pub struct ScenarioSky {
    /// The `.sky` (Halo CE, Halo 2) or the sky's scenery (Halo 3 on).
    pub sky: Option<TagReference>,
    /// The sky object's [`ScenarioModel::object_names`] index (Halo 3 on):
    /// placements parent to a sky by this name.
    pub name: Option<u16>,
    /// `active on bsp flags` as stored (Halo 3 on).
    pub active_on_bsps: BspMask,
}

/// Append the `skies` block of a layer's root to `out`; `name` maps the
/// layer's object-name indices into the merged model's. Returns the count.
pub(crate) fn read_skies(root: TagStruct<'_>, game: GameId, out: &mut Vec<ScenarioSky>, name: &dyn Fn(Option<u32>) -> Option<u16>) -> usize {
    let (skies, _) = decode_block::<ScenarioSkyReference>(root, "skies", game);
    out.extend(skies.iter().map(|s| ScenarioSky {
        sky: tag_ref(&s.sky_reference),
        name: s.object_name_index.and_then(|i| name(i.index)),
        active_on_bsps: BspMask(s.active_on_bsp_flags.unwrap_or(0)),
    }));
    skies.len()
}

/// The skies whose objects exist for `active` (Halo 3 on): those whose
/// `active on bsps` meets it. Halo CE and Halo 2 skies are not objects: every
/// sky is listed.
pub fn skies_active_on(m: &ScenarioModel, active: BspMask) -> Vec<u16> {
    let all = matches!(m.family, GameFamily::Halo1 | GameFamily::Halo2);
    (0..m.skies.len() as u16).filter(|&i| all || m.skies[i as usize].active_on_bsps.0 & active.0 != 0).collect()
}

/// The sky the stored PVS attaches to `cluster` of `bsp` in `zone_set`
/// (Ares `scenario_zone_set_structure_bsp_cluster_attached_sky_index_get`,
/// `scenario/scenario_definitions.cpp:58`, G `0x18049EA40`): the zone set's
/// PVS row for the BSP is the BSP's rank among the zone set's BSPs.
pub fn cluster_attached_sky(m: &ScenarioModel, zone_set: ZoneSetIndex, bsp: BspIndex, cluster: u16) -> Option<u16> {
    let pvs = zone_set_bsp_row(m, zone_set, bsp)?;
    pvs.attached_sky.get(cluster as usize).copied().flatten()
}

/// The sky visible from `cluster` (Ares
/// `scenario_zone_set_structure_bsp_cluster_visible_sky_index_get`,
/// `scenario_definitions.cpp:71`, G `0x18049EB90`).
pub fn cluster_visible_sky(m: &ScenarioModel, zone_set: ZoneSetIndex, bsp: BspIndex, cluster: u16) -> Option<u16> {
    let pvs = zone_set_bsp_row(m, zone_set, bsp)?;
    pvs.visible_sky.get(cluster as usize).copied().flatten()
}

fn zone_set_bsp_row(m: &ScenarioModel, zone_set: ZoneSetIndex, bsp: BspIndex) -> Option<&crate::scenario::scenario::ZoneSetBspPvs> {
    let z = m.zone_sets.get(zone_set as usize)?;
    if !z.bsps.contains(bsp) {
        return None;
    }
    let pvs = m.zone_set_pvs.get(z.pvs_index? as usize)?;
    // `count_bits(zone_set->bsp_zone_flags & VMASK(bsp))`.
    let below = if bsp == 0 { 0 } else { z.bsps.0 & ((1u32 << bsp) - 1) };
    pvs.bsp_pvs.get(below.count_ones() as usize)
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
        let Some(root) = objects.objects.get(object.root as usize) else { continue };
        // A sky parent resolves to no object: the root keeps `parent` None.
        if root.parent.is_some() {
            continue;
        }
        let Some(parent) = level.scenario.placements.get(root.placement as usize).and_then(|p| p.parent.as_ref()) else { continue };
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
pub fn structure_sky_index(level: &crate::scenario::scenario_zone_state::Level, bsp: u8) -> Option<usize> {
    let count = level.scenario.skies.len();
    if count == 0 {
        return None;
    }
    let word = level.scenario.bsps.get(usize::from(bsp)).and_then(|b| b.default_sky).unwrap_or(u16::MAX);
    Some(usize::from(word & 0xFF) % count)
}

