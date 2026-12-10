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
use crate::scenario::scenario_constants::{BspIndex, BspMask, LevelFamily, ZoneSetIndex};
use crate::tag_files::{TagRef, decode_block};

/// One of the scenario's skies.
#[derive(Debug, Clone, Default)]
pub struct ScenarioSky {
    /// The `.sky` (Halo CE, Halo 2) or the sky's scenery (Halo 3 on).
    pub sky: Option<TagRef>,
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
    let all = matches!(m.family, LevelFamily::Halo1 | LevelFamily::Halo2);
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
