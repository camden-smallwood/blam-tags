//! Markers: the gen3 marker groups and the gbxmodel permutation markers, with their display names.

use crate::tag_files::tag_groups::TagStruct;
use crate::geometry::SCALE;

use super::{JmsError, JmsMarker};

/// A gbxmodel permutation's markers, in the H2/H3 quaternion convention every
/// `JmsFile` holds: a gbxmodel stores the conjugate, as it does for a node. A
/// marker can repeat across permutations, and the JMS needs it once.
pub(super) fn read_gbxmodel_permutation_markers(perm: &TagStruct<'_>, markers: &mut Vec<JmsMarker>) {
    let Some(block) = perm.field("markers").and_then(|f| f.as_block()) else {
        return;
    };
    for mi in 0..block.len() {
        let m = block.element(mi).unwrap();
        let marker = JmsMarker {
            name: m.read_string("name").unwrap_or_default(),
            node_index: crate::render_model::marker_node_index(&m),
            rotation: m.read_quat("rotation").conjugate(),
            translation: m.read_point3d("translation") * SCALE,
            radius: -1.0,
        };
        let repeats = markers.iter().any(|other| {
            other.name == marker.name
                && other.node_index == marker.node_index
                && other.translation == marker.translation
                && other.rotation == marker.rotation
        });
        if !repeats {
            markers.push(marker);
        }
    }
}

pub(super) fn read_markers(root: &TagStruct<'_>) -> Result<Vec<JmsMarker>, JmsError> {
    // The modern JMS (8205+) has no separate region/permutation columns for
    // markers — that scoping is encoded IN the marker name as
    // `(<permutation> <region>)<name>` (e.g. `(base l_pod)fx_boost`). Global
    // markers (region index -1) keep the plain group name. Build a name table
    // so we can reconstruct that prefix the way tool.exe / the H3 exporter does.
    let region_perms = read_region_permutation_names(root);
    let block = root.field_path("marker groups").and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("marker groups"))?;
    let mut out = Vec::new();
    for i in 0..block.len() {
        let g = block.element(i).unwrap();
        let group_name = g.read_string_id("name").unwrap_or_default();
        let inner = match g.field("markers").and_then(|f| f.as_block()) {
            Some(b) => b, None => continue,
        };
        for j in 0..inner.len() {
            let m = inner.element(j).unwrap();
            let region_index = m.read_int_any("region index").unwrap_or(-1);
            let permutation_index = m.read_int_any("permutation index").unwrap_or(-1);
            out.push(JmsMarker {
                name: marker_display_name(&group_name, region_index, permutation_index, &region_perms),
                node_index: crate::render_model::marker_node_index(&m),
                rotation: m.read_quat("rotation"),
                translation: m.read_point3d("translation") * SCALE,
                // Tool's own JMS writer (H3 `sub_1400E99D0`) emits a
                // marker's radius as its scale × 100, the factor positions
                // take; a schema with no `scale` keeps the unset `-1`.
                radius: m.read_real("scale").map_or(-1.0, |scale| scale * SCALE),
            });
        }
    }
    Ok(out)
}

/// Region → (region name, permutation names) table, indexed by region /
/// permutation index. Markers reference their scope via these indices.
fn read_region_permutation_names(root: &TagStruct<'_>) -> Vec<(String, Vec<String>)> {
    let mut regions = Vec::new();
    let Some(rblock) = root.field_path("regions").and_then(|f| f.as_block()) else {
        return regions;
    };
    for ri in 0..rblock.len() {
        let region = rblock.element(ri).unwrap();
        let region_name = region.read_string_id("name").unwrap_or_default();
        let mut perms = Vec::new();
        if let Some(pblock) = region.field("permutations").and_then(|f| f.as_block()) {
            for pi in 0..pblock.len() {
                perms.push(pblock.element(pi).unwrap().read_string_id("name").unwrap_or_default());
            }
        }
        regions.push((region_name, perms));
    }
    regions
}

/// Compose a marker's JMS name from its group name and region/permutation
/// scope. Mirrors the H3 exporter convention: `(<permutation> <region>)<name>`
/// for scoped markers, plain `<name>` for global ones (region index < 0).
pub(super) fn marker_display_name(
    group_name: &str,
    region_index: i128,
    permutation_index: i128,
    region_perms: &[(String, Vec<String>)],
) -> String {
    if region_index < 0 {
        return group_name.to_string();
    }
    let Some((region_name, perms)) = region_perms.get(region_index as usize) else {
        return group_name.to_string();
    };
    let perm_name = if permutation_index >= 0 {
        perms.get(permutation_index as usize).map(String::as_str)
    } else {
        None
    };
    match perm_name {
        Some(perm) => format!("({perm} {region_name}){group_name}"),
        // Region-scoped but applies to every permutation.
        None => format!("({region_name}){group_name}"),
    }
}
