//! The order Halo CE's `object_get_marker_by_name` walks a model's markers in.
//! The tool's postprocess sorts the instances of a marker by region, then
//! permutation, then node, and `model_get_marker_by_name` takes them as they
//! then stand, so where a name has several markers the lowest region's comes
//! first, whatever order the tag lists them in.

use crate::objects::object_definitions::ModelMarker;

/// `markers` in Halo CE's search order. Instances alike in all three keep the
/// tag's order; a marker of no region sorts as the first region's.
pub fn in_search_order(markers: &mut [ModelMarker]) {
    markers.sort_by_key(|marker| (marker.region.unwrap_or(0), marker.permutation.unwrap_or(0), marker.node));
}

#[cfg(test)]
mod own_tests;
