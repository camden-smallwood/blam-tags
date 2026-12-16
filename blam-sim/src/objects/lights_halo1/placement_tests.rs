//! Where Halo CE lights land on an object's markers (moved from Baboon's ce/lights).


// The imports the module these tests were written in had.
use crate::objects::lights_halo1::light::*;
use crate::objects::object_markers_halo1::CeFound;
use crate::objects::object_markers_halo1::CeMarker;
use crate::objects::object_markers_halo1::CeObjectMarkers;

use crate::models::render_model_markers::ModelRegionSelection;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use std::collections::HashMap;

fn markers(names: &[(&str, f32)]) -> CeObjectMarkers {
    let markers: Vec<_> = names
        .iter()
        .map(|(name, x)| RenderModelPreviewMarker {
            name: (*name).to_owned(),
            position: [*x, 0.0, 0.0],
            axes: CeMarker::ORIGIN.axes,
            ..Default::default()
        })
        .collect();
    let picks: HashMap<String, ModelRegionSelection> = HashMap::new();
    CeObjectMarkers::of_markers(&markers, &[], &picks, CeMarker::ORIGIN)
}

fn placed(found: &CeFound, dynamic: bool, flare: bool) -> Vec<(f32, bool, bool)> {
    light_placements(found, dynamic, flare)
        .into_iter()
        .map(|(at, dynamic, flare)| (at.position[0], dynamic, flare))
        .collect()
}

/// One light per attachment, at the first marker; a flare at each.
#[test]
fn a_light_on_a_repeated_marker_lights_once_and_flares_at_each() {
    let found = markers(&[("lamp", 1.0), ("lamp", 2.0)]).get("lamp", 8);
    assert_eq!(
        placed(&found, true, true),
        [(1.0, true, true), (2.0, false, true)]
    );
}

/// A marker not found: the light at the origin, no flare at all.
#[test]
fn a_light_whose_marker_is_missing_lights_the_origin_without_a_flare() {
    let found = markers(&[("lamp", 1.0)]).get("gone", 8);
    assert_eq!(placed(&found, true, true), [(0.0, true, false)]);
    assert!(
        placed(&found, false, true).is_empty(),
        "a flare alone draws nothing"
    );
    let unnamed = markers(&[]).get("", 8);
    assert_eq!(
        placed(&unnamed, false, true),
        [(0.0, false, true)],
        "no name is the origin, found"
    );
}
