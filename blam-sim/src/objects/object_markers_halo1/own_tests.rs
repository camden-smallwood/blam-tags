//! Tests of `crate::objects::object_markers_halo1`.

use crate::objects::object_definitions::{ModelMarker, ObjectModel};
use crate::objects::object_markers::{MarkerFallback, MarkerRule, MarkerUse};
use crate::objects::object_markers_halo1::in_search_order;
use crate::objects::object_placement::ObjectIndex;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, translation};

fn marker(name: &str, region: u16, permutation: u16, node: u16, x: f32) -> ModelMarker {
    let place = translation([x, 0.0, 0.0]);
    ModelMarker { group: name.to_owned(), region: Some(region), permutation: Some(permutation), node, frame: place, local: place }
}

/// `model_get_marker_by_name`: only the shown permutation's, the lowest
/// region, permutation and node first, whatever order the tag lists
/// them in; the name matched in any case.
#[test]
fn a_name_finds_the_shown_permutations_markers_in_the_tools_order() {
    // Region 0 has two permutations, region 1 one.
    let mut markers =
        vec![marker("Light", 1, 0, 0, 4.0), marker("light", 0, 1, 0, 3.0), marker("light", 0, 0, 2, 2.0), marker("light", 0, 0, 1, 1.0)];
    in_search_order(&mut markers);
    let model = ObjectModel { markers, ..Default::default() };
    let at = |shown: u16, most: u8| {
        let rule = MarkerRule { empty: MarkerFallback::Origin, missing: MarkerFallback::None, most };
        let found = model.find(ObjectIndex(0), "LIGHT", &[Some(shown), Some(0)], &rule);
        found.iter().map(|at| at.local[9]).collect::<Vec<_>>()
    };
    assert_eq!(at(0, 8), [1.0, 2.0, 4.0]);
    assert_eq!(at(1, 8), [3.0, 4.0]);
    assert_eq!(at(0, 1), [1.0], "asked for one, the first");
}

/// `object_get_marker_by_name`: no name is the origin, found; a missing
/// name finds nothing.
#[test]
fn no_name_is_the_origin_and_a_missing_one_finds_nothing() {
    let find = |name: &str| ObjectModel::default().find(ObjectIndex(0), name, &[], MarkerRule::of(GameId::HaloCe, MarkerUse::Trail));
    let origin = find("");
    assert_eq!(origin.len(), 1);
    assert_eq!((origin[0].marker, origin[0].node, origin[0].local), (None, 0, IDENTITY_TRANSFORM));
    assert!(find("gun").is_empty());
}
