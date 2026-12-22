//! Where one of Halo CE's lights stands on its marker, and what of it the
//! copies for an attachment's other markers keep.

use crate::effects::effect_world::CarriedNow;
use crate::objects::lights::tests::now;
use crate::objects::lights_halo1::light::CeLightDefinition;
use crate::objects::object_functions::names::{FunctionValue, FunctionsAt};
use std::f32::consts::{FRAC_PI_3, PI};

/// A white light of radius 3 that shines all ways.
fn white() -> CeLightDefinition {
    CeLightDefinition {
        dynamic: true,
        radius: 3.0,
        radius_modifier: [1.0; 2],
        falloff_angle: PI,
        cutoff_angle: PI,
        cos_falloff: -1.0,
        cos_cutoff: -1.0,
        color_lower: [1.0; 4],
        color_upper: [1.0; 4],
        ..CeLightDefinition::default()
    }
}

/// On a marker at (4, 5, 6) that faces +y, its object twice as large.
fn on_a_turned_marker() -> CarriedNow<'static> {
    CarriedNow {
        frame: [0.0, 2.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 4.0, 5.0, 6.0],
        scales: [FunctionValue::ON; 2],
        change_color: None,
        ..now(FunctionsAt::EMPTY, false)
    }
}

/// It faces along its marker's forward with the marker's up. The size of the
/// object does not reach its radius.
#[test]
fn a_light_stands_and_faces_as_its_marker_does() {
    let lit = white().lit(&on_a_turned_marker()).expect("lit");
    assert_eq!((lit.position, lit.forward, lit.up), ([4.0, 5.0, 6.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]));
    assert_eq!(lit.radius, 3.0);
}

/// One that shines all ways is looked for around its marker, a wide cone
/// around a place ahead of it, in a smaller sphere.
#[test]
fn a_cone_is_looked_for_ahead_of_its_marker() {
    let at = on_a_turned_marker();
    let round = CeLightDefinition { no_specular: true, ..white() };
    let sphere = round.reach(&at);
    assert_eq!((sphere.center, sphere.radius), ([4.0, 5.0, 6.0], 3.0));
    let cone = CeLightDefinition { falloff_angle: 0.0, cutoff_angle: FRAC_PI_3, cos_falloff: 1.0, cos_cutoff: FRAC_PI_3.cos(), ..round };
    let ahead = cone.reach(&at);
    assert!(ahead.center[1] > 5.0 && ahead.radius < 3.0, "{ahead:?}");
    assert!((ahead.center[0] - 4.0).abs() < 1e-5 && (ahead.center[2] - 6.0).abs() < 1e-5, "{ahead:?}");
}

/// The further markers of an attachment have the flare without the light: such
/// a copy gives its flare the same color and gives no light.
#[test]
fn a_copy_for_a_further_marker_has_the_flare_alone() {
    let at = on_a_turned_marker();
    let further = CeLightDefinition { dynamic: false, ..white() };
    assert!(further.lit(&at).is_none());
    assert_eq!(further.flare_glow(&at, [0.0; 3]), white().flare_glow(&at, [0.0; 3]));
    assert!(further.flare_glow(&at, [0.0; 3]).is_some());
}
