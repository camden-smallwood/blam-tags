//! Halo 2's lens flare runtime form and render inputs.

use blam_sim::effects::lens_flares::{CoronaRotation, FlareInput, FlareRules, LensFlareDefinition, OcclusionSize};
use blam_sim::objects::object_functions::FunctionsAt;
use blam_sim::render::render_view::{View, look_along, reversed_projection};
use blam_sim::tag_files::TagKit;
use blam_tags::game::GameId;
use blam_tags::tag_file_backends::TagSource;
use blam_tags::test_kits::{definitions_root, kit_tags};

const SUN: &str = r"scenarios\skies\solo\earthcity\sun_earthcity";

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-3 * b.abs().max(1.0)
}

#[test]
fn kit_sun_flare_reads_and_draws() {
    let Some(root) = kit_tags("BLAM_TEST_H2EK") else { return };
    let definitions_root = definitions_root();
    let source = TagSource::LooseFolder { root, game: Some(GameId::Halo2), definitions_root: definitions_root.clone() };
    let tags = TagKit::of_source(&source, &definitions_root).tags();
    let Ok(flare) = tags.runtime::<LensFlareDefinition>((b"lens", SUN), &()) else { panic!("could not load {SUN}") };
    assert_eq!(flare.reflections.len(), 11);
    assert!(flare.reflections.iter().all(|reflection| reflection.image.is_some_and(|image| image < 7)));
    assert_eq!(flare.reflections.iter().filter_map(|reflection| reflection.image).max(), Some(6));
    assert_eq!(flare.cones[0], 0.0);
    assert!(close(flare.cones[1], 20f32.to_radians()));
    assert!(close(flare.cones_cos[1], 20f32.to_radians().cos()));
    assert_eq!((flare.rotation, flare.occlusion.size), (CoronaRotation::RotationTranslation, OcclusionSize::Radius(50.0)));
    assert!(close(flare.rotation_scale, 60f32.to_radians()));
    assert!(flare.flags.sun);
    assert_eq!(flare.corona_scale, [1.0; 2]);
    let reflection = &flare.reflections[1];
    assert_eq!(reflection.image, Some(1));
    assert!(reflection.flags.radius_by_distance);
    assert!(close(reflection.position, 0.15) && close(reflection.radius.evaluate(0.0, 0.0), 0.025));
    assert!(close(reflection.brightness.evaluate(0.0, 0.0), 0.8));
    assert_eq!(reflection.modulation, 1.0);
    assert!(tags.runtime::<LensFlareDefinition>((b"lens", r"scenarios\skies\solo\earthcity\no_such_flare"), &()).is_err());

    let forward = [1.0, 0.0, 0.0];
    let up = [0.0, 0.0, 1.0];
    let view = View {
        forward,
        view: look_along([0.0; 3], forward, up),
        projection: reversed_projection(1.2, 4.0 / 3.0, 0.06, Some(1024.0)),
        size: [640, 480],
        ..View::default()
    };
    let input = FlareInput {
        position: [1023.875, 0.0, 0.0], forward: [-1.0, 0.0, 0.0], up, color: [1.0; 3], scale: 1.0, age: 0.0, light_scale: 1.0,
    };
    assert!(flare.accepts(&input, &view));
    let [Some(outer), _] = flare.patches(&input, &view) else { panic!("missing sun square") };
    assert_eq!((outer.center, outer.radius, outer.offset), (input.position, 50.0, 0.0));
    let mut sprites = Vec::new();
    flare.sprites(&input, FunctionsAt::EMPTY, &view, 0.0, 0.0, &mut sprites);
    assert!(sprites.is_empty());
    flare.sprites(&input, FunctionsAt::EMPTY, &view, 0.0, 1.0, &mut sprites);
    assert!(!sprites.is_empty());
    assert!(sprites.iter().all(|sprite| sprite.center == input.position));
    assert!(!flare.accepts(&FlareInput { age: 1.0, ..input }, &view));
}

#[test]
fn halo2_puts_the_picture_top_below_the_sprite_center() {
    let corner = |turn| {
        let [right, top] = FlareRules::HALO2.quad.axes([2.0, 1.0], turn);
        [right[0] + top[0], right[1] + top[1]]
    };
    assert_eq!(corner(0.0), [2.0, -1.0]);
    let turned = corner(std::f32::consts::FRAC_PI_2);
    assert!(close(turned[0], -1.0) && close(turned[1], -2.0));
}
