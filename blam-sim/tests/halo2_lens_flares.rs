//! F-H2's lens flare gates (`render_lens_flares_halo2`):
//!
//! - the kit: `sun_earthcity` reads as the editor shows it (11 reflections,
//!   cutoff 20°, rotation-translation at 60°), and its postprocess sets
//!   `sun` (radius 50) and corona scale 1; needle's sky names it with yaw
//!   3.0019662, pitch 0.57595867; a missing tag errors (the control);
//! - the sky submit: the flare sits 1023.875 out along the light, facing the
//!   camera, turned by the sky rotation; a fade of 1 submits nothing (the
//!   control);
//! - the submit gate: near = far fade passes, a far fade nearer than the
//!   flare refuses; `only render in first person` refuses the sky's
//!   (third-person) submit;
//! - the sprites: a sun in the screen centre draws every reflection on it
//!   (the flare axis is 0), sized `radius × depth` under `radius NOT scaled
//!   by distance`; looking away moves the reflections along the axis; an
//!   occluded flare draws nothing (the control), and `no occlusion test`
//!   draws anyway;
//! - the sprite quad (W9c, `rasterizer_widget_draw_sprite3d` M `0x936EC0`):
//!   unturned, corner 0 sits at `+w` right and `−h` up with uv (1, 0) and the
//!   four average to the centre; a quarter turn moves corner 0 to `+h`
//!   right; a zero extent draws none (the control);
//! - a sky flare's view sprites: a camera looking at the light draws them;
//!   a fade of 1, a first-person-only flare and full occlusion draw none
//!   (the controls).
//!
//! Kit from `BLAM_TEST_H2EK` (root) through `blam_tags::test_kits`. Release
//! only.

use blam_sim::render::render_lens_flares_halo2::{
    FlareCamera, LensFlareDefinition, LensFlareReflection, LensFlareSubmit, SKY_FLARE_DISTANCE, SkyLensFlare, corona_rotation, flare_flags, halo2_lens_flare_load,
    LensFlareSprite, SPRITE_TRIANGLES, lens_flare_accepts, lens_flare_postprocess, lens_flare_sprite_corners, lens_flare_sprites, read_sky_lens_flares, reflection_flags,
    sky_flare_view_sprites, sky_lens_flares,
};
use blam_sim::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

fn camera() -> FlareCamera {
    FlareCamera { position: [1.0, 2.0, 3.0], forward: [1.0, 0.0, 0.0], right: [0.0, -1.0, 0.0], up: [0.0, 0.0, 1.0] }
}

fn flare() -> TagReference {
    TagReference { group: Some(u32::from_be_bytes(*b"lens")), path: "test\\flare".to_owned() }
}

fn definition(flags: u16, reflections: Vec<LensFlareReflection>) -> LensFlareDefinition {
    let mut d = LensFlareDefinition { tag: flare(), flags, reflections, ..LensFlareDefinition::default() };
    lens_flare_postprocess(&mut d);
    d
}

fn reflection(position: f32, flags: u16) -> LensFlareReflection {
    LensFlareReflection { flags, position, radius: (0.5, 0.5), brightness: (0.8, 0.8), color: [1.0, 0.5, 0.25], ..LensFlareReflection::default() }
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-3 * b.abs().max(1.0)
}

#[test]
fn kit_sun_flare_reads() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
    let r = TagReference { group: Some(u32::from_be_bytes(*b"lens")), path: "scenarios\\skies\\solo\\earthcity\\sun_earthcity".to_owned() };
    let d = halo2_lens_flare_load(&kit, &r).expect("sun_earthcity");
    eprintln!("sun_earthcity: {} reflections, flags {:#x}, rotation {} × {}, corona {:?}, cutoff {}", d.reflections.len(), d.flags, d.rotation_function, d.rotation_function_scale, d.corona_scale, d.cutoff_angle);
    assert_eq!(d.reflections.len(), 11);
    // `flares_generic` holds 7 images; the reflections name 0..=6 (W9c).
    assert_eq!(d.bitmap_images, 7);
    assert!(d.reflections.iter().all(|r| (0..7).contains(&r.bitmap_index)));
    assert_eq!(d.reflections.iter().map(|r| r.bitmap_index).max(), Some(6));
    assert!(close(d.cutoff_angle, 20f32.to_radians()) && d.falloff_angle == 0.0);
    assert!(close(d.cos_cutoff, 20f32.to_radians().cos()) && d.cos_falloff == 1.0);
    assert_eq!((d.rotation_function, d.occlusion_radius), (3, 50.0));
    assert!(close(d.rotation_function_scale, 60f32.to_radians()));
    assert!(d.flags & flare_flags::SUN != 0);
    assert_eq!(d.corona_scale, [1.0, 1.0], "corona scale 0 reads as 1");
    assert!(!d.no_visible_reflection);
    let r1 = d.reflections[1];
    assert_eq!((r1.bitmap_index, r1.flags), (1, reflection_flags::RADIUS_NOT_SCALED_BY_DISTANCE));
    assert!(close(r1.position, 0.15) && close(r1.radius.0, 0.025) && close(r1.brightness.0, 0.8) && r1.modulation_factor == 1.0);
    assert!(halo2_lens_flare_load(&kit, &TagReference { path: "scenarios\\skies\\solo\\earthcity\\no_such_flare".to_owned(), ..r }).is_err());

    let sky = kit.read_tag("sky", "scenarios\\skies\\multi\\needle\\needle").expect("needle sky");
    let flares = read_sky_lens_flares(&sky.root());
    eprintln!("needle: {flares:?}");
    assert_eq!(flares.len(), 1);
    assert!(flares[0].flare.path.eq_ignore_ascii_case("scenarios\\skies\\solo\\earthcity\\sun_earthcity"));
    let (yaw, pitch) = (3.0019662f32, 0.57595867f32);
    let expect = [yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin()];
    assert!((0..3).all(|k| close(flares[0].direction[k], expect[k])));
}

#[test]
fn sky_flares_sit_far_out_facing_the_camera() {
    let sky = [SkyLensFlare { light: 0, flare: flare(), direction: [1.0, 0.0, 0.0] }];
    let c = camera();
    let s = sky_lens_flares(&sky, 0.0, &c, 0.25);
    assert_eq!(s.len(), 1);
    assert_eq!(s[0].position, [1.0 + SKY_FLARE_DISTANCE, 2.0, 3.0]);
    assert_eq!(s[0].forward, [-1.0, 0.0, 0.0]);
    assert_eq!(s[0].brightness, 0.75);
    // A quarter turn of the sky moves +x to +y.
    let turned = sky_lens_flares(&sky, std::f32::consts::FRAC_PI_2, &c, 0.0);
    assert!(close(turned[0].position[1], 2.0 + SKY_FLARE_DISTANCE) && close(turned[0].position[0], 1.0));
    // The control: a full fade submits nothing.
    assert!(sky_lens_flares(&sky, 0.0, &c, 1.0).is_empty());
}

#[test]
fn the_submit_gate_reads_the_fade_and_person_flags() {
    let c = camera();
    let s = LensFlareSubmit { flare: flare(), position: [11.0, 2.0, 3.0], forward: [-1.0, 0.0, 0.0], brightness: 1.0, scale: 1.0, color: [1.0; 3], radius_scale: 1.0 };
    let mut d = definition(0, vec![reflection(0.0, 0)]);
    assert!(lens_flare_accepts(&d, &s, &c, false));
    d.far_fade_distance = 5.0;
    assert!(!lens_flare_accepts(&d, &s, &c, false), "far fade 5 refuses a flare 10 deep");
    d.far_fade_distance = 20.0;
    assert!(lens_flare_accepts(&d, &s, &c, false));
    let first = definition(flare_flags::ONLY_FIRST_PERSON, vec![reflection(0.0, 0)]);
    assert!(!lens_flare_accepts(&first, &s, &c, false));
    assert!(lens_flare_accepts(&first, &s, &c, true));
    assert!(!lens_flare_accepts(&d, &LensFlareSubmit { brightness: 0.0, ..s }, &c, false));
}

#[test]
fn sprites_follow_the_flare_axis_and_the_occlusion() {
    let c = camera();
    let d = definition(0, vec![reflection(0.0, reflection_flags::RADIUS_NOT_SCALED_BY_DISTANCE), reflection(1.0, 0)]);
    let ahead = LensFlareSubmit { flare: flare(), position: [11.0, 2.0, 3.0], forward: [-1.0, 0.0, 0.0], brightness: 1.0, scale: 1.0, color: [1.0; 3], radius_scale: 1.0 };
    let sprites = lens_flare_sprites(&d, &ahead, &c, (1.0, 1.0));
    eprintln!("ahead: {sprites:?}");
    assert_eq!(sprites.len(), 2);
    // In the screen centre the axis is 0: every reflection sits on the flare.
    assert!(sprites.iter().all(|s| (0..3).all(|k| close(s.position[k], ahead.position[k]))));
    assert!(close(sprites[0].width, 0.5 * 10.0), "radius × depth under radius NOT scaled by distance");
    assert!(close(sprites[1].width, 0.5));
    assert!(close(sprites[1].alpha, 0.8) && close(sprites[1].color[1], 0.5));
    // Off centre, reflection 1 (position 1) is mirrored through the centre.
    let off = LensFlareSubmit { position: [11.0, 4.0, 3.0], ..ahead.clone() };
    let s = lens_flare_sprites(&d, &off, &c, (1.0, 1.0));
    assert!(close(s[1].position[1], 0.0) && close(s[1].position[0], 11.0), "{:?}", s[1].position);
    // The control: fully occluded, nothing; no occlusion test draws anyway.
    assert!(lens_flare_sprites(&d, &ahead, &c, (0.0, 0.0)).is_empty());
    let untested = definition(flare_flags::NO_OCCLUSION_TEST, d.reflections);
    assert_eq!(lens_flare_sprites(&untested, &ahead, &c, (0.0, 0.0)).len(), 2);
}

#[test]
fn corona_rotation_reads_its_function() {
    let c = camera();
    // Translation: a flare to the screen right of centre turns by
    // atan2(right, forward) × scale / π.
    let p = [11.0, -8.0, 3.0];
    let r = corona_rotation(4, std::f32::consts::PI, p, [-1.0, 0.0, 0.0], &c);
    assert!(close(r, 10f32.atan2(10.0)), "{r}");
    // None, and a flare dead ahead, give 0 (the control).
    assert_eq!(corona_rotation(0, 1.0, p, [-1.0, 0.0, 0.0], &c), 0.0);
    assert_eq!(corona_rotation(4, 1.0, [11.0, 2.0, 3.0], [-1.0, 0.0, 0.0], &c), 0.0);
}

fn sprite(width: f32, height: f32, rotation: f32) -> LensFlareSprite {
    LensFlareSprite { reflection: 0, bitmap_index: 0, position: [10.0, 20.0, 30.0], width, height, rotation, color: [1.0; 3], alpha: 1.0, tint: 0.0, depth_tested: false }
}

#[test]
fn the_sprite_quad_follows_the_widget_draw() {
    let c = camera();
    let s = sprite(2.0, 1.0, 0.0);
    let q = lens_flare_sprite_corners(&s, &c).expect("a quad");
    // Corner 0: x = w, y = −h; right is −y, up is +z.
    assert!(close(q[0].position[1], 20.0 - 2.0) && close(q[0].position[2], 30.0 - 1.0) && close(q[0].position[0], 10.0), "{:?}", q[0].position);
    assert_eq!([q[0].uv, q[1].uv, q[2].uv, q[3].uv], [[1.0, 0.0], [0.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
    let centre: [f32; 3] = std::array::from_fn(|k| q.iter().map(|corner| corner.position[k]).sum::<f32>() / 4.0);
    assert!((0..3).all(|k| close(centre[k], s.position[k])), "{centre:?}");
    // Every triangle uses three distinct corners, and all four are used.
    assert!(SPRITE_TRIANGLES.chunks(3).all(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]));
    assert!((0..4).all(|i| SPRITE_TRIANGLES.contains(&i)));
    // A quarter turn: corner 0 at (w·c − h·s, −(w·s + h·c)) = (−1, −2).
    let t = lens_flare_sprite_corners(&sprite(2.0, 1.0, std::f32::consts::FRAC_PI_2), &c).expect("a quad");
    assert!(close(t[0].position[1], 20.0 + 1.0) && close(t[0].position[2], 30.0 - 2.0), "{:?}", t[0].position);
    // The control: no extent, no quad.
    assert!(lens_flare_sprite_corners(&sprite(0.0, 1.0, 0.0), &c).is_none());
    assert!(lens_flare_sprite_corners(&sprite(1.0, -1.0, 0.0), &c).is_none());
}

#[test]
fn a_sky_flare_draws_when_the_camera_sees_it() {
    let c = camera();
    let mut d = definition(0, vec![reflection(0.0, 0), reflection(0.5, 0)]);
    d.cutoff_angle = 20f32.to_radians();
    lens_flare_postprocess(&mut d);
    let sky = SkyLensFlare { light: 0, flare: flare(), direction: [1.0, 0.0, 0.0] };
    let seen = sky_flare_view_sprites(&d, &sky, 0.0, &c, 0.0, (1.0, 1.0));
    eprintln!("seen: {seen:?}");
    assert_eq!(seen.len(), 2);
    assert!(close(seen[0].position[0], 1.0 + SKY_FLARE_DISTANCE));
    // The controls: faded out, first person only, or occluded. (A sky flare
    // always faces the camera, so its angle fade is always 1.)
    assert!(sky_flare_view_sprites(&d, &sky, 0.0, &c, 1.0, (1.0, 1.0)).is_empty());
    let first = definition(flare_flags::ONLY_FIRST_PERSON, d.reflections.clone());
    assert!(sky_flare_view_sprites(&first, &sky, 0.0, &c, 0.0, (1.0, 1.0)).is_empty());
    assert!(sky_flare_view_sprites(&d, &sky, 0.0, &c, 0.0, (0.0, 0.0)).is_empty());
}

/// G-FL: `lens_flare_occlusion_callback`'s squares. The outer radius is the
/// tag's `occlusion radius`; toward the viewer moves it back along the
/// camera's forward by that radius, marker forward along the flare's
/// forward by `r·√2`; the inner square takes the inner scale (1/4 here) and
/// the same offset rule at its own radius. The controls: `no occlusion
/// test` has no square, and an inner scale of 0 has no inner square.
#[test]
fn occlusion_squares_follow_the_callback() {
    use blam_sim::render::render_lens_flares_halo2::{OCCLUSION_INNER_RADIUS_SCALES, lens_flare_occlusion_patches};
    let c = camera();
    let s = LensFlareSubmit { flare: flare(), position: [11.0, 2.0, 3.0], forward: [0.0, 0.0, 1.0], brightness: 1.0, scale: 1.0, color: [1.0; 3], radius_scale: 1.0 };
    let mut d = definition(0, vec![reflection(0.0, 0)]);
    d.occlusion_radius = 2.0;
    d.occlusion_inner_radius_scale = 2;
    let (outer, inner) = lens_flare_occlusion_patches(&d, &s, &c).expect("tested");
    assert_eq!(outer.radius, 2.0);
    assert!(close(outer.center[0], 9.0) && !outer.at_far_plane, "{outer:?}");
    let inner = inner.expect("an inner square");
    assert_eq!(inner.radius, 2.0 * OCCLUSION_INNER_RADIUS_SCALES[2]);
    assert!(close(inner.center[0], 10.5), "{inner:?}");
    d.occlusion_offset_direction = 1;
    let (outer, _) = lens_flare_occlusion_patches(&d, &s, &c).unwrap();
    // The forward packs through bytes: z (1 + 1)·128 clamps to 255 → 1.0;
    // x (0 + 1)·128 = 128 → 128/127.5 − 1 ≈ 0.004 (a hair along x).
    let up = 2.0 * std::f32::consts::SQRT_2 * (255.0 / 127.5 - 1.0);
    assert!(close(outer.center[2], 3.0 + up) && (outer.center[0] - 11.0).abs() < 0.02, "{outer:?}");
    d.occlusion_offset_direction = 2;
    assert_eq!(lens_flare_occlusion_patches(&d, &s, &c).unwrap().0.center, s.position);
    d.occlusion_inner_radius_scale = 0;
    assert!(lens_flare_occlusion_patches(&d, &s, &c).unwrap().1.is_none());
    let untested = definition(flare_flags::NO_OCCLUSION_TEST, vec![reflection(0.0, 0)]);
    assert!(lens_flare_occlusion_patches(&untested, &s, &c).is_none());
}

/// A `sun` square drops its offset and sits on the far plane; seen from
/// behind (the flare behind the eye) it is a square of no size.
#[test]
fn a_sun_square_sits_on_the_far_plane() {
    use blam_sim::render::render_lens_flares_halo2::lens_flare_occlusion_patches;
    let c = camera();
    let mut d = definition(0, vec![reflection(0.0, 0)]);
    d.occlusion_radius = 50.0;
    lens_flare_postprocess(&mut d);
    assert!(d.flags & flare_flags::SUN != 0);
    let ahead = LensFlareSubmit { flare: flare(), position: [1001.0, 2.0, 3.0], forward: [-1.0, 0.0, 0.0], brightness: 1.0, scale: 1.0, color: [1.0; 3], radius_scale: 1.0 };
    let (outer, _) = lens_flare_occlusion_patches(&d, &ahead, &c).unwrap();
    assert!(outer.at_far_plane && outer.center == ahead.position && outer.radius == 50.0, "{outer:?}");
    let behind = LensFlareSubmit { position: [-999.0, 2.0, 3.0], ..ahead };
    assert_eq!(lens_flare_occlusion_patches(&d, &behind, &c).unwrap().0.radius, 0.0);
}

/// The draw's two results: the outer share times the inner one, and the
/// outer alone; no test reads (1, 1). Fed back, a hidden flare draws no
/// sprite and a half-seen one draws at half alpha (the control: unhidden).
#[test]
fn occlusion_results_chain_and_dim_the_sprites() {
    use blam_sim::render::render_lens_flares_halo2::{lens_flare_occlusion_results, submit_view_sprites};
    assert_eq!(lens_flare_occlusion_results(None, None), (1.0, 1.0));
    assert_eq!(lens_flare_occlusion_results(Some(0.5), Some(0.5)), (0.25, 0.5));
    assert_eq!(lens_flare_occlusion_results(Some(0.5), None), (0.5, 0.5));
    let c = camera();
    let d = definition(0, vec![reflection(0.0, 0), reflection(0.0, reflection_flags::NOT_AFFECTED_BY_INNER_OCCLUSION)]);
    let s = LensFlareSubmit { flare: flare(), position: [11.0, 2.0, 3.0], forward: [-1.0, 0.0, 0.0], brightness: 1.0, scale: 1.0, color: [1.0; 3], radius_scale: 1.0 };
    let open = submit_view_sprites(&d, &s, &c, lens_flare_occlusion_results(Some(1.0), Some(1.0)));
    assert_eq!(open.len(), 2);
    assert!(submit_view_sprites(&d, &s, &c, lens_flare_occlusion_results(Some(0.0), Some(1.0))).is_empty(), "behind a wall: nothing");
    let half = submit_view_sprites(&d, &s, &c, lens_flare_occlusion_results(Some(1.0), Some(0.5)));
    assert!(close(half[0].alpha, open[0].alpha * 0.5), "the chained result dims reflection 0");
    assert!(close(half[1].alpha, open[1].alpha), "`not affected by inner occlusion` reads the outer alone");
}

/// A light's flare submit: brightness `1 − fade`, scale its value, its
/// colour, radius scale 1 (the control: a faded-out light submits
/// brightness 0, which the gate refuses).
#[test]
fn a_lights_flare_submits_its_state() {
    use blam_sim::render::render_lens_flares_halo2::light_lens_flare_submit;
    let s = light_lens_flare_submit(&flare(), [11.0, 2.0, 3.0], [-1.0, 0.0, 0.0], [1.0, 0.5, 0.25], 0.0, 1.0);
    assert_eq!((s.brightness, s.scale, s.color, s.radius_scale), (1.0, 1.0, [1.0, 0.5, 0.25], 1.0));
    let d = definition(0, vec![reflection(0.0, 0)]);
    assert!(lens_flare_accepts(&d, &s, &camera(), false));
    let out = light_lens_flare_submit(&flare(), [11.0, 2.0, 3.0], [-1.0, 0.0, 0.0], [1.0; 3], 1.0, 1.0);
    assert!(!lens_flare_accepts(&d, &out, &camera(), false));
}
