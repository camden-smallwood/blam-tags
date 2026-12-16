//! W9's patchy fog gates (`render_patchy_fog_halo2`):
//!
//! - the kit's `patchy_fog` tags read as the editor shows them (needle's
//!   water, africa's `separate layer depths`), with the noise map's image
//!   count; a missing tag is an error (the control);
//! - the animation: a camera at rest keeps its layers' offsets (the
//!   strafe term is the camera's motion), the noise frames advance with time,
//!   a camera rising by one layer spacing moves the base layer by one (the
//!   control: zoom multiplier 0 keeps it), the four layers sit at quarter
//!   depths with the game's opacity curve;
//! - the layer pass's coordinate is the rows' formula at every corner;
//! - the planar fog's own block blends in by the eye's depth (the control:
//!   an eye above `min depth fraction` leaves the gather's values).
//!
//! Kit from `BLAM_TEST_H2EK` (root) through `blam_tags::test_kits`. Release
//! only.

#![allow(clippy::needless_range_loop)]

use blam_sim::render::render_patchy_fog_halo2::{
    Frame, PatchyFogDefinition, PatchyFogState, PatchyFogView, halo2_patchy_fog_load, patchy_fog_draws, render_patchy_fog,
};
use blam_sim::scenario::scenario_fog_halo2::{Halo2FogLevel, Halo2RenderFog, PatchyFog, PlanarFog};
use blam_sim::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

fn reference(path: &str) -> TagReference {
    TagReference { group: Some(u32::from_be_bytes(*b"fpch")), path: path.to_owned() }
}

#[test]
fn kit_patchy_fog_tags_read() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
    let needle = halo2_patchy_fog_load(&kit, &reference("scenarios\\multi\\needle\\water")).expect("needle's patchy fog");
    eprintln!("needle water: {needle:?}");
    assert_eq!((needle.noise_map_scale, needle.strafing_multiplier, needle.zoom_multiplier, needle.rotation_multiplier), (2.0, 1.0, 1.0, 0.0));
    assert_eq!((needle.animation_period, needle.noise_vertical_scale_forward, needle.noise_vertical_scale_up), (60.0, 0.0, 1.0));
    assert!(needle.noise_map.as_ref().is_some_and(|map| map.path.eq_ignore_ascii_case("scenarios\\bitmaps\\solo\\earthcity\\nm\\bridge_fog")), "{:?}", needle.noise_map);
    assert!(needle.noise_images >= 1, "the noise map's images");
    assert!(!needle.separate_layer_depths && !needle.sort_behind_transparents);
    let africa = halo2_patchy_fog_load(&kit, &reference("scenarios\\skies\\solo\\earthcity\\cinematic_newmombasa\\africa")).expect("africa");
    assert!(africa.separate_layer_depths && !africa.sort_behind_transparents, "flags 0x0001");
    assert_eq!(africa.wind_constant_velocity, [0.0, 0.05, 0.0]);
    // The control: a tag that is not there.
    assert!(halo2_patchy_fog_load(&kit, &reference("scenarios\\multi\\needle\\no_such_fog")).is_err());
}

fn definition() -> PatchyFogDefinition {
    PatchyFogDefinition {
        noise_map_scale: 2.0,
        noise_images: 5,
        animation_period: 10.0,
        strafing_multiplier: 1.0,
        zoom_multiplier: 1.0,
        noise_vertical_scale_forward: 1.0,
        noise_vertical_scale_up: 1.0,
        noise_opacity_scale_up: 1.0,
        ..PatchyFogDefinition::default()
    }
}

fn view(camera: Frame, time: f32) -> PatchyFogView {
    PatchyFogView { camera, forward_z: 0.0, time, z_near: 1.0, frustum_right: 1.0, aspect: 0.75, near: 2.0, far: 42.0 }
}

#[test]
fn a_camera_at_rest_keeps_its_offsets_and_time_animates_the_frames() {
    let def = definition();
    let mut state = PatchyFogState::default();
    let first = state.update(&def, &view(Frame::default(), 1.0));
    let offsets = state.offsets;
    let second = state.update(&def, &view(Frame::default(), 3.5));
    assert_eq!(state.offsets, offsets, "no camera motion, no strafe");
    assert_eq!(first.layers.map(|l| l.rows[0][3]), second.layers.map(|l| l.rows[0][3]));
    // Frames: x = 5·phase + t/10; layer 0 at t = 1 is frame 0, t 0.1.
    assert_eq!(first.layers[0].frame, 0);
    assert!((first.layers[0].t - 0.1).abs() < 1e-5 && (second.layers[0].t - 0.35).abs() < 1e-5);
    assert_ne!(first.layers.map(|l| l.constant), second.layers.map(|l| l.constant), "the sub-frame weights move with time");
    // A strafe moves the offsets (the control of the first assertion).
    let moved = Frame { position: [0.0, 3.0, 0.0], ..Frame::default() };
    state.update(&def, &view(moved, 4.0));
    assert_ne!(state.offsets, offsets);
}

#[test]
fn rising_one_spacing_moves_the_base_layer() {
    let def = definition();
    let mut state = PatchyFogState::default();
    state.update(&def, &view(Frame::default(), 0.0));
    assert_eq!(state.base_layer, 0);
    // Spacing (42 − 2)/4 = 10: rising 10 wu takes the fraction to −1.
    let up = Frame { position: [0.0, 0.0, 10.0], ..Frame::default() };
    state.update(&def, &view(up, 0.0));
    assert_eq!(state.base_layer, 1);
    assert!(state.base_z_fraction.abs() < 1e-5);
    // The control: no zoom multiplier, no change.
    let still = PatchyFogDefinition { zoom_multiplier: 0.0, ..definition() };
    let mut state = PatchyFogState::default();
    state.update(&still, &view(Frame::default(), 0.0));
    state.update(&still, &view(up, 0.0));
    assert_eq!(state.base_layer, 0);
}

#[test]
fn the_layers_sit_at_quarter_depths_with_the_games_opacity() {
    let def = PatchyFogDefinition { animation_period: 0.0, ..definition() };
    let mut state = PatchyFogState::default();
    let layers = state.update(&def, &view(Frame::default(), 0.0));
    let depths = layers.layer_depths();
    assert!(depths.iter().zip([0.0, 0.25, 0.5, 0.75]).all(|(d, e)| (d - e).abs() < 1e-6), "{depths:?}");
    // Period 0: (0, opacity, 0, zn); opacity (1 − |2zn − 1|³)².
    for (n, zn) in [0.0f32, 0.25, 0.5, 0.75].into_iter().enumerate() {
        let expected = (1.0 - (2.0 * zn - 1.0).abs().powi(3)).powi(2);
        let c = layers.layers[n].constant;
        assert!(c[0] == 0.0 && c[2] == 0.0 && (c[1] - expected).abs() < 1e-5, "{n}: {c:?}");
    }
    // Each layer's frame is its own index with no period.
    assert_eq!(layers.layers.map(|l| l.frame), [0, 1, 2, 3]);
    // The coordinate is the rows' formula at every corner.
    for i in 0..4 {
        let (a, b, k) = layers.texcoord(i);
        let [r0, r1] = layers.layers[i].rows;
        for c in [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]] {
            let (x, y) = (2.0 * c[0] - 1.0, 1.0 - 2.0 * c[1]);
            let u = x * r0[0] + y * r0[1] * layers.vertical_scale + r0[3];
            let v = x * r1[0] + y * r1[1] * layers.vertical_scale + r1[3];
            assert!((a[0] * c[0] + b[0] * c[1] + k[0] - u).abs() < 1e-5 && (a[1] * c[0] + b[1] * c[1] + k[1] - v).abs() < 1e-5);
        }
    }
    // Far ≤ near: the layers stay as they were.
    let kept = state.update(&def, &PatchyFogView { near: 5.0, far: 5.0, ..view(Frame::default(), 1.0) });
    assert_eq!(kept.layers, layers.layers);
}

#[test]
fn the_planar_fogs_block_blends_in_by_eye_depth() {
    let planar_tag = TagReference { group: Some(u32::from_be_bytes(*b"fog ")), path: "fogs\\water".to_owned() };
    let block = PatchyFog { color: [1.0, 0.0, 0.0], density: (0.0, 1.0), distance: (0.0, 20.0), tag: Some(reference("fogs\\under")) };
    let level = Halo2FogLevel {
        planar_palette: vec![Some(PlanarFog { tag: planar_tag.clone(), patchy: Some((block, 0.5)), ..PlanarFog::default() })],
        ..Halo2FogLevel::default()
    };
    let mut fog = Halo2RenderFog { patchy: PatchyFog { color: [0.0, 0.0, 1.0], density: (0.0, 0.5), distance: (0.0, 10.0), tag: None }, ..Halo2RenderFog::default() };
    fog.planar.tag = Some(planar_tag);
    fog.planar.eye_density = 0.75;
    // t = (0.75 − 0.5)/(1 − 0.5) = 0.5.
    let out = render_patchy_fog(&fog, &level);
    assert_eq!(out.color, [0.5, 0.0, 0.5]);
    assert_eq!((out.density, out.distance), ((0.0, 0.75), (0.0, 15.0)));
    assert_eq!(out.tag, Some(reference("fogs\\under")), "the block's tag when the gather named none");
    assert!(patchy_fog_draws(&out));
    // The control: an eye under the minimum fraction keeps the gather's.
    fog.planar.eye_density = 0.4;
    assert_eq!(render_patchy_fog(&fog, &level), fog.patchy);
    assert!(!patchy_fog_draws(&fog.patchy), "no tag, nothing drawn");
}

/// The game's camera for the update: `world_to_view` of an eye at `eye`
/// looking `yaw` radians left of +x, rolled `roll` (view space: x right,
/// y up, z back).
fn world_to_view(yaw: f32, roll: f32, eye: [f32; 3]) -> Frame {
    let (sy, cy) = yaw.sin_cos();
    let forward = [cy, sy, 0.0];
    let right0 = [sy, -cy, 0.0];
    let up0 = [0.0, 0.0, 1.0];
    let (sr, cr) = roll.sin_cos();
    let right = [0, 1, 2].map(|k| right0[k] * cr + up0[k] * sr);
    let up = [0, 1, 2].map(|k| up0[k] * cr - right0[k] * sr);
    Frame { forward: right, left: up, up: forward.map(|x| -x), position: eye }.inverse()
}

/// The noise turns with the camera's roll, not its yaw (colossus: the
/// haze outside a window turned as the camera turned). In view space a
/// yaw leaves the right axis in the view's x–y plane only through roll:
/// `atan2(R·x̂)` is 0 for a yaw and the roll for a roll. The must-fail
/// control is the old camera (the camera-to-world frame, forward, left,
/// up), whose `R` is the turn in world space: a yaw turns the noise.
#[test]
fn the_noise_turns_with_the_roll_not_the_yaw() {
    let def = PatchyFogDefinition { rotation_multiplier: 1.0, ..definition() };
    let eye = [3.0, -2.0, 1.0];
    let turn = |from: Frame, to: Frame| {
        let mut state = PatchyFogState::default();
        state.update(&def, &view(from, 0.0));
        let before = state.angle;
        state.update(&def, &view(to, 0.0));
        state.angle - before
    };
    let yawed = turn(world_to_view(0.2, 0.0, eye), world_to_view(0.5, 0.0, eye));
    assert!(yawed.abs() < 1e-5, "a yaw turns nothing: {yawed}");
    let rolled = turn(world_to_view(0.2, 0.0, eye), world_to_view(0.2, 0.25, eye));
    assert!((rolled.abs() - 0.25).abs() < 1e-4, "a roll turns the noise by the roll: {rolled}");
    // The control: the camera-to-world frame in Halo's axes.
    let halo = |yaw: f32| {
        let (sy, cy) = yaw.sin_cos();
        Frame { forward: [cy, sy, 0.0], left: [-sy, cy, 0.0], up: [0.0, 0.0, 1.0], position: eye }
    };
    let old = turn(halo(0.2), halo(0.5));
    assert!((old.abs() - 0.3).abs() < 1e-4, "control: the old frame turned the noise by the yaw: {old}");
}
