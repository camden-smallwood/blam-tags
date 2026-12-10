//! W9b's weather gates (`render_weather_halo2`):
//!
//! - the kit's `weather_system` tags read as the editor shows them (06a's
//!   `snow_light`: snow, 1024 particles; 08a's `dcr_rain_heavy`: rain, 512,
//!   its streak and opacities); a missing tag is an error (the control);
//! - 06a's clusters name a weather palette entry, and 08a's palette names
//!   `dcr_rain_heavy` (the control: ascension names none);
//! - the weights: the camera's cluster −1, another cluster the distance to
//!   the portal that joins them, 32767 without one; the near fade;
//! - the still field: every particle in the camera-space box; rain reaches
//!   `max velocity` falling (the control: with no gravity it stays slow);
//! - the corners: a sprite is a camera-facing square around the particle
//!   whose projected size is clamped to 1..64 px at 480 lines; a streak
//!   runs back along the velocity with the opacity bytes at head and tail.
//!
//! - the background plates (G-H2): 06a's `snow_heavy` plate reads as the
//!   editor shows it (the control: lockout's positions differ); the first
//!   frame's pass (`plate_still`): auto positions and scales, the forward
//!   ring, the depth blend, and what the pixel shader makes of them.
//!
//! Kit from `BLAM_TEST_H2EK` (root) through `blam_tags::test_kits`. Release
//! only.

use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::render::render_weather_halo2::{
    PLATE_AUTO_POSITION, PLATE_AUTO_SCALE, PLATE_FORWARD_MOTION, PlateCamera, WEATHER_INTENSITY_AT_LOAD, WeatherBackgroundPlate, WeatherCamera, WeatherKind,
    WeatherParticle, WeatherParticleSystem, WeatherSystem, halo2_cluster_weather, halo2_weather_system_load, opacity_byte, plate_pixel, plate_still,
    weather_cluster_weights, weather_corners, weather_fade, weather_field,
};
use blam_sim::scenario::scenario_zone_state::level_load;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::tag_files::{KitFolder, TagRef};
use blam_sim::visibility::visibility_collection::{BspPortals, ClusterPortals, Portal, PortalFlags, PortalGraph};
use blam_tags::game::GameId;
use blam_tags::math::{RealPlane3d, RealPoint3d};
use blam_tags::test_kits::{definitions_root, kit_tags};

fn weather(path: &str) -> TagRef {
    TagRef { group: "weather_system".to_owned(), path: path.to_owned() }
}

#[test]
fn kit_weather_systems_read() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let mut kit = KitFolder::new(GameId::Halo2, tags, definitions_root());
    let snow = halo2_weather_system_load(&mut kit, &weather("scenarios\\solo\\06a_sentinelwalls\\snow_light")).expect("snow_light");
    eprintln!("snow_light: {snow:?}");
    assert_eq!(snow.systems.len(), 1);
    let s = &snow.systems[0];
    assert_eq!((s.kind, s.max_particles, s.view_box, s.max_velocity), (WeatherKind::Snow, 1024, [5.0; 3], 0.9));
    assert!(s.sprites.as_ref().is_some_and(|r| r.path.eq_ignore_ascii_case("scenarios\\bitmaps\\solo\\sentinelhq\\snow_flake_dark")));
    assert_eq!((snow.gravity, snow.fade_radius, snow.plates), (9.8, 3.0, 1));
    assert_eq!(snow.turbulence_scale, [1.0, 1.0, 0.0]);
    let rain = halo2_weather_system_load(&mut kit, &weather("scenarios\\solo\\08a_deltacliffs\\dcr_rain_heavy")).expect("dcr_rain_heavy");
    let r = &rain.systems[0];
    assert_eq!((r.kind, r.max_particles, r.max_velocity, r.opacity, r.rain_streak_scale, r.rain_line_width), (WeatherKind::Rain, 512, 4.0, (0.03, 0.05), 0.5, 0.75));
    assert!(r.kind.streaks() && !s.kind.streaks());
    assert!(halo2_weather_system_load(&mut kit, &weather("scenarios\\solo\\08a_deltacliffs\\no_such_weather")).is_err());
}

#[test]
fn kit_levels_name_their_weather() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let mut kit = KitFolder::new(GameId::Halo2, tags, definitions_root());
    let mut named = |path: &str| -> Vec<String> {
        let level = level_load(&mut kit, path, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{path}: {e:?}"));
        let mut out = Vec::new();
        for b in &level.bsps {
            for c in 0..b.structure.clusters.len() as u16 {
                if let Some(entry) = halo2_cluster_weather(&level, b.index, c).and_then(|i| level.scenario.weather_palette.get(i))
                    && !entry.path.is_empty()
                    && !out.contains(&entry.path)
                {
                    out.push(entry.path.clone());
                }
            }
        }
        eprintln!("{path}: weather {out:?} (palette {:?})", level.scenario.weather_palette);
        out
    };
    let snow = named("scenarios\\solo\\06a_sentinelwalls\\06a_sentinelwalls");
    assert!(snow.iter().any(|p| p.to_ascii_lowercase().contains("snow")), "{snow:?}");
    let rain = named("scenarios\\solo\\08a_deltacliffs\\08a_deltacliffs");
    assert!(rain.iter().any(|p| p.eq_ignore_ascii_case("scenarios\\solo\\08a_deltacliffs\\dcr_rain_heavy")), "{rain:?}");
    // The control: ascension's clusters name no weather.
    assert!(named("scenarios\\multi\\ascension\\ascension").is_empty());
}

fn graph() -> PortalGraph {
    let portal = Portal {
        back: 0,
        front: 1,
        plane: RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: 10.0 },
        vertices: Vec::new(),
        flags: PortalFlags::default(),
        centroid: RealPoint3d { x: 10.0, y: 0.0, z: 0.0 },
        radius: 1.0,
    };
    let cluster = |portals: Vec<u16>| ClusterPortals { portals, ..ClusterPortals::default() };
    PortalGraph { bsps: vec![BspPortals { index: 0, portals: vec![portal], clusters: vec![cluster(vec![0]), cluster(vec![0]), cluster(Vec::new())], ..BspPortals::default() }], ..PortalGraph::default() }
}

#[test]
fn weights_follow_the_camera_cluster_and_its_portals() {
    let c = |cluster| ClusterReference { bsp: 0, cluster };
    let weather_of = |r: ClusterReference| Some(r.cluster as usize);
    let out = weather_cluster_weights(&graph(), c(0), [7.0, 0.0, 0.0], &[c(0), c(1), c(2)], &weather_of);
    assert_eq!(out, vec![(0, -1.0), (1, 3.0), (2, 32767.0)]);
    // Two clusters naming one entry keep the smaller weight.
    let shared = weather_cluster_weights(&graph(), c(0), [7.0, 0.0, 0.0], &[c(1), c(0)], &|_| Some(4));
    assert_eq!(shared, vec![(4, -1.0)]);
    // No weather, nothing drawn (the control).
    assert!(weather_cluster_weights(&graph(), c(0), [7.0, 0.0, 0.0], &[c(0), c(1)], &|_| None).is_empty());
    assert_eq!(weather_fade(-1.0, 3.0), 1.0);
    assert_eq!(weather_fade(1.5, 3.0), 0.5);
    assert_eq!(weather_fade(5.0, 3.0), 0.0);
}

fn rain() -> (WeatherSystem, WeatherParticleSystem) {
    let system = WeatherParticleSystem {
        view_box: [5.0, 5.0, 5.0],
        max_velocity: 4.0,
        mass: (0.5, 1.0),
        size: (0.005, 0.007),
        max_particles: 64,
        kind: WeatherKind::Rain,
        opacity: (0.03, 0.05),
        rain_streak_scale: 0.5,
        rain_line_width: 0.75,
        ..WeatherParticleSystem::default()
    };
    (WeatherSystem { turbulence_scale: [0.5, 0.5, 0.0], turbulence_rate: 1.0, gravity: 9.8, ..WeatherSystem::default() }, system)
}

#[test]
fn the_still_field_fills_the_box_and_falls() {
    let (weather, system) = rain();
    let field = weather_field(&weather, &system, 1);
    assert_eq!(field.len(), 64);
    for p in &field {
        assert!(p.camera[0].abs() <= 2.5 && p.camera[1].abs() <= 2.5 && p.camera[2] <= 0.0 && p.camera[2] >= -5.0, "{p:?}");
        let speed = p.velocity.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((speed - 4.0).abs() < 1e-3 && p.velocity[2] < -3.5, "terminal fall: {p:?}");
    }
    assert_eq!(weather_field(&weather, &system, 1), field, "the same seed, the same field");
    assert_ne!(weather_field(&weather, &system, 2), field);
    // The control: no gravity, no turbulence: it keeps its spawn velocity (0).
    let calm = WeatherSystem { gravity: 0.0, turbulence_scale: [0.0; 3], ..weather };
    assert!(weather_field(&calm, &system, 1).iter().all(|p| p.velocity == [0.0; 3]));
}

fn camera() -> WeatherCamera {
    // Looking down +x, up +z, a 90° vertical fov at 480 lines.
    WeatherCamera { position: [0.0; 3], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], pixel_scale: 240.0, height: 480.0, frustum_height: 2.0 }
}

#[test]
fn sprites_face_the_camera_and_clamp_their_size() {
    let snow = WeatherParticleSystem { kind: WeatherKind::Snow, size: (0.01, 0.01), ..WeatherParticleSystem::default() };
    let at = |depth: f32| WeatherParticle { camera: [0.0, 0.0, -depth], velocity: [0.0; 3], size: 0.01 };
    let corners = weather_corners(&snow, &[at(2.0)], &camera(), 1.0);
    assert_eq!(corners.len(), 6);
    // The centre at 2 wu ahead; every corner in the plane x = 2.
    assert!(corners.iter().all(|c| (c.position[0] - 2.0).abs() < 1e-5), "{corners:?}");
    // r = (2·0.5/480)·0.01·1000 = 0.0208; at 2 wu that projects to 5 px:
    // inside 1..64, kept.
    let r = (corners[1].position[1] - corners[0].position[1]).abs() * 0.5;
    assert!((r - 0.020_833).abs() < 1e-4, "{r}");
    assert_eq!((corners[0].uv, corners[4].uv), ([0.0, 0.0], [1.0, 1.0]));
    // Far away the sprite is held at 1 px: its world size grows with depth.
    let far = weather_corners(&snow, &[at(100.0)], &camera(), 1.0);
    let r_far = (far[1].position[1] - far[0].position[1]).abs() * 0.5;
    assert!((2.0 * r_far * 240.0 / 100.0 - 1.0).abs() < 1e-3, "1 px: {r_far}");
    // A particle 0.1 wu from the camera fades by d²/0.04 (the control: one
    // further away is opaque).
    let near = weather_corners(&snow, &[WeatherParticle { camera: [0.0, 0.0, -0.1], velocity: [0.0; 3], size: 0.01 }], &camera(), 1.0);
    assert_eq!(near[0].color[3], opacity_byte(0.25));
    assert_eq!(corners[0].color[3], 1.0);
}

#[test]
fn streaks_run_back_along_the_velocity() {
    let (_, system) = rain();
    let particle = WeatherParticle { camera: [0.0, 0.0, -2.0], velocity: [0.0, 0.0, -4.0], size: 0.006 };
    let corners = weather_corners(&system, &[particle], &camera(), 1.0);
    assert_eq!(corners.len(), 6);
    // Head at z 0, tail 4·0.5/30 above it.
    let tail_z = 4.0 * 0.5 / 30.0;
    assert!(corners[0].position[2].abs() < 1e-5 && (corners[2].position[2] - tail_z).abs() < 1e-5, "{corners:?}");
    assert_eq!(corners[0].color[3], opacity_byte(0.03));
    assert_eq!(corners[2].color[3], opacity_byte(0.05));
    assert_ne!(opacity_byte(0.03), opacity_byte(0.05));
    // The width: 0.75 px is under 1 px, so 1 px: at 2 wu, 1/120 wu wide.
    let width = (corners[1].position[1] - corners[0].position[1]).abs();
    assert!((width - 2.0 / 240.0).abs() < 1e-5, "{width}");
}

#[test]
fn kit_background_plates_read() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let mut kit = KitFolder::new(GameId::Halo2, tags, definitions_root());
    let heavy = halo2_weather_system_load(&mut kit, &weather("scenarios\\solo\\06a_sentinelwalls\\snow_heavy")).expect("snow_heavy");
    eprintln!("snow_heavy plates: {:?}", heavy.background_plates);
    assert_eq!((heavy.plates, heavy.background_plates.len()), (1, 1));
    let p = &heavy.background_plates[0];
    let names: Vec<String> = p.textures.iter().map(|t| t.as_ref().map(|r| r.path.to_ascii_lowercase()).unwrap_or_default()).collect();
    assert_eq!(names, ["scenarios\\bitmaps\\solo\\sentinelhq\\snow_a_4", "scenarios\\bitmaps\\solo\\sentinelhq\\snow_a_4", "scenarios\\bitmaps\\solo\\sentinelhq\\snow_c_4"]);
    assert_eq!((p.positions, p.texture_scale, p.plate_z, p.depth_blend_z), ([0.5, 0.6, 0.1], [0.3, 0.2, 0.03], (5.0, 50.0), (10.0, 60.0)));
    assert_eq!((p.opacity, p.flags, p.mass), ([1.0; 3], PLATE_AUTO_POSITION | PLATE_AUTO_SCALE, [5.0, 30.0, 50.0]));
    assert!(p.tint[0].iter().zip([0.329_412f32, 0.333_333, 0.403_922]).all(|(a, b)| (a - b).abs() < 1e-5), "{:?}", p.tint);
    assert_eq!(p.move_speed[0], [0.0, 0.0, -7.0]);
    // The control: lockout's plate scales differ.
    let lockout = halo2_weather_system_load(&mut kit, &weather("scenarios\\multi\\lockout\\lockout")).expect("lockout");
    assert_eq!(lockout.background_plates[0].texture_scale, [0.1, 0.08, 0.01]);
    // A system with none reads none (swamp_light_rain).
    let swamp = halo2_weather_system_load(&mut kit, &weather("scenarios\\multi\\backwash\\swamp_light_rain")).expect("swamp_light_rain");
    assert!(swamp.background_plates.is_empty());
}

fn plate(flags: u32) -> WeatherBackgroundPlate {
    WeatherBackgroundPlate {
        positions: [0.5, 0.6, 0.1],
        texture_scale: [0.3, 0.2, 0.03],
        plate_z: (5.0, 50.0),
        depth_blend_z: (10.0, 60.0),
        opacity: [1.0, 0.5, 0.25],
        flags,
        tint: [[0.5, 2.0, -1.0], [0.0; 3], [0.0; 3]],
        ..WeatherBackgroundPlate::default()
    }
}

fn plate_camera(position: [f32; 3]) -> PlateCamera {
    PlateCamera { position, forward: [1.0, 0.0, 0.0], frustum_height: 2.0, z_far: 1024.0 }
}

#[test]
fn plates_place_and_scale_themselves() {
    let still = plate_still(&plate(PLATE_AUTO_POSITION | PLATE_AUTO_SCALE), &plate_camera([3.0, 1.0, 2.0]), WEATHER_INTENSITY_AT_LOAD);
    // 0.25/0.5/0.75 of 5..50; the scale × 2·tan(fovy/2)·d (here 2·d).
    assert_eq!(still.distance, [16.25, 27.5, 38.75]);
    assert!((still.uv_scale[0] - 0.3 * 2.0 * 16.25).abs() < 1e-4 && (still.uv_scale[2] - 0.03 * 2.0 * 38.75).abs() < 1e-4, "{:?}", still.uv_scale);
    assert_eq!(still.uv_offset, [[0.0; 2]; 3], "the first frame scrolls nothing");
    // Tint colour 0, clamped, in every row; opacity × intensity in `.x`.
    assert_eq!(still.tint_colors, [[0.5, 1.0, 0.0, 1.0]; 3]);
    assert_eq!(still.dot_factors.map(|r| r[0]), [1.0, 0.5, 0.25]);
    assert_eq!(still.depth, [1024.0 / 50.0, 0.0, -0.2]);
    // The control: no flags: the tag's positions and scales, untouched.
    let plain = plate_still(&plate(0), &plate_camera([3.0, 1.0, 2.0]), WEATHER_INTENSITY_AT_LOAD);
    assert!(plain.distance.iter().zip([27.5f32, 32.0, 9.5]).all(|(a, b)| (a - b).abs() < 1e-4), "{:?}", plain.distance);
    assert_eq!(plain.uv_scale, [0.3, 0.2, 0.03]);
    // Intensity 0 (a scripted fade-out) draws nothing.
    assert_eq!(plate_still(&plate(0), &plate_camera([0.0; 3]), 0.0).dot_factors.map(|r| r[0]), [0.0; 3]);
}

#[test]
fn the_forward_ring_turns_with_the_camera() {
    let flags = PLATE_FORWARD_MOTION | PLATE_AUTO_POSITION;
    // At the origin the ring sits still: 0.25 → (1 − 0.5²)·1, 0.5 → 1, 0.75 → 0.75.
    let still = plate_still(&plate(flags), &plate_camera([0.0; 3]), 1.0);
    assert_eq!(still.opacity, [0.75, 0.5, 0.75 * 0.25]);
    assert_eq!(still.distance, [16.25, 27.5, 38.75]);
    // 0.3 of the ring ahead (13.5 wu down +x): 0.25 wraps to 0.95, 0.5 → 0.2, 0.75 → 0.45.
    let turned = plate_still(&plate(flags), &plate_camera([13.5, 0.0, 0.0]), 1.0);
    let expect = [0.95f32, 0.2, 0.45];
    for (i, p) in expect.iter().enumerate() {
        assert!((turned.distance[i] - (p * 45.0 + 5.0)).abs() < 1e-3, "{i}: {:?}", turned.distance);
    }
    let s = |p: f32| 1.0 - (2.0 * p - 1.0) * (2.0 * p - 1.0);
    assert!((turned.opacity[0] - s(0.95)).abs() < 1e-4 && (turned.opacity[1] - 0.5 * s(0.2)).abs() < 1e-4, "{:?}", turned.opacity);
    // Behind the origin the fraction wraps up from below 0 the same way.
    let behind = plate_still(&plate(flags), &plate_camera([-31.5, 0.0, 0.0]), 1.0);
    assert!((behind.distance[1] - turned.distance[1]).abs() < 1e-3, "{:?} vs {:?}", behind.distance, turned.distance);
    // The control: sideways motion does not turn it.
    assert_eq!(plate_still(&plate(flags), &plate_camera([0.0, 13.5, 7.0]), 1.0).distance, still.distance);
}

#[test]
fn the_plate_pixel_fades_in_with_depth() {
    let still = plate_still(&plate(0), &plate_camera([0.0; 3]), 1.0);
    let digits = |world: f32| {
        let d = world / 1024.0;
        [(d * 256.0).floor() / 256.0, ((d * 65536.0).floor() / 256.0).fract(), ((d * 16_777_216.0).floor() / 256.0).fract()]
    };
    // Past the blend's far bound the plate is whole: 1 − (1 − 1)(…) = 1.
    let far = plate_pixel(&still, digits(100.0), [1.0, 0.0, 0.0]);
    assert!((far[3] - 1.0).abs() < 1e-4 && (far[0] - 0.5).abs() < 1e-4 && far[2] == 0.0, "{far:?}");
    // Half-way through the blend (35 wu) half of it; nearer than 10 wu none.
    let mid = plate_pixel(&still, digits(35.0), [1.0, 0.0, 0.0]);
    assert!((mid[3] - 0.5).abs() < 1e-3, "{mid:?}");
    assert_eq!(plate_pixel(&still, digits(5.0), [1.0, 1.0, 1.0])[3], 0.0);
    // Masks combine as 1 − Π(1 − m·f): 1 − 0.5·0.75 with masks 0, 1, 1.
    let both = plate_pixel(&still, digits(100.0), [0.0, 1.0, 1.0]);
    assert!((both[3] - (1.0 - 0.5 * 0.75)).abs() < 1e-4, "{both:?}");
    // The control: empty masks draw nothing anywhere.
    assert_eq!(plate_pixel(&still, digits(100.0), [0.0; 3]), [0.0; 4]);
}
