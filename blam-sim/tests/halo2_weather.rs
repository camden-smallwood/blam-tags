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
//! - the live field (`M 0x6ACD90`): particles stay in the world as the
//!   camera turns (the control: the still corners, screen-locked, rebuilt
//!   from the turned camera, move with it), those the turned box leaves wrap
//!   into it; with time they fall (the control: no time, no fall).
//! - the live plates (`sub_6AC660`): a turn scrolls a plate by the world's
//!   slide at its distance, the fall scrolls it down, the first frame is the
//!   still (the control: the still scrolls nothing whatever the camera).
//! - the wind (`sub_6D25B0`, `sub_6D2900`): the primary wind runs along
//!   its heading/pitch at min..max strength, the gust inside its cone; a
//!   windless model blows nothing (the control); live flakes drift with it.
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
    PLATE_AUTO_POSITION, PLATE_AUTO_SCALE, PLATE_FORWARD_MOTION, PlateCamera, PlateLive, WEATHER_INTENSITY_AT_LOAD, WeatherBackgroundPlate, WeatherCamera, WeatherKind,
    WeatherLive, WeatherParticle, WeatherParticleSystem, WeatherSystem, WeatherWind, WindModel, WindState, TagWind, halo2_cluster_weather, halo2_weather_system_load, opacity_byte, plate_pixel, plate_still,
    weather_camera_to_world, weather_cluster_weights, weather_corners, weather_fade, weather_field, weather_world_to_camera, weather_wrap,
};
use blam_sim::scenario::scenario_zone_state::level_load;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;
use blam_sim::visibility::visibility_collection::{BspPortals, ClusterPortals, Portal, PortalFlags, PortalGraph};
use blam_tags::game::GameId;
use blam_tags::math::{RealPlane3d, RealPoint3d};
use blam_tags::test_kits::{definitions_root, kit_tags};

fn weather(path: &str) -> TagReference {
    TagReference { group: Some(u32::from_be_bytes(*b"weat")), path: path.to_owned() }
}

#[test]
fn kit_weather_systems_read() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
    let snow = halo2_weather_system_load(&kit, &weather("scenarios\\solo\\06a_sentinelwalls\\snow_light")).expect("snow_light");
    eprintln!("snow_light: {snow:?}");
    assert_eq!(snow.systems.len(), 1);
    let s = &snow.systems[0];
    assert_eq!((s.kind, s.max_particles, s.view_box, s.max_velocity), (WeatherKind::Snow, 1024, [5.0; 3], 0.9));
    assert!(s.sprites.as_ref().is_some_and(|r| r.path.eq_ignore_ascii_case("scenarios\\bitmaps\\solo\\sentinelhq\\snow_flake_dark")));
    assert_eq!((snow.gravity, snow.fade_radius, snow.plates), (9.8, 3.0, 1));
    assert_eq!(snow.turbulence_scale, [1.0, 1.0, 0.0]);
    // 06a's snow_heavy wind model as the editor shows it (the names hold
    // `/`; read by name, not as a path).
    let heavy = halo2_weather_system_load(&kit, &weather("scenarios\\solo\\06a_sentinelwalls\\snow_heavy")).expect("snow_heavy");
    let m = heavy.systems[0].wind.model;
    assert_eq!((m.primary, m.primary_min_strength, m.gust, m.gust_cone_angle), ([0.0, 180.0, 10.0], 1.0, [10.0, 10.0, 10.0], 0.5), "{m:?}");
    assert_eq!(heavy.background_plates[0].wind, heavy.systems[0].wind);
    let rain = halo2_weather_system_load(&kit, &weather("scenarios\\solo\\08a_deltacliffs\\dcr_rain_heavy")).expect("dcr_rain_heavy");
    let r = &rain.systems[0];
    assert_eq!((r.kind, r.max_particles, r.max_velocity, r.opacity, r.rain_streak_scale, r.rain_line_width), (WeatherKind::Rain, 512, 4.0, (0.03, 0.05), 0.5, 0.75));
    assert!(r.kind.streaks() && !s.kind.streaks());
    assert!(halo2_weather_system_load(&kit, &weather("scenarios\\solo\\08a_deltacliffs\\no_such_weather")).is_err());
}

#[test]
fn kit_levels_name_their_weather() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
    let named = |path: &str| -> Vec<String> {
        let level = level_load(&kit, path, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{path}: {e:?}"));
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
    let kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
    let heavy = halo2_weather_system_load(&kit, &weather("scenarios\\solo\\06a_sentinelwalls\\snow_heavy")).expect("snow_heavy");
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
    let lockout = halo2_weather_system_load(&kit, &weather("scenarios\\multi\\lockout\\lockout")).expect("lockout");
    assert_eq!(lockout.background_plates[0].texture_scale, [0.1, 0.08, 0.01]);
    // A system with none reads none (swamp_light_rain).
    let swamp = halo2_weather_system_load(&kit, &weather("scenarios\\multi\\backwash\\swamp_light_rain")).expect("swamp_light_rain");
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
    PlateCamera { position, forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], frustum_height: 2.0, z_far: 1024.0 }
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

/// A snow system as 06b's (small box so a turn leaves some particles out).
fn snow() -> (WeatherSystem, WeatherParticleSystem) {
    let wind = WeatherWind { turbulence_scale: [0.2, 0.2, 0.0], turbulence_rate: 1.0, gravity: 1.0, ..WeatherWind::default() };
    let system = WeatherParticleSystem {
        view_box: [6.0, 6.0, 6.0],
        max_velocity: 1.0,
        mass: (0.5, 1.0),
        size: (0.01, 0.02),
        max_particles: 256,
        kind: WeatherKind::Snow,
        wind,
        ..WeatherParticleSystem::default()
    };
    (WeatherSystem { turbulence_scale: wind.turbulence_scale, turbulence_rate: wind.turbulence_rate, gravity: wind.gravity, ..WeatherSystem::default() }, system)
}

fn turned(yaw: f32) -> WeatherCamera {
    WeatherCamera { forward: [yaw.cos(), yaw.sin(), 0.0], ..camera() }
}

fn inside(system: &WeatherParticleSystem, camera: &WeatherCamera, p: [f32; 3]) -> bool {
    let c = weather_world_to_camera(camera, p);
    let [w, h, d] = system.view_box;
    c[0].abs() <= w * 0.5 + 1e-3 && c[1].abs() <= h * 0.5 + 1e-3 && c[2] <= 1e-3 && c[2] >= -d - 1e-3
}

#[test]
fn the_wrap_keeps_the_box_and_round_trips() {
    let (_, system) = snow();
    let cam = turned(0.3);
    let p = [1.0, -0.5, 0.25];
    let back = weather_camera_to_world(&cam, weather_world_to_camera(&cam, p));
    assert!((0..3).all(|k| (back[k] - p[k]).abs() < 1e-5));
    // In front, inside: kept as it is.
    assert_eq!(weather_wrap(system.view_box, &cam, weather_camera_to_world(&cam, [1.0, 1.0, -2.0])), None);
    // Behind the camera: wrapped to the far side of the box.
    let w = weather_wrap(system.view_box, &cam, weather_camera_to_world(&cam, [1.0, 1.0, 1.0])).expect("behind wraps");
    let c = weather_world_to_camera(&cam, w);
    assert!((c[2] + 5.0).abs() < 1e-4 && (c[0] - 1.0).abs() < 1e-4, "{c:?}");
    // Past the right edge: to the left one.
    let c = weather_world_to_camera(&cam, weather_wrap(system.view_box, &cam, weather_camera_to_world(&cam, [3.5, 0.0, -1.0])).unwrap());
    assert!((c[0] + 2.5).abs() < 1e-4, "{c:?}");
}

#[test]
fn live_particles_stay_in_the_world_when_the_camera_turns() {
    let (weather, system) = snow();
    let field = weather_field(&weather, &system, 7);
    let first = camera();
    let mut live = WeatherLive::place(&system, &field, &first, 9);
    live.advance(&system, 0.0, &first, [0.0; 3]);
    let before = live.particles.clone();
    // Each placed particle sits where the still put it from the first camera.
    let still = weather_corners(&system, &field, &first, 1.0);
    assert_eq!(live.corners(&system, &first, 1.0), still);
    // Turn 30° (no time passes).
    let second = turned(30f32.to_radians());
    live.advance(&system, 0.0, &second, [0.0; 3]);
    let (mut kept, mut moved) = (0, 0);
    for (a, b) in before.iter().zip(&live.particles) {
        assert!(inside(&system, &second, b.world), "every particle in the turned box");
        if a.world == b.world {
            kept += 1;
        } else {
            moved += 1;
            assert!(!inside(&system, &second, a.world), "only those the turned box left wrap");
        }
    }
    eprintln!("NOTE turn 30°: {kept} kept in the world, {moved} wrapped");
    assert!(kept > 64 && moved > 0, "kept {kept} wrapped {moved}");
    // A kept particle's screen position changed (parallax): its camera-space
    // x differs by the turn; the control, the still (screen-locked) field
    // rebuilt from the turned camera, keeps its camera-space position.
    let k = before.iter().zip(&live.particles).position(|(a, b)| a.world == b.world).unwrap();
    let c0 = weather_world_to_camera(&first, before[k].world);
    let c1 = weather_world_to_camera(&second, live.particles[k].world);
    assert!((c0[0] - c1[0]).abs() > 0.05, "the kept particle moved across the screen: {c0:?} → {c1:?}");
    let locked = weather_corners(&system, &field, &second, 1.0);
    let locked_c = weather_world_to_camera(&second, locked[k * 6].position);
    let first_c = weather_world_to_camera(&first, still[k * 6].position);
    assert!((0..3).all(|i| (locked_c[i] - first_c[i]).abs() < 1e-4), "the control: the still is screen-locked");
}

#[test]
fn live_particles_fall_with_time() {
    let (weather, system) = snow();
    let field = weather_field(&weather, &system, 7);
    let cam = camera();
    let mut live = WeatherLive::place(&system, &field, &cam, 9);
    live.advance(&system, 10.0, &cam, [0.0; 3]);
    let start = live.particles.clone();
    // The control: the clock standing still moves nothing in the box.
    live.advance(&system, 10.0, &cam, [0.0; 3]);
    assert_eq!(live.particles, start);
    let ran = live.advance(&system, 10.25, &cam, [0.0; 3]);
    assert!((ran - 0.25).abs() < 1e-5);
    let mut fell = 0;
    for (a, b) in start.iter().zip(&live.particles) {
        if weather_wrap(system.view_box, &cam, a.world).is_none() && b.world[2] < a.world[2] - 0.05 {
            fell += 1;
        }
        assert!(inside(&system, &cam, b.world));
    }
    eprintln!("NOTE 0.25 s: {fell} of {} fell", start.len());
    assert!(fell > start.len() / 2, "{fell}");
}

#[test]
fn live_plates_scroll_with_the_turn_and_the_fall() {
    // 06a's snow_heavy plate: auto position and scale, falling at 7 wu/s.
    let mut p = plate(PLATE_AUTO_POSITION | PLATE_AUTO_SCALE);
    p.move_speed = [[0.0, 0.0, -7.0]; 3];
    p.mass = [5.0, 30.0, 50.0];
    p.wind = WeatherWind { turbulence_scale: [0.0; 3], turbulence_rate: 0.0, gravity: 9.8, ..WeatherWind::default() };
    let cam = plate_camera([3.0, 1.0, 2.0]);
    let mut live = PlateLive::new(&p, 3);
    let first = live.frame(&p, &cam, Some(5.0), 1.0, [0.0; 3]);
    assert_eq!(first, plate_still(&p, &cam, 1.0), "the first frame is the still");
    // A yaw of 0.1 rad to the left with no time: plate i slides right by
    // d·sin(0.1) in the turned camera (the world turns the other way).
    let yaw = 0.1f32;
    let turned = PlateCamera { forward: [yaw.cos(), yaw.sin(), 0.0], ..cam };
    let after = live.frame(&p, &turned, Some(5.0), 1.0, [0.0; 3]);
    for i in 0..3 {
        let d = first.distance[i];
        let want = -(d * yaw.sin());
        assert!((live.scroll()[i][0] - want).abs() < 1e-3 && live.scroll()[i][1].abs() < 1e-3, "{i}: {:?} want x {want}", live.scroll()[i]);
        assert!((after.uv_offset[i][0] - want * p.texture_scale[i]).abs() < 1e-3);
    }
    // The control: the still, from the turned camera, scrolls nothing.
    assert_eq!(plate_still(&p, &turned, 1.0).uv_offset, [[0.0; 2]; 3]);
    // A quarter second on: each plate falls 7·0.25 wu down the screen (the
    // clamp holds gravity at the tag's speed); x stays.
    let x = live.scroll().map(|s| s[0]);
    live.frame(&p, &turned, Some(5.25), 1.0, [0.0; 3]);
    #[allow(clippy::needless_range_loop, reason = "each layer checked against its own expected value")]
    for i in 0..3 {
        assert!((live.scroll()[i][1] + 7.0 * 0.25).abs() < 1e-3 && (live.scroll()[i][0] - x[i]).abs() < 1e-3, "{i}: {:?}", live.scroll()[i]);
    }
    // No time and no turn: nothing moves (the control for the fall).
    let held = live.scroll();
    live.frame(&p, &turned, None, 1.0, [0.0; 3]);
    assert_eq!(live.scroll(), held);
}

#[test]
fn the_wind_blows_along_its_heading_within_its_strengths() {
    // Heading π/2 (+y), pitch 0, strength 4, min 2; no gust.
    let model = WindModel { primary: [std::f32::consts::FRAC_PI_2, 0.0, 4.0], primary_rate: 1.0, primary_min_strength: 2.0, ..WindModel::default() };
    let mut random = blam_sim::math::random_math::Random(11);
    let mut wind = WindState::new(&model, &mut random);
    for _ in 0..200 {
        let w = wind.step(1.0 / 30.0, &mut random);
        let speed = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
        assert!((2.0 - 1e-4..=4.0 + 1e-4).contains(&speed) && w[1] > 0.0 && w[0].abs() < 1e-5 && w[2].abs() < 1e-5, "{w:?}");
    }
    // A gust alone (strength 3, cone 0.5 rad): within the cone around its
    // direction (heading 0, pitch 0: +x), never above its strength.
    let gust = WindModel { gust: [0.0, 0.0, 3.0], gust_direction_rate: 1.0, gust_strength_rate: 1.0, gust_cone_angle: 0.5, ..WindModel::default() };
    let mut wind = WindState::new(&gust, &mut random);
    let mut blew = false;
    for _ in 0..200 {
        let w = wind.step(1.0 / 30.0, &mut random);
        let speed = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
        assert!(speed <= 3.0 + 1e-4, "{w:?}");
        if speed > 1e-3 {
            blew = true;
            // tan(angle off +x) ≤ √2·tan(0.5) (two cone axes at once).
            let off = (w[1] * w[1] + w[2] * w[2]).sqrt() / w[0];
            assert!(w[0] > 0.0 && off <= 2f32.sqrt() * 0.5f32.tan() + 1e-4, "{w:?}");
        }
    }
    assert!(blew);
    // The control: a windless model blows nothing.
    let mut calm = WindState::new(&WindModel::default(), &mut random);
    assert_eq!(calm.step(1.0 / 30.0, &mut random), [0.0; 3]);
}

#[test]
fn live_flakes_drift_with_the_wind() {
    let (weather, mut system) = snow();
    system.wind.gravity = 0.0;
    system.wind.turbulence_scale = [0.0; 3];
    system.max_velocity = 100.0;
    let weather = WeatherSystem { gravity: 0.0, turbulence_scale: [0.0; 3], ..weather };
    let cam = camera();
    let field = weather_field(&weather, &WeatherParticleSystem { wind: WeatherWind::default(), ..system.clone() }, 7);
    let run = |system: &WeatherParticleSystem| {
        let mut live = WeatherLive::place(system, &field, &cam, 9);
        let mut wind = TagWind::new(&system.wind.model, 4);
        live.advance(system, 0.0, &cam, wind.at(Some(0.0)));
        let start = live.particles.clone();
        live.advance(system, 0.1, &cam, wind.at(Some(0.1)));
        start.iter().zip(&live.particles).map(|(a, b)| b.velocity[1] - a.velocity[1]).sum::<f32>() / start.len() as f32
    };
    // Wind along +y (heading π/2) at strength 3: every flake speeds up +y.
    system.wind.model = WindModel { primary: [std::f32::consts::FRAC_PI_2, 0.0, 3.0], primary_min_strength: 3.0, ..WindModel::default() };
    let blown = run(&system);
    // The control: no wind, no drift.
    system.wind.model = WindModel::default();
    let calm = run(&system);
    eprintln!("NOTE mean +y velocity gained in 0.1 s: wind {blown}, calm {calm}");
    assert!(blown > 0.2 && calm.abs() < 1e-6, "{blown} {calm}");
}

#[test]
fn one_tag_one_wind_per_frame() {
    // snow_heavy's wind model.
    let model = WindModel {
        primary: [0.0, 180.0, 10.0],
        primary_rate: 1.0,
        primary_min_strength: 1.0,
        gust: [10.0, 10.0, 10.0],
        gust_direction_rate: 1.0,
        gust_strength_rate: 1.0,
        gust_cone_angle: 0.5,
    };
    let mut tag = TagWind::new(&model, 21);
    // Two systems of the tag read it in one frame: the same wind, stepped
    // once (the second read is the first's).
    let mut frames = Vec::new();
    for k in 0..10 {
        let t = Some(k as f32 / 30.0);
        let a = tag.at(t);
        let b = tag.at(t);
        assert_eq!(a, b);
        frames.push(a);
    }
    // Once a frame: a second tag read once a frame gives the same sequence.
    let mut once = TagWind::new(&model, 21);
    let single: Vec<_> = (0..10).map(|k| once.at(Some(k as f32 / 30.0))).collect();
    assert_eq!(single, frames);
    assert!(frames.windows(2).any(|w| w[0] != w[1]), "it moves frame to frame");
    // A clock standing still reads the last wind, stepping nothing.
    assert_eq!(tag.at(Some(9.0 / 30.0)), frames[9]);
    assert_eq!(tag.at(None), frames[9]);
    // The control: the old per-copy stepping (each system its own state and
    // generator) gives the two systems different winds.
    let (mut ra, mut rb) = (blam_sim::math::random_math::Random(1), blam_sim::math::random_math::Random(2));
    let (mut a, mut b) = (WindState::new(&model, &mut ra), WindState::new(&model, &mut rb));
    let diverged = (0..10).any(|_| a.step(1.0 / 30.0, &mut ra) != b.step(1.0 / 30.0, &mut rb));
    assert!(diverged, "per-copy winds diverge");
}
