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
//! Kit from `BLAM_TEST_H2EK` (root) through `blam_tags::test_kits`. Release
//! only.

use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::render::render_weather_halo2::{
    WeatherCamera, WeatherKind, WeatherParticle, WeatherParticleSystem, WeatherSystem, halo2_cluster_weather, halo2_weather_system_load, opacity_byte,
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
