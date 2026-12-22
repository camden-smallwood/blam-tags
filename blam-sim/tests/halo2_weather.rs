//! Halo 2 weather through the level and tag loaders and the live simulation.

use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::render::render_weather_halo2::{
    PLATE_AUTO_POSITION, PLATE_AUTO_SCALE, PlateCamera, PlateLive, TagWind, WeatherBackgroundPlate, WeatherCamera, WeatherKind,
    WeatherLive, WeatherParticleSystem, WeatherWind, WindModel, WindState, halo2_weather_system_load, weather_cluster_weights,
};
use blam_sim::scenario::scenario_zone_state::{Level, LevelInputs};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structure_cluster_palettes::{WeatherPolyhedron, cluster_palettes, weather_polyhedra_near};
use blam_sim::tag_files::{TagKit, Tags};
use blam_sim::visibility::visibility_collection::{BspPortals, ClusterPortals, Portal, PortalFlags, PortalGraph};
use blam_tags::game::GameId;
use blam_tags::math::{RealPlane3d, RealPoint3d};
use blam_tags::tag_file_backends::TagSource;
use blam_tags::test_kits::{definitions_root, kit_tags};
use blam_tags_definitions::runtime::TagReference;

fn halo2_tags() -> Option<Tags> {
    let root = kit_tags("BLAM_TEST_H2EK")?;
    let definitions_root = definitions_root();
    let source = TagSource::LooseFolder { root, game: Some(GameId::Halo2), definitions_root: definitions_root.clone() };
    Some(TagKit::of_source(&source, &definitions_root).tags())
}

fn weather(path: &str) -> TagReference {
    TagReference { group: Some(u32::from_be_bytes(*b"weat")), path: path.to_owned() }
}

#[test]
fn kit_weather_systems_read() {
    let Some(kit) = halo2_tags() else { return };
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
    let Some(kit) = halo2_tags() else { return };
    let named = |path: &str| -> Vec<String> {
        let inputs = LevelInputs { scenario: path, selection: None, creation: CreationOptions::default(), previous: None, threads: 1 };
        let level = Level::load(&kit, &inputs).unwrap_or_else(|e| panic!("{path}: {e:?}"));
        let mut out = Vec::new();
        for b in &level.bsps {
            let structure = &b.structure.parts.palettes;
            for cluster in cluster_palettes(&level.scenario, b.index, structure).clusters {
                let rows = if cluster.source.is_some() { &level.scenario.cluster_palettes.weather } else { &structure.weather };
                if let Some(entry) = cluster.weather.and_then(|i| rows.get(i as usize)).and_then(|entry| entry.particle_system.as_ref())
                    && !out.contains(&entry.path)
                {
                    out.push(entry.path.clone());
                }
            }
        }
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
}

#[test]
fn kit_background_plates_read() {
    let Some(kit) = halo2_tags() else { return };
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

#[test]
fn live_plates_auto_place_then_scroll_with_the_fall() {
    let plate = WeatherBackgroundPlate {
        positions: [0.5, 0.6, 0.1],
        texture_scale: [0.3, 0.2, 0.03],
        plate_z: (5.0, 50.0),
        depth_blend_z: (10.0, 60.0),
        opacity: [1.0, 0.5, 0.25],
        flags: PLATE_AUTO_POSITION | PLATE_AUTO_SCALE,
        tint: [[0.5, 2.0, -1.0], [0.0; 3], [0.0; 3]],
        move_speed: [[0.0, 0.0, -7.0]; 3],
        mass: [5.0, 30.0, 50.0],
        wind: WeatherWind { gravity: 9.8, ..WeatherWind::default() },
        ..WeatherBackgroundPlate::default()
    };
    let camera = PlateCamera { position: [3.0, 1.0, 2.0], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], frustum_height: 2.0, z_far: 1024.0 };
    let mut live = PlateLive::new(&plate, 3);
    let first = live.frame(&plate, &camera, 5.0, [0.0; 3]);
    assert_eq!(first.distance, [16.25, 27.5, 38.75]);
    assert_eq!(first.uv_offset, [[0.0; 2]; 3]);
    let falling = live.frame(&plate, &camera, 5.25, [0.0; 3]);
    for (&offset, scale) in falling.uv_offset.iter().zip(plate.texture_scale) {
        assert!(offset[0].abs() < 1e-5 && (offset[1] + 7.0 * 0.25 * scale).abs() < 1e-5, "{offset:?}");
    }
    assert_eq!(live.frame(&plate, &camera, 5.25, [0.0; 3]).uv_offset, falling.uv_offset);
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
        let t = f64::from(k) / 30.0;
        let a = tag.at(t);
        let b = tag.at(t);
        assert_eq!(a, b);
        frames.push(a);
    }
    // Once a frame: a second tag read once a frame gives the same sequence.
    let mut once = TagWind::new(&model, 21);
    let single: Vec<_> = (0..10).map(|k| once.at(f64::from(k) / 30.0)).collect();
    assert_eq!(single, frames);
    assert!(frames.windows(2).any(|w| w[0] != w[1]), "it moves frame to frame");
    // A clock standing still reads the last wind, stepping nothing.
    assert_eq!(tag.at(9.0 / 30.0), frames[9]);
    // The control: the old per-copy stepping (each system its own state and
    // generator) gives the two systems different winds.
    let (mut ra, mut rb) = (blam_sim::math::random_math::Random(1), blam_sim::math::random_math::Random(2));
    let (mut a, mut b) = (WindState::new(&model, &mut ra), WindState::new(&model, &mut rb));
    let diverged = (0..10).any(|_| a.step(1.0 / 30.0, &mut ra) != b.step(1.0 / 30.0, &mut rb));
    assert!(diverged, "per-copy winds diverge");
}

#[test]
fn a_ninth_polyhedron_still_excludes_halo2_weather() {
    let camera = WeatherCamera { position: [0.0; 3], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], pixel_scale: 240.0, height: 480.0, frustum_height: 2.0 };
    let system = WeatherParticleSystem { kind: WeatherKind::Snow, view_box: [5.0; 3], max_particles: 64, max_velocity: 1.0, ..WeatherParticleSystem::default() };
    let mut all = vec![WeatherPolyhedron { center: [0.0; 3], radius: 10.0, planes: vec![[1.0, 0.0, 0.0, 100.0]] }; 8];
    all.push(WeatherPolyhedron { center: [0.0; 3], radius: 10.0, planes: vec![[1.0, 0.0, 0.0, -1.0]] });
    let side = system.view_box.into_iter().fold(0.0, f32::max);
    let dry_places = |game| weather_polyhedra_near(&all, game, camera.position, side).into_iter().map(|i| &all[i as usize]).collect::<Vec<_>>();
    let mut live = WeatherLive::new(&system, &camera, 9);
    live.advance(&system, 0.0, &camera, [0.0; 3], &dry_places(GameId::HaloCe));
    assert_eq!(live.quads(&system, &camera, -1.0, 3.0).count(), 64);
    live.advance(&system, 0.0, &camera, [0.0; 3], &dry_places(GameId::Halo2));
    assert_eq!(live.quads(&system, &camera, -1.0, 3.0).count(), 0);
}

#[test]
fn a_paused_turn_keeps_weather_in_world_space_until_it_wraps() {
    let first = WeatherCamera { position: [0.0; 3], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], pixel_scale: 240.0, height: 480.0, frustum_height: 2.0 };
    let yaw = 30f32.to_radians();
    let turned = WeatherCamera { forward: [yaw.cos(), yaw.sin(), 0.0], ..first };
    let system = WeatherParticleSystem { kind: WeatherKind::Snow, view_box: [6.0; 3], max_particles: 256, max_velocity: 1.0, ..WeatherParticleSystem::default() };
    let mut live = WeatherLive::new(&system, &first, 9);
    live.advance(&system, 0.0, &first, [0.0; 3], &[]);
    let before: Vec<_> = live.particles.iter().map(|particle| particle.world).collect();
    live.advance(&system, 0.0, &turned, [0.0; 3], &[]);
    let inside = |[x, y, z]: [f32; 3]| {
        let width = x * yaw.sin() - y * yaw.cos();
        let depth = x * yaw.cos() + y * yaw.sin();
        width.abs() <= 3.001 && z.abs() <= 3.001 && (-0.001..=6.001).contains(&depth)
    };
    let mut kept = 0;
    for (&start, particle) in before.iter().zip(&live.particles) {
        assert!(inside(particle.world));
        if particle.world == start {
            kept += 1;
        } else {
            assert!(!inside(start));
        }
    }
    assert!((1..before.len()).contains(&kept));
}
