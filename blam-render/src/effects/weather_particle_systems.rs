//! Halo 3's and ODST's weather effects on the GPU (Ares `effects/weather_particle_systems`): a weather effect's
//! particle set, started at the camera. The tile and the shelter are the engine's
//! (`blam_sim::effects::weather_particle_systems`).

#[cfg(test)]
use crate::effects::particle_emitter_material::CornerFeed as _;
use std::path::Path;
use std::sync::Arc;
use crate::effects::particle_system::ParticleSet;
#[cfg(test)]
use blam_sim::render::render_view::view_frame_of;
use blam_sim::tag_files::tag_fields::elements;
use blam_sim::objects::object_markers::MarkerFrame;
use blam_sim::models::render_model_markers::RenderModelPreviewMarker;
use blam_sim::effects::effects::marker_name;
use blam_sim::tag_files::tag_loader::TagLoader;
#[cfg(test)]
use blam_sim::render::render_view::View;
use blam_tags::math::matrix_math::translation;
use crate::render::render_scene::Scene;
use blam_sim::effects::particles::read_particles;
#[cfg(test)]
use blam_sim::effects::particles::ParticleCorner;
use blam_tags::game::GameId;
#[cfg(test)]
use blam_sim::effects::weather_particle_systems::OcclusionMap;
#[cfg(test)]
use blam_sim::effects::weather_particle_systems::TileLens;
use blam_sim::effects::weather_particle_systems::WeatherShelter;
#[cfg(test)]
use blam_sim::effects::weather_particle_systems::WeatherTile;
#[cfg(test)]
use blam_sim::sky_atm::atmosphere::halo3_weather;
pub use blam_sim::objects::object_definitions::stand_in_object;

/// A [`WeatherShelter`] of the structure's and instanced geometry's opaque triangles in `scene`
/// (its instances tagged structure or instance, not water; parts drawn
/// opaque; instanced streams left out).
pub fn weather_shelter_from_scene(scene: &Scene) -> WeatherShelter {
    use crate::render::render_structure::mesh_vertex_position;
    use crate::render::render_instance::DrawableTags;
    use blam_tags::math::matrix_math::transform_point;
    use crate::render::render_mesh::PartKind;
    let mut triangles = Vec::new();
    for instance in &scene.instances {
        if !instance.tags.intersects(DrawableTags(DrawableTags::STRUCTURE.0 | DrawableTags::INSTANCE.0)) || instance.tags.intersects(DrawableTags::WATER) {
            continue;
        }
        let Some(entry) = scene.meshes.get(instance.mesh.0 as usize) else { continue };
        let desc = &entry.desc;
        if desc.stream_instances().is_some() {
            continue;
        }
        for part in desc.parts.iter().filter(|part| part.kind == PartKind::Opaque) {
            let start = part.index_start as usize;
            let end = (start + part.index_count as usize).min(desc.indices.len());
            for tri in desc.indices.get(start..end).unwrap_or(&[]).as_chunks::<3>().0 {
                triangles.push(std::array::from_fn(|k| transform_point(&instance.transform, mesh_vertex_position(desc, tri[k] as usize))));
            }
        }
    }
    WeatherShelter::from_triangles(triangles)
}

/// A marker at the object's origin for each name `effect`'s locations use
/// (and the attachment's own, no name), so every location lands there.
fn origin_markers(reader: &TagLoader, effect: &str) -> Result<Vec<RenderModelPreviewMarker>, String> {
    let tag = reader.load(effect, "effect", *b"effe").map_err(|error| error.to_string())?;
    let mut names = vec![String::new()];
    for location in elements(tag.root(), "locations") {
        let name = marker_name(location, "marker name");
        if !names.iter().any(|known| known.eq_ignore_ascii_case(&name)) {
            names.push(name);
        }
    }
    // `build_common_effect_vectors`' named directions (as the GL preview's
    // `effect_vector` and `axes_of_vector` lay them): `gravity` looks down
    // and `up` up, so an emitter's offset along its forward axis goes where
    // the effect means it (snowbound's snow: an offset of −1 along
    // `gravity`'s forward, a unit above the camera).
    let axes_of = |name: &str| -> [[f32; 3]; 3] {
        if name.eq_ignore_ascii_case("gravity") {
            [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
        } else if name.eq_ignore_ascii_case("up") {
            [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
        } else {
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        }
    };
    Ok(names
        .into_iter()
        .map(|name| RenderModelPreviewMarker {
            axes: axes_of(&name),
            name,
            node_index: 0,
            position: [0.0; 3],
            scale: 1.0,
            only_under: None,
        })
        .collect())
}

/// `effect`'s systems as the GL preview reads an attached effect, on a stand-in
/// object at `camera`, following the camera (module doc).
pub fn weather_set(reader: &TagLoader, definitions: &Path, game: GameId, effect: &str, camera: [f32; 3]) -> Result<ParticleSet, String> {
    let object = stand_in_object(definitions, game, effect)?;
    let markers = origin_markers(reader, effect)?;
    let frame = |marker: &RenderModelPreviewMarker| (MarkerFrame { axes: marker.axes, position: marker.position, node: marker.node_index, bind: None }, 0);
    // `c_particle_location::calc_lod_amount` (Ares
    // `effects/particle_location.cpp:302`, MCC `0x180496980`): a weather
    // system (`effect_new_weather` sets `_system_is_weather_bit`, Ares
    // `effects.cpp:4719`) takes no distance LOD; its amount is its location
    // cluster's atmosphere setting's `m_effect_weight`
    // (`get_cluster_weight_for_effects`, `sky_atm/atmosphere.cpp:723`), which
    // `compute_cluster_weights` (`:529`) gives 1 to the camera cluster's
    // setting when it is the only one near (and with
    // `lock effects to nearest cluster`), and a share of the cluster weights
    // otherwise. The level draws a weather set only while the camera's
    // cluster names its setting (weight 1 there), so its systems run whole.
    let systems: Vec<_> = read_particles(reader, &object, 0, &markers, frame).into_iter().map(|system| Arc::new(system.weather())).collect();
    if systems.is_empty() {
        return Err(format!("weather {effect}: no particle system read"));
    }
    let mut set = ParticleSet::new(format!("weather {effect}"), systems, translation(camera));
    set.follows_camera = true;
    // Nothing for the weather to land on but the structure, which the
    // particles do not collide with here: a ground far below.
    set.ground = -1.0e9;
    Ok(set)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The user's s3d_turf view (camera (10.82, −2.60, 2.64), cluster 43,
    /// up the street): snow_turf's flakes fill the tile in front of the
    /// view. Its main system holds its `max count` (1750: on the card, past
    /// the processor's 512), and every flake drawn sits in its tile; the
    /// control, the same set held round the camera without the tile (the
    /// old reading), draws a small part of that.
    #[test]
    fn s3d_turf_snow_fills_the_view_tile() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::game::game_time::STILL_TIME;
        use blam_tags::math::RealPoint3d;
        let tags = blam_sim::tag_files::test_kits::kit_tags(GameId::Halo3);
        let file = tags.join("fx/scenery_fx/weather/snow/snow_turf/snow_turf.effect");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, GameId::Halo3);
        let reader = crate::host::loader(&crate::host::test_host(), &source);
        let effect = "fx\\scenery_fx\\weather\\snow\\snow_turf\\snow_turf";
        let camera = FlyingCamera { position: RealPoint3d { x: 10.82, y: -2.60, z: 2.64 }, yaw: 1.57, pitch: 0.3, fov_y: 0.0, speed: 1.0 };
        let view = camera.view([1280, 720]);
        let eye = view.position;
        let mut set = weather_set(&reader, &definitions, GameId::Halo3, effect, eye).expect("the snow reads");
        set.advance_still(STILL_TIME);
        let counts: Vec<usize> = (0..set.len()).map(|i| set.particle_count(i)).collect();
        let tiles: Vec<Option<[f32; 2]>> = set.systems().iter().map(|s| s.weather_tile()).collect();
        println!("snow_turf: particles per system {counts:?}, tiles {tiles:?}");
        assert_eq!(tiles[0], Some([0.5, 3.0]), "the flakes' tile is their LOD in and out");
        assert!(counts[0] > 512, "a weather system on the card is not held to the processor's pool: {counts:?}");
        let frame = view_frame_of(&view);
        set.follow_camera(&view);
        let quads = set.quads(&frame);
        // Flakes on screen: a quad's centre inside the view's clip volume
        // (every quad is drawn; the card clips what is off screen).
        let on_screen = |quads: &[crate::effects::particle_system::SystemQuads]| -> Vec<usize> {
            quads
                .iter()
                .map(|q| {
                    q.corners
                        .chunks(6)
                        .filter(|quad| {
                            let center: [f32; 3] = std::array::from_fn(|k| quad.iter().map(|c| c.place[k]).sum::<f32>() / 6.0);
                            let [x, y, _, w] = view.clip(center);
                            w > 0.0 && x.abs() <= w && y.abs() <= w
                        })
                        .count()
                })
                .collect()
        };
        let drawn = on_screen(&quads);
        let lens = TileLens::of(&view);
        let tile = WeatherTile::new(eye, frame.forward, frame.up, [0.5, 3.0], lens);
        for quad in quads[0].corners.chunks(6) {
            let center: [f32; 3] = std::array::from_fn(|k| quad.iter().map(|c| c.place[k]).sum::<f32>() / 6.0);
            let away: [f32; 3] = std::array::from_fn(|k| center[k] - tile.corner[k]);
            for (axis, size) in tile.axes.iter().zip(tile.size) {
                let along = away[0] * axis[0] + away[1] * axis[1] + away[2] * axis[2];
                assert!(along >= -0.05 && along <= size + 0.05, "a flake outside its tile: {center:?}");
            }
        }
        // The control: the old reading, the flakes round the camera untiled.
        let mut held = weather_set(&reader, &definitions, GameId::Halo3, effect, eye).expect("the snow reads");
        held.advance_still(STILL_TIME);
        let old = on_screen(&held.quads(&frame));
        println!("snow_turf: flakes drawn per system, tiled {drawn:?}, untiled {old:?}");
        assert!(drawn[0] > 2 * old[0].max(1), "the tile brings the flakes in front of the view: {drawn:?} against {old:?}");
        // The flakes stay in the world: a small turn moves only those the
        // box leaves.
        let turned = FlyingCamera { yaw: 1.60, ..camera }.view([1280, 720]);
        set.follow_camera(&turned);
        let again = set.quads(&view_frame_of(&turned));
        // Each flake by its quad's centre (its place: a corner turns with the
        // view, and the wrap re-expresses a place in the turned box's axes,
        // so a kept flake matches to rounding, not bit for bit).
        let centres = |corners: &[ParticleCorner]| -> Vec<[f32; 3]> { corners.chunks(6).map(|q| std::array::from_fn(|k| q.iter().map(|c| c.place[k]).sum::<f32>() / 6.0)).collect() };
        let before = centres(&quads[0].corners);
        let after = centres(&again[0].corners);
        let near = |a: &[f32; 3], b: &[f32; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-3);
        let kept = after.iter().filter(|a| before.iter().any(|b| near(a, b))).count();
        println!("snow_turf: {kept} of {} flakes where they were after a small turn", before.len());
        assert!(kept * 2 > before.len(), "most flakes stay put in the world");
        // The control: a turn of half a circle puts most flakes elsewhere.
        let behind = FlyingCamera { yaw: 1.57 + std::f32::consts::PI, ..camera }.view([1280, 720]);
        set.follow_camera(&behind);
        let away = centres(&set.quads(&view_frame_of(&behind))[0].corners);
        let stayed = away.iter().filter(|a| before.iter().any(|b| near(a, b))).count();
        println!("snow_turf: {stayed} of {} flakes where they were after turning round", before.len());
        assert!(stayed * 2 < before.len(), "turning round brings the flakes round in front");
    }

    /// Two triangles making a flat square at height `z`, `half` out from
    /// `(cx, cy)`.
    fn roof(cx: f32, cy: f32, half: f32, z: f32) -> Vec<[[f32; 3]; 3]> {
        let (a, b, c, d) = ([cx - half, cy - half, z], [cx + half, cy - half, z], [cx + half, cy + half, z], [cx - half, cy + half, z]);
        vec![[a, b, c], [a, c, d]]
    }

    /// The weather occlusion map: under a roof inside the box a flake
    /// hides; above it, beside it under open sky, or over a floor it shows;
    /// a roof above the box's top (ten units over the camera) is clipped and
    /// shelters nothing (the control); an upright wall covers no texel.
    #[test]
    fn weather_occlusion_hides_what_is_under_a_roof() {
        let camera = [0.0, 0.0, 2.0];
        let mut triangles = roof(0.0, 0.0, 2.0, 5.0);
        triangles.extend(roof(0.0, 0.0, 50.0, 0.0));
        triangles.push([[3.0, -1.0, 0.0], [3.0, 1.0, 0.0], [3.0, 0.0, 8.0]]);
        let shelter = WeatherShelter::from_triangles(triangles);
        let mut map = OcclusionMap::new(&shelter, camera, 4.5);
        assert!(map.sheltered([0.0, 0.0, 3.0]), "under the roof");
        assert!(map.sheltered([1.0, -1.0, 4.9]), "just under the roof");
        assert!(!map.sheltered([0.0, 0.0, 6.0]), "above the roof");
        assert!(!map.sheltered([3.5, 0.0, 3.0]), "beside the roof, over the floor");
        assert!(!map.sheltered([3.0, 0.0, 3.0]), "an upright wall shelters nothing");
        assert!(map.sheltered([3.5, 0.0, -0.5]), "under the floor");
        assert!((map.height(0.0, 0.0) - 5.0).abs() < 1e-4);
        // Past the box's edge the sampler clamps to the edge texel.
        assert!((map.height(40.0, 0.0) - 0.0).abs() < 1e-4);
        // The control: the same roof above the box's top shelters nothing.
        let high = WeatherShelter::from_triangles(roof(0.0, 0.0, 2.0, 12.5));
        let mut clipped = OcclusionMap::new(&high, camera, 4.5);
        assert!(!clipped.sheltered([0.0, 0.0, 3.0]), "a roof past the box's top is clipped");
        let low = WeatherShelter::from_triangles(roof(0.0, 0.0, 2.0, 11.5));
        assert!(OcclusionMap::new(&low, camera, 4.5).sheltered([0.0, 0.0, 3.0]), "inside the box it shelters");
    }

    /// Sidewinder's snow (`gpu occlusion (weather only)`, the one kit
    /// weather that sets it) under a roof a unit over the camera: every
    /// flake drawn is above the roof; the control, the same set with no
    /// shelter, draws flakes below it. s3d_turf's snow sets no occlusion,
    /// so it never reads one.
    #[test]
    fn sidewinder_snow_hides_under_a_roof() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::game::game_time::STILL_TIME;
        use blam_tags::math::RealPoint3d;
        let tags = blam_sim::tag_files::test_kits::kit_tags(GameId::Halo3);
        let file = tags.join("levels/dlc/sidewinder/sky/snow_sidewinder.effect");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, GameId::Halo3);
        let reader = crate::host::loader(&crate::host::test_host(), &source);
        let turf = weather_set(&reader, &definitions, GameId::Halo3, "fx\\scenery_fx\\weather\\snow\\snow_turf\\snow_turf", [0.0; 3]).expect("turf's snow reads");
        assert!(!turf.systems().iter().any(|s| s.weather_occluded()), "s3d_turf's snow is not occluded in the game either");
        let effect = "levels\\dlc\\sidewinder\\sky\\snow_sidewinder";
        let camera = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, yaw: 0.0, pitch: 0.4, fov_y: 0.0, speed: 1.0 };
        let view = camera.view([1280, 720]);
        let frame = view_frame_of(&view);
        let roof_z = 1.0;
        let drawn_below = |shelter: Option<Arc<WeatherShelter>>| -> (usize, usize) {
            let mut set = weather_set(&reader, &definitions, GameId::Halo3, effect, view.position).expect("the snow reads");
            assert!(set.systems().iter().any(|s| s.weather_occluded()), "sidewinder's snow is occluded");
            set.shelter = shelter;
            set.advance_still(STILL_TIME);
            set.follow_camera(&view);
            let quads = set.quads(&frame);
            let centres: Vec<[f32; 3]> = quads.iter().flat_map(|q| q.corners.chunks(6).map(|quad| std::array::from_fn(|k| quad.iter().map(|c| c.place[k]).sum::<f32>() / 6.0))).collect();
            (centres.len(), centres.iter().filter(|c| c[2] < roof_z - 0.01).count())
        };
        let shelter = Arc::new(WeatherShelter::from_triangles(roof(0.0, 0.0, 40.0, roof_z)));
        let (open_total, open_below) = drawn_below(None);
        let (roofed_total, roofed_below) = drawn_below(Some(shelter));
        println!("sidewinder snow: open {open_total} flakes ({open_below} below the roof line), roofed {roofed_total} ({roofed_below} below)");
        assert!(open_below > 0, "the control draws flakes below the roof line");
        assert_eq!(roofed_below, 0, "under the roof nothing is drawn");
        assert!(roofed_total > 0, "above the roof the snow still falls");
    }

    /// Snowbound's sky names weather; its clusters are counted by whether
    /// their setting starts any, and a stand-in object reads the snow as
    /// particle systems that run, follow the camera and draw around it.
    #[test]
    fn snowbound_weather_starts_and_follows_the_camera() {
        use crate::main::main_game::LevelRequest;
        use crate::main::main_game::load_level;
        use blam_sim::sky_atm::atmosphere::skya_weather_effects;
        use blam_sim::camera::flying_camera::FlyingCamera;
        use crate::effects::effects::EffectsLayer;
        use crate::effects::particle_emitter::CORNER_BYTES;
        use blam_sim::game::game_time::STILL_TIME;
        use crate::render::render_stages::TargetRef;
        use blam_tags::math::RealPoint3d;
        use blam_sim::scenario::scenario_level_assembly::halo3_level_assembly;
        let tags = blam_sim::tag_files::test_kits::kit_tags(GameId::Halo3);
        let file = tags.join("levels/multi/snowbound/snowbound.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let request = LevelRequest { host: crate::host::test_host(),
            tags_root: tags.clone(),
            kit_root: None,
            game: GameId::Halo3,
            definitions_root: definitions.clone(),
            scenario: "levels\\multi\\snowbound\\snowbound".to_owned(),
            document: None,
            selection: None,
        };
        let loaded = load_level(request).expect("snowbound loads");
        let provider = crate::host::test_host().loose_tags(&tags, GameId::Halo3, &definitions);
        let assembly = halo3_level_assembly(&loaded.level, &provider);
        let skya = assembly.atmosphere.as_ref().expect("snowbound has an atmosphere").tag.clone();
        let skya = provider.read_tag(&skya.group, &skya.path).expect("the sky reads");
        let effects = skya_weather_effects(&skya.root());
        let mut weathered = 0;
        let mut clear = 0;
        let mut first = None;
        for (slot, bsp) in assembly.bsps.iter().enumerate() {
            for cluster in 0..bsp.atmosphere_settings.len() as u16 {
                let started = halo3_weather(&assembly, &effects, &[(slot, cluster)]);
                if started.is_empty() {
                    clear += 1;
                } else {
                    weathered += 1;
                    first = first.or_else(|| started.first().cloned());
                }
            }
        }
        println!("snowbound: {} settings with weather, {weathered} clusters weathered, {clear} clear", effects.iter().flatten().count());
        let snow = first.expect("some cluster of snowbound starts its weather");
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, GameId::Halo3);
        let reader = crate::host::loader(&crate::host::test_host(), &source);
        let camera = [0.0, 0.0, 10.0];
        let mut set = weather_set(&reader, &definitions, GameId::Halo3, &snow.effect.path, camera).expect("the snow reads");
        set.advance_still(STILL_TIME);
        println!("snowbound: {} has {} systems", snow.effect.path, set.len());
        let looking = |eye: [f32; 3]| FlyingCamera { position: RealPoint3d { x: eye[0], y: eye[1], z: eye[2] }, yaw: 0.0, pitch: 0.0, fov_y: 1.2, speed: 1.0 }.view([640, 360]);
        let mut scene = Scene::default();
        let layer = EffectsLayer::attach(vec![set], &mut scene, &looking(camera), Some(TargetRef::Depth));
        println!("snowbound: {:?}, notes {:?}", layer.counts, layer.notes);
        assert!(!layer.instances().is_empty(), "the snow has systems to draw");
        // Every drawn part's corners for a view, by the material's own feed.
        let places = |view: &View| -> Vec<[f32; 3]> {
            let feed = &layer.feeds[0];
            (0..feed.with_set(|set| set.len()))
                .flat_map(|part| {
                    let data = feed.corners(part, view);
                    data.bytes.as_chunks::<CORNER_BYTES>().0.iter().map(|v| std::array::from_fn(|k| f32::from_le_bytes(v[k * 4..k * 4 + 4].try_into().expect("four bytes")))).collect::<Vec<[f32; 3]>>()
                })
                .collect()
        };
        let here = places(&looking(camera));
        println!("snowbound: {} corners", here.len());
        assert!(!here.is_empty(), "the snow draws at the still's moment");
        // The control: the same systems with their distance LOD (not marked
        // weather), seen from their own place (inside `LOD in distance`),
        // emit nothing.
        let object = stand_in_object(&definitions, GameId::Halo3, &snow.effect.path).expect("the stand-in");
        let markers = origin_markers(&reader, &snow.effect.path).expect("the markers");
        let frame = |marker: &RenderModelPreviewMarker| (MarkerFrame { axes: marker.axes, position: marker.position, node: marker.node_index, bind: None }, 0);
        let plain: Vec<_> = read_particles(&reader, &object, 0, &markers, frame).into_iter().map(Arc::new).collect();
        let mut by_distance = ParticleSet::new("control".to_owned(), plain, translation(camera));
        by_distance.advance_to(STILL_TIME, camera);
        let view_frame = view_frame_of(&looking(camera));
        let control: usize = by_distance.quads(&view_frame).iter().map(|q| q.corner_count()).sum();
        assert_eq!(control, 0, "a distance LOD at the camera emits nothing: the weather rule is what draws");
        let mean = |points: &[[f32; 3]]| -> [f32; 3] { std::array::from_fn(|k| points.iter().map(|p| p[k]).sum::<f32>() / points.len() as f32) };
        let moved = [camera[0] + 100.0, camera[1], camera[2]];
        let there = places(&looking(moved));
        let (a, b) = (mean(&here), mean(&there));
        assert!((b[0] - a[0] - 100.0).abs() < 1.0, "the weather follows the camera: {a:?} then {b:?}");
    }
}
