//! Halo CE's weather particles on the GPU (Ares `effects/weather_particle_systems`, Halo 1): their look, strips and
//! the feed and layer that draw them. The simulation is the engine's (`blam_sim::effects::weather_halo1`).

use std::sync::{Arc, Mutex, PoisonError};
use blam_sim::effects::weather_halo1::{
    WeatherParticleType, WeatherPolyhedron, WeatherSimulation, WeatherSprite, WeatherTypePopulation, WeatherWind, WeatherWindState, weather_sprites_for_view, weather_still_population,
};
use blam_sim::scenario::scenario_level_assembly_halo1::{Halo1BspAssembly, Halo1LevelAssembly};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
#[cfg(test)]
use blam_sim::tag_files::TagRef;
use blam_tags::bitmap::BitmapDefinition;
use crate::effects::effects::add_part;
use crate::effects::effects::placeholder_mesh;
use crate::effects::particle_emitter_material::CornerFeed;
use crate::effects::effect_scenery_halo1::fog_sprite;
use crate::effects::particle_emitter::PARTICLE_ENTRY;
use blam_sim::render::render_blend_halo1::FramebufferBlend;
use blam_sim::bitmaps::bitmap_images::Image;
use crate::render::views::render_player_view_halo1::level_view::CeLevelView;
use crate::render::render_transparents_halo1::CeFedSprites;
use crate::render::render_transparents_halo1::RunLook;
use crate::render::render_transparents_halo1::effect_sprite;
use crate::render::render_transparents_halo1::sprite_records;
use blam_sim::render::render_view::view_frame_of;
use blam_sim::render::render_view::ViewFrame;
use blam_sim::tag_files::tag_loader::TagLoader;
use blam_sim::render::render_view::View;
use blam_tags::math::real_math::Aabb;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::StorageData;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render::render_scene::Scene;
use blam_sim::effects::particles::sprite_frame;
#[cfg(any(test, feature = "test-support"))]
use blam_sim::effects::particles::ParticleCorner;
use blam_tags::bitmap::SamplerKind;
use blam_tags::math::real_math::cross as cross3;

/// A weather type's look: its sprite bitmap, and its sequences' sprite
/// frames (left, top, width, height).
struct CeWeatherLook {
    image: Arc<Image>,
    frames: Vec<Vec<[f32; 4]>>,
}

/// A weather type's `framebuffer blend function` (its list number).
fn weather_blend(definition: &WeatherParticleType) -> FramebufferBlend {
    FramebufferBlend::from_list_number(definition.blend_function)
}

/// `t`'s look, or why it has none.
fn ce_weather_look(reader: &TagLoader, t: &WeatherParticleType) -> Result<CeWeatherLook, String> {
    let bitmap = t.sprite_bitmap.as_ref().ok_or("no sprite bitmap")?;
    let tag = reader.load(&bitmap.path, "bitmap", *b"bitm").map_err(|error| error.to_string())?;
    let definition = BitmapDefinition::from_tag(&tag);
    let first = definition.sequences.iter().find_map(|sequence| sequence.sprites.first().map(|sprite| sprite.bitmap_index));
    let first = first.or_else(|| definition.sequences.first().map(|sequence| sequence.first_bitmap_index.max(0))).unwrap_or(0);
    // Only the sprites on the one bitmap the look binds.
    let frames: Vec<Vec<[f32; 4]>> = definition
        .sequences
        .iter()
        .map(|sequence| sequence.sprites.iter().filter(|sprite| sprite.bitmap_index == first).map(sprite_frame).collect())
        .collect();
    let (image, _, _) = reader.read_gen3_bitmap(&bitmap.path, first, SamplerKind::Texture2D).ok_or("the sprite bitmap did not decode")?;
    Ok(CeWeatherLook { image, frames })
}

/// The quads of `sprites` (`weather_sprites_for_view`'s) of `population`
/// of `definition`, as `weather_particle_system_render` (MCC `0x530580`)
/// hands each to `build_sprite`: its `render mode` (screen facing, or
/// parallel or perpendicular to the particle's velocity, or its
/// acceleration with `render direction source` 1; a zero direction is
/// world up, `0xC4764C`), turned by its rotation, its radius out, its
/// sprite frame, its colour with alpha times its distance fade and the
/// `framebuffer fade mode`'s facing fade (`build_sprite_compute_vertex_fade`,
/// as `ce::effects` draws a turned particle). Each is a strip (left bottom,
/// right bottom, left top, right top: `[x, y, z, u, v]`) and its colour
/// (red, green, blue, alpha).
pub fn ce_weather_strips(
    definition: &WeatherParticleType,
    population: &WeatherTypePopulation,
    sprites: &[WeatherSprite],
    frames: &[Vec<[f32; 4]>],
    view: &ViewFrame,
) -> Vec<([[f32; 5]; 4], [f32; 4])> {
    use blam_sim::tag_files::tag_options_halo1::CeOption as _;
    use blam_sim::tag_files::tag_options_halo1::FadeMode;
    use blam_sim::tag_files::tag_options_halo1::ParticleOrientation;
    let mode = ParticleOrientation::from_number(usize::from(definition.render_mode)).unwrap_or_default();
    let fade_mode = FadeMode::from_number(usize::from(definition.fade_mode)).unwrap_or_default();
    let mut strips = Vec::with_capacity(sprites.len());
    for sprite in sprites {
        let Some(particle) = population.particles.get(sprite.particle) else { continue };
        let direction = if definition.render_direction_source == 1 { particle.acceleration } else { particle.velocity };
        let direction = if direction.iter().all(|&axis| axis == 0.0) { [0.0, 0.0, 1.0] } else { direction };
        let to_particle = normalize_or(std::array::from_fn(|k| sprite.position[k] - view.eye[k]));
        let (across, up) = blam_sim::effects::effects_halo1::ce_sprite_basis(mode, direction, to_particle, view);
        let mut fade = sprite.fade;
        if mode != ParticleOrientation::ScreenFacing {
            let normal = normalize_or(cross3(across, up));
            let facing = (0..3).map(|k| to_particle[k] * normal[k]).sum::<f32>().abs();
            match fade_mode {
                FadeMode::None => {}
                FadeMode::WhenPerpendicular => fade *= facing,
                FadeMode::WhenParallel => fade *= 1.0 - facing,
            }
        }
        let (sin, cos) = particle.rotation.sin_cos();
        let side: [f32; 3] = std::array::from_fn(|k| across[k] * cos + up[k] * sin);
        let lift: [f32; 3] = std::array::from_fn(|k| up[k] * cos - across[k] * sin);
        let frame = frames
            .get(particle.sequence)
            .filter(|sequence| !sequence.is_empty())
            .map_or([0.0, 0.0, 1.0, 1.0], |sequence| sequence[(particle.sprite.max(0.0) as usize) % sequence.len()]);
        let [left, top, width, height] = frame;
        let [alpha, red, green, blue] = particle.color;
        let color = [red, green, blue, (alpha * fade).clamp(0.0, 1.0)];
        let radius = particle.radius;
        let corner = |x: f32, y: f32| {
            let place: [f32; 3] = std::array::from_fn(|k| sprite.position[k] + (side[k] * x + lift[k] * y) * radius);
            let uv = [left + width * (x + 1.0) * 0.5, top + height * (1.0 - y) * 0.5];
            [place[0], place[1], place[2], uv[0], uv[1]]
        };
        strips.push(([corner(-1.0, -1.0), corner(1.0, -1.0), corner(-1.0, 1.0), corner(1.0, 1.0)], color));
    }
    strips
}

fn normalize_or(v: [f32; 3]) -> [f32; 3] {
    let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if length > 0.0 { v.map(|axis| axis / length) } else { v }
}

/// [`ce_weather_strips`] as a triangle list (two a sprite).
#[cfg(any(test, feature = "test-support"))]
pub fn ce_weather_corners(
    definition: &WeatherParticleType,
    population: &WeatherTypePopulation,
    sprites: &[WeatherSprite],
    frames: &[Vec<[f32; 4]>],
    view: &ViewFrame,
) -> Vec<ParticleCorner> {
    let normal = view.forward.map(|axis| -axis);
    ce_weather_strips(definition, population, sprites, frames, view)
        .into_iter()
        .flat_map(|(strip, color)| crate::effects::effect_scenery_halo1::ce_world_corners(strip, color, &blam_tags::math::matrix_math::IDENTITY_TRANSFORM, normal))
        .collect()
}

/// The frame rate the weather steps at: MCC's default 60. The game moves
/// it once a rendered frame (`weather_particle_system_update` from the
/// render, its drift a frame's), so a rate must be chosen.
pub const CE_WEATHER_FRAME_RATE: f32 = 60.0;

/// The drawn palette entry's types, their corners per view: placed around
/// the camera (`weather_sprites_for_view`), clipped to the view's sides and
/// kept out of the BSP's weather polyhedra; their particles run on the
/// level clock (blam-sim's `WeatherSimulation`: §D.1.5 motion in the
/// palette entry's wind, §D.1.6).
pub struct CeWeatherFeed {
    definitions: Vec<WeatherParticleType>,
    frames: Vec<Vec<Vec<[f32; 4]>>>,
    /// Each type's sprite image.
    images: Vec<Arc<Image>>,
    polyhedra: Vec<WeatherPolyhedron>,
    /// The level's view fog (the `effect` vertex shaders' fog block).
    fog: Option<Arc<CeLevelView>>,
    state: Mutex<CeWeatherState>,
}

struct CeWeatherState {
    simulation: WeatherSimulation,
    view: Option<View>,
    parts: Vec<StorageData>,
}

impl CeWeatherFeed {
    /// Every type's sprite records for `view` (`build_sprite` into the
    /// `effect` shader, `CeFedSprites`), each corner's alpha times the
    /// view's vertex fog.
    fn records_for(&self, simulation: &WeatherSimulation, view: &View) -> Vec<StorageData> {
        let frame = view_frame_of(view);
        // The frustum's four sides (`View::frustum`'s first four, facing out:
        // inside where n·p − d < 0).
        let sides: Vec<[f32; 4]> = view.frustum().into_iter().take(4).collect();
        let fog = self.fog.as_ref().map(|level| level.fog(view).vertex_constants());
        self.definitions
            .iter()
            .zip(&simulation.populations)
            .zip(&self.frames)
            .zip(&self.images)
            .map(|(((definition, population), frames), image)| {
                let sprites = weather_sprites_for_view(definition, population, frame.eye, frame.forward, &sides, &self.polyhedra);
                let mut floats = Vec::new();
                for (strip, color) in ce_weather_strips(definition, population, &sprites, frames, &frame) {
                    let mut sprite = effect_sprite(Arc::clone(image), weather_blend(definition), definition.nonlinear_tint, None, [color; 4], strip);
                    if let Some(fog) = &fog {
                        fog_sprite(&mut sprite, fog);
                    }
                    sprite_records(&sprite, &mut floats);
                }
                StorageData::new(Arc::from(floats.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>()))
            })
            .collect()
    }

    /// Run the weather to `time` seconds on the level clock (0 the still)
    /// and drop the corners kept for the last view when it moved. A time
    /// already reached (a paused clock) changes nothing; an earlier one
    /// starts again from the still.
    pub fn advance_to(&self, time: f32) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.simulation.time == time {
            return;
        }
        state.simulation.advance_to(&self.definitions, time);
        state.view = None;
    }
}

impl CornerFeed for CeWeatherFeed {
    fn corners(&self, part: usize, view: &View) -> StorageData {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.view.as_ref() != Some(view) {
            state.parts = self.records_for(&state.simulation, view);
            state.view = Some(*view);
        }
        state.parts.get(part).cloned().unwrap_or_else(|| StorageData::new(Arc::from(Vec::new())))
    }
}

/// Halo CE's weather for a camera's cluster (module doc).
pub struct CeWeatherLayer {
    /// The palette entry drawn and its BSP's slot in the assembly, `None`
    /// where the camera's region and cluster name none.
    pub palette: Option<(usize, u16)>,
    pub feed: Option<Arc<CeWeatherFeed>>,
    instances: Vec<u32>,
    /// What was left out, and why.
    pub notes: Vec<String>,
}

/// The assembly's BSP that holds `cluster`, and its slot.
fn bsp_of(assembly: &Halo1LevelAssembly, cluster: ClusterReference) -> Option<(usize, &Halo1BspAssembly)> {
    assembly.bsps.iter().enumerate().find(|(_, bsp)| bsp.index == cluster.bsp)
}

impl CeWeatherLayer {
    /// The weather a camera at `camera` in `cluster` sees, its population
    /// drawn from `seed`: a material, placeholder mesh and instance per type
    /// into `scene` (tagged [`PARTICLES`], drawn by the particle stage, at
    /// most one quad per particle). Halo CE's weather fades by distance,
    /// not against the depth, so it reads none.
    pub fn build(
        reader: &TagLoader,
        assembly: &Halo1LevelAssembly,
        cluster: ClusterReference,
        camera: [f32; 3],
        seed: u32,
        scene: &mut Scene,
        fog: Option<Arc<CeLevelView>>,
    ) -> Self {
        let mut layer = Self { palette: None, feed: None, instances: Vec::new(), notes: Vec::new() };
        let (palette, _under_water) = assembly.weather_palette_for_view(cluster, camera);
        let (Some(palette), Some((slot, bsp))) = (palette, bsp_of(assembly, cluster)) else {
            return layer;
        };
        layer.palette = Some((slot, palette));
        let Some(system) = bsp.weather_systems.get(usize::from(palette)).copied().flatten().and_then(|index| assembly.weather_systems.get(index)) else {
            layer.notes.push(format!("weather palette entry {palette} has no system"));
            return layer;
        };
        let (mut definitions, mut populations, mut frames) = (Vec::new(), Vec::new(), Vec::new());
        let mut looks = Vec::new();
        for (definition, population) in system.types.iter().zip(weather_still_population(system, camera[2], seed)) {
            match ce_weather_look(reader, definition) {
                Ok(look) => {
                    looks.push((definition.clone(), Arc::clone(&look.image), population.particles.len()));
                    definitions.push(definition.clone());
                    populations.push(population);
                    frames.push(look.frames);
                }
                Err(why) => layer.notes.push(format!("weather type {}: {why}", definition.name)),
            }
        }
        // The palette entry's wind (§D.1.6); none without a wind tag.
        let wind = bsp.weather_palette.get(usize::from(palette)).and_then(|entry| {
            entry.wind_definition.map(|definition| WeatherWind { definition, direction: entry.wind_direction, magnitude: entry.wind_magnitude, state: WeatherWindState::new(seed) })
        });
        let simulation = WeatherSimulation::new(populations, wind, seed, CE_WEATHER_FRAME_RATE);
        let feed = Arc::new(CeWeatherFeed {
            definitions,
            frames,
            images: looks.iter().map(|(_, image, _)| Arc::clone(image)).collect(),
            polyhedra: bsp.weather_polyhedra.clone(),
            fog,
            state: Mutex::new(CeWeatherState { simulation, view: None, parts: Vec::new() }),
        });
        let reach = Aabb { min: camera, max: camera };
        for (part, (definition, image, particles)) in looks.into_iter().enumerate() {
            let fed = Arc::clone(&feed) as Arc<dyn CornerFeed>;
            let look = RunLook::Effect { blend: weather_blend(&definition), nonlinear: definition.nonlinear_tint, mode: 0 };
            let sort_offset = if definition.sort_bias { -0.25 } else { 0.0 };
            scene.materials.push(MaterialEntry { passes: Arc::new(CeFedSprites::new(PARTICLE_ENTRY, look, image, None, fed, part, sort_offset)) });
            let material = MaterialId(scene.materials.len() as u32 - 1);
            let capacity = (particles * 6) as u32;
            layer.instances.push(add_part(scene, placeholder_mesh(capacity, material, camera, reach), Some((cluster.bsp, cluster.cluster))));
        }
        layer.feed = Some(feed);
        layer
    }

    /// The layer's instances, for a frame's visible set (the weather follows
    /// the camera: no fixed bounds to cull by).
    pub fn instances(&self) -> Vec<(u32, f32)> {
        self.instances.iter().map(|&instance| (instance, 1.0)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::effects::weather_halo1::WeatherSystemDefinition;

    fn snow() -> (WeatherSystemDefinition, WeatherTypePopulation) {
        let t = WeatherParticleType {
            name: "flakes".into(),
            fade_distance: [0.0, 1.0, 3.5, 4.5],
            fade_height: [-500.0, -499.0, 500.0, 600.0],
            particle_count: (4.0, 4.0),
            particle_radius: (0.2, 0.3),
            color_lower: [0.5, 1.0, 1.0, 1.0],
            color_upper: [0.5, 1.0, 1.0, 1.0],
            sequences: vec![(1, false)],
            ..WeatherParticleType::default()
        };
        let system = WeatherSystemDefinition { tag: TagRef::default(), types: vec![t] };
        let population = weather_still_population(&system, 0.0, 1).remove(0);
        (system, population)
    }

    /// Halo CE's weather runs on the level clock: falling snow in a wind
    /// gives other corners a second on; a paused clock (the same time)
    /// keeps the corners, and going back to 0 gives the still's again.
    /// Control: the same feed with no physics, no acceleration and no wind
    /// moves only by the drift (0.001 a frame), far less than the fall.
    #[test]
    fn ce_weather_moves_on_the_level_clock() {
        use blam_sim::effects::weather_halo1::{AIR_DENSITY, MASS_OF_DENSITY, WeatherPointPhysics, WeatherWindDefinition};
        let feed_of = |physics: bool| {
            let (mut system, _) = snow();
            if physics {
                let density = 0.03;
                system.types[0].point_physics = Some(WeatherPointPhysics {
                    mass_over_radius_cubed: density * MASS_OF_DENSITY,
                    air_buoyancy: 1.0 - 2.0 * density / (density + AIR_DENSITY),
                    air_friction: 8000.0,
                    ..WeatherPointPhysics::default()
                });
            }
            let populations = weather_still_population(&system, 0.0, 1);
            let wind = physics.then(|| WeatherWind {
                definition: WeatherWindDefinition { velocity: (0.6, 1.0), variation_area: [0.87, 0.35], local_variation_weight: 0.5, local_variation_rate: 1.5, damping: 0.7 },
                direction: [1.0, 0.0, 0.0],
                magnitude: 1.0,
                state: WeatherWindState::new(1),
            });
            let simulation = WeatherSimulation::new(populations, wind, 1, CE_WEATHER_FRAME_RATE);
            let white = Arc::new(Image::Flat(blam_sim::bitmaps::bitmap_texels::TextureImage { rgba: Arc::new(vec![255; 4].into()), width: 1, height: 1, repeat_x: true, repeat_y: true, scale: [1.0; 2] }));
            CeWeatherFeed {
                definitions: system.types.clone(),
                frames: vec![Vec::new()],
                images: system.types.iter().map(|_| Arc::clone(&white)).collect(),
                polyhedra: Vec::new(),
                fog: None,
                state: Mutex::new(CeWeatherState { simulation, view: None, parts: Vec::new() }),
            }
        };
        let camera = blam_sim::camera::flying_camera::FlyingCamera { position: blam_tags::math::RealPoint3d { x: 0.1, y: 0.1, z: 0.1 }, yaw: 0.0, pitch: 0.0, fov_y: 1.2, speed: 1.0 };
        let view = camera.view([640, 360]);
        let places = |feed: &CeWeatherFeed| -> Vec<u8> { feed.corners(0, &view).bytes.to_vec() };
        let positions = |feed: &CeWeatherFeed| -> Vec<[f32; 3]> { feed.state.lock().unwrap().simulation.populations[0].particles.iter().map(|p| p.position).collect() };
        let feed = feed_of(true);
        let still = places(&feed);
        let still_positions = positions(&feed);
        assert!(!still.is_empty(), "snow in view");
        feed.advance_to(1.0);
        let later = places(&feed);
        assert_ne!(later, still, "a second on, the snow has moved");
        feed.advance_to(1.0);
        assert_eq!(places(&feed), later, "paused: the same corners");
        feed.advance_to(0.0);
        assert_eq!(places(&feed), still, "back to 0: the still");
        // How far the particles went in a second, against the control's drift.
        let moved = |feed: &CeWeatherFeed, from: &[[f32; 3]]| -> f32 {
            let now = positions(feed);
            // Box-local positions wrap at 4.5: take the shorter way round.
            let gap = |a: f32, b: f32| { let d = (a - b).abs(); d.min(4.5 - d) };
            now.iter().zip(from).map(|(a, b)| (0..3).map(|k| gap(a[k], b[k]).powi(2)).sum::<f32>().sqrt()).sum::<f32>() / now.len().max(1) as f32
        };
        feed.advance_to(1.0);
        let fall = moved(&feed, &still_positions);
        let control = feed_of(false);
        let control_still = positions(&control);
        control.advance_to(1.0);
        let drift = moved(&control, &control_still);
        assert!((drift - 0.06).abs() < 0.01, "control: only the drift, 60 frames × 0.001: {drift}");
        assert!(fall > 4.0 * drift, "the snow falls and blows ({fall}) beyond the drift ({drift})");
    }

    /// Each visible flake is one screen-facing quad around its place, its
    /// radius out along the view's axes, its alpha faded; a shelter around
    /// the camera leaves no quad.
    #[test]
    fn ce_weather_quads_face_the_screen_where_it_is_not_sheltered() {
        let (system, population) = snow();
        let view = ViewFrame { eye: [0.1, 0.1, 0.1], forward: [1.0, 0.0, 0.0], right: [0.0, -1.0, 0.0], up: [0.0, 0.0, 1.0] };
        let sprites = weather_sprites_for_view(&system.types[0], &population, view.eye, view.forward, &[], &[]);
        assert!(!sprites.is_empty());
        let frames = vec![vec![[0.5, 0.0, 0.5, 0.5]]];
        let corners = ce_weather_corners(&system.types[0], &population, &sprites, &frames, &view);
        assert_eq!(corners.len(), sprites.len() * 6);
        for (quad, sprite) in corners.chunks(6).zip(&sprites) {
            let particle = &population.particles[sprite.particle];
            for corner in quad {
                let off: Vec<f32> = (0..3).map(|k| corner.place[k] - sprite.position[k]).collect();
                assert!(off[0].abs() < 1e-5, "facing the screen: no depth offset");
                let reach = (off[1] * off[1] + off[2] * off[2]).sqrt();
                assert!((reach - particle.radius * 2f32.sqrt()).abs() < 1e-4, "a corner sits √2 radii out");
                assert!((0.5..=1.0).contains(&corner.sprite[0]) && (0.0..=0.5).contains(&corner.sprite[1]), "inside its frame");
                assert!((corner.color[3] - 0.5 * sprite.fade).abs() < 1e-6);
            }
        }
        let shelter = WeatherPolyhedron {
            center: [0.0; 3],
            radius: 1.0,
            planes: vec![[1.0, 0.0, 0.0, -100.0], [-1.0, 0.0, 0.0, -100.0], [0.0, 1.0, 0.0, -100.0], [0.0, -1.0, 0.0, -100.0], [0.0, 0.0, 1.0, -100.0], [0.0, 0.0, -1.0, -100.0]],
        };
        let sheltered = weather_sprites_for_view(&system.types[0], &population, view.eye, view.forward, &[], &[shelter]);
        assert!(ce_weather_corners(&system.types[0], &population, &sheltered, &frames, &view).is_empty());
    }

    /// A weather type's blend is its list number's own (alpha-multiply add
    /// for c10's swamp bugs), not alpha blend; a number past the list
    /// blends as alpha blend.
    #[test]
    fn ce_weather_blends_are_their_list_numbers() {
        let mut definition = WeatherParticleType::default();
        for (number, blend) in [(0, FramebufferBlend::AlphaBlend), (3, FramebufferBlend::Add), (4, FramebufferBlend::Subtract), (7, FramebufferBlend::AlphaMultiplyAdd), (9, FramebufferBlend::AlphaBlend)] {
            definition.blend_function = number;
            assert_eq!(weather_blend(&definition), blend, "{number}");
        }
    }

    /// CE-FX-AUDIT: a weather type drawn `parallel to direction` (b30's
    /// water debris, c10's rain) lies along its particle's velocity, and
    /// with `fade when perpendicular` fades as it turns to face the eye
    /// (`build_sprite`). Control: screen facing, the same particle's quad
    /// lies in the view's plane and keeps its alpha.
    #[test]
    fn ce_weather_parallel_lies_along_its_velocity() {
        let (system, mut population) = snow();
        let view = ViewFrame { eye: [0.1, 0.1, 0.1], forward: [1.0, 0.0, 0.0], right: [0.0, -1.0, 0.0], up: [0.0, 0.0, 1.0] };
        let mut definition = system.types[0].clone();
        definition.render_direction_source = 0;
        for particle in &mut population.particles {
            particle.velocity = [0.0, 0.0, -3.0];
            particle.rotation = 0.0;
        }
        let sprites = weather_sprites_for_view(&definition, &population, view.eye, view.forward, &[], &[]);
        assert!(!sprites.is_empty());
        let frames = vec![vec![[0.0, 0.0, 1.0, 1.0]]];
        let along = |strip: &[[f32; 5]; 4]| [strip[1][0] - strip[0][0], strip[1][1] - strip[0][1], strip[1][2] - strip[0][2]];
        definition.render_mode = 1;
        definition.fade_mode = 1;
        let parallel = ce_weather_strips(&definition, &population, &sprites, &frames, &view);
        definition.render_mode = 0;
        definition.fade_mode = 0;
        let facing = ce_weather_strips(&definition, &population, &sprites, &frames, &view);
        for ((p, p_color), (f, f_color)) in parallel.iter().zip(&facing) {
            let a = along(p);
            assert!(a[0].abs() < 1e-4 && a[1].abs() < 1e-4 && a[2].abs() > 1e-3, "across runs along the fall: {a:?}");
            let b = along(f);
            assert!(b[2].abs() < 1e-4 && b[1].abs() > 1e-3, "control: screen facing runs along the view's right: {b:?}");
            assert!(p_color[3] <= f_color[3] + 1e-6, "fading when perpendicular takes alpha off");
        }
    }
}
