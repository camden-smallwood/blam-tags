//! Ares `render/render`: the level clock, the scene at a time, and the stage executor.
//!
//! The level's clock and its moment (moved from Baboon's
//! `next::level::debug_frame`). Time (F8-TIME): a still view holds one
//! moment, never the wall clock. The live view runs a [`LevelClock`] on the
//! host's frame time and hands each frame its [`LevelMoment`]: [`scene_at`]
//! gives the executor the scene at that time (`ViewConstants::time`, which
//! every layer's time functions, water, skies, wind and scrolling read per
//! draw), and [`advance_level`] steps what runs by steps (Halo 3's patchy
//! fog by the frame's `dt`, the effect scenery and weather particles to
//! `STILL_TIME` + time, Halo 3's light functions). Tests and stills pass a
//! fixed moment ([`LevelMoment::still`]: no step), so they stay
//! deterministic.

use std::sync::Arc;

use blam_sim::camera::flying_camera::FlyingCamera;
use blam_sim::game::game_time::STILL_TIME;

use crate::render::render_debug_structure::DebugColour;
use crate::render::render_scene::Scene;
use crate::render::render_structure::LevelScene;
use crate::render::render_visibility::{VisibleSet, fov_y};
use crate::render_methods::render_method_submit::MaterialEntry;

/// The longest step the live clock takes in one frame, seconds: a frame
/// after a pause (the panel hidden, the app idle) steps this far, not the
/// whole pause, so no stepped layer runs minutes of simulation at once.
pub const LEVEL_CLOCK_MAX_STEP: f32 = 0.25;

/// One moment of the level: its time (seconds since the view opened, on
/// the level's clock) and the step since the last frame drawn (0 in a
/// still).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LevelMoment {
    pub time: f32,
    pub dt: f32,
}

impl LevelMoment {
    /// A still at `time`: nothing steps.
    #[cfg(any(test, feature = "test-support"))]
    pub fn still(time: f32) -> Self {
        Self { time, dt: 0.0 }
    }
}

/// The live view's clock: the level's time, advanced by the host's frame
/// time while running, each step at most [`LEVEL_CLOCK_MAX_STEP`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LevelClock {
    /// Seconds the level has run.
    pub time: f32,
    /// The host's time at the last tick (egui's `input.time`).
    last: Option<f64>,
}

impl LevelClock {
    /// The moment at the host's time `now`: the step since the last tick
    /// when `running` (0 the first tick, when paused, or when `now` goes
    /// back), clamped to [`LEVEL_CLOCK_MAX_STEP`].
    pub fn tick(&mut self, now: f64, running: bool) -> LevelMoment {
        let dt = match self.last {
            Some(last) if running => ((now - last) as f32).clamp(0.0, LEVEL_CLOCK_MAX_STEP),
            _ => 0.0,
        };
        self.last = Some(now);
        self.time += dt;
        LevelMoment { time: self.time, dt }
    }
}

/// `scene` at `time` seconds: the same meshes, instances, objects and
/// materials (shared, so the caches see the same meshes), with the view's
/// time set. The executor writes it to the view header and every layer
/// reads it per draw (`DrawContext::scene.constants.view.time`).
pub fn scene_at(scene: &Scene, time: f32) -> Scene {
    let mut constants = scene.constants.clone();
    constants.view.time = time;
    Scene {
        meshes: scene.meshes.clone(),
        instances: scene.instances.clone(),
        objects: scene.objects.clone(),
        materials: scene.materials.iter().map(|m| MaterialEntry { passes: Arc::clone(&m.passes) }).collect(),
        constants,
        bounds: scene.bounds,
        moving: scene.moving.clone(),
    }
}

/// Whether the level's picture changes with time in `colour`: the game
/// frame of a level with one (every game's carries some animated layer:
/// water, sky, wind, scrolling textures, particles). The debug colourings
/// are still.
pub fn level_animates(scene: &LevelScene, colour: DebugColour) -> bool {
    colour == DebugColour::Game
        && (scene.halo3.is_some() || scene.reach.is_some() || scene.halo4.is_some() || scene.halo2.is_some() || scene.ce.is_some())
}

/// Run the level's stepped layers to `moment` as seen from `camera` in a
/// `size` pixel view (call after [`crate::render::render_visibility::visible_level`], each frame drawn):
/// Halo 3's light functions take the moment's time and its patchy fog
/// drifts by the moment's step; every game's kept particle sets (effect
/// scenery, Halo 3's weather) run to `STILL_TIME` + time, so time 0 is the
/// still's moment and changes nothing. A still ([`LevelMoment::still`])
/// steps nothing that is not a function of its time.
pub fn advance_level(scene: &LevelScene, camera: &FlyingCamera, size: [u32; 2], moment: LevelMoment) {
    let eye = [camera.position.x, camera.position.y, camera.position.z];
    // The placed cloth on the level's clock (`effects::cloth`): a time that
    // stands (Animate off, a still) steps nothing.
    scene.cloth.advance(moment.time);
    let mut feeds = Vec::new();
    if let Some(halo3) = &scene.halo3 {
        halo3.state.set_frame_time(moment.time);
        if moment.dt > 0.0 {
            halo3.frame.update_at(&halo3.state, &camera.view(size), moment.dt);
        }
        // The effects' water ripples on the same clock, seen from the camera (H3-RIPPLE).
        if let Some(ripples) = &halo3.frame.ripples {
            ripples.advance_to(moment.time, eye);
        }
        if let Some(effects) = &halo3.frame.effects {
            feeds.extend(effects.feeds.iter());
            // The light volumes and beams run on the same clock (FX-AUDIT).
            if let Some(volumes) = &effects.volumes {
                volumes.feed.advance_to(STILL_TIME + moment.time);
            }
        }
    }
    if let Some(halo4) = &scene.halo4
        && let Some(effects) = &halo4.effects
    {
        // REACH-FX-AUDIT: the sets run together with the view's collision heap.
        match &effects.collision_heap {
            Some(heap) => {
                let view = camera.view(size);
                // The observer's field-of-view scale for the LOD distance
                // (Halo 4's reference, `FieldOfViewScale`).
                {
                    use blam_sim::effects::particles::FieldOfViewScale;
                    let field_of_view = FieldOfViewScale(observer_lod_scale(camera, FieldOfViewScale::HALO4_REFERENCE));
                    for feed in &effects.layer.feeds {
                        feed.with_set(|set| set.set_field_of_view(field_of_view));
                    }
                }
                crate::effects::effects::SetFeed::advance_together(&effects.layer.feeds, heap, STILL_TIME + moment.time, &view);
                let planes = view.frustum();
                for feed in &effects.layer.feeds {
                    feed.with_set(|set| set.set_drawn_view(Some(&planes)));
                }
            }
            None => feeds.extend(effects.layer.feeds.iter()),
        }
        // The light volumes and tracers run on the same clock (RH-FX).
        if let Some(strips) = &effects.strips {
            strips.advance_to(STILL_TIME + moment.time);
        }
    }
    // Halo 4's patchy fog: the wind scrolls by the clock's step (H4-PATCHY).
    if let Some(patchy) = scene.halo4.as_ref().and_then(|halo4| halo4.patchy_fog.as_ref()) {
        patchy.advance(moment.dt);
    }
    if let Some(halo2) = &scene.halo2 {
        feeds.extend(halo2.effect_feeds.iter());
        // Objects' light volumes and liquids on the same clock (H2-FX-AUDIT).
        if let Some(sprites) = &halo2.sprites {
            sprites.feed.advance_to(blam_sim::render::render_lens_flares_halo2::OBJECT_FLARE_TIME + moment.time);
        }
        // The lightmap shadow tracker steps on the same clock (a still settles).
        halo2.shadows.set_moment(moment.time, moment.dt);
    }
    if let Some(reach) = &scene.reach {
        // Reach's patchy fog drifts with the wind by the live view's step
        // (its turn and movement come with the frame's view).
        if moment.dt > 0.0
            && let Some(patchy) = &reach.patchy
        {
            patchy.state.advance(&camera.view(size), moment.dt);
        }
        // The effects' water ripples on the same clock, seen from the camera (REACH-RIPPLE).
        if let Some(ripples) = &reach.ripples {
            ripples.advance_to(moment.time, eye);
        }
        // REACH-FX-AUDIT: the sets run together with the view's collision
        // heap (`particles::collision_heap`), from this frame's view.
        match &reach.collision_heap {
            Some(heap) => {
                let view = camera.view(size);
                crate::effects::effects::SetFeed::advance_together(&reach.effect_feeds, heap, STILL_TIME + moment.time, &view);
                let planes = view.frustum();
                for feed in &reach.effect_feeds {
                    feed.with_set(|set| set.set_drawn_view(Some(&planes)));
                }
            }
            None => feeds.extend(reach.effect_feeds.iter()),
        }
        // The light volumes and beams run on the same clock (RH-FX).
        if let Some(parts) = &reach.effect_parts {
            parts.feed.advance_to(STILL_TIME + moment.time);
        }
        if let Some(cheap) = &reach.effect_cheap {
            cheap.feed.advance_to(STILL_TIME + moment.time);
        }
        if let Some(screen) = &reach.screen_effects {
            screen.advance_to(STILL_TIME + moment.time);
        }
    }
    let particles = STILL_TIME + moment.time;
    // Halo CE's effect scenery on the same clock (its own simulations), and
    // its weather (from its still at time 0: §D.1.5 motion and wind).
    if let Some(ce) = &scene.ce {
        if let Some(feed) = &ce.effect_scenery_feed {
            feed.advance_to(particles);
        }
        for feed in ce.weather.iter().filter_map(|layer| layer.feed.as_ref()) {
            feed.advance_to(moment.time);
        }
    }
    // The view this frame draws: the next advance's pulses read it as the
    // game reads the visibility flags `c_particle_emitter::submit` set the
    // frame before (`particles::sim`'s off-screen release).
    let planes = camera.view(size).frustum();
    // The observer's field-of-view scale for the LOD distance, against the
    // game's reference (`FieldOfViewScale`): Halo 3 and ODST 70°, Reach
    // and Halo 4 78° (MCC's suggested field of view).
    use blam_sim::effects::particles::FieldOfViewScale;
    let field_of_view = if scene.halo4.is_some() {
        FieldOfViewScale(observer_lod_scale(camera, FieldOfViewScale::HALO4_REFERENCE))
    } else if scene.reach.is_some() {
        FieldOfViewScale(observer_lod_scale(camera, FieldOfViewScale::REACH_REFERENCE))
    } else if scene.halo3.is_some() {
        FieldOfViewScale(observer_lod_scale(camera, FieldOfViewScale::HALO3_REFERENCE))
    } else {
        FieldOfViewScale::default()
    };
    for feed in feeds {
        feed.with_set(|set| set.set_field_of_view(field_of_view));
        feed.advance_to(particles, eye);
        feed.with_set(|set| set.set_drawn_view(Some(&planes)));
    }
}

/// The observer's `field_of_view_scale` behind `camera` against `reference`
/// (radians), which the particle LOD distance is multiplied by: the
/// observer's horizontal field of view over the reference, whatever the
/// view's shape (`camera::game_fov::observer_fov_scale`). It had been taken
/// at the window's aspect, about 1.13 at the app's usual 1.57 for Halo 3's
/// 70°, where the game has 1.
fn observer_lod_scale(camera: &FlyingCamera, reference: f32) -> f32 {
    blam_sim::render::render_cameras::observer_fov_scale(fov_y(camera), reference)
}

/// Draw `frame` until no draw waits on a pipeline (at most 60 times).
#[allow(clippy::too_many_arguments, reason = "run_frame's inputs")]
#[cfg(any(test, feature = "test-support"))]
pub fn draw_until_ready(
    gpu: &crate::rasterizer::rasterizer::Gpu,
    frame: &crate::render::render_stages::FrameDesc,
    scene: &Scene,
    visible: &VisibleSet,
    caches: &mut crate::cache::ResourceCaches,
    view: &blam_sim::render::render_view::View,
    targets: &crate::rasterizer::rasterizer_render_targets::SceneTargets,
) -> crate::render::render::FrameStats {
    let mut stats = Default::default();
    for _ in 0..60 {
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("draw until ready") });
        stats = crate::render::render::run_frame(gpu, frame, scene, visible, caches, view, &mut encoder, targets);
        gpu.queue.submit([encoder.finish()]);
        caches.end_frame();
        if stats.draws_waiting == 0 && caches.pipelines.pending() == 0 {
            break;
        }
        caches.pipelines.wait_idle();
    }
    stats
}

/// An LDR read-back `rgba` as the app shows it: opaque. The host's blit
/// (`host::egui` `fs_blit_gamma` / `fs_blit_linear`) writes alpha 1 whatever
/// the frame's alpha holds, and that alpha is the games' own scratch (Halo
/// 2's post leaves it 0: its bloom reads it as the self-illumination mask).
/// A still saved with it would show white in any viewer that composites over
/// white (H2-WHITE).
#[cfg(any(test, feature = "test-support"))]
pub fn as_shown(mut rgba: Vec<u8>) -> Vec<u8> {
    for pixel in rgba.as_chunks_mut::<4>().0 {
        pixel[3] = 255;
    }
    rgba
}


#[cfg(test)]
mod level_clock_tests {
    use super::*;


    /// The clock runs by the host's steps while running, at most
    /// [`LEVEL_CLOCK_MAX_STEP`] at once, and holds when paused, on its first
    /// tick and when the host's time goes back.
    #[test]
    fn the_level_clock_steps_by_the_host_and_holds_when_paused() {
        let mut clock = LevelClock::default();
        assert_eq!(clock.tick(10.0, true), LevelMoment { time: 0.0, dt: 0.0 }, "the first tick starts the clock");
        let m = clock.tick(10.1, true);
        assert!((m.dt - 0.1).abs() < 1e-6 && (m.time - 0.1).abs() < 1e-6, "{m:?}");
        let held = clock.tick(11.0, false);
        assert_eq!(held.dt, 0.0, "paused: no step");
        assert!((held.time - 0.1).abs() < 1e-6);
        // Resumed: the step is from the paused tick, not the last running one.
        let resumed = clock.tick(11.05, true);
        assert!((resumed.dt - 0.05).abs() < 1e-5, "{resumed:?}");
        let long = clock.tick(100.0, true);
        assert_eq!(long.dt, LEVEL_CLOCK_MAX_STEP, "a long pause steps at most the cap");
        assert_eq!(clock.tick(50.0, true).dt, 0.0, "time going back steps nothing");
        assert_eq!(LevelMoment::still(3.0), LevelMoment { time: 3.0, dt: 0.0 });
    }
}

/// The level kit tests (shots, clocks, exposure, BSP switches), moved from
/// Baboon's `next::level::{debug_frame, frame_perf, object_location}`.
#[cfg(test)]
#[path = "render_level_tests.rs"]
pub(crate) mod level_tests;
