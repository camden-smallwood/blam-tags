//! Halo 2's request-only frame for resources that the activation camera may not see.
//!
//! `Halo2Part::frame_toggled` stages what one view draws: its cluster's fog
//! mode, sky and weather, the lights and casters in reach, the layers its
//! visible parts have. This frame has each of those stages at once, over
//! everything the level can put in it.

use std::collections::BTreeSet;
use std::sync::Arc;

use blam_sim::render::render_view::View;

use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::render::render_layer_filter::extend_warm_placements;
use crate::render::render_lens_flares_halo2::lens_flare_stage_at;
use crate::render::render_lightmap_shadows_halo2::{H2ShadowCaster, add_shadow_targets, shadow_stages};
use crate::render::render_lights_halo2::light_stage_at;
use crate::render::render_scene::Scene;
use crate::render::render_stages::{FrameDesc, StageDesc, StageKind, StageView};
use crate::render::render_sun_glow_halo2::{H2SunSource, sun_glow_stages_at};
use crate::render::render_visibility::VisibleSet;
use crate::render::render_water_halo2::{WATER_REFLECTION_INDEX, reflection_target};
use crate::render::render_weather_halo2::{plates_stage_at, weather_stage_at};

use super::render_player_view_halo2::{
    FOG_LAYER_ENTRIES, FOG_LAYER_NAMES, H2LevelOptions, Halo2Part, add_patchy_target, add_water_alpha_stage, entries,
    h2_level_frame, patchy_stages, selfibloomination_stages, water_reflection_sky_stage,
};

/// Everything one level's frames choose from.
#[derive(Default)]
struct H2Preload<'a> {
    /// The screen quad's instance.
    screen: u32,
    particles: bool,
    holograms: bool,
    /// What the world, decal, sky and water stages draw.
    world: VisibleSet,
    skies: Vec<u32>,
    /// The water plane's height.
    water: Option<f32>,
    water_edge: bool,
    water_alpha_clear: bool,
    selfibloomination: bool,
    /// The forms the level's patchy fogs draw in (`separate layer depths`).
    patchy: BTreeSet<bool>,
    weather: Vec<u32>,
    plates: Vec<u32>,
    flares: Vec<u32>,
    lights: Vec<u32>,
    /// Every caster draws with one pair of materials, and so does every sun.
    caster: Option<&'a H2ShadowCaster>,
    shadow_blur: Option<u32>,
    sun: Option<&'a H2SunSource>,
}

fn placed(instances: &[u32]) -> Vec<(u32, f32)> {
    instances.iter().map(|&index| (index, 1.0)).collect()
}

impl H2Preload<'_> {
    fn frame(&self, view: &View, z_target: ShaderStage) -> FrameDesc {
        let options = H2LevelOptions {
            atmospheric_fog: true,
            sky_fog: true,
            particles: self.particles,
            holograms: self.holograms,
            ..H2LevelOptions::default()
        };
        let mut frame = h2_level_frame(view, self.screen, [0.0; 3], options, z_target);
        // The planar fog layer's other two implementations.
        if let Some(at) = frame.stages.iter().position(|stage| stage.entry == FOG_LAYER_ENTRIES[0]) {
            let layer = frame.stages[at].clone();
            for (&entry, name) in FOG_LAYER_ENTRIES.iter().zip(FOG_LAYER_NAMES).skip(1) {
                frame.stages.push(StageDesc { entry, name, ..layer.clone() });
            }
        }
        // Each target has a fixed index, so they are added in that order.
        if let Some(height) = self.water {
            debug_assert_eq!(frame.targets.len(), WATER_REFLECTION_INDEX);
            frame.targets.push(reflection_target());
            frame.stages.push(water_reflection_sky_stage(view, height, placed(&self.skies)));
            // A view draws the edge or, without one in sight, the clear.
            if self.water_edge {
                add_water_alpha_stage(&mut frame, *view, self.screen, true, false);
            }
            add_water_alpha_stage(&mut frame, *view, self.screen, false, self.water_alpha_clear);
        }
        if self.selfibloomination {
            frame.stages.extend(selfibloomination_stages(*view, self.screen));
        }
        if !self.patchy.is_empty() {
            add_patchy_target(&mut frame, view.size);
            for &separate in &self.patchy {
                frame.stages.extend(patchy_stages(*view, self.screen, separate));
            }
        }
        weather_stage_at(&mut frame, *view, self.weather.clone());
        plates_stage_at(&mut frame, *view, self.plates.clone());
        lens_flare_stage_at(&mut frame, *view, self.flares.clone());
        light_stage_at(&mut frame, *view, Some(placed(&self.lights)));
        if let Some(caster) = self.caster && add_shadow_targets(&mut frame) {
            frame.stages.extend(shadow_stages(caster, view, self.shadow_blur));
        }
        if let Some(sun) = self.sun {
            sun_glow_stages_at(&mut frame, view, sun);
        }
        let world = Arc::new(StageView { view: *view, visible: Some(self.world.clone()), viewport: None });
        for stage in &mut frame.stages {
            if matches!(stage.kind, StageKind::Draw) && stage.view.is_none() {
                stage.view = Some(Arc::clone(&world));
            }
        }
        frame
    }
}

impl Halo2Part {
    /// Build a private plan for `render_view_present::warm_frame`. `warm`
    /// includes the visible instances, the all-headings set and a placement
    /// of every material. Submit the result only through the request-only
    /// path. No visibility, light, fog, weather or shadow state is updated.
    /// `None` for a frame that is not the game's (a debug colouring).
    pub(crate) fn preload_frame(&self, frame: &FrameDesc, scene: &Scene, warm: &VisibleSet, view: &View) -> Option<FrameDesc> {
        if !frame.stages.iter().any(|stage| stage.entry == entries::GAMMA) {
            return None;
        }
        let suns = self.sun_glow.table.as_ref();
        let casters = self.shadows.casters();
        let edited = self.shown_followers();
        let tables = self.tables(edited.as_deref());
        let lights = tables.receivers.iter().map(|receiver| receiver.instance);
        let preload = H2Preload {
            screen: self.screen_instance,
            particles: self.particles_drawn(),
            holograms: self.counts.hologram_parts > 0,
            world: self.preload_world(scene, warm),
            skies: self.skies.iter().map(|&(_, instance)| instance).collect(),
            water: self.water.and(self.water_definition.as_ref()).map(|definition| definition.height),
            water_edge: self.water_edge,
            water_alpha_clear: self.water_alpha_clear,
            selfibloomination: self.selfibloomination && self.water_alpha_clear,
            patchy: self.patchy_definitions.values()
                .filter(|definition| self.counts.patchy_passes > 0 && definition.noise_images > 0)
                .map(|definition| definition.separate_layer_depths)
                .collect(),
            weather: self.weather.iter().map(|&(_, instance)| instance).collect(),
            plates: self.weather_plates.iter().map(|&(_, instance)| instance).collect(),
            flares: self.lens_flares.iter().map(|&(_, instance)| instance).chain(tables.added_flares()).collect(),
            // The light is the draw's, not the material's.
            lights: scene.one_per_material(lights, |_| ()),
            caster: casters.iter().find(|caster| !caster.receivers.is_empty()).or(casters.first()),
            shadow_blur: self.shadow_blur,
            sun: suns.and_then(|table| table.sources.first()),
        };
        Some(preload.frame(view, self.z_target.clone()))
    }

    /// `warm`, and a placement of every material on each lightmap page it is
    /// drawn with: a structure material's page is its section's.
    fn preload_world(&self, scene: &Scene, warm: &VisibleSet) -> VisibleSet {
        let data = Arc::clone(&self.instances.read().unwrap_or_else(std::sync::PoisonError::into_inner));
        let page = |index: u32| data.get(&index).and_then(|data| data.lightmap.as_ref()).map(|page| page.key.clone());
        let mut world = warm.clone();
        extend_warm_placements(scene, &mut world, page, |_| true);
        world
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::render::render_lens_flares_halo2::SkyLensFlare;
    use blam_sim::render::render_lightmap_shadows_halo2::{Halo2LightmapShadow, Halo2ShadowCaster, Halo2ShadowCasting};
    use crate::render::render_lens_flares_halo2::LENS_FLARE_ENTRY;
    use crate::render::render_lightmap_shadows_halo2::{SHADOW_APPLY, SHADOW_BLUR, SHADOW_GENERATE};
    use crate::render::render_lights_halo2::{LIGHT_ALBEDO, LIGHT_DIFFUSE};
    use crate::render::render_patchy_fog_halo2::{COMPOSITE_SEPARATE, COMPOSITE_UNION, LAYERS_SEPARATE, LAYERS_UNION};
    use crate::render::render_stages::TargetRef;
    use crate::render::render_sun_glow_halo2::{SUN_GLOW_BLUR, SUN_GLOW_COPY, SUN_GLOW_HALO, SUN_GLOW_MASK_ENTRY};
    use crate::render::render_water_halo2::{ALPHA_CLEAR, WATER_EDGE_BLEND};
    use crate::render::render_weather_halo2::{PLATES_ENTRY, WEATHER_ENTRY};
    use crate::render::views::render_player_view_halo2::z_target_stage;
    use crate::render_methods::render_method_submit::EntryName;

    fn view() -> View {
        blam_sim::camera::flying_camera::FlyingCamera::default().view([640, 480])
    }

    fn drawn(frame: &FrameDesc, entry: EntryName) -> Vec<Vec<u32>> {
        frame.stages.iter().filter(|stage| stage.entry == entry).map(|stage| {
            let visible = stage.view.as_ref().and_then(|view| view.visible.as_ref()).expect("a list of its own");
            visible.instances.iter().map(|&(index, _)| index).collect()
        }).collect()
    }

    fn assert_targets_exist(frame: &FrameDesc) {
        for stage in &frame.stages {
            for target in stage.targets.color.iter().chain(&stage.targets.depth).chain(&stage.targets.inputs) {
                if let TargetRef::Frame(index) = target {
                    assert!((*index as usize) < frame.targets.len(), "{} draws into {target:?}", stage.name);
                }
            }
        }
    }

    /// Each pass a view adds for its cluster, fog, lights or visible parts
    /// is there whatever this view sees, over everything the level has for
    /// it.
    #[test]
    fn h2_preload_has_every_pass_a_view_can_add() {
        let caster = H2ShadowCaster {
            caster: Halo2ShadowCaster {
                object: 0,
                instance: 0,
                light: Halo2LightmapShadow::new([0.0; 3], 0.5, 0.5, [0.0, 0.0, -1.0]).unwrap(),
                casting: Halo2ShadowCasting::default(),
                radius: 0.5,
                opacity: 1.0,
            },
            mirror: 40,
            receivers: vec![41, 42],
        };
        let light = SkyLensFlare {
            light: 0,
            flare: blam_tags_definitions::runtime::TagReference { group: Some(u32::from_be_bytes(*b"lens")), path: "sun".to_owned() },
            direction: [1.0, 0.0, 0.0],
        };
        let sun = H2SunSource { sky: 0, light, rotation: 0.0, square: 50, halo: 51 };
        let frame = H2Preload {
            screen: 9,
            particles: true,
            holograms: true,
            world: VisibleSet { instances: placed(&[1, 2, 3]), objects: Vec::new() },
            skies: vec![2, 3],
            water: Some(1.0),
            water_edge: true,
            water_alpha_clear: true,
            selfibloomination: true,
            patchy: BTreeSet::from([false, true]),
            weather: vec![10, 11],
            plates: vec![12],
            flares: vec![13, 14],
            lights: vec![20],
            caster: Some(&caster),
            shadow_blur: Some(43),
            sun: Some(&sun),
        }.frame(&view(), z_target_stage(0.01, 1024.0, 0.01));

        let (world, screen) = (vec![1, 2, 3], vec![9]);
        for entry in FOG_LAYER_ENTRIES.into_iter().chain([entries::WATER, entries::SELFIBLOOMINATION, WATER_EDGE_BLEND]) {
            assert_eq!(drawn(&frame, entry), std::slice::from_ref(&world), "{entry:?}");
        }
        // The view's sky, then the reflection's.
        assert_eq!(drawn(&frame, entries::SKY), [world, vec![2, 3]]);
        // The water's clear and the bloom layer's.
        assert_eq!(drawn(&frame, ALPHA_CLEAR), [screen.clone(), screen.clone()]);
        for entry in [entries::ATMOSPHERIC_FOG, entries::SKY_FOG, LAYERS_UNION, LAYERS_SEPARATE, COMPOSITE_UNION, COMPOSITE_SEPARATE] {
            assert_eq!(drawn(&frame, entry), std::slice::from_ref(&screen), "{entry:?}");
        }
        for (entry, instances) in [
            (WEATHER_ENTRY, vec![10, 11]),
            (PLATES_ENTRY, vec![12]),
            (LENS_FLARE_ENTRY, vec![13, 14]),
            (LIGHT_ALBEDO, vec![20]),
            (LIGHT_DIFFUSE, vec![20]),
            (SHADOW_GENERATE, vec![40]),
            (SHADOW_BLUR[0], vec![43]),
            (SHADOW_BLUR[1], vec![43]),
            (SHADOW_APPLY, vec![41, 42]),
        ] {
            assert_eq!(drawn(&frame, entry), [instances], "{entry:?}");
        }
        for entry in [SUN_GLOW_MASK_ENTRY, SUN_GLOW_COPY, SUN_GLOW_HALO].into_iter().chain(SUN_GLOW_BLUR) {
            assert!(!drawn(&frame, entry).is_empty(), "{entry:?}");
        }
        assert!(frame.stages.iter().any(|stage| stage.name == "z as target"), "the fog reads the depth as colour");
        assert_targets_exist(&frame);
    }

    /// A level without the optional layers asks for none of them, and its
    /// world stages still draw the level's own list.
    #[test]
    fn h2_preload_leaves_out_what_the_level_lacks() {
        let world = VisibleSet { instances: placed(&[1]), objects: Vec::new() };
        let frame = H2Preload { screen: 9, world, ..H2Preload::default() }.frame(&view(), z_target_stage(0.01, 1024.0, 0.01));
        for entry in [
            WATER_EDGE_BLEND, ALPHA_CLEAR, entries::SELFIBLOOMINATION, LAYERS_UNION, LAYERS_SEPARATE, WEATHER_ENTRY,
            PLATES_ENTRY, LENS_FLARE_ENTRY, LIGHT_DIFFUSE, SHADOW_GENERATE, SHADOW_APPLY, SUN_GLOW_HALO,
        ] {
            assert!(drawn(&frame, entry).is_empty(), "{entry:?}");
        }
        assert_eq!(drawn(&frame, entries::DECALS_LATE), [vec![1]]);
        assert_targets_exist(&frame);
    }
}
