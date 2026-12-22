//! Halo CE's structure and sky flares, and their quad and occlusion rules.
//! Object and effect flares use the same rules through `FlareFeature`.

use std::sync::Arc;

use blam_sim::animations::clip_poses::ObjectClips;
use blam_sim::animations::model_animations::AnimationGraphChain;
use blam_sim::effects::effect_world::PartKey;
use blam_sim::effects::flare_world::{FlareSourceKind, RunningFlare};
use blam_sim::effects::lens_flares::{FlareInput, LensFlareDefinition};
use blam_sim::models::render_models::render_model_geometry;
use blam_sim::render::render_lens_flares::{FlareListing, LevelFlare};
use blam_sim::render::render_sky_halo1::{CeSkyAnimation, SkyAnimationRead};
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_level_assembly_halo1::SKY_LIGHT_FLARE_DISTANCE;
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::tag_files::Tags;
use blam_tags::math::matrix_math::rows_transform_point;
use blam_tags::math::real_math::{minus, plus_scaled, unit_unless_tiny};

use crate::rasterizer::rasterizer_occlusion_queries::FlarePatch;
use crate::render::render_quad_batches::flare_patches;

/// `lights_queue_lens_flare` accepts this many flares from the visible sky.
const MAX_QUEUED_SKY_FLARES: usize = 8;

/// Static flare definitions and the placement data that ties some of them to
/// a sky and its animated markers.
#[derive(Default)]
pub(crate) struct CeLevelFlares {
    pub(crate) flares: Vec<LevelFlare>,
    places: Vec<Place>,
}

enum Place {
    Structure,
    SkyDirection([f32; 3]),
    SkyMarker { position: [f32; 3], node: i16, animation: Option<Arc<CeSkyAnimation>> },
}

impl CeLevelFlares {
    pub(crate) fn load(level: &LoadedLevel, tags: &Tags, notes: &mut Vec<String>) -> Self {
        let mut flares = Self::default();
        let Some(assembly) = level.assembly.halo1() else { return flares };

        // Structure marker ranges may overlap. Keep one source and one patch
        // for a marker even when more than one visible cluster lists it.
        for bsp in &assembly.bsps {
            let mut clusters = vec![Vec::new(); bsp.lens_flare_markers.len()];
            for (cluster, entry) in bsp.clusters.iter().enumerate() {
                let (first, count) = entry.lens_flare_markers;
                let first = usize::from(first).min(clusters.len());
                let end = (first + usize::from(count)).min(clusters.len());
                for marker in &mut clusters[first..end] {
                    marker.push(ClusterReference { bsp: bsp.index, cluster: cluster as u16 });
                }
            }
            for (marker, clusters) in bsp.lens_flare_markers.iter().zip(clusters) {
                let Some(tag) = bsp.lens_flares.get(usize::from(marker.lens_flare)).filter(|tag| !tag.is_none()) else { continue };
                let Some(definition) = tags.noted(tags.runtime::<LensFlareDefinition>(tag, &())) else { continue };
                let input = FlareInput { position: marker.position, forward: marker.direction, ..white(0.0) };
                flares.push(definition, input, FlareListing::Clusters(clusters.into()), Place::Structure);
            }
        }

        for (index, sky) in assembly.skies.iter().enumerate() {
            let Some(sky) = sky else { continue };
            let names_markers = sky.lights.iter().any(|light| light.lens_flare.is_some() && !light.lens_flare_marker_name.is_empty());
            let model = sky.model.as_ref().filter(|_| names_markers).and_then(|model| tags.noted(render_model_geometry(model, None, tags)));
            let animation = model.as_ref().and_then(|model| {
                let graph = sky.animation_graph.as_ref().filter(|_| !sky.animations.is_empty())?;
                let graph = tags.noted(tags.runtime::<AnimationGraphChain>(graph, &()))?;
                match CeSkyAnimation::read(&ObjectClips::new(tags), &graph, &sky.animations, &model.nodes) {
                    SkyAnimationRead::Animated(animation) => Some(Arc::from(animation)),
                    SkyAnimationRead::Still(why) => {
                        notes.push(format!("{}: its animations apply nothing ({why})", sky.tag.path));
                        None
                    }
                }
            });
            let places = sky.lights.iter().filter_map(|light| {
                let tag = light.lens_flare.as_ref()?;
                let place = if light.lens_flare_marker_name.is_empty() {
                    Place::SkyDirection(light.direction)
                } else {
                    let marker = model.as_ref()?.markers.iter().find(|marker| marker.name.eq_ignore_ascii_case(&light.lens_flare_marker_name))?;
                    Place::SkyMarker { position: marker.position, node: marker.node_index, animation: animation.clone() }
                };
                Some((tag, place))
            });
            for (tag, place) in places.take(MAX_QUEUED_SKY_FLARES) {
                let Some(definition) = tags.noted(tags.runtime::<LensFlareDefinition>(tag, &())) else { continue };
                flares.push(definition, white(1.0), FlareListing::Sky(index as u16), place);
            }
        }
        flares
    }

    fn push(&mut self, definition: Arc<LensFlareDefinition>, input: FlareInput, listing: FlareListing, place: Place) {
        let flare = RunningFlare {
            key: PartKey { run: u32::MAX, slot: self.flares.len() as u32 },
            first_person_only: definition.flags.first_person_only,
            definition,
            object: None,
            cluster: None,
            input,
            source: FlareSourceKind::Light,
        };
        self.flares.push(LevelFlare { flare, listing });
        self.places.push(place);
    }

    pub(crate) fn input(&self, at: usize, eye: [f32; 3], time: f64) -> Option<FlareInput> {
        let input = self.flares.get(at)?.flare.input;
        let direction = match self.places.get(at)? {
            Place::Structure => return Some(input),
            Place::SkyDirection(direction) => *direction,
            Place::SkyMarker { position, node, animation } => {
                let position = animation.as_ref().and_then(|animation| {
                    let first = usize::try_from(*node).ok()? * 3;
                    let bones = animation.bones_at(time);
                    Some(rows_transform_point(bones.get(first..first + 3)?, *position))
                }).unwrap_or(*position);
                unit_unless_tiny(minus(position, eye))
            }
        };
        Some(FlareInput { position: plus_scaled(eye, direction, SKY_LIGHT_FLARE_DISTANCE), forward: direction.map(|axis| -axis), ..input })
    }
}

fn white(scale: f32) -> FlareInput {
    FlareInput { position: [0.0; 3], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], color: [1.0; 3], scale, age: 0.0, light_scale: 1.0 }
}

/// Test against the picture's depth planes, even though the sprites use
/// CE's own flare projection. CE counts an upright rectangle of whole pixels
/// with at least one pixel to each side of its center (MCC `0x862CB0`).
pub(crate) fn patches(definition: &LensFlareDefinition, input: &FlareInput, view: &View) -> [Option<FlarePatch>; 2] {
    flare_patches(definition, input, view).map(|patch| patch.map(|patch| patch.on_whole_pixels(view.size)))
}
