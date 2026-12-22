//! Scenario, sky and structure flares. Attached flares run in `FlareWorld`.

use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::{BoundingSphere, length, minus, plus_scaled, unit_unless_tiny};

use crate::effects::effect_world::{CarriedNow, PartKey};
use crate::effects::flare_world::{FlareSourceKind, RunningFlare};
use crate::effects::lens_flares::{FlareInput, LensFlareDefinition};
use crate::models::models::VariantRoll;
use crate::objects::light_definitions::LightDefinition;
use crate::objects::light_locations::LightListing;
use crate::objects::object_definitions::ObjectDefinition;
use crate::objects::object_functions::{FunctionValue, FunctionsAt};
use crate::render::render_lens_flares_halo4::level::{Halo4FlareLight, flag_flares};
use crate::render::render_lens_flares_reach::reach_level_flares;
use crate::render::render_sky_reach::sky_follow;
use crate::render::render_view::View;
use crate::scenario::scenario_level_assembly::{LevelLight, LevelLightDefinition};
use crate::scenario::scenario_zone_state::LoadedLevel;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::Tags;

#[derive(Debug, Clone)]
pub struct LevelFlare {
    pub flare: RunningFlare,
    pub listing: FlareListing,
}

#[derive(Debug, Clone)]
pub enum FlareListing {
    Always,
    Clusters(Arc<[ClusterReference]>),
    Light(LightListing),
    Sky(u16),
    Priority { sphere: BoundingSphere, priority: Option<(f32, f32)>, fade_out: f32 },
}

/// Scenario lights, sky scenery, and lighting-info markers in level order.
/// Classic structure markers are gathered with the CE sky animation.
pub fn level_flares(level: &LoadedLevel, tags: &Tags, notes: &mut Vec<String>) -> Vec<LevelFlare> {
    match level.scenario.game {
        GameId::Halo2 => crate::render::render_lens_flares_halo2::level_flares(level, tags, notes),
        GameId::HaloCe => Vec::new(),
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 => {
            LaterLevelFlares::load(level, tags).flares
        }
    }
}

#[derive(Default)]
pub struct LaterLevelFlares {
    pub flares: Vec<LevelFlare>,
    places: Vec<Place>,
}

enum Place {
    Fixed,
    Sky { root: [f32; 3], parallax: f32 },
    Light(Arc<LightDefinition>),
    Halo4Info(Halo4FlareLight),
}

impl LaterLevelFlares {
    pub fn load(level: &LoadedLevel, tags: &Tags) -> Self {
        let mut out = Self::default();
        for light in &level.assembly.lights.lights {
            let Some(tag) = &light.flare else { continue };
            if light.cinematic_only {
                continue;
            }
            let Some(definition) = tags.noted(tags.runtime::<LensFlareDefinition>(tag, &())) else { continue };
            let Some(listing) = LightListing::of_level(level, &light.search) else { continue };
            let place = match &light.definition {
                LevelLightDefinition::Tag(tag) => {
                    let Some(light) = tags.noted(tags.runtime::<LightDefinition>(tag, &())) else { continue };
                    Place::Light(light)
                }
                LevelLightDefinition::Halo4 { bsp, instance } => {
                    let Some(light) = Halo4FlareLight::of(level, *bsp, *instance) else { continue };
                    Place::Halo4Info(light)
                }
                // Reach places an stli flare at the authored point, not
                // the origin of the light's attenuation application.
                LevelLightDefinition::Reach { .. } => continue,
            };
            out.push(definition, light_input(light), light.cluster, FlareListing::Light(listing), place, FlareSourceKind::Light);
        }
        if level.scenario.game == GameId::HaloReach {
            reach_level_flares(level, tags, &mut out);
        }
        if matches!(level.scenario.game, GameId::Halo4 | GameId::Halo2Amp) {
            flag_flares(level, tags, &mut out);
        }
        out.add_skies(level, tags);
        out
    }

    pub fn input(&self, at: usize, view: &View, time: f64) -> Option<FlareInput> {
        let mut input = self.flares.get(at)?.flare.input;
        match self.places.get(at)? {
            Place::Fixed => {}
            Place::Sky { root, parallax } => input.position = plus_scaled(input.position, minus(view.position, *root), 1.0 - parallax),
            Place::Light(light) => {
                let [x, y, z] = input.position;
                let [fx, fy, fz] = input.forward;
                let [ux, uy, uz] = input.up;
                let [rx, ry, rz] = blam_tags::math::real_math::cross(input.up, input.forward);
                let now = CarriedNow {
                    object: None,
                    frame: [fx, fy, fz, rx, ry, rz, ux, uy, uz, x, y, z],
                    functions: FunctionsAt::EMPTY,
                    change_color: None,
                    scales: [FunctionValue::ON; 2],
                    time,
                    age: time as f32,
                    made_by_effect: false,
                };
                input.color = match &**light {
                    LightDefinition::Halo3(light) => light.lit(&now)?.color,
                    LightDefinition::Reach(light) => light.lit(&now)?.color,
                    LightDefinition::Halo4(light) => {
                        let distance = length(minus(view.position, input.position));
                        if light.camera_fade(distance) <= 1e-4 {
                            return None;
                        }
                        light.lit(&now)?.color
                    }
                    LightDefinition::Halo1(_) | LightDefinition::Halo2(_) => return None,
                };
                input.age = now.age;
            }
            Place::Halo4Info(light) => {
                input.color = light.color(view.position, time)?;
                input.age = time as f32;
            }
        }
        Some(input)
    }

    fn add_skies(&mut self, level: &LoadedLevel, tags: &Tags) {
        for (index, sky) in level.scenario.skies.iter().enumerate() {
            let (Ok(index), Some(tag)) = (u16::try_from(index), sky.sky.as_ref()) else { continue };
            let Some(scenery) = tags.noted(tags.runtime::<ObjectDefinition>(tag, &())) else { continue };
            let model = scenery.model.as_deref();
            let variant = scenery.variant_index("").and_then(|index| scenery.variants.get(index));
            let permutations = model.map(|model| model.region_permutations(variant, VariantRoll::Likeliest)).unwrap_or_default();
            let follow = model.and_then(|model| sky_follow(tags, &tag.path, model));
            for attachment in &scenery.attachments {
                if attachment.tag.group != Some(u32::from_be_bytes(*b"lens")) {
                    continue;
                }
                let Some(definition) = tags.noted(tags.runtime::<LensFlareDefinition>(&attachment.tag, &())) else { continue };
                // Named flares have no root fallback. The empty name places
                // one flare at the sky's root (Reach Sapien 0x140BDCD72).
                let root = attachment.marker.is_empty() || attachment.marker.eq_ignore_ascii_case("root");
                let named = model.into_iter().flat_map(|model| model.drawn_markers(&attachment.marker, &permutations).map(|(_, marker)| marker.frame));
                for frame in root.then_some(IDENTITY_TRANSFORM).into_iter().chain(named.filter(|_| !root)).take(16) {
                    let [fx, fy, fz, _, _, _, ux, uy, uz, x, y, z] = frame;
                    let input = FlareInput {
                        position: [x, y, z],
                        forward: unit_unless_tiny([fx, fy, fz]),
                        up: unit_unless_tiny([ux, uy, uz]),
                        color: [1.0; 3],
                        scale: 1.0,
                        age: 0.0,
                        light_scale: length([fx, fy, fz]),
                    };
                    let place = follow.map_or(Place::Fixed, |(root, parallax)| Place::Sky { root, parallax });
                    self.push(Arc::clone(&definition), input, None, FlareListing::Sky(index), place, FlareSourceKind::Attachment);
                }
            }
        }
    }

    pub(super) fn push_fixed(&mut self, definition: Arc<LensFlareDefinition>, input: FlareInput, listing: FlareListing) {
        self.push(definition, input, None, listing, Place::Fixed, FlareSourceKind::Light);
    }

    fn push(
        &mut self, definition: Arc<LensFlareDefinition>, input: FlareInput, cluster: Option<ClusterReference>,
        listing: FlareListing, place: Place, source: FlareSourceKind,
    ) {
        let flare = RunningFlare {
            key: PartKey { run: u32::MAX, slot: self.flares.len() as u32 },
            first_person_only: definition.flags.first_person_only,
            definition,
            object: None,
            cluster,
            input,
            source,
        };
        self.flares.push(LevelFlare { flare, listing });
        self.places.push(place);
    }
}

fn light_input(light: &LevelLight) -> FlareInput {
    FlareInput { position: light.position, forward: light.forward, up: light.up, color: [1.0; 3], scale: 1.0, age: 0.0, light_scale: 1.0 }
}

/// What a flare hangs from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlareOwner {
    /// A light in the level light list.
    Light(u32),
    /// An object's attachment.
    Object { object: u32, attachment: u32 },
    /// A `light` an object attaches (Reach's `light_submit_lens_flares`),
    /// `light` its place among the object's attached lights.
    ObjectLight { object: u32, light: u32 },
    /// A sky's scenery attachment (`ScenarioModel::skies` index).
    Sky { sky: u32, attachment: u32 },
    /// A lens flare part of the effect an object's attachment starts.
    Effect { object: u32, attachment: u32, part: u32 },
    /// A lens flare part of a projectile's own effect, the projectile fired
    /// by an effect part of an object: one slot of its flights.
    Projectile { object: u32, part: u32, slot: u32 },
}

