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
use crate::objects::lights::LightSource;
use crate::objects::object_definitions::ObjectDefinition;
use crate::objects::object_functions::{FunctionValue, FunctionsAt};
use crate::render::render_lens_flares_halo4::level::{Halo4FlareLight, flag_flares};
use crate::render::render_lens_flares_reach::reach_level_flares;
use crate::render::render_lights::{halo3_gives_light, halo3_light_priority};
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
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {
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
    /// `size`: Halo 3 and ODST, the sphere its fade by distance goes by.
    Light { definition: Arc<LightDefinition>, size: Option<BoundingSphere>, source: LightSource },
    Halo4Info(Halo4FlareLight),
}

impl LaterLevelFlares {
    pub fn load(level: &LoadedLevel, tags: &Tags) -> Self {
        let mut out = Self::default();
        for light in &level.assembly.lights.lights {
            let Some(tag) = &light.flare else { continue };
            // `Cinema Only` keeps back a Halo 4 light when it is drawn (H4
            // Sapien 0x140C5C520), not its flare (0x140C7F680).
            if light.cinematic_only && matches!(light.definition, LevelLightDefinition::Tag(_)) {
                continue;
            }
            let Some(definition) = tags.noted(tags.runtime::<LensFlareDefinition>(tag, &())) else { continue };
            let Some(listing) = LightListing::of_level(level, &light.search) else { continue };
            let place = match &light.definition {
                LevelLightDefinition::Tag(tag) => {
                    let Some(definition) = tags.noted(tags.runtime::<LightDefinition>(tag, &())) else { continue };
                    let size = matches!(*definition, LightDefinition::Halo3(_)).then(|| light.halo3_size_sphere(&level.scenario));
                    Place::Light { definition, size, source: light.source }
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
            Place::Light { definition, size, .. } => {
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
                input.color = match &**definition {
                    LightDefinition::Halo3(light) => {
                        if light.first_person_only {
                            return None;
                        }
                        let (_, distance_fade) = halo3_light_priority(light.priority, size.as_ref()?, view);
                        let color = light.lit(&now)?.color;
                        if !halo3_gives_light(color, distance_fade) {
                            return None;
                        }
                        color
                    }
                    LightDefinition::Reach(light) => light.lit(&now)?.color,
                    // Halo 4's level lights are those of its lighting infos.
                    LightDefinition::Halo1(_) | LightDefinition::Halo2(_) | LightDefinition::Halo4(_) => return None,
                };
                input.age = now.age;
            }
            Place::Halo4Info(light) => {
                input.color = light.color(time)?;
                input.age = time as f32;
            }
        }
        Some(input)
    }

    /// The placed `light` the flare at `at` hangs from.
    pub fn light_of(&self, at: usize) -> Option<LightSource> {
        match self.places.get(at)? {
            Place::Light { source, .. } => Some(*source),
            Place::Fixed | Place::Sky { .. } | Place::Halo4Info(_) => None,
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::lens_flares::{FlareReflection, FlareRules};
    use crate::objects::object_lights_halo3::H3LightDefinition;
    use crate::objects::object_lights_halo3::tests::light;

    /// The flares of placed lights are submitted from the lights a view
    /// collected (Halo 3 Sapien `0x140840B70`), and none of 0.08 or less is.
    #[test]
    fn a_dark_or_distant_halo_3_light_has_no_flare() {
        let shows = |definition: H3LightDefinition, away: f32| {
            let mut flares = LaterLevelFlares::default();
            let lens = Arc::new(LensFlareDefinition::bare(&FlareRules::HALO3, vec![FlareReflection::bare()]));
            let input = FlareInput { position: [0.0; 3], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], color: [1.0; 3], scale: 1.0, age: 0.0, light_scale: 1.0 };
            let size = Some(BoundingSphere { center: [0.0; 3], radius: 2.0 });
            let place = Place::Light { definition: Arc::new(LightDefinition::Halo3(definition)), size, source: LightSource::Scenario(7) };
            flares.push(lens, input, None, FlareListing::Always, place, FlareSourceKind::Light);
            assert_eq!(flares.light_of(0), Some(LightSource::Scenario(7)));
            let view = View { position: [away, 0.0, 0.0], fov_scale: 1.0, ..View::default() };
            flares.input(0, &view, 0.0).is_some()
        };
        assert!(shows(light("", Some(0.09), 0.0), 2.0));
        assert!(!shows(light("", Some(0.08), 0.0), 2.0), "too dark");
        assert!(!shows(light("", Some(1.0), 0.0), 100.0), "its fade by distance is 0");
        let mut first_person = light("", Some(1.0), 0.0);
        first_person.first_person_only = true;
        assert!(!shows(first_person, 2.0));
    }
}
