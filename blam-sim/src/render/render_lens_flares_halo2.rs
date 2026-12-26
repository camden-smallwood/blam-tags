//! Where the lens flares of a Halo 2 level come from: its skies' lights and
//! the lights the scenario places. Those of objects and effects are
//! [`FlareWorld`](crate::effects::flare_world::FlareWorld)'s; what a flare
//! draws is [`LensFlareDefinition`]'s.

use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::math::real_math::unit_unless_tiny;

use crate::effects::effect_world::PartKey;
use crate::effects::flare_world::{FlareSourceKind, RunningFlare};
use crate::effects::lens_flares::{FlareInput, LensFlareDefinition};
use crate::objects::light_definitions::LightDefinition;
use crate::objects::light_locations::LightListing;
use crate::objects::lights_halo2::light::H2LightDefinition;
use crate::render::render_lens_flares::{FlareListing, LevelFlare};
use crate::scenario::scenario_level_assembly::{LevelAssembly, LevelLight, LevelLightDefinition};
use crate::scenario::scenario_zone_state::LoadedLevel;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::Tags;

/// `k_maximum_lens_flares_per_sky`: how many of a sky's lights are asked.
const MOST_SKY_LIGHTS: usize = 64;
/// How far from the eye a sky's flare sits (`render_sky_submit_lens_flares`, M
/// `0x6BCD90`).
const SKY_FLARE_DISTANCE: f32 = 1023.875;
/// A light with no more than this left at its distance is not collected, and
/// its flare with it (Sapien `0x9F7580`).
const LEAST_LEFT: f32 = 1e-4;

/// A level's flares, each with the light it shines from.
pub struct Halo2LevelFlares {
    pub flares: Vec<LevelFlare>,
    /// By flare; none for a sky's, whose light never changes.
    lights: Vec<Option<ShiningLight>>,
    /// Holds the placed lights.
    assembly: Arc<LevelAssembly>,
}

struct ShiningLight {
    /// In the assembly's lights.
    placed: usize,
    definition: Arc<LightDefinition>,
}

impl Halo2LevelFlares {
    fn empty(level: &LoadedLevel) -> Self {
        Self { flares: Vec::new(), lights: Vec::new(), assembly: Arc::clone(&level.assembly) }
    }

    /// The skies' flares in the scenario's order, then those of its lights.
    pub fn load(level: &LoadedLevel, tags: &Tags, notes: &mut Vec<String>) -> Self {
        let mut out = Self::empty(level);
        out.add_skies(level, tags, notes);
        out.add_lights(level, tags);
        out
    }

    fn add_skies(&mut self, level: &LoadedLevel, tags: &Tags, notes: &mut Vec<String>) {
        let Some(own) = level.assembly.halo2() else { return };
        for (index, sky) in own.fog.skies.iter().enumerate() {
            let Some(sky) = sky else { continue };
            let Some(tag) = tags.noted(tags.tag(&sky.tag)) else { continue };
            let lights = tag.root().elements("lights");
            if lights.len() > MOST_SKY_LIGHTS {
                notes.push(format!("{} has {} lights; the game shows the lens flares of the first {MOST_SKY_LIGHTS}", sky.tag.path, lights.len()));
            }
            for light in lights.into_iter().take(MOST_SKY_LIGHTS) {
                let Some(flare) = light.reference("lens flare") else { continue };
                let Some(definition) = tags.noted(tags.runtime::<LensFlareDefinition>(flare, &())) else { continue };
                let input = sky_input(turned(sky_direction(&light), sky.global_sky_rotation));
                self.add(definition, input, None, FlareListing::Sky(index as u16), None);
            }
        }
    }

    /// `light_new_from_scenario` (M `0x8EB8E0`) makes a light that has a flare
    /// also with `no illumination`, and its flare is drawn. One that stands in no
    /// cluster no view collects.
    fn add_lights(&mut self, level: &LoadedLevel, tags: &Tags) {
        for (placed, light) in level.assembly.lights.lights.iter().enumerate() {
            if light.flare.is_none() {
                continue;
            }
            let LevelLightDefinition::Tag(tag) = &light.definition else { continue };
            let Some(definition) = tags.noted(tags.runtime::<LightDefinition>(tag, &())) else { continue };
            let Some(flare) = definition.flare().cloned() else { continue };
            let Some(listing) = LightListing::of_level(level, &light.search) else { continue };
            // A light that is dark at the start still flashes later.
            let input = light_input(light, halo2_light(&definition).and_then(|own| own.flare_color_in_level(light, 0.0)).unwrap_or([0.0; 3]));
            let shining = ShiningLight { placed, definition };
            self.add(flare, input, light.cluster, FlareListing::Light(listing), Some(shining));
        }
    }

    fn add(
        &mut self,
        definition: Arc<LensFlareDefinition>,
        input: FlareInput,
        cluster: Option<ClusterReference>,
        listing: FlareListing,
        light: Option<ShiningLight>,
    ) {
        let flare = RunningFlare {
            key: PartKey { run: u32::MAX, slot: self.flares.len() as u32 },
            first_person_only: definition.flags.first_person_only,
            definition,
            object: None,
            cluster,
            input,
            source: FlareSourceKind::Light,
        };
        self.flares.push(LevelFlare { flare, listing });
        self.lights.push(light);
    }

    /// Whether an effect on an object, located in `cluster`, stays awake
    /// whatever the camera's PVS: `effect_update` (H2 Sapien 0x7014C0) asks
    /// 0x81D870 at 0x70152C whether the cluster owns the sky the camera's
    /// cluster sees and, when the effect has an object (+0x48 is not NONE,
    /// 0x701536 to 0x70153C), leaves the effect awake.
    pub fn owns_visible_sky(&self, cluster: ClusterReference, camera: Option<ClusterReference>) -> bool {
        self.assembly.halo2().is_some_and(|own| own.fog.owns_visible_sky(cluster, camera))
    }

    /// Flare `at` as an eye at `eye` sees it at `time`, seconds on the world's
    /// clock. None while its light does not count: too dark, or too far away.
    pub fn input(&self, at: usize, eye: [f32; 3], time: f64) -> Option<FlareInput> {
        let flare = self.flares.get(at)?;
        let Some(ShiningLight { placed, definition }) = self.lights.get(at)? else { return Some(seen_from(flare, eye)) };
        let light = self.assembly.lights.lights.get(*placed)?;
        let own = halo2_light(definition)?;
        let color = own.flare_color_in_level(light, time)?;
        let left = own.lit_in_level(light, time).map_or(1.0, |lit| own.fade(&lit, eye));
        (left > LEAST_LEFT).then(|| light_input(light, color))
    }
}

/// The flares of a level's skies and lights as they stand at the start. A sky's
/// is placed from the eye ([`seen_from`]).
pub fn level_flares(level: &LoadedLevel, tags: &Tags, notes: &mut Vec<String>) -> Vec<LevelFlare> {
    Halo2LevelFlares::load(level, tags, notes).flares
}

/// Sky sources have the same keys here as in the full level collection.
pub fn sky_flares(level: &LoadedLevel, tags: &Tags, notes: &mut Vec<String>) -> Vec<LevelFlare> {
    let mut out = Halo2LevelFlares::empty(level);
    out.add_skies(level, tags, notes);
    out.flares
}

/// `flare` as an eye at `eye` sees it. A flare that a sky lists is placed from
/// the eye, which it goes with; any other stands in the world.
pub fn seen_from(flare: &LevelFlare, eye: [f32; 3]) -> FlareInput {
    let input = flare.flare.input;
    match flare.listing {
        FlareListing::Sky(_) => FlareInput { position: std::array::from_fn(|axis| eye[axis] + input.position[axis]), ..input },
        FlareListing::Always | FlareListing::Clusters(_) | FlareListing::Light(_) | FlareListing::Priority { .. } => input,
    }
}

fn halo2_light(definition: &LightDefinition) -> Option<&H2LightDefinition> {
    match definition {
        LightDefinition::Halo2(light) => Some(light),
        LightDefinition::Halo1(_) | LightDefinition::Halo3(_) | LightDefinition::Reach(_) | LightDefinition::Halo4(_) => None,
    }
}

/// What a light whose value is 1 hands its flare (`light_submit_lens_flares`, M
/// `0x8EC8C0`).
fn light_input(light: &LevelLight, color: [f32; 3]) -> FlareInput {
    FlareInput { position: light.position, forward: light.forward, up: light.up, color, scale: 1.0, age: 0.0, light_scale: 1.0 }
}

/// A white flare at its brightest out in `direction`, facing the eye; placed
/// from the eye.
fn sky_input(direction: [f32; 3]) -> FlareInput {
    FlareInput {
        position: direction.map(|axis| axis * SKY_FLARE_DISTANCE),
        forward: unit_unless_tiny(direction).map(|axis| -axis),
        up: [0.0, 0.0, 1.0],
        color: [1.0; 3],
        scale: 1.0,
        age: 0.0,
        light_scale: 1.0,
    }
}

/// Where a sky's light stands: its `direction` angles, not its `direction
/// vector`.
fn sky_direction(light: &TagStruct<'_>) -> [f32; 3] {
    let angles = light.read_euler2d("direction");
    let (sin_yaw, cos_yaw) = angles.yaw.sin_cos();
    let (sin_pitch, cos_pitch) = angles.pitch.sin_cos();
    [cos_yaw * cos_pitch, sin_yaw * cos_pitch, sin_pitch]
}

/// `[x, y, z]` turned by the sky's `global sky rotation`, radians about up.
fn turned([x, y, z]: [f32; 3], rotation: f32) -> [f32; 3] {
    let (sin, cos) = rotation.sin_cos();
    [cos * x - sin * y, sin * x + cos * y, z]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::lens_flares::{FlareReflection, FlareRules};

    fn flare(listing: FlareListing) -> LevelFlare {
        let definition = LensFlareDefinition::bare(&FlareRules::HALO2, vec![FlareReflection::bare()]);
        LevelFlare {
            flare: RunningFlare {
                key: PartKey { run: u32::MAX, slot: 0 },
                definition: Arc::new(definition),
                object: None,
                cluster: None,
                input: sky_input([1.0, 0.0, 0.0]),
                source: FlareSourceKind::Light,
                first_person_only: false,
            },
            listing,
        }
    }

    /// A sky's flare goes with the eye and faces it; one in the world stays.
    #[test]
    fn a_skys_flare_keeps_its_distance_from_the_eye() {
        let eye = [10.0, 20.0, 30.0];
        let sky = seen_from(&flare(FlareListing::Sky(0)), eye);
        assert_eq!((sky.position, sky.forward), ([1033.875, 20.0, 30.0], [-1.0, 0.0, 0.0]));
        assert_eq!(seen_from(&flare(FlareListing::Always), eye).position, [1023.875, 0.0, 0.0]);
    }

    /// A quarter turn about up takes the x axis to the y axis.
    #[test]
    fn the_skys_rotation_turns_its_flares_about_up() {
        let [x, y, z] = turned([1.0, 0.0, 0.5], std::f32::consts::FRAC_PI_2);
        assert!(x.abs() < 1e-6 && (y - 1.0).abs() < 1e-6 && z == 0.5);
    }
}
