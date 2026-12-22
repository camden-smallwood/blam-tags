//! Flares carried by objects, lights and currently running effect parts.

use std::sync::Arc;

use blam_tags::math::periodic_functions::transition_function_evaluate;
use blam_tags::math::real_math::{length, unit_unless_tiny};

use crate::effects::effect_world::{CarriedNow, PartKey, WorldStep};
use crate::effects::effects::definition::EffectPartKind;
use crate::effects::effects::projectiles::ProjectileWorld;
use crate::effects::effects::started::{EffectHost, PartAt};
use crate::effects::lens_flares::{FlareInput, FlareMath, FlareSprite, LensFlareDefinition};
use crate::objects::light_definitions::{LightDefinition, LitLight};
use crate::objects::light_world::{LightWorld, RunningLight};
use crate::objects::object_attachments::Carried;
use crate::objects::object_functions::FunctionsAt;
use crate::objects::object_placement::ObjectIndex;
use crate::render::render_view::View;
use crate::structures::structure_bsp_constants::ClusterReference;

// Lights use the high bit of `run` for their attachments; reserve a separate
// range so a direct flare and a light's flare can keep independent queries.
const ATTACHMENTS: u32 = 0xC000_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlareSourceKind {
    Attachment,
    Light,
    Effect,
    Projectile,
}

#[derive(Debug, Clone)]
pub struct RunningFlare {
    pub key: PartKey,
    pub definition: Arc<LensFlareDefinition>,
    pub object: Option<ObjectIndex>,
    pub cluster: Option<ClusterReference>,
    pub input: FlareInput,
    pub source: FlareSourceKind,
    pub first_person_only: bool,
}

impl RunningFlare {
    /// Only a direct attachment's color curves can name object functions.
    pub fn sprites(&self, functions: FunctionsAt<'_>, view: &View, time: f64, share: f32, out: &mut Vec<FlareSprite>) {
        self.sprites_at_input(&self.input, Some(functions), view, time, [share; 2], out);
    }

    /// Halo 2 also uses the outer square by itself for reflections that ignore
    /// the inner square. Other games use only `combined`.
    pub fn sprites_at_input(
        &self, input: &FlareInput, functions: Option<FunctionsAt<'_>>, view: &View, time: f64,
        shares: [f32; 2], out: &mut Vec<FlareSprite>,
    ) {
        if self.first_person_only {
            return;
        }
        let functions = functions.filter(|_| self.source == FlareSourceKind::Attachment);
        let time = if self.definition.rules.math == FlareMath::Halo2 && !self.definition.synchronized {
            time + halo2_clock_offset(self.key)
        } else {
            time
        };
        self.definition.sprites_read_by(input, functions, view, time, shares, out);
    }
}

/// Halo 2's draw (0xA98030) uses the low bytes of the flare index's CRC.
/// The persistent key supplies the index so a moving flare keeps its phase.
fn halo2_clock_offset(key: PartKey) -> f64 {
    let mut crc = u32::MAX;
    for byte in key.run.to_le_bytes().into_iter().chain(key.slot.to_le_bytes()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let low_bit = crc & 1;
            crc = (crc >> 1) ^ (0xEDB8_8320 & 0u32.wrapping_sub(low_bit));
        }
    }
    let [fraction, seconds, ..] = (!crc).to_le_bytes();
    f64::from(seconds) + f64::from(fraction) / 256.0
}

#[derive(Default)]
pub struct FlareWorld {
    attachments: Vec<(PartKey, Carried<LensFlareDefinition>)>,
    rows: Vec<RunningFlare>,
    flights: Vec<(u32, f32)>,
}

impl FlareWorld {
    pub(crate) fn new(flares: Vec<Carried<LensFlareDefinition>>) -> Self {
        let mut world = Self::default();
        world.hang(flares);
        world
    }

    pub(crate) fn replace(&mut self, family: &[ObjectIndex], flares: Vec<Carried<LensFlareDefinition>>) {
        self.attachments.retain(|(_, flare)| !family.contains(&flare.at.object));
        self.rows.retain(|flare| flare.object.is_none_or(|object| !family.contains(&object)));
        self.hang(flares);
    }

    fn hang(&mut self, flares: Vec<Carried<LensFlareDefinition>>) {
        let mut slots = std::collections::BTreeMap::<ObjectIndex, u32>::new();
        for flare in flares {
            let slot = slots.entry(flare.at.object).or_default();
            let key = PartKey { run: ATTACHMENTS | flare.at.object.0, slot: *slot };
            *slot += 1;
            self.attachments.push((key, flare));
        }
        self.attachments.sort_by_key(|(key, _)| *key);
    }

    /// Called after the light and projectile worlds update.
    pub(crate) fn step(&mut self, cx: &WorldStep<'_>, lights: &LightWorld, projectiles: &ProjectileWorld) {
        self.rows.clear();
        self.rows.extend(self.attachments.iter().filter_map(|(key, flare)| attachment(*key, flare, cx)));
        self.rows.extend(lights.iter().filter_map(|light| light_flare(light, lights, cx)));

        self.flights.clear();
        self.flights.extend(projectiles.iter().map(|flight| (flight.id, flight.age)));
        for part in cx.started.parts() {
            let EffectPartKind::Flare(definition) = &part.part.kind else { continue };
            let Some(progress) = part.age(cx.moment.time) else { continue };
            let flight_age = match &part.run.host {
                EffectHost::Object(_) | EffectHost::World { .. } => None,
                EffectHost::Flight { projectile } => {
                    let Ok(at) = self.flights.binary_search_by_key(projectile, |(id, _)| *id) else { continue };
                    Some(self.flights[at].1)
                }
            };
            self.rows.extend(effect_flare(&part, definition, cx, progress, flight_age));
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &RunningFlare> {
        self.rows.iter()
    }

    /// Whether time alone can change a submitted flare.
    pub(crate) fn moves(&self) -> bool {
        self.rows.iter().any(|flare| {
            let definition = &flare.definition;
            matches!(flare.source, FlareSourceKind::Effect | FlareSourceKind::Projectile)
                || definition.animates()
        })
    }
}

fn attachment(key: PartKey, flare: &Carried<LensFlareDefinition>, cx: &WorldStep<'_>) -> Option<RunningFlare> {
    let object = cx.states.row(flare.at.object);
    if !object.shown {
        return None;
    }
    let now = cx.states.now(flare);
    Some(RunningFlare {
        key,
        definition: Arc::clone(&flare.definition),
        object: Some(flare.at.object),
        cluster: object.cluster,
        input: attachment_input(&now, flare.definition.rules.math),
        source: FlareSourceKind::Attachment,
        first_person_only: flare.definition.flags.first_person_only,
    })
}

fn attachment_input(now: &CarriedNow<'_>, math: FlareMath) -> FlareInput {
    let [primary, secondary] = now.scales.map(|scale| scale.or_zero());
    let mut input = input_at(now, now.change_color.unwrap_or([1.0; 3]), primary * secondary, 0.0);
    if math != FlareMath::Halo1 {
        // Halo 3 0x14085F990: the posed marker's full scale is used for
        // attachment radii, independently of the attachment's function.
        input.light_scale = length([now.frame[0], now.frame[1], now.frame[2]]);
    }
    input
}

fn light_flare(light: &RunningLight, lights: &LightWorld, cx: &WorldStep<'_>) -> Option<RunningFlare> {
    let light_definition = lights.definition(light.key)?;
    let definition = light_definition.flare()?;
    let now = lights.now(light.key, cx.states)?;
    let input = match light.lit.as_ref()? {
        LitLight::Halo1(lit) => input_at_light(lit.position, lit.forward, lit.up, lit.color, 0.0),
        LitLight::Halo2(_) => {
            let LightDefinition::Halo2(halo2) = light_definition.as_ref() else { return None };
            let (color, scale) = halo2.flare_glow(&now, light.key)?;
            input_at(&now, color, scale, 0.0)
        }
        LitLight::Halo3(lit) => input_at_light(lit.position, lit.forward, lit.up, lit.color, now.age),
        LitLight::Reach(lit) => input_at_light(lit.origin, lit.forward, lit.up, lit.color, now.age),
        LitLight::Halo4(lit) => input_at_light(lit.position, lit.forward, lit.up, lit.color, now.age),
    };
    Some(RunningFlare {
        key: light.key,
        definition: Arc::clone(definition),
        object: light.object,
        cluster: light.listing.as_ref().and_then(|listing| listing.clusters.first().copied()),
        input,
        source: FlareSourceKind::Light,
        first_person_only: light.policy.first_person_only || definition.flags.first_person_only,
    })
}

fn effect_flare(
    part: &PartAt<'_>, definition: &Arc<LensFlareDefinition>, cx: &WorldStep<'_>, progress: f32, flight_age: Option<f32>,
) -> Option<RunningFlare> {
    // A detached part still belongs to its original effect, even when its
    // frame has been left behind.
    let object = match &part.run.host {
        EffectHost::Object(host) => Some(host.object),
        EffectHost::World { .. } | EffectHost::Flight { .. } => None,
    };
    if object.is_some_and(|object| !cx.states.row(object).shown) {
        return None;
    }
    let mut now = cx.started.now(part, cx.states);
    now.frame = part.left.unwrap_or(now.frame);
    let mut scale = part.part.type_specific.into_iter().zip(now.scales)
        .filter(|(applies, _)| *applies)
        .map(|(_, scale)| scale.or_zero())
        .product::<f32>();
    if definition.flags.autofades && part.run.times.duration(part.event).is_some_and(|duration| duration > 0.0) {
        // Halo 3 0x1404F66B0: a running effect uses the part's age, and
        // reduces its scale by the tag's falloff over the event.
        scale *= 1.0 - transition_function_evaluate(definition.falloff, progress);
    }
    let age = match definition.rules.math {
        FlareMath::Halo1 | FlareMath::Halo2 => 0.0,
        // The projectile's own attachments share a synthetic event that
        // outlasts any flight; its duration is not their age. A real effect
        // riding the projectile still reads the current progress of its part.
        FlareMath::Later if part.run.definition.tag.group == Some(u32::from_be_bytes(*b"proj")) => flight_age.unwrap_or(progress),
        FlareMath::Later => progress,
    };
    let input = input_at(&now, now.change_color.unwrap_or([1.0; 3]), scale, age);
    let cluster = cx.around.cluster(input.position).or_else(|| match &part.run.host {
        EffectHost::Object(host) => cx.states.row(host.object).cluster,
        EffectHost::World { cluster, .. } => *cluster,
        EffectHost::Flight { .. } => None,
    });
    Some(RunningFlare {
        key: part.key,
        definition: Arc::clone(definition),
        object: now.object.or(object),
        cluster,
        input,
        source: if flight_age.is_some() { FlareSourceKind::Projectile } else { FlareSourceKind::Effect },
        first_person_only: definition.flags.first_person_only,
    })
}

fn input_at(now: &CarriedNow<'_>, color: [f32; 3], scale: f32, age: f32) -> FlareInput {
    let [fx, fy, fz, _, _, _, ux, uy, uz, x, y, z] = now.frame;
    FlareInput { scale, ..input_at_light([x, y, z], [fx, fy, fz], [ux, uy, uz], color, age) }
}

fn input_at_light(position: [f32; 3], forward: [f32; 3], up: [f32; 3], color: [f32; 3], age: f32) -> FlareInput {
    FlareInput {
        position,
        forward: unit_unless_tiny(forward),
        up: unit_unless_tiny(up),
        color,
        scale: 1.0,
        age,
        light_scale: 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::object_functions::FunctionValue;

    #[test]
    fn a_posed_frame_supplies_the_flare_direction_and_scales_only_attachments() {
        let now = CarriedNow {
            object: None,
            frame: [0.0, 7.0, 0.0, -7.0, 0.0, 0.0, 0.0, 0.0, 7.0, 10.0, 20.0, 30.0],
            functions: FunctionsAt::EMPTY,
            change_color: Some([0.5, 0.75, 1.0]),
            scales: [FunctionValue { value: 0.5, on: true }, FunctionValue { value: 0.75, on: true }],
            time: 3.0,
            age: 3.0,
            made_by_effect: true,
        };
        let input = input_at(&now, [1.0; 3], 0.5, now.age);
        assert_eq!(input.position, [10.0, 20.0, 30.0]);
        assert_eq!(input.forward, [0.0, 1.0, 0.0]);
        assert_eq!(input.up, [0.0, 0.0, 1.0]);
        assert_eq!((input.light_scale, input.scale, input.age), (1.0, 0.5, 3.0));
        let attachment = attachment_input(&now, FlareMath::Later);
        assert_eq!(attachment.forward, input.forward);
        assert_eq!(attachment.up, input.up);
        assert_eq!(attachment.color, [0.5, 0.75, 1.0]);
        assert_eq!((attachment.light_scale, attachment.scale, attachment.age), (7.0, 0.375, 0.0));
    }
}
