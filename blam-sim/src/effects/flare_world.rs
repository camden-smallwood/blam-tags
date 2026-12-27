//! Flares carried by objects, lights and currently running effect parts.

use std::sync::Arc;

use blam_tags::math::periodic_functions::transition_function_evaluate;
use blam_tags::math::periodic_functions_halo2::transition_function_evaluate as halo2_transition;
use blam_tags::math::real_math::{length, unit_unless_tiny};

use crate::effects::effect_world::{CarriedNow, PartKey, WorldStep};
use crate::effects::effects::definition::EffectPartKind;
use crate::effects::effects::projectiles::ProjectileWorld;
use crate::effects::effects::started::{EffectHost, PartAt};
use crate::effects::lens_flares::{FlareInput, FlareMath, FlareSprite, LensFlareDefinition, split_color};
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
            let Some(progress) = part.flare_age(cx.moment.time) else { continue };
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
        // A light that flickers is no row while it is off.
        self.attachments.iter().any(|(_, flare)| flare.definition.attached.is_some_and(|light| light.animates())) || self.rows.iter().any(|flare| {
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
    let mut input = attachment_input(&now, flare.definition.rules.math);
    if let Some(light) = &flare.definition.attached {
        input = light.lit(input, flare.at.object, cx.moment.time)?;
    }
    Some(RunningFlare {
        key,
        definition: Arc::clone(&flare.definition),
        object: Some(flare.at.object),
        cluster: object.cluster,
        input,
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
    let input = match (light_definition.as_ref(), light.lit.as_ref()) {
        // By the light's datum, which counts where the light itself may draw
        // nothing.
        (LightDefinition::Halo4(halo4), _) if light.on => {
            let (color, scale) = halo4.flare_glow(&now)?;
            input_at(&now, color, scale, now.age)
        }
        (LightDefinition::Halo2(halo2), Some(LitLight::Halo2(_))) => {
            let (color, scale) = halo2.flare_glow(&now, light.key)?;
            input_at(&now, color, scale, 0.0)
        }
        (_, Some(LitLight::Halo1(lit))) => input_at_light(lit.position, lit.forward, lit.up, lit.color, 0.0),
        (_, Some(LitLight::Halo3(lit))) => scaled_with_its_light(input_at_light(lit.position, lit.forward, lit.up, lit.color, now.age), &now),
        // At the marker (Reach Sapien 0x1410A2C56 takes the marker's own place),
        // not at a frustum's tip, which lies behind it.
        (_, Some(LitLight::Reach(lit))) => scaled_with_its_light(input_at_light(lit.position, lit.forward, lit.up, lit.color, now.age), &now),
        (_, Some(LitLight::Halo2(_) | LitLight::Halo4(_)) | None) => return None,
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

/// A light's flare with the scale that the light's datum holds: the value of its
/// attachment's primary scale, which an attached light's color has in it as
/// well, or what the effect that made it gave. Halo 3 Sapien 0x140967F90 passes
/// what 0x140968990 wrote, ODST 0x140A04C50 what 0x140A05650 wrote, and Reach
/// 0x1410A2B60 what 0x1410A3770 wrote.
fn scaled_with_its_light(input: FlareInput, now: &CarriedNow<'_>) -> FlareInput {
    FlareInput { scale: now.scales[0].or_zero(), ..input }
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
    let duration = part.run.times.duration(part.event);
    let mut color = now.change_color.unwrap_or([1.0; 3]);
    let age = match definition.rules.math {
        FlareMath::Halo1 | FlareMath::Speartest => 0.0,
        FlareMath::Halo2 => {
            scale *= halo2_event_dimming(definition.falloff, duration, progress);
            0.0
        }
        // The projectile's own attachments share a synthetic event that
        // outlasts any flight; its duration is not their age, nor do they fade
        // by it. A real effect riding the projectile still reads the current
        // progress of its part.
        FlareMath::Later if part.run.definition.tag.group == Some(u32::from_be_bytes(*b"proj")) => flight_age.unwrap_or(progress),
        FlareMath::Later => {
            (color, scale) = event_fade(definition, duration, progress, color, scale);
            progress
        }
    };
    let input = input_at(&now, color, scale, age);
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

/// What an effect's lens flare keeps of `color` and `scale` at `age`, its share
/// of an event of `duration` seconds, from Halo 3 on. The scale falls by the
/// tag's `falloff function` whatever the flags say (Halo 3 Sapien 0x1404F66B0,
/// ODST 0x14055E180, Reach 0x1405BFA30, Halo 4 0x14064C880, Halo 2 Anniversary
/// 0x14064A760). The submit then moves what the color has over 1 into the scale
/// and, without `don't autofade`, darkens the color by the age (0x1408378F0,
/// 0x1408C4370, 0x140B943C0, 0x140C2CC30, 0x140C2BDC0).
fn event_fade(definition: &LensFlareDefinition, duration: Option<f32>, age: f32, color: [f32; 3], scale: f32) -> ([f32; 3], f32) {
    let lasts = duration.is_some_and(|duration| duration != 0.0);
    let scale = if lasts { scale * (1.0 - transition_function_evaluate(definition.falloff, age)) } else { scale };
    if !definition.flags.autofades {
        return (color, scale);
    }
    let (color, scale) = split_color(color, scale);
    (color.map(|channel| channel * (1.0 - age)), scale)
}

/// An event Halo 2 fades a flare over whatever its age: one longer than this.
const SHORTEST_FADING_EVENT: f32 = 0.033_433_337;

/// What Halo 2 keeps of an effect's lens flare `progress` through an event of
/// `duration` seconds (H2 MCC Sapien 0x6FCDD0, from 0x6FD045): an event
/// longer than [`SHORTEST_FADING_EVENT`], or one that is through, fades from
/// 1 to 0 as it ages, a shorter one stays at 1; the flare keeps 1 less its
/// `falloff function` of 1 less that fade (0x6FD0C8, by
/// `transition_function_evaluate` 0x6D6890). One of no duration keeps all.
fn halo2_event_dimming(falloff: u8, duration: Option<f32>, progress: f32) -> f32 {
    let Some(duration) = duration.filter(|duration| *duration != 0.0) else { return 1.0 };
    let fade = if duration > SHORTEST_FADING_EVENT || progress >= 1.0 { (1.0 - progress).clamp(0.0, 1.0) } else { 1.0 };
    1.0 - halo2_transition(falloff, 1.0 - fade)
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

    /// H2 MCC Sapien 0x6FCDD0: an effect's lens flare keeps 1 less its
    /// falloff of how far its event has gone, over an event longer than a
    /// tick; a shorter one stays whole until it is through, and one of no
    /// duration isn't dimmed. Falloff 0 is the age itself.
    #[test]
    fn a_halo2_effect_flare_dims_over_its_event() {
        assert_eq!(halo2_event_dimming(0, Some(2.0), 0.0), 1.0);
        assert_eq!(halo2_event_dimming(0, Some(2.0), 0.25), 0.75);
        assert_eq!(halo2_event_dimming(0, Some(2.0), 1.0), 0.0);
        assert_eq!(halo2_event_dimming(0, Some(0.02), 0.5), 1.0, "a tick's event is not faded while it runs");
        assert_eq!(halo2_event_dimming(0, Some(0.02), 1.0), 0.0, "but is once it is through");
        assert_eq!(halo2_event_dimming(0, Some(0.0), 0.5), 1.0);
        assert_eq!(halo2_event_dimming(0, None, 0.5), 1.0);
        // Another falloff bends the same fade.
        let bent = halo2_event_dimming(3, Some(2.0), 0.25);
        assert_eq!(bent, 1.0 - halo2_transition(3, 0.25));
    }

    /// From Halo 3 on an effect's flare shrinks over its event with or without
    /// `don't autofade`, which only keeps its color from darkening; that takes
    /// place after the color's part over 1 went into the scale. Falloff 0 is
    /// the age itself.
    #[test]
    fn a_later_effect_flare_shrinks_whatever_its_autofade() {
        let mut flare = LensFlareDefinition::bare(&FlareRules::HALO4, vec![FlareReflection::bare()]);
        flare.falloff = 0;
        flare.flags.autofades = false;
        let fade = |flare: &LensFlareDefinition, duration| event_fade(flare, duration, 0.25, [4.0, 2.0, 0.0], 1.0);
        assert_eq!(fade(&flare, Some(2.0)), ([4.0, 2.0, 0.0], 0.75));
        flare.flags.autofades = true;
        assert_eq!(fade(&flare, Some(2.0)), ([0.75, 0.375, 0.0], 3.0));
        assert_eq!(fade(&flare, Some(0.0)), ([0.75, 0.375, 0.0], 4.0), "an event of no length has no falloff");
    }

    use blam_tags::game::GameId;
    use blam_tags::math::matrix_math::translation;
    use blam_tags_definitions::runtime::TagReference;

    use crate::animations::clip_poses::ObjectClips;
    use crate::effects::effects::definition::{EffectDefinition, EffectTrigger};
    use crate::effects::effects::started::{EffectHost, PlacedEffect, StartedEffects};
    use crate::effects::lens_flares::{FlareCurve, FlareReflection, FlareRules, view_ahead};
    use crate::effects::particles::collision_heap::ParticleHeap;
    use crate::effects::surroundings::{GridSurroundings, SurfaceHit, SurfaceTest, SurroundingLight, Surroundings, WindUse};
    use crate::game::world_clock::WorldClock;
    use crate::objects::light_locations::{LightListing, LightSearch};
    use crate::objects::object_attachments::{CarriedSource, CarriedThings, Scales};
    use crate::objects::object_definitions::AttachmentPolicy;
    use crate::objects::object_functions::names::FunctionName;
    use crate::objects::object_markers::{Follow, MarkerAt};
    use crate::objects::object_placement::{LevelObject, LevelObjects, test_placed_object};
    use crate::objects::object_states::{ObjectMoment, ObjectStates};
    use crate::physics::point_physics::Medium;
    use crate::render::rasterizer_performance_throttles::LevelThrottles;
    use crate::structures::structure_bsp_constants::ClusterReference;
    use crate::tag_files::object_load::{ObjectLoadSettings, load_object};
    use crate::tag_files::test_kits;

    const UNSCALED: Scales = Scales { primary: FunctionName::NONE, secondary: FunctionName::NONE };

    fn cluster(cluster: u16) -> ClusterReference {
        ClusterReference { bsp: 0, cluster }
    }

    /// Objects of Halo 3 at `places`, each the root of its own family.
    fn objects_at(places: &[[f32; 3]]) -> ObjectStates {
        let kit = test_kits::documents(GameId::Halo3, Vec::new());
        let objects = (0..).zip(places)
            .map(|(at, place)| LevelObject { root: ObjectIndex(at), ..test_placed_object(at, "", translation(*place)) })
            .collect();
        ObjectStates::new(Arc::new(LevelObjects { game: GameId::Halo3, objects, ..LevelObjects::default() }), &ObjectClips::new(&kit.tags()))
    }

    /// A Halo 3 flare on the origin of `object`.
    fn hung(object: u32) -> Carried<LensFlareDefinition> {
        Carried {
            definition: Arc::new(LensFlareDefinition::bare(&FlareRules::HALO3, vec![FlareReflection::bare()])),
            at: MarkerAt { object: ObjectIndex(object), marker: None, node: 0, local: translation([0.0; 3]), follow: Follow::Node },
            scales: UNSCALED,
            change_color: None,
            source: CarriedSource::Attachment { index: 0 },
            policy: AttachmentPolicy::default(),
        }
    }

    /// One tick on from where `clock` is.
    fn tick(clock: &mut WorldClock) -> ObjectMoment<'static> {
        let step = clock.advance_ticks(1);
        ObjectMoment { time: clock.seconds(), dt: step.seconds() as f32, step, eyes: &[] }
    }

    fn step_flares(world: &mut FlareWorld, states: &ObjectStates, started: &StartedEffects, around: &dyn Surroundings, moment: ObjectMoment<'_>) {
        let (throttles, heap) = (LevelThrottles::default(), ParticleHeap::default());
        let cx = WorldStep { states, started, around, moment, throttles: &throttles, heap: &heap };
        world.step(&cx, &LightWorld::default(), &ProjectileWorld::default());
    }

    /// Each attachment flare's object, place and cluster after a step.
    fn listed(world: &mut FlareWorld, states: &ObjectStates, clock: &mut WorldClock) -> Vec<(Option<ObjectIndex>, [f32; 3], Option<ClusterReference>)> {
        step_flares(world, states, &StartedEffects::default(), &GridSurroundings::default(), tick(clock));
        world.iter().map(|flare| (flare.object, flare.input.position, flare.cluster)).collect()
    }

    /// An object's edit takes its flares along: moved into cluster 1 they are
    /// listed there at its new place, and an object that is gone lists none.
    /// The control: an object left alone keeps its place and cluster.
    #[test]
    fn an_edited_objects_flares_are_collected_where_it_went() {
        let mut states = objects_at(&[[3.0, 0.0, 0.0], [3.0, 1.0, 0.0], [3.0, 2.0, 0.0]]);
        for object in 0..3 {
            states.set_cluster(ObjectIndex(object), Some(cluster(0)));
        }
        let mut world = FlareWorld::new(vec![hung(0), hung(1), hung(1), hung(2)]);
        let mut clock = WorldClock::for_game(GameId::Halo3);
        let before = listed(&mut world, &states, &mut clock);
        assert_eq!(before.len(), 4);
        assert!(before.iter().all(|(_, _, at)| *at == Some(cluster(0))), "{before:?}");

        states.set_transform(ObjectIndex(1), translation([8.0, 1.0, 0.0]));
        states.set_cluster(ObjectIndex(1), Some(cluster(1)));
        states.set_shown(ObjectIndex(2), false);
        let after = listed(&mut world, &states, &mut clock);
        let zero = Some(ObjectIndex(0));
        let one = Some(ObjectIndex(1));
        assert_eq!(
            after,
            [
                (zero, [3.0, 0.0, 0.0], Some(cluster(0))),
                (one, [8.0, 1.0, 0.0], Some(cluster(1))),
                (one, [8.0, 1.0, 0.0], Some(cluster(1))),
            ]
        );
    }

    /// The flares of an object built again join those the level has, in a
    /// level that had some and in one that had none; what it carried before
    /// goes.
    #[test]
    fn a_rebuilt_objects_flares_join_the_levels() {
        let states = objects_at(&[[3.0, 0.0, 0.0], [9.0, 0.0, 0.0]]);
        for loaded in [vec![], vec![hung(0), hung(1)]] {
            let mut world = FlareWorld::new(loaded.clone());
            world.replace(&[ObjectIndex(1)], vec![hung(1), hung(1), hung(1)]);
            let mut clock = WorldClock::for_game(GameId::Halo3);
            let objects: Vec<_> = listed(&mut world, &states, &mut clock).into_iter().map(|(object, ..)| object).collect();
            let level = if loaded.is_empty() { vec![] } else { vec![Some(ObjectIndex(0))] };
            assert_eq!(objects, [level, vec![Some(ObjectIndex(1)); 3]].concat());
        }
    }

    /// An object's flare follows the object, which has no mesh at all: moved
    /// 200 units it is drawn 200 units on, and hidden it is not listed.
    #[test]
    fn an_object_flare_follows_its_object_not_the_objects_mesh() {
        let mut states = objects_at(&[[10.0, 2.0, 1.0]]);
        let mut world = FlareWorld::new(vec![hung(0)]);
        let mut clock = WorldClock::for_game(GameId::Halo3);
        let drawn = |world: &FlareWorld| {
            let mut out = Vec::new();
            for flare in world.iter() {
                flare.sprites(FunctionsAt::EMPTY, &view_ahead(), 0.0, 1.0, &mut out);
            }
            out.iter().map(|sprite| sprite.center).collect::<Vec<_>>()
        };
        let near = |drawn: &[[f32; 3]], at: [f32; 3]| drawn.len() == 1 && (0..3).all(|axis| (drawn[0][axis] - at[axis]).abs() < 1e-3);
        listed(&mut world, &states, &mut clock);
        let start = drawn(&world);
        assert!(near(&start, [10.0, 2.0, 1.0]), "{start:?}");
        states.set_transform(ObjectIndex(0), translation([210.0, 2.0, 1.0]));
        listed(&mut world, &states, &mut clock);
        let moved = drawn(&world);
        assert!(near(&moved, [210.0, 2.0, 1.0]), "{moved:?}");
        states.set_shown(ObjectIndex(0), false);
        assert!(listed(&mut world, &states, &mut clock).is_empty());
    }

    /// Halo 2 hands a light's flare its light's place without the marker's
    /// scale, which an attachment's flare takes: with `scale by marker` a
    /// reflection of radius 3 is 3 on a light whose marker is scaled 2, and 6
    /// on an attachment.
    #[test]
    fn a_halo_2_lights_flare_ignores_its_markers_scale() {
        let now = CarriedNow {
            object: None,
            frame: [-2.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 2.0, 10.0, 0.0, 0.0],
            functions: FunctionsAt::EMPTY,
            change_color: None,
            scales: [FunctionValue::ON; 2],
            time: 0.0,
            age: 0.0,
            made_by_effect: false,
        };
        let growing = FlareReflection { radius: FlareCurve::Bounds([1.0, 3.0]), ..FlareReflection::bare() };
        let mut flare = LensFlareDefinition::bare(&FlareRules::HALO2, vec![growing]);
        flare.flags.scale_by_marker = true;
        let extent = |input: &FlareInput| {
            let mut out = Vec::new();
            flare.sprites(input, FunctionsAt::EMPTY, &view_ahead(), 0.0, 1.0, &mut out);
            out[0].extent
        };
        let light = input_at(&now, [1.0; 3], 1.0, 0.0);
        assert_eq!(light.light_scale, 1.0);
        assert_eq!(extent(&light), [3.0; 2]);
        assert_eq!(extent(&attachment_input(&now, FlareMath::Halo2)), [6.0; 2], "the control: an attachment's");
    }

    /// A Halo 3, ODST or Reach light at half its primary scale submits a flare
    /// of half the scale, besides the color that has the half in it.
    #[test]
    fn a_lights_flare_shrinks_with_its_primary_scale() {
        let now = CarriedNow {
            object: None,
            frame: translation([10.0, 0.0, 0.0]),
            functions: FunctionsAt::EMPTY,
            change_color: None,
            scales: [FunctionValue { value: 0.5, on: true }, FunctionValue { value: 0.25, on: true }],
            time: 0.0,
            age: 0.0,
            made_by_effect: false,
        };
        let lit = input_at_light([10.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.5; 3], 2.0);
        let input = scaled_with_its_light(lit, &now);
        assert_eq!((input.scale, input.color, input.age), (0.5, [0.5; 3], 2.0));
    }

    /// The grid, in cluster 2 past x 50.
    #[derive(Debug, Default)]
    struct Clustered(GridSurroundings);

    impl Surroundings for Clustered {
        fn first_hit(&self, from: [f32; 3], step: [f32; 3], test: &SurfaceTest) -> Option<SurfaceHit> {
            self.0.first_hit(from, step, test)
        }
        fn medium(&self, at: [f32; 3]) -> Medium {
            self.0.medium(at)
        }
        fn current(&self, at: [f32; 3]) -> [f32; 3] {
            self.0.current(at)
        }
        fn wind(&self, at: [f32; 3], time: f64, use_: WindUse) -> [f32; 3] {
            self.0.wind(at, time, use_)
        }
        fn cluster(&self, at: [f32; 3]) -> Option<ClusterReference> {
            (at[0] > 50.0).then(|| cluster(2))
        }
        fn light(&self, at: [f32; 3]) -> SurroundingLight {
            self.0.light(at)
        }
        fn sheltered(&self, at: [f32; 3], top: f32) -> bool {
            self.0.sheltered(at, top)
        }
        fn light_listing(&self, search: &LightSearch) -> Option<LightListing> {
            self.0.light_listing(search)
        }
    }

    /// Halo 3's Covenant cruiser `running` effect: one event of 3 to 8
    /// seconds with two lens flare parts (`engines`, which does not autofade).
    const CRUISER: &str = r"objects\levels\dlc\midship\cov_cruiser\fx\running";

    /// With `BLAM_TEST_H3EK`: the effect flares of the cruiser's effect,
    /// placed in the level at x 100 in cluster 1 and played on an object at x
    /// 20 whose functions `prepare` sets, a tick after both began; `played`
    /// takes the scales it is played with. The object's states come back too.
    fn kit_effect_flares(around: &dyn Surroundings, played: Scales, prepare: impl FnOnce(&mut ObjectStates)) -> Option<(Vec<RunningFlare>, ObjectStates)> {
        let tags = test_kits::kit(GameId::Halo3)?.tags();
        let effect = TagReference { group: Some(u32::from_be_bytes(*b"effe")), path: CRUISER.to_owned() };
        if !tags.exists(&effect) {
            eprintln!("skipping: the Halo 3 kit has no {CRUISER}");
            return None;
        }
        let object = LevelObject { root: ObjectIndex(0), ..test_placed_object(0, "", translation([20.0, 0.0, 0.0])) };
        let objects = LevelObjects { game: GameId::Halo3, objects: vec![object], ..LevelObjects::default() };
        let placed = PlacedEffect { effect: effect.clone(), frame: translation([100.0, 0.0, 0.0]), cluster: Some(cluster(1)), placement: 0 };
        let mut started = StartedEffects::new(&objects, &CarriedThings::default(), &[placed], &tags);
        let mut states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&tags));
        states.set_cluster(ObjectIndex(0), Some(cluster(3)));
        prepare(&mut states);
        let mut clock = WorldClock::for_game(GameId::Halo3);
        let first = tick(&mut clock);
        started.step(&states, &first);
        let host = EffectHost::Object(MarkerAt { object: ObjectIndex(0), marker: None, node: 0, local: translation([0.0; 3]), follow: Follow::Node });
        // Within the next step, after the last.
        started.play(&effect, host, EffectTrigger::Named, played, first.time + 0.01).expect("the cruiser's effect plays");
        let next = tick(&mut clock);
        started.step(&states, &next);
        let mut world = FlareWorld::default();
        step_flares(&mut world, &states, &started, around, next);
        Some((world.iter().cloned().collect(), states))
    }

    /// The level's own effect's flare is listed in the cluster its point is
    /// in, else in the one it was placed in; one on an object, in its object's.
    #[test]
    fn effects_are_listed_where_they_are_located() {
        let Some((flares, _)) = kit_effect_flares(&GridSurroundings::default(), UNSCALED, |_| {}) else { return };
        let of = |flares: &[RunningFlare], object: Option<ObjectIndex>| -> Vec<Option<ClusterReference>> {
            flares.iter().filter(|flare| flare.source == FlareSourceKind::Effect && flare.object == object).map(|flare| flare.cluster).collect()
        };
        assert_eq!(of(&flares, None), [Some(cluster(1)); 2], "placed in cluster 1, and in none by its point");
        assert_eq!(of(&flares, Some(ObjectIndex(0))), [Some(cluster(3)); 2], "its object's");
        let Some((flares, _)) = kit_effect_flares(&Clustered::default(), UNSCALED, |_| {}) else { return };
        assert_eq!(of(&flares, None), [Some(cluster(2)); 2], "its point's, not where it was placed");
    }

    /// A part that its effect's scale does not touch (`type-specific scale`
    /// off) keeps out of its scale what the function its effect was played with
    /// reads; only its age shrinks it.
    #[test]
    fn an_effects_flare_ignores_a_function_its_part_does_not_take() {
        let name = FunctionName::of("test flare scale");
        let played = Scales { primary: name, secondary: FunctionName::NONE };
        let Some((flares, states)) = kit_effect_flares(&GridSurroundings::default(), played, |states| {
            states.watch(ObjectIndex(0), &[name]);
            states.set_input(ObjectIndex(0), name, Some(0.25));
        }) else {
            return;
        };
        assert_eq!(states.function(ObjectIndex(0), name), FunctionValue { value: 0.25, on: true }, "the control: the function reads 0.25");
        let on_object: Vec<&RunningFlare> = flares.iter().filter(|flare| flare.object == Some(ObjectIndex(0))).collect();
        assert_eq!(on_object.len(), 2);
        for flare in on_object {
            assert_eq!(flare.input.scale, 1.0 - transition_function_evaluate(flare.definition.falloff, flare.input.age));
        }
    }

    /// With `BLAM_TEST_H2EK`: the energy sword's `blade_aged` effect has a
    /// lens flare part, and the flak bolt's armed effect light volume parts.
    #[test]
    fn halo_2_effects_bring_their_lens_flares_and_light_volumes() {
        let Some(kit) = test_kits::kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let has = |path: &str, kind: fn(&EffectPartKind) -> bool| {
            let effect = tags.runtime::<EffectDefinition>((b"effe", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
            effect.events.iter().flat_map(|event| &event.parts).any(|part| kind(&part.kind))
        };
        let sword = r"effects\objects\weapons\melee\energy_blade\blade_aged";
        assert!(has(sword, |kind| matches!(kind, EffectPartKind::Flare(_))), "the sword's lens flare");
        let bolt = r"effects\objects\weapons\support_high\flak_cannon\flak_bolt_armed";
        assert!(has(bolt, |kind| matches!(kind, EffectPartKind::Volume(_))), "the armed bolt's light volume");
    }

    /// With `BLAM_TEST_H3EK` and `BLAM_TEST_ODSTEK`: the Covenant portable
    /// light's light names its own lens flare, which comes with it.
    #[test]
    fn a_lights_own_lens_flare_comes_with_it() {
        let path = r"objects\levels\solo\070_waste\cov_portable_light\cov_portable_light";
        for game in [GameId::Halo3, GameId::Halo3Odst] {
            let Some(kit) = test_kits::kit(game) else { continue };
            let tags = kit.tags();
            let tag = TagReference { group: Some(u32::from_be_bytes(*b"mach")), path: path.to_owned() };
            let settings = ObjectLoadSettings { game_shaders: true, ..ObjectLoadSettings::default() };
            let loaded = load_object(&tag, &settings, &tags).unwrap_or_else(|error| panic!("{game:?}: {path}: {error}"));
            let flares: Vec<&str> = loaded.carried.lights.iter().filter_map(|light| light.definition.flare()).map(|flare| flare.tag.path.as_str()).collect();
            assert_eq!(flares, [r"objects\levels\solo\070_waste\cov_portable_light\cov_light"], "{game:?}");
        }
    }
}
