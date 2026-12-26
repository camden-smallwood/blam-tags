//! Halo 4 and Halo 2 Anniversary tracers in world space. Point-to-point
//! tracers are stateless; moving locations leave profiles that age in place.

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_tags::math::real_math::{BoundingSphere, length, minus};

use crate::effects::effect_lightprobe::effect_light;
use crate::effects::effect_world::{PartKey, RunningPart, WorldStep, started_by};
use crate::effects::effects::definition::EffectPartKind;
use crate::effects::light_volumes::{VolumeLocation, attachment_key, origin};
use crate::effects::tracer_properties_halo4::TINT_FROM_LIGHTMAP;
#[cfg(test)]
use crate::effects::tracer_properties_halo4::TracerState;
use crate::math::random_math::Random;
use crate::objects::object_attachments::{Carried, CarriedThings};
use crate::objects::object_placement::ObjectIndex;
use crate::render::render_exposure::{effect_probe_color, lightmap_tint_rgbe};
use crate::render::render_view::View;

pub mod tracer_definitions;
pub use tracer_definitions::*;
pub mod tracer_states;
pub use tracer_states::*;
pub mod tracer_trails;
pub use tracer_trails::*;
#[cfg(test)]
mod tests;

struct TracerRun {
    definition: Arc<TracerDefinition>,
    location: VolumeLocation,
    end: Option<[f32; 3]>,
    progress: f32,
    since: f32,
    live: bool,
    elements: Vec<TrailElement>,
}

struct TrailElement {
    seeds: [f32; 2],
    trail: RunningTracer,
}

impl TracerRun {
    fn new(key: PartKey, definition: &Arc<TracerDefinition>, location: VolumeLocation) -> Self {
        let mut random = Random::seeded(&[key.run, key.slot]);
        let elements = definition.tracers.iter().map(|_| TrailElement {
            seeds: [random.unit(), random.unit()],
            trail: RunningTracer { random: random.bits(), ..RunningTracer::default() },
        }).collect();
        Self { definition: Arc::clone(definition), location, end: None, progress: 0.0, since: 0.0, live: false, elements }
    }

    fn draws(&self) -> bool {
        if self.definition.point_to_point {
            self.live && self.end.is_some() && self.definition.tracers.iter().any(|element| element.most_profiles > 0)
        } else {
            self.elements.iter().any(|element| element.trail.count() > 1)
        }
    }
}

#[derive(Default)]
pub struct TracerWorld {
    attached: Vec<Carried<TracerDefinition>>,
    runs: BTreeMap<PartKey, TracerRun>,
    /// Of the last step: every view draws with the lod of them all.
    eyes: Vec<View>,
    /// Of the last step: where every run stands, in the order of the runs.
    places: Vec<(PartKey, [f32; 3])>,
}

/// The tracer system a run is a location of: one part of an effect has one for
/// all its markers, which [`PartKey`]'s lowest four bits number; what an object
/// carries has one each.
fn system_of(key: PartKey) -> PartKey {
    if key.run & 0x8000_0000 != 0 { key } else { PartKey { slot: key.slot & !0xF, ..key } }
}

/// The `system lod` of the run `key`, which stands at `at`: the greatest over
/// all locations of its system (the loops of Halo 4 Sapien 0x1409BD4D0 and Halo
/// 2 Anniversary 0x1409BBA70).
fn system_lod(element: &TracerElement, eyes: &[View], places: &[(PartKey, [f32; 3])], key: PartKey, at: [f32; 3]) -> f32 {
    let system = system_of(key);
    let others = places.iter().filter(|(other, _)| system_of(*other) == system);
    others.map(|(_, place)| element.lod_from(eyes, *place)).fold(element.lod_from(eyes, at), f32::max)
}

impl TracerWorld {
    pub(crate) fn new(carried: &CarriedThings) -> Self {
        Self { attached: carried.tracers.clone(), ..Self::default() }
    }

    pub(crate) fn replace_objects(&mut self, family: &[ObjectIndex], carried: &CarriedThings) {
        self.attached.retain(|item| !family.contains(&item.at.object));
        self.attached.extend(carried.tracers.iter().filter(|item| family.contains(&item.at.object)).cloned());
        self.runs.retain(|_, run| run.location.now().object.is_none_or(|object| !family.contains(&object)));
    }

    /// What `family` hangs on itself is now `tracers`: it draws other
    /// permutations. What its effects made stays.
    pub(crate) fn rehang(&mut self, family: &[ObjectIndex], tracers: Vec<Carried<TracerDefinition>>) {
        self.attached.retain(|item| !family.contains(&item.at.object));
        self.attached.extend(tracers);
        self.runs.retain(|key, _| !family.iter().any(|object| key.run == attachment_key(*object, 0).run));
    }

    pub(crate) fn step(&mut self, cx: &WorldStep<'_>) {
        for run in self.runs.values_mut() {
            run.live = false;
        }
        let mut slots = BTreeMap::<ObjectIndex, u32>::new();
        for item in &self.attached {
            let slot = slots.entry(item.at.object).or_default();
            let key = attachment_key(item.at.object, *slot);
            *slot += 1;
            if !item.definition.point_to_point && let Some(location) = VolumeLocation::attached(item, cx) {
                Self::refresh(&mut self.runs, key, &item.definition, location, None, 0.0, location.now().age);
            }
        }
        for part in cx.started.parts() {
            let EffectPartKind::Tracer(definition) = &part.part.kind else { continue };
            let Some(progress) = part.age(cx.moment.time) else { continue };
            // Both marker frames are evaluated by StartedEffects, including node-local
            // markers on world-oriented effects (Halo 4 0x14064D2E0, 0x14064D760).
            let end = part.end.map(|end| origin(&cx.started.frame(part.run, &end, cx.states)));
            if definition.point_to_point != end.is_some() {
                continue;
            }
            let location = VolumeLocation::event(&part, cx);
            Self::refresh(&mut self.runs, part.key, definition, location, end, progress, (cx.moment.time - part.run.began) as f32);
        }
        let mut spawned = 0;
        self.eyes.clear();
        self.eyes.extend_from_slice(cx.moment.eyes);
        self.places.clear();
        self.places.extend(self.runs.iter().map(|(&key, run)| (key, origin(&run.location.now().frame))));
        let (eyes, places) = (&self.eyes, &self.places);
        self.runs.retain(|key, run| {
            if run.definition.point_to_point {
                return run.live;
            }
            run.location.set_time(cx.moment.time);
            let now = run.location.now();
            let at = origin(&now.frame);
            // The rgbe tint of the effect's lightprobe now, for the elements
            // tinted from the lightmap (Halo 4 Sapien 0x1409BCAA9); a part no
            // effect started reads the default sample.
            let tinted = run.live && run.definition.tracers.iter().any(|element| element.appearance & TINT_FROM_LIGHTMAP != 0);
            let tint = tinted
                .then(|| effect_light(cx.states, cx.around, started_by(cx.started, *key), at))
                .flatten()
                .map(|light| lightmap_tint_rgbe(light.color.unwrap_or_else(|| effect_probe_color(None))));
            for (element, running) in run.definition.tracers.iter().zip(&mut run.elements) {
                if element.most_profiles <= 0 { continue; }
                let trail = &mut running.trail;
                let dt = cx.moment.dt.max(0.0);
                if run.live {
                    let last = trail.location.replace(at);
                    if last.is_none() { trail.last_placed = at; }
                    trail.speed = last.filter(|_| dt > 0.0).map_or(0.0, |last| length(minus(last, at)) / dt);
                }
                let state = element.state(&now, running.seeds, run.progress, system_lod(element, eyes, places, *key, at), trail.speed, trail.length);
                if run.live {
                    trail.tint = tint.filter(|_| element.appearance & TINT_FROM_LIGHTMAP != 0);
                    trail.place_to(element, &state, at, &mut spawned);
                }
                trail.update(element, &state, dt);
            }
            if !run.live {
                run.since += cx.moment.dt.max(0.0);
            }
            run.live || run.elements.iter().any(|element| element.trail.count() > 0)
        });
    }

    fn refresh(runs: &mut BTreeMap<PartKey, TracerRun>, key: PartKey, definition: &Arc<TracerDefinition>, location: VolumeLocation, end: Option<[f32; 3]>, progress: f32, since: f32) {
        if location.now().scales[0].or_zero() <= 0.0 {
            return;
        }
        let run = runs.entry(key).or_insert_with(|| TracerRun::new(key, definition, location));
        (run.location, run.end, run.progress, run.since, run.live) = (location, end, progress, since, true);
    }

    pub fn moves(&self) -> bool {
        self.runs.values().any(TracerRun::draws)
    }

    pub fn parts(&self) -> impl Iterator<Item = RunningPart<'_, TracerDefinition>> {
        self.runs.iter().filter(|(_, run)| run.draws())
            .map(|(&key, run)| run.location.part(key, &run.definition, 0.0))
    }

    pub fn frame(&self, key: PartKey, view: &View) -> Option<TracerFrame> {
        let run = self.runs.get(&key)?;
        let now = run.location.now();
        let start = origin(&now.frame);
        // A world stepped without a view goes by the one that draws it.
        let eyes = if self.eyes.is_empty() { std::slice::from_ref(view) } else { &self.eyes[..] };
        let elements: Vec<_> = run.definition.tracers.iter().zip(&run.elements).enumerate().filter_map(|(index, (element, running))| {
            if element.most_profiles <= 0 { return None; }
            let trail = &running.trail;
            let mut state = element.state(&now, running.seeds, run.progress, system_lod(element, eyes, &self.places, key, start), trail.speed, trail.length);
            let rows = if let Some(end) = run.end {
                vec![element.stateless(&mut state, start, end)]
            } else if trail.count() > 1 {
                trail.rows.iter().map(|row| row.slots.clone()).collect()
            } else {
                return None;
            };
            // A stateless tracer has nothing still to lay down.
            let remaining = if run.end.is_some() { 0.0 } else { trail.remaining };
            let bounds = BoundingSphere { center: start, radius: state.length + remaining };
            Some(TracerElementFrame { element: index as u16, state, since: run.since, live: run.live, bounds, rows })
        }).collect();
        (!elements.is_empty()).then_some(TracerFrame { elements })
    }
}
