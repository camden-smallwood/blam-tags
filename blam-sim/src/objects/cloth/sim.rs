//! Running cloth and its field, stepped a tick at a time.

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_tags::math::matrix_math::{affine_inverse, transform_point};
use blam_tags::math::real_math::{BoundingSphere, cross, dot, length, minus, unit_or_unchanged};

use super::geometry::{ClothVertex, write_sides};
use super::links::{ClothPin, cloth_pins, rough_sqrt};
use super::rules::{CENTER_JUMP, ClothWind, ERROR_MAX, MOST_HELD_LINKS, MOST_ITERATIONS, NEARLY_ZERO, NEW_SHEET_RELAXATIONS};
use super::wind::{FrameWind, HeldWind, PULL_MOST_PASSES};
use super::ClothDefinition;
use crate::effects::effect_world::{PartKey, RunningPart, WorldStep};
use crate::effects::surroundings::WindUse;
use crate::game::world_clock::Discontinuity;
use crate::objects::antennas::{ClassicSleep, PosedWidget, in_view};
use crate::objects::flags_halo1::{self, RunningFlag};
use crate::objects::object_attachments::Carried;
use crate::objects::object_markers::{MarkerAt, MarkerFallback, MarkerRule};
use crate::objects::object_placement::ObjectIndex;
use crate::objects::object_states::ObjectStates;
use crate::render::render_view::View;

#[derive(Default)]
pub struct ClothWorld {
    sheets: BTreeMap<PartKey, ClothRun>,
    next: u32,
    revision: u64,
    held_wind: HeldWind,
    frame_wind: FrameWind,
    held_winds: Vec<[f32; 3]>,
    frame: u64,
}

#[derive(Default)]
struct PinMarkers {
    permutations: Option<Arc<[Option<u16>]>>,
    pins: Vec<(usize, MarkerAt)>,
    spheres: Vec<(MarkerAt, f32)>,
    flag: Vec<MarkerAt>,
}

struct ClothRun {
    posed: PosedWidget<ClothDefinition>,
    cloth: Option<RunningCloth>,
    flag: Option<RunningFlag>,
    markers: PinMarkers,
    pins: Vec<(usize, [f32; 3])>,
    spheres: Vec<([f32; 3], f32)>,
    attachments: Vec<[f32; 3]>,
    moved: Vec<ClothVertex>,
    sleep: ClassicSleep,
    last_tick: Option<u64>,
    revision: u64,
}

impl ClothWorld {
    pub(crate) fn new(cloths: Vec<Carried<ClothDefinition>>) -> Self {
        let mut world = Self::default();
        world.replace(&[], cloths);
        world
    }

    pub(crate) fn replace(&mut self, family: &[ObjectIndex], cloths: Vec<Carried<ClothDefinition>>) {
        self.sheets.retain(|_, run| !family.contains(&run.posed.carried.at.object));
        for cloth in cloths {
            let key = PartKey { run: cloth.at.object.0, slot: self.next };
            self.next += 1;
            self.sheets.insert(key, ClothRun {
                posed: PosedWidget::new(cloth), cloth: None, flag: None, markers: PinMarkers::default(),
                pins: Vec::new(), spheres: Vec::new(), attachments: Vec::new(),
                sleep: ClassicSleep::default(), last_tick: None, moved: Vec::new(), revision: 0,
            });
        }
    }

    pub(crate) fn step(&mut self, cx: &WorldStep<'_>) {
        if self.sheets.is_empty() {
            return;
        }
        let step = cx.moment.step;
        let reset = matches!(step.discontinuity, Some(Discontinuity::Start | Discontinuity::Seek));
        if reset {
            self.held_wind = HeldWind::default();
            self.frame_wind = FrameWind::default();
        }
        self.frame += 1;
        self.held_winds.clear();
        if self.sheets.values().any(|run| {
            let cloth = &run.posed.carried.definition;
            cloth.flag.is_none() && cloth.rules.wind == ClothWind::HeldFromUp
        }) {
            self.held_winds.extend(step.each_tick().map(|tick| self.held_wind.step(tick.0 as f32)));
        }
        let mut frustums = None;
        for (&key, run) in &mut self.sheets {
            run.posed.follow(cx);
            if reset {
                run.cloth = None;
                run.flag = None;
                run.sleep = ClassicSleep::default();
                run.last_tick = None;
                run.moved.clear();
            }
            let origin = run.posed.origin();
            let object = run.posed.carried.at.object;
            let row = cx.states.row(object);
            let definition = &run.posed.carried.definition;
            run.markers.find(definition, run.posed.carried.at, cx.states, &row.permutations);
            let rate = f64::from(step.tick_rate);
            let mut dirty = false;
            if let Some(flag) = &definition.flag {
                let radius = (f32::from(flag.width) * flag.cell[0]).abs() + (f32::from(flag.height) * flag.cell[1]).abs();
                run.posed.bounds = BoundingSphere { center: origin, radius };
                let planes = frustums.get_or_insert_with(|| cx.moment.eyes.iter().map(View::frustum).collect::<Vec<_>>());
                let visible = run.posed.shown && in_view(planes, &run.posed.bounds);
                run.attachments.clear();
                run.attachments.extend(run.markers.flag.iter().map(|marker| position_of(cx.states.marker(marker))));
                if run.attachments.is_empty() {
                    continue;
                }
                let step_flag = step.ticks() > 0 && run.sleep.tick();
                if let Some(running) = &mut run.flag {
                    if step_flag {
                        running.update(flag, &run.attachments, cx.around, cx.moment.time, step.seconds() as f32);
                        dirty = true;
                    }
                }
                let wake = run.sleep.wake(visible);
                if visible && (wake || run.flag.is_none()) {
                    let running = run.flag.get_or_insert_with(|| RunningFlag::new(definition.places.len(), key.slot as usize));
                    running.update(flag, &run.attachments, cx.around, cx.moment.time, flags_halo1::SETTLE);
                    dirty = true;
                }
                if let Some(running) = run.flag.as_ref().filter(|_| dirty) {
                    write_sides(definition, flags_halo1::mesh(flag, running), &mut run.moved);
                }
            } else {
                let mut moving = row.velocity != [0.0; 3] || run.pins.len() != run.markers.pins.len();
                run.pins.resize(run.markers.pins.len(), (0, [0.0; 3]));
                for (pin, (vertex, marker)) in run.pins.iter_mut().zip(&run.markers.pins) {
                    let next = (*vertex, position_of(cx.states.marker(marker)));
                    moving |= *pin != next;
                    *pin = next;
                }
                run.spheres.clear();
                run.spheres.extend(run.markers.spheres.iter().map(|(marker, radius)| (position_of(cx.states.marker(marker)), *radius)));
                if run.pins.is_empty() {
                    run.moved.clear();
                    run.cloth = None;
                    run.last_tick = None;
                    continue;
                }
                let center = row.sphere.center;
                if run.cloth.is_none() {
                    dirty = true;
                    let mut running = RunningCloth::at_rest(definition, &run.pins, center);
                    if definition.rules.settles_new_sheet {
                        running.pin(definition, &run.pins);
                        for _ in 0..NEW_SHEET_RELAXATIONS {
                            running.relax(definition, &run.pins);
                        }
                    } else {
                        // The first picture pays the same pre-roll as a still preview.
                        let pre_roll = (3.0 * definition.rules.tick_rate) as u32;
                        let mut held_wind = HeldWind::default();
                        for tick in 0..pre_roll {
                            let time = cx.moment.time - f64::from(pre_roll - tick) / rate;
                            let wind = match definition.rules.wind {
                                ClothWind::HeldFromUp => held_wind.step(tick as f32),
                                ClothWind::Level => cx.around.wind(origin, time, WindUse::default()),
                                ClothWind::PerCloth => self.frame_wind.step(self.frame, tick as f32),
                            };
                            running.tick(definition, &run.pins, &run.spheres, wind);
                        }
                    }
                    running.calculate_normals(definition);
                    run.cloth = Some(running);
                }
                let Some(running) = &mut run.cloth else { continue };
                running.center = center;
                let cadence = cloth_cadence(definition.rules.distance_cadence, moving, center, cx.moment.eyes);
                for (index, tick) in step.each_tick().enumerate() {
                    if !cloth_tick(tick.0 + 1, cadence, key.slot, run.last_tick) {
                        continue;
                    }
                    let time = (tick.0 + 1) as f64 / rate;
                    let wind = match definition.rules.wind {
                        ClothWind::HeldFromUp => self.held_winds[index],
                        ClothWind::Level => cx.around.wind(origin, time, WindUse::default()),
                        ClothWind::PerCloth => self.frame_wind.step(self.frame, tick.0 as f32 * definition.rules.tick_rate + (key.slot & 0xff) as f32 * 0.75),
                    };
                    running.tick(definition, &run.pins, &run.spheres, wind);
                    run.last_tick = Some(tick.0 + 1);
                    dirty = true;
                }
                if dirty {
                    write_sides(definition, running.places.iter().zip(&running.normals).map(|(&position, &normal)| ClothVertex {
                        position, normal, tangent: [1.0, 0.0, 0.0],
                    }), &mut run.moved);
                }
            }
            if dirty {
                self.revision += 1;
                run.revision = self.revision;
            }
            run.posed.bounds = BoundingSphere {
                center: origin,
                radius: run.moved.iter().map(|vertex| length(minus(vertex.position, origin))).fold(0.0, f32::max),
            };
        }
    }

    pub fn moves(&self) -> bool {
        self.sheets.values().any(|run| {
            run.posed.shown && (run.posed.carried.definition.flag.is_none() || run.sleep.needs_step())
        })
    }

    pub fn parts(&self) -> impl Iterator<Item = RunningPart<'_, ClothDefinition>> {
        self.sheets.iter().filter(|(_, run)| run.posed.shown && !run.moved.is_empty()).map(|(&key, run)| run.posed.part(key))
    }

    pub fn moved(&self, key: PartKey, seen: u64) -> Option<(u64, &[ClothVertex])> {
        let run = self.sheets.get(&key)?;
        (run.revision != seen && !run.moved.is_empty()).then_some((run.revision, &run.moved[..]))
    }
}

fn position_of(frame: [f32; 12]) -> [f32; 3] {
    [frame[9], frame[10], frame[11]]
}

impl PinMarkers {
    fn find(&mut self, cloth: &ClothDefinition, main: MarkerAt, states: &ObjectStates, permutations: &Arc<[Option<u16>]>) {
        if self.permutations.as_ref().is_some_and(|prior| Arc::ptr_eq(prior, permutations)) {
            return;
        }
        self.permutations = Some(Arc::clone(permutations));
        self.pins.clear();
        self.spheres.clear();
        self.flag.clear();
        let object = main.object;
        let model = states.objects().model_of(object);
        let find = |name: &str, most: u8, fallback: MarkerFallback| {
            let rule = MarkerRule { empty: fallback, missing: fallback, most };
            model.map_or_else(|| crate::objects::object_definitions::ObjectModel::default().find(object, name, permutations, &rule),
                |model| model.find(object, name, permutations, &rule))
        };
        if let Some(flag) = &cloth.flag {
            self.flag.extend(flag.attachments.iter().map(|(_, name)| {
                find(name, 1, MarkerFallback::Origin).into_iter().next().unwrap_or(main)
            }));
            return;
        }
        let markers = find(&cloth.attach_marker, cloth.rules.most_attachments as u8, MarkerFallback::None);
        let secondary = find(&cloth.secondary_marker, 1, MarkerFallback::None).into_iter().next();
        let inverse = affine_inverse(&states.row(object).transform);
        let local = |(index, marker): (usize, &MarkerAt)| {
            (index, transform_point(&inverse, position_of(states.marker(marker))))
        };
        let ordered = cloth_pins(
            markers.iter().enumerate().map(local).collect(),
            secondary.as_ref().map(|marker| local((markers.len(), marker))),
            cloth.grid.map(usize::from), cloth.places.len(), cloth.top, cloth.rules,
        );
        self.pins.extend(ordered.into_iter().filter_map(|ClothPin { vertex, node, .. }| {
            markers.get(node).copied().or(secondary).map(|marker| (vertex, marker))
        }));
        self.spheres.extend(cloth.spheres.iter().filter_map(|(name, radius)| {
            find(name, 1, MarkerFallback::None).into_iter().next().map(|marker| (marker, *radius))
        }));
    }
}

/// Halo 3 0x1409E3BE0 and ODST 0x140A8A490: distance changes which ticks
/// run, but it does not accrue more time for a subsequent step.
fn cloth_cadence(distance_lod: bool, moving: bool, center: [f32; 3], eyes: &[View]) -> u64 {
    if !distance_lod || moving {
        return 1;
    }
    let distance = eyes.iter().map(|eye| length(minus(center, eye.position)) * eye.fov_scale).reduce(f32::min).unwrap_or(f32::INFINITY);
    if distance > 20.0 { 8 } else if distance > 15.0 { 4 } else if distance > 10.0 { 2 } else { 1 }
}

fn cloth_tick(tick: u64, cadence: u64, slot: u32, last: Option<u64>) -> bool {
    let phase = if cadence == 4 { slot >> 1 } else { slot };
    tick % cadence == u64::from(phase) % cadence
        || last.is_none_or(|last| tick.saturating_sub(last) >= cadence)
}

/// A cloth's points as they stand.
#[derive(Debug, Clone, Default)]
struct RunningCloth {
    pub places: Vec<[f32; 3]>,
    pub last: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    /// Reach's: where the object's bounding sphere is now, and where
    /// `cloth_enforce_attachments` last saw it.
    pub center: [f32; 3],
    pub last_center: [f32; 3],
    /// Scratch kept between ticks so a step allocates nothing: which
    /// vertices a pin holds ([`Self::take_held`]) and the normals' sums.
    pub held: Vec<bool>,
    pub sums: Vec<[f32; 3]>,
}

impl RunningCloth {
    fn tick(&mut self, cloth: &ClothDefinition, pins: &[(usize, [f32; 3])], spheres: &[([f32; 3], f32)], wind: [f32; 3]) {
        if cloth.rules.relaxes_by_pull {
            self.relax_pulling(cloth, pins);
        } else {
            self.relax(cloth, pins);
        }
        self.collide(spheres);
        self.integrate(cloth, wind, pins);
        self.calculate_normals(cloth);
    }

    /// `cloth_reset_flag_to_default_positions`. Halo 2 and 3 move the sheet up
    /// to its first pin; Reach's (the 360's 0x82C90BF8) leaves it at the
    /// world's origin, for `pin` to carry to the object.
    pub fn at_rest(cloth: &ClothDefinition, pins: &[(usize, [f32; 3])], center: [f32; 3]) -> Self {
        let shift = if cloth.rules.rests_at_first_pin {
            pins.first().map(|pin| pin.1).unwrap_or([0.0; 3])
        } else {
            [0.0; 3]
        };
        let places: Vec<[f32; 3]> = cloth
            .places
            .iter()
            .map(|place| std::array::from_fn(|axis| place[axis] + shift[axis]))
            .collect();
        Self {
            last: places.clone(),
            normals: vec![[0.0, 1.0, 0.0]; places.len()],
            places,
            center,
            last_center: [0.0; 3],
            held: Vec::new(),
            sums: Vec::new(),
        }
    }

    /// Which of the sheet's vertices `cloth`'s pins hold, one flag a vertex,
    /// in the reused buffer, taken out for the caller to give back: a pin
    /// lookup is then one index, not a walk over the pins.
    fn take_held(&mut self, pins: &[(usize, [f32; 3])]) -> Vec<bool> {
        let mut held = std::mem::take(&mut self.held);
        held.clear();
        held.resize(self.places.len(), false);
        for &(vertex, _) in pins {
            if let Some(flag) = held.get_mut(vertex) {
                *flag = true;
            }
        }
        held
    }

    /// `cloth_enforce_attachments`. Reach's first carries the whole sheet
    /// with the object's bounding sphere, where that has jumped.
    pub fn pin(&mut self, cloth: &ClothDefinition, pins: &[(usize, [f32; 3])]) {
        if cloth.rules.follows_center {
            let jump = minus(self.center, self.last_center);
            if dot(jump, jump) > CENTER_JUMP * CENTER_JUMP {
                for place in &mut self.places {
                    *place = std::array::from_fn(|axis| place[axis] + jump[axis]);
                }
                self.last.clone_from(&self.places);
            }
            self.last_center = self.center;
        }
        for &(vertex, place) in pins {
            self.places[vertex] = place;
        }
    }

    /// `cloth_constrain_positions_relaxation`. A sheet that has come apart goes
    /// back to rest and has that pass over, until the sixteenth ends it (in
    /// Reach, the tenth). Gives back how many passes it took.
    pub fn relax(&mut self, cloth: &ClothDefinition, pins: &[(usize, [f32; 3])]) -> usize {
        let rules = cloth.rules;
        let (most_iterations, most_passes) = (rules.most_iterations, rules.most_passes);
        let count = cloth.iterations.clamp(1, most_iterations);
        let table = self.take_held(pins);
        let held = |vertex: usize| table[vertex];
        let mut passes = 0;
        let mut done = 0;
        loop {
            self.pin(cloth, pins);
            let mut worst = 0.0_f32;
            for link in cloth
                .links
                .iter()
                .filter(|link| held(link.ends[0]) || held(link.ends[1]))
                .take(MOST_HELD_LINKS)
            {
                let [a, b] = link.ends;
                let rod = minus(self.places[b], self.places[a]);
                let length = dot(rod, rod).sqrt();
                let delta = length - link.length;
                let share = rod.map(|axis| axis * delta * 0.5 / length.max(NEARLY_ZERO));
                if !held(a) {
                    let times = if held(b) { 2.0 } else { 1.0 };
                    self.places[a] =
                        std::array::from_fn(|axis| self.places[a][axis] + share[axis] * times);
                }
                if !held(b) {
                    let times = if held(a) { 2.0 } else { 1.0 };
                    self.places[b] =
                        std::array::from_fn(|axis| self.places[b][axis] - share[axis] * times);
                }
                worst = worst.max(delta.abs());
            }
            for link in &cloth.links {
                let [a, b] = link.ends;
                let rod = minus(self.places[b], self.places[a]);
                let length = dot(rod, rod).sqrt();
                let share =
                    rod.map(|axis| axis * (length - link.length) * 0.5 / length.max(NEARLY_ZERO));
                self.places[a] = std::array::from_fn(|axis| self.places[a][axis] + share[axis]);
                self.places[b] = std::array::from_fn(|axis| self.places[b][axis] - share[axis]);
            }
            if worst > ERROR_MAX {
                *self = Self::at_rest(cloth, pins, self.center);
                done -= 1;
            }
            self.pin(cloth, pins);
            passes += 1;
            done = if passes == most_passes { count } else { done } + 1;
            if done >= count {
                self.held = table;
                return passes;
            }
        }
    }

    /// Halo 2's `cloth_constrain_positions`: one pass over every link, by a
    /// rule of its own, with a held end leaving all the work to the other.
    pub fn relax_pulling(&mut self, cloth: &ClothDefinition, pins: &[(usize, [f32; 3])]) {
        let table = self.take_held(pins);
        let held = |vertex: usize| table[vertex];
        let count = cloth.iterations.clamp(1, MOST_ITERATIONS);
        let (mut done, mut passes) = (0, 0);
        self.pin(cloth, pins);
        while done < count && passes < PULL_MOST_PASSES {
            for link in &cloth.links {
                let [a, b] = link.ends;
                let rod = minus(self.places[b], self.places[a]);
                let rest = link.length * link.length;
                let length = rough_sqrt(dot(rod, rod)).max(NEARLY_ZERO);
                let pull = (rest / (length * length + rest) - 0.5) * length;
                let share = rod.map(|axis| axis / length * pull);
                if !held(a) {
                    let times = if held(b) { 2.0 } else { 1.0 };
                    self.places[a] =
                        std::array::from_fn(|axis| self.places[a][axis] - share[axis] * times);
                }
                if !held(b) {
                    let times = if held(a) { 2.0 } else { 1.0 };
                    self.places[b] =
                        std::array::from_fn(|axis| self.places[b][axis] + share[axis] * times);
                }
                if pull.abs() > ERROR_MAX {
                    *self = Self::at_rest(cloth, pins, self.center);
                    self.pin(cloth, pins);
                    done -= 1;
                }
            }
            self.pin(cloth, pins);
            done += 1;
            passes += 1;
        }
        self.held = table;
    }

    /// `cloth_collide`: every point, pins too, out to each sphere's skin.
    pub fn collide(&mut self, spheres: &[([f32; 3], f32)]) {
        for place in &mut self.places {
            for &(center, radius) in spheres {
                let out = minus(*place, center);
                let squared = dot(out, out);
                if squared <= NEARLY_ZERO {
                    *place = [center[0], center[1] + radius, center[2]];
                } else if radius * radius > squared {
                    let scale = radius / squared.sqrt();
                    *place = std::array::from_fn(|axis| out[axis] * scale + center[axis]);
                }
            }
        }
    }

    /// `cloth_update_positions_verlet`.
    pub fn integrate(&mut self, cloth: &ClothDefinition, wind: [f32; 3], pins: &[(usize, [f32; 3])]) {
        let wind = wind.map(|axis| axis * cloth.wind_scale);
        let held = self.take_held(pins);
        for vertex in 0..self.places.len() {
            if held[vertex] {
                continue;
            }
            let (place, last, normal) =
                (self.places[vertex], self.last[vertex], self.normals[vertex]);
            let into = dot(wind, normal);
            let along: [f32; 3] = std::array::from_fn(|axis| wind[axis] - normal[axis] * into);
            let blown: [f32; 3] =
                std::array::from_fn(|axis| wind[axis] - along[axis] * cloth.flappiness);
            let next: [f32; 3] = std::array::from_fn(|axis| {
                let gravity = if axis == 2 { cloth.gravity } else { 0.0 };
                place[axis] * (2.0 - cloth.drag) - last[axis] * (1.0 - cloth.drag)
                    + gravity
                    + blown[axis]
            });
            self.last[vertex] = place;
            self.places[vertex] = next;
        }
        self.held = held;
    }

    /// `cloth_calculate_normals`.
    pub fn calculate_normals(&mut self, cloth: &ClothDefinition) {
        // Halo 2 adds to what the normal was, so each carries a little of the last tick.
        let carry = cloth.rules.normals_carry_over;
        let mut sums = std::mem::take(&mut self.sums);
        sums.clear();
        if carry {
            sums.extend_from_slice(&self.normals);
        } else {
            sums.resize(self.places.len(), [0.0; 3]);
        }
        for triangle in cloth.indices.as_chunks::<3>().0.iter() {
            let [a, b, c] = triangle.map(|index| index as usize);
            let normal = unit_or_unchanged(cross(
                minus(self.places[b], self.places[a]),
                minus(self.places[c], self.places[a]),
            ));
            for corner in [a, b, c] {
                sums[corner] = std::array::from_fn(|axis| sums[corner][axis] + normal[axis]);
            }
        }
        for (normal, &sum) in self.normals.iter_mut().zip(&sums) {
            *normal = if sum != [0.0; 3] {
                unit_or_unchanged(sum)
            } else if carry {
                [0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
        }
        self.sums = sums;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halo3_cloth_uses_the_nearest_scaled_eye_and_never_defers_a_moving_sheet() {
        let near = View { position: [22.0, 0.0, 0.0], fov_scale: 0.5, ..View::default() };
        let far = View { position: [21.0, 0.0, 0.0], ..View::default() };
        assert_eq!(cloth_cadence(true, false, [0.0; 3], &[far]), 8);
        assert_eq!(cloth_cadence(true, false, [0.0; 3], &[far, near]), 2);
        assert_eq!(cloth_cadence(true, true, [0.0; 3], &[far]), 1);
        assert_eq!(cloth_cadence(false, false, [0.0; 3], &[far]), 1);
    }

    #[test]
    fn halo3_cloth_staggers_sheets_and_does_not_skip_past_their_cadence() {
        assert!(cloth_tick(10, 8, 2, Some(6)));
        assert!(!cloth_tick(10, 8, 3, Some(6)));
        assert!(cloth_tick(10, 8, 3, Some(2)));
        assert!(cloth_tick(10, 4, 4, Some(8)));
    }
}

