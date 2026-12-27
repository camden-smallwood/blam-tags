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
use crate::objects::antennas::{ClassicSleep, PosedWidget, carrier_in_view};
use crate::objects::flags_halo1::{self, RunningFlag};
use crate::objects::object_attachments::{Carried, CarriedSource};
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
    /// Which vertex each pin holds and the number of the marker that holds
    /// it, laid once, under the permutations drawn when the sheet was made
    /// (Halo 3 Sapien `cloth_new` 0x1409E3210 lays its attachments by
    /// 0x1409E3880); `secondary`: the number the secondary marker took.
    layout: Option<(Vec<(usize, usize)>, usize)>,
    /// The pins whose markers the drawn permutations have.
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
            // The editor's switch for this sheet alone.
            if let CarriedSource::Widget { index } = run.posed.carried.source {
                run.posed.shown &= cx.states.sheet_shown(run.posed.carried.at.object, index);
            }
            if reset {
                run.markers = PinMarkers::default();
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
                let visible = run.posed.shown && carrier_in_view(planes, cx.states, object);
                run.attachments.clear();
                run.attachments.extend(run.markers.flag.iter().map(|marker| position_of(cx.states.marker(marker))));
                if run.attachments.is_empty() {
                    continue;
                }
                let step_flag = step.ticks() > 0 && run.sleep.tick();
                if let Some(running) = &mut run.flag
                    && step_flag
                {
                    running.update(flag, &run.attachments, cx.around, cx.moment.time, flag.time(step.seconds()));
                    dirty = true;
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
                // A sheet is made only on markers the drawn permutations have
                // (0x1409E3880 gives false for none, and `cloth_new` drops
                // the sheet). Once made it runs on whatever is picked: a pin
                // whose marker the permutations lack lets go of nothing
                // ([`RunningCloth::take_held`]).
                if run.pins.is_empty() && run.cloth.is_none() {
                    run.moved.clear();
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
                            running.relax_once(definition, &run.pins);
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
        // `cloth_enforce_attachments` (Halo 3 Sapien 0x1409E2C90) finds the
        // markers again each time, under the permutations drawn now
        // (0x14094C540 at 0x1409E2E84, 0x1409E2EDD); a pin whose marker is
        // missing is passed over (0x1409E2EE5). The secondary falls back on
        // the attachment marker of its number. Halo 2 (0xA53BA0: 0x9CD0F0 per
        // pin at 0xA53F50, none found skips it at 0xA53F5B), Reach (0x14115C3B0
        // from the update 0x14115B780: 0x1410812C0 at 0x14115C629, none found
        // skips every pin at 0x14115C64C) and Halo 4 (0x1412F4D90: 0x14120F710
        // at 0x1412F50F5, 0x1412F5118) do the same, and each only sets a
        // vertex's held bit (0xA54010, 0x14115C716, 0x1412F51E4). With fewer
        // markers found than at the sheet's making, all three read the found
        // list at the pin's place unchecked (0xA53F84, 0x14115C69B,
        // 0x1412F5162), past what was found: no defined answer, and a pin
        // without its marker is passed over here as in Halo 3.
        let markers = find(&cloth.attach_marker, cloth.rules.most_attachments as u8, MarkerFallback::None);
        let secondary = find(&cloth.secondary_marker, 1, MarkerFallback::None).into_iter().next();
        if self.layout.is_none() && !markers.is_empty() {
            let inverse = affine_inverse(&states.row(object).transform);
            let local = |(index, marker): (usize, &MarkerAt)| {
                (index, transform_point(&inverse, position_of(states.marker(marker))))
            };
            let ordered = cloth_pins(
                markers.iter().enumerate().map(local).collect(),
                secondary.as_ref().map(|marker| local((markers.len(), marker))),
                cloth.grid.map(usize::from), cloth.places.len(), cloth.top, cloth.rules,
            );
            self.layout = Some((ordered.into_iter().map(|ClothPin { vertex, node, .. }| (vertex, node)).collect(), markers.len()));
        }
        if let Some((layout, secondary_at)) = &self.layout {
            self.pins.extend(layout.iter().filter_map(|&(vertex, node)| {
                let marker = if node == *secondary_at { secondary.or_else(|| markers.get(node).copied()) } else { markers.get(node).copied() };
                marker.map(|marker| (vertex, marker))
            }));
        }
        self.spheres.extend(cloth.spheres.iter().filter_map(|(name, radius)| {
            find(name, 1, MarkerFallback::None).into_iter().next().map(|marker| (marker, *radius))
        }));
    }
}

/// Halo 3 0x1409E3BE0, ODST 0x140A8A490 and Halo 4 0x1412F63C0: distance, by
/// the observer's own scale, changes which ticks run, but it does not accrue
/// more time for a subsequent step.
fn cloth_cadence(distance_lod: bool, moving: bool, center: [f32; 3], eyes: &[View]) -> u64 {
    if !distance_lod || moving {
        return 1;
    }
    let distance = eyes.iter().map(|eye| length(minus(center, eye.position)) * eye.observer_scale).reduce(f32::min).unwrap_or(f32::INFINITY);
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
        self.relax_once(cloth, pins);
        self.collide(spheres);
        self.integrate(cloth, wind, pins);
        self.calculate_normals(cloth);
    }

    /// The game's own relaxation.
    fn relax_once(&mut self, cloth: &ClothDefinition, pins: &[(usize, [f32; 3])]) {
        if cloth.rules.relaxes_by_pull {
            self.relax_pulling(cloth, pins);
        } else {
            self.relax(cloth, pins);
        }
    }

    /// `cloth_reset_flag_to_default_positions`. Halo 3 moves the sheet up to
    /// its first pin; Halo 2's (0xA53150) and Reach's (the 360's 0x82C90BF8)
    /// leave it at the world's origin, for `pin` to carry to the object.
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

    /// Which of the sheet's vertices are held, one flag a vertex, taken out
    /// for the caller to give back: a pin lookup is then one index, not a
    /// walk over the pins. A vertex a pin has once held stays held when its
    /// marker goes: Halo 3 Sapien only ever sets its flag (0x1409E2F5C; the
    /// mask is cleared by `cloth_new` alone, 0x1409E32D4), and the verlet
    /// and the relaxation leave a flagged vertex where it is (0x1409E40B3,
    /// 0x1409E2333).
    fn take_held(&mut self, pins: &[(usize, [f32; 3])]) -> Vec<bool> {
        let mut held = std::mem::take(&mut self.held);
        held.resize(self.places.len(), false);
        for &(vertex, _) in pins {
            if let Some(flag) = held.get_mut(vertex) {
                *flag = true;
            }
        }
        held
    }

    /// `cloth_enforce_attachments`. Halo 2's and Reach's first carries the whole sheet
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
    fn a_cloth_uses_the_nearest_eye_by_the_observers_scale_and_never_defers_a_moving_sheet() {
        let near = View { position: [22.0, 0.0, 0.0], fov_scale: 0.785, observer_scale: 0.5, ..View::default() };
        let far = View { position: [21.0, 0.0, 0.0], fov_scale: 0.785, ..View::default() };
        const { assert!(ClothRules::HALO4.distance_cadence && ClothRules::H2A.distance_cadence) };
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

    use super::super::links::{flag_grid, generate_links};
    use super::super::rules::{ClothRules, gravity_per_tick};
    use crate::game::game_rules::MCC_TICK_RATE;
    use blam_tags::math::real_math::distance;
    use blam_tags_definitions::runtime::TagReference;

    /// A 4 by 4 sheet 0.1 apart, as the kit's Halo 3 flag sets its
    /// properties, pinned by its first column's ends.
    fn hung(rules: &'static ClothRules) -> (ClothDefinition, RunningCloth, Vec<(usize, [f32; 3])>) {
        let (places, uvs, indices) = flag_grid([4, 4], [0.1, 0.1], rules);
        let links = generate_links(&places, &indices, 2.0);
        let pins: Vec<_> = cloth_pins(vec![(0, [0.0, 0.0, 1.0]), (0, [0.0, 0.0, 0.7])], None, [4, 4], 16, false, rules)
            .into_iter().map(|pin| (pin.vertex, pin.position)).collect();
        let cloth = ClothDefinition {
            tag: TagReference::default(), rules, places, uvs,
            indices: indices.into_iter().map(|index| index as u32).collect(),
            grid: [4, 4], links, attach_marker: String::new(), secondary_marker: String::new(), spheres: Vec::new(),
            iterations: 5, gravity: 0.5 * gravity_per_tick(rules.tick_rate), drag: 0.01, wind_scale: 0.15,
            flappiness: 0.25, shader: None, flag: None, top: false,
        };
        let running = RunningCloth::at_rest(&cloth, &pins, [0.0; 3]);
        (cloth, running, pins)
    }

    /// `cloth_update` runs a sheet at most once a game tick (each of the
    /// step's ticks, [`ClothWorld::step`]); how many ticks a frame runs is the
    /// clock's (`world_clock`'s `the_same_time_gives_the_same_ticks_at_any_redraw_rate`).
    /// Every game's cloth ticks at MCC's 60.
    #[test]
    fn cloth_steps_by_its_games_ticks_whatever_the_frame_rate() {
        for rules in [ClothRules::HALO2, ClothRules::HALO3, ClothRules::ODST, ClothRules::REACH, ClothRules::HALO4] {
            assert_eq!(rules.tick_rate, MCC_TICK_RATE);
        }
    }

    /// Halo 3 Sapien 0x1409E20E0: at most 15 iterations (0x1409E2141), and the
    /// sixteenth pass ends a sheet that keeps coming apart (0x1409E25E6) past
    /// an error of 2.
    #[test]
    fn a_sheet_that_comes_apart_has_its_pass_over_up_to_the_sixteenth() {
        let (mut cloth, mut running, pins) = hung(&ClothRules::HALO3);
        assert_eq!(running.relax(&cloth, &pins), 5, "a sound sheet takes what the tag asks");
        cloth.iterations = 40;
        assert_eq!(running.relax(&cloth, &pins), 15, "and no more than the limit");
        cloth.iterations = 5;
        let held = pins[0].0;
        cloth.links.iter_mut().find(|link| link.ends.contains(&held)).unwrap().length += 100.0;
        assert_eq!(running.relax(&cloth, &pins), 16, "one that never settles stops all the same");
    }

    /// Reach (`tag_test` 0x140D96750): at most 9 iterations, and the tenth
    /// pass ends the loop (0x140D96CCB).
    #[test]
    fn a_reach_sheet_that_comes_apart_has_its_pass_over_up_to_the_tenth() {
        let (mut cloth, mut running, pins) = hung(&ClothRules::REACH);
        assert_eq!(running.relax(&cloth, &pins), 5, "a sound sheet takes what the tag asks");
        cloth.iterations = 40;
        assert_eq!(running.relax(&cloth, &pins), 9);
        cloth.iterations = 5;
        let held = pins[0].0;
        cloth.links.iter_mut().find(|link| link.ends.contains(&held)).unwrap().length += 100.0;
        assert_eq!(running.relax(&cloth, &pins), 10);
    }

    /// A pin whose marker the drawn permutations lose leaves its vertex out
    /// of the verlet: Halo 3 Sapien only ever sets a vertex's held flag
    /// (0x1409E2F5C), and its verlet passes a held vertex over (0x1409E40B3).
    /// What no pin held still falls.
    #[test]
    fn a_pin_whose_marker_goes_keeps_its_vertex_out_of_the_verlet() {
        let (cloth, mut running, pins) = hung(&ClothRules::HALO3);
        running.integrate(&cloth, [0.0; 3], &pins);
        let kept: Vec<[f32; 3]> = pins.iter().map(|&(vertex, _)| running.places[vertex]).collect();
        let free = running.places[15];
        running.integrate(&cloth, [0.0, 0.05, 0.0], &[]);
        for (&(vertex, _), kept) in pins.iter().zip(&kept) {
            assert_eq!(running.places[vertex], *kept, "vertex {vertex} let go");
        }
        assert!(running.places[15] != free, "the free corner stood still");
    }

    #[test]
    fn spheres_push_points_to_their_skin_and_leave_the_rest() {
        let center = [1.0, 2.0, 3.0];
        let mut running = RunningCloth {
            places: vec![[1.0, 2.0, 3.5], [1.0, 2.0, 5.5], [1.0, 2.0, 3.005]],
            ..RunningCloth::default()
        };
        running.collide(&[(center, 1.0)]);
        assert_eq!(running.places[0], [1.0, 2.0, 4.0], "inside goes out along its own line");
        assert_eq!(running.places[1], [1.0, 2.0, 5.5], "outside stays");
        assert_eq!(running.places[2], [1.0, 3.0, 3.0], "at the centre it goes to the left");
    }

    #[test]
    fn a_sheet_stays_on_its_pins_and_near_its_size() {
        let (cloth, mut running, pins) = hung(&ClothRules::HALO3);
        let mut wind = HeldWind::default();
        for tick in 0..300 {
            running.tick(&cloth, &pins, &[], wind.step(tick as f32));
        }
        for &(vertex, place) in &pins {
            assert_eq!(running.places[vertex], place);
        }
        for link in &cloth.links {
            let length = distance(running.places[link.ends[0]], running.places[link.ends[1]]);
            assert!(length.is_finite() && length < link.length * 1.5, "{length} against {}", link.length);
        }
    }

    #[test]
    fn gravity_pulls_what_is_not_pinned_and_wind_stirs_it() {
        let settled = |gravity: f32, blow: bool| {
            let (mut cloth, mut running, pins) = hung(&ClothRules::HALO3);
            cloth.gravity = gravity;
            let mut wind = HeldWind::default();
            for tick in 0..120 {
                let push = if blow { wind.step(tick as f32) } else { [0.0; 3] };
                running.tick(&cloth, &pins, &[], push);
            }
            running.places[15]
        };
        let weight = gravity_per_tick(ClothRules::HALO3.tick_rate);
        let (weightless, weighted) = (settled(0.0, false), settled(weight, false));
        assert!(weighted[2] < weightless[2] - 1e-4, "{weighted:?} against {weightless:?}");
        assert!(weighted[1].abs() < 1e-3, "nothing pushes it out of its plane");
        let blown = settled(weight, true);
        assert!(distance(blown, weighted) > 1e-4, "{blown:?} against {weighted:?}");
    }

    /// Halo 2's `cloth_constrain_positions` (Sapien 0xA53150): each link pulls
    /// by `(rest² / (length² + rest²) - 0.5) · length` (0xA532C6..0xA532E8).
    #[test]
    fn halo_2_links_pull_a_stretched_sheet_back_with_the_pin_held() {
        let (cloth, _, pins) = hung(&ClothRules::HALO2);
        let pins = &pins[..1];
        let mut running = RunningCloth::at_rest(&cloth, pins, pins[0].1);
        running.places[15][1] += 0.3;
        for _ in 0..200 {
            running.relax_pulling(&cloth, pins);
        }
        assert_eq!(running.places[pins[0].0], pins[0].1);
        for link in &cloth.links {
            let length = distance(running.places[link.ends[0]], running.places[link.ends[1]]);
            assert!((length - link.length).abs() < 0.05, "{length} against {}", link.length);
        }
    }

    #[test]
    fn a_halo_2_link_at_length_does_not_pull() {
        let (cloth, mut running, _) = hung(&ClothRules::HALO2);
        let before = running.places.clone();
        running.relax_pulling(&cloth, &[]);
        for (place, was) in running.places.iter().zip(&before) {
            assert!(distance(*place, *was) < 0.02, "the rough root leaves only a little");
        }
    }

    #[test]
    fn halo_2_normals_keep_some_of_the_last_tick() {
        let (cloth, mut running, _) = hung(&ClothRules::HALO3);
        running.normals = vec![[1.0, 0.0, 0.0]; running.places.len()];
        running.calculate_normals(&cloth);
        let halo3 = running.normals[5];
        let halo2 = ClothDefinition { rules: &ClothRules::HALO2, ..cloth };
        running.normals = vec![[1.0, 0.0, 0.0]; running.places.len()];
        running.calculate_normals(&halo2);
        assert_ne!(running.normals[5], halo3);
    }

    /// Reach's reset (the 360's 0x82C90BF8) leaves the sheet at the world's
    /// origin, and `cloth_enforce_attachments` (0x82C8F9B0) carries it to the
    /// object's bounding sphere once that is more than 0.4 away; Halo 3 moves
    /// it up to its first pin.
    #[test]
    fn a_reach_sheet_starts_at_its_objects_bounding_sphere() {
        let (cloth, _, pins) = hung(&ClothRules::HALO3);
        let reach = ClothDefinition { rules: &ClothRules::REACH, ..cloth.clone() };
        let start = |cloth: &ClothDefinition, center: [f32; 3]| {
            let mut running = RunningCloth::at_rest(cloth, &pins, center);
            running.pin(cloth, &pins);
            running
        };
        let far = start(&reach, [0.0, 0.0, 2.0]);
        assert_eq!(far.places[15], [cloth.places[15][0], 0.0, cloth.places[15][2] + 2.0]);
        assert_eq!(far.last[15], far.places[15], "its last places go with it");
        assert_eq!(start(&reach, [0.0, 0.0, 0.3]).places[15], cloth.places[15], "a sphere within 0.4 leaves it");
        let halo3 = start(&cloth, [0.0, 0.0, 2.0]);
        assert_eq!(halo3.places[15], [cloth.places[15][0], 0.0, cloth.places[15][2] + pins[0].1[2]], "at the first pin");
        // Once there, it is carried only by a jump.
        let mut moved = far.clone();
        moved.center = [0.0, 0.0, 2.3];
        moved.pin(&reach, &pins);
        assert_eq!(moved.places[15], far.places[15]);
    }

    /// Halo 2 carries a sheet too when its object's sphere has jumped by more
    /// than 0.4 (0xA53BA0), as Reach does, so a flag that a teleport or a skipped
    /// stretch of time took far off is not dragged there through the level.
    #[test]
    fn a_halo_2_sheet_jumps_with_its_object() {
        let (cloth, mut running, _) = hung(&ClothRules::HALO2);
        running.center = [50.0, 0.0, 0.0];
        running.pin(&cloth, &[]);
        assert_eq!(running.places[15], [cloth.places[15][0] + 50.0, cloth.places[15][1], cloth.places[15][2]]);
        assert_eq!(running.last[15], running.places[15], "without a speed of its own");
        let there = running.places.clone();
        running.center = [50.3, 0.0, 0.0];
        running.pin(&cloth, &[]);
        assert_eq!(running.places, there, "less than that pulls at the pins alone");
    }

    use crate::tag_files::test_kits;
    use blam_tags::game::GameId;

    const KIT_FLAG: &str = r"objects\weapons\multiplayer\flag\flag";

    fn weapon(path: &str) -> TagReference {
        TagReference { group: Some(u32::from_be_bytes(*b"weap")), path: path.to_owned() }
    }

    /// An object preview's floor with a wind that turns and swells with the
    /// time: Halo 3 and ODST cloth takes the level's wind
    /// (`ClothWind::Level`), which an object opened alone has none of.
    #[derive(Debug)]
    struct Gusts(crate::effects::surroundings::GridSurroundings);

    use crate::effects::surroundings::Surroundings;

    impl Surroundings for Gusts {
        fn first_hit(&self, from: [f32; 3], step: [f32; 3], test: &crate::effects::surroundings::SurfaceTest) -> Option<crate::effects::surroundings::SurfaceHit> {
            self.0.first_hit(from, step, test)
        }
        fn medium(&self, at: [f32; 3]) -> crate::physics::point_physics::Medium {
            self.0.medium(at)
        }
        fn current(&self, at: [f32; 3]) -> [f32; 3] {
            self.0.current(at)
        }
        fn wind(&self, _: [f32; 3], time: f64, _: WindUse) -> [f32; 3] {
            let time = time as f32;
            [1.5 + (time * 1.7).sin(), 0.8 * (time * 1.3).cos(), 0.2 * (time * 2.9).sin()]
        }
        fn cluster(&self, at: [f32; 3]) -> Option<crate::structures::structure_bsp_constants::ClusterReference> {
            self.0.cluster(at)
        }
        fn light(&self, at: [f32; 3]) -> crate::effects::surroundings::SurroundingLight {
            self.0.light(at)
        }
        fn sheltered(&self, at: [f32; 3], top: f32) -> bool {
            self.0.sheltered(at, top)
        }
        fn light_listing(&self, search: &crate::objects::light_locations::LightSearch) -> Option<crate::objects::light_locations::LightListing> {
            self.0.light_listing(search)
        }
    }

    /// The kit flag's one sheet and its pins, laid on its model's markers as
    /// `PinMarkers::find` lays them: the attachment markers in the game's
    /// search order up to the game's most, then the secondary.
    fn kit_flag_pins(game: GameId) -> Option<(Arc<ClothDefinition>, Vec<ClothPin>)> {
        let kit = test_kits::kit(game)?;
        let tags = kit.tags();
        let object = tags.runtime::<crate::objects::object_definitions::ObjectDefinition>(&weapon(KIT_FLAG), &())
            .unwrap_or_else(|error| panic!("{game:?}: {error}"));
        let [cloth] = object.cloths.as_slice() else { panic!("{game:?}: {} sheets", object.cloths.len()) };
        let model = object.model.as_ref().unwrap_or_else(|| panic!("{game:?}: the flag's model"));
        let named = |name: &str| -> Vec<[f32; 3]> {
            model.markers.iter()
                .filter(|marker| !name.is_empty() && marker.group.eq_ignore_ascii_case(name))
                .map(|marker| position_of(marker.frame))
                .collect()
        };
        let markers: Vec<_> = named(&cloth.attach_marker).into_iter().take(cloth.rules.most_attachments).enumerate().collect();
        let secondary = named(&cloth.secondary_marker).first().map(|&place| (markers.len(), place));
        let pins = cloth_pins(markers, secondary, cloth.grid.map(usize::from), cloth.places.len(), cloth.top, cloth.rules);
        Some((Arc::clone(cloth), pins))
    }

    /// The kit's Reach flag has ten `flag_attach` markers up its pole, and
    /// hangs from all ten, down its first column.
    #[test]
    fn kit_reach_flag_hangs_from_all_ten_markers() {
        let Some((cloth, pins)) = kit_flag_pins(GameId::HaloReach) else { return };
        assert_eq!(*cloth.rules, ClothRules::REACH);
        assert_eq!(pins.iter().map(|pin| pin.vertex).collect::<Vec<_>>(), [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]);
    }

    /// The kit's Halo 3 flag (three `flag_attach` markers and the secondary
    /// `flag_attach01`) keeps Halo 3's rules: six pins at most, and the
    /// secondary pins the sheet's last vertex.
    #[test]
    fn kit_halo_3_cloth_stays_halo_3s() {
        let Some((cloth, pins)) = kit_flag_pins(GameId::Halo3) else { return };
        assert_eq!(*cloth.rules, ClothRules::HALO3);
        assert!(pins.len() <= 6, "{} pins", pins.len());
        assert_eq!(pins.last().map(|pin| pin.vertex), Some(cloth.places.len() - 1), "the secondary");
    }

    /// Each game's kit flag, opened alone in a wind ([`Gusts`]) and run by its
    /// world, moves its sheet as the clock runs and leaves it where it is when
    /// the clock stands (a step of no ticks). Halo CE's stepped flag is no longer the
    /// sheet it loaded with.
    #[test]
    fn each_games_flag_cloth_moves_and_stands_still_when_the_clock_does() {
        use crate::animations::clip_poses::ObjectClips;
        use crate::effects::effect_world::EffectWorld;
        use crate::effects::particles::collision_heap::ParticleHeap;
        use crate::effects::surroundings::GridSurroundings;
        use crate::game::world_clock::WorldClock;
        use crate::objects::carried::carried;
        use crate::objects::object_placement::{ObjectPicks, opened_object};
        use crate::objects::object_states::{ObjectMoment, ObjectStates};
        use crate::render::render_view::{look_along, reversed_projection};

        let position = [-3.0, 0.0, 0.5];
        let eyes = [View {
            position,
            forward: [1.0, 0.0, 0.0],
            view: look_along(position, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            projection: reversed_projection(std::f32::consts::FRAC_PI_2, 1.0, 0.01, None),
            size: [256; 2],
            ..View::default()
        }];
        let mut failures = Vec::new();
        for (game, path) in [
            (GameId::HaloCe, r"weapons\flag\flag"),
            (GameId::Halo2, KIT_FLAG),
            (GameId::Halo3, KIT_FLAG),
            (GameId::Halo3Odst, KIT_FLAG),
            (GameId::HaloReach, KIT_FLAG),
            (GameId::Halo4, KIT_FLAG),
        ] {
            let Some(kit) = test_kits::kit(game) else { continue };
            let tags = kit.tags();
            let objects = Arc::new(opened_object(&weapon(path), &ObjectPicks::default(), &tags)
                .unwrap_or_else(|error| panic!("{game:?}: {error}")));
            let things = carried(&objects, &tags);
            if things.cloths.is_empty() {
                failures.push(format!("{game:?}: the flag has no cloth"));
                continue;
            }
            let mut states = ObjectStates::new(Arc::clone(&objects), &ObjectClips::new(&tags));
            let mut world = EffectWorld::new(&objects, things, &[], Arc::new(Gusts(GridSurroundings { floor: -1.0e6 })), &tags);
            let (mut clock, mut heap) = (WorldClock::for_game(game), ParticleHeap::default());
            // Each sheet's revision, vertices, and the sheet it loaded with.
            let mut sheets = |ticks: u64| -> Vec<(u64, Vec<ClothVertex>, Vec<ClothVertex>)> {
                let step = clock.advance_ticks(ticks);
                let moment = ObjectMoment { time: clock.seconds(), dt: step.seconds() as f32, step, eyes: &eyes };
                states.step(&moment);
                world.step(&states, &mut heap, &moment);
                let parts: Vec<_> = world.cloths.parts().map(|part| (part.key, ClothWorld::sheet(part.definition).vertices)).collect();
                parts.into_iter().filter_map(|(key, rest)| {
                    world.cloths.moved(key, u64::MAX).map(|(revision, vertices)| (revision, vertices.to_vec(), rest))
                }).collect()
            };
            sheets(1);
            let early = sheets(60);
            let late = sheets(90);
            let still = sheets(0);
            if early.is_empty() {
                failures.push(format!("{game:?}: no sheet runs"));
                continue;
            }
            if early.iter().zip(&late).any(|(early, late)| early.1 == late.1) {
                failures.push(format!("{game:?}: the sheet did not move with the clock"));
            }
            if late != still {
                failures.push(format!("{game:?}: the sheet moved with the clock standing"));
            }
            if game == GameId::HaloCe && late.iter().any(|(_, vertices, rest)| vertices == rest) {
                failures.push(format!("{game:?}: the stepped flag is the sheet it loaded with"));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
