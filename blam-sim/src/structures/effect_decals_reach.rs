//! The decals Halo: Reach's effects leave on a level while it runs
//! (`decal_manager.cpp`): [`EffectDecals`], a pool that makes them, thins them
//! out where they overlap, and lets each go when its time is up. The geometry is
//! that of the placed ones ([`structure_runtime_decals`]).
//!
//! Addresses are of Reach MCC Sapien.
//!
//! - **Random numbers.** All decals draw from one seed, set when a map starts
//!   (0x1404FD4BE). A system draws its turn and its mirrors, then casts; only
//!   when it stands does each decal draw its radius, decay, lifespan and sprite
//!   (0x1404FB8C0, 0x1408AD440, 0x1408AD300).
//! - **Room.** What [`EffectGlobals`] leaves the priority of its effect part. A
//!   system that finds the pool full isn't made; none makes way for it
//!   (0x1404FB9C5, 0x1408AD4F5, 0x1408AB087, 0x1408AB0BD). The caps the game has
//!   in its code alone, 256 systems (0x1404FB986) and 2064 decals (0x1408AD4B7),
//!   don't count.
//! - **Overlap.** `max overlapping` counts the systems of its own definition, and
//!   of those down its chain, whose reduced spheres touch; each counts for as
//!   much as it hasn't faded. One too many is left out, or, with enough near
//!   ones, the next definition of the chain stands in for all of them
//!   (0x1404FA730, 0x1404FAAD0).
//! - **Life.** A decal goes when it is older than its lifespan, a system with its
//!   last decal (0x1404FC6F0). Nothing ties it to the effect that made it.
//!
//! [`structure_runtime_decals`]: crate::structures::structure_runtime_decals

use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::math::real_math::distance_squared;
use blam_tags_definitions::runtime::TagReference;

use crate::effects::effect_globals::{DecalHoldback, EffectGlobals};
use crate::effects::effect_world::DecalRequest;
use crate::math::random_math::Random;
use crate::objects::object_placement::ObjectIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_runtime_decals::{
    DecalCast, DecalLimits, DecalMesh, DecalPlacing, DecalSystemDefinition, decal_clusters, decal_pieces,
};
use crate::tag_files::Tags;

/// The seed as a map starts (0x1404FD4BE).
const MAP_SEED: u32 = 20282;

/// How many overlapping systems a stand-in replaces at most (0x1404FADB7).
const MOST_REPLACED: usize = 32;

/// A radius at or below it has no relative threshold (0x14064EF40).
const LEAST_RADIUS: f32 = 1.0e-4;

/// The `scenario decal` of a decal the scenario doesn't have.
const NOT_PLACED: u32 = u32::MAX;

/// A definition an effect can ask for, or one that can stand in for it.
#[derive(Debug, Clone)]
pub struct EffectDecalDefinition {
    pub tag: TagReference,
    pub system: Arc<DecalSystemDefinition>,
    /// Index of its `next decal chain`.
    next: Option<u16>,
}

/// Every definition the effects of a level can ask for, with their chains.
#[derive(Debug, Clone, Default)]
pub struct EffectDecalDefinitions {
    list: Vec<EffectDecalDefinition>,
    /// By path in lower case.
    by_path: HashMap<String, u16>,
    globals: Arc<EffectGlobals>,
}

impl EffectDecalDefinitions {
    /// Empty when the kit has no `effect_globals`.
    pub fn load(tags: &Tags, decals: impl IntoIterator<Item = TagReference>) -> Self {
        let mut out = Self::default();
        let mut open: Vec<TagReference> = decals.into_iter().collect();
        if open.is_empty() {
            return out;
        }
        let Some(globals) = EffectGlobals::of_kit(tags) else { return out };
        out.globals = globals;
        open.reverse();
        while let Some(tag) = open.pop() {
            let path = tag.path.to_ascii_lowercase();
            if out.by_path.contains_key(&path) {
                continue;
            }
            let Ok(index) = u16::try_from(out.list.len()) else { break };
            let Some(system) = tags.noted(tags.runtime::<DecalSystemDefinition>(&tag, &())) else { continue };
            open.extend(system.next_chain.clone());
            out.by_path.insert(path, index);
            out.list.push(EffectDecalDefinition { tag, system, next: None });
        }
        out.link();
        out
    }

    fn link(&mut self) {
        for definition in &mut self.list {
            definition.next = definition.system.next_chain.as_ref().and_then(|next| self.by_path.get(&next.path.to_ascii_lowercase()).copied());
        }
    }

    /// As [`DecalMesh::system`] counts them.
    pub fn list(&self) -> &[EffectDecalDefinition] {
        &self.list
    }

    fn get(&self, index: u16) -> Option<&EffectDecalDefinition> {
        self.list.get(usize::from(index))
    }

    /// What a system of `other` counts for one of `own`: 1, times `own`'s chain
    /// threshold for every step down the chain. `None`: it isn't in the chain.
    fn weight(&self, own: u16, other: u16) -> Option<i32> {
        let threshold = self.get(own)?.system.chain_upgrade_threshold as f32;
        let mut weight = 1i32;
        let mut at = own;
        // As many steps as there are definitions: a chain could be a ring.
        for _ in 0..self.list.len() {
            if at == other {
                return Some(weight);
            }
            weight = (threshold * weight as f32) as i32;
            at = self.get(at)?.next?;
        }
        None
    }
}

impl DecalSystemDefinition {
    /// `overlapping threshold` in the system's radius (0x14064EF40).
    fn relative_overlapping_threshold(&self) -> f32 {
        if self.flags.relative_overlapping_radius {
            self.overlapping_threshold
        } else if self.runtime_max_radius > LEAST_RADIUS {
            self.overlapping_threshold / self.runtime_max_radius
        } else {
            0.0
        }
    }

    /// The radius of the sphere that counts for the overlap.
    fn overlap_radius(&self) -> f32 {
        ((1.0 - self.relative_overlapping_threshold()) * self.runtime_max_radius).max(0.0)
    }

    /// The radius within which systems count as near.
    fn chain_radius(&self) -> f32 {
        (self.chain_checking_radius * self.runtime_max_radius).max(0.0)
    }
}

/// One decal of a system that stands.
#[derive(Debug, Clone)]
pub struct EffectDecal {
    pub pieces: Vec<DecalMesh>,
    lifespan: f32,
    decay: f32,
    /// 1 until it decays, 0 at its end.
    pub fade: f32,
}

impl EffectDecal {
    fn fade_at(&self, age: f32) -> f32 {
        ((self.lifespan - age) / self.decay).clamp(0.0, 1.0)
    }
}

/// A decal system that stands.
#[derive(Debug, Clone)]
pub struct EffectDecalSystem {
    /// No other system of the pool ever has it.
    pub serial: u64,
    /// Index in [`EffectDecalDefinitions::list`].
    pub definition: u16,
    /// Where it hit.
    pub center: [f32; 3],
    /// It draws with any of them.
    pub clusters: Vec<ClusterReference>,
    /// The object whose effect made it.
    pub owner: Option<ObjectIndex>,
    pub decals: Vec<EffectDecal>,
    /// World clock.
    born: f64,
    /// Its least faded decal's.
    fade: f32,
    /// How often another was left out because of it.
    upgrades: i32,
}

#[derive(Debug, PartialEq)]
enum Overlap {
    Admitted,
    Rejected,
    /// The next definition of the chain is tried in place of these slots.
    Upgrade(Vec<usize>),
}

/// The pool (module doc).
#[derive(Debug)]
pub struct EffectDecals {
    random: Random,
    /// A new system takes the first free slot, and they draw in this order.
    slots: Vec<Option<EffectDecalSystem>>,
    made: u64,
    revision: u64,
    time: f64,
    /// When the next decal starts to fade or goes; nothing changes before.
    next_change: f64,
}

impl Default for EffectDecals {
    fn default() -> Self {
        Self { random: Random(MAP_SEED), slots: Vec::new(), made: 0, revision: 0, time: 0.0, next_change: f64::INFINITY }
    }
}

impl EffectDecals {
    /// Those that stand, in the order they draw.
    pub fn systems(&self) -> impl Iterator<Item = &EffectDecalSystem> {
        self.slots.iter().flatten()
    }

    /// Goes up when a decal came or went, not as one fades.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Brings the pool to `time` and makes what `requests` ask for. A clock that
    /// went back starts the map over (0x1404FD2F0).
    pub fn advance(&mut self, definitions: &EffectDecalDefinitions, level: &Level, mut requests: Vec<DecalRequest>, time: f64) {
        if time < self.time {
            *self = Self { made: self.made, revision: self.revision + 1, ..Self::default() };
        }
        self.time = time;
        if requests.is_empty() && time < self.next_change {
            return;
        }
        // Effects report run by run; the seed and the slots go by the clock.
        requests.sort_by(|a, b| a.time.total_cmp(&b.time));
        for request in &requests {
            self.age_to(request.time);
            self.create(definitions, level, request);
        }
        self.age_to(time);
    }

    /// 0x1404FC6F0.
    fn age_to(&mut self, time: f64) {
        self.next_change = f64::INFINITY;
        for slot in &mut self.slots {
            let Some(system) = slot else { continue };
            let age = (time - system.born).max(0.0) as f32;
            let before = system.decals.len();
            // Past its lifespan, not at it (0x1408ADB80).
            system.decals.retain(|decal| age <= decal.lifespan);
            if system.decals.len() != before {
                self.revision += 1;
            }
            if system.decals.is_empty() {
                *slot = None;
                continue;
            }
            system.fade = 0.0;
            for decal in &mut system.decals {
                decal.fade = decal.fade_at(age);
                system.fade = system.fade.max(decal.fade);
                let decays = system.born + f64::from(decal.lifespan - decal.decay);
                self.next_change = self.next_change.min(decays.max(time));
            }
        }
    }

    /// `c_decal_system::create_at_index` (0x1404FB8C0).
    fn create(&mut self, definitions: &EffectDecalDefinitions, level: &Level, request: &DecalRequest) {
        let Some(&asked) = definitions.by_path.get(&request.decal.path.to_ascii_lowercase()) else { return };
        let Some(system) = definitions.get(asked).map(|definition| Arc::clone(&definition.system)) else { return };
        let available = |what| definitions.globals.available(what, request.priority);
        if self.systems().count() >= available(DecalHoldback::System) {
            return;
        }
        // Taken before any overlapping one goes.
        let slot = self.slots.iter().position(Option::is_none).unwrap_or(self.slots.len());
        let Some(cast) = DecalCast::new(level, system.flags, request.origin, request.direction, request.up, &mut self.random) else { return };
        // An object in the way takes the hit, and no decal lies on one
        // (0x1404FAD90).
        if request.object_ahead.is_some_and(|ahead| ahead <= cast.distance()) {
            return;
        }
        let center = cast.center();
        let Some(definition) = self.thin_out(definitions, asked, center) else { return };
        // The stand-in brings its decals; how far it reaches and how many it
        // makes stay the first one's.
        let Some(laid) = definitions.get(definition).map(|definition| Arc::clone(&definition.system)) else { return };
        let room = available(DecalHoldback::Decal).saturating_sub(self.systems().map(|system| system.decals.len()).sum::<usize>());
        let rolls: Vec<_> = laid.decals.iter().take(system.decals.len().min(room)).map(|decal| (decal, decal.roll(&mut self.random))).collect();
        let radius = system.runtime_max_radius;
        let Some(primary) = cast.cluster(level, None) else { return };
        let hits = cast.hits(level, system.flags, radius, DecalLimits::REACH);
        let (mut vertices, mut indices) = self.systems().flat_map(|system| &system.decals).fold((0, 0), |used, decal| add_size(used, &decal.pieces));
        let mut decals = Vec::with_capacity(rolls.len());
        for (index, (decal, roll)) in (0u16..).zip(&rolls) {
            let placing = DecalPlacing {
                system: &system,
                decal,
                names: (NOT_PLACED, definition, index),
                sprite: roll.sprite,
                // The width goes by the map's first image, not by the sprite
                // (0x1408AD440).
                extents: [roll.radius * decal.bitmap_aspect, roll.radius],
                radius,
                fallback: None,
            };
            // The system stands only when each of its decals does.
            let Some(pieces) = decal_pieces(level, &cast, &hits, &placing, DecalLimits::REACH) else { return };
            (vertices, indices) = add_size((vertices, indices), &pieces);
            if vertices > available(DecalHoldback::Vertex) || indices > available(DecalHoldback::Index) {
                return;
            }
            decals.push(EffectDecal { pieces, lifespan: roll.lifespan, decay: roll.decay, fade: 1.0 });
        }
        if decals.is_empty() {
            return;
        }
        self.made += 1;
        self.revision += 1;
        let made = EffectDecalSystem {
            serial: self.made,
            definition,
            center,
            clusters: decal_clusters(level, primary, center, radius, DecalLimits::REACH),
            owner: request.owner,
            decals,
            born: request.time,
            fade: 1.0,
            upgrades: 0,
        };
        match self.slots.get_mut(slot) {
            Some(free) => *free = Some(made),
            None => self.slots.push(Some(made)),
        }
    }

    /// The definition that may stand at `center` for one of `asked`, which goes
    /// down the chain until one is admitted; what it stands in for goes.
    fn thin_out(&mut self, definitions: &EffectDecalDefinitions, asked: u16, center: [f32; 3]) -> Option<u16> {
        let mut definition = asked;
        let mut replaced = Vec::new();
        // As many steps as there are definitions: a chain could be a ring.
        for _ in 0..=definitions.list.len() {
            match self.overlap(definitions, definition, center, MOST_REPLACED - replaced.len()) {
                Overlap::Rejected => return None,
                Overlap::Upgrade(slots) => {
                    replaced.extend(slots);
                    definition = definitions.get(definition)?.next?;
                }
                Overlap::Admitted => {
                    if !replaced.is_empty() {
                        self.revision += 1;
                    }
                    // A slot can be listed once for each step.
                    for slot in replaced {
                        self.slots[slot] = None;
                    }
                    return Some(definition);
                }
            }
        }
        None
    }

    /// Whether one of `own` may stand at `center` (0x1404FA730).
    fn overlap(&mut self, definitions: &EffectDecalDefinitions, own: u16, center: [f32; 3], most: usize) -> Overlap {
        let Some(entry) = definitions.get(own) else { return Overlap::Rejected };
        let system = Arc::clone(&entry.system);
        if system.max_overlapping <= 0 {
            return Overlap::Admitted;
        }
        let threshold = system.chain_upgrade_threshold as f32;
        let (overlap_radius, chain_radius) = (system.overlap_radius(), system.chain_radius());
        let (mut near, mut sum, mut same, mut last, mut listed) = (0.0f32, 0.0f32, false, None, Vec::new());
        for (slot, other) in self.slots.iter().enumerate().filter_map(|(slot, other)| Some((slot, other.as_ref()?))) {
            let (Some(weight), Some(definition)) = (definitions.weight(own, other.definition), definitions.get(other.definition)) else { continue };
            let distance = distance_squared(other.center, center);
            if distance <= (definition.system.chain_radius() + chain_radius).powi(2) {
                last = Some(slot);
                near += (weight + other.upgrades) as f32;
            }
            if distance <= (definition.system.overlap_radius() + overlap_radius).powi(2) {
                last = Some(slot);
                sum += weight as f32 * other.fade;
                if listed.len() < most {
                    listed.push(slot);
                }
                same |= other.definition == own;
            }
        }
        if system.max_overlapping as f32 >= sum + 1.0 {
            return Overlap::Admitted;
        }
        let Some(next) = definitions.get(own).and_then(|definition| definition.next) else { return Overlap::Rejected };
        if definitions.get(next).is_none() {
            return Overlap::Rejected;
        }
        if same && near + 1.0 >= threshold {
            return Overlap::Upgrade(listed);
        }
        let Some(last) = last.and_then(|slot| self.slots.get_mut(slot)?.as_mut()) else { return Overlap::Rejected };
        last.upgrades += 1;
        if last.upgrades as f32 > threshold { Overlap::Upgrade(listed) } else { Overlap::Rejected }
    }
}

/// `used` vertices and indices, and those of `pieces`.
fn add_size(used: (usize, usize), pieces: &[DecalMesh]) -> (usize, usize) {
    pieces.iter().fold(used, |(vertices, indices), piece| (vertices + piece.vertices.len(), indices + piece.indices.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Definition 0 with the chain to definition 1.
    fn definitions(most: i32, chain: bool) -> EffectDecalDefinitions {
        let system = |max_overlapping, chain_upgrade_threshold| {
            Arc::new(DecalSystemDefinition { max_overlapping, chain_upgrade_threshold, chain_checking_radius: 1.0, runtime_max_radius: 0.5, ..DecalSystemDefinition::default() })
        };
        let entry = |system, next| EffectDecalDefinition { tag: TagReference::default(), system, next };
        EffectDecalDefinitions { list: vec![entry(system(most, 3), chain.then_some(1)), entry(system(0, 0), None)], by_path: HashMap::new(), globals: Arc::default() }
    }

    fn system(definition: u16, x: f32, born: f64) -> EffectDecalSystem {
        let decal = EffectDecal { pieces: Vec::new(), lifespan: 10.0, decay: 4.0, fade: 1.0 };
        EffectDecalSystem {
            serial: 0,
            definition,
            center: [x, 0.0, 0.0],
            clusters: Vec::new(),
            owner: None,
            decals: vec![decal],
            born,
            fade: 1.0,
            upgrades: 0,
        }
    }

    fn pool(systems: impl IntoIterator<Item = EffectDecalSystem>) -> EffectDecals {
        EffectDecals { slots: systems.into_iter().map(Some).collect(), ..EffectDecals::default() }
    }

    /// Two may touch, a third is left out; one out of reach isn't, nor one that
    /// comes when the others have half faded.
    #[test]
    fn one_too_many_is_left_out() {
        let definitions = definitions(2, false);
        let mut pool = pool([system(0, 0.0, 0.0), system(0, 0.9, 0.0)]);
        assert_eq!(pool.overlap(&definitions, 0, [0.4, 0.0, 0.0], MOST_REPLACED), Overlap::Rejected);
        assert_eq!(pool.overlap(&definitions, 0, [1.5, 0.0, 0.0], MOST_REPLACED), Overlap::Admitted);
        assert_eq!(pool.overlap(&definitions, 1, [0.4, 0.0, 0.0], MOST_REPLACED), Overlap::Admitted, "it sets no limit");
        pool.age_to(8.0);
        assert_eq!(pool.overlap(&definitions, 0, [0.4, 0.0, 0.0], MOST_REPLACED), Overlap::Admitted);
    }

    /// With as many near ones as the chain asks for the next definition stands
    /// in for them; with fewer the last near one counts who was left out.
    #[test]
    fn a_chain_replaces_what_overlaps() {
        let definitions = definitions(2, true);
        let mut full = pool([system(0, 0.0, 0.0), system(0, 0.1, 0.0)]);
        assert_eq!(full.thin_out(&definitions, 0, [0.0; 3]), Some(1));
        assert_eq!(full.systems().count(), 0);
        let mut few = pool([system(0, 0.0, 0.0), system(1, 0.0, 0.0)]);
        // The stand-in weighs as many as it stands for.
        assert_eq!(definitions.weight(0, 1), Some(3));
        assert_eq!(few.thin_out(&definitions, 0, [0.0; 3]), Some(1));
        let mut lone = pool([system(1, 0.0, 0.0)]);
        for _ in 0..3 {
            assert_eq!(lone.thin_out(&definitions, 0, [0.0; 3]), None);
        }
        assert_eq!(lone.thin_out(&definitions, 0, [0.0; 3]), Some(1), "the fourth is one more than the chain asks for");
    }

    /// Whole until it decays, then linear, and gone after its lifespan, which is
    /// all that counts as a change of the pool.
    #[test]
    fn a_decal_fades_and_goes() {
        let mut pool = pool([system(0, 0.0, 1.0)]);
        let fade = |pool: &EffectDecals| pool.systems().next().map(|system| system.decals[0].fade);
        pool.age_to(6.9);
        assert_eq!((fade(&pool), pool.next_change), (Some(1.0), 7.0));
        pool.age_to(9.0);
        assert_eq!(fade(&pool), Some(0.5));
        assert_eq!(pool.revision(), 0);
        pool.age_to(11.5);
        assert_eq!((fade(&pool), pool.revision()), (None, 1));
        assert!(pool.next_change.is_infinite());
    }

    #[test]
    fn the_threshold_is_a_part_of_the_radius() {
        let system = DecalSystemDefinition { overlapping_threshold: 0.25, runtime_max_radius: 0.5, ..DecalSystemDefinition::default() };
        assert_eq!(system.relative_overlapping_threshold(), 0.5);
        let mut relative = system;
        relative.flags.relative_overlapping_radius = true;
        assert_eq!(relative.relative_overlapping_threshold(), 0.25);
    }
}
