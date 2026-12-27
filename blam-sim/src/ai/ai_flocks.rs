//! Flocks placed as creatures, Halo 2 on.
//!
//! What the engine does at BSP activation (Ares `ai/ai_flocks.cpp`; MCC
//! `halo3.dll` `flock_place` `0x1805DE038` read and matching):
//!
//! - `flocks_initialize_for_new_structure_bsp` (`:182`): every `flocks[]`
//!   element whose `bsp` is valid and active and whose `not initially created`
//!   flag is clear is placed.
//! - `flock_place` (`:253`): only when its `boid creature` names a creature
//!   palette entry with a tag AND its `flock definition` names a flock palette
//!   entry with a tag. A flock `flock initially stopped` is made and emits
//!   nothing.
//! - `flock_new` (`:769`) starts the flock spewing; `flock_set_spewing(true)`
//!   (`:1312`) picks ONE spew source (`flock_choose_source`, `:793`: by
//!   `weight`, or uniformly when the weights sum to 0) unless `one creature per
//!   source`, where each creature picks an unused source and the used set
//!   resets once all are used.
//! - `flock_update` (`:1350`) creates one creature per production interval
//!   while the count is below `boid count`'s maximum, then stops spewing. A
//!   still view shows that settled flock: the maximum, each boid where
//!   `flock_create_creature` (`:897`) put it, before `boid_update` flies it.
//! - `flock_create_creature`: scale uniform in `scale` when both bounds are
//!   above 0 (else the placement's default 1); x and y uniform in the source's
//!   `±radius` box; z: "on ground" (`creature physics flying` OR the source's
//!   `ground source` flag, as Ares writes the test) drops from `z + radius`
//!   along `2·radius` down to the first hit (no hit: the source's z), else
//!   uniform in `±radius`; facing: the source's yaw, or uniform in `[0, 2π)`
//!   when the stored yaw is exactly 0, about world up (no pitch, no roll).
//!
//! Halo 4 does the same (Sapien `0x1402F2FD0`, `0x1402F0F70`), and on a plain
//! Sapien load too: its BSP step (`0x1402AD4A0`, the `ai` entry of
//! `g_game_systems` at `0x141BBA480`, slot 7) places flocks only once
//! `ai_globals+1` is set, and the same entry's new-map step (`0x1402AD320`,
//! slot 3) sets it, unconditionally, at `0x1402AD3FF`. The script rebuild
//! `0x1402AE400` is a second way in. Halo 2's game tick (Sapien `0x5E9AB0`,
//! through `0x49A7A0`, `0x4D2FB0`, `0x4D2490`) makes creatures while a flock
//! runs and has fewer than its `boid count` (`0x4D19D0`); its flocks name their
//! creature themselves and have no definition tag.
//!
//! Not the game's (said so): the engine's own random sequence (a seeded
//! generator stands in, so the same seed gives the same flock); every source
//! is taken as active (the engine needs its cluster activated by a player
//! view, `flock_update_activation_status`); the down test uses front faces
//! only (`k_movement_collision_flags` not read).

use std::collections::HashMap;

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::{euler_basis, frame};
use blam_tags::math::{RealEulerAngles3d, RealPoint3d, RealVector3d};
use blam_tags_definitions::runtime::TagReference;

use crate::objects::object_placement::LevelObjects;
use crate::physics::collision_bsp::CollisionTestFlags;
use crate::scenario::scenario::{PlacementSource, ScenarioModel};
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::scenario::scenario_layers::{Category, OpenLayer, ScenarioLayers};
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::Tags;

/// A flock source (`flock_source_block`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FlockSourceDef {
    pub position: [f32; 3],
    /// `starting yaw, pitch`'s yaw, radians as stored (pitch is not read).
    pub yaw: f32,
    pub radius: f32,
    pub weight: f32,
    /// `source flags` bit 0, `ground source`.
    pub ground: bool,
}

/// A scenario `flocks[]` element, by field name.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FlockInstance {
    pub name: String,
    /// The tag it stands in.
    pub source: PlacementSource,
    /// Its `flock definition` names a flock palette entry with a tag. Halo 2's
    /// flocks are their own definition.
    pub has_definition: bool,
    /// The BSP it belongs to, as its tag counts them (Halo 4's child scenarios
    /// have lists of their own).
    pub bsp: Option<BspIndex>,
    pub not_initially_created: bool,
    pub initially_stopped: bool,
    pub one_creature_per_source: bool,
    pub sources: Vec<FlockSourceDef>,
    /// `creature palette[boid creature]`; Halo 2's `creature`.
    pub creature: Option<TagReference>,
    /// The creature's `physics` flag `flying`.
    pub creature_flies: bool,
    pub boid_count: (i16, i16),
    pub scale: (f32, f32),
}

/// The tag row `index` of a palette names in `field`.
fn palette_tag(palette: &[TagStruct<'_>], index: Option<usize>, field: &str) -> Option<TagReference> {
    tag_of(palette.get(index?)?, field)
}

fn tag_of(holder: &TagStruct<'_>, field: &str) -> Option<TagReference> {
    holder.reference(field).map(|at| TagReference { group: Some(at.group), path: at.name.to_owned() })
}

fn read_sources(flock: &TagStruct<'_>, ground_sources: bool) -> Vec<FlockSourceDef> {
    let source = |s: &TagStruct<'_>| FlockSourceDef {
        position: s.read_vec3("position").to_array(),
        yaw: s.read_euler2d("starting yaw, pitch").yaw,
        radius: s.real("radius"),
        weight: s.real("weight"),
        ground: ground_sources && s.has_flag("source flags", "ground source"),
    };
    flock.elements("sources").iter().map(source).collect()
}

impl FlockInstance {
    /// The flocks of the scenario, all its layers'. Halo CE has none.
    pub(crate) fn read(layers: &ScenarioLayers, tags: &Tags) -> Vec<FlockInstance> {
        let of_layer: fn(&ScenarioLayers, &OpenLayer) -> Vec<FlockInstance> = match layers.game() {
            GameId::HaloCe => return Vec::new(),
            GameId::Halo2 => |_, layer| halo2_flocks(layer),
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => palette_flocks,
        };
        let mut flocks: Vec<FlockInstance> = layers.sources(Category::Ai).flat_map(|layer| of_layer(layers, layer)).collect();
        let mut known: HashMap<TagReference, bool> = HashMap::new();
        for flock in &mut flocks {
            let Some(creature) = &flock.creature else { continue };
            flock.creature_flies = *known.entry(creature.clone()).or_insert_with(|| {
                let Some(tag) = tags.noted(tags.skim(creature)) else { return false };
                tag.root().descend("physics").is_some_and(|physics| physics.has_flag("flags", "flying"))
            });
        }
        flocks
    }

    /// The BSP it belongs to, as the merged scenario counts them.
    fn level_bsp(&self, scenario: &ScenarioModel) -> Option<BspIndex> {
        let own = self.bsp?;
        match &scenario.layer(self.source).bsps {
            Some(merged) => merged.get(usize::from(own)).copied().flatten(),
            None => Some(own),
        }
    }
}

fn halo2_flocks(layer: &OpenLayer) -> Vec<FlockInstance> {
    let flock = |f: &TagStruct<'_>| {
        let count = f.read_short_bounds("boid count");
        FlockInstance {
            name: f.string_id("flock name").to_owned(),
            source: layer.source,
            has_definition: true,
            bsp: f.index("bsp").and_then(|bsp| BspIndex::try_from(bsp).ok()),
            not_initially_created: false,
            initially_stopped: f.has_flag("flags", "flock initially stopped"),
            one_creature_per_source: false,
            sources: read_sources(f, false),
            creature: tag_of(f, "creature"),
            creature_flies: false,
            boid_count: (count.lower, count.upper),
            scale: f.bounds("scale").into(),
        }
    };
    layer.tag.root().elements("flocks").iter().map(flock).collect()
}

/// Halo 3 on: a flock names its definition and its creature by palette row.
fn palette_flocks(layers: &ScenarioLayers, layer: &OpenLayer) -> Vec<FlockInstance> {
    let root = layer.tag.root();
    let definitions = root.elements("flock palette");
    // A child scenario has its own creatures; an AI resource has none, and
    // means those of the tag that holds the level's.
    let owner = if layer.categories.contains(&Category::Creatures) { Some(layer) } else { layers.sources(Category::Creatures).next() };
    let creatures = owner.map(|owner| owner.tag.root().elements("creature palette")).unwrap_or_default();
    let flock = |f: &TagStruct<'_>| {
        let count = f.read_short_bounds("boid count");
        FlockInstance {
            name: f.string_id("flock name").to_owned(),
            source: layer.source,
            has_definition: palette_tag(&definitions, f.index("flock definition"), "reference").is_some(),
            bsp: f.index("bsp").and_then(|bsp| BspIndex::try_from(bsp).ok()),
            not_initially_created: f.has_flag("flags", "not initially created"),
            initially_stopped: f.has_flag("flags", "flock initially stopped"),
            one_creature_per_source: f.has_flag("flags", "one creature per source"),
            sources: read_sources(f, true),
            creature: palette_tag(&creatures, f.index("boid creature"), "name"),
            creature_flies: false,
            boid_count: (count.lower, count.upper),
            scale: f.bounds("scale").into(),
        }
    };
    root.elements("flocks").iter().map(flock).collect()
}

/// A boid placed as a creature.
#[derive(Debug, Clone, PartialEq)]
pub struct FlockCreature {
    /// Its flock's index in [`ScenarioModel::flocks`].
    pub flock: usize,
    /// The source it was made at.
    pub source: usize,
    /// The creature.
    pub definition: TagReference,
    /// Empty: a flock names no variant, so the creature takes its default.
    pub variant: String,
    pub position: [f32; 3],
    /// Radians about world up.
    pub yaw: f32,
    pub scale: f32,
    /// The creature's world matrix (column major: forward, left, up at its
    /// scale, then its position).
    pub transform: [f32; 12],
}

/// `flock_choose_source` (module doc); `used` is the flock's used-source set.
fn choose_source(flock: &FlockInstance, used: &mut [bool], random: &mut FlockRandom) -> usize {
    let n = flock.sources.len();
    if flock.one_creature_per_source {
        if used.iter().all(|&u| u) {
            used.iter_mut().for_each(|u| *u = false);
        }
        let free: Vec<usize> = (0..n).filter(|&i| !used[i]).collect();
        let pick = free[((random.unit() * free.len() as f32) as usize).min(free.len() - 1)];
        used[pick] = true;
        return pick;
    }
    let total: f32 = flock.sources.iter().map(|s| s.weight).sum();
    if total > 0.0 {
        let chance = random.between(0.0, total);
        let mut running = 0.0;
        for (i, s) in flock.sources.iter().enumerate() {
            running += s.weight;
            if chance <= running {
                return i;
            }
        }
        n - 1
    } else {
        ((random.unit() * n as f32) as usize).min(n - 1)
    }
}

/// The random numbers of a flock: the same seed gives the same flock.
struct FlockRandom(u64);

impl FlockRandom {
    fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Self((z ^ (z >> 31)) | 1)
    }

    /// `[0, 1)`.
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        bits as f32 / (1u64 << 24) as f32
    }

    fn between(&mut self, lower: f32, upper: f32) -> f32 {
        lower + (upper - lower) * self.unit()
    }
}

/// The settled boids of the flocks `flock_place` makes (module doc). `active`
/// answers for a flock's BSP; `ground` is the down test (`from`, the whole
/// segment) giving the first hit.
fn flock_creatures(
    flocks: &[FlockInstance],
    active: impl Fn(&FlockInstance) -> bool,
    seed: u64,
    mut ground: impl FnMut([f32; 3], [f32; 3]) -> Option<[f32; 3]>,
) -> Vec<FlockCreature> {
    let mut out = Vec::new();
    for (index, flock) in flocks.iter().enumerate() {
        let Some(creature) = &flock.creature else { continue };
        if !flock.has_definition || flock.not_initially_created || flock.initially_stopped || flock.sources.is_empty() || !active(flock) {
            continue;
        }
        let count = usize::try_from(flock.boid_count.1).unwrap_or(0);
        let mut random = FlockRandom::new(seed ^ (index as u64).wrapping_mul(0x0100_0000_01B3));
        let mut used = vec![false; flock.sources.len()];
        // Spewing from one source unless one creature per source.
        let spew = (!flock.one_creature_per_source).then(|| choose_source(flock, &mut used, &mut random));
        for _ in 0..count {
            let s = spew.unwrap_or_else(|| choose_source(flock, &mut used, &mut random));
            let source = &flock.sources[s];
            let (lo, hi) = flock.scale;
            let scale = if lo > 0.0 && hi > 0.0 { random.between(lo, hi) } else { 1.0 };
            let r = source.radius;
            let x = source.position[0] + random.between(-r, r);
            let y = source.position[1] + random.between(-r, r);
            let position = if flock.creature_flies || source.ground {
                let from = [x, y, source.position[2] + r];
                ground(from, [0.0, 0.0, -2.0 * r]).unwrap_or([x, y, source.position[2]])
            } else {
                [x, y, source.position[2] + random.between(-r, r)]
            };
            #[allow(clippy::float_cmp)]
            let yaw = if source.yaw == 0.0 { random.between(0.0, std::f32::consts::TAU) } else { source.yaw };
            let rotation = RealEulerAngles3d { yaw, pitch: 0.0, roll: 0.0 };
            out.push(FlockCreature {
                flock: index,
                source: s,
                definition: creature.clone(),
                variant: String::new(),
                position,
                yaw,
                scale,
                transform: frame(euler_basis(rotation), position, scale),
            });
        }
    }
    out
}

/// The boids of the level's flocks as they stand once each flock is full: at
/// their sources, before the first of them moves. The same seed gives the same
/// flocks. The down test meets the active BSPs alone: whether the game's also
/// meets `_objects` stands in flags that are not read.
pub fn place_flocks(level: &Level, _objects: &LevelObjects, seed: u64) -> Vec<FlockCreature> {
    let ground = |from: [f32; 3], v: [f32; 3]| -> Option<[f32; 3]> {
        if v[2] == 0.0 {
            return None;
        }
        let start = RealPoint3d { x: from[0], y: from[1], z: from[2] };
        let vector = RealVector3d { i: v[0], j: v[1], k: v[2] };
        level.collision.test_vector(level.active, start, vector, CollisionTestFlags::front_facing()).map(|hit| hit.point.to_array())
    };
    flock_creatures(&level.scenario.flocks, is_active(&level.scenario, level.active), seed, ground)
}

fn is_active(scenario: &ScenarioModel, active: BspMask) -> impl Fn(&FlockInstance) -> bool {
    move |flock| flock.level_bsp(scenario).is_some_and(|bsp| active.contains(bsp))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gull() -> TagReference {
        TagReference { group: Some(u32::from_be_bytes(*b"crea")), path: "objects\\creatures\\gull".into() }
    }

    fn flock(sources: Vec<FlockSourceDef>) -> FlockInstance {
        FlockInstance {
            name: "gulls".into(),
            has_definition: true,
            bsp: Some(0),
            sources,
            creature: Some(gull()),
            boid_count: (2, 6),
            scale: (0.5, 0.7),
            ..FlockInstance::default()
        }
    }

    fn place(flocks: &[FlockInstance], active: BspMask, seed: u64) -> Vec<FlockCreature> {
        flock_creatures(flocks, |flock| flock.bsp.is_some_and(|bsp| active.contains(bsp)), seed, |_, _| None)
    }

    fn source(position: [f32; 3], yaw: f32, radius: f32, weight: f32) -> FlockSourceDef {
        FlockSourceDef { position, yaw, radius, weight, ground: false }
    }

    /// The maximum count, each inside its source's box, scaled inside the
    /// bounds, facing the stored yaw (radians as stored) about world up; the
    /// same seed the same flock, another seed another.
    #[test]
    fn a_settled_flock_is_its_maximum_inside_the_source_box() {
        let s = source([10.0, 0.0, 5.0], std::f32::consts::FRAC_PI_2, 3.0, 1.0);
        let flocks = vec![flock(vec![s])];
        let boids = place(&flocks, BspMask::single(0), 3);
        assert_eq!(boids.len(), 6);
        for b in &boids {
            assert!((0..3).all(|k| (b.position[k] - s.position[k]).abs() <= 3.0 + 1e-4), "{b:?}");
            assert!((0.5..=0.7).contains(&b.scale));
            let f = [b.transform[0], b.transform[1], b.transform[2]];
            assert!(f[0].abs() < 1e-5 && (f[1] - b.scale).abs() < 1e-5 && f[2].abs() < 1e-5, "yaw π/2: forward +y, {f:?}");
        }
        assert_eq!(boids, place(&flocks, BspMask::single(0), 3));
        assert_ne!(boids, place(&flocks, BspMask::single(0), 4));
    }

    /// `flock_place`'s gates: an inactive BSP, `not initially created`,
    /// `flock initially stopped`, a missing flock definition or creature each
    /// place nothing (controls of the placing flock above).
    #[test]
    fn flocks_the_engine_does_not_place_place_nothing() {
        let s = source([0.0; 3], 1.0, 1.0, 1.0);
        let base = flock(vec![s]);
        assert!(!place(std::slice::from_ref(&base), BspMask::single(0), 1).is_empty(), "the control places");
        assert!(place(std::slice::from_ref(&base), BspMask::single(1), 1).is_empty());
        for f in [
            FlockInstance { not_initially_created: true, ..base.clone() },
            FlockInstance { initially_stopped: true, ..base.clone() },
            FlockInstance { has_definition: false, ..base.clone() },
            FlockInstance { creature: None, ..base.clone() },
            FlockInstance { sources: Vec::new(), ..base.clone() },
            FlockInstance { boid_count: (0, 0), ..base },
        ] {
            assert!(place(&[f], BspMask::single(0), 1).is_empty());
        }
    }

    /// One spew source for the whole flock (weighted), unless one creature
    /// per source, which uses every source before reusing one.
    #[test]
    fn a_flock_spews_from_one_source_unless_one_per_source() {
        let a = source([0.0; 3], 1.0, 0.0, 1.0);
        let b = source([100.0, 0.0, 0.0], 1.0, 0.0, 1.0);
        let c = source([200.0, 0.0, 0.0], 1.0, 0.0, 0.0);
        let spewing = flock(vec![a, b, c]);
        for seed in 0..8 {
            let boids = place(std::slice::from_ref(&spewing), BspMask::single(0), seed);
            assert!(boids.iter().all(|x| x.source == boids[0].source), "one source per flock");
            assert_ne!(boids[0].source, 2, "a weight-0 source is never chosen while others weigh");
        }
        let each = FlockInstance { one_creature_per_source: true, boid_count: (3, 3), ..spewing };
        let mut sources: Vec<usize> = place(&[each], BspMask::single(0), 5).iter().map(|x| x.source).collect();
        sources.sort_unstable();
        assert_eq!(sources, vec![0, 1, 2], "each source once before any again");
    }

    /// A stored yaw of exactly 0 means a random facing; an on-ground boid
    /// (flying creature or ground source) drops to the down test's hit.
    #[test]
    fn zero_yaw_is_random_and_ground_boids_drop() {
        let flocks = vec![flock(vec![source([0.0, 0.0, 10.0], 0.0, 2.0, 1.0)])];
        let boids = place(&flocks, BspMask::single(0), 9);
        let yaws: Vec<f32> = boids.iter().map(|b| b.yaw).collect();
        assert!(yaws.iter().any(|&y| (y - yaws[0]).abs() > 1e-3), "random facings differ: {yaws:?}");
        let flying: Vec<FlockInstance> = flocks.into_iter().map(|flock| FlockInstance { creature_flies: true, ..flock }).collect();
        let mut asked = Vec::new();
        let dropped = flock_creatures(&flying, |_| true, 9, |from, v| {
            asked.push((from, v));
            Some([from[0], from[1], 1.0])
        });
        assert!(dropped.iter().all(|b| b.position[2] == 1.0));
        assert!(asked.iter().all(|(from, v)| from[2] == 12.0 && v[2] == -4.0), "from z + radius along 2·radius down");
        // The control: no hit leaves the source's height.
        let missed = flock_creatures(&flying, |_| true, 9, |_, _| None);
        assert!(missed.iter().all(|b| b.position[2] == 10.0));
    }
}
