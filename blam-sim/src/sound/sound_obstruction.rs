//! Ares `sound/game_sound_transmission`: how much of a source's direct and
//! room paths the level blocks between it and the listener — structure ray
//! obstruction, portal exclusion and door occlusion — per title
//! (acoustic-dsp.md §1; h3-native-collision.md; later-collision.md;
//! reach-dispatch.md; h3-moving.md; h3-zone-doors.md; h3-audibility.md).
//!
//! Three inputs stay separate until the output path (acoustic-dsp.md
//! "Implementation decision"): a line-of-sight test that simply turns a
//! voice down reproduces none of these games.
//!
//! | Input | What | Native |
//! |---|---|---|
//! | Ray obstruction | `0` clear; a forward hit alone `1 − f`; forward and reverse hits `clamp(1 − r − f, 0, 1)` (the share of the segment inside the wall) | H3 `halo3.dll` `0x18017D140` → `0x1801FD748` (mask `0x801`); ODST `atlas_tag_test` `0x1405773C0`; Reach `reach_tag_test` `0x14027A7F0`; Ares `game_sound_transmission.cpp` `compute_structure_obstruction` |
//! | Exclusion | the source's disc distance `d` to the listener's nearest portal, `1 − 1/(1 + d/r)`; no portal: 1 | H3 `0x18015C88C` (nearest portal), `0x1801BE55C` (disc); ODST `0x140638DC0`; Reach `0x14012B180`; Ares `compute_sound_portal_propagation` |
//! | Door occlusion | the maximum live door value over the doors between the listener's room and the source's | H3 `0x18017CDE4`, `0x18024A434`, `0x1800A35F8`; ODST `0x1405779E0` (Sapien `0x140423AA0` → `0x140697BA0`), Reach `0x14027AF50` (detour gate) |
//!
//! **Per title.**
//!
//! - **Halo 3, ODST** (one engine): the ray runs listener → source with the
//!   structure and front-facing bits only (`0x801`: no instanced geometry,
//!   no objects — a moving door panel never enters it, h3-native-collision.md:
//!   adding the panels changed 1,168 of 1,936 controls). The reverse ray runs
//!   only after a forward hit. In Halo 3 nothing runs when the two are in
//!   the same location (cluster); ODST has no such early-out and casts the
//!   rays anyway. A large source (`use huge transmission`,
//!   [`ObstructionQuery::huge_transmission`]) casts the forward ray only
//!   and takes `1 − direct/max(direct + path, 0.001)`, +0.5 on a hit, less
//!   a 0.1 dead band ([`large_source_formula`]); an unspatialized source
//!   with a valid cluster ignores its position
//!   ([`ObstructionQuery::ignore_position`]).
//! - **Reach**: the same query on a segment shortened at the source end by
//!   the source's radius; a listener within the radius skips the rays
//!   (later-collision.md: radius 0 / 0.25 / 0.5 / 1 / 2.1 at distance 2 gave
//!   `0.021761 / 0.024868 / 0.029015 / 0 / 0`). Two switches pick the rest
//!   ([`ObstructionPolicy`]): byte `0x144050D03` selects the wider mask
//!   `0x218100006829` (structure, the BSPs' registered instances —
//!   [`InstanceIndex`] — and scenery, machine and giant objects; source
//!   `0x14027A97E`), byte `0x144050D04` the targeted reverse (`0x14027AA89`:
//!   the reverse query goes back through the first hit's own placement or
//!   object, then a reverse `0x801` structure ray, and the farther exit
//!   wins; reach-dispatch.md, reach-instances.md). The two bytes are the
//!   boolean console globals `sound_enable_expensive_obstruction` and
//!   `sound_enable_new_obstruction_collision` (`reach_tag_test` globals
//!   table `0x1420147B0`, `0x1420147C8`; zero-initialized, read only by
//!   `0x14027A7F0`), so the default here is both clear — `0x801` with the
//!   ordinary reverse — and a host may set them like the console does
//!   ([`ObstructionWorld::set_policy`]). The first hit's kind and identity
//!   (structure BSP; instance BSP and placement; object) are kept
//!   ([`ObstructionResult::first_hit`]), and the object query never feeds
//!   room routing: rooms, portals and doors locate on the structure alone.
//! - **Halo 4, H2AMP**: the portal exclusion and door paths (H4 `0x14015CE80`,
//!   H2AMP `0x140158490` measured the disc distance); their ray runs through
//!   Havok, whose layer and mask were not read, so no ray obstruction.
//! - **Halo 2**: Halo 3's ray arithmetic, every update, no rooms; a
//!   `use huge transmission` source takes the BSP's cluster distances
//!   instead ([`ObstructionWorld::h2_cluster_path_obstruction`]).
//! - **Halo CE**: its own model, from the BSP's sound PAS bytes, the
//!   cluster PVS and one camera → source ray that also meets water and the
//!   level's scenery and machines where they stand now.
//!
//! Which title does what is in [`SoundRules`]: `classic_obstruction`,
//! `ray_obstruction`, `objects_block`, `room_propagation` and
//! `shortens_by_source_radius`.
//!
//! **The classic engines.**
//!
//! - **Halo 2** (`halo2_tag_test`): `0x4337F0` builds an entry per bound
//!   spatial source and `0x431790` → `0x4F0640` / `0x4EFE80` run every
//!   manager update with no budget: a structure-only ray listener → source
//!   on the collision BSP (`0x600830`); a forward miss is 0, a forward hit
//!   with a reverse hit `clamp(1 − r − f, 0, 1)`, a reverse miss `1 − f` —
//!   Halo 3's arithmetic. There is no same-cluster skip. A class flagged
//!   `use huge transmission` (`0x40`) or a definition flagged `0x20` takes
//!   the cluster path `1 − d/max(d + path, 0.001)` instead
//!   ([`ObstructionWorld::h2_cluster_path_obstruction`], with the BSP's
//!   cluster distances [`H2ClusterDistances`]: `audibility[0]`, else the
//!   legacy `sound PAS data`); the caller holds the flags and picks the
//!   path. Its per-cluster occlusion terms (entry +52/+56) were not traced:
//!   no exclusion.
//! - **Halo CE** (`haloce_mcc_tag_test` `0x879930`, called for the nearest
//!   listener by `0x886950` every update, Sapien `0x40C310`; acoustics.md
//!   "CE audibility", acoustic-dsp.md §1 CE row). Occlusion 0.6 and
//!   obstruction 1 by default. With both clusters valid: the BSP's `sound
//!   PAS data` byte for the pair (`0x891490`, Sapien `0x56C890`: a packed
//!   triangle, index `j + i·(N − 1) − i(i + 1)/2 − 1` for `i < j`, 0 on the
//!   diagonal) gives `pas = (byte & 127)·256/127`; below 256, a source
//!   cluster in the listener cluster's PVS (`structure_bsp_get_cluster_pvs`
//!   `0x8915D0`, the BSP's `cluster data`) sets occlusion 0.45 and casts one
//!   ray camera → source (`collision_test_vector` `0x81EE60`, Sapien
//!   `0x543C90`, flags `0xC0E1`); a miss clears both; whenever occlusion is
//!   still non-zero, obstruction becomes `clamp(1.4·(1 − d/(pas + d)), 0,
//!   1)` with `d` the listener distance (a NaN, `d = pas = 0`, gives 0). An
//!   obstruction of exactly 1 refuses the sound ([`classic_refuses`]). The
//!   flags `0xC0E1`: `0x1` front faces only (the BSP bits, `& 0x1F`, as
//!   [`CollisionTestFlags`]), `0x20` structure, `0x40` media (the water
//!   plane of the last cluster the ray entered, `0x81EE60` after the
//!   structure walk), `0x80` objects, and object types `1 << (type + 8)`
//!   (`0x81FCE0`, Sapien `0x5438F0`): `0x4000` scenery (6), `0x8000`
//!   machine (7). The objects are tested at their nodes as they stand now,
//!   so a closed door muffles and the same door standing open does not
//!   ([`ObstructionWorld::set_object_colliders`]). Not modeled: the
//!   `game_time > 1` guard (the preview is always past it).
//!
//! **Rooms.** Exclusion and door occlusion apply between different rooms
//! only. A room is the active zone set's saved audibility room
//! (`zone set audibility[audibility index]`: `bsp cluster to room bounds` →
//! `bsp cluster to room indices`, acoustic-dsp.md "Resolve the zone") when
//! that row passes the staleness checks of h3-zone-doors.md (each active
//! BSP's span has its current cluster count; every portal's two rooms are
//! at distance code 0). Otherwise (no row, a stale row, Sapien's generator
//! not run here) a room is a cluster, with seam-connected clusters merged
//! (the generator's seam pass, `0x140617E90`), and no door is bound. Same
//! BSP **and** same `acoustics sound cluster index` zeroes exclusion but
//! keeps door occlusion (acoustic-dsp.md, 408 controls).
//!
//! **Doors** (Halo 3 on). A door contributes only through a game-portal
//! binding with room sides ([`DoorOccluder`]); a portal flagged `door` is
//! not a binding (outskirts `ab`/`bc` masks `[124,0]`, `[4087,0]` with no
//! mapping gave zero). The bindings come from the audibility row: door `d`
//! is game portal `d − first` of the BSP whose `game portal to door occluder
//! mapping` span holds it (the last such span; H3 `0x18017CDE4`, Reach
//! `0x1403428D0`), its sides rows `2d`, `2d + 1` of `encoded door pas`, its
//! candidate listener rooms the rooms whose `room door portal encoded pas`
//! row has bit `d`. A door's live value is per (BSP, game portal) slot; a
//! machine writes its slots from its position ([`DoorDevice`],
//! [`ObstructionWorld::set_machine_position`]; h3-zone-doors.md "Moving
//! door"); a host may also write a slot directly
//! ([`ObstructionWorld::set_door_occlusion`]). Halo CE has no door
//! occluders: its doors are machines in the obstruction ray.
//!
//! **What the caller gets** ([`ObstructionWorld::obstruct`]): the two loss
//! controls of acoustic-dsp.md §2 before the class transmission curve and
//! baselines — `direct = 1 − (1 − o)(1 − obstruction)`, `room = 1 − (1 −
//! o)(1 − exclusion)` with `o` the door occlusion, each `0..=1` (0: nothing
//! blocked, 1: all of that path filtered). [`ObstructionDetail`] keeps the
//! three inputs apart; [`class_loss`] applies a class's transmission
//! multiplier and baseline.
//!
//! **No budget.** As the games do (Ares
//! `game_sound_calculate_obstruction_internal` runs
//! `compute_structure_obstruction` for every source of the listener, each
//! call; `game_sound_find_closest_portal` walks every portal of the
//! listener's cluster), each call casts the title's rays (forward, the
//! reverse after a forward hit; Reach's targeted reverse adds its own) and
//! scans every candidate portal. Results are memoized on their exact inputs
//! (listener and source positions and radius to the bit, collision policy,
//! ignored object, object pose and instance membership: reach-dispatch.md
//! "Preview decision"; reach-registration.md: a membership change of
//! constant index size still changes the mix), so a cached result is the
//! one the computation would give; a door, pose or membership change clears
//! the memo, which also starts over past [`MAXIMUM_CACHED_PAIRS`] entries
//! (a memory bound only: it changes no result).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::sync::{Arc, Mutex, Weak};

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::real_math::{BoundingSphere, length, minus};
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags_definitions::runtime::TagReference;

use crate::objects::object_placement::{LevelObject, LevelObjects, ObjectIndex, ObjectKinds, ObjectOrigin, ObjectType};
use crate::objects::objects::structure_contact_cluster;
use crate::physics::bsp3d::{self, KdSupernode, SuperNodeChild, plane3d_distance};
use crate::physics::collision_bsp::{Bsp3dNodes, CollisionBspModel, CollisionTestFlags};
use crate::physics::collision_instanced_geometry::{InstanceCollision, InstancedGeometry, segment_reaches_sphere, to_local};
use crate::physics::collisions::{BspCollision, NO_CLUSTER, ObjectColliders, ObjectHit};
use crate::scenario::level_media::LevelMedia;
use crate::scenario::scenario::Placement;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_pvs::ZoneSetPvs;
use crate::scenario::scenario_zone_sets::BspSelection;
use crate::scenario::scenario_zone_state::Level;
use crate::sound::object_sounds::ObjectSounds;
use crate::sound::sound_audibility::pair_index;
use crate::sound::sound_environment_definitions::SoundPortal;
use crate::sound::sound_rules::SoundRules;
use crate::sound::structure_sound::{ReachInstanceMembership, ScenarioAcoustics, StructureSound};
use crate::structures::cluster_partitions::{ObjectLocationRetry, object_stored_location};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_seams::SeamMap;
use crate::structures::structures::{StructureBspModel, StructureClusterInfo};
use crate::tag_files::Tags;
use crate::visibility::visibility_collection::{ClusterPvs, Portal, PortalGraph};

#[path = "sound_doors_halo2.rs"]
mod h2_doors;
use h2_doors::{H2DoorLocations, H2DoorMachine};

/// How many exact (listener, source) queries the memo keeps before it
/// starts over (a memory bound; no result depends on it).
pub const MAXIMUM_CACHED_PAIRS: usize = 4096;

/// Below this a source radius or a portal radius is degenerate.
const DEGENERATE_LENGTH: f32 = 1.0e-6;

/// The three inputs, kept apart (acoustic-dsp.md "Implementation
/// decision"). Each is `0..=1`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ObstructionDetail {
    /// The structure ray's share of the segment inside geometry.
    pub obstruction: f32,
    /// The source's portal exclusion from the listener's room.
    pub exclusion: f32,
    /// The door occlusion between the listener's room and the source's.
    pub door_occlusion: f32,
}

impl ObstructionDetail {
    /// The direct and room loss controls before the class curve:
    /// `combined(x) = 1 − (1 − o)(1 − x)` for `x` the obstruction (direct)
    /// and the exclusion (room), `o` the door occlusion (acoustic-dsp.md §2
    /// with no additional occlusion `a`; Reach omits `a`).
    pub fn losses(&self) -> (f32, f32) {
        let o = unit(self.door_occlusion);
        let combined = |x: f32| unit(1.0 - (1.0 - o) * (1.0 - unit(x)));
        (combined(self.obstruction), combined(self.exclusion))
    }
}

/// Reach's two obstruction switches (`reach_tag_test` `0x14027A7F0`; see
/// the module docs). Both clear by default: the console globals are
/// zero-initialized. Other titles ignore the policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ObstructionPolicy {
    /// `sound_enable_expensive_obstruction` (byte `0x144050D03`): the rays
    /// use `0x218100006829` — structure, registered instances and scenery,
    /// machine and giant objects (bit `type + 1` of the upper word `0x2181`:
    /// types 6, 7, 12; reach-dispatch.md step 1) — instead of `0x801`.
    pub wide_mask: bool,
    /// `sound_enable_new_obstruction_collision` (byte `0x144050D04`): the
    /// targeted reverse (`0x14027AA89` → `0x14041C720`, then the reverse
    /// `0x801` ray at `0x14027AAB4`) instead of casting the same mask from
    /// the source end (`0x14027AA54`).
    pub targeted_reverse: bool,
}

/// What one obstruction query passes beyond its two points.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ObstructionQuery {
    /// The source's radius, world units (Reach shortens the ray by it).
    pub source_radius: f32,
    /// The source's ignored object, which the object query passes through
    /// (reach-dispatch.md: ignoring the panel restores the structure-only
    /// result even with the wide mask). Halo CE's ray does not take it (not
    /// traced).
    pub ignore_object: Option<ObjectIndex>,
    /// The large-source ("huge transmission") branch (entry `+0x4D` in
    /// H3 `0x1800AD3A8` / ODST `0x14033D9C0`; Halo 2 entry `+71`,
    /// `0x4337F0`): the runtime source flag `0x2000`
    /// (`use_huge_object_transmission`, a sky-attached loop in Ares), the
    /// class external flag `use huge transmission` or the definition flag
    /// `use huge sound transmission` ([`huge_transmission`]). Halo 2, Halo 3
    /// and ODST read it; the other titles ignore it.
    pub huge_transmission: bool,
    /// An unspatialized source with a valid cluster (source flag `0x1000`,
    /// `unspatialized_cluster_valid`, and its BSP active): the entry writes
    /// `0x01010001` at H3/ODST `+0x4A` (Halo 2: `+68`), so it ignores its
    /// position and objects and is large. Its cluster is
    /// [`Self::source_cluster`], not the point's. Halo 2, Halo 3 and ODST
    /// read it.
    pub ignore_position: bool,
    /// The source's own location, where its producer gives one: the root
    /// object's for an object's sound, the listener side of a door, the
    /// listener's for a background detail. It decides the clusters and the
    /// rooms while the ray still ends at the sound's point. `None` finds the
    /// cluster at the point, or is an invalid cluster when
    /// [`Self::ignore_position`] is set.
    pub source_cluster: Option<ClusterReference>,
    /// The observer's location, which keeps the last valid cluster when the
    /// camera leaves the map
    /// ([`crate::sound::sound_environment_definitions::ListenerCluster::observe`]).
    /// The ray and distance still use the current position. `None` finds the
    /// cluster at the listener's point.
    pub listener_cluster: Option<ClusterReference>,
}

/// Whether a source takes the large-source branch ([`ObstructionQuery::huge_transmission`]):
/// the runtime source flag `0x2000` (`sky_attachment`: Ares sets it for a
/// loop attached to a sky object, `game_sound.cpp:3164`; the H3 writer was
/// not traced), the sound class's external flag `use huge transmission`
/// (bit 6, `0x40`, class `+10`) or the definition's flag `use huge sound
/// transmission` (bit 4 in H3/ODST, `0x10`; Halo 2 bit 5, `0x20`). Both
/// flags are read by option name by their readers
/// ([`crate::sound::sound_classes::SoundClass::use_huge_transmission`],
/// [`crate::sound::sound_definitions::SoundFlags::use_huge_transmission`]).
pub fn huge_transmission(sky_attachment: bool, class_flag: bool, definition_flag: bool) -> bool {
    sky_attachment || class_flag || definition_flag
}

/// What a sound ray met first (Reach's hit kinds, reach-dispatch.md and
/// reach-instances.md).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ObstructionHitKind {
    /// The structure of BSP `bsp`.
    Structure { bsp: BspIndex },
    /// Kind 3: an instanced geometry placement (`0x14041D780`: placement at
    /// hit `+60`, BSP at `+76`).
    Instance { bsp: BspIndex, placement: u16 },
    /// Kind 4: a placed object (`0x14041E330`). The object's collision node
    /// is not reported by [`ObjectColliders`].
    Object { object: ObjectIndex },
}

/// A ray's first hit: where along the segment (`0..=1`, listener → source)
/// and what.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObstructionHit {
    pub t: f32,
    pub kind: ObstructionHitKind,
}

/// One query's answer: the three inputs and the forward ray's first hit,
/// kept with its identity (reach-dispatch.md: "preserve the first hit's
/// kind and object identity, not just its distance").
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ObstructionResult {
    pub detail: ObstructionDetail,
    /// The forward ray's first hit; `None` when no ray ran or it missed.
    pub first_hit: Option<ObstructionHit>,
}

/// Where a BSP's instance registration came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InstanceIndexSource {
    /// Nothing registered (no instances read).
    #[default]
    None,
    /// The tag's `instance kd hierarchy` nodes' `collidable headers`.
    KdHierarchy,
    /// Built from the clusters' render-mesh `instance buckets` because the
    /// hierarchy is empty (reach-registration.md; `reach_tag_test`
    /// `0x140141E80`).
    ClusterMeshBuckets,
}

/// A key of Reach's instance index hash: `(cluster, supernode, internal
/// node)`, the arguments of `t_collision_hierarchy_static_hash_table::
/// find_entry` (`reach_tag_test` `0x140142700`; hash `(558187892·cluster +
/// 1650351654·supernode + 1281434934·internal) mod slots`, linear probing).
/// The internal node is a supernode heap position: 0–14 its splits, 15–30
/// its sixteen children.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct InstanceIndexKey {
    /// The cluster, in the BSP that owns the index.
    pub cluster: u16,
    pub super_node: u32,
    pub internal_node: u8,
}

/// One registered placement in an index node: the native 12-byte header
/// `0x140140960` writes (flags, placement, `1 << placement % 32`, owning
/// BSP, `1 << BSP`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstanceIndexEntry {
    pub placement: u16,
    /// The BSP that owns the placement: a seam registration puts a
    /// placement of one BSP into a neighboring BSP's index.
    pub bsp: BspIndex,
    /// [`InstanceIndexEntry::NO_COLLISION`] and the other rejection bits.
    pub flags: u16,
}

impl InstanceIndexEntry {
    /// The placement is `render only`, or its definition has no collision
    /// surfaces (definition `+80` is zero).
    pub const NO_COLLISION: u16 = 1;
    /// Instance flag `does not block aoe damage` (flags bit 2).
    pub const DOES_NOT_BLOCK_AOE: u16 = 2;
    /// `pathfinding policy` is `none` (instance `+124` == 2).
    pub const NO_PATHFINDING: u16 = 4;
}

/// One node of a built index (the native 32-byte node: the render-only
/// header list, the collidable header list, two child links, the parent
/// link and the cluster; `0x140140B60`, `0x140140960`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct InstanceIndexNode {
    pub key: InstanceIndexKey,
    /// The node one level up the supernode heap (or, for a supernode's
    /// internal node 0, its `super node parent mappings` row's node).
    pub parent: Option<usize>,
    /// Below / above children (`child_indices[child_above]`).
    pub children: [Option<usize>; 2],
    /// Placements flagged `render only` (node `+0`); the sound query does not
    /// walk them.
    pub render_only: Vec<InstanceIndexEntry>,
    /// Every other placement (node `+12`), the list the sound query walks
    /// (`0x14045CE50`).
    pub collidable: Vec<InstanceIndexEntry>,
}

/// Which instanced geometry placements of a BSP the wide sound ray can
/// meet: the runtime instance index (Reach `collision_kd_hierarchy_static`).
///
/// A built index ([`build_reach_instance_indices`]) is the game's: nodes
/// keyed by `(cluster, supernode, internal node)` ([`InstanceIndexKey`]),
/// linked to their ancestors, with per-supernode in-use masks, and the ray
/// takes candidates only from the keys its segment reaches
/// ([`InstanceIndex::segment_candidates`], `0x14045B8A0` → `0x14045CE50` →
/// `0x140142700`). The saved hierarchy ([`InstanceIndex::from_kd_nodes`])
/// and the flat per-cluster form ([`InstanceIndex::from_cluster_buckets`])
/// have no keys; the ray then tests every registered placement whose
/// sphere the segment reaches, the second candidate policy of
/// reach-instances.md, which gave the same results as the saved cluster
/// lists in all its cases.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct InstanceIndex {
    pub source: InstanceIndexSource,
    /// Per cluster, its registered collidable placements of this BSP,
    /// ascending.
    pub clusters: Vec<Vec<u16>>,
    /// Every registered placement of this BSP, ascending (for a built
    /// index: those on a collidable list without
    /// [`InstanceIndexEntry::NO_COLLISION`]).
    pub members: Vec<u16>,
    /// Index nodes (built: every linked node, ancestors included; else
    /// clusters or KD nodes holding placements).
    pub nodes: usize,
    /// Hash slots: [`kd_hash_slot_count`] of the nodes for a built index;
    /// the stored `hash data` count for a saved one.
    pub hash_slots: usize,
    /// A built index's nodes; empty otherwise.
    pub tree: Vec<InstanceIndexNode>,
    /// A built index's hash: key → [`Self::tree`] index.
    pub keys: BTreeMap<InstanceIndexKey, usize>,
    /// Per supernode, bit `n` set when some cluster has a node at internal
    /// node `n` (the masks `0x140141E80` emits at hierarchy `+52`, which the
    /// query reads before hashing).
    pub in_use: Vec<u32>,
}

/// The hash slots Reach allocates for `nodes` index nodes:
/// `clamp(nodes + ⌊nodes/4⌋, 1, 32767)` (`reach_tag_test` `0x140141E80`,
/// reach-registration.md step 3: 18 nodes → 22 slots).
pub fn kd_hash_slot_count(nodes: usize) -> usize {
    nodes.saturating_add(nodes / 4).clamp(1, 32767)
}

impl InstanceIndex {
    /// A flat index from per-cluster placement lists: for each cluster, the
    /// placements listed, keeping those `collidable` says have collision.
    /// It has no keys, so the ray tests every member. The level reader
    /// builds the game's keyed index instead
    /// ([`build_reach_instance_indices`]); this form serves hosts and
    /// controlled cases that give membership directly.
    pub fn from_cluster_buckets(cluster_placements: &[Vec<u16>], collidable: impl Fn(u16) -> bool) -> Self {
        let clusters: Vec<Vec<u16>> = cluster_placements
            .iter()
            .map(|list| {
                let mut v: Vec<u16> = list.iter().copied().filter(|&p| collidable(p)).collect();
                v.sort_unstable();
                v.dedup();
                v
            })
            .collect();
        let nodes = clusters.iter().filter(|c| !c.is_empty()).count();
        Self::assemble(InstanceIndexSource::ClusterMeshBuckets, clusters, nodes, kd_hash_slot_count(nodes))
    }

    /// The tag's saved hierarchy: per node, its `cluster index` (negative:
    /// none) and its `collidable headers`' `instance index`es.
    pub fn from_kd_nodes(nodes: &[(i32, Vec<u16>)], hash_slots: usize) -> Self {
        let count = nodes.iter().filter_map(|(c, _)| usize::try_from(*c).ok()).map(|c| c + 1).max().unwrap_or(0);
        let mut clusters = vec![Vec::new(); count];
        let mut extra = Vec::new();
        for (cluster, placements) in nodes {
            match usize::try_from(*cluster).ok().and_then(|c| clusters.get_mut(c)) {
                Some(list) => list.extend_from_slice(placements),
                None => extra.extend_from_slice(placements),
            }
        }
        for list in &mut clusters {
            list.sort_unstable();
            list.dedup();
        }
        let mut index = Self::assemble(InstanceIndexSource::KdHierarchy, clusters, nodes.iter().filter(|(_, p)| !p.is_empty()).count(), hash_slots);
        if !extra.is_empty() {
            index.members.extend(extra);
            index.members.sort_unstable();
            index.members.dedup();
        }
        index
    }

    fn assemble(source: InstanceIndexSource, clusters: Vec<Vec<u16>>, nodes: usize, hash_slots: usize) -> Self {
        let mut members: Vec<u16> = clusters.iter().flatten().copied().collect();
        members.sort_unstable();
        members.dedup();
        InstanceIndex { source, clusters, members, nodes, hash_slots, ..InstanceIndex::default() }
    }

    /// Whether `placement` is registered.
    pub fn contains(&self, placement: u16) -> bool {
        self.members.binary_search(&placement).is_ok()
    }

    /// Whether this is a built, keyed index (the ray looks candidates up
    /// by key rather than testing every member).
    pub fn is_keyed(&self) -> bool {
        !self.keys.is_empty()
    }

    /// The node at `key`, if the index has one.
    pub fn node(&self, key: InstanceIndexKey) -> Option<&InstanceIndexNode> {
        self.keys.get(&key).and_then(|&i| self.tree.get(i))
    }

    /// The placements (with their owning BSPs) the segment `p + t·v`, `t`
    /// in `[0, t1]`, can meet through this keyed index, each once, in the
    /// order the walk reaches them.
    ///
    /// The ray walks `structure`'s kd supernodes as the collision walk does
    /// (`0x1404B4D00`), keeping the heap positions from the root to where
    /// it is; at each leaf it reaches, in cluster `c` (`leaf_clusters`),
    /// every position `(supernode, n)` on that path whose in-use bit is set
    /// is looked up as `(c, supernode, n)` and the node's collidable list
    /// taken (`0x14045B8A0` walks the recorded path from the leaf up,
    /// once per cluster; `0x14045CE50` hashes through `0x140142700`, walks
    /// the node and its ancestors and skips placements already tested,
    /// `0x14045FAA0`). A position whose child is a bsp3d node continues
    /// through the bsp3d nodes to find the leaves. Nothing for an index
    /// without keys or a structure without supernodes.
    pub fn segment_candidates(&self, structure: &CollisionBspModel, leaf_clusters: &[u16], p: [f32; 3], v: [f32; 3], t1: f32) -> Vec<(BspIndex, u16)> {
        let Some(supernodes) = structure.super_nodes() else {
            return Vec::new();
        };
        if !self.is_keyed() || !finite(p) || !finite(v) || !t1.is_finite() {
            return Vec::new();
        }
        let mut walk = SegmentWalk {
            index: self,
            structure,
            supernodes,
            large: matches!(structure.nodes, Bsp3dNodes::Large(_)),
            leaf_clusters,
            p,
            v,
            path: Vec::new(),
            looked_up: HashSet::new(),
            seen: HashSet::new(),
            out: Vec::new(),
        };
        walk.super_walk(0, 0, 0, 0.0, t1.clamp(0.0, 1.0), 0);
        walk.out
    }
}

/// The deepest the candidate and registration walks recurse before a tree
/// is taken to be malformed (a guard, not a game limit).
const MAXIMUM_INDEX_WALK_DEPTH: usize = 512;

/// [`InstanceIndex::segment_candidates`]' walk state.
struct SegmentWalk<'a> {
    index: &'a InstanceIndex,
    structure: &'a CollisionBspModel,
    supernodes: &'a [KdSupernode],
    large: bool,
    leaf_clusters: &'a [u16],
    p: [f32; 3],
    v: [f32; 3],
    /// Heap positions from the root to where the walk is.
    path: Vec<(u32, u8)>,
    /// Keys already looked up (the game marks each recorded position once
    /// per cluster).
    looked_up: HashSet<InstanceIndexKey>,
    seen: HashSet<(BspIndex, u16)>,
    out: Vec<(BspIndex, u16)>,
}

impl SegmentWalk<'_> {
    /// The supernode walk over `[t0, t1]` from supernode `sn`'s position
    /// `n` at heap level `level`: both ends on one side of a split take
    /// that child; else the near child up to the crossing, then the far
    /// child from it (`0x1404B4D00`: `n = 2n + 1 + side`, the near child
    /// the left when `v[axis] > 0`, `t_s = −(p[axis] − split) / v[axis]`).
    fn super_walk(&mut self, mut sn: usize, mut n: usize, mut level: usize, mut t0: f32, t1: f32, depth: usize) {
        if depth > MAXIMUM_INDEX_WALK_DEPTH {
            return;
        }
        let supernodes = self.supernodes;
        let mark = self.path.len();
        let mut hops = 0usize;
        while let Some(s) = supernodes.get(sn) {
            let (Ok(key_sn), Ok(key_n)) = (u32::try_from(sn), u8::try_from(n)) else { break };
            self.path.push((key_sn, key_n));
            if level < 4 {
                let Some(&split) = s.planes.get(n) else { break };
                let axis = s.axis(n);
                let d = self.p[axis] - split;
                let dv = self.v[axis];
                let right0 = d + dv * t0 >= 0.0;
                if right0 == (d + dv * t1 >= 0.0) {
                    n = 2 * n + 1 + usize::from(right0);
                    level += 1;
                    continue;
                }
                let ts = -d / dv;
                let near = usize::from(dv <= 0.0);
                self.super_walk(sn, 2 * n + 1 + near, level + 1, t0, ts, depth + 1);
                n = 2 * n + 1 + (near ^ 1);
                level += 1;
                t0 = ts;
                continue;
            }
            match bsp3d::super_node_child(s.child(n - 15), self.large) {
                SuperNodeChild::SuperNode(0) | SuperNodeChild::Outside => break,
                SuperNodeChild::SuperNode(next) => {
                    hops += 1;
                    if hops > supernodes.len() {
                        break;
                    }
                    sn = next;
                    n = 0;
                    level = 0;
                }
                SuperNodeChild::Leaf(leaf) => {
                    self.reach_leaf(leaf);
                    break;
                }
                SuperNodeChild::Node(node) => {
                    self.node_walk(node, t0, t1, depth + 1);
                    break;
                }
            }
        }
        self.path.truncate(mark);
    }

    /// The bsp3d walk over `[t0, t1]` from `node`, as the collision walk
    /// splits it, to every leaf the segment reaches.
    fn node_walk(&mut self, mut node: i32, mut t0: f32, t1: f32, depth: usize) {
        if depth > MAXIMUM_INDEX_WALK_DEPTH {
            return;
        }
        let mut steps = 0usize;
        while node >= 0 {
            steps += 1;
            if steps > bsp3d::MAXIMUM_BSP3D_WALK {
                return;
            }
            let structure = self.structure;
            let Some((plane_index, back, front)) = structure.nodes.node(node as usize) else { return };
            let Some(plane) = structure.planes.get(plane_index as usize) else { return };
            let d = plane3d_distance(plane, self.p);
            let dn = plane.i * self.v[0] + plane.j * self.v[1] + plane.k * self.v[2];
            let front0 = d + dn * t0 >= 0.0;
            if front0 == (d + dn * t1 >= 0.0) {
                node = if front0 { front } else { back };
                continue;
            }
            let ts = -d / dn;
            self.node_walk(if dn <= 0.0 { front } else { back }, t0, ts, depth + 1);
            node = if dn > 0.0 { front } else { back };
            t0 = ts;
        }
        if node != bsp3d::NONE {
            self.reach_leaf(node as u32 & 0x7FFF_FFFF);
        }
    }

    /// A leaf the segment reaches: its cluster's nodes along the path.
    fn reach_leaf(&mut self, leaf: u32) {
        let Some(&cluster) = self.leaf_clusters.get(leaf as usize) else { return };
        if cluster == NO_CLUSTER {
            return;
        }
        let index = self.index;
        for &(super_node, internal_node) in self.path.iter().rev() {
            let in_use = index.in_use.get(super_node as usize).copied().unwrap_or(0);
            if internal_node >= 32 || in_use & (1u32 << internal_node) == 0 {
                continue;
            }
            let key = InstanceIndexKey { cluster, super_node, internal_node };
            if !self.looked_up.insert(key) {
                continue;
            }
            let Some(node) = index.node(key) else { continue };
            for e in &node.collidable {
                if self.seen.insert((e.bsp, e.placement)) {
                    self.out.push((e.bsp, e.placement));
                }
            }
        }
    }
}

/// One `super node parent mappings` row (20 bytes; `0x140140B60` reads the
/// parent at `+0`, `+2` and flag bit 0 at `+3`; `0x140140DE0` the traversal
/// mask at `+4` and first index at `+8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SuperNodeParent {
    /// `parent_super_node_index` (negative: none).
    pub parent_super_node: i16,
    /// `parent_internal_node_index` (negative: none).
    pub parent_internal_node: i8,
    /// Flag `above`: the supernode is its parent node's above child.
    pub above: bool,
    /// `has_traversal_geometry_mask`: bit `n` set when internal node `n`
    /// has traversal geometry.
    pub traversal_geometry_mask: u32,
    /// `first_traversal_geometry_index`.
    pub first_traversal_geometry: i16,
}

/// One `instanced geometry instances` row as registration reads it (the
/// 160-byte placement).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RegistrationInstance {
    /// `bounds x0..z1` (`+76`): per axis, lower and upper.
    pub bounds: [[f32; 2]; 3],
    /// `world bounding sphere center` / `radius` (`+100`, `+112`).
    pub center: [f32; 3],
    pub radius: f32,
    /// `seam bit vector 0..3` (`+60`): bit `s` set when the placement
    /// touches seam `s`.
    pub seam_bits: [u32; 4],
    /// Flag `render only` (flags bit 1, `+54 & 2`).
    pub render_only: bool,
    /// Flag `does not block aoe damage` (flags bit 2, `+54 & 4`).
    pub does_not_block_aoe: bool,
    /// `pathfinding policy` is `none` (`+124 == 2`).
    pub pathfinding_none: bool,
}

impl RegistrationInstance {
    /// The entry flags `0x140140960` writes. `collides`: the definition has
    /// collision surfaces (definition `+80` non-zero).
    fn entry_flags(&self, collides: bool) -> u16 {
        let mut flags = 0;
        if self.render_only || !collides {
            flags |= InstanceIndexEntry::NO_COLLISION;
        }
        if self.does_not_block_aoe {
            flags |= InstanceIndexEntry::DOES_NOT_BLOCK_AOE;
        }
        if self.pathfinding_none {
            flags |= InstanceIndexEntry::NO_PATHFINDING;
        }
        flags
    }
}

/// What registration reads from one BSP's tag beyond the structure and
/// portal models.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct InstanceRegistrationTags {
    /// `super node parent mappings`, per supernode.
    pub parents: Vec<SuperNodeParent>,
    /// `super node recursable_masks`, per supernode: bit `n` set when
    /// registration may descend past internal node `n`.
    pub recursable_masks: Vec<u16>,
    /// `structure_super_node_traversal_geometry_block`: per entry, its
    /// `portal_indices` (into the BSP's cluster portals).
    pub traversal_portals: Vec<Vec<u16>>,
    /// Every placement, in block order (placement index = position).
    pub instances: Vec<RegistrationInstance>,
}

/// One BSP's registration inputs.
#[derive(Debug, Clone, Copy)]
pub struct InstanceRegistrationBsp<'a> {
    pub index: BspIndex,
    /// The structure collision's kd supernodes.
    pub super_nodes: &'a [KdSupernode],
    /// Its clusters: bounds, render-mesh instance buckets, seam indices.
    pub clusters: &'a [StructureClusterInfo],
    /// Its cluster portals, in block order.
    pub portals: &'a [Portal],
    pub tags: &'a InstanceRegistrationTags,
    /// Per placement: its definition has collision surfaces (definition
    /// `+80` non-zero). One past the end has none.
    pub collides: &'a [bool],
}

/// Per axis lower and upper.
type Bounds3 = [[f32; 2]; 3];

/// `0x1400A2C80`: the overlap of `a` and `b` (per axis the larger lower,
/// the smaller upper, ties to `a`'s lower and `b`'s upper), or `None` when
/// some axis is empty.
fn bounds_intersection(a: &Bounds3, b: &Bounds3) -> Option<Bounds3> {
    let mut out = [[0.0; 2]; 3];
    for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
        let lo = if a[0] - b[0] < 0.0 { b[0] } else { a[0] };
        let hi = if a[1] - b[1] < 0.0 { a[1] } else { b[1] };
        *o = [lo, hi];
    }
    if out.iter().any(|[lo, hi]| lo > hi) { None } else { Some(out) }
}

/// SSE `minss a, b` (`b` when either is NaN).
fn minss(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

/// SSE `maxss a, b` (`b` when either is NaN).
fn maxss(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// `0x14012DCA0`: the clusters across seam `seam` from `(bsp, cluster)`,
/// at most 64: the seam's other BSP's cluster of every pairing whose
/// cluster on `bsp`'s side is `cluster`.
fn seam_cluster_references(seams: &SeamMap, bsp: BspIndex, cluster: u16, seam: usize) -> Vec<ClusterReference> {
    let Some(mapping) = seams.seams.get(seam) else {
        return Vec::new();
    };
    let side = usize::from(mapping.bsps[1] == Some(bsp));
    if mapping.bsps[side] != Some(bsp) {
        return Vec::new();
    }
    let Some(other) = mapping.bsps[side ^ 1] else {
        return Vec::new();
    };
    mapping
        .clusters
        .iter()
        .filter(|m| m.clusters[side] == Some(cluster))
        .filter_map(|m| m.clusters[side ^ 1])
        .map(|cluster| ClusterReference { bsp: other, cluster })
        .take(64)
        .collect()
}

/// `0x1403620F0` with `0x14035E630`: whether a sphere touches a cluster
/// portal. Off the plane by the radius or more, or no nearer the centroid
/// than both radii: no. Else the center is projected onto the plane and
/// onto the two axes the normal's largest component leaves (in the order
/// the native table `0x1415873A8` gives for its sign), and it touches
/// unless some edge has it outside by more than `√(r² − d²)`.
pub fn sphere_touches_portal(portal: &Portal, center: [f32; 3], radius: f32) -> bool {
    let plane = &portal.plane;
    let normal = [plane.i, plane.j, plane.k];
    let d = plane3d_distance(plane, center);
    if radius <= d.abs() {
        return false;
    }
    let c = [portal.centroid.x - center[0], portal.centroid.y - center[1], portal.centroid.z - center[2]];
    let reach = radius + portal.radius;
    if reach * reach <= c[1] * c[1] + c[0] * c[0] + c[2] * c[2] {
        return false;
    }
    let (ax, ay, az) = (normal[0].abs(), normal[1].abs(), normal[2].abs());
    let major = if az < ay || az < ax {
        if ay < ax { 0 } else { 1 }
    } else {
        2
    };
    let positive = normal[major] > 0.0;
    let (u, w) = match (major, positive) {
        (0, false) => (2, 1),
        (0, true) => (1, 2),
        (1, false) => (0, 2),
        (1, true) => (2, 0),
        (_, false) => (1, 0),
        (_, true) => (0, 1),
    };
    let q = [center[0] - normal[0] * d, center[1] - normal[1] * d, center[2] - normal[2] * d];
    let point = [q[u], q[w]];
    let r = (radius * radius - d * d).sqrt();
    let vertices: Vec<[f32; 2]> = portal.vertices.iter().take(128).map(|v| [[v.x, v.y, v.z][u], [v.x, v.y, v.z][w]]).collect();
    let count = vertices.len();
    for (i, a) in vertices.iter().enumerate() {
        let Some(b) = vertices.get((i + 1) % count) else { break };
        let ex = b[0] - a[0];
        let ey = b[1] - a[1];
        let length2 = ey * ey + ex * ex;
        if length2 != 0.0 {
            let cross = (point[0] - a[0]) * ey - (point[1] - a[1]) * ex;
            if cross > 0.0 && cross * cross > length2 * (r * r) {
                return false;
            }
        }
    }
    true
}

/// The game's retries of one registration's count pass before the
/// preview stops growing the thresholds (a guard: the size grows 1.4× a
/// retry, so a finite cluster stops long before).
const MAXIMUM_SUBDIVISION_RETRIES: usize = 64;

/// The most clusters one registration reaches through traversal geometry
/// (`0x140140DE0`: "collision kd hierarchy traversal cluster overflow").
const MAXIMUM_TRAVERSAL_CLUSTERS: usize = 512;

/// One BSP's index while it is built.
#[derive(Debug, Default)]
struct IndexBuild {
    tree: Vec<InstanceIndexNode>,
    keys: BTreeMap<InstanceIndexKey, usize>,
}

impl IndexBuild {
    /// `0x140140B60`: the node at `(cluster, sn, n)`, made with its
    /// ancestors when new (internal node `n`'s parent `(n − 1)/2`, above
    /// when `n` is even; internal node 0's the supernode's parent mapping
    /// row), with `child` linked as its below or above child.
    fn node(&mut self, parents: &[SuperNodeParent], cluster: u16, sn: u32, n: u8, child: Option<usize>, above: bool) -> usize {
        let key = InstanceIndexKey { cluster, super_node: sn, internal_node: n };
        if let Some(&i) = self.keys.get(&key) {
            if let (Some(c), Some(node)) = (child, self.tree.get_mut(i)) {
                node.children[usize::from(above)] = Some(c);
            }
            return i;
        }
        let i = self.tree.len();
        let mut node = InstanceIndexNode { key, ..InstanceIndexNode::default() };
        node.children[usize::from(above)] = child;
        self.tree.push(node);
        self.keys.insert(key, i);
        let parent = if n != 0 {
            Some(self.node(parents, cluster, sn, (n - 1) / 2, Some(i), n.is_multiple_of(2)))
        } else if sn != 0 {
            parents.get(sn as usize).and_then(|m| {
                let psn = u32::try_from(m.parent_super_node).ok()?;
                let pn = u8::try_from(m.parent_internal_node).ok()?;
                Some(self.node(parents, cluster, psn, pn, Some(i), m.above))
            })
        } else {
            None
        };
        if let Some(node) = self.tree.get_mut(i) {
            node.parent = parent;
        }
        i
    }
}

/// One registration of a placement into one cluster's tree
/// (`0x140141130`'s context for `0x1401414B0`).
struct Registration<'a, 'b> {
    target: &'b InstanceRegistrationBsp<'a>,
    build: &'b mut IndexBuild,
    /// The clusters this registration covers (the first, then those
    /// traversal geometry adds); `current` is being walked.
    clusters: Vec<u16>,
    current: u16,
    /// The placement bounds clipped to the first cluster's bounds.
    bounds: Bounds3,
    /// Through a seam: traversal geometry may add clusters.
    through_seam: bool,
    instance: RegistrationInstance,
    entry: InstanceIndexEntry,
    /// The subdivision size (0.2, ×1.4 a retry) and ratio (0.333, +0.1).
    size: f32,
    ratio: f32,
    /// Count pass (false) or write pass.
    write: bool,
    count: usize,
}

impl Registration<'_, '_> {
    /// `0x140140960`: count the node, and in the write pass add the
    /// placement to the node's render-only or collidable list unless it is
    /// there (same placement and BSP).
    fn register(&mut self, sn: usize, n: usize) {
        self.count += 1;
        if !self.write {
            return;
        }
        let (Ok(sn), Ok(n)) = (u32::try_from(sn), u8::try_from(n)) else { return };
        let i = self.build.node(&self.target.tags.parents, self.current, sn, n, None, false);
        let Some(node) = self.build.tree.get_mut(i) else { return };
        let list = if self.instance.render_only { &mut node.render_only } else { &mut node.collidable };
        if !list.iter().any(|e| e.placement == self.entry.placement && e.bsp == self.entry.bsp) {
            list.push(self.entry);
        }
    }

    /// `0x140140DE0`: whether internal node `n` of supernode `sn` has
    /// traversal geometry; for each of its portals with the current cluster
    /// on one side whose portal the placement's sphere touches, the other
    /// side's cluster joins the registration (at most 512).
    fn traverse(&mut self, sn: usize, n: usize) -> bool {
        let Some(m) = self.target.tags.parents.get(sn) else { return false };
        if n >= 32 || m.traversal_geometry_mask & (1u32 << n) == 0 {
            return false;
        }
        let below = m.traversal_geometry_mask & ((1u32 << n) - 1);
        let Ok(index) = usize::try_from(i32::from(m.first_traversal_geometry) + below.count_ones() as i32) else { return true };
        let Some(portals) = self.target.tags.traversal_portals.get(index) else { return true };
        for &p in portals {
            let Some(portal) = self.target.portals.get(usize::from(p)) else { continue };
            let other = if portal.front == self.current {
                portal.back
            } else if portal.back == self.current {
                portal.front
            } else {
                continue;
            };
            if !sphere_touches_portal(portal, self.instance.center, self.instance.radius) || self.clusters.contains(&other) {
                continue;
            }
            if self.clusters.len() < MAXIMUM_TRAVERSAL_CLUSTERS {
                self.clusters.push(other);
            }
        }
        true
    }

    /// `0x1401414B0`: walk supernode `sn` from internal node `n` at heap
    /// level `level` with node bounds `node`. A node not recursable at `n`,
    /// not meeting the placement, or small against the thresholds (every
    /// axis `max(size, min(extent, 0.05))·ratio > node extent` or `size >=
    /// node extent`; or every axis `size + min(overlap extent, 0.05) > node
    /// extent`) takes the placement. Below it the walk goes on only to
    /// mark traversal geometry (seam registrations). A split the placement
    /// lies on one side of narrows the node bounds to that side; one it
    /// straddles walks both halves. At level 4 a child that is not a
    /// supernode takes the placement at its position; a supernode child
    /// continues from its root.
    /// `state` is (registered, marked): the native `a7` and `a8`.
    fn walk(&mut self, mut node: Bounds3, mut sn: usize, mut n: usize, mut level: usize, state: (bool, bool), depth: usize) {
        if depth > MAXIMUM_INDEX_WALK_DEPTH {
            return;
        }
        let (mut registered, mut marked) = state;
        let supernodes = self.target.super_nodes;
        let mut hops = 0usize;
        loop {
            let Some(s) = supernodes.get(sn) else { return };
            let recursable = self.target.tags.recursable_masks.get(sn).map_or(0, |&m| u32::from(m)) & 1u32.checked_shl(n as u32).unwrap_or(0);
            if !registered && level < 4 {
                let stop = recursable == 0
                    || match bounds_intersection(&node, &self.bounds) {
                        None => true,
                        Some(overlap) => {
                            let (mut small, mut tight) = (0u32, 0u32);
                            for (axis, ((node, placement), overlap)) in node.iter().zip(&self.bounds).zip(&overlap).enumerate() {
                                let extent = node[1] - node[0];
                                let placement = minss(placement[1] - placement[0], 0.05);
                                let shared = minss(overlap[1] - overlap[0], 0.05);
                                if maxss(self.size, placement) * self.ratio > extent || self.size >= extent {
                                    small |= 1 << axis;
                                }
                                if self.size + shared > extent {
                                    tight |= 1 << axis;
                                }
                            }
                            small == 7 || tight == 7
                        }
                    };
                if stop {
                    self.register(sn, n);
                    registered = true;
                }
            }
            if self.through_seam {
                marked |= self.traverse(sn, n);
            }
            if registered && marked {
                return;
            }
            // The game walks on below a registered node of an own-cluster
            // registration too, but nothing there writes or counts.
            if registered && !self.through_seam {
                return;
            }
            if level < 4 {
                let Some(&split) = s.planes.get(n) else { return };
                let axis = s.axis(n);
                let lower_right = self.bounds[axis][0] - split >= 0.0;
                let upper_right = self.bounds[axis][1] - split >= 0.0;
                if lower_right == upper_right {
                    node[axis][usize::from(!lower_right)] = split;
                    self.walk(node, sn, 2 * n + 1 + usize::from(lower_right), level + 1, (registered, marked), depth + 1);
                } else {
                    let mut below = node;
                    below[axis][1] = split;
                    if below[axis][1] >= below[axis][0] {
                        self.walk(below, sn, 2 * n + 1, level + 1, (registered, marked), depth + 1);
                    }
                    let mut above = node;
                    above[axis][0] = split;
                    if above[axis][1] >= above[axis][0] {
                        self.walk(above, sn, 2 * n + 2, level + 1, (registered, marked), depth + 1);
                    }
                }
                return;
            }
            let child = s.child(n - 15);
            if child as u32 & 0xC000_0000 != 0 {
                if !registered {
                    self.register(sn, n);
                }
                if self.through_seam {
                    self.traverse(sn, n);
                }
                return;
            }
            if child == bsp3d::SUPER_NODE_UNUSED_CHILD || (registered && marked) {
                return;
            }
            hops += 1;
            if hops > supernodes.len() {
                return;
            }
            sn = child as usize;
            n = 0;
            level = 0;
        }
    }
}

/// `0x140141130`: register the placement `entry` names, stored as
/// `instance`, into cluster `cluster` of `target`. Nothing when the target has no
/// supernodes or no traversal geometry entries (BSP `+148`), or the
/// placement's bounds miss the cluster's. For the cluster, and each one
/// traversal geometry adds after it: a count pass at size 0.2, ratio
/// 0.333, repeated with size ×1.4 and ratio +0.1 while it reaches 32
/// nodes, then the write pass. Every walk starts at supernode 0 with the
/// first cluster's bounds as node bounds.
fn register_placement(target: &InstanceRegistrationBsp<'_>, build: &mut IndexBuild, cluster: u16, through_seam: bool, instance: &RegistrationInstance, entry: InstanceIndexEntry) {
    if target.super_nodes.is_empty() || target.tags.traversal_portals.is_empty() {
        return;
    }
    let Some(c) = target.clusters.get(usize::from(cluster)) else { return };
    let cluster_bounds: Bounds3 = [[c.bounds[0].lower, c.bounds[0].upper], [c.bounds[1].lower, c.bounds[1].upper], [c.bounds[2].lower, c.bounds[2].upper]];
    let Some(bounds) = bounds_intersection(&cluster_bounds, &instance.bounds) else { return };
    let mut r = Registration {
        target,
        build,
        clusters: vec![cluster],
        current: cluster,
        bounds,
        through_seam,
        instance: *instance,
        entry,
        size: 0.2,
        ratio: 0.333,
        write: false,
        count: 0,
    };
    let mut i = 0;
    while let Some(&current) = r.clusters.get(i) {
        r.current = current;
        r.size = 0.2;
        r.ratio = 0.333;
        r.write = false;
        r.count = 0;
        r.walk(cluster_bounds, 0, 0, 0, (false, false), 0);
        let mut retries = 0;
        while r.count >= 32 && retries < MAXIMUM_SUBDIVISION_RETRIES {
            r.ratio += 0.1;
            r.size *= 1.4;
            r.count = 0;
            r.walk(cluster_bounds, 0, 0, 0, (false, false), 0);
            retries += 1;
        }
        r.write = true;
        r.walk(cluster_bounds, 0, 0, 0, (false, false), 0);
        i += 1;
    }
}

/// Reach's instance index for BSPs whose `instance kd hierarchy` is empty,
/// built as `reach_tag_test` `0x140141E80` builds it (entered from
/// `0x14008B1E0` / `0x14008B230`; reach-registration.md).
///
/// In BSP order, placement order, cluster order: a cluster whose render
/// mesh's `instance buckets` list the placement registers it
/// (`0x140141130`); then for each of that cluster's `seam
/// indices` set in the placement's `seam bit vector`, every cluster across
/// that seam ([`SeamMap`], `0x14012DCA0`) registers it too, into its own
/// BSP's index with traversal geometry spreading it through the portals
/// its sphere touches. Each index then gets
/// `clamp(n + ⌊n/4⌋, 1, 32767)` hash slots for its `n` linked nodes and its
/// supernodes' in-use masks. A seam neighbor not in `bsps` (one with a
/// saved hierarchy, or inactive) is not written.
///
/// Not reproduced: the final traversal-geometry pass `0x140141A00`, which
/// builds traversal data the sound query does not read.
pub fn build_reach_instance_indices(bsps: &[InstanceRegistrationBsp<'_>], seams: &SeamMap) -> Vec<(BspIndex, InstanceIndex)> {
    let mut builds: Vec<IndexBuild> = bsps.iter().map(|_| IndexBuild::default()).collect();
    for (k, owner) in bsps.iter().enumerate() {
        let lists: Vec<Vec<u16>> = owner
            .clusters
            .iter()
            .map(|c| {
                let mut v: Vec<u16> = c.instance_buckets.iter().flat_map(|b| b.instances.iter().copied()).collect();
                v.sort_unstable();
                v.dedup();
                v
            })
            .collect();
        for (i, instance) in owner.tags.instances.iter().enumerate() {
            let Ok(placement) = u16::try_from(i) else { break };
            let entry = InstanceIndexEntry { placement, bsp: owner.index, flags: instance.entry_flags(owner.collides.get(i).copied().unwrap_or(false)) };
            for (j, list) in lists.iter().enumerate() {
                if list.binary_search(&placement).is_err() {
                    continue;
                }
                let Ok(cluster) = u16::try_from(j) else { break };
                if let Some(build) = builds.get_mut(k) {
                    register_placement(owner, build, cluster, false, instance, entry);
                }
                let seam_indices = owner.clusters.get(j).map_or(&[][..], |c| c.seam_indices.as_slice());
                for &seam in seam_indices {
                    let Ok(seam) = usize::try_from(seam) else { continue };
                    if instance.seam_bits.get(seam >> 5).is_none_or(|w| w & (1u32 << (seam & 31)) == 0) {
                        continue;
                    }
                    for neighbor in seam_cluster_references(seams, owner.index, cluster, seam) {
                        let Some(t) = bsps.iter().position(|b| b.index == neighbor.bsp) else { continue };
                        if let (Some(target), Some(build)) = (bsps.get(t), builds.get_mut(t)) {
                            register_placement(target, build, neighbor.cluster, true, instance, entry);
                        }
                    }
                }
            }
        }
    }
    bsps.iter()
        .zip(builds)
        .map(|(b, build)| {
            let mut in_use = vec![0u32; b.super_nodes.len()];
            let mut clusters = vec![Vec::new(); b.clusters.len()];
            let mut members = Vec::new();
            for node in &build.tree {
                if let Some(mask) = in_use.get_mut(node.key.super_node as usize)
                    && node.key.internal_node < 32
                {
                    *mask |= 1u32 << node.key.internal_node;
                }
                for e in &node.collidable {
                    if e.bsp != b.index || e.flags & InstanceIndexEntry::NO_COLLISION != 0 {
                        continue;
                    }
                    members.push(e.placement);
                    if let Some(list) = clusters.get_mut(usize::from(node.key.cluster)) {
                        list.push(e.placement);
                    }
                }
            }
            for list in &mut clusters {
                list.sort_unstable();
                list.dedup();
            }
            members.sort_unstable();
            members.dedup();
            let nodes = build.tree.len();
            let index = InstanceIndex {
                source: InstanceIndexSource::ClusterMeshBuckets,
                clusters,
                members,
                nodes,
                hash_slots: kd_hash_slot_count(nodes),
                tree: build.tree,
                keys: build.keys,
                in_use,
            };
            (b.index, index)
        })
        .collect()
}

/// Reach's object types in `0x218100006829`'s upper word: scenery (6),
/// machine (7) and giant (12) (reach-dispatch.md step 1).
fn reach_obstruction_object_kinds() -> ObjectKinds {
    ObjectKinds::of(ObjectType::Scenery).union(ObjectKinds::of(ObjectType::Machine)).union(ObjectKinds::of(ObjectType::Giant))
}

/// Which collision a sound ray asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RayMask {
    /// `0x801`: structure, front faces.
    Structure,
    /// `0x218100006829`: structure, instances and objects.
    Wide,
}

/// The ordinary reverse (`0x14027AA54`): with a reverse hit `r`,
/// `clamp(1 − r − f, 0, 1)` (the two hits may be different things, the span
/// may include empty space); without, `1 − f`.
fn ordinary_obstruction(forward: f32, reverse: Option<f32>) -> f32 {
    match reverse {
        Some(back) => {
            let o = 1.0 - back - forward;
            if o > 0.0 { o.min(1.0) } else { 0.0 }
        }
        None => unit(1.0 - forward),
    }
}

/// The targeted reverse (`0x14027AA89`–`0x14027AAB4`): a successful targeted
/// query's exit (already in forward coordinates) and the reverse `0x801`
/// structure exit (forward coordinates), the farther wins, minus the first
/// entry, clamped; a failed targeted query uses the segment end
/// (reach-instances.md: `max(0.503288, 1 − 0.423365) − 0.245525 =
/// 0.331110`).
fn targeted_obstruction(forward: f32, targeted_exit: Option<f32>, structure_exit: Option<f32>) -> f32 {
    let exit = match targeted_exit {
        Some(e) => structure_exit.map_or(e, |s| e.max(s)),
        None => 1.0,
    };
    unit(exit - forward)
}

/// A class's loss for a combined control `combined` (acoustic-dsp.md §2,
/// H3 `0x1800ADDB1–0x1800ADED4`, ODST `0x140332D50` / `0x140332F20`, Reach
/// `0x14027AD4A`): `Q = 0` when the class's transmission multiplier `t` or
/// the control is at most 0.001, else `clamp(combined)^(1/t)`; the loss is
/// `clamp(base + (1 − base)·Q)`. `base` is the class's base obstruction
/// (direct) or base occlusion (room).
pub fn class_loss(combined: f32, transmission_multiplier: f32, base: f32) -> f32 {
    let t = if transmission_multiplier.is_finite() { transmission_multiplier } else { 0.0 };
    let c = if combined.is_finite() { combined } else { 0.0 };
    let q = if t <= 0.001 || c <= 0.001 { 0.0 } else { c.clamp(0.0, 1.0).powf(1.0 / t) };
    let base = unit(base);
    unit(base + (1.0 - base) * q)
}

/// Reach's default obstruction and occlusion slew time, seconds, for a
/// class whose `transmission interpolation time` is ≤ 0 (`reach_tag_test`
/// `0x1400C3F10`; the field's own text: "default is 0.5 seconds").
pub const REACH_TRANSMISSION_INTERPOLATION_S: f32 = 0.5;

/// One Reach update of a voice's smoothed obstruction or occlusion
/// (`reach_tag_test` `0x1400C3F10`, called per playing sound from
/// `0x1400C4B80`): a linear slew toward `target` (the class loss,
/// [`class_loss`]) by at most `dt / interp` per update, `interp` the
/// class's `transmission interpolation time` (≤ 0: 0.5 s). On the sound's
/// first update (`first`) the value snaps to the target. Reach does not
/// clamp the result (its targets are already in `[0, 1]`).
///
/// Not modelled: the folds `0x1400C3F10` applies after the class bases
/// when the equipment, environment-forced and effect low-pass wet mixes
/// are active (globals `+0x334`, `+0x268`, `+0x2E8`; class `+0x64`,
/// `+0x68`, `+0x6C`): no producer in a preview supplies those states.
pub fn reach_transmission_step(state: f32, target: f32, dt: f32, interp: f32, first: bool) -> f32 {
    let target = if target.is_finite() { target } else { 0.0 };
    if first || !state.is_finite() {
        return target;
    }
    let interp = if interp.is_finite() && interp > 0.0 { interp } else { REACH_TRANSMISSION_INTERPOLATION_S };
    let step = if dt.is_finite() && dt > 0.0 { dt / interp } else { 0.0 };
    state + (target - state).clamp(-step, step)
}

/// A door's live value from its quantized 16-bit word: Halo 3 maps the
/// endpoints exactly (`word / 65535`, `0x1800A35F8`); Reach's mapped branch
/// centers each code (`(word + 0.5) / 65536`, `0x1401F1C90`;
/// acoustic-dsp.md "Positive control").
pub fn door_occlusion_from_word(game: GameId, word: u16) -> f32 {
    if centers_door_codes(game) { (f32::from(word) + 0.5) / 65536.0 } else { f32::from(word) / 65535.0 }
}

/// Whether `game`'s 16-bit door word names a cell of the range, read back
/// at its center (Reach on), rather than a point of it, end points included
/// (Halo 3, ODST; no title before them has the word).
fn centers_door_codes(game: GameId) -> bool {
    match game {
        GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => true,
        GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => false,
    }
}

/// A door machine's live occlusion for its device `position` (`0` closed …
/// `1` open) and its tag's `door occlusion bounds` `(lower, upper)`:
/// `upper + (lower − upper)·position`, clamped to `[0, 1]`, quantized into
/// the title's 16-bit door word and read back as the source path reads it
/// ([`door_occlusion_from_word`]). Every machine's own update does this, so
/// a door that moves is heard at once.
///
/// - Halo 3: machine update `0x1803A59F4` → `0x18015C2D8` (Sapien
///   `0x1409B4050` → `0x14061CE30` → `0x140508340`, the bounds at
///   +198h/+19Ch), quantizer `0x1800A3554` (16 bits over `[0, 1]`:
///   `⌊0.5 + v·65535⌋`); with bounds `0..0.6` positions 0, ¼, ½, 1 give
///   words 39321, 29491, 19661, 0 (h3-zone-doors.md "Moving door",
///   verify_h3_door.py).
/// - ODST: the same (Sapien `0x140A69F70`, bounds +1A8h/+1ACh, position
///   +168h → `0x1406A46E0` → `0x140570040`). A deleted door leaves its
///   portals open with occlusion 0 (`0x140A69860`).
/// - Reach: `reach_tag_test` `0x140DDD940` (Sapien `0x1411337C0`, the value
///   at `0x141133BBB`) clamps the value to `[0, 1]` before `0x1401F3D20`
///   posts it (Sapien `0x1405A73B0`, `set_door_occlusion_message`). The
///   word's encoding runs on the sound thread and was not read there: Halo
///   4's stands for it, the inverse of the read-back `(word + 0.5)/65536`
///   (`0x1401F1C90`), within one code either way.
/// - Halo 4: Sapien `0x1412D7100`, posted by `0x1406253A0` and stored as
///   `⌊v·65536⌋`, at most 65535 (`0x140627770`). H2AMP: Sapien
///   `0x1412CC200`, `0x140623290`.
pub fn door_occlusion_from_position(game: GameId, bounds: (f32, f32), position: f32) -> f32 {
    let position = if position.is_finite() { position } else { 0.0 };
    let (lower, upper) = (if bounds.0.is_finite() { bounds.0 } else { 0.0 }, if bounds.1.is_finite() { bounds.1 } else { 0.0 });
    let v = unit(upper + (lower - upper) * position);
    let word = if centers_door_codes(game) { (v * 65536.0).floor() } else { (0.5 + v * 65535.0).floor() };
    door_occlusion_from_word(game, word.min(65535.0) as u16)
}

/// Halo CE's occlusion before the cluster test (`haloce_mcc_tag_test`
/// `0x879930`: `0x3F19999A`).
pub const CE_DEFAULT_OCCLUSION: f32 = 0.6;
/// Halo CE's obstruction before the cluster test (`0x879930`), which
/// refuses the sound if it stands ([`classic_refuses`]).
pub const CE_DEFAULT_OBSTRUCTION: f32 = 1.0;
/// Halo CE's occlusion for a source in the listener's PVS whose ray hits
/// (`0x879930`: the constant `0x3EE66666`, 0.45, not 0.4).
pub const CE_VISIBLE_OCCLUSION: f32 = 0.45;
/// Halo CE's sound PAS distance at and beyond which the cluster test is
/// skipped (`(byte & 127)·256/127 < 256`).
pub const CE_PAS_CUTOFF: f32 = 256.0;

/// Whether Halo CE refuses a source for this result: an obstruction of
/// exactly 1 keeps the listener from being chosen
/// (`haloce_mcc_tag_test` `0x886950`: `a1[15] != 1.0`), so the sound is not
/// heard at all — a gate, not a loss. Always false for other titles.
/// The caller deciding audibility applies it ([`ObstructionWorld::obstruct_detail`]
/// gives the detail).
pub fn classic_refuses(game: GameId, detail: &ObstructionDetail) -> bool {
    game == GameId::HaloCe && detail.obstruction == CE_DEFAULT_OBSTRUCTION
}

/// The large-source formula (H3 `0x18017D140` step 2, research_w9 §1):
/// `direct` the listener → source distance, `path` the room distance,
/// `hit` whether the forward ray hit. `s = 1 − direct / max(direct + path,
/// 0.001) + (hit ? 0.5 : 0)`, then `s < 0.1 → 0` else `s − 0.1`, with no
/// clamp (a hit with a long path gives up to 1.4).
pub fn large_source_formula(direct: f32, path: f32, hit: bool) -> f32 {
    let s = 1.0 - direct / (direct + path).max(0.001) + if hit { 0.5 } else { 0.0 };
    if s.is_nan() || s < 0.1 { 0.0 } else { s - 0.1 }
}

/// One active BSP as the obstruction queries need it. The large parts are
/// the level's own, shared.
#[derive(Debug, Clone)]
pub struct ObstructionBsp {
    pub index: BspIndex,
    /// The BSP's collision: its structure (mask `0x801` meets nothing else),
    /// each leaf's cluster ([`NO_CLUSTER`] for none), and its instanced
    /// geometry, which only Reach's wide mask meets. The instances are in
    /// placement order.
    pub collision: Arc<BspCollision>,
    pub portals: Vec<SoundPortal>,
    /// Per cluster, indices into [`Self::portals`].
    pub cluster_portals: Vec<Vec<u16>>,
    /// Per cluster, `acoustics sound cluster index` as stored (`-1`: NONE);
    /// empty when not read (Halo CE, Halo 2, or no tags).
    pub sound_clusters: Vec<i32>,
    /// Halo CE: the BSP's `sound PAS data`, one byte per unordered cluster
    /// pair (`N(N − 1)/2` bytes); `None` when not read or of another size.
    pub sound_pas: Option<Arc<[u8]>>,
    /// Halo CE (and Halo 2): the BSP's own PVS (`cluster data`).
    pub pvs: Option<ClusterPvs>,
    /// The BSP's cluster-to-cluster distances: Halo 2's source as
    /// `structure_audibility.cpp` picks it, Halo 3's and ODST's
    /// `audibility[0]` ([`H2ClusterDistances`]); `None` when not read (other
    /// titles) or when the BSP has neither.
    pub h2_cluster_distances: Option<Arc<H2ClusterDistances>>,
    /// Reach: which of the BSP's instances are registered for the wide ray
    /// ([`InstanceIndex`]); a host replaces it live through
    /// [`ObstructionWorld::set_instance_membership`].
    pub instance_index: Arc<InstanceIndex>,
}

impl ObstructionBsp {
    /// Placement `placement`'s collision, if it has one.
    pub fn instance(&self, placement: u16) -> Option<&InstanceCollision> {
        let list = &self.collision.instances.instances;
        match list.binary_search_by_key(&placement, |i| i.instance) {
            Ok(i) => list.get(i),
            Err(_) => list.iter().find(|i| i.instance == placement),
        }
    }

    /// The BSP's cluster count, as far as it is known.
    pub fn cluster_count(&self) -> usize {
        self.cluster_portals.len().max(self.sound_clusters.len()).max(self.pvs.as_ref().map_or(0, |p| p.cluster_count))
    }

    /// Halo CE's sound PAS byte between clusters `a` and `b`
    /// (`haloce_mcc_tag_test` `0x891490`, Sapien `0x56C890`): 0 for one
    /// cluster. `None` without PAS bytes or for a cluster out of range (the
    /// game asserts there).
    pub fn sound_pas_byte(&self, a: u16, b: u16) -> Option<u8> {
        let pas = self.sound_pas.as_ref()?;
        let n = self.cluster_count();
        let (a, b) = (usize::from(a), usize::from(b));
        if a.max(b) >= n || pas.len() != n * (n - 1) / 2 {
            return None;
        }
        if a == b {
            return Some(0);
        }
        pas.get(pair_index(n, a, b)?).copied()
    }

    /// Halo 2's distance between clusters `a` and `b`, world units
    /// ([`H2ClusterDistances::distance`]); `None` when the BSP has no
    /// distance source or the pair is out of range.
    pub fn h2_cluster_distance(&self, a: u16, b: u16) -> Option<f32> {
        self.h2_cluster_distances.as_ref()?.distance(a, b)
    }
}

/// The cluster-to-cluster distance of one BSP, as Halo 2's
/// `structure_audibility.cpp` reads it (`halo2_tag_test` `0x52BA50`,
/// acoustic-dsp.md "Resolve the zone", H2 row). Halo 3 and ODST keep the
/// same `audibility[0]` codes and decode them the same way
/// ([`crate::sound::sound_loops_halo3`]).
///
/// **Selection** (`0x52BA50`): one cluster is distance 0; otherwise a BSP
/// whose `audibility` block has any element uses element 0 (and only it: a
/// short `cluster distances` block asserts in the game, `None` here),
/// otherwise the legacy `sound PAS data` bytes (`0x52B4B0`). The choice is
/// by the block's count, not by whether row 0 holds codes.
///
/// **Index** (both sources): for `i = min(a, b) < j = max(a, b)` in an
/// `N`-cluster BSP, `j + i·(N − 1) − i(i + 1)/2 − 1` (`0x52B330`, the
/// legacy `0x52B4B0` inlines the same) — equal to acoustic-dsp.md's
/// `i·N − i(i + 1)/2 + j − i − 1`. `N` is the BSP's `clusters` count.
///
/// **Decode.** Audibility (an unsigned `char` per pair): 0 → 0, 255 → 256
/// (a sentinel, not the upper bound), else `((code − 1)/253)·(hi − lo) +
/// lo` with `cluster distance bounds` `(lo, hi)`. Legacy: `(byte & 0x7F)·
/// 256/127`.
///
/// **Callers in the game** (`0x52BA50`'s cross-references): the sound
/// transmission's `use huge transmission` path
/// ([`ObstructionWorld::h2_cluster_path_obstruction`], `0x4EFE80`); the
/// sound environment / ambience cluster palette choice (`0x44CD70`,
/// `0x44D9E0`, `0x44E670`: the distance to each portal-neighbor cluster
/// plus the portal distance); a cluster mask of clusters within 256 of four
/// listeners (`0x44F550`); and the AI's hearing (`event_handling.cpp`
/// `0xA717C0`: clusters within 40; `0xAA2B30`). `elongation` stores no
/// sound PAS bytes but 861 codes for its 42 clusters, and all 1,764
/// ordered distances matched (acoustic-dsp.md).
#[derive(Debug, Clone, PartialEq)]
pub enum H2ClusterDistances {
    /// `audibility[0]`: `cluster distance bounds` and the `cluster
    /// distances` codes (`encoded data`; row stride 72, bounds at +4/+8,
    /// the block at +48 in `0x52BA50`).
    Audibility { cluster_count: usize, bounds: (f32, f32), codes: Vec<u8> },
    /// `sound PAS data` (`sound_cluster_data`, BSP +320 in `0x52B4B0`),
    /// one seven-bit byte per unordered pair.
    LegacyPas { cluster_count: usize, bytes: Vec<u8> },
}

impl H2ClusterDistances {
    /// Read from a Halo 2 `scenario_structure_bsp` root, in the game's
    /// order; `Err` (saying what is missing) when the BSP has no
    /// `audibility` element and no `sound PAS data` bytes.
    pub fn read(root: &TagStruct<'_>) -> Result<Self, String> {
        let cluster_count = root.elements("clusters").len();
        let row0 = root.elements("audibility").into_iter().next().map(|row| {
            let bounds = row.read_real_bounds("cluster distance bounds");
            // `char_integer`: the stored byte, read unsigned (`v as u8` keeps
            // the low byte of a sign-extended value).
            let codes = row.elements("cluster distances").iter().map(|e| e.read_int_any("encoded data").unwrap_or(0) as u8).collect();
            ((bounds.lower, bounds.upper), codes)
        });
        Self::select(cluster_count, row0, root.field("sound PAS data").and_then(|f| f.as_data()))
    }

    /// `0x52BA50`'s choice: audibility row 0 when the block has an element
    /// (`row0`: its bounds and codes), else non-empty PAS bytes, else
    /// `Err`.
    pub fn select(cluster_count: usize, row0: Option<((f32, f32), Vec<u8>)>, pas: Option<&[u8]>) -> Result<Self, String> {
        if let Some((bounds, codes)) = row0 {
            return Ok(Self::Audibility { cluster_count, bounds, codes });
        }
        match pas {
            Some(data) if !data.is_empty() => Ok(Self::LegacyPas { cluster_count, bytes: data.to_vec() }),
            _ => Err(format!("no audibility row and no sound PAS data ({cluster_count} clusters)")),
        }
    }

    /// The BSP's cluster count the index is taken over.
    pub fn cluster_count(&self) -> usize {
        match self {
            Self::Audibility { cluster_count, .. } | Self::LegacyPas { cluster_count, .. } => *cluster_count,
        }
    }

    /// How many pairs are stored, against the `N(N − 1)/2` the index
    /// needs.
    pub fn stored_pairs(&self) -> usize {
        match self {
            Self::Audibility { codes, .. } => codes.len(),
            Self::LegacyPas { bytes, .. } => bytes.len(),
        }
    }

    /// The distance between clusters `a` and `b`, world units: 0 for one
    /// cluster; `None` for a cluster out of range or a pair past the stored
    /// bytes (the game asserts on both).
    pub fn distance(&self, a: u16, b: u16) -> Option<f32> {
        let n = self.cluster_count();
        let (a, b) = (usize::from(a), usize::from(b));
        if a >= n || b >= n {
            return None;
        }
        if a == b {
            return Some(0.0);
        }
        let index = pair_index(n, a, b)?;
        Some(match self {
            Self::Audibility { bounds: (lo, hi), codes, .. } => match *codes.get(index)? {
                0 => 0.0,
                255 => 256.0,
                code => (f32::from(code - 1) / 253.0) * (hi - lo) + lo,
            },
            Self::LegacyPas { bytes, .. } => f32::from(*bytes.get(index)? & 0x7F) * 256.0 / 127.0,
        })
    }
}

/// A door machine bound to game portals: the active zone set's `zone set
/// pvs[pvs index] / portal=>device mapping[bsp] / device portal
/// associations` row naming the machine by placement unique id (H3
/// `portal_activation_door_portal_search_for_doors` `0x18033F2C0`; Reach
/// keeps the same range on the machine, `0x140DDD940` reads it at +718/+720/+722).
#[derive(Debug, Clone, PartialEq)]
pub struct DoorDevice {
    /// The placement's `object id / unique id`.
    pub unique_id: u32,
    /// The machine answering it, if any.
    pub created: Option<ObjectIndex>,
    pub bsp: BspIndex,
    /// `first game portal index .. + game portal count`.
    pub game_portals: Range<u16>,
    /// The machine tag's `door occlusion bounds` `(lower, upper)`.
    pub occlusion_bounds: (f32, f32),
}

/// A zone set's saved audibility row, as stored (`game_audibility_block`;
/// field names from the H3/ODST/Reach/H4 definitions), or one BSP's own
/// (`structure_bsp_audibility_block`, Halo 3 and ODST), the same record
/// with clusters in place of rooms. Without rooms it is no row.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AudibilityRow {
    /// `room count`.
    pub room_count: usize,
    /// `door portal count`.
    pub door_count: usize,
    /// `room distance bounds` `(lower, upper)`.
    pub distance_bounds: (f32, f32),
    /// `room distances`: one code per unordered room pair.
    pub distances: Vec<u8>,
    /// `encoded door pas`: rows `2d`, `2d + 1`, each `⌈rooms/32⌉` words.
    pub door_pas: Vec<u32>,
    /// `room door portal encoded pas`: per room, `⌈doors/32⌉` words.
    pub room_door_pas: Vec<u32>,
    /// `game portal to door occluder mapping`, by BSP scenario index:
    /// `(first door occluder index, door occluder count)`.
    pub door_spans: Vec<(i32, i32)>,
    /// `bsp cluster to room bounds`, by BSP scenario index: `(first room
    /// index, room index count)`.
    pub room_spans: Vec<(i32, i32)>,
    /// `bsp cluster to room indices`.
    pub room_indices: Vec<i16>,
}

impl AudibilityRow {
    /// Read from an element of the scenario's `zone set audibility`, or of a
    /// structure BSP's `audibility`. A BSP's element has no maps between
    /// rooms and clusters, and does not store how many clusters it covers:
    /// that follows from the number of its pairs.
    pub fn read(row: &TagStruct<'_>) -> Self {
        let ints = |block: &str, field: &str| row.elements(block).iter().map(|e| e.read_int_any(field).unwrap_or(0)).collect::<Vec<i128>>();
        let spans = |block: &str, first: &str, count: &str| {
            row.elements(block).iter().map(|e| (e.read_int_any(first).unwrap_or(-1) as i32, e.read_int_any(count).unwrap_or(0) as i32)).collect::<Vec<(i32, i32)>>()
        };
        let door_count = row.read_int_any("door portal count").map_or(0, |v| v.max(0) as usize);
        if row.field("cluster distances").is_some() {
            let bounds = row.read_real_bounds("cluster distance bounds");
            let distances: Vec<u8> = ints("cluster distances", "encoded data").into_iter().map(|v| v as u8).collect();
            let mut clusters = 1;
            while clusters * (clusters - 1) / 2 < distances.len() {
                clusters += 1;
            }
            return AudibilityRow {
                room_count: clusters,
                door_count,
                distance_bounds: (bounds.lower, bounds.upper),
                distances,
                door_pas: ints("encoded door pas", "encoded data").into_iter().map(|v| v as u32).collect(),
                room_door_pas: ints("cluster door portal encoded pas", "encoded data").into_iter().map(|v| v as u32).collect(),
                ..AudibilityRow::default()
            };
        }
        let bounds = row.read_real_bounds("room distance bounds");
        AudibilityRow {
            room_count: row.read_int_any("room count").map_or(0, |v| v.max(0) as usize),
            door_count,
            distance_bounds: (bounds.lower, bounds.upper),
            distances: ints("room distances", "encoded data").into_iter().map(|v| v as u8).collect(),
            door_pas: ints("encoded door pas", "encoded data").into_iter().map(|v| v as u32).collect(),
            room_door_pas: ints("room door portal encoded pas", "encoded data").into_iter().map(|v| v as u32).collect(),
            door_spans: spans("game portal to door occluder mapping", "first door occluder index", "door occluder count"),
            room_spans: spans("bsp cluster to room bounds", "first room index", "room index count"),
            room_indices: ints("bsp cluster to room indices", "room index").into_iter().map(|v| v as i16).collect(),
        }
    }

    /// The stored code between rooms `a` and `b` (the diagonal is 0 and not
    /// stored).
    pub fn code(&self, a: usize, b: usize) -> Option<u8> {
        if a.max(b) >= self.room_count {
            return None;
        }
        if a == b {
            return Some(0);
        }
        self.distances.get(pair_index(self.room_count, a, b)?).copied()
    }

    /// The distance between rooms `a` and `b`: code 0 → 0, 255 → 256 (a
    /// sentinel, not the upper bound), else `lo + (hi − lo)(code − 1)/253`
    /// (acoustic-dsp.md; H3 `0x18017CB70`, Reach `0x140342990`).
    pub fn distance(&self, a: usize, b: usize) -> Option<f32> {
        let (lo, hi) = self.distance_bounds;
        Some(match self.code(a, b)? {
            0 => 0.0,
            255 => 256.0,
            c => lo + (hi - lo) * f32::from(c - 1) / 253.0,
        })
    }

    fn bit(words: &[u32], row: usize, width: usize, bit: usize) -> bool {
        words.get(row * width + bit / 32).is_some_and(|w| w & (1 << (bit % 32)) != 0)
    }

    /// Whether door `door`'s side `side` mask holds room `room` (H3
    /// `0x18024A434`).
    pub fn door_side_has(&self, door: usize, side: usize, room: usize) -> bool {
        Self::bit(&self.door_pas, 2 * door + side, self.room_count.div_ceil(32), room)
    }

    /// Whether room `room` lists door `door` as a candidate.
    pub fn room_lists_door(&self, room: usize, door: usize) -> bool {
        Self::bit(&self.room_door_pas, room, self.door_count.div_ceil(32), door)
    }

    /// Door `door`'s (BSP, game portal): the last `game portal to door
    /// occluder mapping` span holding it (H3 `0x18017CDE4` and Reach
    /// `0x1403428D0` keep scanning after a match).
    pub fn door_game_portal(&self, door: usize) -> Option<(BspIndex, u16)> {
        let door = i64::try_from(door).ok()?;
        let mut found = None;
        for (bsp, &(first, count)) in self.door_spans.iter().enumerate() {
            let offset = door - i64::from(first);
            if offset >= 0 && offset < i64::from(count) {
                found = Some((BspIndex::try_from(bsp).ok()?, u16::try_from(offset).ok()?));
            }
        }
        found
    }

    /// Whether the block sizes agree with the counts (acoustic_fixtures.py's
    /// asserts).
    fn sizes_agree(&self) -> bool {
        let n = self.room_count;
        n > 0 && self.distances.len() == n * (n - 1) / 2 && self.door_pas.len() == 2 * self.door_count * n.div_ceil(32) && self.room_door_pas.len() == n * self.door_count.div_ceil(32)
    }
}

/// Room distances over a saved audibility row, for the ODST / Reach door
/// detour gate.
#[derive(Debug)]
struct AudibilityDistances {
    /// Each room's root cluster to its room index.
    rooms: HashMap<ClusterReference, usize>,
    row: AudibilityRow,
}

impl RoomDistances for AudibilityDistances {
    fn distance(&self, a: ClusterReference, b: ClusterReference) -> Option<f32> {
        self.row.distance(*self.rooms.get(&a)?, *self.rooms.get(&b)?)
    }
}

/// A door between rooms, bound to a game portal (Ares
/// `c_game_audibility::get_game_portal_index`, `get_door_room_pas`).
#[derive(Debug, Clone, PartialEq)]
pub struct DoorOccluder {
    /// The game portal the door's device drives, by BSP.
    pub bsp: BspIndex,
    pub game_portal: u16,
    /// The rooms on each side (the door's two potentially-audible sets),
    /// each room named by its root cluster ([`ObstructionWorld::room`]).
    pub sides: [Vec<ClusterReference>; 2],
    /// The listener rooms that list the door as a candidate (`room door
    /// portal encoded pas`); empty: every room on either side.
    pub candidates: Vec<ClusterReference>,
    /// The clusters next to the door on side 0 and side 1 (its physical
    /// portal's back and front clusters), when known. ODST and Reach's
    /// detour gate takes their rooms (`A` on the listener's side and `B` on
    /// the source's); a door machine's impulse plays from the one on the
    /// listener's side (`ObstructionWorld::door_source_cluster`).
    pub near_clusters: Option<[ClusterReference; 2]>,
}

/// Room-to-room distances for the ODST / Reach door detour gate.
pub trait RoomDistances: Send + Sync + std::fmt::Debug {
    /// The distance between two rooms, if known.
    fn distance(&self, a: ClusterReference, b: ClusterReference) -> Option<f32>;
}

/// Cache key (reach-dispatch.md "Preview decision": collision policy,
/// ignored object, source radius and object pose; reach-registration.md:
/// instance membership). The generations are taken before the computation,
/// so a result computed across a change never answers the new state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CacheKey {
    game: GameId,
    listener: [u32; 3],
    source: [u32; 3],
    radius: u32,
    policy: ObstructionPolicy,
    ignore: Option<ObjectIndex>,
    huge_transmission: bool,
    ignore_position: bool,
    source_cluster: Option<ClusterReference>,
    listener_cluster: Option<ClusterReference>,
    objects_generation: u64,
    membership_generation: u64,
}

#[derive(Debug, Default)]
struct LiveState {
    /// Door values by (BSP, game portal).
    doors: HashMap<(BspIndex, u16), f32>,
    policy: ObstructionPolicy,
    /// The placed objects at their pose now
    /// ([`ObstructionWorld::set_object_colliders`]); `None`: none.
    objects: Option<Arc<dyn ObjectColliders>>,
    /// Bumped with every other value of `objects`.
    objects_generation: u64,
    /// Live instance registrations replacing a BSP's
    /// [`ObstructionBsp::instance_index`].
    membership: HashMap<BspIndex, Arc<InstanceIndex>>,
    /// Bumped on every membership change, whatever the index size.
    membership_generation: u64,
    cache: HashMap<CacheKey, ObstructionResult>,
}

/// The live state one computation reads, copied out of the lock.
#[derive(Debug, Default)]
struct Snapshot {
    doors: HashMap<(BspIndex, u16), f32>,
    policy: ObstructionPolicy,
    objects: Option<Arc<dyn ObjectColliders>>,
    membership: HashMap<BspIndex, Arc<InstanceIndex>>,
}

impl Snapshot {
    fn index<'a>(&'a self, b: &'a ObstructionBsp) -> &'a InstanceIndex {
        self.membership.get(&b.index).unwrap_or(&b.instance_index)
    }
}

/// A sound world's copy of the Halo 2 BSP activation projection. Edits may
/// remove or remap a live machine's access to that projection.
#[derive(Debug, Clone, Default)]
pub(super) struct H2DoorState {
    locations: HashMap<BspIndex, H2DoorLocations>,
}

impl H2DoorState {
    pub(super) fn remove_level_objects(&mut self, removed: &[ObjectIndex]) {
        for locations in self.locations.values_mut() {
            locations.retain_level_objects(|object| !removed.contains(&object));
        }
    }

    /// Follow an edit of the level: a machine that `new` still has as `old`
    /// had it keeps its game portals, one that was deleted or replaced loses
    /// them, and one that was added has none.
    pub(super) fn remap_level_objects(&mut self, old: &ObstructionWorld, new: &ObstructionWorld) {
        for locations in self.locations.values_mut() {
            locations.retain_level_objects(|object| h2_doors::machine_survives(object, &old.h2_door_machines, &new.h2_door_machines));
        }
    }

    /// Classic H2 `0x44C530`: the listener's front PAS side selects the
    /// portal's back cluster, and vice versa. Unknown or unmapped falls
    /// through to the object's root location.
    pub(super) fn source_cluster(&self, world: &ObstructionWorld, object: ObjectIndex, listener: ClusterReference) -> Option<ClusterReference> {
        let (portal, side) = self.locations.get(&listener.bsp)?.source_side(object, usize::from(listener.cluster))?;
        let portal = world.bsp(listener.bsp)?.portals.get(usize::from(portal))?;
        let cluster = [portal.back, portal.front][side];
        (cluster != NO_CLUSTER).then_some(ClusterReference { bsp: listener.bsp, cluster })
    }
}

/// One active BSP's part of [`WorldInputs`].
struct BspInputs {
    index: BspIndex,
    reference: Option<TagReference>,
    collision: Arc<BspCollision>,
    sound: Arc<StructureSound>,
    /// Reach, where the instance index is built: the form its clusters'
    /// instance buckets are in. Compared only, so not held.
    clusters: Option<Weak<StructureBspModel>>,
}

/// What a world was built from: the same parts again give the same world
/// ([`ObstructionWorld::read`]).
struct WorldInputs {
    game: GameId,
    selection: BspSelection,
    /// How many BSPs the scenario references
    /// ([`crate::sound::sound_loops_halo3::read_cluster_distances`]).
    scenario_bsps: usize,
    bsps: Vec<BspInputs>,
    portals: Arc<PortalGraph>,
    seams: Arc<SeamMap>,
    acoustics: Arc<ScenarioAcoustics>,
    /// The active zone set's: its game portals and their machines.
    pvs: Option<Arc<ZoneSetPvs>>,
    /// Halo CE: the water planes its ray meets.
    media: Option<Arc<LevelMedia>>,
    /// Per [`ObstructionWorld::devices`] row, the machine's position at
    /// rest.
    doors_at_rest: Vec<f32>,
}

impl WorldInputs {
    fn of(level: &Level, doors_at_rest: Vec<f32>) -> Self {
        let scenario = &level.scenario;
        let bsps = level
            .bsps
            .iter()
            .map(|b| {
                let parts = &b.structure.parts;
                let built = matches!(parts.sound.instances, Some(ReachInstanceMembership::Registration(_)));
                BspInputs {
                    index: b.index,
                    reference: scenario.bsps.get(usize::from(b.index)).and_then(|s| s.structure.clone()),
                    collision: level.collision.bsp(b.index).unwrap_or(&parts.collision).clone(),
                    sound: parts.sound.clone(),
                    clusters: built.then(|| Arc::downgrade(&b.structure)),
                }
            })
            .collect();
        WorldInputs {
            game: scenario.game,
            selection: level.selection,
            scenario_bsps: scenario.bsps.len(),
            bsps,
            portals: level.portals.clone(),
            seams: level.seams.clone(),
            acoustics: scenario.acoustics.clone(),
            pvs: active_zone_set_pvs(level).cloned(),
            media: (scenario.game == GameId::HaloCe).then(|| level.media.clone()),
            doors_at_rest,
        }
    }

    /// Whether both are the same parts, by identity.
    fn same(&self, other: &Self) -> bool {
        fn both<T>(a: &Option<T>, b: &Option<T>, same: impl Fn(&T, &T) -> bool) -> bool {
            match (a, b) {
                (Some(a), Some(b)) => same(a, b),
                (None, None) => true,
                (Some(_), None) | (None, Some(_)) => false,
            }
        }
        self.game == other.game
            && self.selection == other.selection
            && self.scenario_bsps == other.scenario_bsps
            && self.bsps.len() == other.bsps.len()
            && self.bsps.iter().zip(&other.bsps).all(|(a, b)| {
                a.index == b.index && a.reference == b.reference && Arc::ptr_eq(&a.collision, &b.collision) && Arc::ptr_eq(&a.sound, &b.sound) && both(&a.clusters, &b.clusters, Weak::ptr_eq)
            })
            && Arc::ptr_eq(&self.portals, &other.portals)
            && Arc::ptr_eq(&self.seams, &other.seams)
            && Arc::ptr_eq(&self.acoustics, &other.acoustics)
            && both(&self.pvs, &other.pvs, Arc::ptr_eq)
            && both(&self.media, &other.media, Arc::ptr_eq)
            && self.doors_at_rest == other.doors_at_rest
    }
}

impl std::fmt::Debug for WorldInputs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorldInputs").field("game", &self.game).field("selection", &self.selection).finish_non_exhaustive()
    }
}

/// The active zone set's PVS, whose game portals its door machines drive;
/// `None` for a single BSP. The door list is read through the zone set's
/// PVS index (h3-audibility.md: Sapien `0x1406EB510`), not its audibility
/// index.
pub(super) fn active_zone_set_pvs(level: &Level) -> Option<&Arc<ZoneSetPvs>> {
    let BspSelection::ZoneSet(set) = level.selection else { return None };
    let index = level.scenario.zone_sets.get(usize::from(set))?.pvs_index?;
    level.scenario.zone_set_pvs.get(usize::from(index))
}

/// The placed machines that exist, in creation order, each with its
/// placement. One that was deleted keeps its row, and answers for nothing.
fn placed_machines<'a>(level: &'a Level, objects: &'a LevelObjects) -> impl Iterator<Item = (ObjectIndex, &'a LevelObject, &'a Placement)> {
    objects.iter().filter_map(move |(index, object)| {
        let ObjectOrigin::Placed { created, placement } = object.origin else { return None };
        if object.kind != ObjectType::Machine || level.objects.get(created as usize).is_none_or(|o| o.gone) {
            return None;
        }
        let placement: &'a Placement = level.scenario.placements.get(placement as usize)?;
        (!placement.gone).then_some((index, object, placement))
    })
}

/// Halo 3 on: the active zone set's door machines with their tags' `door
/// occlusion bounds`, and each one's position at rest. An association no
/// machine answers is left out: nothing writes its slots (they read 0, H3
/// reset `0x1803A56AC`).
fn door_devices(level: &Level, objects: &LevelObjects, tags: &Tags, notes: &mut Vec<String>) -> (Vec<DoorDevice>, Vec<f32>) {
    let (mut devices, mut at_rest) = (Vec::new(), Vec::new());
    let Some(pvs) = active_zone_set_pvs(level) else { return (devices, at_rest) };
    // The first machine created with an identifier answers it.
    let mut machines: HashMap<u32, (ObjectIndex, &LevelObject, &Placement)> = HashMap::new();
    for machine in placed_machines(level, objects) {
        machines.entry(machine.2.unique_id).or_insert(machine);
    }
    let mut bounds_by_definition: HashMap<&TagReference, Option<(f32, f32)>> = HashMap::new();
    for (bsp, map) in pvs.device_maps.iter().enumerate() {
        let Ok(bsp) = BspIndex::try_from(bsp) else { break };
        if !level.active.contains(bsp) {
            continue;
        }
        for &(unique_id, first, count) in &map.associations {
            let (Ok(first), Ok(count)) = (u16::try_from(first), u16::try_from(count)) else { continue };
            // The identifier's bits as the placement stores them.
            let unique_id = unique_id as u32;
            let Some(&(object, row, placement)) = machines.get(&unique_id) else { continue };
            let Some(definition) = placement.definition.as_ref() else { continue };
            let bounds = *bounds_by_definition.entry(definition).or_insert_with(|| match tags.runtime::<ObjectSounds>(definition, &()) {
                Ok(sounds) => Some(sounds.door_occlusion.unwrap_or_default()),
                Err(why) => {
                    notes.push(format!("InputUnavailable: machine {}: {why}; its door occlusion is not driven", definition.path));
                    None
                }
            });
            let Some(occlusion_bounds) = bounds else { continue };
            devices.push(DoorDevice { unique_id, created: Some(object), bsp, game_portals: first..first.saturating_add(count), occlusion_bounds });
            at_rest.push(row.device.as_ref().map_or(0.0, |device| device.position));
        }
    }
    (devices, at_rest)
}

/// A level's obstruction geometry, built once per prepared level
/// ([`crate::sound::sound_scene::SoundPlan::obstruction`]); queried per voice
/// placement.
#[derive(Debug)]
pub struct ObstructionWorld {
    /// Active BSPs in index order.
    pub bsps: Vec<ObstructionBsp>,
    /// Seam-connected clusters: each cluster on a seam and its room (the
    /// set's root); clusters on no seam are their own room.
    pub rooms: HashMap<ClusterReference, ClusterReference>,
    /// Each seam cluster's connected clusters (itself first), the listener's
    /// nearest-portal candidates (H3 `0x18015C88C` takes the seam query's
    /// clusters).
    pub seam_neighbours: HashMap<ClusterReference, Vec<ClusterReference>>,
    pub doors: Vec<DoorOccluder>,
    pub room_distances: Option<Box<dyn RoomDistances>>,
    /// Door machines and the game portals each writes
    /// ([`Self::set_machine_position`]).
    pub devices: Vec<DoorDevice>,
    h2_doors: H2DoorState,
    h2_door_machines: HashMap<ObjectIndex, H2DoorMachine>,
    pub(super) classic_active_structures: Vec<(BspIndex, Option<TagReference>)>,
    /// Per BSP, its `game portal to portal map` length: Reach's game portals
    /// at or past it are occluding portals with no door slot, which read
    /// fully occluded (`reach_tag_test` `0x1401EFBB0` → `0x1401F1C90`
    /// returns 1 for slot NONE).
    pub game_portal_counts: HashMap<BspIndex, usize>,
    /// What could not be built (each led by a [`crate::sound::sound_commands::SilenceReason`] label).
    pub notes: Vec<String>,
    /// `None` for a world a host built itself.
    inputs: Option<WorldInputs>,
    live: Mutex<LiveState>,
}

impl ObstructionWorld {
    /// An empty world (no geometry: every query gives zero).
    pub fn empty() -> Self {
        ObstructionWorld {
            bsps: Vec::new(),
            rooms: HashMap::new(),
            seam_neighbours: HashMap::new(),
            doors: Vec::new(),
            room_distances: None,
            devices: Vec::new(),
            h2_doors: H2DoorState::default(),
            h2_door_machines: HashMap::new(),
            classic_active_structures: Vec::new(),
            game_portal_counts: HashMap::new(),
            notes: Vec::new(),
            inputs: None,
            live: Mutex::new(LiveState::default()),
        }
    }

    /// The placed objects as they stand now, on a shared world (the world
    /// lives in an `Arc` once planned): Halo CE's ray meets the scenery and
    /// machines among them, Reach's wide mask scenery, machines and giants;
    /// no other title's ray meets an object. `None`: only the structure
    /// blocks. An object that takes another pose, a door that opens, comes
    /// as other colliders, and every cached pair is worked out again. The
    /// colliders the world already has change nothing, so a host may hand
    /// them in at every step.
    pub fn set_object_colliders(&self, objects: Option<Arc<dyn ObjectColliders>>) {
        let Ok(mut live) = self.live.lock() else { return };
        let unchanged = match (&live.objects, &objects) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            (Some(_), None) | (None, Some(_)) => false,
        };
        if unchanged {
            return;
        }
        live.objects = objects;
        live.objects_generation = live.objects_generation.wrapping_add(1);
        live.cache.clear();
    }

    /// Set Reach's obstruction switches ([`ObstructionPolicy`]; the console
    /// globals `sound_enable_expensive_obstruction` and
    /// `sound_enable_new_obstruction_collision`). Results are cached per
    /// policy, so nothing is cleared.
    pub fn set_policy(&self, policy: ObstructionPolicy) {
        if let Ok(mut live) = self.live.lock() {
            live.policy = policy;
        }
    }

    /// The current [`ObstructionPolicy`].
    pub fn policy(&self) -> ObstructionPolicy {
        self.live.lock().map(|l| l.policy).unwrap_or_default()
    }

    /// Replace BSP `bsp`'s instance registration (a placement added,
    /// removed, moved or given another definition). Every cached result is
    /// dropped even when the index keeps its node and slot counts
    /// (reach-registration.md: removing the spanner kept 18 nodes and 22
    /// slots yet moved ordinary obstruction from 0.435666 to 0.331110).
    pub fn set_instance_membership(&self, bsp: BspIndex, index: InstanceIndex) {
        if let Ok(mut live) = self.live.lock() {
            live.membership.insert(bsp, Arc::new(index));
            live.membership_generation = live.membership_generation.wrapping_add(1);
            live.cache.clear();
        }
    }

    /// BSP `bsp`'s current instance registration (the live replacement, else
    /// the one read).
    pub fn instance_index(&self, bsp: BspIndex) -> Option<Arc<InstanceIndex>> {
        if let Ok(live) = self.live.lock()
            && let Some(index) = live.membership.get(&bsp)
        {
            return Some(index.clone());
        }
        self.bsp(bsp).map(|b| b.instance_index.clone())
    }

    /// A world over `bsps` (tests and hosts that build their own).
    pub fn from_bsps(mut bsps: Vec<ObstructionBsp>) -> Self {
        bsps.sort_by_key(|b| b.index);
        ObstructionWorld { bsps, ..ObstructionWorld::empty() }
    }

    /// The world of a level's active BSPs. Everything of the structure and
    /// scenario tags comes from the forms the level holds; only the door
    /// machines' own tags are asked for. `previous` is given back when its
    /// parts are still the level's (collision, portals, seams, acoustics)
    /// and its door machines are the same: it keeps its cached pairs and
    /// its doors' present positions.
    ///
    /// What each title takes:
    ///
    /// - Halo CE: each BSP's `sound PAS data` ([`ObstructionBsp::sound_pas`])
    ///   and the water planes of its ray.
    /// - Halo 2: each BSP's door impulse locations and cluster distances
    ///   ([`ObstructionBsp::h2_cluster_distances`]) for the huge-transmission
    ///   path ([`Self::h2_cluster_path_obstruction`]).
    /// - Halo 3 on: each cluster's `acoustics sound cluster index` (Ares
    ///   `compute_structure_obstruction` compares it for the exclusion
    ///   rule), the active zone set's audibility rooms and doors when its
    ///   row is current ([`Self::apply_audibility`]), its door machines
    ///   ([`DoorDevice`]) at the position the devices have in `objects`.
    /// - Halo 3 and ODST also: the BSPs' own cluster distances, for the loop
    ///   tracks' creation gate
    ///   ([`crate::sound::sound_loops_halo3::cluster_path`]).
    /// - Reach also: each BSP's registered instances ([`InstanceIndex`]: the
    ///   saved `instance kd hierarchy`, else the index the game builds from
    ///   the clusters' render-mesh instance buckets, supernodes and seams,
    ///   [`build_reach_instance_indices`]), for the wide mask.
    ///
    /// The objects a ray meets come from the host
    /// ([`Self::set_object_colliders`]).
    pub fn read(level: &Level, objects: &LevelObjects, tags: &Tags, previous: Option<&Arc<ObstructionWorld>>) -> Arc<ObstructionWorld> {
        let game = level.scenario.game;
        let rules = SoundRules::of(game);
        let mut world = ObstructionWorld::empty();
        let mut doors_at_rest = Vec::new();
        if rules.room_propagation {
            (world.devices, doors_at_rest) = door_devices(level, objects, tags, &mut world.notes);
        }
        if game == GameId::Halo2 {
            world.h2_door_machines = h2_doors::level_machines(level, objects);
        }
        let inputs = WorldInputs::of(level, doors_at_rest);
        if let Some(previous) = previous
            && previous.inputs.as_ref().is_some_and(|old| old.same(&inputs))
            && previous.devices == world.devices
            && previous.h2_door_machines == world.h2_door_machines
        {
            return previous.clone();
        }
        world.read_bsps(level);
        if rules.classic_obstruction {
            world.classic_active_structures = inputs.bsps.iter().map(|b| (b.index, b.reference.clone())).collect();
        }
        match game {
            GameId::HaloCe => world.read_classic_pas(level),
            GameId::Halo2 => world.read_h2_audibility(level, objects, tags),
            GameId::Halo3 | GameId::Halo3Odst => crate::sound::sound_loops_halo3::read_cluster_distances(&mut world, level),
            GameId::HaloReach => world.attach_reach_instances(level),
            GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {}
        }
        if rules.room_propagation {
            world.read_rooms(level);
            for (device, &position) in world.devices.iter().zip(&inputs.doors_at_rest) {
                if let Some(object) = device.created {
                    world.set_machine_position(game, object, position);
                }
            }
        }
        world.inputs = Some(inputs);
        Arc::new(world)
    }

    /// The active BSPs, their portals and the rooms their seams join.
    fn read_bsps(&mut self, level: &Level) {
        for b in &level.bsps {
            let parts = &b.structure.parts;
            // The level shares the form's collision unless it had to add
            // instances (for example prefab instances).
            let collision = level.collision.bsp(b.index).unwrap_or(&parts.collision);
            if collision.leaf_clusters.is_empty() {
                self.notes.push(format!("InputUnavailable: BSP {}: no collision; its sounds are not obstructed", b.index));
                continue;
            }
            let graph = level.portals.bsp(b.index);
            if graph.is_none() {
                self.notes.push(format!("InputUnavailable: BSP {}: no portal graph; its sources take full exclusion across rooms", b.index));
            }
            let portals = graph.map_or_else(Vec::new, |graph| {
                graph
                    .portals
                    .iter()
                    .map(|p| SoundPortal {
                        back: p.back,
                        front: p.front,
                        centroid: [p.centroid.x, p.centroid.y, p.centroid.z],
                        normal: [p.plane.i, p.plane.j, p.plane.k],
                        radius: p.radius,
                        blocks_sound: p.flags.no_way,
                    })
                    .collect()
            });
            self.bsps.push(ObstructionBsp {
                index: b.index,
                collision: collision.clone(),
                portals,
                cluster_portals: graph.map_or_else(Vec::new, |graph| graph.clusters.iter().map(|c| c.portals.clone()).collect()),
                sound_clusters: parts.sound.sound_clusters.clone(),
                sound_pas: None,
                pvs: graph.and_then(|graph| graph.pvs.clone()),
                h2_cluster_distances: None,
                instance_index: Arc::default(),
            });
        }
        for b in &self.bsps {
            for cluster in 0..b.cluster_portals.len() {
                let Ok(cluster) = u16::try_from(cluster) else { break };
                let c = ClusterReference { bsp: b.index, cluster };
                let root = level.seams.root(c);
                if root != c {
                    self.rooms.insert(c, root);
                }
                let connected = level.seams.connected_cluster_references(c, true);
                if connected.len() > 1 {
                    self.seam_neighbours.insert(c, connected);
                }
            }
        }
    }

    /// Reach: each BSP's instance registration: the saved hierarchy's when
    /// it has nodes, else the game's own index
    /// ([`build_reach_instance_indices`]; reach-registration.md;
    /// `reach_tag_test` `0x140141E80` from `0x14008B1E0` / `0x14008B230`),
    /// built for every such BSP together, because a seam registration
    /// writes into a neighboring BSP's index.
    fn attach_reach_instances(&mut self, level: &Level) {
        let mut pending: Vec<(BspIndex, Arc<InstanceRegistrationTags>, Vec<bool>)> = Vec::new();
        for b in &mut self.bsps {
            if b.collision.instances.instances.is_empty() {
                continue;
            }
            match level.bsp(b.index).and_then(|l| l.structure.parts.sound.instances.as_ref()) {
                Some(ReachInstanceMembership::Stored(index)) => {
                    if index.members.is_empty() {
                        self.notes.push(format!("InputUnavailable: BSP {}: no collidable instance is registered; its instances do not obstruct", b.index));
                    }
                    b.instance_index = index.clone();
                }
                Some(ReachInstanceMembership::Registration(registration)) => {
                    // Definition `+80` (its collision surface count) is what
                    // the entry flags test; the collision reader keeps no
                    // definition without surfaces.
                    let collides = (0..registration.instances.len())
                        .map(|i| u16::try_from(i).ok().and_then(|p| b.instance(p)).is_some_and(|inst| b.collision.instances.definitions.get(usize::from(inst.definition)).is_some_and(Option::is_some)))
                        .collect();
                    pending.push((b.index, registration.clone(), collides));
                }
                None => self.notes.push(format!("InputUnavailable: BSP {}: nothing to build its instance index from; its instances do not obstruct", b.index)),
            }
        }
        if pending.is_empty() {
            return;
        }
        let built = {
            let inputs: Vec<InstanceRegistrationBsp<'_>> = pending
                .iter()
                .filter_map(|(index, registration, collides)| {
                    Some(InstanceRegistrationBsp {
                        index: *index,
                        super_nodes: self.bsp(*index)?.collision.structure.super_nodes().unwrap_or(&[]),
                        clusters: &level.bsp(*index)?.structure.clusters,
                        portals: level.portals.bsp(*index).map_or(&[][..], |g| &g.portals[..]),
                        tags: registration,
                        collides,
                    })
                })
                .collect();
            build_reach_instance_indices(&inputs, &level.seams)
        };
        for (index, built) in built {
            let Some(b) = self.bsps.iter_mut().find(|b| b.index == index) else { continue };
            if built.members.is_empty() {
                self.notes.push(format!("InputUnavailable: BSP {index}: no collidable instance is registered; its instances do not obstruct"));
            }
            b.instance_index = Arc::new(built);
        }
    }

    /// Halo CE: each active BSP's `sound PAS data` (the field
    /// `structure_bsp_cluster_encoded_sound_data`, BSP +532 in
    /// `haloce_mcc_tag_test` `0x891490`), kept only at `N(N − 1)/2` bytes
    /// for `N` clusters (the game asserts the offset is in range).
    fn read_classic_pas(&mut self, level: &Level) {
        for b in &mut self.bsps {
            let Some(sound) = level.bsp(b.index).map(|l| &l.structure.parts.sound) else { continue };
            let n = sound.cluster_count;
            match &sound.sound_pas {
                Some(data) if n > 0 && data.len() == n * (n - 1) / 2 => b.sound_pas = Some(data.clone()),
                Some(data) => self.notes.push(format!("InputUnavailable: BSP {}: sound PAS data has {} bytes for {n} clusters (want {}); its sounds are not obstructed", b.index, data.len(), n * n.saturating_sub(1) / 2)),
                None => self.notes.push(format!("InputUnavailable: BSP {}: no sound PAS data; its sounds are not obstructed", b.index)),
            }
            if b.pvs.is_none() {
                self.notes.push(format!("InputUnavailable: BSP {}: no cluster PVS; every source counts as outside the listener's PVS", b.index));
            }
        }
    }

    /// Halo 2: each active BSP's cluster distances ([`H2ClusterDistances`])
    /// and the door portals its machines' impulses play from. A BSP with no
    /// distance source, or with fewer stored pairs than its clusters need,
    /// gets a note.
    ///
    /// The door projection is made when it is first asked for, from the
    /// machines this level has; a sound world keeps the one it started with
    /// over later edits ([`H2DoorState`]).
    fn read_h2_audibility(&mut self, level: &Level, objects: &LevelObjects, tags: &Tags) {
        for b in &mut self.bsps {
            let Some(loaded) = level.bsp(b.index) else { continue };
            let sound = &loaded.structure.parts.sound;
            let name = level.scenario.bsps.get(usize::from(b.index)).and_then(|s| s.structure.as_ref()).map_or("", |r| r.path.as_str());
            match &sound.distances {
                Some(distances) => {
                    let n = distances.cluster_count();
                    let want = n * n.saturating_sub(1) / 2;
                    if distances.stored_pairs() < want {
                        let source = match **distances {
                            H2ClusterDistances::Audibility { .. } => "audibility row 0 cluster distances",
                            H2ClusterDistances::LegacyPas { .. } => "sound PAS data",
                        };
                        self.notes.push(format!("InputUnavailable: BSP {} ({name}): {source} stores {} of the {want} pairs {n} clusters need; the rest have no distance", b.index, distances.stored_pairs()));
                    }
                    b.h2_cluster_distances = Some(distances.clone());
                }
                None => self.notes.push(format!("InputUnavailable: BSP {} ({name}): no audibility row and no sound PAS data ({} clusters); no cluster distances for the huge-transmission path", b.index, sound.cluster_count)),
            }
            let Some(graph) = level.portals.bsp(b.index) else { continue };
            let door_portals: Vec<u16> = graph.portals.iter().enumerate().filter(|(_, p)| p.flags.door).filter_map(|(i, _)| u16::try_from(i).ok()).collect();
            if door_portals.is_empty() {
                continue;
            }
            let Some(pas) = &sound.door_pas else { continue };
            let cluster_count = graph.clusters.len();
            if pas.door_portals as usize != door_portals.len() || pas.words.len() != 2 * door_portals.len() * cluster_count.div_ceil(32) {
                self.notes.push(format!("InputUnavailable: BSP {} ({name}): stale encoded door PAS; machine impulses keep their root cluster", b.index));
                continue;
            }
            self.h2_doors.locations.insert(b.index, H2DoorLocations::new(cluster_count, pas.words.clone(), door_portals));
        }
        if self.h2_doors.locations.is_empty() {
            return;
        }
        let mut candidates = h2_doors::level_portal_candidates(level, objects, tags, self);
        for (&bsp, locations) in &mut self.h2_doors.locations {
            locations.set_candidates(candidates.remove(&bsp).unwrap_or_default());
        }
    }

    pub(super) fn h2_door_state(&self) -> H2DoorState {
        self.h2_doors.clone()
    }

    pub(super) fn h2_door_source_cluster(&self, object: ObjectIndex, listener: ClusterReference) -> Option<ClusterReference> {
        self.h2_doors.source_cluster(self, object, listener)
    }

    /// Halo 3 on: where a door machine's own impulse plays from, in place of
    /// its root's location: the cluster next to its first portal on the
    /// listener's side (Ares `track_object_impulse_sound`; ODST
    /// `atlas_tag_test` `0x1404B0E90`; Reach Sapien `0x1405A14A0`). `None`
    /// for an object that drives no door, and for a listener in a room that
    /// neither side of the door reaches. The last association naming a
    /// machine is its own (`portal_activation_door_portal_search_for_doors`
    /// writes each it finds over the one before).
    pub(super) fn door_source_cluster(&self, object: ObjectIndex, listener: ClusterReference) -> Option<ClusterReference> {
        let device = self.devices.iter().rev().find(|d| d.created == Some(object))?;
        let door = self.doors.iter().find(|d| d.bsp == device.bsp && d.game_portal == device.game_portals.start)?;
        let room = self.room(listener);
        let side = door.sides.iter().position(|side| side.contains(&room))?;
        Some(door.near_clusters?[side])
    }

    /// Halo 3 on: the active zone set's rooms and door occluders, from its
    /// saved audibility row when that is current, else generated as Sapien
    /// does (h3-audibility.md, `0x140621610`;
    /// [`crate::sound::sound_audibility`]).
    fn read_rooms(&mut self, level: &Level) {
        let BspSelection::ZoneSet(set) = level.selection else {
            self.notes.push("InputUnavailable: a single BSP is loaded, not a zone set: no audibility rooms or doors".to_string());
            return;
        };
        if level.scenario.zone_sets.get(usize::from(set)).is_none() {
            return;
        }
        if let Some(pvs) = active_zone_set_pvs(level) {
            for (bsp, map) in pvs.device_maps.iter().enumerate() {
                let Ok(bsp) = BspIndex::try_from(bsp) else { break };
                if level.active.contains(bsp) {
                    self.game_portal_counts.insert(bsp, map.game_portals.len());
                }
            }
        }
        let saved = level.scenario.acoustics.zone_sets.get(usize::from(set));
        let portal_maps = saved.map_or(&[][..], |s| &s.portal_maps[..]);
        let why = match saved.map(|s| &s.row).filter(|row| row.room_count > 0) {
            None => "no saved audibility row".to_owned(),
            Some(row) => match self.apply_audibility(row, portal_maps) {
                Ok(()) => return,
                // A stale row is regenerated (h3-zone-doors.md: the saved
                // row fails the current level's checks).
                Err(why) => format!("its saved audibility row is stale ({why})"),
            },
        };
        self.generate_audibility(level, set, &why, portal_maps);
    }

    /// The zone set's audibility row generated in memory by the port of
    /// Sapien's generator ([`crate::sound::sound_audibility::generate_for_level`],
    /// H3 Sapien `0x140621610`), applied with the saved row's checks; `why`
    /// says why the saved row was not used. A failure leaves seam-merged
    /// cluster rooms and no door occluders.
    fn generate_audibility(&mut self, level: &Level, set: u16, why: &str, portal_maps: &[(BspIndex, Arc<[i16]>)]) {
        let (generated, notes) = crate::sound::sound_audibility::generate_for_level(level);
        self.notes.extend(notes);
        match generated.and_then(|row| self.apply_audibility(&row, portal_maps)) {
            Ok(()) => self.notes.push(format!("zone set {set}: {why}; rooms and doors generated in memory (Sapien 0x140621610)")),
            Err(error) => self.notes.push(format!("InputUnavailable: zone set {set}: {why}, and generating it failed ({error}); rooms are seam-merged clusters and no door occludes")),
        }
    }

    /// Take a saved audibility row's rooms, room distances and door
    /// occluders, after h3-zone-doors.md's checks: block sizes agree with
    /// the counts; every active BSP has a span of its current cluster count
    /// with rooms in range; every portal's two rooms are at code 0 ("a
    /// direct connection must have zero room distance": `030_outskirts`
    /// `cd`..`ef` fail these). On failure nothing changes.
    ///
    /// `portal_maps`: per BSP, its game portals' physical portals (`game
    /// portal to portal map`, then Reach's `occluding portal to portal
    /// map`), for the doors' near rooms (ODST `0x1405779E0`, Reach
    /// `0x14027AF50`: the physical portal's back and front clusters'
    /// rooms).
    pub fn apply_audibility(&mut self, row: &AudibilityRow, portal_maps: &[(BspIndex, Arc<[i16]>)]) -> Result<(), String> {
        if !row.sizes_agree() {
            return Err(format!("block sizes disagree with {} rooms and {} doors", row.room_count, row.door_count));
        }
        let mut room_of: HashMap<ClusterReference, usize> = HashMap::new();
        for b in &self.bsps {
            let Some(&(first, count)) = row.room_spans.get(usize::from(b.index)) else { return Err(format!("BSP {} has no room span", b.index)) };
            let clusters = b.cluster_count();
            if usize::try_from(count).ok() != Some(clusters) || first < 0 {
                return Err(format!("BSP {} has {clusters} clusters, the row {count}", b.index));
            }
            for cluster in 0..clusters {
                let room = row.room_indices.get(first as usize + cluster).copied().unwrap_or(-1);
                let Ok(room) = usize::try_from(room) else { return Err(format!("BSP {} cluster {cluster} has no room", b.index)) };
                if room >= row.room_count {
                    return Err(format!("BSP {} cluster {cluster} names room {room} of {}", b.index, row.room_count));
                }
                let Ok(cluster) = u16::try_from(cluster) else { break };
                room_of.insert(ClusterReference { bsp: b.index, cluster }, room);
            }
        }
        for b in &self.bsps {
            for (p, portal) in b.portals.iter().enumerate() {
                let side = |c: u16| room_of.get(&ClusterReference { bsp: b.index, cluster: c }).copied();
                if let (Some(back), Some(front)) = (side(portal.back), side(portal.front))
                    && row.code(back, front) != Some(0)
                {
                    return Err(format!("BSP {} portal {p} joins rooms {back} and {front} at a non-zero distance", b.index));
                }
            }
        }
        // Each room is named by its first cluster in BSP, then cluster order.
        let mut roots: Vec<Option<ClusterReference>> = vec![None; row.room_count];
        let mut ordered: Vec<(&ClusterReference, &usize)> = room_of.iter().collect();
        ordered.sort_by_key(|&(c, _)| (c.bsp, c.cluster));
        for &(c, r) in &ordered {
            roots[*r].get_or_insert(*c);
        }
        let rooms: HashMap<ClusterReference, ClusterReference> = ordered.iter().filter_map(|&(c, r)| roots[*r].filter(|root| root != c).map(|root| (*c, root))).collect();
        let root_rooms: HashMap<ClusterReference, usize> = roots.iter().enumerate().filter_map(|(r, c)| (*c).map(|c| (c, r))).collect();
        let mut doors = Vec::new();
        for d in 0..row.door_count {
            let Some((bsp, game_portal)) = row.door_game_portal(d) else { continue };
            let side = |k: usize| (0..row.room_count).filter(|&r| row.door_side_has(d, k, r)).filter_map(|r| roots[r]).collect::<Vec<_>>();
            let candidates: Vec<ClusterReference> = (0..row.room_count).filter(|&r| row.room_lists_door(r, d)).filter_map(|r| roots[r]).collect();
            if candidates.is_empty() {
                // No listener room visits it.
                continue;
            }
            let near_clusters = portal_maps
                .iter()
                .find(|(of, _)| *of == bsp)
                .and_then(|(_, map)| map.get(usize::from(game_portal)))
                .and_then(|&p| usize::try_from(p).ok())
                .and_then(|p| self.bsp(bsp)?.portals.get(p))
                .and_then(|portal| {
                    let clusters = [portal.back, portal.front].map(|cluster| ClusterReference { bsp, cluster });
                    clusters.iter().all(|c| room_of.contains_key(c)).then_some(clusters)
                });
            doors.push(DoorOccluder { bsp, game_portal, sides: [side(0), side(1)], candidates, near_clusters });
        }
        self.rooms = rooms;
        self.doors = doors;
        self.room_distances = Some(Box::new(AudibilityDistances { rooms: root_rooms, row: row.clone() }));
        self.invalidate();
        Ok(())
    }

    /// Set a door slot's live value directly (`0..=1`; see
    /// [`door_occlusion_from_word`]), for a host that computes it itself.
    /// Clears the cache. A machine's own update is
    /// [`Self::set_machine_position`].
    pub fn set_door_occlusion(&self, bsp: BspIndex, game_portal: u16, occlusion: f32) {
        if let Ok(mut live) = self.live.lock() {
            live.doors.insert((bsp, game_portal), unit(occlusion));
            live.cache.clear();
        }
    }

    /// A machine's device position this step (`0` closed … `1` open, before
    /// `position reversed`, as the pose takes it). The host calls this for
    /// every machine that moves: the same position drives the picture and
    /// the sound (h3-moving.md "Baboon"). Every machine's own update does it
    /// in the games (Halo 3 Sapien `0x1409B4050`, ODST `0x140A69F70`, Reach
    /// `0x1411337C0`, Halo 4 `0x1412D7100`, H2AMP `0x1412CC200`).
    ///
    /// - Halo 3 on: every [`DoorDevice`] of the machine writes its game
    ///   portals' slots with [`door_occlusion_from_position`] (H3
    ///   `0x1803A59F4`, Reach `0x140DDD940`), whether or not the portal is
    ///   active: the sound word follows position, not activation
    ///   (h3-zone-doors.md: an open request at zero travel stays fully
    ///   closed). Whether the portal lets anything through at all is the
    ///   level's own portal state. The cached pairs are worked out again
    ///   only when a slot changed.
    /// - Halo CE: nothing here. The door itself stands in the ray
    ///   ([`Self::set_object_colliders`]).
    /// - Halo 2: nothing here. Its doors only place their own impulses, by
    ///   the map the activation made.
    pub fn set_machine_position(&self, game: GameId, object: ObjectIndex, position: f32) {
        match game {
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => {}
            GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => return,
        }
        let position = if position.is_finite() { position.clamp(0.0, 1.0) } else { 0.0 };
        let Ok(mut live) = self.live.lock() else { return };
        let mut changed = false;
        for device in self.devices.iter().filter(|d| d.created == Some(object)) {
            let value = door_occlusion_from_position(game, device.occlusion_bounds, position);
            for game_portal in device.game_portals.clone() {
                changed |= live.doors.insert((device.bsp, game_portal), value) != Some(value);
            }
        }
        if changed {
            live.cache.clear();
        }
    }

    /// Release the absent machines' sound slots without waiting for a plan
    /// rebuild. Deleted doors leave zero loss (ODST `0x140A69860`, Halo 4
    /// `0x1412D7D90`, H2AMP `0x1412CCF90`), independent of their open-position
    /// occlusion bound. The level handles portal activity.
    pub(super) fn release_machine_portals(&self, objects: &[ObjectIndex]) {
        if objects.is_empty() {
            return;
        }
        let Ok(mut live) = self.live.lock() else { return };
        let mut changed = false;
        for device in self.devices.iter().filter(|device| device.created.is_some_and(|object| objects.contains(&object))) {
            for game_portal in device.game_portals.clone() {
                changed |= live.doors.insert((device.bsp, game_portal), 0.0) != Some(0.0);
            }
        }
        if changed {
            live.cache.clear();
        }
    }

    /// Forget every cached result (a zone or door change the host made
    /// another way).
    pub fn invalidate(&self) {
        if let Ok(mut live) = self.live.lock() {
            live.cache.clear();
        }
    }

    /// The direct and room loss controls between `listener` and `source`
    /// for `game`, each `0..=1` (see the module docs and
    /// [`ObstructionDetail::losses`]): `(obstruction, occlusion)` in
    /// [`crate::sound::sound_commands::VoiceSpatial`]'s terms.
    /// `source_radius` is the source's radius in world units (Reach
    /// shortens the ray by it; others ignore it). Halo CE's refusal (an
    /// obstruction of exactly 1) is not visible here: test
    /// [`classic_refuses`] on [`Self::obstruct_detail`].
    pub fn obstruct(&self, game: GameId, listener: [f32; 3], source: [f32; 3], source_radius: f32) -> (f32, f32) {
        self.obstruct_detail(game, listener, source, source_radius).losses()
    }

    /// The three inputs between `listener` and `source` (cached), with no
    /// ignored object ([`Self::obstruct_query`]).
    pub fn obstruct_detail(&self, game: GameId, listener: [f32; 3], source: [f32; 3], source_radius: f32) -> ObstructionDetail {
        self.obstruct_query(game, listener, source, &ObstructionQuery { source_radius, ..ObstructionQuery::default() }).detail
    }

    /// The three inputs between `listener` and `source` and the forward
    /// ray's first hit (memoized on the exact positions and radius, policy,
    /// ignored object, object pose and instance membership). The object query only
    /// changes the ray obstruction; rooms, exclusion and doors come from the
    /// structure (reach-dispatch.md "Preview decision").
    pub fn obstruct_query(&self, game: GameId, listener: [f32; 3], source: [f32; 3], query: &ObstructionQuery) -> ObstructionResult {
        let rules = SoundRules::of(game);
        if self.bsps.is_empty() || !(rules.ray_obstruction || rules.room_propagation) {
            return ObstructionResult::default();
        }
        let radius = if query.source_radius.is_finite() { query.source_radius.max(0.0) } else { 0.0 };
        let (key, snapshot) = match self.live.lock() {
            Ok(live) => {
                let key = CacheKey {
                    game,
                    listener: exact(listener),
                    source: exact(source),
                    radius: radius.to_bits(),
                    policy: live.policy,
                    ignore: query.ignore_object,
                    huge_transmission: query.huge_transmission,
                    ignore_position: query.ignore_position,
                    source_cluster: query.source_cluster,
                    listener_cluster: query.listener_cluster,
                    objects_generation: live.objects_generation,
                    membership_generation: live.membership_generation,
                };
                if let Some(hit) = live.cache.get(&key) {
                    return *hit;
                }
                let snapshot = Snapshot { doors: live.doors.clone(), policy: live.policy, objects: live.objects.clone(), membership: live.membership.clone() };
                (Some(key), snapshot)
            }
            Err(_) => (None, Snapshot::default()),
        };
        let result = self.compute(game, listener, source, radius, query, &snapshot);
        if let Some(key) = key
            && let Ok(mut live) = self.live.lock()
        {
            if live.cache.len() >= MAXIMUM_CACHED_PAIRS {
                live.cache.clear();
            }
            live.cache.insert(key, result);
        }
        result
    }

    /// The uncached computation (Ares `game_sound_calculate_obstruction_internal`
    /// → `compute_structure_obstruction`; H3 `0x18017D140`, ODST
    /// `0x1405773C0`, Halo 2 `0x4EFE80`).
    fn compute(&self, game: GameId, listener: [f32; 3], source: [f32; 3], radius: f32, query: &ObstructionQuery, snap: &Snapshot) -> ObstructionResult {
        let rules = SoundRules::of(game);
        let ignore = query.ignore_object;
        let mut out = ObstructionResult::default();
        if !finite(listener) || !finite(source) {
            return out;
        }
        if game == GameId::HaloCe {
            out.detail = self.classic_ce(listener, source, query, snap);
            return out;
        }
        if rules.classic_obstruction {
            // Halo 2 (`0x4EFE80`): a large entry (+71) casts no ray. An
            // entry with +68 set (an unspatialized source with a valid
            // cluster, `0x4337F0` writes `0x01010001` at +68: ignore
            // position, ignore objects, large) skips the cluster path too:
            // its obstruction stays 0. Its room step (exclusion 0, occlusion
            // the source cluster's door value `0x4EFE20`) has no counterpart
            // here: this model gives Halo 2 no exclusion or door occlusion.
            if query.ignore_position {
                return out;
            }
            if query.huge_transmission
                && let Some(path) = self.h2_cluster_path_obstruction_at(listener, source, query.listener_cluster, query.source_cluster)
            {
                out.detail.obstruction = path;
                return out;
            }
            // Every other source casts every update, whatever the
            // clusters; so does a large one this model cannot place (no
            // cluster or no distance), as before.
            (out.detail.obstruction, out.first_hit) = self.ray_obstruction(game, listener, source, radius, ignore, snap);
            return out;
        }
        let large_engine = matches!(game, GameId::Halo3 | GameId::Halo3Odst);
        // The unspatialized entry (`0x01010001` at +0x4A) is large too.
        let ignore_position = large_engine && query.ignore_position;
        let large = large_engine && (query.huge_transmission || ignore_position);
        // Rooms locate on the structure alone: the object query is not
        // room routing. Both ends are the game's locations where the caller
        // has them (the listener's `+0x10`, the entry's `+0x48`), else the
        // clusters at the two points; an entry that ignores its position has
        // no point to look up.
        let at_listener = query.listener_cluster.or_else(|| self.locate(listener));
        let at_source = if ignore_position { query.source_cluster } else { query.source_cluster.or_else(|| self.locate(source)) };
        // `locations_equal`: one cluster (or both outside every BSP) runs
        // nothing — in Halo 3 (`0x18017D140` compares `[listener+0x10]` with
        // `[entry+0x48]`) and, as before, the later titles. ODST
        // (`0x1405773C0`, and its caller `0x1405779E0`, which matches only
        // the listener index) has no such early-out: a same-cluster source
        // still runs the ray path (research_w9 §1 step 0).
        if at_listener == at_source && game != GameId::Halo3Odst {
            return out;
        }
        if rules.ray_obstruction {
            if large {
                // The forward ray is cast even for a large source (step 1;
                // the unspatialized entry's point is the origin, H3 zeroes
                // it), with no reverse ray and no interior end points.
                let end = if ignore_position { [0.0; 3] } else { source };
                let direction = minus(end, listener);
                let hit = if length(direction) > DEGENERATE_LENGTH { self.first_hit(listener, direction, RayMask::Structure, None, snap) } else { None };
                out.first_hit = hit;
                out.detail.obstruction = self.large_source_obstruction(listener, source, at_listener, at_source, ignore_position, hit.is_some());
            } else {
                (out.detail.obstruction, out.first_hit) = self.ray_obstruction(game, listener, source, radius, ignore, snap);
            }
        }
        if !rules.room_propagation {
            return out;
        }
        let (Some(l), Some(s)) = (at_listener, at_source) else { return out };
        let (listener_room, source_room) = (self.room(l), self.room(s));
        if listener_room == source_room {
            return out;
        }
        let door = self.door_occlusion(game, listener_room, source_room, &snap.doors);
        if ignore_position {
            // Step 4, `ignore_position`: exclusion 0 and the source room's
            // maximum door occlusion (`room_occlusions[room(source)]`, ODST
            // `0x140577360`); no portal propagation, no exclusion term.
            out.detail.exclusion = 0.0;
            out.detail.door_occlusion = door;
            return out;
        }
        match self.nearest_listener_portal(l, listener) {
            Some(portal) if portal.radius > DEGENERATE_LENGTH => {
                let d = portal.disc_distance(source);
                out.detail.exclusion = unit(1.0 - 1.0 / (1.0 + d / portal.radius));
                out.detail.door_occlusion = door;
            }
            // No valid closest portal (or a degenerate radius, which the
            // research says never to divide by): exclusion 1, occlusion 0.
            _ => {
                out.detail.exclusion = 1.0;
                out.detail.door_occlusion = 0.0;
            }
        }
        if l.bsp == s.bsp
            && let (Some(a), Some(b)) = (self.sound_cluster(l), self.sound_cluster(s))
            && a == b
        {
            out.detail.exclusion = 0.0;
        }
        out
    }

    /// The large-source structure obstruction of Halo 3 and ODST
    /// (`0x18017D140` / `0x1405773C0` step 2; Ares
    /// `game_sound_transmission.cpp:306–420`): when the entry keeps its
    /// position, the clusters differ and an audibility row is present,
    /// `s = 1 − direct / max(direct + path, 0.001)`, plus 0.5 when the
    /// forward ray hit (collision `material_index != NONE`, result word
    /// `+0x60`), then the dead band `s < 0.1 → 0, else s − 0.1` (constants
    /// `0x180846B30` = 0.1, `0x1808475EC` = −0.1). There is no rescale and
    /// no upper clamp: the result reaches 1.4. `path` is the room distance
    /// (`0x18017CB70` / ODST `0x140579EF0`: the same room 0, the row's
    /// decoded byte otherwise, 0 when the row has no such pair). Anything
    /// else gives 0.
    fn large_source_obstruction(&self, listener: [f32; 3], source: [f32; 3], at_listener: Option<ClusterReference>, at_source: Option<ClusterReference>, ignore_position: bool, hit: bool) -> f32 {
        if ignore_position || at_listener == at_source {
            return 0.0;
        }
        let Some(distances) = self.room_distances.as_ref() else { return 0.0 };
        let path = match (at_listener, at_source) {
            (Some(l), Some(s)) => distances.distance(self.room(l), self.room(s)).unwrap_or(0.0),
            _ => 0.0,
        };
        large_source_formula(length(minus(source, listener)), path, hit)
    }

    /// The obstruction ray (see the module table) and its first hit.
    /// Listener → source; Reach stops `radius` short of the source and
    /// skips the rays when the listener is within it, and takes its mask
    /// and reverse from the [`ObstructionPolicy`] (`0x14027A7F0`); the other
    /// titles cast `0x801` with the ordinary reverse.
    fn ray_obstruction(&self, game: GameId, listener: [f32; 3], source: [f32; 3], radius: f32, ignore: Option<ObjectIndex>, snap: &Snapshot) -> (f32, Option<ObstructionHit>) {
        let mut end = source;
        if SoundRules::of(game).shortens_by_source_radius && radius > DEGENERATE_LENGTH {
            let along = minus(source, listener);
            let distance = length(along);
            if distance <= radius {
                return (0.0, None);
            }
            let keep = (distance - radius) / distance;
            end = [listener[0] + along[0] * keep, listener[1] + along[1] * keep, listener[2] + along[2] * keep];
        }
        let direction = minus(end, listener);
        if length(direction) <= DEGENERATE_LENGTH {
            return (0.0, None);
        }
        let reach = game == GameId::HaloReach;
        let mask = if reach && snap.policy.wide_mask { RayMask::Wide } else { RayMask::Structure };
        let Some(forward) = self.first_hit(listener, direction, mask, ignore, snap) else { return (0.0, None) };
        let reverse = [-direction[0], -direction[1], -direction[2]];
        let o = if reach && snap.policy.targeted_reverse {
            let targeted = self.targeted_exit(&forward, end, reverse, ignore, snap);
            // Only a successful targeted query is followed by the reverse
            // `0x801` structure ray (`0x14027AAB4`).
            let structure = targeted.and_then(|_| self.structure_first_hit(end, reverse, 1.0)).map(|h| 1.0 - h.t);
            targeted_obstruction(forward.t, targeted, structure)
        } else {
            ordinary_obstruction(forward.t, self.first_hit(end, reverse, mask, ignore, snap).map(|h| h.t))
        };
        (o, Some(forward))
    }

    /// The nearest hit of `p + t·v` (`t` in `[0, 1]`) for `mask`
    /// (dispatcher `0x14041B960`): the structure kernel (`0x1404BBB30`),
    /// then, for the wide mask, the registered instances (`0x14041D780`)
    /// and the objects (`0x14045B8A0` → `0x14041E330`), a strictly closer
    /// hit replacing the one so far. `ignore` is passed through by the
    /// object query.
    fn first_hit(&self, p: [f32; 3], v: [f32; 3], mask: RayMask, ignore: Option<ObjectIndex>, snap: &Snapshot) -> Option<ObstructionHit> {
        let mut best = self.structure_first_hit(p, v, 1.0);
        if mask == RayMask::Wide {
            if let Some(hit) = self.instance_first_hit(p, v, best.map_or(1.0, |h| h.t), snap) {
                best = Some(hit);
            }
            if let Some(objects) = snap.objects.as_ref()
                && let Some(hit) = objects_first_hit(&**objects, p, v, reach_obstruction_object_kinds(), ignore, None)
                && best.is_none_or(|b| hit.t < b.t)
            {
                best = Some(ObstructionHit { t: hit.t, kind: ObstructionHitKind::Object { object: hit.object } });
            }
        }
        best
    }

    /// The structure's nearest front-face hit nearer than `limit`, with
    /// its BSP. The open seams are passed: both of Reach's casts give the
    /// structure kernels the table of materials (Sapien `0x140455163` →
    /// `0x1404F4950`, `0x140453575` → `0x1404F4720`).
    fn structure_first_hit(&self, p: [f32; 3], v: [f32; 3], limit: f32) -> Option<ObstructionHit> {
        let point = RealPoint3d { x: p[0], y: p[1], z: p[2] };
        let vector = RealVector3d { i: v[0], j: v[1], k: v[2] };
        let flags = CollisionTestFlags::front_facing();
        let mut best: Option<ObstructionHit> = None;
        for b in &self.bsps {
            let limit = best.map_or(limit, |h| h.t);
            if let Some(hit) = b.collision.structure_test_vector(point, vector, limit, flags)
                && best.is_none_or(|h| hit.t < h.t)
            {
                best = Some(ObstructionHit { t: hit.t, kind: ObstructionHitKind::Structure { bsp: b.index } });
            }
        }
        best
    }

    /// The nearest registered instance hit nearer than `limit`, each
    /// placement in its own space through the compact kernel `0x1404BBD20`
    /// with the closest fraction so far (reach-instances.md). Per BSP, a
    /// keyed index gives the placements the segment's `(cluster,
    /// supernode, internal node)` keys reach, in walk order, each with its
    /// owning BSP ([`InstanceIndex::segment_candidates`]); an index without
    /// keys gives every member, ascending. A placement is tested once per
    /// query (`0x14045FAA0`).
    fn instance_first_hit(&self, p: [f32; 3], v: [f32; 3], limit: f32, snap: &Snapshot) -> Option<ObstructionHit> {
        let mut best: Option<ObstructionHit> = None;
        let mut best_t = limit;
        let mut tested: HashSet<(BspIndex, u16)> = HashSet::new();
        for b in &self.bsps {
            let index = snap.index(b);
            let candidates: Vec<(BspIndex, u16)> = if index.is_keyed() {
                index.segment_candidates(&b.collision.structure, &b.collision.leaf_clusters, p, v, limit.min(1.0))
            } else {
                index.members.iter().map(|&placement| (b.index, placement)).collect()
            };
            for (bsp, placement) in candidates {
                if !tested.insert((bsp, placement)) {
                    continue;
                }
                let Some(owner) = self.bsp(bsp) else { continue };
                let Some(inst) = owner.instance(placement) else { continue };
                if let Some(t) = test_instance(&owner.collision.instances, inst, p, v, best_t)
                    && t < best_t
                {
                    best_t = t;
                    best = Some(ObstructionHit { t, kind: ObstructionHitKind::Instance { bsp, placement } });
                }
            }
        }
        best
    }

    /// The targeted reverse query on the forward hit (`0x14041C720`), from
    /// `end` back along `reverse`; its exit in forward coordinates. An
    /// object: that object's model alone. An instance: that (BSP,
    /// placement) alone (`0x14041D4D0` → `0x14041D780`, no second search).
    /// The structure: the reversed segment with the upper word and the
    /// instanced-geometry bit cleared (`0x6821`), the structure alone.
    fn targeted_exit(&self, forward: &ObstructionHit, end: [f32; 3], reverse: [f32; 3], ignore: Option<ObjectIndex>, snap: &Snapshot) -> Option<f32> {
        let back = match forward.kind {
            ObstructionHitKind::Structure { .. } => self.structure_first_hit(end, reverse, 1.0)?.t,
            ObstructionHitKind::Instance { bsp, placement } => {
                let b = self.bsp(bsp)?;
                test_instance(&b.collision.instances, b.instance(placement)?, end, reverse, 1.0)?
            }
            ObstructionHitKind::Object { object } => objects_first_hit(&**snap.objects.as_ref()?, end, reverse, reach_obstruction_object_kinds(), ignore, Some(object))?.t,
        };
        Some(1.0 - back)
    }

    /// Halo CE's obstruction (`haloce_mcc_tag_test` `0x879930`, Sapien
    /// `0x40C310`; see the module docs). The detail carries CE's two
    /// controls: `obstruction` (source +60, the EAX buffer obstruction of
    /// `0x88AB30`) and its occlusion (+56, EAX buffer occlusion, which acts
    /// on the direct and the room path alike) as `door_occlusion`, so
    /// [`ObstructionDetail::losses`] gives `direct = 1 − (1 − occlusion)(1 −
    /// obstruction)`, `room = occlusion`. Without PAS bytes (not read, or
    /// another size) it reports zero, and refuses nothing.
    fn classic_ce(&self, listener: [f32; 3], source: [f32; 3], query: &ObstructionQuery, snap: &Snapshot) -> ObstructionDetail {
        if self.bsps.iter().all(|b| b.sound_pas.is_none()) {
            return ObstructionDetail::default();
        }
        let mut occlusion = CE_DEFAULT_OCCLUSION;
        let mut obstruction = CE_DEFAULT_OBSTRUCTION;
        // Both locations valid (`listener +16`, `source +52` not NONE), in
        // the one active BSP.
        let listener_cluster = query.listener_cluster.or_else(|| self.locate(listener));
        let source_cluster = query.source_cluster.or_else(|| self.locate(source));
        if let (Some(l), Some(s)) = (listener_cluster, source_cluster)
            && l.bsp == s.bsp
            && let Some(b) = self.bsp(l.bsp)
        {
            let Some(byte) = b.sound_pas_byte(l.cluster, s.cluster) else { return ObstructionDetail::default() };
            let pas = f32::from(byte & 0x7F) * 256.0 / 127.0;
            if pas < CE_PAS_CUTOFF {
                let visible = b.pvs.as_ref().and_then(|p| p.test(l.cluster, s.cluster, false)).unwrap_or(false);
                if visible {
                    occlusion = CE_VISIBLE_OCCLUSION;
                    if !self.classic_ce_ray_hits(listener, source, snap) {
                        occlusion = 0.0;
                        obstruction = 0.0;
                    }
                }
                if occlusion != 0.0 {
                    let d = length(minus(source, listener));
                    let v = (1.0 - d / (pas + d)) * 1.4;
                    // `v >= 0` is false for a NaN (`d = pas = 0`).
                    obstruction = if v >= 0.0 { v.min(1.0) } else { 0.0 };
                }
            }
        }
        ObstructionDetail { obstruction, exclusion: 0.0, door_occlusion: occlusion }
    }

    /// Whether Halo CE's ray camera → source (flags `0xC0E1`) hits: the
    /// structure's front faces, the water plane of the cluster the ray ends
    /// in, then the scenery and machines as they stand now
    /// ([`Self::set_object_colliders`]). The game asks only for a hit, not
    /// where.
    fn classic_ce_ray_hits(&self, listener: [f32; 3], source: [f32; 3], snap: &Snapshot) -> bool {
        let direction = minus(source, listener);
        if length(direction) <= DEGENERATE_LENGTH {
            return false;
        }
        if self.test_vector(listener, direction).is_some() || self.water_blocks(listener, source, direction) {
            return true;
        }
        let kinds = ObjectKinds::of(ObjectType::Scenery).union(ObjectKinds::of(ObjectType::Machine));
        SoundRules::of(GameId::HaloCe).objects_block && snap.objects.as_ref().is_some_and(|objects| objects.test_vector(listener, direction, kinds).is_some())
    }

    /// Whether water stands between `listener` and `source`: the ray's media
    /// test (flag `0x40`), which asks the fog region of the last cluster the
    /// ray entered. It runs after the structure test, and for a ray no
    /// structure stopped that is the cluster at its end.
    fn water_blocks(&self, listener: [f32; 3], source: [f32; 3], direction: [f32; 3]) -> bool {
        let Some(media) = self.inputs.as_ref().and_then(|inputs| inputs.media.as_ref()) else { return false };
        self.locate(source).is_some_and(|cluster| media.first_hit(cluster, listener, direction).is_some())
    }

    /// Halo 2's cluster path, which replaces the obstruction ray for a
    /// source whose class is flagged `use huge transmission` (class flags
    /// `0x40`) or whose definition has flag `0x20` (`halo2_tag_test`
    /// `0x4337F0` sets entry +71 from either; `0x4EFE80`,
    /// `game_sound_transmission.cpp`): with `d` the listener → source
    /// distance and `path` the BSP's cluster distance between the two
    /// clusters ([`ObstructionBsp::h2_cluster_distance`], `0x52BA50`),
    /// obstruction `1 − d/max(d + path, 0.001)`; one cluster gives 0.
    ///
    /// `None` when the game would not evaluate it here: the listener
    /// outside every cluster (`0x4F0640` skips the source), the source
    /// outside every cluster or in another BSP (Halo 2 has one structure
    /// BSP loaded), or no distance for the pair. Not cached.
    ///
    /// Entry +68 (traced in `0x4337F0` and `0x4EFE80`): `ignore_position`.
    /// The builder writes the dword `0x01010001` at +68 for an unspatialized
    /// source (spatialization mode none, no flag `0x4`) with source flag
    /// `0x1000` whose sound BSP is the loaded one: +68 ignore position, +69
    /// no interior points, +70 ignore objects, +71 large; its point is the
    /// global origin and its cluster the sound's. `0x4EFE80`'s large branch
    /// then skips this path (obstruction 0), and its room step sets
    /// exclusion 0 and occlusion to the source cluster's door value
    /// (`0x4EFE20`). [`ObstructionWorld::obstruct_query`] applies it from
    /// [`ObstructionQuery::ignore_position`].
    ///
    /// [`Self::obstruct_query`] takes this path instead of the ray for a
    /// query with [`ObstructionQuery::huge_transmission`] (the class and
    /// definition flags are the caller's inputs); where it gives `None` the
    /// ray stands.
    pub fn h2_cluster_path_obstruction(&self, listener: [f32; 3], source: [f32; 3]) -> Option<f32> {
        self.h2_cluster_path_obstruction_at(listener, source, None, None)
    }

    /// [`Self::h2_cluster_path_obstruction`] with the locations the game
    /// holds for the two ends; `None` for one finds it at its point.
    fn h2_cluster_path_obstruction_at(&self, listener: [f32; 3], source: [f32; 3], at_listener: Option<ClusterReference>, at_source: Option<ClusterReference>) -> Option<f32> {
        if !finite(listener) || !finite(source) {
            return None;
        }
        let l = at_listener.or_else(|| self.locate(listener))?;
        let s = at_source.or_else(|| self.locate(source))?;
        if l == s {
            return Some(0.0);
        }
        let path = self.h2_cluster_distance_between(l, s)?;
        let distance = length(minus(source, listener));
        Some(1.0 - distance / (distance + path).max(0.001))
    }

    /// `collision_test_vector` with the structure and front-facing bits: the
    /// nearest hit fraction over the active BSPs' structures.
    fn test_vector(&self, p: [f32; 3], v: [f32; 3]) -> Option<f32> {
        self.structure_first_hit(p, v, 1.0).map(|h| h.t)
    }

    /// The cluster holding `p`: the first active BSP with a leaf there, and
    /// that leaf's cluster (`scenario_cluster_reference_from_point`; see
    /// [`crate::physics::collisions::LevelCollision::leaf_at`]).
    pub fn locate(&self, p: [f32; 3]) -> Option<ClusterReference> {
        let point = RealPoint3d { x: p[0], y: p[1], z: p[2] };
        let (b, leaf) = self.bsps.iter().find_map(|b| b.collision.structure.bsp3d_test_point(point).map(|leaf| (b, leaf)))?;
        Some(ClusterReference { bsp: b.index, cluster: b.collision.cluster_of_leaf(leaf)? })
    }

    /// Halo 2: the cluster a root object connects to the map in, from its
    /// bounding sphere (`center`, `radius`) and its origin.
    ///
    /// - The center's cluster ([`Self::locate`]; `0x411240` of object
    ///   `+64`).
    /// - `creating` (`object_new` `0x870DF0` → `0x86E9E0`, the placement's
    ///   location, which no scenario placement presets: `0x8E5620`):
    ///   outside every cluster, the first leaf the sphere reaches
    ///   ([`crate::physics::collision_bsp::CollisionBspModel::sphere_leaves`],
    ///   `0x600760`) when that leaf has a cluster.
    /// - Else the origin's cluster (`+100`; `0x86E9E0`, and
    ///   `object_connect_to_map` `0x8733E0` itself on a reconnect).
    ///
    /// `None` outside every cluster.
    pub fn h2_object_location(&self, center: [f32; 3], radius: f32, origin: [f32; 3], creating: bool) -> Option<ClusterReference> {
        if let Some(cluster) = self.locate(center) {
            return Some(cluster);
        }
        let point = RealPoint3d { x: center[0], y: center[1], z: center[2] };
        if creating
            && let Some((b, leaf)) = self.bsps.iter().find_map(|b| b.collision.structure.sphere_leaves(point, radius).first().map(|&leaf| (b, leaf)))
            && let Some(cluster) = b.collision.cluster_of_leaf(leaf)
        {
            return Some(ClusterReference { bsp: b.index, cluster });
        }
        self.locate(origin)
    }

    /// The cluster a placed root object of `game` is located in, by its
    /// title's rule ([`object_stored_location`]; Halo 2 has its own,
    /// [`Self::h2_object_location`]). An object being created is also looked
    /// for where its sphere touches the structure, in the titles that do so
    /// ([`ObjectLocationRetry::finds_by_contact`]).
    pub(super) fn object_location(&self, game: GameId, sphere: &BoundingSphere, position: [f32; 3], creating: bool) -> Option<ClusterReference> {
        let retry = ObjectLocationRetry::for_game(game);
        let contact = |center: [f32; 3], radius: f32| structure_contact_cluster(self.bsps.iter().map(|b| (b.index, &*b.collision.structure, &b.collision.leaf_clusters[..])), center, radius);
        let contact: Option<&dyn Fn([f32; 3], f32) -> Option<ClusterReference>> = if creating && retry.finds_by_contact() { Some(&contact) } else { None };
        object_stored_location(retry, contact, &|p| self.locate(p), sphere, position)
    }

    /// Halo 2's cluster distance between `a` and `b` (`halo2_tag_test`
    /// `0x450C20` → `0x52BA50`, [`ObstructionBsp::h2_cluster_distance`]):
    /// zero for one cluster; `None` across BSPs (Halo 2 has one structure
    /// BSP loaded) or where the BSP has no distance source.
    pub fn h2_cluster_distance_between(&self, a: ClusterReference, b: ClusterReference) -> Option<f32> {
        if a.bsp != b.bsp {
            return None;
        }
        if a.cluster == b.cluster {
            return Some(0.0);
        }
        self.bsp(a.bsp)?.h2_cluster_distance(a.cluster, b.cluster)
    }

    /// Whether any active BSP has Halo 2 cluster distances
    /// ([`ObstructionBsp::h2_cluster_distances`]): what the Halo 2 cluster
    /// audibility tests need.
    pub fn has_h2_cluster_distances(&self) -> bool {
        self.bsps.iter().any(|b| b.h2_cluster_distances.is_some())
    }

    /// A cluster's room: its seam set's root, else itself.
    pub fn room(&self, c: ClusterReference) -> ClusterReference {
        self.rooms.get(&c).copied().unwrap_or(c)
    }

    fn bsp(&self, index: BspIndex) -> Option<&ObstructionBsp> {
        self.bsps.binary_search_by_key(&index, |b| b.index).ok().map(|i| &self.bsps[i])
    }

    fn sound_cluster(&self, c: ClusterReference) -> Option<i32> {
        self.bsp(c.bsp)?.sound_clusters.get(usize::from(c.cluster)).copied()
    }

    /// The listener's nearest portal by distance to its center over the
    /// listener cluster's (and seam neighbors') portal lists, updating on a
    /// strict improvement (H3 `0x18015C88C`; Ares
    /// `game_sound_find_closest_portal`).
    fn nearest_listener_portal(&self, c: ClusterReference, listener: [f32; 3]) -> Option<SoundPortal> {
        let own = [c];
        let candidates = self.seam_neighbours.get(&c).map(Vec::as_slice).unwrap_or(&own);
        let mut best: Option<(f32, SoundPortal)> = None;
        for candidate in candidates {
            let Some(b) = self.bsp(candidate.bsp) else { continue };
            let Some(list) = b.cluster_portals.get(usize::from(candidate.cluster)) else { continue };
            for &p in list {
                let Some(portal) = b.portals.get(usize::from(p)) else { continue };
                let d = length(minus(listener, portal.centroid));
                if best.as_ref().is_none_or(|(bd, _)| d < *bd) {
                    best = Some((d, *portal));
                }
            }
        }
        best.map(|(_, p)| p)
    }

    /// The largest live door value over the doors with the listener's room
    /// on one side and the source's room on the other (Ares
    /// `game_sound_calculate_obstruction_internal`: the listener room in
    /// side 0's set selects side 1, else side 1's selects side 0; the
    /// listener's own room is never a target; the maximum, not a sum).
    /// ODST and Reach also require `2·D(L,S) ≥ D(L,A) + D(B,S)` when the
    /// distances are known (equality passes; acoustic-dsp.md "Door masks
    /// and the detour rule").
    fn door_occlusion(&self, game: GameId, listener_room: ClusterReference, source_room: ClusterReference, values: &HashMap<(BspIndex, u16), f32>) -> f32 {
        let mut best = 0.0f32;
        for door in &self.doors {
            if !door.candidates.is_empty() && !door.candidates.contains(&listener_room) {
                continue;
            }
            let side = if door.sides[0].contains(&listener_room) {
                1
            } else if door.sides[1].contains(&listener_room) {
                0
            } else {
                continue;
            };
            if source_room == listener_room || !door.sides[side].contains(&source_room) {
                continue;
            }
            if matches!(game, GameId::Halo3Odst | GameId::HaloReach)
                && let (Some([a, b]), Some(distances)) = (door.near_clusters, self.room_distances.as_ref())
            {
                let (a, b) = if side == 1 { (self.room(a), self.room(b)) } else { (self.room(b), self.room(a)) };
                if let (Some(ls), Some(la), Some(bs)) = (distances.distance(listener_room, source_room), distances.distance(listener_room, a), distances.distance(b, source_room))
                    && 2.0 * ls < la + bs
                {
                    continue;
                }
            }
            let value = values.get(&(door.bsp, door.game_portal)).copied().unwrap_or_else(|| self.unwritten_door_value(game, door.bsp, door.game_portal));
            best = best.max(value);
        }
        unit(best)
    }

    /// A door slot nothing has written: 0 (H3 clears the slots at
    /// activation, `0x1803A56AC`), except Reach's game portals past the BSP's
    /// `game portal to portal map` — occluding portals with no slot, which
    /// read 1 (`reach_tag_test` `0x1401EFBB0` returns NONE, `0x1401F1C90`
    /// then 1.0). Halo 4 and H2AMP were not read: 0.
    fn unwritten_door_value(&self, game: GameId, bsp: BspIndex, game_portal: u16) -> f32 {
        match (game, self.game_portal_counts.get(&bsp)) {
            (GameId::HaloReach, Some(&count)) if usize::from(game_portal) >= count => 1.0,
            _ => 0.0,
        }
    }
}

impl Default for ObstructionWorld {
    fn default() -> Self {
        ObstructionWorld::empty()
    }
}

/// Instance `inst`'s nearest front-face hit of `p + t·v` nearer than
/// `max_t`: its definition's collision in its own space (the sphere first).
fn test_instance(geometry: &InstancedGeometry, inst: &InstanceCollision, p: [f32; 3], v: [f32; 3], max_t: f32) -> Option<f32> {
    let model = geometry.definitions.get(usize::from(inst.definition))?.as_ref()?;
    if inst.radius < 0.0 || !segment_reaches_sphere(p, v, max_t.min(1.0), inst.center, inst.radius) {
        return None;
    }
    let (lp, lv) = to_local(&inst.transform, p, v);
    model.test_vector(lp, lv, max_t, CollisionTestFlags::front_facing()).map(|h| h.t)
}

/// The nearest object hit of `p + t·v` (`t` over the whole segment) of
/// `kinds`, passing through `ignore`; with `want`, only that object counts
/// (the targeted query on one object's model). The collider ignores one
/// object per query, so the walk steps past a skipped hit and ignores it on
/// the next query, at most eight times (a skipped object behind the new
/// start shows only back faces to a front-face test).
fn objects_first_hit(objects: &dyn ObjectColliders, p: [f32; 3], v: [f32; 3], kinds: ObjectKinds, ignore: Option<ObjectIndex>, want: Option<ObjectIndex>) -> Option<ObjectHit> {
    let (mut from, mut skip) = (0.0f32, ignore);
    for _ in 0..8 {
        let rest = 1.0 - from;
        if rest.is_nan() || rest <= 0.0 {
            return None;
        }
        let start = [p[0] + v[0] * from, p[1] + v[1] * from, p[2] + v[2] * from];
        let along = [v[0] * rest, v[1] * rest, v[2] * rest];
        let hit = objects.test_vector_ignoring(start, along, kinds, skip)?;
        let t = from + hit.t * rest;
        if Some(hit.object) != ignore && want.is_none_or(|w| w == hit.object) {
            return Some(ObjectHit { t, ..hit });
        }
        from = t;
        skip = Some(hit.object);
    }
    None
}

/// A position's memo key: its bits (`-0.0` folded into `0.0`, so equal
/// positions share an entry).
fn exact(p: [f32; 3]) -> [u32; 3] {
    p.map(|v| if v == 0.0 { 0 } else { v.to_bits() })
}

fn unit(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

fn finite(p: [f32; 3]) -> bool {
    p.iter().all(|v| v.is_finite())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use blam_tags::math::{RealMatrix4x3, RealPlane3d};

    use crate::physics::bsp2d::Bsp2dRef;
    use crate::physics::collision_bsp::{Bsp3dNodes, CollisionEdge, CollisionLeaf, CollisionSurface};

    const NONE: i32 = -1;

    fn leaf_ref(i: u32) -> i32 {
        (i | 0x8000_0000) as i32
    }

    fn pt(x: f32, y: f32, z: f32) -> RealPoint3d {
        RealPoint3d { x, y, z }
    }

    /// A horizontal slab between `z = bottom` and `z = top` over
    /// `[-10, 10]²`: open above (leaf 0, cluster 0) and below (leaf 1,
    /// cluster 1), solid inside. The top face looks up into leaf 0, the
    /// bottom face down into leaf 1, so a vertical ray meets a front face
    /// from either end.
    fn slab(bottom: f32, top: f32) -> CollisionBspModel {
        let s = 10.0;
        // Top: counter-clockwise seen from above (as the unit floor of
        // `collision_bsp`'s tests). Bottom: counter-clockwise seen from below.
        let vertices = vec![
            pt(-s, -s, top),
            pt(s, -s, top),
            pt(s, s, top),
            pt(-s, s, top),
            pt(-s, -s, bottom),
            pt(-s, s, bottom),
            pt(s, s, bottom),
            pt(s, -s, bottom),
        ];
        let ring = |first: u32, surface: i32| {
            (0..4u32).map(move |i| CollisionEdge {
                start_vertex: first + i,
                end_vertex: first + (i + 1) % 4,
                forward_edge: first + (i + 1) % 4,
                reverse_edge: 0,
                left_surface: surface,
                right_surface: NONE,
            })
        };
        let edges = ring(0, 0).chain(ring(4, 1)).collect();
        CollisionBspModel {
            planes: vec![RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d: top }, RealPlane3d { i: 0.0, j: 0.0, k: -1.0, d: -bottom }],
            // Node 0 (z = top): front (above) leaf 0, back node 1. Node 1
            // (−z = −bottom): front (below) leaf 1, back solid.
            nodes: Bsp3dNodes::Classic(vec![[0, 1, leaf_ref(0)], [1, NONE, leaf_ref(1)]]),
            supernodes: None,
            leaves: vec![
                CollisionLeaf { flags: 0, bsp2d_reference_count: 1, first_bsp2d_reference: 0 },
                CollisionLeaf { flags: 0, bsp2d_reference_count: 1, first_bsp2d_reference: 1 },
            ],
            bsp2d_refs: vec![Bsp2dRef { plane: 0, node: leaf_ref(0) }, Bsp2dRef { plane: 1, node: leaf_ref(1) }],
            bsp2d_nodes: Vec::new(),
            surfaces: vec![
                CollisionSurface { plane: 0, first_edge: 0, flags: 0, breakable_surface: -1, material: 0 },
                CollisionSurface { plane: 1, first_edge: 4, flags: 0, breakable_surface: -1, material: 0 },
            ],
            edges,
            vertices,
            facing_checked: false,
        }
    }

    /// One BSP: the slab, a portal between the two clusters at the slab's
    /// middle, centroid `(0, 0, mid)`, radius `radius`.
    pub(crate) fn world(bottom: f32, top: f32, radius: f32) -> ObstructionWorld {
        let portal = SoundPortal { back: 1, front: 0, centroid: [0.0, 0.0, 0.5 * (bottom + top)], normal: [0.0, 0.0, 1.0], radius, blocks_sound: false };
        ObstructionWorld::from_bsps(vec![ObstructionBsp {
            index: 0,
            collision: collision(slab(bottom, top), vec![0, 1], InstancedGeometry::default()),
            portals: vec![portal],
            cluster_portals: vec![vec![0], vec![0]],
            sound_clusters: Vec::new(),
            sound_pas: None,
            pvs: None,
            h2_cluster_distances: None,
            instance_index: Arc::default(),
        }])
    }

    fn collision(structure: CollisionBspModel, leaf_clusters: Vec<u16>, instances: InstancedGeometry) -> Arc<BspCollision> {
        Arc::new(BspCollision { structure: Arc::new(structure), leaf_clusters: leaf_clusters.into(), instances, ..BspCollision::default() })
    }

    pub(crate) fn h2_door_test_world() -> ObstructionWorld {
        h2_door_test_world_with_machines(&[(0, 10, 0), (2, 20, 2)])
    }

    pub(crate) fn h2_door_test_world_with_machines(machines: &[(u32, u32, u32)]) -> ObstructionWorld {
        use crate::scenario::scenario::ObjectIdSource;

        let mut w = world(-0.1, 0.1, 100.0);
        w.bsps[0].h2_cluster_distances = far_clusters();
        w.classic_active_structures = vec![(0, Some(TagReference { group: Some(u32::from_be_bytes(*b"sbsp")), path: "bsp".to_owned() }))];
        let mut locations = H2DoorLocations::new(2, Arc::from([0b10u32, 0b01]), vec![0]);
        locations.set_candidates(vec![(0, machines.iter().enumerate().map(|(i, &(object, _, _))| {
            h2_doors::DoorCandidate { datum: i as u32, object: ObjectIndex(object), distance: i as f32 * 0.25, side: 0 }
        }).collect())]);
        w.h2_doors.locations.insert(0, locations);
        w.h2_door_machines = machines.iter().map(|&(object, unique_id, _)| (ObjectIndex(object), H2DoorMachine {
            unique_id,
            source: Some(ObjectIdSource::Editor),
            origin_bsp: None,
            definition: TagReference { group: Some(u32::from_be_bytes(*b"mach")), path: "door".to_owned() },
            variant: None,
        })).collect();
        w
    }

    /// Halo 2's PAS byte for the longest distance, 256, between the two
    /// clusters of [`world`].
    fn far_clusters() -> Option<Arc<H2ClusterDistances>> {
        Some(Arc::new(H2ClusterDistances::LegacyPas { cluster_count: 2, bytes: vec![0x7F] }))
    }

    /// [`world`] as Halo CE sees it: one PAS byte between the two clusters
    /// and a PVS row per cluster (`visible`: each cluster sees the other).
    fn ce_world(byte: u8, visible: bool) -> ObstructionWorld {
        let mut w = world(-0.1, 0.1, 100.0);
        w.bsps[0].sound_pas = Some(Arc::from([byte]));
        let other = if visible { 0b11 } else { 0 };
        w.bsps[0].pvs = Some(ClusterPvs { cluster_count: 2, rows: vec![0b01 | other, 0b10 | other], doors_closed: None });
        w
    }

    /// A placed object of one type standing across every segment at its
    /// middle.
    #[derive(Debug)]
    struct Panel(ObjectType);

    impl ObjectColliders for Panel {
        fn test_vector_ignoring(&self, p: [f32; 3], v: [f32; 3], kinds: ObjectKinds, ignore: Option<ObjectIndex>) -> Option<ObjectHit> {
            let object = ObjectIndex(5);
            if ignore == Some(object) || !kinds.contains(self.0) {
                return None;
            }
            Some(ObjectHit { t: 0.5, point: [p[0] + v[0] * 0.5, p[1] + v[1] * 0.5, p[2] + v[2] * 0.5], normal: [0.0, 0.0, 1.0], object })
        }
    }

    fn cref(cluster: u16) -> ClusterReference {
        ClusterReference { bsp: 0, cluster }
    }

    /// A current audibility row over [`world`]: rooms 0 and 1 (clusters 0
    /// and 1), one door between them (BSP 0 game portal 0), listed by both
    /// rooms; direct distance code `code`.
    fn row(code: u8) -> AudibilityRow {
        AudibilityRow {
            room_count: 2,
            door_count: 1,
            distance_bounds: (1.0, 100.0),
            distances: vec![code],
            door_pas: vec![0b01, 0b10],
            room_door_pas: vec![1, 1],
            door_spans: vec![(0, 1)],
            room_spans: vec![(0, 2)],
            room_indices: vec![0, 1],
        }
    }

    fn near(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-4, "{a} vs {b}");
    }

    #[test]
    fn the_ray_share_inside_the_wall_is_the_obstruction() {
        // Listener at z 2, source at z −2, wall 0.2 thick: 0.2 / 4.
        let w = world(-0.1, 0.1, 100.0);
        let d = w.obstruct_detail(GameId::Halo3, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0);
        near(d.obstruction, 0.05);
        // ODST runs the same query.
        near(w.obstruct_detail(GameId::Halo3Odst, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0).obstruction, 0.05);
    }

    #[test]
    fn one_location_runs_nothing() {
        let w = world(-0.1, 0.1, 100.0);
        assert_eq!(w.obstruct_detail(GameId::Halo3, [0.0, 0.0, 2.0], [1.0, 0.0, 3.0], 0.0), ObstructionDetail::default());
    }

    #[test]
    fn reach_shortens_the_ray_by_the_source_radius() {
        // later-collision.md's shape: the wall share grows as the segment
        // shortens, then the forward ray stops short of the wall, then the
        // listener is inside the radius. Wall [-0.1, 0.1], listener z 1,
        // source z −1 (distance 2).
        let w = world(-0.1, 0.1, 100.0);
        let at = |r: f32| w.obstruct_detail(GameId::HaloReach, [0.0, 0.0, 1.0], [0.0, 0.0, -1.0], r).obstruction;
        near(at(0.0), 0.1);
        near(at(0.5), 0.2 / 1.5);
        // The segment ends at z 0: inside the wall; the forward ray enters
        // at 0.9 / 1.0 and the reverse ray starts in solid (no front face).
        near(at(1.0), 0.1);
        assert_eq!(at(1.5), 0.0, "stops short of the wall");
        assert_eq!(at(2.1), 0.0, "listener within the radius");
        // Halo 3 ignores the radius.
        near(w.obstruct_detail(GameId::Halo3, [0.0, 0.0, 1.0], [0.0, 0.0, -1.0], 1.5).obstruction, 0.1);
    }

    #[test]
    fn exclusion_is_the_source_disc_distance_over_the_listener_portal_radius() {
        // Portal radius 1 at z 0; source 2 below the disc: 1 − 1/(1 + 2) = 2/3
        // (acoustic-dsp.md: "two radii out along the portal normal").
        let w = world(-0.001, 0.001, 1.0);
        let d = w.obstruct_detail(GameId::Halo3, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0);
        near(d.exclusion, 2.0 / 3.0);
        assert_eq!(d.door_occlusion, 0.0);
    }

    #[test]
    fn same_bsp_and_sound_cluster_zeroes_exclusion() {
        let mut w = world(-0.001, 0.001, 1.0);
        w.bsps[0].sound_clusters = vec![3, 3];
        assert_eq!(w.obstruct_detail(GameId::Halo3, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0).exclusion, 0.0);
        // NONE on both sides compares equal too (Ares compares the raw index).
        w.bsps[0].sound_clusters = vec![-1, -1];
        w.invalidate();
        assert_eq!(w.obstruct_detail(GameId::Halo3, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0).exclusion, 0.0);
        w.bsps[0].sound_clusters = vec![1, 2];
        w.invalidate();
        assert!(w.obstruct_detail(GameId::Halo3, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0).exclusion > 0.6);
    }

    #[test]
    fn no_listener_portal_is_full_exclusion_and_no_door() {
        let mut w = world(-0.001, 0.001, 1.0);
        w.bsps[0].cluster_portals = vec![Vec::new(), Vec::new()];
        let d = w.obstruct_detail(GameId::HaloReach, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0);
        assert_eq!((d.exclusion, d.door_occlusion), (1.0, 0.0));
    }

    #[test]
    fn a_bound_door_occludes_the_far_side_and_the_maximum_wins() {
        let mut w = world(-0.001, 0.001, 1.0);
        let (above, below) = (ClusterReference { bsp: 0, cluster: 0 }, ClusterReference { bsp: 0, cluster: 1 });
        let door = |portal: u16| DoorOccluder { bsp: 0, game_portal: portal, sides: [vec![above], vec![below]], candidates: Vec::new(), near_clusters: None };
        w.doors = vec![door(0), door(1)];
        w.set_door_occlusion(0, 0, 0.375);
        w.set_door_occlusion(0, 1, 0.6);
        let d = w.obstruct_detail(GameId::Halo3, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0);
        near(d.door_occlusion, 0.6);
        // Either direction.
        near(w.obstruct_detail(GameId::Halo3, [0.0, 0.0, -2.0], [0.0, 0.0, 2.0], 0.0).door_occlusion, 0.6);
        // A door with no binding to the listener's room adds nothing.
        w.doors = vec![DoorOccluder { bsp: 0, game_portal: 0, sides: [vec![above], Vec::new()], candidates: Vec::new(), near_clusters: None }];
        w.invalidate();
        assert_eq!(w.obstruct_detail(GameId::Halo3, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0).door_occlusion, 0.0);
    }

    #[test]
    fn losses_combine_door_occlusion_into_both_paths() {
        // h3-native-collision.md: obstruction 0.110069 with door 0.6.
        let d = ObstructionDetail { obstruction: 0.110_069, exclusion: 0.0, door_occlusion: 0.6 };
        let (direct, room) = d.losses();
        near(direct, 1.0 - 0.4 * (1.0 - 0.110_069));
        near(room, 0.6);
        // The H3 Waste controls: direct gain 4/9, dry filtered = p·g·b.
        near(4.0 / 9.0 * direct, 0.286_235);
    }

    #[test]
    fn class_loss_follows_the_transmission_curve() {
        assert_eq!(class_loss(0.5, 0.0005, 0.0), 0.0);
        assert_eq!(class_loss(0.0005, 1.0, 0.25), 0.25);
        near(class_loss(0.25, 2.0, 0.0), 0.5);
        near(class_loss(0.25, 2.0, 0.5), 0.75);
    }

    #[test]
    fn door_words_map_per_title() {
        assert_eq!(door_occlusion_from_word(GameId::Halo3, 65535), 1.0);
        assert_eq!(door_occlusion_from_word(GameId::Halo3, 0), 0.0);
        near(door_occlusion_from_word(GameId::Halo3, 39321), 0.6);
        near(door_occlusion_from_word(GameId::HaloReach, 0), 0.5 / 65536.0);
    }

    #[test]
    fn classic_and_wwise_titles_cast_no_ray() {
        let w = world(-0.1, 0.1, 100.0);
        for game in [GameId::HaloCe, GameId::Halo4, GameId::Halo2Amp] {
            assert_eq!(w.obstruct_detail(game, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0).obstruction, 0.0, "{game:?}");
        }
        // Halo 4 still takes the portal exclusion.
        assert!(w.obstruct_detail(GameId::Halo4, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0).exclusion > 0.0);
    }

    #[test]
    fn halo2_casts_the_ray_without_rooms_or_a_cluster_skip() {
        let w = world(-0.1, 0.1, 1.0);
        let d = w.obstruct_detail(GameId::Halo2, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0);
        near(d.obstruction, 0.05);
        assert_eq!((d.exclusion, d.door_occlusion), (0.0, 0.0));
    }

    #[test]
    fn ce_pas_bytes_are_a_packed_triangle() {
        // `0x891490`: `j + i(N − 1) − i(i + 1)/2 − 1`, N = 4.
        let mut w = world(-0.1, 0.1, 100.0);
        w.bsps[0].cluster_portals = vec![Vec::new(); 4];
        w.bsps[0].sound_pas = Some(Arc::from([10u8, 11, 12, 13, 14, 15]));
        let b = &w.bsps[0];
        let pairs = [((0, 1), 10), ((0, 2), 11), ((0, 3), 12), ((1, 2), 13), ((1, 3), 14), ((2, 3), 15)];
        for ((i, j), byte) in pairs {
            assert_eq!(b.sound_pas_byte(i, j), Some(byte));
            assert_eq!(b.sound_pas_byte(j, i), Some(byte), "symmetric");
        }
        assert_eq!(b.sound_pas_byte(3, 3), Some(0), "the diagonal is not stored");
        assert_eq!(b.sound_pas_byte(4, 0), None, "out of range");
    }

    #[test]
    fn ce_visible_source_behind_a_wall_takes_the_pas_obstruction() {
        // Listener above the slab (cluster 0), source below (cluster 1):
        // the ray hits; pas = 2·256/127, d = 4.
        let pas = 2.0 * 256.0 / 127.0;
        let obstruction = (1.0f32 - 4.0 / (pas + 4.0)) * 1.4;
        let d = ce_world(2, true).obstruct_detail(GameId::HaloCe, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0);
        near(d.obstruction, obstruction);
        near(d.door_occlusion, CE_VISIBLE_OCCLUSION);
        assert_eq!(d.exclusion, 0.0);
        assert!(!classic_refuses(GameId::HaloCe, &d));
        // Out of the listener's PVS: no ray, occlusion stays 0.6, same
        // obstruction.
        let d = ce_world(2, false).obstruct_detail(GameId::HaloCe, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0);
        near(d.obstruction, obstruction);
        near(d.door_occlusion, CE_DEFAULT_OCCLUSION);
        // Losses: EAX occlusion on both paths, obstruction on the direct.
        let (direct, room) = d.losses();
        near(direct, 1.0 - 0.4 * (1.0 - obstruction));
        near(room, 0.6);
    }

    #[test]
    fn ce_attachment_uses_the_root_cluster_but_casts_to_the_marker() {
        let world = ce_world(127, true);
        let listener = [0.0, 0.0, 2.0];
        let marker = [0.0, 0.0, -2.0];
        let game = GameId::HaloCe;
        assert!(classic_refuses(game, &world.obstruct_detail(game, listener, marker, 0.0)));
        let query = ObstructionQuery { source_cluster: Some(cref(0)), ..Default::default() };
        let tracked = world.obstruct_query(game, listener, marker, &query).detail;
        assert!(!classic_refuses(game, &tracked));
        near(tracked.door_occlusion, CE_VISIBLE_OCCLUSION);
        near(tracked.obstruction, 0.0);
        assert!(classic_refuses(game, &world.obstruct_detail(game, listener, marker, 0.0)));
    }

    #[test]
    fn ce_far_pas_or_an_invalid_location_refuses_the_sound() {
        // Encoded 127 reaches the 256 cutoff: the defaults stand.
        for byte in [127, 255] {
            let d = ce_world(byte, true).obstruct_detail(GameId::HaloCe, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0);
            assert_eq!((d.obstruction, d.door_occlusion), (1.0, 0.6), "byte {byte}");
            assert!(classic_refuses(GameId::HaloCe, &d));
        }
        // A listener inside solid has no cluster.
        let d = ce_world(2, true).obstruct_detail(GameId::HaloCe, [0.0, 0.0, 0.0], [0.0, 0.0, -2.0], 0.0);
        assert!(classic_refuses(GameId::HaloCe, &d));
        // Not a gate for other titles.
        assert!(!classic_refuses(GameId::Halo3, &ObstructionDetail { obstruction: 1.0, ..Default::default() }));
    }

    #[test]
    fn ce_scenery_and_machines_block_the_ray_as_they_stand() {
        // Same cluster, clear structure: pas 0, own PVS, the ray misses.
        let w = ce_world(2, true);
        let (l, s) = ([0.0, 0.0, 2.0], [1.0, 0.0, 3.0]);
        let detail = || w.obstruct_detail(GameId::HaloCe, l, s, 0.0);
        assert_eq!(detail(), ObstructionDetail::default());
        for kind in [ObjectType::Scenery, ObjectType::Machine] {
            // Across the segment: a hit; obstruction 1.4(1 − d/d) = 0.
            w.set_object_colliders(Some(Arc::new(Panel(kind))));
            near(detail().door_occlusion, CE_VISIBLE_OCCLUSION);
            near(detail().obstruction, 0.0);
            // A device's position is Halo 3's door value; here only the
            // colliders say where a machine stands.
            w.set_machine_position(GameId::HaloCe, ObjectIndex(5), 0.25);
            near(detail().door_occlusion, CE_VISIBLE_OCCLUSION);
            // Out of the way.
            w.set_object_colliders(None);
            assert_eq!(detail(), ObstructionDetail::default(), "{kind:?}");
        }
        // Flags `0xC0E1` name no other type.
        for kind in [ObjectType::Biped, ObjectType::Vehicle, ObjectType::Weapon, ObjectType::Control] {
            w.set_object_colliders(Some(Arc::new(Panel(kind))));
            assert_eq!(detail(), ObstructionDetail::default(), "{kind:?}");
        }
    }

    #[test]
    fn door_position_maps_through_the_bounds_and_the_word() {
        // h3-zone-doors.md: bounds 0..0.6, words 39321 / 29491 / 19661 / 0.
        let at = |p: f32| door_occlusion_from_position(GameId::Halo3, (0.0, 0.6), p);
        assert_eq!(at(0.0), 39321.0 / 65535.0);
        assert_eq!(at(0.25), 29491.0 / 65535.0);
        assert_eq!(at(0.5), 19661.0 / 65535.0);
        assert_eq!(at(1.0), 0.0);
        // Reach reads its word back centered.
        assert_eq!(door_occlusion_from_position(GameId::HaloReach, (0.0, 0.6), 1.0), 0.5 / 65536.0);
        near(door_occlusion_from_position(GameId::HaloReach, (0.0, 0.6), 0.0), 0.6);
    }

    #[test]
    fn a_machine_position_drives_its_game_portals() {
        let mut w = world(-0.001, 0.001, 1.0);
        w.doors = vec![DoorOccluder { bsp: 0, game_portal: 0, sides: [vec![cref(0)], vec![cref(1)]], candidates: Vec::new(), near_clusters: None }];
        w.devices = vec![DoorDevice { unique_id: 9, created: Some(ObjectIndex(7)), bsp: 0, game_portals: 0..1, occlusion_bounds: (0.0, 0.6) }];
        let door = |w: &ObstructionWorld| w.obstruct_detail(GameId::Halo3, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0).door_occlusion;
        assert_eq!(door(&w), 0.0, "an unwritten slot is open");
        w.set_machine_position(GameId::Halo3, ObjectIndex(7), 0.0);
        assert_eq!(door(&w), 39321.0 / 65535.0);
        w.set_machine_position(GameId::Halo3, ObjectIndex(7), 0.5);
        assert_eq!(door(&w), 19661.0 / 65535.0);
        w.set_machine_position(GameId::Halo3, ObjectIndex(7), 1.0);
        assert_eq!(door(&w), 0.0);
        // Another machine writes nothing here.
        w.set_machine_position(GameId::Halo3, ObjectIndex(8), 0.0);
        assert_eq!(door(&w), 0.0);
        // The later titles have the same door.
        for game in [GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            w.set_machine_position(game, ObjectIndex(7), 0.0);
            let shut = w.obstruct_detail(game, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0).door_occlusion;
            assert_eq!(shut, door_occlusion_from_position(game, (0.0, 0.6), 0.0), "{game:?}");
            near(shut, 0.6);
        }
    }

    #[test]
    fn removing_a_door_clears_its_cached_loss_until_it_returns() {
        let mut w = world(-0.001, 0.001, 1.0);
        w.doors = vec![DoorOccluder { bsp: 0, game_portal: 0, sides: [vec![cref(0)], vec![cref(1)]], candidates: Vec::new(), near_clusters: None }];
        let machine = ObjectIndex(7);
        let bounds = (0.2, 0.6);
        w.devices = vec![DoorDevice { unique_id: 9, created: Some(machine), bsp: 0, game_portals: 0..1, occlusion_bounds: bounds }];
        for game in [GameId::Halo3Odst, GameId::Halo4, GameId::Halo2Amp] {
            let door = || w.obstruct_detail(game, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0).door_occlusion;
            w.set_machine_position(game, machine, 0.0);
            assert_eq!(door(), door_occlusion_from_position(game, bounds, 0.0));
            w.release_machine_portals(&[ObjectIndex(8)]);
            assert_eq!(door(), door_occlusion_from_position(game, bounds, 0.0));
            w.release_machine_portals(&[machine]);
            assert_eq!(door(), 0.0);
            w.set_machine_position(game, machine, 1.0);
            assert_eq!(door(), door_occlusion_from_position(game, bounds, 1.0));
        }
    }

    #[test]
    fn reach_occluding_portals_without_a_slot_read_closed() {
        let mut w = world(-0.001, 0.001, 1.0);
        w.doors = vec![DoorOccluder { bsp: 0, game_portal: 0, sides: [vec![cref(0)], vec![cref(1)]], candidates: Vec::new(), near_clusters: None }];
        w.game_portal_counts.insert(0, 0);
        let door = |w: &ObstructionWorld, game| w.obstruct_detail(game, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0).door_occlusion;
        assert_eq!(door(&w, GameId::HaloReach), 1.0);
        assert_eq!(door(&w, GameId::Halo3), 0.0, "Halo 3's unwritten slots read open");
        w.game_portal_counts.insert(0, 1);
        w.invalidate();
        assert_eq!(door(&w, GameId::HaloReach), 0.0, "a game portal with a slot reads its (unwritten) word");
    }

    #[test]
    fn a_current_audibility_row_binds_its_doors() {
        let mut w = world(-0.001, 0.001, 1.0);
        let maps: [(BspIndex, Arc<[i16]>); 1] = [(0, Arc::from([0i16]))];
        w.apply_audibility(&row(0), &maps).unwrap();
        assert_eq!(w.doors.len(), 1);
        let door = &w.doors[0];
        assert_eq!((door.bsp, door.game_portal), (0, 0));
        assert_eq!(door.sides, [vec![cref(0)], vec![cref(1)]]);
        assert_eq!(door.candidates, vec![cref(0), cref(1)]);
        // Portal 0: back cluster 1, front cluster 0.
        assert_eq!(door.near_clusters, Some([cref(1), cref(0)]));
        assert_eq!(w.room_distances.as_ref().and_then(|d| d.distance(cref(0), cref(1))), Some(0.0));
        w.set_door_occlusion(0, 0, 0.5);
        near(w.obstruct_detail(GameId::Halo3, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0).door_occlusion, 0.5);
        near(w.obstruct_detail(GameId::Halo3, [0.0, 0.0, -2.0], [0.0, 0.0, 2.0], 0.0).door_occlusion, 0.5);
    }

    #[test]
    fn a_stale_audibility_row_changes_nothing() {
        let maps: [(BspIndex, Arc<[i16]>); 0] = [];
        // A direct portal pair at a non-zero distance (h3-zone-doors.md).
        let mut w = world(-0.001, 0.001, 1.0);
        assert!(w.apply_audibility(&row(5), &maps).is_err());
        assert!(w.doors.is_empty() && w.room_distances.is_none());
        // A span of another cluster count (`de`, `ef`: 23 clusters vs 25).
        let mut stale = row(0);
        stale.room_spans = vec![(0, 3)];
        stale.room_indices = vec![0, 1, 1];
        assert!(w.apply_audibility(&stale, &maps).is_err());
        // Block sizes that disagree with the counts.
        let mut stale = row(0);
        stale.door_pas.pop();
        assert!(w.apply_audibility(&stale, &maps).is_err());
        assert!(w.doors.is_empty());
    }

    #[test]
    fn audibility_codes_decode_and_doors_resolve_by_span() {
        let mut r = row(1);
        assert_eq!(r.distance(0, 1), Some(1.0), "code 1 is the lower bound");
        r.distances = vec![254];
        assert_eq!(r.distance(1, 0), Some(100.0), "code 254 is the upper bound");
        r.distances = vec![255];
        assert_eq!(r.distance(0, 1), Some(256.0), "255 is the sentinel");
        assert_eq!(r.distance(1, 1), Some(0.0));
        // The last span holding a door wins.
        r.door_spans = vec![(0, 2), (1, 1)];
        assert_eq!(r.door_game_portal(0), Some((0, 0)));
        assert_eq!(r.door_game_portal(1), Some((1, 0)));
        assert_eq!(r.door_game_portal(2), None);
    }

    #[test]
    fn results_are_memoized_on_exact_inputs_and_a_door_change_clears_them() {
        // The game computes every call (Ares
        // `game_sound_calculate_obstruction_internal`): only the same
        // inputs may share a result; a position 0.01 away is computed.
        let w = world(-0.1, 0.1, 100.0);
        let a = w.obstruct_detail(GameId::Halo3, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0);
        assert_eq!(w.live.lock().unwrap().cache.len(), 1);
        assert_eq!(w.obstruct_detail(GameId::Halo3, [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.0), a);
        assert_eq!(w.live.lock().unwrap().cache.len(), 1, "the same query is a hit");
        w.obstruct_detail(GameId::Halo3, [0.01, 0.0, 2.0], [0.0, 0.01, -2.0], 0.0);
        assert_eq!(w.live.lock().unwrap().cache.len(), 2, "a nearby query is its own");
        w.set_door_occlusion(0, 0, 0.5);
        assert!(w.live.lock().unwrap().cache.is_empty());
    }
    #[test]
    fn reach_transmission_slews_linearly_and_snaps_first() {
        // First update: the target.
        assert_eq!(reach_transmission_step(0.0, 0.8, 1.0 / 30.0, 0.5, true), 0.8);
        // 0.5 s default for a nonpositive time: a 0.1 s step moves 0.2.
        assert!((reach_transmission_step(0.0, 0.8, 0.1, 0.0, false) - 0.2).abs() < 1e-6);
        // An authored 0.25 s: 0.4 a 0.1 s step, never past the target.
        assert!((reach_transmission_step(0.0, 0.8, 0.1, 0.25, false) - 0.4).abs() < 1e-6);
        assert_eq!(reach_transmission_step(0.7, 0.8, 0.1, 0.25, false), 0.8);
        // Downward too.
        assert!((reach_transmission_step(1.0, 0.0, 0.1, 0.5, false) - 0.8).abs() < 1e-6);
        // No time: no motion.
        assert_eq!(reach_transmission_step(0.3, 0.8, 0.0, 0.5, false), 0.3);
    }


    // ------------------------------------------------ Reach wide mask

    /// Along the test segments (listener z 1 → source z −1, length 2) the
    /// forward fraction `t` sits at `z = 1 − 2t`.
    fn z(t: f32) -> f32 {
        1.0 - 2.0 * t
    }

    /// A placement of `definition` at the origin offset by `dx` (identity
    /// basis, scale 1), with a sphere holding the test slabs.
    fn placed(instance: u16, definition: u16, dx: f32) -> InstanceCollision {
        let transform = RealMatrix4x3 {
            scale: 1.0,
            forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
            left: RealVector3d { i: 0.0, j: 1.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            position: RealPoint3d { x: dx, y: 0.0, z: 0.0 },
        };
        InstanceCollision { instance, definition, transform, center: [dx, 0.0, 0.0], radius: 30.0, render_center: [0.0; 3], render_radius: -1.0 }
    }

    /// reach-instances.md's Sword Base case at Z +1.50, on the test
    /// segment: keystone 1048 entered at 0.245525 and left at 0.503288, the
    /// spanner 1618 met from the source at 0.318809, the wall met from the
    /// source at 0.423365 (its listener face at 0.35, behind the keystone's
    /// entry). Cluster 4 lists the keystone, cluster 7 both.
    fn keystone_world() -> ObstructionWorld {
        let mut w = world(z(0.576_635), 0.3, 100.0);
        Arc::make_mut(&mut w.bsps[0].collision).instances = InstancedGeometry {
            instances: vec![placed(1048, 0, 0.0), placed(1618, 1, 0.0)].into(),
            definitions: vec![Some(slab(z(0.503_288), z(0.245_525))), Some(slab(z(1.0 - 0.318_809), -0.2))].into(),
            ..InstancedGeometry::default()
        };
        w.bsps[0].instance_index = Arc::new(InstanceIndex::from_cluster_buckets(&[vec![1048], vec![1048, 1618]], |_| true));
        w
    }

    const LISTENER: [f32; 3] = [0.0, 0.0, 1.0];
    const SOURCE: [f32; 3] = [0.0, 0.0, -1.0];

    fn reach(w: &ObstructionWorld, ignore_object: Option<ObjectIndex>) -> ObstructionResult {
        w.obstruct_query(GameId::HaloReach, LISTENER, SOURCE, &ObstructionQuery { source_radius: 0.0, ignore_object, ..ObstructionQuery::default() })
    }

    const WIDE: ObstructionPolicy = ObstructionPolicy { wide_mask: true, targeted_reverse: false };
    const WIDE_TARGETED: ObstructionPolicy = ObstructionPolicy { wide_mask: true, targeted_reverse: true };

    #[test]
    fn targeted_reverse_keeps_the_placement_and_the_farther_exit_wins() {
        let w = keystone_world();
        w.set_policy(WIDE);
        let ordinary = reach(&w, None);
        // 1 − 0.318809 − 0.245525: keystone in, spanner out.
        near(ordinary.detail.obstruction, 0.435_666);
        let first = ordinary.first_hit.unwrap();
        near(first.t, 0.245_525);
        assert_eq!(first.kind, ObstructionHitKind::Instance { bsp: 0, placement: 1048 });
        w.set_policy(WIDE_TARGETED);
        let targeted = reach(&w, None);
        // max(0.503288, 1 − 0.423365) − 0.245525.
        near(targeted.detail.obstruction, 0.331_110);
        assert_eq!(targeted.first_hit.map(|h| h.kind), Some(ObstructionHitKind::Instance { bsp: 0, placement: 1048 }));
        // Room routing is untouched by the instances.
        assert_eq!((ordinary.detail.exclusion, ordinary.detail.door_occlusion), (targeted.detail.exclusion, targeted.detail.door_occlusion));
    }

    #[test]
    fn the_default_policy_is_the_structure_mask_and_other_titles_ignore_the_policy() {
        let w = keystone_world();
        assert_eq!(w.policy(), ObstructionPolicy::default());
        // 0x801: the wall alone, 1 − 0.423365 − 0.35.
        let r = reach(&w, None);
        near(r.detail.obstruction, 1.0 - 0.423_365 - 0.35);
        assert_eq!(r.first_hit.map(|h| h.kind), Some(ObstructionHitKind::Structure { bsp: 0 }));
        w.set_policy(WIDE_TARGETED);
        near(w.obstruct_detail(GameId::Halo3, LISTENER, SOURCE, 0.0).obstruction, 1.0 - 0.423_365 - 0.35);
    }

    #[test]
    fn a_membership_change_of_the_same_size_changes_the_cached_result() {
        let w = keystone_world();
        w.set_policy(WIDE);
        near(reach(&w, None).detail.obstruction, 0.435_666);
        let before = w.instance_index(0).unwrap();
        // The spanner leaves cluster 7's bucket: same node and slot counts.
        let after = InstanceIndex::from_cluster_buckets(&[vec![1048], vec![1048]], |_| true);
        assert_eq!((before.nodes, before.hash_slots), (after.nodes, after.hash_slots));
        w.set_instance_membership(0, after);
        // Keystone → wall under the ordinary reverse too (reach-registration.md).
        near(reach(&w, None).detail.obstruction, 0.331_110);
        w.set_policy(WIDE_TARGETED);
        near(reach(&w, None).detail.obstruction, 0.331_110);
    }

    #[test]
    fn unregistered_or_render_only_placements_do_not_obstruct() {
        let mut w = keystone_world();
        w.bsps[0].instance_index = Arc::new(InstanceIndex::from_cluster_buckets(&[vec![1048], vec![1048, 1618]], |p| p != 1048));
        w.set_policy(WIDE);
        let r = reach(&w, None);
        // The wall is met first now; the spanner from the source.
        assert_eq!(r.first_hit.map(|h| h.kind), Some(ObstructionHitKind::Structure { bsp: 0 }));
        near(r.detail.obstruction, 1.0 - 0.318_809 - 0.35);
    }

    #[test]
    fn targeted_reverse_arithmetic() {
        // A failed targeted query uses the segment end; no structure exit
        // leaves the targeted exit alone.
        near(targeted_obstruction(0.245_525, None, Some(0.9)), 1.0 - 0.245_525);
        near(targeted_obstruction(0.245_525, Some(0.503_288), None), 0.503_288 - 0.245_525);
        near(targeted_obstruction(0.245_525, Some(0.503_288), Some(0.576_635)), 0.331_110);
        assert_eq!(targeted_obstruction(0.6, Some(0.5), None), 0.0);
        near(ordinary_obstruction(0.245_525, Some(0.318_809)), 0.435_666);
        near(ordinary_obstruction(0.4, None), 0.6);
    }

    #[test]
    fn hash_slots_follow_the_node_count() {
        assert_eq!(kd_hash_slot_count(18), 22);
        assert_eq!(kd_hash_slot_count(0), 1);
        assert_eq!(kd_hash_slot_count(4), 5);
        assert_eq!(kd_hash_slot_count(40_000), 32_767);
        let index = InstanceIndex::from_cluster_buckets(&[vec![7, 3, 3], Vec::new(), vec![3, 9]], |p| p != 9);
        assert_eq!(index.source, InstanceIndexSource::ClusterMeshBuckets);
        assert_eq!(index.clusters, vec![vec![3, 7], Vec::new(), vec![3]]);
        assert_eq!(index.members, vec![3, 7]);
        assert_eq!((index.nodes, index.hash_slots), (2, 2));
        let kd = InstanceIndex::from_kd_nodes(&[(1, vec![5, 2]), (-1, vec![8]), (0, Vec::new())], 22);
        assert_eq!(kd.source, InstanceIndexSource::KdHierarchy);
        assert_eq!(kd.clusters, vec![Vec::new(), vec![2, 5]]);
        assert_eq!(kd.members, vec![2, 5, 8]);
        assert_eq!(kd.hash_slots, 22);
        assert!(kd.contains(8) && !kd.contains(3));
    }

    /// Placed objects as horizontal blocks `(id, type, bottom z, top z)`
    /// over the whole plane, front faces only (a ray going down meets the
    /// top, going up the bottom).
    #[derive(Debug)]
    struct Blocks(Vec<(ObjectIndex, ObjectType, f32, f32)>);

    impl ObjectColliders for Blocks {
        fn test_vector_ignoring(&self, p: [f32; 3], v: [f32; 3], kinds: ObjectKinds, ignore: Option<ObjectIndex>) -> Option<ObjectHit> {
            let mut best: Option<ObjectHit> = None;
            for &(object, kind, lo, hi) in &self.0 {
                if ignore == Some(object) || !kinds.contains(kind) || v[2] == 0.0 {
                    continue;
                }
                let face = if v[2] < 0.0 { hi } else { lo };
                let t = (face - p[2]) / v[2];
                if !(0.0..=1.0).contains(&t) || best.is_some_and(|b| b.t <= t) {
                    continue;
                }
                let normal = [0.0, 0.0, if v[2] < 0.0 { 1.0 } else { -1.0 }];
                best = Some(ObjectHit { t, point: [p[0] + v[0] * t, p[1] + v[1] * t, p[2] + v[2] * t], normal, object });
            }
            best
        }
    }

    /// reach-dispatch.md's upper line: the wall entered at 0.554873 and
    /// left at 0.576635.
    fn wall_world(objects: Blocks) -> ObstructionWorld {
        let w = world(z(0.576_635), z(0.554_873), 100.0);
        w.set_object_colliders(Some(Arc::new(objects)));
        w
    }

    #[test]
    fn a_machine_behind_the_wall_counts_only_under_the_ordinary_reverse() {
        // The panel met from the source at 0.223705.
        let w = wall_world(Blocks(vec![(ObjectIndex(5), ObjectType::Machine, z(1.0 - 0.223_705), -0.4)]));
        w.set_policy(WIDE);
        let r = reach(&w, None);
        near(r.detail.obstruction, 0.221_422);
        assert_eq!(r.first_hit.map(|h| h.kind), Some(ObstructionHitKind::Structure { bsp: 0 }));
        w.set_policy(WIDE_TARGETED);
        near(reach(&w, None).detail.obstruction, 0.021_761);
        // The source ignoring the panel restores the structure result.
        w.set_policy(WIDE);
        near(reach(&w, Some(ObjectIndex(5))).detail.obstruction, 0.021_761);
        // The structure mask never meets it.
        w.set_policy(ObstructionPolicy::default());
        near(reach(&w, None).detail.obstruction, 0.021_761);
    }

    #[test]
    fn a_machine_before_the_wall_is_the_first_hit_and_the_wall_extends_its_exit() {
        // Panel entered at 0.223698, left at 0.326295: both modes give
        // 0.352937 (reach-dispatch.md).
        let w = wall_world(Blocks(vec![(ObjectIndex(5), ObjectType::Machine, z(0.326_295), z(0.223_698))]));
        for policy in [WIDE, WIDE_TARGETED] {
            w.set_policy(policy);
            let r = reach(&w, None);
            near(r.detail.obstruction, 0.352_937);
            assert_eq!(r.first_hit.map(|h| h.kind), Some(ObstructionHitKind::Object { object: ObjectIndex(5) }), "{policy:?}");
        }
        // A biped is not in the wide mask's object types.
        let w = wall_world(Blocks(vec![(ObjectIndex(6), ObjectType::Biped, z(0.326_295), z(0.223_698))]));
        w.set_policy(WIDE);
        assert_eq!(reach(&w, None).first_hit.map(|h| h.kind), Some(ObstructionHitKind::Structure { bsp: 0 }));
    }

    #[test]
    fn the_targeted_object_query_passes_other_objects() {
        // A scenery block between the machine and the source: the targeted
        // query steps past it to the machine's own exit (a failed query
        // would give 1 − 0.223698).
        let w = wall_world(Blocks(vec![(ObjectIndex(5), ObjectType::Machine, z(0.326_295), z(0.223_698)), (ObjectIndex(7), ObjectType::Scenery, z(0.40), z(0.38))]));
        w.set_policy(WIDE_TARGETED);
        near(reach(&w, None).detail.obstruction, 0.352_937);
    }

    #[test]
    fn the_cache_is_keyed_by_policy_ignore_pose_and_membership() {
        let w = wall_world(Blocks(vec![(ObjectIndex(5), ObjectType::Machine, z(1.0 - 0.223_705), -0.4)]));
        w.set_policy(WIDE);
        near(reach(&w, None).detail.obstruction, 0.221_422);
        near(reach(&w, Some(ObjectIndex(5))).detail.obstruction, 0.021_761);
        w.set_policy(WIDE_TARGETED);
        near(reach(&w, None).detail.obstruction, 0.021_761);
        w.set_policy(WIDE);
        assert_eq!(w.live.lock().unwrap().cache.len(), 3);
        // A pose change (here: the panel gone) drops the cached results.
        let gone: Arc<dyn ObjectColliders> = Arc::new(Blocks(Vec::new()));
        w.set_object_colliders(Some(gone.clone()));
        assert!(w.live.lock().unwrap().cache.is_empty());
        near(reach(&w, None).detail.obstruction, 0.021_761);
        // The colliders it already has are no change.
        w.set_object_colliders(Some(gone));
        assert_eq!(w.live.lock().unwrap().cache.len(), 1);
        w.set_instance_membership(0, InstanceIndex::default());
        assert!(w.live.lock().unwrap().cache.is_empty());
    }

    // ------------------------------------------------ Reach instance index build

    /// Splits at heap positions 0..14 of the x-only supernodes below: sixteen
    /// cells of x over `[-8, 8]` (child `k` the cell `n = 15 + k`).
    const X_SPLITS: [f32; 15] = [0.0, -4.0, 4.0, -6.0, -2.0, 2.0, 6.0, -7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0];

    /// A supernode splitting x at [`X_SPLITS`] (axis word 0) whose child `k`
    /// is `child(k)`.
    fn x_supernode(child: impl Fn(usize) -> i32) -> KdSupernode {
        let mut s = KdSupernode { planes: X_SPLITS, plane_dimensions: child(0) as u32, children: [0; 16] };
        for k in 1..16 {
            s.children[k - 1] = child(k);
        }
        s.children[15] = 0;
        s
    }

    fn bounds3(x: [f32; 2], y: [f32; 2], z: [f32; 2]) -> [blam_tags::math::Bounds<f32>; 3] {
        [x, y, z].map(|[lower, upper]| blam_tags::math::Bounds { lower, upper })
    }

    /// A cluster over `[-8, 8] × [-1, 1] × [-1, 1]` whose mesh buckets list
    /// `placements`, on `seams`.
    fn cluster(placements: Vec<u16>, seams: Vec<i8>) -> StructureClusterInfo {
        StructureClusterInfo {
            bounds: bounds3([-8.0, 8.0], [-1.0, 1.0], [-1.0, 1.0]),
            instance_buckets: vec![crate::structures::structures::InstanceBucket { mesh: None, definition: None, instances: placements }],
            seam_indices: seams,
            ..StructureClusterInfo::default()
        }
    }

    /// A collidable placement over x `[x0, x1]`, the cluster's y and z.
    fn narrow(x0: f32, x1: f32, seam_bits: u32) -> RegistrationInstance {
        RegistrationInstance {
            bounds: [[x0, x1], [-1.0, 1.0], [-1.0, 1.0]],
            center: [0.5 * (x0 + x1), 0.0, 0.0],
            radius: 0.5,
            seam_bits: [seam_bits, 0, 0, 0],
            ..RegistrationInstance::default()
        }
    }

    fn tags(instances: Vec<RegistrationInstance>) -> InstanceRegistrationTags {
        InstanceRegistrationTags {
            parents: vec![SuperNodeParent { parent_super_node: -1, parent_internal_node: -1, ..SuperNodeParent::default() }],
            recursable_masks: vec![0x7FFF],
            // One empty entry: the BSP has traversal geometry (BSP +148).
            traversal_portals: vec![Vec::new()],
            instances,
        }
    }

    /// Every placement of these tests has a definition with collision.
    const COLLIDES: &[bool] = &[true; 1619];

    fn key(cluster: u16, super_node: u32, internal_node: u8) -> InstanceIndexKey {
        InstanceIndexKey { cluster, super_node, internal_node }
    }

    #[test]
    fn bounds_intersect_per_axis_and_empty_misses() {
        let a = [[0.0, 4.0], [0.0, 4.0], [0.0, 4.0]];
        let b = [[2.0, 6.0], [-1.0, 1.0], [4.0, 9.0]];
        assert_eq!(bounds_intersection(&a, &b), Some([[2.0, 4.0], [0.0, 1.0], [4.0, 4.0]]));
        assert_eq!(bounds_intersection(&a, &[[5.0, 6.0], [0.0, 1.0], [0.0, 1.0]]), None);
        // SSE min/max: NaN takes the second operand.
        assert_eq!(minss(f32::NAN, 0.05), 0.05);
        assert_eq!(maxss(f32::NAN, 0.2), 0.2);
    }

    #[test]
    fn a_placement_registers_at_the_deepest_cell_it_fits_with_its_ancestors() {
        let leaves = x_supernode(|k| leaf_ref(k as u32));
        let supernodes = vec![leaves];
        let clusters = vec![cluster(vec![0, 1], Vec::new())];
        let t = tags(vec![narrow(2.5, 2.9, 0), narrow(-0.5, 0.5, 0)]);
        let bsp = InstanceRegistrationBsp { index: 0, super_nodes: &supernodes, clusters: &clusters, portals: &[], tags: &t, collides: COLLIDES };
        let built = build_reach_instance_indices(&[bsp], &SeamMap::default());
        let (index_bsp, index) = &built[0];
        assert_eq!(*index_bsp, 0);
        assert_eq!(index.source, InstanceIndexSource::ClusterMeshBuckets);
        // Placement 0: x 2.5..2.9 → 0 right, 2 left, 5 right, 12 left → cell
        // 25. Placement 1 straddles 0: cells 22 and 23.
        let entry = |p: u16| InstanceIndexEntry { placement: p, bsp: 0, flags: 0 };
        assert_eq!(index.node(key(0, 0, 25)).unwrap().collidable, vec![entry(0)]);
        assert_eq!(index.node(key(0, 0, 22)).unwrap().collidable, vec![entry(1)]);
        assert_eq!(index.node(key(0, 0, 23)).unwrap().collidable, vec![entry(1)]);
        // Linked ancestors: 25 → 12 → 5 → 2 → 0, 22 → 10 → 4 → 1 → 0, 23 →
        // 11 → 5: eleven nodes, 13 slots.
        let ancestors = |n: u8| {
            let mut out = Vec::new();
            let mut i = index.keys.get(&key(0, 0, n)).copied();
            while let Some(at) = i {
                out.push(index.tree[at].key.internal_node);
                i = index.tree[at].parent;
            }
            out
        };
        assert_eq!(ancestors(25), vec![25, 12, 5, 2, 0]);
        assert_eq!(ancestors(22), vec![22, 10, 4, 1, 0]);
        assert_eq!(ancestors(23), vec![23, 11, 5, 2, 0]);
        assert_eq!((index.nodes, index.hash_slots), (11, kd_hash_slot_count(11)));
        // Odd positions are below children, even above.
        let at = |n: u8| index.keys.get(&key(0, 0, n)).copied();
        assert_eq!(index.tree[at(12).unwrap()].children, [at(25), None]);
        assert_eq!(index.tree[at(5).unwrap()].children, [at(11), at(12)]);
        assert_eq!(index.in_use, vec![[0u8, 1, 2, 4, 5, 10, 11, 12, 22, 23, 25].iter().fold(0u32, |m, &n| m | 1u32 << n)]);
        assert_eq!(index.members, vec![0, 1]);
        assert_eq!(index.clusters, vec![vec![0, 1]]);
        // No traversal geometry entry (BSP +148 zero): nothing registers.
        let mut none = t.clone();
        none.traversal_portals.clear();
        let bsp = InstanceRegistrationBsp { tags: &none, ..bsp };
        let built = build_reach_instance_indices(&[bsp], &SeamMap::default());
        assert!(built[0].1.tree.is_empty() && built[0].1.members.is_empty());
        // Placement 1's definition has no collision: in the tree, but no ray
        // takes it.
        let bsp = InstanceRegistrationBsp { tags: &t, collides: &[true], ..bsp };
        let index = build_reach_instance_indices(&[bsp], &SeamMap::default()).remove(0).1;
        assert_eq!(index.members, vec![0]);
    }

    #[test]
    fn reaching_32_nodes_grows_the_subdivision_thresholds() {
        // Supernode 0 splits x into sixteen cells, each continuing in
        // supernode 1, which splits y into sixteen leaves: a placement over
        // the whole cluster reaches 256 cells at size 0.2. The count pass
        // repeats at size ×1.4, ratio +0.1 until size 2.108 (seven retries)
        // stops it at the eight width-2 nodes 7..14 of supernode 0.
        let mut y = x_supernode(|k| leaf_ref(k as u32));
        y.planes = X_SPLITS.map(|s| s / 8.0);
        y.children[15] = 0x1555_5555;
        let supernodes = vec![x_supernode(|_| 1), y];
        let clusters = vec![cluster(vec![0], Vec::new())];
        let mut t = tags(vec![narrow(-8.0, 8.0, 0)]);
        t.recursable_masks = vec![0x7FFF, 0x7FFF];
        t.parents.push(SuperNodeParent { parent_super_node: 0, parent_internal_node: 7, ..SuperNodeParent::default() });
        let bsp = InstanceRegistrationBsp { index: 0, super_nodes: &supernodes, clusters: &clusters, portals: &[], tags: &t, collides: COLLIDES };
        let index = build_reach_instance_indices(&[bsp], &SeamMap::default()).remove(0).1;
        let registered: Vec<u8> = index.tree.iter().filter(|n| !n.collidable.is_empty()).map(|n| n.key.internal_node).collect();
        let mut sorted = registered;
        sorted.sort_unstable();
        assert_eq!(sorted, (7..=14).collect::<Vec<u8>>());
        assert!(index.tree.iter().all(|n| n.key.super_node == 0));
        assert_eq!((index.nodes, index.hash_slots), (15, 18));
    }

    #[test]
    fn seam_bits_register_into_the_neighboring_bsp_and_its_traversal_portals() {
        use crate::structures::structure_seams::{SeamClusterMapping, SeamMapping};
        use crate::visibility::visibility_collection::PortalFlags;
        let supernodes = vec![x_supernode(|k| leaf_ref(k as u32))];
        let own = vec![cluster(vec![0], vec![0])];
        let across = vec![cluster(Vec::new(), Vec::new()), cluster(Vec::new(), Vec::new())];
        // BSP 1's portal 0 at x = 2.6 between its clusters 0 (back) and 1,
        // wound counter-clockwise in (y, z).
        let corner = |y: f32, z: f32| pt(2.6, y, z);
        let portal = Portal {
            back: 0,
            front: 1,
            plane: blam_tags::math::RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: 2.6 },
            vertices: vec![corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)],
            flags: PortalFlags::default(),
            centroid: pt(2.6, 0.0, 0.0),
            radius: 1.5,
        };
        let portals = vec![portal];
        let mut seams = SeamMap::default();
        seams.seams = vec![SeamMapping { bsps: [Some(0), Some(1)], clusters: vec![SeamClusterMapping { center: pt(0.0, 0.0, 0.0), clusters: [Some(0), Some(0)] }] }];
        assert_eq!(seam_cluster_references(&seams, 1, 0, 0), vec![ClusterReference { bsp: 0, cluster: 0 }]);
        assert!(seam_cluster_references(&seams, 2, 0, 0).is_empty() && seam_cluster_references(&seams, 0, 3, 0).is_empty());
        let mut across_tags = tags(Vec::new());
        // Supernode 0's internal node 0 has traversal geometry 0: portal 0.
        across_tags.parents[0].traversal_geometry_mask = 1;
        across_tags.parents[0].first_traversal_geometry = 0;
        across_tags.traversal_portals = vec![vec![0]];
        let run = |seam_bits: u32| {
            let own_tags = tags(vec![narrow(2.5, 2.9, seam_bits)]);
            let bsps = [
                InstanceRegistrationBsp { index: 0, super_nodes: &supernodes, clusters: &own, portals: &[], tags: &own_tags, collides: COLLIDES },
                InstanceRegistrationBsp { index: 1, super_nodes: &supernodes, clusters: &across, portals: &portals, tags: &across_tags, collides: &[] },
            ];
            build_reach_instance_indices(&bsps, &seams)
        };
        let built = run(1);
        let foreign = InstanceIndexEntry { placement: 0, bsp: 0, flags: 0 };
        assert_eq!(built[0].1.node(key(0, 0, 25)).unwrap().collidable, vec![foreign]);
        // Across the seam into BSP 1's cluster 0, and through its portal
        // (the sphere at x 2.7, radius 0.5, touches it) into cluster 1.
        assert_eq!(built[1].1.node(key(0, 0, 25)).unwrap().collidable, vec![foreign]);
        assert_eq!(built[1].1.node(key(1, 0, 25)).unwrap().collidable, vec![foreign]);
        // BSP 1 owns none of them.
        assert!(built[1].1.members.is_empty());
        // Without the seam bit nothing crosses.
        assert!(run(0)[1].1.tree.is_empty());
    }

    #[test]
    fn a_sphere_touches_a_portal_within_its_edges_by_the_section_radius() {
        use crate::visibility::visibility_collection::PortalFlags;
        // The square |x|, |y| <= 1 at z = 0, counter-clockwise from above.
        let portal = Portal {
            back: 0,
            front: 1,
            plane: blam_tags::math::RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d: 0.0 },
            vertices: vec![pt(-1.0, -1.0, 0.0), pt(1.0, -1.0, 0.0), pt(1.0, 1.0, 0.0), pt(-1.0, 1.0, 0.0)],
            flags: PortalFlags::default(),
            centroid: pt(0.0, 0.0, 0.0),
            radius: std::f32::consts::SQRT_2,
        };
        assert!(sphere_touches_portal(&portal, [0.0, 0.0, 0.5], 1.0));
        // Off the plane by the radius.
        assert!(!sphere_touches_portal(&portal, [0.0, 0.0, 1.0], 1.0));
        // 0.5 outside an edge, within √(1 − 0.01).
        assert!(sphere_touches_portal(&portal, [1.5, 0.0, 0.1], 1.0));
        // 1.2 outside it.
        assert!(!sphere_touches_portal(&portal, [2.2, 0.0, 0.1], 1.0));
        // Beyond both radii of the centroid.
        assert!(!sphere_touches_portal(&portal, [5.0, 0.0, 0.1], 1.0));
    }

    #[test]
    fn the_ray_takes_candidates_only_from_the_clusters_its_leaves_are_in() {
        let mut structure = slab(-0.5, 0.5);
        structure.supernodes = Some(vec![x_supernode(|k| leaf_ref(k as u32))]);
        let clusters = vec![cluster(vec![0], Vec::new()), cluster(vec![1], Vec::new())];
        let t = tags(vec![narrow(2.5, 2.9, 0), narrow(2.5, 2.9, 0)]);
        let supernodes = structure.supernodes.clone().unwrap();
        let bsp = InstanceRegistrationBsp { index: 0, super_nodes: &supernodes, clusters: &clusters, portals: &[], tags: &t, collides: COLLIDES };
        let index = build_reach_instance_indices(&[bsp], &SeamMap::default()).remove(0).1;
        assert!(index.is_keyed());
        // Leaf 10 (cell 25, x 2..3) is in cluster 0: placement 0 only.
        let mut leaf_clusters = vec![NO_CLUSTER; 16];
        leaf_clusters[10] = 0;
        let down = |x: f32| index.segment_candidates(&structure, &leaf_clusters, [x, 0.0, 5.0], [0.0, 0.0, -10.0], 1.0);
        assert_eq!(down(2.7), vec![(0, 0)]);
        // Another cell, though the placements' spheres would reach it.
        assert!(down(-3.0).is_empty());
        // Leaf 10 in cluster 1 instead: placement 1.
        leaf_clusters[10] = 1;
        assert_eq!(index.segment_candidates(&structure, &leaf_clusters, [2.7, 0.0, 5.0], [0.0, 0.0, -10.0], 1.0), vec![(0, 1)]);
        // A segment across x from -0.5 to 3 still reaches the cell.
        assert_eq!(index.segment_candidates(&structure, &leaf_clusters, [-0.5, 0.0, 0.0], [3.5, 0.0, 0.0], 1.0), vec![(0, 1)]);
        // Stopped short of it, it does not.
        assert!(index.segment_candidates(&structure, &leaf_clusters, [-0.5, 0.0, 0.0], [3.5, 0.0, 0.0], 0.5).is_empty());
    }

    /// [`keystone_world`] with a supernode over its slab whose sixteen x
    /// children all continue in bsp3d node 0, and the built index: the
    /// keystone in clusters 0 and 1, the spanner in `spanner_cluster`.
    fn keyed_keystone_world(spanner_cluster: usize) -> ObstructionWorld {
        let mut w = keystone_world();
        let supernodes = vec![x_supernode(|_| 0x4000_0000)];
        let geometry = Arc::make_mut(&mut w.bsps[0].collision);
        geometry.structure = Arc::new(CollisionBspModel { supernodes: Some(supernodes.clone()), ..CollisionBspModel::clone(&geometry.structure) });
        let mut clusters: Vec<StructureClusterInfo> = (0..3).map(|_| cluster(Vec::new(), Vec::new())).collect();
        for c in &mut clusters {
            c.bounds = bounds3([-10.0, 10.0], [-10.0, 10.0], [-10.0, 10.0]);
        }
        clusters[0].instance_buckets[0].instances = vec![1048];
        clusters[1].instance_buckets[0].instances = vec![1048];
        clusters[spanner_cluster].instance_buckets[0].instances.push(1618);
        let mut instances = vec![RegistrationInstance::default(); 1619];
        instances[1048] = RegistrationInstance { bounds: [[-0.5, 0.5], [-0.5, 0.5], [-1.0, 1.0]], radius: 30.0, ..RegistrationInstance::default() };
        instances[1618] = instances[1048];
        let t = tags(instances);
        let bsp = InstanceRegistrationBsp { index: 0, super_nodes: &supernodes, clusters: &clusters, portals: &[], tags: &t, collides: COLLIDES };
        w.bsps[0].instance_index = Arc::new(build_reach_instance_indices(&[bsp], &SeamMap::default()).remove(0).1);
        w
    }

    #[test]
    fn the_built_index_reproduces_the_keystone_case_through_its_keys() {
        // The segment's leaves are in clusters 0 and 1 (above and below the
        // slab): keystone in, spanner out, as with the flat lists.
        let w = keyed_keystone_world(1);
        assert!(w.bsps[0].instance_index.is_keyed());
        w.set_policy(WIDE);
        near(reach(&w, None).detail.obstruction, 0.435_666);
        w.set_policy(WIDE_TARGETED);
        near(reach(&w, None).detail.obstruction, 0.331_110);
        // The spanner registered only in cluster 2, which no leaf of the
        // segment is in: never a candidate, though it is a member and its
        // sphere reaches the segment.
        let w = keyed_keystone_world(2);
        assert!(w.bsps[0].instance_index.contains(1618));
        w.set_policy(WIDE);
        near(reach(&w, None).detail.obstruction, 0.331_110);
    }

    /// A four-cluster audibility source: pairs in packed order (0,1),
    /// (0,2), (0,3), (1,2), (1,3), (2,3).
    fn h2_audibility(codes: Vec<u8>) -> H2ClusterDistances {
        H2ClusterDistances::Audibility { cluster_count: 4, bounds: (26.044_945, 166.388_18), codes }
    }

    #[test]
    fn h2_audibility_codes_decode_with_the_sentinel_and_the_bounds() {
        let d = h2_audibility(vec![255, 1, 254, 0, 128, 7]);
        // 255 is the 256 sentinel, not the upper bound.
        near(d.distance(0, 1).unwrap(), 256.0);
        near(d.distance(0, 2).unwrap(), 26.044_945);
        near(d.distance(0, 3).unwrap(), 166.388_18);
        // Distinct clusters may be at distance 0.
        near(d.distance(1, 2).unwrap(), 0.0);
        near(d.distance(1, 3).unwrap(), 26.044_945 + (127.0 / 253.0) * (166.388_18 - 26.044_945));
        near(d.distance(2, 3).unwrap(), 26.044_945 + (6.0 / 253.0) * (166.388_18 - 26.044_945));
    }

    #[test]
    fn h2_cluster_distances_are_symmetric_with_a_zero_diagonal() {
        let sources = [h2_audibility(vec![10, 20, 30, 40, 50, 60]), H2ClusterDistances::LegacyPas { cluster_count: 4, bytes: vec![10, 20, 30, 40, 50, 60] }];
        for d in &sources {
            for a in 0..4u16 {
                assert_eq!(d.distance(a, a), Some(0.0), "the diagonal is not stored");
                for b in 0..4u16 {
                    assert_eq!(d.distance(a, b), d.distance(b, a));
                }
            }
            // Out of range: the game asserts.
            assert_eq!(d.distance(0, 4), None);
            assert_eq!(d.distance(4, 4), None);
        }
    }

    #[test]
    fn h2_legacy_pas_is_seven_bit() {
        // The high bit is masked off: 0xFF and 0x7F both give 256.
        let d = H2ClusterDistances::LegacyPas { cluster_count: 3, bytes: vec![0xFF, 0x7F, 0x40] };
        near(d.distance(0, 1).unwrap(), 256.0);
        near(d.distance(0, 2).unwrap(), 256.0);
        near(d.distance(2, 1).unwrap(), 64.0 * 256.0 / 127.0);
        // A pair past the stored bytes has no distance.
        let short = H2ClusterDistances::LegacyPas { cluster_count: 3, bytes: vec![1] };
        assert_eq!(short.distance(1, 2), None);
    }

    #[test]
    fn h2_short_audibility_row_has_no_distance_past_its_codes() {
        let d = h2_audibility(vec![1, 2]);
        assert!(d.distance(0, 2).is_some());
        assert_eq!(d.distance(2, 3), None, "the game asserts; no fallback to the PAS bytes");
    }

    /// A fixed room distance between any two different rooms.
    #[derive(Debug)]
    struct FixedRoomDistance(f32);

    impl RoomDistances for FixedRoomDistance {
        fn distance(&self, a: ClusterReference, b: ClusterReference) -> Option<f32> {
            Some(if a == b { 0.0 } else { self.0 })
        }
    }

    fn huge() -> ObstructionQuery {
        ObstructionQuery { huge_transmission: true, ..ObstructionQuery::default() }
    }

    #[test]
    fn the_large_source_formula_has_a_dead_band_and_no_clamp() {
        near(large_source_formula(10.0, 256.0, false), 1.0 - 10.0 / 266.0 - 0.1);
        // A hit adds 0.5 and nothing clamps it to 1.
        near(large_source_formula(10.0, 256.0, true), 1.5 - 10.0 / 266.0 - 0.1);
        assert!(large_source_formula(10.0, 256.0, true) > 1.0);
        // No path: 0, or 0.4 on a hit.
        assert_eq!(large_source_formula(10.0, 0.0, false), 0.0);
        near(large_source_formula(10.0, 0.0, true), 0.4);
        // Below the dead band: 0 (s = 1 − 10/10.5 ≈ 0.048).
        assert_eq!(large_source_formula(10.0, 0.5, false), 0.0);
        // Degenerate: the 0.001 floor.
        assert_eq!(large_source_formula(0.0, 0.0, false), 1.0 - 0.1);
    }

    #[test]
    fn a_large_source_takes_the_room_path_with_the_forward_hit_and_no_reverse_ray() {
        let mut w = world(-0.1, 0.1, 100.0);
        let (l, s) = ([0.0, 0.0, 5.0], [0.0, 0.0, -5.0]);
        for game in [GameId::Halo3, GameId::Halo3Odst] {
            // No audibility row: 0, whatever the hit.
            w.room_distances = None;
            w.invalidate();
            let r = w.obstruct_query(game, l, s, &huge());
            assert_eq!(r.detail.obstruction, 0.0, "{game:?}");
            assert!(r.first_hit.is_some(), "the forward ray is still cast");
            // With a row: the formula, the slab's hit adding 0.5.
            w.room_distances = Some(Box::new(FixedRoomDistance(256.0)));
            w.invalidate();
            near(w.obstruct_query(game, l, s, &huge()).detail.obstruction, 1.5 - 10.0 / 266.0 - 0.1);
            // The same points without the flag take the ordinary rays
            // (0.2 of 10 inside the wall); the cache keeps them apart.
            near(w.obstruct_query(game, l, s, &ObstructionQuery::default()).detail.obstruction, 0.02);
        }
        // Reach and later ignore the flag.
        w.invalidate();
        near(w.obstruct_query(GameId::HaloReach, l, s, &huge()).detail.obstruction, 0.02);
    }

    #[test]
    fn odst_has_no_same_cluster_early_out() {
        // Both sides of the slab are cluster 0.
        let mut w = world(-0.1, 0.1, 100.0);
        Arc::make_mut(&mut w.bsps[0].collision).leaf_clusters = Arc::from([0u16, 0]);
        let (l, s) = ([0.0, 0.0, 2.0], [0.0, 0.0, -2.0]);
        assert_eq!(w.obstruct_detail(GameId::Halo3, l, s, 0.0), ObstructionDetail::default());
        let d = w.obstruct_detail(GameId::Halo3Odst, l, s, 0.0);
        near(d.obstruction, 0.05);
        // One room: no room step.
        assert_eq!((d.exclusion, d.door_occlusion), (0.0, 0.0));
        // A large ODST source in one cluster: obstruction 0.
        w.room_distances = Some(Box::new(FixedRoomDistance(256.0)));
        assert_eq!(w.obstruct_query(GameId::Halo3Odst, l, s, &huge()).detail.obstruction, 0.0);
    }

    #[test]
    fn an_unspatialized_cluster_source_ignores_its_position() {
        let mut w = world(-0.001, 0.001, 1.0);
        let (above, below) = (cref(0), cref(1));
        w.doors = vec![DoorOccluder { bsp: 0, game_portal: 0, sides: [vec![above], vec![below]], candidates: Vec::new(), near_clusters: None }];
        w.set_door_occlusion(0, 0, 0.6);
        w.room_distances = Some(Box::new(FixedRoomDistance(256.0)));
        let query = |cluster: Option<ClusterReference>| ObstructionQuery { ignore_position: true, source_cluster: cluster, ..ObstructionQuery::default() };
        let listener = [0.0, 0.0, 2.0];
        for game in [GameId::Halo3, GameId::Halo3Odst] {
            // The sound's cluster is below; its point (here above, next to
            // the listener) is not used. No obstruction, exclusion 0, the
            // source room's door occlusion.
            let d = w.obstruct_query(game, listener, [0.0, 0.0, 3.0], &query(Some(below))).detail;
            assert_eq!((d.obstruction, d.exclusion), (0.0, 0.0), "{game:?}");
            near(d.door_occlusion, 0.6);
            // The listener's own cluster: nothing.
            assert_eq!(w.obstruct_query(game, listener, [0.0, 0.0, -3.0], &query(Some(above))).detail, ObstructionDetail::default(), "{game:?}");
        }
        // The located point would have given a portal exclusion.
        assert!(w.obstruct_detail(GameId::Halo3, listener, [0.0, 0.0, -2.0], 0.0).exclusion > 0.6);
    }

    #[test]
    fn halo2_entry_68_skips_the_cluster_path_and_the_ray() {
        let mut w = world(-0.1, 0.1, 100.0);
        let (l, s) = ([0.0, 0.0, 5.0], [0.0, 0.0, -5.0]);
        // A large source without cluster distances: the ray stands.
        near(w.obstruct_query(GameId::Halo2, l, s, &huge()).detail.obstruction, 0.02);
        w.bsps[0].h2_cluster_distances = far_clusters();
        w.invalidate();
        // With distances: the cluster path, no ray.
        let r = w.obstruct_query(GameId::Halo2, l, s, &huge());
        near(r.detail.obstruction, 1.0 - 10.0 / 266.0);
        assert!(r.first_hit.is_none());
        // Entry +68 (ignore position): obstruction 0, whatever the wall.
        let ignored = ObstructionQuery { huge_transmission: true, ignore_position: true, ..ObstructionQuery::default() };
        assert_eq!(w.obstruct_query(GameId::Halo2, l, s, &ignored).detail, ObstructionDetail::default());
        // Halo 2 has no dead band or hit bonus (the H3 branch is not its).
        near(w.obstruct_query(GameId::Halo2, l, s, &ObstructionQuery::default()).detail.obstruction, 0.02);
    }

    #[test]
    fn h2_cluster_path_is_one_minus_distance_over_distance_plus_path() {
        // Listener above the slab (cluster 0), source below (cluster 1), 10 apart.
        let mut w = world(-0.1, 0.1, 100.0);
        assert_eq!(w.h2_cluster_path_obstruction([0.0, 0.0, 5.0], [0.0, 0.0, -5.0]), None, "no distance source");
        w.bsps[0].h2_cluster_distances = far_clusters();
        near(w.h2_cluster_path_obstruction([0.0, 0.0, 5.0], [0.0, 0.0, -5.0]).unwrap(), 1.0 - 10.0 / (10.0 + 256.0));
        // One cluster: 0.
        assert_eq!(w.h2_cluster_path_obstruction([0.0, 0.0, 5.0], [1.0, 0.0, 6.0]), Some(0.0));
        // A zero path distance: nothing obstructs.
        w.bsps[0].h2_cluster_distances = Some(Arc::new(H2ClusterDistances::Audibility { cluster_count: 2, bounds: (1.0, 2.0), codes: vec![0] }));
        near(w.h2_cluster_path_obstruction([0.0, 0.0, 5.0], [0.0, 0.0, -5.0]).unwrap(), 0.0);
    }

    /// `elongation` (Halo 2 MCC kit): empty `sound PAS data`, an `audibility`
    /// row 0 with 861 codes for 42 clusters, so the selection takes the
    /// audibility source (acoustic-dsp.md H2 row).
    #[test]
    fn h2_elongation_takes_audibility_row_zero() {
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::Halo2) else { return };
        let tag = kit.tags().tag((b"sbsp", "scenarios\\multi\\elongation\\elongation")).expect("elongation's BSP reads");
        let root = tag.root();
        assert_eq!(root.field("sound PAS data").and_then(|f| f.as_data()).map_or(0, <[u8]>::len), 0, "elongation stores no sound PAS bytes");
        let distances = H2ClusterDistances::read(&root).expect("a distance source");
        let H2ClusterDistances::Audibility { cluster_count, codes, .. } = &distances else { panic!("audibility row 0 is chosen: {distances:?}") };
        assert_eq!(*cluster_count, 42);
        assert_eq!(codes.len(), 861);
        for a in 0..42u16 {
            for b in 0..42u16 {
                let d = distances.distance(a, b).expect("every pair has a distance");
                assert!(d.is_finite() && d >= 0.0, "({a}, {b}) = {d}");
                assert_eq!(Some(d), distances.distance(b, a));
            }
        }
    }

    #[test]
    fn h2_high_charity_rebuilds_the_machine_mapping_from_loose_tags() {
        use crate::objects::object_placement::{CreationOptions, ObjectInputs, level_objects};
        use crate::scenario::scenario_zone_state::LevelInputs;

        let Some(kit) = crate::tag_files::test_kits::kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let bsp = tags.tag((b"sbsp", "scenarios\\solo\\07a_highcharity\\high_2")).expect("high_2 structure");
        let mapping = bsp.root().elements("audibility").first().expect("an audibility row").elements("machine door mapping");
        assert_eq!(mapping.len(), 31);
        assert!(mapping.iter().all(|entry| entry.read_int_any("machine door index") == Some(-1)));

        let inputs = LevelInputs {
            scenario: "scenarios\\solo\\07a_highcharity\\07a_highcharity",
            selection: Some(BspSelection::SingleBsp(2)),
            creation: CreationOptions::default(),
            previous: None,
            threads: 1,
        };
        let mut level = Level::load(&tags, &inputs).expect("High Charity BSP 2");
        // The level can number its objects in a different order.
        Arc::make_mut(&mut level.objects).reverse();
        let objects = level_objects(&level, &ObjectInputs { cubemaps: &[], held_weapons: false }, &tags);
        let object = |id| placed_machines(&level, &objects).find(|(_, _, placement)| placement.unique_id == id).expect("created machine").0;
        let cluster = |cluster| ClusterReference { bsp: 2, cluster };
        let world = ObstructionWorld::read(&level, &objects, &tags, None);
        let game_portals = world.h2_doors.locations[&2].game_portals();
        let index = |portal| game_portals.iter().position(|&p| p == portal).expect("owned portal");
        assert!(index(1) < index(3), "resource row 28's datum predates row 31's even with reversed object numbers");
        // Resource machine 28 (unique ID 21067) owns cluster portal 1,
        // the first door PAS row, with back/front 42/84.
        assert_eq!(world.h2_door_source_cluster(object(21067), cluster(42)), Some(cluster(42)));
        assert_eq!(world.h2_door_source_cluster(object(21067), cluster(84)), Some(cluster(84)));
        // Resource machine 31 owns portal 3. Its front cluster (36)
        // is absent from both baked rows, so this listener gets no override.
        assert_eq!(world.h2_door_source_cluster(object(21300), cluster(93)), Some(cluster(93)));
        assert_eq!(world.h2_door_source_cluster(object(21300), cluster(36)), None);
        assert_eq!(world.h2_door_source_cluster(object(669515907), cluster(42)), None, "a platform never answers for a door portal");
        // The same level again is the same world.
        assert!(Arc::ptr_eq(&world, &ObstructionWorld::read(&level, &objects, &tags, Some(&world))));
    }

    #[test]
    fn h2_competing_doors_choose_a_survivor_only_at_activation() {
        use super::h2_doors::{ConnectedMachine, portal_candidates};
        use crate::visibility::visibility_collection::{BspPortals, ClusterPortals, PortalFlags};
        use crate::visibility::visibility_portal_activation::DoorPortals;

        let portal = Portal {
            back: 1,
            front: 0,
            plane: RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d: 0.0 },
            vertices: vec![pt(-1.0, -1.0, 0.0), pt(1.0, -1.0, 0.0), pt(1.0, 1.0, 0.0), pt(-1.0, 1.0, 0.0)],
            flags: PortalFlags { door: true, ..Default::default() },
            centroid: RealPoint3d::default(),
            radius: 1.5,
        };
        let bsp = BspPortals { portals: vec![portal], clusters: vec![ClusterPortals { portals: vec![0], ..Default::default() }; 2], ..Default::default() };
        let portals = PortalGraph { bsps: vec![bsp], doors: vec![DoorPortals { bsp: 0, portals: vec![0], device_id: None }], ..Default::default() };
        let (far, close) = (ObjectIndex(0), ObjectIndex(1));
        let machine = |object, z| ConnectedMachine { object, sphere: BoundingSphere { center: [0.0, 0.0, z], radius: 2.0 }, clusters: vec![cref(0), cref(1)] };
        // The one nearer the portal is the later one in the datum order.
        let both = [machine(far, 0.8), machine(close, 0.3)];
        // Listener 0 uses the front PAS row, which selects the back
        // cluster (1), distinct from the two machines' root cluster (0).
        let activated = |machines: &[ConnectedMachine]| {
            let mut world = h2_door_test_world_with_machines(&[(0, 10, 0), (1, 20, 1)]);
            let mut locations = H2DoorLocations::new(2, Arc::from([0b01u32, 0b10]), vec![0]);
            locations.set_candidates(portal_candidates(&portals, machines).remove(&0).unwrap_or_default());
            world.h2_doors.locations.insert(0, locations);
            world
        };
        let owner = |world: &ObstructionWorld, state: &H2DoorState| {
            let answers: Vec<_> = [far, close].into_iter().filter(|&object| state.source_cluster(world, object, cref(0)) == Some(cref(1))).collect();
            assert!(answers.len() < 2, "one machine at most answers for a portal");
            answers.first().copied()
        };
        let world = activated(&both);
        let mut live = world.h2_door_state();
        assert_eq!(owner(&world, &live), Some(close));

        // Deleting the live machine takes its portals; the other one is not
        // promoted, and the level's own activation is as it was.
        live.remove_level_objects(&[close]);
        assert_eq!(owner(&world, &live), None);
        assert_eq!(owner(&world, &world.h2_door_state()), Some(close));

        // An edit that keeps both keeps the owner; one that replaces its
        // definition does not, and another activation chooses again.
        let mut live = world.h2_door_state();
        live.remap_level_objects(&world, &activated(&both));
        assert_eq!(owner(&world, &live), Some(close));
        let mut edited = activated(&both[..1]);
        edited.h2_door_machines.get_mut(&close).expect("the replaced machine").definition.path = "platform".to_owned();
        live.remap_level_objects(&world, &edited);
        assert_eq!(owner(&edited, &live), None);
        assert_eq!(owner(&edited, &edited.h2_door_state()), Some(far));

        // A machine that reaches neither cluster, or whose sphere stops
        // short of the portal, cannot own it.
        let elsewhere = ConnectedMachine { clusters: Vec::new(), ..machine(close, 0.3) };
        let away = machine(close, 4.0);
        for other in [elsewhere, away] {
            let world = activated(&[machine(far, 0.8), other]);
            assert_eq!(owner(&world, &world.h2_door_state()), Some(far));
        }
        let none = activated(&[]);
        assert_eq!(owner(&none, &none.h2_door_state()), None);
    }

    #[test]
    fn h2_selection_prefers_audibility_row_zero_then_the_pas_bytes() {
        // Any row 0 wins, even with no codes (the game then asserts on the lookup).
        let both = H2ClusterDistances::select(2, Some(((1.0, 2.0), vec![])), Some(&[0x10u8][..])).unwrap();
        assert!(matches!(both, H2ClusterDistances::Audibility { .. }));
        assert_eq!(both.distance(0, 1), None);
        let pas = H2ClusterDistances::select(2, None, Some(&[0x10u8][..])).unwrap();
        near(pas.distance(1, 0).unwrap(), 16.0 * 256.0 / 127.0);
        let none = H2ClusterDistances::select(42, None, Some(&[][..])).unwrap_err();
        assert!(none.contains("42 clusters"), "{none}");
        assert!(H2ClusterDistances::select(42, None, None).is_err());
    }

    /// Halo 2's object location (`0x86E9E0`, `0x8733E0`): the bounding
    /// sphere's center decides; with the center in the slab, a new object
    /// takes the first leaf its sphere reaches (the lower one, back first),
    /// a reconnecting one, or a sphere reaching no leaf, its origin's.
    #[test]
    fn h2_object_location_takes_the_center_then_the_sphere_then_the_origin() {
        let w = world(-0.1, 0.1, 100.0);
        let above = [0.0, 0.0, 5.0];
        assert_eq!(w.h2_object_location([0.0, 0.0, -3.0], 0.5, above, true), Some(cref(1)), "the center wins over the origin");
        assert_eq!(w.h2_object_location([0.0; 3], 0.5, above, true), Some(cref(1)), "the sphere's first leaf");
        assert_eq!(w.h2_object_location([0.0; 3], 0.5, above, false), Some(cref(0)), "a reconnect skips the sphere");
        assert_eq!(w.h2_object_location([0.0; 3], 0.05, above, true), Some(cref(0)), "a sphere inside the slab reaches no leaf");
        assert_eq!(w.h2_object_location([0.0; 3], 0.05, [0.0; 3], true), None);
    }

    /// The other titles' root object location: the sphere's center first,
    /// then what each looks for next, for a new object and a moved one.
    #[test]
    fn object_location_follows_each_titles_rule() {
        let w = world(-0.1, 0.1, 100.0);
        let sphere = |z: f32, radius: f32| BoundingSphere { center: [0.0, 0.0, z], radius };
        let (inside, below) = ([0.0; 3], [0.0, 0.0, -5.0]);
        for game in [GameId::HaloCe, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            for creating in [true, false] {
                assert_eq!(w.object_location(game, &sphere(3.0, 0.5), below, creating), Some(cref(0)), "{game:?}: the center wins over the origin");
            }
        }
        for creating in [true, false] {
            assert_eq!(w.object_location(GameId::HaloCe, &sphere(0.0, 0.5), below, creating), Some(cref(1)), "the origin");
            assert_eq!(w.object_location(GameId::HaloCe, &sphere(0.0, 0.5), inside, creating), None);
        }
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            assert!(w.object_location(game, &sphere(0.0, 0.5), inside, true).is_some(), "{game:?}: a new object is found where its sphere touches");
            assert_eq!(w.object_location(game, &sphere(0.0, 0.05), below, true), Some(cref(1)), "{game:?}: a sphere touching nothing leaves the origin");
            assert_eq!(w.object_location(game, &sphere(0.0, 0.5), below, false), Some(cref(0)), "{game:?}: a moved object is looked for a little higher, not at its origin");
        }
    }

    /// The listener's and the source's own locations decide the clusters and
    /// rooms; the ray still runs between the two points.
    #[test]
    fn given_locations_replace_the_clusters_at_the_points() {
        let (above, below, solid) = ([0.0, 0.0, 2.0], [0.0, 0.0, -2.0], [0.0; 3]);
        let source = |cluster| ObstructionQuery { source_cluster: Some(cref(cluster)), ..ObstructionQuery::default() };
        let listener = |cluster| ObstructionQuery { listener_cluster: Some(cref(cluster)), ..ObstructionQuery::default() };
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            let w = world(-0.1, 0.1, 100.0);
            assert!(w.obstruct_query(game, above, below, &ObstructionQuery::default()).detail.exclusion > 0.0, "{game:?}: two rooms");
            for (what, query) in [("source", source(0)), ("listener", listener(1))] {
                let d = w.obstruct_query(game, above, below, &query).detail;
                assert_eq!((d.exclusion, d.door_occlusion), (0.0, 0.0), "{game:?}: the {what}'s location shares the other's room");
                // Only ODST still casts the ray inside one cluster.
                near(d.obstruction, if game == GameId::Halo3Odst { 0.05 } else { 0.0 });
            }
            // A listener outside every cluster has no room of its own; the
            // cluster it was last in has.
            assert_eq!(w.obstruct_query(game, solid, below, &ObstructionQuery::default()).detail.exclusion, 0.0, "{game:?}");
            assert!(w.obstruct_query(game, solid, below, &listener(0)).detail.exclusion > 0.0, "{game:?}: the held cluster");
        }
        // Halo 2's large sources: the path between the two locations.
        let mut w = world(-0.1, 0.1, 100.0);
        w.bsps[0].h2_cluster_distances = far_clusters();
        let path = |from: [f32; 3], query: ObstructionQuery| w.obstruct_query(GameId::Halo2, from, below, &ObstructionQuery { huge_transmission: true, ..query }).detail.obstruction;
        near(path(above, ObstructionQuery::default()), 1.0 - 4.0 / 260.0);
        near(path(above, source(0)), 0.0);
        near(path(above, listener(1)), 0.0);
        near(path(solid, listener(0)), 1.0 - 2.0 / 258.0);
    }

    /// Halo 3 on: a door machine's impulse plays from the cluster beside its
    /// first portal, on the side the listener's room is on.
    #[test]
    fn a_door_machine_sounds_from_the_listeners_side_of_its_portal() {
        let mut w = world(-0.001, 0.001, 1.0);
        w.doors = vec![DoorOccluder { bsp: 0, game_portal: 3, sides: [vec![cref(0)], vec![cref(1)]], candidates: Vec::new(), near_clusters: Some([cref(5), cref(6)]) }];
        let device = |created: u32, game_portals: Range<u16>| DoorDevice { unique_id: created, created: Some(ObjectIndex(created)), bsp: 0, game_portals, occlusion_bounds: (0.0, 0.6) };
        w.devices = vec![device(7, 3..5), device(8, 4..5)];
        w.rooms = HashMap::from([(cref(2), cref(1))]);
        assert_eq!(w.door_source_cluster(ObjectIndex(7), cref(0)), Some(cref(5)));
        assert_eq!(w.door_source_cluster(ObjectIndex(7), cref(1)), Some(cref(6)));
        assert_eq!(w.door_source_cluster(ObjectIndex(7), cref(2)), Some(cref(6)), "the listener's room decides, not its cluster");
        assert_eq!(w.door_source_cluster(ObjectIndex(7), cref(3)), None, "a room neither side reaches");
        assert_eq!(w.door_source_cluster(ObjectIndex(8), cref(0)), None, "a portal with no door occluder");
        assert_eq!(w.door_source_cluster(ObjectIndex(9), cref(0)), None, "a machine that drives no door");
    }
}
