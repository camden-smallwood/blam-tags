//! Posing a skeleton by hand, for viewing: joints dragged over the bind pose or
//! over whatever an animation poses.
//!
//! A pose is a turn, a move and a scale per node, laid over the pose beneath
//! after the animation and the game's IK. A drag of a joint only turns: a bone
//! is a node's offset from its parent, which no turn changes, so nothing
//! stretches. It turns the chain of nodes above the joint, solved by FABRIK,
//! and works on that chain alone.
//!
//! Where the physics model limits a joint, the pose keeps to its limits as the
//! game's ragdolls do (`c_havok_component::create_constraint`, Halo 3
//! 0x1803206F0): a ragdoll joint's twist about its frame's forward, its cone
//! about forward and its angle off the plane square to left; a limited hinge's
//! turn about up, measured from left.

use blam_tags::math::matrix_math::Matrix4;
use blam_tags::math::real_math::{cross, distance, dot, length, minus};
use blam_tags::math::{RealOrientation, RealPoint3d, RealQuaternion, RealVector3d};

use crate::animations::animation_pose::{PosedSkeleton, SkeletonCache, matrix_of_columns, on_parent, orientation_of};
use crate::animations::animation_pose_solver::{JointLimit, LimitKind};

/// How many nodes above a dragged joint turn to follow it, unless told
/// otherwise: an arm for a hand, a leg for a foot.
pub const DEFAULT_CHAIN: usize = 2;

/// The least and the most a node is scaled by hand: never to nothing.
pub const SCALE_RANGE: [f32; 2] = [0.05, 20.0];

/// A pose set by hand: local rotations and places per node, kept within
/// `JointLimit`s.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LocalPose {
    /// What is laid over each node's place on its parent as the pose beneath
    /// has it: a turn about the node's own origin in its parent's frame, a move
    /// in that frame (a root's in the space of the object), and a scale that
    /// carries down. A node past the list is as it is beneath.
    pub local: Vec<RealOrientation>,
    /// The nodes that `local` moves at all.
    pub changed: Vec<bool>,
}

impl LocalPose {
    /// Turn `node` further by `by`, a turn about its origin in its parent's
    /// frame ([`PosedSkeleton::turn_about`]), and hold it to its limits.
    /// `limits` are bound to the skeleton ([`SkeletonCache::bind_limits`]).
    pub fn rotate(&mut self, node: usize, by: RealQuaternion, limits: &[JointLimit]) {
        debug_assert!(limits.iter().all(|limit| limit.bound.is_some()), "limits that are bound to no skeleton hold nothing");
        self.turn(node, by);
        for limit in limits {
            let Some(bound) = limit.bound.as_ref().filter(|bound| bound.sides.moving() == node) else {
                continue;
            };
            // In the frame of the node the two paths leave from.
            let turn = held_turn(limit, bound.sides, self.turn_down(&bound.to_a), self.turn_down(&bound.to_b));
            let path = if bound.sides.b_moves { &bound.to_b } else { &bound.to_a };
            if let (Some(turn), Some((_, above))) = (turn, path.split_last()) {
                let parent = self.turn_down(above);
                self.turn(node, in_frame(parent, turn));
            }
        }
    }

    /// Bring `node` to `target`, in the space of the object, by turning the
    /// [`DEFAULT_CHAIN`] nodes above it, each held to its limits. `model` is
    /// the skeleton as it stands beneath this pose
    /// ([`SkeletonCache::over`] while a clip plays).
    pub fn reach(&mut self, model: &SkeletonCache, node: usize, target: [f32; 3], limits: &[JointLimit]) {
        self.reach_by(model, node, DEFAULT_CHAIN, target, limits);
    }

    /// [`Self::reach`] with a chain of `links` nodes; a node with fewer above
    /// it turns all it has.
    ///
    /// FABRIK (Aristidou and Lasenby) places the chain's joints, each bone its
    /// own length: a target out of reach straightens the chain toward it; one
    /// in reach takes passes back from the target and forward from the fixed
    /// root until the joint lands on it. Each node then takes the least swing
    /// that carries its child onto its new place, root first, which adds no
    /// twist.
    pub fn reach_by(&mut self, model: &SkeletonCache, node: usize, links: usize, target: [f32; 3], limits: &[JointLimit]) {
        if let Some(mut limb) = Limb::of(model, self, node, links) {
            let held = limb.held(limits);
            limb.reach(self, target, &held);
        }
    }

    /// [`Self::reach_by`] for a joint held to a gizmo's axis or plane: `from`
    /// (where the joint was last brought, on the line) and `target` both lie on
    /// it, and the joint goes no further from `from` toward `target` than the
    /// chain (and its limits) can take it exactly. Where [`Self::reach_by`]
    /// would point the chain at a target out of reach, which carries the joint
    /// off the line, this stops it at the furthest point toward the target it
    /// lands on. The point it was brought to, for the next step to search from.
    pub fn reach_held(
        &mut self,
        model: &SkeletonCache,
        node: usize,
        links: usize,
        (from, target): ([f32; 3], [f32; 3]),
        limits: &[JointLimit],
    ) -> [f32; 3] {
        let Some(mut limb) = Limb::of(model, self, node, links) else { return from };
        let held = limb.held(limits);
        let tolerance = 2e-3 * limb.length().max(1e-3);
        let start = limb.turns(self);
        // The chain's turns where it lands on `goal`.
        let mut lands = |goal: [f32; 3]| {
            limb.set_turns(self, &start);
            limb.reach(self, goal, &held);
            (distance(limb.tip(), goal) <= tolerance).then(|| limb.turns(self))
        };
        let mut best = lands(target).map(|turns| (turns, target));
        if best.is_none() {
            let (mut low, mut high) = (0.0_f32, 1.0_f32);
            for _ in 0..HELD_TRIALS {
                let middle = 0.5 * (low + high);
                let goal = std::array::from_fn(|axis| from[axis] + (target[axis] - from[axis]) * middle);
                match lands(goal) {
                    Some(turns) => {
                        best = Some((turns, goal));
                        low = middle;
                    }
                    None => high = middle,
                }
            }
        }
        let (turns, goal) = best.unwrap_or((start, from));
        limb.set_turns(self, &turns);
        goal
    }

    /// One node back to the pose beneath, or all of them.
    pub fn reset(&mut self, node: Option<usize>) {
        match node {
            Some(node) => self.set(node, RealOrientation::IDENTITY),
            None => *self = Self::default(),
        }
    }

    /// Scale `node`, and all below it, to `scale` times what it is beneath,
    /// held within [`SCALE_RANGE`].
    pub fn set_scale(&mut self, node: usize, scale: f32) {
        let [least, most] = SCALE_RANGE;
        self.set(node, RealOrientation { scale: scale.clamp(least, most), ..self.of(node) });
    }

    /// Move `node` by `offset` from where it is beneath: a root in the space of
    /// the object, which moves the whole skeleton, any other in its parent's.
    pub fn set_offset(&mut self, node: usize, offset: [f32; 3]) {
        let [x, y, z] = offset;
        self.set(node, RealOrientation { translation: RealPoint3d { x, y, z }, ..self.of(node) });
    }

    /// Whether any node is posed.
    pub fn is_posed(&self) -> bool {
        self.changed.contains(&true)
    }

    /// Lay the pose over `worlds`, every node's place in the object as posed
    /// beneath. A node that is not posed and hangs on none that is keeps its
    /// place to the bit.
    pub(super) fn lay(&self, model: &SkeletonCache, worlds: &mut [Matrix4]) {
        #[cfg(any(test, feature = "test-support"))]
        crate::game::game_counters::bump(&crate::game::game_counters::POSE_APPLY_CALLS);
        if !self.is_posed() {
            return;
        }
        let beneath = worlds.to_vec();
        let mut moved = vec![false; worlds.len()];
        for &node in model.order() {
            let parent = model.parent(node);
            let changed = self.is_changed(node);
            if !changed && !parent.is_some_and(|parent| moved[parent]) {
                continue;
            }
            let mut local = match parent {
                Some(parent) => beneath[parent].inverse() * beneath[node],
                None => beneath[node],
            };
            if changed {
                let own = self.laid(node, orientation_of(&local));
                local = Matrix4::from_loc_rot_scale(own.translation, own.rotation, own.scale);
            }
            worlds[node] = match parent {
                Some(parent) => worlds[parent] * local,
                None => local,
            };
            moved[node] = true;
        }
    }

    /// What is laid over `node`.
    fn of(&self, node: usize) -> RealOrientation {
        self.local.get(node).copied().unwrap_or_default()
    }

    fn is_changed(&self, node: usize) -> bool {
        self.changed.get(node) == Some(&true)
    }

    fn set(&mut self, node: usize, local: RealOrientation) {
        let nodes = self.local.len().max(self.changed.len()).max(node + 1);
        self.local.resize(nodes, RealOrientation::IDENTITY);
        self.changed.resize(nodes, false);
        self.local[node] = local;
        self.changed[node] = local != RealOrientation::IDENTITY;
    }

    fn turn(&mut self, node: usize, by: RealQuaternion) {
        let before = self.of(node);
        self.set(node, RealOrientation { rotation: (by * before.rotation).normalized(), ..before });
    }

    /// `node`'s place on its parent, `beneath` without this pose.
    fn laid(&self, node: usize, beneath: RealOrientation) -> RealOrientation {
        if !self.is_changed(node) {
            return beneath;
        }
        let own = self.of(node);
        RealOrientation {
            rotation: (own.rotation * beneath.rotation).normalized(),
            translation: beneath.translation + own.translation.as_vector(),
            scale: beneath.scale * own.scale,
        }
    }

    /// [`Self::laid`] over the skeleton's own rest.
    fn on_rest(&self, model: &SkeletonCache, node: usize) -> RealOrientation {
        self.laid(node, model.rest.get(node).copied().unwrap_or_default())
    }

    /// How `node` is turned in the object.
    fn turn_of(&self, model: &SkeletonCache, node: usize) -> RealQuaternion {
        std::iter::successors(Some(node), |&at| model.parent(at))
            .fold(RealQuaternion::IDENTITY, |below, at| self.on_rest(model, at).rotation * below)
            .normalized()
    }

    /// How the last node of a path is turned in the frame the path leaves from.
    fn turn_down(&self, path: &[(usize, RealQuaternion)]) -> RealQuaternion {
        path.iter()
            .fold(RealQuaternion::IDENTITY, |above, &(node, rest)| {
                let own = if self.is_changed(node) { self.of(node).rotation } else { RealQuaternion::IDENTITY };
                above * own * rest
            })
            .normalized()
    }
}

impl PosedSkeleton {
    /// A turn of `node` by `angle` radians about `axis`, a unit vector in the
    /// space of the object, as [`LocalPose::rotate`] takes it: in the frame of
    /// the node's parent.
    pub fn turn_about(&self, model: &SkeletonCache, node: usize, axis: [f32; 3], angle: f32) -> RealQuaternion {
        let parent = model.parent(node).and_then(|parent| self.worlds.get(parent));
        let parent = parent.map_or(RealQuaternion::IDENTITY, |parent| orientation_of(&matrix_of_columns(parent)).rotation);
        let [i, j, k] = axis;
        in_frame(parent, about(RealVector3d { i, j, k }, angle))
    }

    /// Which way `node`'s bone runs in the object, unit length, to twist it
    /// about: to its first child, or from its parent where it has none. `None`:
    /// it has neither, or they stand in one place.
    pub fn bone(&self, model: &SkeletonCache, node: usize) -> Option<[f32; 3]> {
        let at = |node: usize| self.worlds.get(node).map(|world| [world[9], world[10], world[11]]);
        let bone = match model.children(node).first() {
            Some(&child) => minus(at(child)?, at(node)?),
            None => minus(at(node)?, at(model.parent(node)?)?),
        };
        let long = length(bone);
        (long >= 1e-6).then(|| bone.map(|axis| axis / long))
    }
}

// =============================================================================
// Limits on a skeleton
// =============================================================================

/// The two nodes of a limit, and which of them a hold turns: whichever hangs
/// below the other. Halo 3 and Reach name the parent `node a`, but Halo 2's
/// ragdolls and all of Halo 4's name the child first (thigh, then pelvis); the
/// limit is on B's frame against A's either way, as Havok takes it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Sides {
    a: usize,
    b: usize,
    b_moves: bool,
}

impl Sides {
    /// Found by name, as the game's model node maps match a physics model's
    /// nodes to its render model's.
    fn of(model: &SkeletonCache, limit: &JointLimit) -> Option<Self> {
        let (a, b) = (model.find(&limit.a)?, model.find(&limit.b)?);
        (a != b).then(|| Self { a, b, b_moves: !model.descends(a, b) })
    }

    fn moving(self) -> usize {
        if self.b_moves { self.b } else { self.a }
    }

    fn still(self) -> usize {
        if self.b_moves { self.a } else { self.b }
    }
}

/// Where a limit's nodes are in a skeleton: from the node they both hang on
/// down to each, with how each node on the way is turned at rest.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct BoundLimit {
    sides: Sides,
    to_a: Box<[(usize, RealQuaternion)]>,
    to_b: Box<[(usize, RealQuaternion)]>,
}

impl SkeletonCache {
    /// Those of `limits` whose two nodes this skeleton has, for a hand pose to
    /// be held to ([`LocalPose::rotate`]), parents first, so a joint is held
    /// before what hangs below it. While a clip plays they are bound to the
    /// skeleton as it stands beneath the hand pose ([`Self::over`]).
    pub fn bind_limits(&self, limits: &[JointLimit]) -> Vec<JointLimit> {
        let path = |node: usize, other: usize| -> Box<[(usize, RealQuaternion)]> {
            let mut path: Vec<(usize, RealQuaternion)> = std::iter::successors(Some(node), |&at| self.parent(at))
                .take_while(|&at| !self.descends(other, at))
                .map(|at| (at, self.rest[at].rotation))
                .collect();
            path.reverse();
            path.into()
        };
        let mut bound: Vec<(usize, JointLimit)> = limits
            .iter()
            .filter_map(|limit| {
                let sides = Sides::of(self, limit)?;
                let bound = BoundLimit { sides, to_a: path(sides.a, sides.b), to_b: path(sides.b, sides.a) };
                Some((self.rank(sides.moving()), JointLimit { bound: Some(bound), ..limit.clone() }))
            })
            .collect();
        bound.sort_by_key(|(rank, _)| *rank);
        bound.into_iter().map(|(_, limit)| limit).collect()
    }
}

/// The turn that brings `limit`'s moving node within it, from how the two nodes
/// are turned now, all in one frame. `None`: it is within.
fn held_turn(limit: &JointLimit, sides: Sides, a: RealQuaternion, b: RealQuaternion) -> Option<RealQuaternion> {
    let (frame_a, frame_b, relative) = frames_of(limit, a, b);
    let held = match limit.kind {
        LimitKind::Ragdoll { twist, cone, plane } => hold_ragdoll(relative, twist, cone, plane),
        LimitKind::Hinge { angle } => hold_hinge(relative, angle),
    };
    turn_onto(sides, (frame_a, frame_b), held)
}

/// The frames of a limit's two sides, and B's in A's.
fn frames_of(limit: &JointLimit, a: RealQuaternion, b: RealQuaternion) -> (RealQuaternion, RealQuaternion, RealQuaternion) {
    let (frame_a, frame_b) = (a * limit.frame_a, b * limit.frame_b);
    (frame_a, frame_b, (frame_a.conjugate() * frame_b).normalized())
}

/// The turn of the moving node that has B's frame stand at `held` in A's: B
/// turned onto `A · held` where B moves, A onto `B · held⁻¹` where A does.
/// `None`: it stands there.
fn turn_onto(
    sides: Sides,
    (frame_a, frame_b): (RealQuaternion, RealQuaternion),
    held: RealQuaternion,
) -> Option<RealQuaternion> {
    let turn = if sides.b_moves {
        (frame_a * held).normalized() * frame_b.conjugate()
    } else {
        (frame_b * held.conjugate()).normalized() * frame_a.conjugate()
    }
    .normalized();
    ((turn.w.abs() - 1.0).abs() >= 1e-7).then_some(turn)
}

// =============================================================================
// A chain that reaches
// =============================================================================

/// Passes of the solve each drag event takes, at most.
const ITERATIONS: usize = 12;
/// Rounds of placing and holding to limits each drag event takes.
const LIMIT_ROUNDS: usize = 4;
/// Passes of [`Limb::refine`] each drag event takes, at most.
const REFINE_PASSES: usize = 8;
/// Trials of [`LocalPose::reach_held`]'s search along the way to a target out
/// of reach.
const HELD_TRIALS: usize = 12;
/// How far into its larger side a limited hinge is bent before a chain through
/// it is placed.
const HINGE_SEED: f32 = 5.0 * std::f32::consts::PI / 180.0;

/// A joint and the nodes above it that turn to bring it somewhere, and where
/// each stands in the object. Nothing above them moves, and nothing beside them
/// is asked for its place, so a turn costs the nodes below it in the chain.
struct Limb<'m> {
    model: &'m SkeletonCache,
    /// The chain's furthest node first, the joint last.
    nodes: Vec<usize>,
    /// What the first of them hangs on.
    above: RealOrientation,
    places: Vec<RealOrientation>,
}

/// A limit on one of a limb's nodes.
struct Held<'l> {
    limit: &'l JointLimit,
    sides: Sides,
    /// The moving node's number in [`Limb::nodes`].
    slot: usize,
}

impl<'m> Limb<'m> {
    /// `None`: the skeleton has no such joint.
    fn of(model: &'m SkeletonCache, pose: &LocalPose, joint: usize, links: usize) -> Option<Self> {
        if joint >= model.len() {
            return None;
        }
        let up = |from: Option<usize>| std::iter::successors(from, move |&at| model.parent(at));
        let mut nodes: Vec<usize> = up(Some(joint)).take(links.saturating_add(1)).collect();
        nodes.reverse();
        let above = up(nodes.first().and_then(|&first| model.parent(first)))
            .fold(RealOrientation::IDENTITY, |below, at| pose.on_rest(model, at).multiply(below));
        let mut limb = Self { model, places: vec![RealOrientation::IDENTITY; nodes.len()], nodes, above };
        limb.stand(pose, 0);
        Some(limb)
    }

    /// The number of the joint, one more than that of the node it hangs on.
    fn last(&self) -> usize {
        self.nodes.len() - 1
    }

    fn at(&self, slot: usize) -> [f32; 3] {
        self.places[slot].translation.to_array()
    }

    /// Where the joint is.
    fn tip(&self) -> [f32; 3] {
        self.at(self.last())
    }

    /// Of the straightened chain.
    fn length(&self) -> f32 {
        (0..self.last()).map(|slot| distance(self.at(slot), self.at(slot + 1))).sum()
    }

    /// Those of `limits` that hold one of the chain's nodes, each against its
    /// other side, parents first.
    fn held<'l>(&self, limits: &'l [JointLimit]) -> Vec<Held<'l>> {
        let mut held: Vec<Held<'l>> = limits
            .iter()
            .filter_map(|limit| {
                let sides = match &limit.bound {
                    Some(bound) => bound.sides,
                    None => Sides::of(self.model, limit)?,
                };
                let slot = self.nodes[..self.last()].iter().position(|&node| node == sides.moving())?;
                Some(Held { limit, sides, slot })
            })
            .collect();
        held.sort_by_key(|held| held.slot);
        held
    }

    /// Place the nodes from number `from` on as `pose` has them.
    fn stand(&mut self, pose: &LocalPose, from: usize) {
        for slot in from..self.nodes.len() {
            let parent = self.parent(slot);
            self.places[slot] = on_parent(Some(parent), pose.on_rest(self.model, self.nodes[slot]));
        }
    }

    fn parent(&self, slot: usize) -> RealOrientation {
        slot.checked_sub(1).map_or(self.above, |parent| self.places[parent])
    }

    /// Turn a node by `turn`, a turn in the space of the object about its own
    /// origin.
    fn turn(&mut self, pose: &mut LocalPose, slot: usize, turn: RealQuaternion) {
        pose.turn(self.nodes[slot], in_frame(self.parent(slot).rotation, turn));
        self.stand(pose, slot);
    }

    /// What `pose` lays over the chain's nodes, to go back to.
    fn turns(&self, pose: &LocalPose) -> Vec<RealOrientation> {
        self.nodes.iter().map(|&node| pose.of(node)).collect()
    }

    fn set_turns(&mut self, pose: &mut LocalPose, turns: &[RealOrientation]) {
        for (&node, &local) in self.nodes.iter().zip(turns) {
            pose.set(node, local);
        }
        self.stand(pose, 0);
    }

    fn reach(&mut self, pose: &mut LocalPose, target: [f32; 3], held: &[Held<'_>]) {
        for limit in held {
            self.seed_hinge(pose, limit);
        }
        // Placed, then held to its limits, which may leave the joint short of
        // the target: placed again from there, a few times over.
        let rounds = if held.is_empty() { 1 } else { LIMIT_ROUNDS };
        for _ in 0..rounds {
            self.place(pose, target);
            for limit in held {
                self.hold(pose, limit);
            }
        }
        if !held.is_empty() {
            self.refine(pose, target, held);
        }
    }

    /// FABRIK's placing of the chain so the joint lands on `target`, and each
    /// node's swing onto it.
    fn place(&mut self, pose: &mut LocalPose, target: [f32; 3]) {
        let last = self.last();
        let mut places: Vec<[f32; 3]> = (0..=last).map(|slot| self.at(slot)).collect();
        let lengths: Vec<f32> = places.windows(2).map(|pair| distance(pair[0], pair[1])).collect();
        let reach_length: f32 = lengths.iter().sum();
        if reach_length <= 1e-6 {
            return;
        }
        let toward = |from: [f32; 3], to: [f32; 3], bone: f32| {
            let span = minus(to, from);
            let long = length(span);
            if long < 1e-9 { from } else { std::array::from_fn(|axis| from[axis] + span[axis] * bone / long) }
        };
        let root = places[0];
        if distance(root, target) >= reach_length {
            for slot in 0..last {
                places[slot + 1] = toward(places[slot], target, lengths[slot]);
            }
        } else {
            for _ in 0..ITERATIONS {
                if distance(places[last], target) < 1e-5 * reach_length {
                    break;
                }
                places[last] = target;
                for slot in (0..last).rev() {
                    places[slot] = toward(places[slot + 1], places[slot], lengths[slot]);
                }
                places[0] = root;
                for slot in 0..last {
                    places[slot + 1] = toward(places[slot], places[slot + 1], lengths[slot]);
                }
            }
        }
        // Each node, root first, swung so its child lands on its place.
        for slot in 0..last {
            if let Some(turn) = swing(self.at(slot), self.at(slot + 1), places[slot + 1]) {
                self.turn(pose, slot, turn);
            }
        }
    }

    /// Finish a limited chain's reach turning each node only as it can turn,
    /// nearest first (cyclic coordinate descent): a hinge about its own axis by
    /// the angle that best brings the joint to `target`, any other node by the
    /// least swing that points it there, each then held to its limit. FABRIK
    /// bends a chain in the plane of its joints, which a hinge's plane need not
    /// be; this lands the joint where the hinge lets it.
    fn refine(&mut self, pose: &mut LocalPose, target: [f32; 3], held: &[Held<'_>]) {
        let reach_length = self.length();
        for _ in 0..REFINE_PASSES {
            for slot in (0..self.last()).rev() {
                let (at, tip) = (self.at(slot), self.tip());
                if distance(tip, target) < 1e-5 * reach_length {
                    return;
                }
                let limit = held.iter().find(|held| held.slot == slot);
                let turn = match limit.map(|held| (held, held.limit.kind)) {
                    Some((held, LimitKind::Hinge { .. })) => {
                        // The hinge's axis, as the side that stays holds it.
                        let frame = if held.sides.b_moves { held.limit.frame_a } else { held.limit.frame_b };
                        let axis = (pose.turn_of(self.model, held.sides.still()) * frame) * UP;
                        turn_round(axis, minus(tip, at), minus(target, at))
                    }
                    Some((_, LimitKind::Ragdoll { .. })) | None => swing(at, tip, target),
                };
                let Some(turn) = turn else { continue };
                self.turn(pose, slot, turn);
                if let Some(held) = limit {
                    self.hold(pose, held);
                }
            }
        }
    }

    /// The limit's moving node turned so its frame keeps to the limit against
    /// the other's.
    fn hold(&mut self, pose: &mut LocalPose, held: &Held<'_>) {
        let (a, b) = self.sides(pose, held);
        if let Some(turn) = held_turn(held.limit, held.sides, a, b) {
            self.turn(pose, held.slot, turn);
        }
    }

    /// A limited hinge bent a little into its larger side (the way the joint
    /// bends) if it stands straight or bent the other way: FABRIK bends a chain
    /// the way it is already bent, so a knee a hair back in its bind pose would
    /// otherwise fold backward against its limit.
    fn seed_hinge(&mut self, pose: &mut LocalPose, held: &Held<'_>) {
        let LimitKind::Hinge { angle: [least, most] } = held.limit.kind else {
            return;
        };
        let side = if most.abs() >= least.abs() { most.signum() } else { least.signum() };
        let (a, b) = self.sides(pose, held);
        let (frame_a, frame_b, relative) = frames_of(held.limit, a, b);
        if hinge_angle(relative) * side >= HINGE_SEED {
            return;
        }
        if let Some(turn) = turn_onto(held.sides, (frame_a, frame_b), about(UP, -side * HINGE_SEED)) {
            self.turn(pose, held.slot, turn);
        }
    }

    /// How a limit's two nodes are turned in the object.
    fn sides(&self, pose: &LocalPose, held: &Held<'_>) -> (RealQuaternion, RealQuaternion) {
        (pose.turn_of(self.model, held.sides.a), pose.turn_of(self.model, held.sides.b))
    }
}

// =============================================================================
// Turns
// =============================================================================

const FORWARD: RealVector3d = RealVector3d { i: 1.0, j: 0.0, k: 0.0 };
const LEFT: RealVector3d = RealVector3d { i: 0.0, j: 1.0, k: 0.0 };
const UP: RealVector3d = RealVector3d { i: 0.0, j: 0.0, k: 1.0 };

/// `turn`, in the frame that `parent` is turned in, as the parent's own frame
/// has it: a node `P · q` turned by `D` is `P · (P⁻¹ D P) · q`.
fn in_frame(parent: RealQuaternion, turn: RealQuaternion) -> RealQuaternion {
    (parent.conjugate() * turn * parent).normalized()
}

/// The turn by `angle` radians about the unit `axis`.
fn about(axis: RealVector3d, angle: f32) -> RealQuaternion {
    let (sin, cos) = (angle * 0.5).sin_cos();
    RealQuaternion { i: axis.i * sin, j: axis.j * sin, k: axis.k * sin, w: cos }
}

/// The turn about `pivot` that carries `from` toward `to` across the sphere
/// about it. `None` where either lies on the pivot.
fn swing(pivot: [f32; 3], from: [f32; 3], to: [f32; 3]) -> Option<RealQuaternion> {
    let vector = |point: [f32; 3]| {
        let [i, j, k] = minus(point, pivot);
        RealVector3d { i, j, k }
    };
    let (from, to) = (vector(from), vector(to));
    if from.length() < 1e-6 || to.length() < 1e-6 {
        return None;
    }
    Some(RealQuaternion::shortest_arc(from.normalized(), to.normalized()))
}

/// The turn about `axis` alone that best brings `from` to `to`, both from a
/// point on it. `None` where either lies on it.
fn turn_round(axis: RealVector3d, from: [f32; 3], to: [f32; 3]) -> Option<RealQuaternion> {
    let along = axis.to_array();
    let flat = |offset: [f32; 3]| -> [f32; 3] {
        let lift = dot(offset, along);
        std::array::from_fn(|index| offset[index] - along[index] * lift)
    };
    let (from, to) = (flat(from), flat(to));
    if length(from) < 1e-6 || length(to) < 1e-6 {
        return None;
    }
    Some(about(axis, dot(cross(from, to), along).atan2(dot(from, to))))
}

/// A frame relative to its other side's, kept to a ragdoll joint's limits: its
/// forward (the twist axis) brought within the plane range off the plane square
/// to left, then within the cone about forward; its twist about forward
/// clamped.
fn hold_ragdoll(relative: RealQuaternion, twist: [f32; 2], cone: f32, plane: [f32; 2]) -> RealQuaternion {
    let direction = relative * FORWARD;
    let swing = RealQuaternion::shortest_arc(FORWARD, direction);
    let twisted = (swing.conjugate() * relative).normalized();
    let twist_angle = (2.0 * twisted.i.atan2(twisted.w) + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
        - std::f32::consts::PI;
    // Havok measures the twist as it does the hinge, the other way about
    // forward from the right hand (`hkInternalConstraintUtils_
    // inlineCalcRelativeAngle`, atan2 of `(m × ref B) · ref A` over
    // `ref B · ref A`): its range holds that measure.
    let twist_angle = -(-twist_angle).clamp(twist[0], twist[1]);
    // Off the plane square to left. Havok measures the angle away from left,
    // the other way to the angle toward it, as with the hinge: in its terms
    // the game's negated range lets each of the Chief's legs splay outward
    // but not cross the other, and each arm lift away from his body.
    let [x, y, z] = [direction.i, direction.j, direction.k];
    let elevation = -(-y.clamp(-1.0, 1.0).asin()).clamp(plane[0], plane[1]);
    let flat = (x * x + z * z).sqrt();
    let (fx, fz) = if flat > 1e-6 { (x / flat, z / flat) } else { (1.0, 0.0) };
    let mut held = [fx * elevation.cos(), elevation.sin(), fz * elevation.cos()];
    // Within the cone about forward.
    let off = held[0].clamp(-1.0, 1.0).acos();
    if off > cone {
        let side_length = length([0.0, held[1], held[2]]);
        held = if side_length > 1e-6 {
            [cone.cos(), held[1] / side_length * cone.sin(), held[2] / side_length * cone.sin()]
        } else {
            [1.0, 0.0, 0.0]
        };
    }
    let held = RealVector3d { i: held[0], j: held[1], k: held[2] };
    let swing = RealQuaternion::shortest_arc(FORWARD, held.normalized());
    (swing * about(FORWARD, twist_angle)).normalized()
}

/// A frame relative to its other side's, kept to a limited hinge: only its
/// turn about up, measured from left, within the range.
fn hold_hinge(relative: RealQuaternion, angle: [f32; 2]) -> RealQuaternion {
    about(UP, -hinge_angle(relative).clamp(angle[0], angle[1]))
}

/// A limited hinge's angle as Havok measures it: the turn of B's left from
/// A's, the other way about up from the right hand. The game negates the tag's
/// range for it, so a bend the tag's range allows is allowed here: the Chief's
/// elbow and knee bend to their tags' 75° and 60°, the way they bend, and 15°
/// the other.
fn hinge_angle(relative: RealQuaternion) -> f32 {
    let left = relative * LEFT;
    let turned = left.j.atan2(left.i) - LEFT.j.atan2(LEFT.i);
    -((turned + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animations::animation_pose::pose_at_rest;
    use crate::models::render_model_markers::RenderModelPreviewNode;

    fn near(a: [f32; 3], b: [f32; 3]) -> bool {
        distance(a, b) < 2e-4
    }

    fn degrees(value: f32) -> f32 {
        value.to_radians()
    }

    /// Nodes by their parents and their offsets from them, none turned.
    fn skeleton(nodes: &[(i16, [f32; 3])]) -> SkeletonCache {
        let nodes: Vec<RenderModelPreviewNode> = nodes
            .iter()
            .enumerate()
            .map(|(index, &(parent, bind_translation))| RenderModelPreviewNode {
                name: format!("node {index}"),
                parent,
                bind_translation,
                bind_rotation: [0.0, 0.0, 0.0, 1.0],
                ..Default::default()
            })
            .collect();
        SkeletonCache::of(&nodes)
    }

    /// A straight chain of `count` nodes a unit apart along x.
    fn line(count: usize) -> SkeletonCache {
        let nodes: Vec<_> = (0..count).map(|index| (index as i16 - 1, [if index == 0 { 0.0 } else { 1.0 }, 0.0, 0.0])).collect();
        skeleton(&nodes)
    }

    fn posed(model: &SkeletonCache, pose: &LocalPose) -> PosedSkeleton {
        let mut out = PosedSkeleton::default();
        pose_at_rest(model, Some(pose), &mut out);
        out
    }

    fn at(model: &SkeletonCache, pose: &LocalPose, node: usize) -> [f32; 3] {
        let world = posed(model, pose).worlds[node];
        [world[9], world[10], world[11]]
    }

    /// `node` turned by `angle` about `axis` of the object, over `pose`.
    fn turn(model: &SkeletonCache, pose: &mut LocalPose, node: usize, axis: RealVector3d, angle: f32, limits: &[JointLimit]) {
        let by = posed(model, pose).turn_about(model, node, axis.to_array(), angle);
        pose.rotate(node, by, limits);
    }

    fn hinge(a: &str, b: &str, angle: [f32; 2]) -> JointLimit {
        JointLimit {
            name: String::new(),
            a: a.to_owned(),
            b: b.to_owned(),
            frame_a: RealQuaternion::IDENTITY,
            frame_b: RealQuaternion::IDENTITY,
            kind: LimitKind::Hinge { angle: angle.map(degrees) },
            bound: None,
        }
    }

    /// Turning a joint and the one below it both by a quarter about up adds
    /// up: the tip swings a half turn round from where it pointed.
    #[test]
    fn nested_turns_add_up() {
        let (model, mut pose) = (line(3), LocalPose::default());
        for joint in [0, 1] {
            turn(&model, &mut pose, joint, UP, degrees(90.0), &[]);
        }
        assert!(near(at(&model, &pose, 1), [0.0, 1.0, 0.0]));
        assert!(near(at(&model, &pose, 2), [-1.0, 1.0, 0.0]), "{:?}", at(&model, &pose, 2));
    }

    /// Scaling the middle node scales it and carries down: it stays where it
    /// stands, the bone below it doubles. Back to 1, nothing is posed.
    #[test]
    fn a_scale_carries_down_and_leaves_the_joint_where_it_stands() {
        let (model, mut pose) = (line(3), LocalPose::default());
        pose.set_scale(1, 2.0);
        assert!(pose.is_posed());
        assert!(near(at(&model, &pose, 1), [1.0, 0.0, 0.0]));
        assert!(near(at(&model, &pose, 2), [3.0, 0.0, 0.0]), "{:?}", at(&model, &pose, 2));
        assert!((posed(&model, &pose).worlds[2][0] - 2.0).abs() < 1e-4);
        pose.set_scale(1, 1.0);
        assert!(!pose.is_posed());
        pose.set_scale(1, 0.0);
        assert_eq!(pose.local[1].scale, SCALE_RANGE[0], "never to nothing");
        pose.reset(Some(1));
        assert!(!pose.is_posed());
        pose.set_scale(1, 100.0);
        assert_eq!(pose.local[1].scale, SCALE_RANGE[1], "held at the most");
        pose.reset(None);
        assert_eq!(pose, LocalPose::default());
    }

    /// Moving the root carries every node with it, and a node that nothing
    /// moves keeps its place to the bit.
    #[test]
    fn a_pose_moves_what_hangs_below_and_nothing_else() {
        let (model, mut pose) = (line(3), LocalPose::default());
        pose.set_offset(0, [0.0, 0.0, 0.5]);
        for node in 0..3 {
            assert!(near(at(&model, &pose, node), [node as f32, 0.0, 0.5]));
        }
        let model = skeleton(&[(-1, [0.1, 0.2, 0.3]), (0, [0.7, 0.0, 0.1]), (0, [0.0, 0.3, 0.9]), (2, [0.3, 0.3, 0.3])]);
        let mut pose = LocalPose::default();
        let rest = posed(&model, &pose);
        turn(&model, &mut pose, 1, UP, 0.3, &[]);
        let turned = posed(&model, &pose);
        for node in [0, 2, 3] {
            assert_eq!(rest.worlds[node], turned.worlds[node]);
        }
        assert_ne!(rest.worlds[1], turned.worlds[1]);
    }

    /// A turn is kept in the parent's frame, so it rides along when the parent
    /// turns beneath it, as over an animation.
    #[test]
    fn a_turn_rides_its_parent() {
        let (model, mut pose) = (line(3), LocalPose::default());
        turn(&model, &mut pose, 1, UP, degrees(90.0), &[]);
        let mut animated = LocalPose::default();
        turn(&model, &mut animated, 0, UP, degrees(90.0), &[]);
        let beneath = model.over(&posed(&model, &animated));
        assert!(near(at(&beneath, &pose, 1), [0.0, 1.0, 0.0]));
        assert!(near(at(&beneath, &pose, 2), [-1.0, 1.0, 0.0]), "{:?}", at(&beneath, &pose, 2));
    }

    /// A twist spins a joint about its bone: the child on the bone stays, what
    /// lies off it goes round.
    #[test]
    fn a_twist_spins_only_what_lies_off_the_bone() {
        let model = skeleton(&[(-1, [0.0; 3]), (0, [1.0, 0.0, 0.0]), (1, [0.0, 1.0, 0.0])]);
        let mut pose = LocalPose::default();
        let rest = posed(&model, &pose);
        assert_eq!(rest.bone(&model, 2), Some([0.0, 1.0, 0.0]), "from its parent, as nothing hangs on it");
        let Some(bone) = rest.bone(&model, 0) else { panic!("it runs to node 1") };
        pose.rotate(0, rest.turn_about(&model, 0, bone, degrees(90.0)), &[]);
        assert!(near(at(&model, &pose, 1), [1.0, 0.0, 0.0]));
        assert!(near(at(&model, &pose, 2), [1.0, 0.0, 1.0]), "{:?}", at(&model, &pose, 2));
        let alone = line(1);
        assert_eq!(posed(&alone, &LocalPose::default()).bone(&alone, 0), None);
    }

    /// One drag event takes a chain's tip to a target within its reach, and
    /// every bone keeps its length.
    #[test]
    fn a_chain_reaches_a_target_in_reach_and_keeps_its_bones() {
        let (model, mut pose) = (line(4), LocalPose::default());
        let target = [1.5, 1.6, 0.4];
        pose.reach_by(&model, 3, 9, target, &[]);
        let places = [0, 1, 2, 3].map(|node| at(&model, &pose, node));
        assert!(distance(places[3], target) < 5e-3, "{places:?}");
        for pair in places.windows(2) {
            assert!((distance(pair[0], pair[1]) - 1.0).abs() < 1e-4, "{places:?}");
        }
        assert!(near(places[0], [0.0; 3]), "the chain's root stays");
        // The arm alone, without the node above it.
        let mut arm = LocalPose::default();
        arm.reach(&model, 3, [1.5, 1.0, 0.0], &[]);
        assert!(distance(at(&model, &arm, 3), [1.5, 1.0, 0.0]) < 5e-3);
        assert!(near(at(&model, &arm, 1), [1.0, 0.0, 0.0]));
    }

    /// A chain below a scaled node reaches with its bones as long as they now
    /// are: 2.6 from the root is past the unscaled reach of 2.
    #[test]
    fn a_scaled_chain_reaches_with_its_scaled_lengths() {
        let (model, mut pose) = (line(3), LocalPose::default());
        pose.set_scale(1, 2.0);
        let target = [1.8, 1.8, 0.4];
        pose.reach(&model, 2, target, &[]);
        assert!(distance(at(&model, &pose, 2), target) < 5e-3, "{:?}", at(&model, &pose, 2));
        assert!((distance(at(&model, &pose, 1), at(&model, &pose, 2)) - 2.0).abs() < 1e-3);
    }

    /// A target past the chain's reach straightens it toward the target at
    /// once; a joint with nothing above it, or none at all, moves nothing.
    #[test]
    fn a_target_out_of_reach_leaves_the_chain_pointing_at_it() {
        let (model, mut pose) = (line(3), LocalPose::default());
        pose.reach(&model, 2, [0.0, 10.0, 0.0], &[]);
        assert!(near(at(&model, &pose, 2), [0.0, 2.0, 0.0]), "{:?}", at(&model, &pose, 2));
        let mut still = LocalPose::default();
        still.reach(&model, 0, [5.0; 3], &[]);
        still.reach(&model, 7, [5.0; 3], &[]);
        assert!(!still.is_posed());
    }

    /// Held to a line, the joint stops at the furthest point of it that the
    /// chain can take it to, and stays on it.
    #[test]
    fn a_joint_held_to_a_line_stops_where_its_reach_ends() {
        let (model, mut pose) = (line(3), LocalPose::default());
        let from = [1.0, 0.0, 1.0];
        pose.reach(&model, 2, from, &[]);
        let stopped = pose.reach_held(&model, 2, DEFAULT_CHAIN, (from, [1.0, 0.0, 5.0]), &[]);
        assert_eq!([stopped[0], stopped[1]], [1.0, 0.0]);
        assert!(stopped[2] > 1.6 && stopped[2] < 1.74, "the line leaves its reach at 1.732: {stopped:?}");
        assert!(distance(at(&model, &pose, 2), stopped) < 5e-3);
        assert_eq!(pose.reach_held(&model, 2, DEFAULT_CHAIN, (stopped, from), &[]), from);
    }

    /// A joint that is brought back to where it was after the root moved: the
    /// chain above it takes up the move.
    #[test]
    fn a_joint_is_held_in_place_when_the_root_moves() {
        let model = skeleton(&[(-1, [0.0, 0.0, 2.0]), (0, [0.0, 0.5, -1.0]), (1, [0.0, -0.5, -1.0]), (2, [0.3, 0.0, 0.0])]);
        let mut pose = LocalPose::default();
        pose.set_offset(0, [0.0, 0.0, -0.3]);
        pose.reach(&model, 2, [0.0; 3], &[]);
        assert!(near(at(&model, &pose, 0), [0.0, 0.0, 1.7]), "the root moved");
        assert!(distance(at(&model, &pose, 2), [0.0; 3]) < 5e-3, "{:?}", at(&model, &pose, 2));
    }

    /// Limits are found by name, letter case aside, and held parents first;
    /// one between a node and itself or an unknown one is left out.
    #[test]
    fn limits_are_bound_to_the_nodes_that_are_there() {
        let model = line(3);
        let limits = [
            hinge("NODE 1", "node 2", [0.0, 1.0]),
            hinge("node 1", "node 1", [0.0, 1.0]),
            hinge("node 0", "node 9", [0.0, 1.0]),
            hinge("node 1", "node 0", [0.0, 1.0]),
        ];
        let moving: Vec<_> = model
            .bind_limits(&limits)
            .iter()
            .filter_map(|limit| limit.bound.as_ref().map(|bound| bound.sides.moving()))
            .collect();
        assert_eq!(moving, [1, 2], "whichever of the two hangs below the other");
    }

    /// Turned past its range a hinge stops at its end, the same whichever side
    /// the tag names first and however its parent stands. Havok's angle runs
    /// the other way about up, B against A.
    #[test]
    fn a_hinge_is_held_by_the_node_that_hangs_below() {
        let model = line(3);
        for (a, b, stop) in [("node 0", "node 1", 15.0), ("node 1", "node 0", 75.0)] {
            let limits = model.bind_limits(&[hinge(a, b, [-15.0, 75.0])]);
            let mut pose = LocalPose::default();
            turn(&model, &mut pose, 1, UP, degrees(100.0), &limits);
            let (sin, cos) = degrees(stop).sin_cos();
            assert!(near(at(&model, &pose, 2), [1.0 + cos, sin, 0.0]), "{a}: {:?}", at(&model, &pose, 2));
            turn(&model, &mut pose, 0, UP, degrees(90.0), &limits);
            turn(&model, &mut pose, 1, UP, degrees(100.0), &limits);
            assert!(near(at(&model, &pose, 2), [-sin, 1.0 + cos, 0.0]), "{a}: {:?}", at(&model, &pose, 2));
        }
    }

    /// Dragged to a place its elbow can only bend to the allowed way, an arm
    /// lands there with the elbow within its range, though it starts straight.
    #[test]
    fn a_dragged_chain_bends_its_hinge_the_way_it_bends() {
        let model = line(3);
        let limits = [hinge("node 0", "node 1", [-15.0, 75.0])];
        for limits in [model.bind_limits(&limits), limits.to_vec()] {
            let mut pose = LocalPose::default();
            let target = [1.02, -1.36, 0.0];
            pose.reach(&model, 2, target, &limits);
            assert!(distance(at(&model, &pose, 2), target) < 1e-2, "{:?}", at(&model, &pose, 2));
            let bend = hinge_angle(pose.local[1].rotation).to_degrees();
            assert!((60.0..66.0).contains(&bend), "{bend}");
            // Folded further than it goes, it stops at its end.
            pose.reach(&model, 2, [0.2, -0.2, 0.0], &limits);
            let bend = hinge_angle(pose.local[1].rotation).to_degrees();
            assert!((bend - 75.0).abs() < 0.1, "{bend}");
        }
    }

    /// Havok measures a ragdoll's twist the other way about forward from the
    /// right hand, as it does a hinge's angle: in a range of 0 to 10°, a
    /// right-handed twist of −8° is within, one of +8° is held at none.
    #[test]
    fn a_ragdolls_twist_is_held_in_havoks_measure() {
        let twist_of = |turn: RealQuaternion| 2.0 * turn.i.atan2(turn.w);
        let range = [0.0, degrees(10.0)];
        let quarter = std::f32::consts::FRAC_PI_2;
        let kept = hold_ragdoll(about(FORWARD, degrees(-8.0)), range, quarter, [-quarter, quarter]);
        assert!((twist_of(kept) - degrees(-8.0)).abs() < 1e-4, "{}", twist_of(kept).to_degrees());
        let stopped = hold_ragdoll(about(FORWARD, degrees(8.0)), range, quarter, [-quarter, quarter]);
        assert!(twist_of(stopped).abs() < 1e-4, "{}", twist_of(stopped).to_degrees());
    }

    /// A hinge keeps only its turn about up, within its range: a turn past the
    /// range stops at its end, and a turn about another axis is taken out.
    #[test]
    fn a_hinge_turns_only_about_up_and_within_range() {
        // Havok's angle runs the other way about up: a right-handed 100° turn
        // is -100°, past this range's -15° end.
        let range = [degrees(-15.0), degrees(75.0)];
        let held = hold_hinge(about(UP, degrees(100.0)), range);
        assert!((held.w - about(UP, degrees(15.0)).w).abs() < 1e-5 && held.k > 0.0);
        let bent = about(UP, degrees(-50.0));
        assert!(hold_hinge(bent, range).dot(bent).abs() > 1.0 - 1e-5, "within range, untouched");
        let sideways = (about(FORWARD, degrees(30.0)) * about(UP, degrees(20.0))).normalized();
        let up = hold_hinge(sideways, range) * UP;
        assert!((up.k - 1.0).abs() < 1e-5, "the hinge's axis stays put: {up:?}");
    }

    /// A ragdoll joint's twist axis stays within its cone, and its twist within
    /// range; a turn inside both is left alone.
    #[test]
    fn a_ragdoll_joint_keeps_to_its_cone_and_twist() {
        let (twist, cone, plane) = ([-15.0, 15.0].map(degrees), degrees(50.0), [-40.0, 40.0].map(degrees));
        let inside = (about(UP, degrees(20.0)) * about(FORWARD, degrees(5.0))).normalized();
        let held = hold_ragdoll(inside, twist, cone, plane);
        assert!(held.dot(inside).abs() > 1.0 - 1e-5, "inside its limits, untouched");
        // Swung about left, square to the plane range: the cone stops it.
        let direction = hold_ragdoll(about(LEFT, degrees(80.0)), twist, cone, plane) * FORWARD;
        assert!((direction.i.acos() - cone).abs() < 1e-3, "swung to the cone's edge");
        let held = hold_ragdoll(about(FORWARD, degrees(60.0)), twist, cone, plane);
        assert!((2.0 * held.i.atan2(held.w) - degrees(15.0)).abs() < 1e-3, "twist stops at its end");
        let leaned = RealVector3d { i: 0.5, j: 0.8, k: 0.0 }.normalized();
        let toward_left = RealQuaternion::shortest_arc(FORWARD, leaned);
        let direction = hold_ragdoll(toward_left, twist, degrees(80.0), plane) * FORWARD;
        assert!((direction.j.asin() - degrees(40.0)).abs() < 1e-3, "off the plane no further than its range");
    }
}
