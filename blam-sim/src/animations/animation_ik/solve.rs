//! What every game's IK poses with: the markers a target names, the
//! two-bone solve that brings an effector to one, and the solvers a clip
//! carries, which pose after its sampled frames.

use std::sync::Arc;

use blam_tags::animation::{AnimationClip, ModelAnimationGraph};
use blam_tags::math::RealOrientation;
use blam_tags::math::matrix_math::{Matrix4, axis_of, matrix_of, place_of, rigid_inverse};
use blam_tags::math::real_math::{cross, dot, minus, plus, scaled, unit_by_reciprocal};

use crate::animations::animation_ik::weapon::{WeaponHold, WeaponIk};
use crate::animations::animation_pose::{ClipLayer, NodeMap, SkeletonCache, matrix_of_columns, orientation_of};
use crate::animations::ik_chains_reach::ReachIkChains;
use crate::animations::ik_sets_halo4::H4IkSet;
use crate::objects::object_definitions::ModelMarker;

/// What a clip solves after its sampled pose and the held weapon's IK, as its
/// graph has it: Halo 4's IK set, Reach's IK chains. It belongs to the clip and
/// names its markers; a unit that plays the clip binds it to its own
/// ([`clip_ik`]).
pub trait PoseSolver: std::fmt::Debug + Send + Sync {
    /// The solver for a unit that has `markers` and whose nodes `nodes` gives.
    /// `None`: it has none of the markers.
    fn bind(&self, markers: &[IkMarker], nodes: &NodeMap) -> Option<Arc<dyn BoundSolver>>;

    /// How the clip lies over a pose, when it is this that the clip carries
    /// here: a layer solves nothing and is never bound.
    fn layer(&self) -> Option<&ClipLayer> {
        None
    }
}

/// A [`PoseSolver`] with its nodes and markers found, so that a frame looks
/// nothing up by name.
pub trait BoundSolver: std::fmt::Debug + Send + Sync {
    /// Solve on the posed `worlds`, between two frames of the clip by the share
    /// of the second.
    fn solve(&self, model: &SkeletonCache, worlds: &mut [Matrix4], frames: (usize, usize, f32));
}

/// `ClipPose::solvers` of clip `clip` of `graphs[0]` (its parents after it),
/// `decoded` from `bytes`: how it lies over a pose, then what it solves after
/// its sampled pose, in the order it solves: Halo 4's IK set, then Reach's IK
/// chains, which Halo 4's graphs carry too. Every graph is read for each, as
/// each reads only what names it.
pub fn read_pose_solvers(
    graphs: &[Arc<ModelAnimationGraph>],
    clip: usize,
    decoded: &AnimationClip,
    bytes: &[u8],
) -> Vec<Arc<dyn PoseSolver>> {
    let Some(graph) = graphs.first() else { return Vec::new() };
    let layer = ClipLayer::of(graph, clip, decoded, bytes).map(|layer| Arc::new(layer) as Arc<dyn PoseSolver>);
    let set = H4IkSet::of(graph, clip).map(|set| Arc::new(set) as Arc<dyn PoseSolver>);
    let chains = ReachIkChains::of(graphs, clip, bytes).map(|chains| Arc::new(chains) as Arc<dyn PoseSolver>);
    layer.into_iter().chain(set).chain(chains).collect()
}

/// `ClipPose::solvers` for a unit that plays the clip: `markers` are its own
/// and those of what it holds ([`ik_markers`]), `nodes` gives the clip's nodes
/// on its model.
pub fn clip_ik(solvers: &[Arc<dyn PoseSolver>], markers: &[IkMarker], nodes: &NodeMap) -> Vec<WeaponIk> {
    solvers.iter().filter_map(|solver| solver.bind(markers, nodes)).map(WeaponIk::Clip).collect()
}

/// Whose marker a target is relative to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IkHolder {
    /// The unit's own.
    Unit,
    /// The object the unit rides in (Halo 4's IK sets); the preview places
    /// none.
    Parent,
    /// Its primary weapon's (owner 1) or its secondary's (owner 2).
    Weapon(u8),
}

/// A marker an IK target can name: the unit's node it rides and where it sits
/// on that node.
#[derive(Debug, Clone, PartialEq)]
pub struct IkMarker {
    pub holder: IkHolder,
    pub name: String,
    pub node: usize,
    pub local: Matrix4,
}

/// Each of `markers`, a model's, by its first of a name, as
/// `object_get_markers_by_string_id` takes the first. `hold`: how the unit
/// holds the object they belong to; `None` for the unit's own.
pub fn ik_markers(markers: &[ModelMarker], holder: IkHolder, hold: Option<&WeaponHold>) -> Vec<IkMarker> {
    let mut out: Vec<IkMarker> = Vec::new();
    for marker in markers {
        if out.iter().any(|known| known.name.eq_ignore_ascii_case(&marker.group)) {
            continue;
        }
        let (node, local) = match hold {
            Some(hold) => (hold.node(), hold.place(marker)),
            None => (usize::from(marker.node), matrix_of_columns(&marker.local)),
        };
        out.push(IkMarker { holder, name: marker.group.clone(), node, local });
    }
    out
}

/// The marker a target names.
pub(in crate::animations) fn named<'a>(markers: &'a [IkMarker], holder: IkHolder, name: &str) -> Option<&'a IkMarker> {
    markers.iter().find(|marker| marker.holder == holder && marker.name.eq_ignore_ascii_case(name))
}

/// A matrix with its axes made unit length: `matrix4x3_to_orientation` with
/// the scale forced to 1.
pub(in crate::animations) fn unscaled(matrix: &Matrix4) -> Matrix4 {
    matrix_of(
        [0, 1, 2].map(|axis| unit_by_reciprocal(axis_of(matrix, axis))),
        place_of(matrix),
    )
}

/// Only the turn of `matrix`.
fn turn_of(matrix: &Matrix4) -> Matrix4 {
    matrix_of([0, 1, 2].map(|axis| axis_of(matrix, axis)), [0.0; 3])
}

/// `a × b`, unit length; where they lie along each other, `a` crossed with
/// the global up, or failing that the global left, as the frame builders
/// fall back on global axes.
fn square(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    for other in [b, [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]] {
        let crossed = cross(a, other);
        if dot(crossed, crossed) > 1e-10 {
            return unit_by_reciprocal(crossed);
        }
    }
    [0.0, 0.0, 1.0]
}

/// `frame_forward_up`'s axes: forward along `forward`, up as near `up` as
/// it can be, left square to both.
fn frame_forward_up(forward: [f32; 3], up: [f32; 3]) -> [[f32; 3]; 3] {
    let forward = unit_by_reciprocal(forward);
    let left = square(up, forward);
    [forward, left, cross(forward, left)]
}

/// `frame_forward_left`'s up: square to `forward` and `left`.
fn up_of_forward_left(forward: [f32; 3], left: [f32; 3]) -> [f32; 3] {
    square(unit_by_reciprocal(forward), unit_by_reciprocal(left))
}

/// `ik_alignment`: the turn that takes `matrix`'s forward exactly along
/// `bone`, as a turn to apply after it.
fn ik_alignment(matrix: &Matrix4, bone: [f32; 3]) -> Matrix4 {
    let forward = unit_by_reciprocal(bone);
    if dot(forward, unit_by_reciprocal(axis_of(matrix, 0))) >= 1.0 - 1e-4 {
        return Matrix4::IDENTITY;
    }
    let mut second = [0.0, 0.0, 1.0];
    if dot(forward, second).abs() >= 1.0 - 1e-4 {
        second = [0.0, 1.0, 0.0];
    }
    let up = unit_by_reciprocal(cross(forward, cross(forward, second)));
    let left = unit_by_reciprocal(cross(up, forward));
    let aligned = matrix_of([forward, left, cross(forward, left)], [0.0; 3]);
    rigid_inverse(&turn_of(matrix)) * aligned
}

/// Everything that hangs below `node` moved by `moved`, but for its child `but`
/// and what hangs below that (`model_adjust_node_matrices_children_recursive`,
/// and `render_model_adjust_hand` for a held weapon's hand).
pub(super) fn carry(model: &SkeletonCache, worlds: &mut [Matrix4], node: usize, but: Option<usize>, moved: &Matrix4) {
    for &child in model.children(node) {
        if Some(child) == but {
            continue;
        }
        if let Some(world) = worlds.get_mut(child) {
            *world = *moved * *world;
        }
        carry(model, worlds, child, None, moved);
    }
}

/// `render_model_apply_two_bone_ik` with `g_enable_new_ik_method`: the
/// effector's parent and grandparent turned so it reaches `desired`, taking
/// its turn, then what hangs off each moved along with it.
pub(in crate::animations) fn two_bone_ik(
    model: &SkeletonCache,
    worlds: &mut [Matrix4],
    effector: usize,
    mut desired: Matrix4,
    weight: f32,
    pole: Option<[f32; 3]>,
) {
    let Some(joint) = model.parent(effector) else {
        return;
    };
    let Some(base) = model.parent(joint) else {
        return;
    };
    let (Some(&e_old), Some(&j_old), Some(&a_old)) =
        (worlds.get(effector), worlds.get(joint), worlds.get(base))
    else {
        return;
    };
    if (weight - 1.0).abs() >= 1e-4 {
        let RealOrientation { rotation, translation, .. } = orientation_of(&e_old);
        let to = orientation_of(&desired);
        let place = translation + (to.translation - translation) * weight;
        desired = Matrix4::from_loc_rot_scale(place, rotation.nlerp(to.rotation, weight), 1.0);
    }
    let (mut a, mut j, mut e) = (a_old, j_old, e_old);
    let (a_at, j_at, e_at) = (place_of(&a), place_of(&j), place_of(&e));
    let upper_bone = minus(j_at, a_at);
    let lower_bone = minus(e_at, j_at);
    let toward_pole = unit_by_reciprocal(pole.map_or(upper_bone, |pole| minus(pole, a_at)));
    let align_a = ik_alignment(&a, upper_bone);
    a = a * align_a;
    let align_j = ik_alignment(&j, lower_bone);
    j = j * align_j;
    let (upper, lower) = (
        dot(upper_bone, upper_bone).sqrt(),
        dot(lower_bone, lower_bone).sqrt(),
    );
    if upper > 1e-4 && lower > 1e-4 {
        let reach = unit_by_reciprocal(minus(e_at, a_at));
        let to_goal = minus(place_of(&desired), a_at);
        let length = dot(to_goal, to_goal).sqrt();
        let toward = if length > 0.0 {
            scaled(to_goal, 1.0 / length)
        } else {
            reach
        };
        let longest = 0.98 * (upper + lower);
        // Bones of one length fold flat, so a target on the base joint would
        // ask for no distance at all and the law of cosines below would
        // divide by zero. Keep the hand a hair off the base instead.
        let shortest = longest.min(1.02 * (upper - lower).abs()).max(1e-4);
        let distance = length.clamp(shortest, longest);
        let hand_at = plus(a_at, scaled(toward, distance));
        let bend_up = up_of_forward_left(reach, toward_pole);
        let [forward, left, _] = frame_forward_up(toward, bend_up);
        let cosine =
            (lower * lower - distance * distance - upper * upper) / (-2.0 * distance * upper);
        let sine = (1.0 - cosine * cosine).max(1e-8).sqrt();
        let elbow = plus(
            a_at,
            scaled(plus(scaled(forward, cosine), scaled(left, sine)), upper),
        );
        let joint_axes = frame_forward_up(minus(hand_at, elbow), axis_of(&j, 2));
        let base_axes = frame_forward_up(minus(elbow, a_at), axis_of(&a, 2));
        a = matrix_of(base_axes, a_at);
        j = matrix_of(joint_axes, elbow);
        e = matrix_of(
            [0, 1, 2].map(|axis| unit_by_reciprocal(axis_of(&desired, axis))),
            hand_at,
        );
    }
    a = a * rigid_inverse(&align_a);
    j = j * rigid_inverse(&align_j);
    // The root never moves: its solve runs on a copy.
    let root = model.parent(base).is_none();
    let moved = |new: &Matrix4, old: &Matrix4| *new * rigid_inverse(old);
    let (d_e, d_j, d_a) = (
        moved(&e, &e_old),
        moved(&j, &j_old),
        if root {
            Matrix4::IDENTITY
        } else {
            moved(&a, &a_old)
        },
    );
    if !root {
        worlds[base] = a;
    }
    worlds[joint] = j;
    worlds[effector] = e;
    carry(model, worlds, effector, None, &d_e);
    carry(model, worlds, joint, Some(effector), &d_j);
    carry(model, worlds, base, Some(joint), &d_a);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::render_model_markers::RenderModelPreviewNode;
    use blam_tags::math::matrix_math::translation;
    use blam_tags::math::real_math::distance;
    use blam_tags::math::{RealPoint3d, RealQuaternion};

    /// What hangs below a node moves with it, each once; a side that is left
    /// out keeps all that hangs on it.
    #[test]
    fn what_hangs_below_a_node_is_carried_once() {
        let model = SkeletonCache::of(&[node("root", -1), node("spine", 0), node("arm", 1), node("hand", 2), node("leg", 0)]);
        let moved = |from: usize, but: Option<usize>| {
            let mut worlds = vec![Matrix4::IDENTITY; 5];
            carry(&model, &mut worlds, from, but, &at([1.0, 0.0, 0.0]));
            worlds.iter().map(|world| place_of(world)[0]).collect::<Vec<_>>()
        };
        assert_eq!(moved(1, None), [0.0, 0.0, 1.0, 1.0, 0.0]);
        assert_eq!(moved(0, None), [0.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(moved(0, Some(1)), [0.0, 0.0, 0.0, 0.0, 1.0]);
    }

    /// The unit's own markers sit on their own nodes, a held object's on the
    /// node that holds it; the first of a name counts.
    #[test]
    fn a_held_objects_markers_ride_the_node_that_holds_it() {
        let marker = |group: &str, node: u16, x: f32| ModelMarker {
            group: group.to_owned(),
            region: None,
            permutation: None,
            node,
            frame: translation([x, 0.0, 0.0]),
            local: translation([x, 1.0, 0.0]),
        };
        let markers = [marker("grip", 2, 3.0), marker("Grip", 4, 9.0), marker("muzzle", 1, 5.0)];
        let own = ik_markers(&markers, IkHolder::Unit, None);
        assert_eq!(own.iter().map(|marker| (marker.name.as_str(), marker.node)).collect::<Vec<_>>(), [("grip", 2), ("muzzle", 1)]);
        assert_eq!(place_of(&own[0].local), [3.0, 1.0, 0.0]);
        let hold = WeaponHold::new(7, &translation([0.0, 0.0, 2.0]), Some(&markers[0]));
        let held = ik_markers(&markers, IkHolder::Weapon(1), Some(&hold));
        assert_eq!(held.iter().map(|marker| marker.node).collect::<Vec<_>>(), [7, 7]);
        assert_eq!(place_of(&held[1].local), [2.0, 0.0, 2.0], "from the grip, not from the weapon's origin");
        assert!(named(&held, IkHolder::Weapon(1), "MUZZLE").is_some());
        assert!(named(&held, IkHolder::Weapon(2), "muzzle").is_none());
    }

    fn node(name: &str, parent: i16) -> RenderModelPreviewNode {
        RenderModelPreviewNode {
            name: name.to_owned(),
            parent,
            ..Default::default()
        }
    }

    fn at(place: [f32; 3]) -> Matrix4 {
        matrix_of([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], place)
    }

    /// A root, a shoulder, an upper arm and forearm of 1 each along x, a
    /// hand, and a finger off the hand.
    fn arm() -> (SkeletonCache, Vec<Matrix4>) {
        let model = SkeletonCache::of(&[
            node("root", -1),
            node("upper", 0),
            node("fore", 1),
            node("hand", 2),
            node("finger", 3),
        ]);
        let worlds = vec![
            at([0.0; 3]),
            at([0.0; 3]),
            at([1.0, 0.0, 0.0]),
            at([2.0, 0.0, 0.0]),
            at([2.5, 0.0, 0.0]),
        ];
        (model, worlds)
    }

    #[test]
    fn the_hand_lands_on_a_target_in_reach_with_its_turn() {
        let (model, mut worlds) = arm();
        let turned = Matrix4::from_loc_rot_scale(
            RealPoint3d {
                x: 1.2,
                y: 0.8,
                z: 0.3,
            },
            RealQuaternion::IDENTITY,
            1.0,
        );
        let turned = turned
            * matrix_of(
                [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                [0.0; 3],
            );
        two_bone_ik(&model, &mut worlds, 3, turned, 1.0, None);
        assert!(
            distance(place_of(&worlds[3]), [1.2, 0.8, 0.3]) < 1e-4,
            "{:?}",
            place_of(&worlds[3])
        );
        assert!(
            distance(axis_of(&worlds[3], 0), [0.0, 1.0, 0.0]) < 1e-4,
            "the hand takes the target's turn"
        );
        assert!(
            (distance(place_of(&worlds[2]), place_of(&worlds[1])) - 1.0).abs() < 1e-4,
            "the upper arm keeps its length"
        );
        assert!(
            (distance(place_of(&worlds[3]), place_of(&worlds[2])) - 1.0).abs() < 1e-4,
            "and the forearm its"
        );
        assert!(
            (distance(place_of(&worlds[4]), place_of(&worlds[3])) - 0.5).abs() < 1e-4,
            "the finger goes with the hand"
        );
    }

    #[test]
    fn a_target_on_the_shoulder_of_an_even_arm_gives_finite_matrices() {
        let (model, mut worlds) = arm();
        two_bone_ik(&model, &mut worlds, 3, at([0.0; 3]), 1.0, None);
        for (index, world) in worlds.iter().enumerate() {
            let values = [
                place_of(world),
                axis_of(world, 0),
                axis_of(world, 1),
                axis_of(world, 2),
            ];
            assert!(
                values.iter().flatten().all(|value| value.is_finite()),
                "node {index}: {values:?}"
            );
        }
    }

    #[test]
    fn a_base_that_is_the_root_keeps_its_matrix_and_its_other_children() {
        let model = SkeletonCache::of(&[
            node("upper", -1),
            node("fore", 0),
            node("hand", 1),
            node("side", 0),
        ]);
        let mut worlds = vec![
            at([0.0; 3]),
            at([1.0, 0.0, 0.0]),
            at([2.0, 0.0, 0.0]),
            at([0.0, 0.0, 1.0]),
        ];
        two_bone_ik(&model, &mut worlds, 2, at([1.2, 0.8, 0.3]), 1.0, None);
        assert!(
            distance(place_of(&worlds[2]), [1.2, 0.8, 0.3]) < 1e-4,
            "the hand still reaches: {:?}",
            place_of(&worlds[2])
        );
        assert_eq!(place_of(&worlds[0]), [0.0; 3], "the root stays put");
        for axis in 0..3 {
            let mut unit = [0.0; 3];
            unit[axis] = 1.0;
            assert!(
                distance(axis_of(&worlds[0], axis), unit) < 1e-5,
                "the root keeps its turn on axis {axis}: {:?}",
                axis_of(&worlds[0], axis)
            );
        }
        assert!(
            distance(place_of(&worlds[3]), [0.0, 0.0, 1.0]) < 1e-5,
            "the root's other child is left alone: {:?}",
            place_of(&worlds[3])
        );
    }

    #[test]
    fn a_target_out_of_reach_takes_the_arm_to_its_limit() {
        let (model, mut worlds) = arm();
        two_bone_ik(&model, &mut worlds, 3, at([5.0, 0.0, 0.0]), 1.0, None);
        assert!(
            (place_of(&worlds[3])[0] - 1.96).abs() < 1e-4,
            "0.98 of the arm: {:?}",
            place_of(&worlds[3])
        );
    }

    #[test]
    fn half_weight_reaches_half_way() {
        let (model, mut worlds) = arm();
        let target = [1.0, 1.0, 0.0];
        two_bone_ik(&model, &mut worlds, 3, at(target), 0.5, None);
        assert!(
            distance(place_of(&worlds[3]), [1.5, 0.5, 0.0]) < 1e-4,
            "{:?}",
            place_of(&worlds[3])
        );
    }
}
