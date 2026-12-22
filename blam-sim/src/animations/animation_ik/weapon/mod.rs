//! A held weapon's IK points: the arm bent so the hand reaches a marker of the
//! weapon, as `inverse_kinematics_adjust_matrices` does, and the clips the
//! game keeps them on through.

use std::sync::Arc;

use blam_tags::math::matrix_math::{Matrix4, axis_of, matrix_of, place_of, rigid_inverse};
use blam_tags::math::real_math::{cross, dot, minus, plus, scaled, unit_by_reciprocal};

use crate::animations::animation_ik::solve::{BoundSolver, carry};
use crate::animations::animation_pose::{SkeletonCache, matrix_of_columns};
use crate::objects::object_definitions::ModelMarker;

/// Clips the game runs without weapon IK, by the last word of their names.
/// Halo CE's rule, whose clip names are space-separated: Halo 2 and later
/// split on `:` and go through `UnitHolds` instead.
/// `unit_animation_weapon_ik` turns it off for an action, a soft ping, and
/// the states of `unit_animation_set_state` these play in.
const NO_WEAPON_IK: &[&str] = &[
    // Actions.
    "disarm",
    "drop",
    "ready",
    "put-away",
    "reload",
    "reload-1",
    "reload-2",
    "melee",
    "throw-grenade",
    "overheat",
    // States.
    "airborne-dead",
    "landing-dead",
    "enter",
    "exit",
    "melee-airborne",
    "melee-continuous",
    "resurrect-front",
    "resurrect-back",
    "leap-start",
    "leap-airborne",
    "leap-melee",
    // Impulses, which `unit_start_animation_impulse` plays in one state.
    "dive-front",
    "dive-back",
    "dive-left",
    "dive-right",
    "surprise-front",
    "surprise-back",
    "berserk",
    "evade-left",
    "evade-right",
    "signal-move",
    "signal-attack",
    "warn",
    "celebrate",
    "panic",
    // Pings, by the part of the body hit.
    "head",
    "chest",
    "gut",
    "l-arm",
    "r-arm",
    "l-hand",
    "r-hand",
    "l-leg",
    "r-leg",
    "l-thigh",
    "r-thigh",
    "l-foot",
    "r-foot",
];

/// Whether the game keeps a held weapon's IK points on through a clip.
pub fn clip_runs_weapon_ik(clip: &str) -> bool {
    let last = clip.rsplit(' ').next().unwrap_or(clip);
    // `%1` numbers a clip's permutations.
    !NO_WEAPON_IK.contains(&last.split('%').next().unwrap_or(last))
}

/// What bends a unit's limbs after its clips (`ClipPlay::weapon_ik`). The hands
/// come first whatever their order in the list, then what the clip solves
/// itself, in its order.
#[derive(Debug, Clone)]
pub enum WeaponIk {
    /// A hand held to the weapon, by the graph's IK points.
    Hand(HandIk),
    /// One of the clip's own solvers, bound to the unit
    /// ([`clip_ik`](crate::animations::animation_ik::solve::clip_ik)).
    Clip(Arc<dyn BoundSolver>),
}

/// How a unit holds an object: rigidly on one of its nodes, a marker of the
/// object on one of its own.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeaponHold {
    node: usize,
    /// The object's origin, on that node.
    place: Matrix4,
}

impl WeaponHold {
    /// `on`: the unit's marker that holds it, `ModelMarker::node` and
    /// `ModelMarker::local`. `by`: the object's marker it is held by; `None`:
    /// its origin.
    pub fn new(node: usize, on: &[f32; 12], by: Option<&ModelMarker>) -> Self {
        let from_marker = by.map_or(Matrix4::IDENTITY, |marker| rigid_inverse(&matrix_of_columns(&marker.frame)));
        Self { node, place: matrix_of_columns(on) * from_marker }
    }

    /// The unit's node the object rides on.
    pub fn node(&self) -> usize {
        self.node
    }

    /// Where a marker of the object sits on that node.
    pub fn place(&self, marker: &ModelMarker) -> Matrix4 {
        self.place * matrix_of_columns(&marker.frame)
    }
}

/// A hand held to a marker of the weapon: an IK point of the animations.
#[derive(Debug, Clone, PartialEq)]
pub struct HandIk {
    /// Which clips hold it: a Halo CE weapon class, the second word of their
    /// space-separated names. Halo 2 and later choose their clips through
    /// `UnitHolds`, not [`Self::runs_through`].
    scope: String,
    hand: usize,
    elbow: usize,
    shoulder: usize,
    /// From the marker on the hand to its node.
    hand_from_marker: Matrix4,
    /// The node the weapon rides on, and where on it the weapon's marker sits.
    weapon_node: usize,
    grip: Matrix4,
}

impl HandIk {
    pub fn hand(&self) -> usize {
        self.hand
    }

    /// Whether a clip is one of the held weapon's, played with IK on, by
    /// Halo CE's space-separated clip names.
    pub fn runs_through(&self, clip: &str) -> bool {
        clip.split(' ')
            .any(|word| word.eq_ignore_ascii_case(&self.scope))
            && clip_runs_weapon_ik(clip)
    }

    /// Pose the arm. `worlds` holds each node's posed transform.
    pub(in crate::animations) fn apply(&self, model: &SkeletonCache, worlds: &mut [Matrix4]) {
        let Some(&weapon) = worlds.get(self.weapon_node) else {
            return;
        };
        let desired = weapon * self.grip * self.hand_from_marker;
        let mut arm = [self.shoulder, self.elbow, self.hand].map(|node| worlds.get(node).copied());
        let [Some(shoulder), Some(elbow), Some(hand)] = &mut arm else {
            return;
        };
        let was = *hand;
        reach_with_arm(desired, shoulder, elbow, hand);
        (worlds[self.shoulder], worlds[self.elbow], worlds[self.hand]) = (*shoulder, *elbow, *hand);
        // `render_model_adjust_hand`: what it did to the hand, from there down.
        let moved = *hand * rigid_inverse(&was);
        carry(model, worlds, self.hand, None, &moved);
    }
}

/// An IK point of a held weapon: the unit's `marker` brought to the weapon's
/// `attach_to`, each the first of its name. `None` if either is missing, or the
/// marker's node has no arm above it. `unit` and `weapon` are the two models'
/// markers.
pub fn weapon_ik(
    (model, unit): (&SkeletonCache, &[ModelMarker]),
    weapon: &[ModelMarker],
    hold: &WeaponHold,
    scope: &str,
    marker: &str,
    attach_to: &str,
) -> Option<WeaponIk> {
    let named = |markers: &[ModelMarker], name: &str| {
        markers.iter().position(|marker| marker.group.eq_ignore_ascii_case(name))
    };
    let on_hand = &unit[named(unit, marker)?];
    let on_weapon = &weapon[named(weapon, attach_to)?];
    let hand = usize::from(on_hand.node);
    let elbow = model.parent(hand)?;
    let shoulder = model.parent(elbow)?;
    Some(WeaponIk::Hand(HandIk {
        scope: scope.to_owned(),
        hand,
        elbow,
        shoulder,
        hand_from_marker: rigid_inverse(&matrix_of_columns(&on_hand.local)),
        weapon_node: hold.node,
        grip: hold.place(on_weapon),
    }))
}

/// `inverse_kinematics_adjust_matrices` keeps the arm this much short of straight.
const LONGEST_REACH: f32 = 0.98;

/// `inverse_kinematics_adjust_matrices`: bend at the elbow, on the side it
/// already bends, so the hand reaches `desired`.
fn reach_with_arm(
    desired: Matrix4,
    shoulder: &mut Matrix4,
    elbow: &mut Matrix4,
    hand: &mut Matrix4,
) {
    let start = place_of(shoulder);
    let joint = place_of(elbow);
    let upper = dot(minus(joint, start), minus(joint, start)).sqrt();
    let fore = dot(minus(place_of(hand), joint), minus(place_of(hand), joint)).sqrt();
    let to_goal = minus(place_of(&desired), start);
    let mut reach = dot(to_goal, to_goal).sqrt();
    if reach < 0.0001 {
        return;
    }
    let toward = scaled(to_goal, 1.0 / reach);
    let side = unit_by_reciprocal(cross(toward, minus(joint, start)));
    let bend = cross(side, toward);
    let mut goal = desired;
    let longest = (upper + fore) * LONGEST_REACH;
    // An arm with no length has nothing to bend.
    if longest < 0.0001 {
        return;
    }
    if longest < reach {
        reach = longest;
        let place = plus(start, scaled(toward, reach));
        (0..3).for_each(|row| goal.m[row][3] = place[row]);
    }
    let along = (reach * reach + upper * upper - fore * fore) / (reach * 2.0);
    let out = (upper * upper - along * along).max(0.0).sqrt();
    // A bone's first axis runs down it, and its second stays as near as it can.
    let aimed = |x: [f32; 3], up: [f32; 3], place: [f32; 3]| {
        let z = unit_by_reciprocal(cross(x, up));
        matrix_of([x, cross(z, x), z], place)
    };
    let upper_axis = unit_by_reciprocal(plus(scaled(toward, along), scaled(bend, out)));
    let fore_axis = unit_by_reciprocal(plus(scaled(toward, reach - along), scaled(bend, -out)));
    let bent = plus(start, scaled(upper_axis, upper));
    *elbow = aimed(fore_axis, axis_of(elbow, 1), bent);
    *shoulder = aimed(upper_axis, axis_of(shoulder, 1), start);
    *hand = goal;
}

#[cfg(test)]
mod weapon_tests;
