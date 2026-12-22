//! Halo 4's IK sets (`process_ik_set`, X360 0x84B19FD0, MCC 0x140F16D10): on a
//! data-driven graph, before foot locking and the IK chains, each point of the
//! clip's IK set moves the node a unit's source marker rides so that marker
//! lands on a destination marker, usually the held weapon's, at full weight.
//! This is how a Spartan's left hand holds a rifle. See
//! `docs/h4-preview-research/objects.md` §3.6.

use std::sync::Arc;

use blam_tags::animation::{GraphIkPoint, ModelAnimationGraph};
use blam_tags::math::RealPoint3d;
use blam_tags::math::matrix_math::{Matrix4, rigid_inverse};

use crate::animations::animation_ik::solve::{BoundSolver, IkHolder, IkMarker, PoseSolver, named, two_bone_ik};
use crate::animations::animation_pose::{NodeMap, SkeletonCache};

/// The flag `disable` of an IK set's point.
const DISABLED: u16 = 1;

/// One point of an IK set: the `ik data` entry it names.
#[derive(Debug, Clone, PartialEq)]
struct H4IkPoint {
    /// On the unit; the node it rides is what moves.
    source: String,
    /// Whose `destination` marker it reaches for.
    holder: IkHolder,
    destination: String,
    /// A point the elbow or knee bends toward, in the unit's space.
    pole: Option<[f32; 3]>,
}

impl H4IkPoint {
    /// `None` for a point that attaches to "any child", which the game logs as
    /// not yet implemented.
    fn of(point: &GraphIkPoint) -> Option<Self> {
        let holder = match point.attach_to.as_str() {
            "parent" => IkHolder::Parent,
            "primary weapon" => IkHolder::Weapon(1),
            "secondary weapon" => IkHolder::Weapon(2),
            _ => return None,
        };
        Some(Self {
            source: point.source_marker.clone(),
            holder,
            destination: point.destination_marker.clone(),
            pole: (point.pole != RealPoint3d::ZERO).then(|| point.pole.to_array()),
        })
    }
}

/// A clip's IK set, solved before its chains.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct H4IkSet(Vec<H4IkPoint>);

impl H4IkSet {
    /// The points `process_ik_set` solves for clip `clip` of `graph`: none when
    /// the clip turns IK sets off (`unit_animation_find_user_flag(unit, 10)`),
    /// and none for a disabled point.
    pub(super) fn of(graph: &ModelAnimationGraph, clip: usize) -> Option<Self> {
        if graph.clips.get(clip)?.ik_sets_off {
            return None;
        }
        let set = graph.ik_sets.get(usize::from(clip_ik_set(graph, clip)?))?;
        let points: Vec<H4IkPoint> = set
            .points
            .iter()
            .filter(|(_, flags)| flags & DISABLED == 0)
            .filter_map(|(point, _)| H4IkPoint::of(graph.ik_points.get(usize::from(*point))?))
            .collect();
        (!points.is_empty()).then_some(Self(points))
    }
}

/// The IK set of clip `clip` of `graph`
/// (`find_hierarchical_property_index_and_graph(property 1)`, X360
/// 0x82E9EBE0): the most specific entry of the mode tree holding the clip that
/// names one, of its action or overlay, set, type, class and mode. Clips other
/// graphs' trees name are not followed [inferred: no kit unit draws an IK set
/// from a parent graph].
fn clip_ik_set(graph: &ModelAnimationGraph, clip: usize) -> Option<u16> {
    for mode in &graph.modes {
        for class in &mode.weapon_classes {
            for kind in &class.weapon_types {
                for set in &kind.sets {
                    let above = set.ik_set.or(kind.ik_set).or(class.ik_set).or(mode.ik_set);
                    let entries = set.actions.iter().chain(&set.overlays);
                    let found = entries
                        .filter(|entry| entry.animation.local() == Some(clip))
                        .find_map(|entry| entry.ik_set.or(above));
                    if found.is_some() {
                        return found;
                    }
                }
            }
        }
    }
    None
}

impl PoseSolver for H4IkSet {
    /// A point whose markers are missing is skipped, as the game skips one
    /// whose object or marker it cannot find.
    fn bind(&self, markers: &[IkMarker], _nodes: &NodeMap) -> Option<Arc<dyn BoundSolver>> {
        let holds: Vec<Hold> = self
            .0
            .iter()
            .filter_map(|point| {
                let source = named(markers, IkHolder::Unit, &point.source)?;
                let destination = named(markers, point.holder, &point.destination)?;
                Some(Hold {
                    effector: source.node,
                    on: destination.node,
                    place: destination.local * rigid_inverse(&source.local),
                    pole: point.pole,
                })
            })
            .collect();
        (!holds.is_empty()).then(|| Arc::new(BoundIkSet(holds)) as Arc<dyn BoundSolver>)
    }
}

/// The points of a set that found their markers.
#[derive(Debug)]
struct BoundIkSet(Vec<Hold>);

/// A node held to a place on another.
#[derive(Debug)]
struct Hold {
    effector: usize,
    on: usize,
    /// The destination marker on `on`, times the inverse of where the source
    /// marker sits on `effector`.
    place: Matrix4,
    pole: Option<[f32; 3]>,
}

impl BoundSolver for BoundIkSet {
    /// `render_model_apply_two_bone_ik` (X360 0x82AE5B88) at weight 1. The set
    /// holds through the clip.
    fn solve(&self, model: &SkeletonCache, worlds: &mut [Matrix4], _frames: (usize, usize, f32)) {
        for hold in &self.0 {
            if let Some(&on) = worlds.get(hold.on) {
                two_bone_ik(model, worlds, hold.effector, on * hold.place, 1.0, hold.pole);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::render_model_markers::RenderModelPreviewNode;
    use blam_tags::animation::{
        AnimationId, GraphAction, GraphClip, GraphIkSet, GraphMode, GraphSet, GraphWeaponClass, GraphWeaponType,
    };
    use blam_tags::math::matrix_math::{matrix_of, place_of};
    use blam_tags::math::real_math::distance;

    fn at(place: [f32; 3]) -> Matrix4 {
        matrix_of([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], place)
    }

    fn action(graph: i16, index: i16, ik_set: Option<u16>) -> GraphAction {
        GraphAction { ik_set, animation: AnimationId { graph, index }, ..GraphAction::default() }
    }

    /// Clip 0 names a set itself, clip 1 has its mode's, clip 2 is a parent's
    /// clip of that number, and clip 3 turns its set off.
    fn graph() -> ModelAnimationGraph {
        let set = GraphSet {
            actions: vec![action(-1, 0, Some(1)), action(-1, 3, Some(1))],
            overlays: vec![action(-1, 1, None), action(0, 2, Some(1))],
            ..GraphSet::default()
        };
        let kind = GraphWeaponType { sets: vec![set], ..GraphWeaponType::default() };
        let class = GraphWeaponClass { weapon_types: vec![kind], ..GraphWeaponClass::default() };
        let point = |attach_to: &str| GraphIkPoint {
            source_marker: "left_hand".to_owned(),
            attach_to: attach_to.to_owned(),
            destination_marker: "fore_grip".to_owned(),
            ..GraphIkPoint::default()
        };
        let set = |points: &[(u16, u16)]| GraphIkSet { points: points.to_vec(), ..GraphIkSet::default() };
        ModelAnimationGraph {
            modes: vec![GraphMode { ik_set: Some(0), weapon_classes: vec![class], ..GraphMode::default() }],
            clips: vec![
                GraphClip::default(),
                GraphClip::default(),
                GraphClip::default(),
                GraphClip { ik_sets_off: true, ..GraphClip::default() },
            ],
            ik_sets: vec![set(&[(1, 0)]), set(&[(0, 0), (1, 1), (2, 0)])],
            ik_points: vec![point("primary weapon"), point("secondary weapon"), point("NYI any child")],
            ..ModelAnimationGraph::default()
        }
    }

    #[test]
    fn a_clip_takes_the_nearest_ik_set_that_is_named() {
        let holders = |clip| H4IkSet::of(&graph(), clip).map(|set| set.0.iter().map(|point| point.holder).collect::<Vec<_>>());
        assert_eq!(holders(0), Some(vec![IkHolder::Weapon(1)]), "without the disabled point and the one never written");
        assert_eq!(holders(1), Some(vec![IkHolder::Weapon(2)]));
        assert_eq!(holders(2), None);
        assert_eq!(holders(3), None);
    }

    #[test]
    fn the_source_marker_lands_on_the_weapons_marker() {
        let node = |parent: i16| RenderModelPreviewNode {
            parent,
            bind_rotation: [0.0, 0.0, 0.0, 1.0],
            ..RenderModelPreviewNode::default()
        };
        let model = SkeletonCache::of(&[node(-1), node(0), node(1), node(2), node(0)]);
        let marker = |holder, name: &str, node, place| IkMarker { holder, name: name.to_owned(), node, local: at(place) };
        let own = marker(IkHolder::Unit, "left_hand", 3, [0.1, 0.0, 0.0]);
        let held = marker(IkHolder::Weapon(1), "fore_grip", 4, [0.5, 0.0, 0.0]);
        let Some(set) = H4IkSet::of(&graph(), 0) else { panic!("clip 0 names a set") };
        assert!(set.bind(std::slice::from_ref(&own), &NodeMap::SAME).is_none(), "no weapon is held");
        let Some(bound) = set.bind(&[own, held], &NodeMap::SAME) else { panic!("both markers are there") };
        let mut worlds = [at([0.0; 3]), at([0.0; 3]), at([1.0, 0.0, 0.0]), at([1.0, 1.0, 0.0]), at([0.8, 0.6, 0.0])];
        bound.solve(&model, &mut worlds, (0, 0, 0.0));
        let landed = place_of(&(worlds[3] * at([0.1, 0.0, 0.0])));
        assert!(distance(landed, [1.3, 0.6, 0.0]) < 1e-4, "{landed:?}");
    }
}
