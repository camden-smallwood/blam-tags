//! Reach's IK chains (`apply_ik_chains`), which Halo 4 solves too: after a
//! data-driven graph's animation, each chain's hand or foot is solved to a
//! marker, mostly the held weapon's, at the offset and weight its animation
//! carries for it.

use std::sync::Arc;

use blam_tags::animation::{ExtendedChannel, ModelAnimationGraph, decode_extended_block};
use blam_tags::math::matrix_math::Matrix4;
use blam_tags::math::{RealPoint3d, RealQuaternion};

use crate::animations::animation_ik::solve::{
    BoundSolver, IkHolder, IkMarker, PoseSolver, named, two_bone_ik, unscaled,
};
use crate::animations::animation_pose::{NodeMap, SkeletonCache};

/// `apply_ik_chains` solves ranks 0 to 3.
const MOST_RANKS: usize = 4;
const SMALLEST_WEIGHT: f32 = 1e-4;

/// One chain's target through one clip, a value per frame.
#[derive(Debug, PartialEq)]
struct ReachIkTrack {
    /// The graph's chain order by start node: the order chains solve in.
    rank: usize,
    /// The effector, a node of the clip.
    effector: usize,
    holder: IkHolder,
    marker: String,
    /// The effector, in the marker's space.
    effector_frames: Vec<(RealQuaternion, RealPoint3d)>,
    weights: Vec<f32>,
    /// A point the elbow or knee bends toward, in the root node's space.
    poles: Option<Vec<RealPoint3d>>,
}

/// A clip's IK chains, solved after its IK set.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ReachIkChains(Arc<[ReachIkTrack]>);

impl ReachIkChains {
    /// The chain targets that clip `clip` of `graphs[0]` (its parents after it)
    /// carries (`setup_ik_chain_targets_for_animation`), out of its `bytes`:
    /// none if the clip turns its chains off. Targets through proxies are left
    /// out; no kit unit has one.
    ///
    /// The chains are those of the first graph that has any
    /// (`inherit_ik_chains_from_parent_graph`), their nodes matched by name.
    pub(super) fn of(graphs: &[Arc<ModelAnimationGraph>], clip: usize, bytes: &[u8]) -> Option<Self> {
        let graph = graphs.first()?;
        let entry = graph.clips.get(clip).filter(|entry| !entry.ik_chains_off && !entry.ik_events.is_empty())?;
        let above = graphs.iter().find(|graph| !graph.ik_chains.is_empty())?;
        let channels = |name: &str| {
            let section = graph.section(clip, bytes, name);
            section.and_then(|section| decode_extended_block(section).ok()).unwrap_or_default()
        };
        let transforms = channels("ik_chain_event_data");
        let weights = channels("ik_chain_control_data");
        let poles = channels("ik_chain_pole_vector_data");
        let mut tracks = Vec::new();
        for event in entry.ik_events.iter().filter(|event| event.proxy == -1) {
            // An event naming no chain of the graph is deleted at load.
            let Some(chain) = above.ik_chains.iter().find(|chain| {
                chain.name == event.chain
                    && chain.kind == event.kind
                    && node_name(above, chain.start) == node_name(graph, event.start)
                    && node_name(above, chain.effector) == node_name(graph, event.effector)
            }) else {
                continue;
            };
            let rank = usize::from(chain.rank);
            // `e_animation_ik_chain_event_usage`: whose markers a target names.
            let holder = match event.usage.as_str() {
                "self" => IkHolder::Unit,
                "primary weapon" => IkHolder::Weapon(1),
                "secondary weapon" => IkHolder::Weapon(2),
                // World, parent and assassination targets have nothing to find
                // on a unit that stands alone.
                _ => continue,
            };
            let first = event.transform.map(usize::from);
            let Some([ExtendedChannel::Rotation(rotations), ExtendedChannel::Translation(translations)]) =
                first.and_then(|at| transforms.get(at..at + 2))
            else {
                continue;
            };
            // With no weight a target stays at the zero it was cleared to.
            let Some(ExtendedChannel::Scalar(weights)) = event.weight.and_then(|at| weights.get(usize::from(at)))
            else {
                continue;
            };
            if rank >= MOST_RANKS {
                continue;
            }
            let poles = match event.pole.and_then(|at| poles.get(usize::from(at))) {
                Some(ExtendedChannel::Translation(points)) => Some(points.clone()),
                Some(ExtendedChannel::Rotation(_) | ExtendedChannel::Scalar(_)) | None => None,
            };
            tracks.push(ReachIkTrack {
                rank,
                effector: usize::from(event.effector),
                holder,
                marker: event.marker.clone(),
                effector_frames: rotations.iter().copied().zip(translations.iter().copied()).collect(),
                weights: weights.clone(),
                poles,
            });
        }
        tracks.sort_by_key(|track| track.rank);
        (!tracks.is_empty()).then(|| Self(tracks.into()))
    }
}

/// A node's name; none for a number past the skeleton.
fn node_name(graph: &ModelAnimationGraph, node: u16) -> Option<&str> {
    graph.nodes.nodes.get(usize::from(node)).map(|node| node.name.as_str())
}

/// `values` in frames `a` and `b`.
fn sampled<T: Copy>(values: &[T], (a, b, _): (usize, usize, f32)) -> Option<(T, T)> {
    let last = values.len().checked_sub(1)?;
    Some((values[a.min(last)], values[b.min(last)]))
}

fn between((a, b): (RealPoint3d, RealPoint3d), share: f32) -> RealPoint3d {
    a + (b - a) * share
}

impl PoseSolver for ReachIkChains {
    /// A chain whose marker is missing is skipped, where the game would solve
    /// to the offset alone.
    fn bind(&self, markers: &[IkMarker], nodes: &NodeMap) -> Option<Arc<dyn BoundSolver>> {
        let targets: Vec<Target> = self
            .0
            .iter()
            .enumerate()
            .filter_map(|(track, chain)| {
                let marker = named(markers, chain.holder, &chain.marker)?;
                Some(Target { track, effector: nodes.node(chain.effector)?, on: marker.node, marker: marker.local })
            })
            .collect();
        (!targets.is_empty()).then(|| Arc::new(BoundIkChains { tracks: self.0.clone(), targets }) as Arc<dyn BoundSolver>)
    }
}

/// The chains of a clip that found their markers.
#[derive(Debug)]
struct BoundIkChains {
    tracks: Arc<[ReachIkTrack]>,
    targets: Vec<Target>,
}

#[derive(Debug)]
struct Target {
    /// In `BoundIkChains::tracks`.
    track: usize,
    /// Nodes of the model: the one that is moved, and the one the marker rides.
    effector: usize,
    on: usize,
    marker: Matrix4,
}

impl BoundSolver for BoundIkChains {
    fn solve(&self, model: &SkeletonCache, worlds: &mut [Matrix4], frames: (usize, usize, f32)) {
        let (_, _, share) = frames;
        // Each effector is solved once; a chain has one, and there are at most
        // `MOST_RANKS` chains.
        let mut solved = [None; MOST_RANKS];
        for target in &self.targets {
            let track = &self.tracks[target.track];
            let Some((first, second)) = sampled(&track.weights, frames) else {
                continue;
            };
            let weight = first + (second - first) * share;
            if weight.abs() < SMALLEST_WEIGHT || solved.contains(&Some(target.effector)) {
                continue;
            }
            let (Some(&on), Some((a, b))) = (worlds.get(target.on), sampled(&track.effector_frames, frames)) else {
                continue;
            };
            let offset = Matrix4::from_loc_rot_scale(between((a.1, b.1), share), a.0.nlerp(b.0, share), 1.0);
            let desired = unscaled(&(on * target.marker)) * offset;
            solved[track.rank] = Some(target.effector);
            let pole = track.poles.as_ref().and_then(|poles| {
                let local = between(sampled(poles, frames)?, share);
                Some(worlds.first()?.transform_point(local.to_array()))
            });
            two_bone_ik(model, worlds, target.effector, desired, weight, pole);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::render_model_markers::RenderModelPreviewNode;
    use blam_tags::math::matrix_math::{matrix_of, place_of};
    use blam_tags::math::real_math::distance;

    fn at(place: [f32; 3]) -> Matrix4 {
        matrix_of([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], place)
    }

    fn track(rank: usize, marker: &str, weights: Vec<f32>) -> ReachIkTrack {
        let offset = |z: f32| (RealQuaternion::IDENTITY, RealPoint3d { x: 0.0, y: 0.0, z });
        ReachIkTrack {
            rank,
            effector: 0,
            holder: IkHolder::Weapon(1),
            marker: marker.to_owned(),
            effector_frames: vec![offset(0.0), offset(0.2)],
            weights,
            poles: None,
        }
    }

    /// Of two chains on one hand the first that has a weight in the frame is
    /// solved, to its offset between the two frames, and the other is not. The
    /// clip's node is found on the model through the map.
    #[test]
    fn an_effector_is_solved_once_by_the_first_chain_with_a_weight() {
        let node = |parent: i16| RenderModelPreviewNode {
            parent,
            bind_rotation: [0.0, 0.0, 0.0, 1.0],
            ..RenderModelPreviewNode::default()
        };
        let model = SkeletonCache::of(&[node(-1), node(0), node(1), node(2), node(0)]);
        let marker = |name: &str, x: f32| IkMarker {
            holder: IkHolder::Weapon(1),
            name: name.to_owned(),
            node: 4,
            local: at([x, 0.0, 0.0]),
        };
        let markers = [marker("grip", 0.5), marker("stock", -0.5)];
        let nodes = NodeMap { to: Some(vec![Some(3)].into()), ..NodeMap::SAME };
        let start = [at([0.0; 3]), at([0.0; 3]), at([1.0, 0.0, 0.0]), at([1.0, 1.0, 0.0]), at([0.8, 0.6, 0.0])];
        let hand = |first: Vec<f32>, frames| {
            let chains = ReachIkChains(vec![track(0, "grip", first), track(1, "stock", vec![1.0])].into());
            let Some(bound) = chains.bind(&markers, &nodes) else { panic!("both markers are there") };
            let mut worlds = start;
            bound.solve(&model, &mut worlds, frames);
            place_of(&worlds[3])
        };
        let held = hand(vec![1.0], (0, 1, 0.5));
        assert!(distance(held, [1.3, 0.6, 0.1]) < 1e-4, "{held:?}");
        let let_go = hand(vec![0.0], (0, 0, 0.0));
        assert!(distance(let_go, [0.3, 0.6, 0.0]) < 1e-4, "{let_go:?}");
        let chains = ReachIkChains(vec![track(0, "grip", vec![1.0])].into());
        assert!(chains.bind(&[], &nodes).is_none(), "no weapon is held");
    }

    /// The kit clip `name` of the unit `path`: its graph and those it
    /// inherits, the clip's index in the first, and the clip's bytes.
    fn kit_clip(game: blam_tags::game::GameId, path: &str, name: &str) -> Option<(Vec<Arc<ModelAnimationGraph>>, usize, Vec<u8>)> {
        use crate::animations::clip_poses::ObjectClips;
        use crate::objects::object_definitions::ObjectDefinition;
        let kit = crate::tag_files::test_kits::kit(game)?;
        let tags = kit.tags();
        let unit = tags.runtime::<ObjectDefinition>((b"bipd", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        let chain = ObjectClips::new(&tags).chain(&unit).unwrap_or_else(|| panic!("{path}: its graph"));
        let clip = chain.find(name).unwrap_or_else(|| panic!("{path}: no '{name}'"));
        let entry = chain.clip(clip);
        let at = entry.data.at.as_ref().unwrap_or_else(|| panic!("{name}: no data"));
        let range = entry.data.range.start as usize..entry.data.range.end as usize;
        let bytes = kit.read_data(&at.part(range)).unwrap_or_else(|error| panic!("{name}: {error}"));
        Some((chain.graphs[usize::from(clip.graph)..].to_vec(), usize::from(clip.clip), bytes.to_vec()))
    }

    /// The kit's Spartan rifle idle (`ik chain events`: `left_arm` and
    /// `right_arm`, both on the primary weapon's `left_hand_spartan` and
    /// `right_hand_spartan`) holds both hands to the weapon through its 156
    /// frames, the left arm first by rank, at full weight.
    #[test]
    fn the_spartans_rifle_idle_reaches_for_its_primary_weapon() {
        let Some((graphs, clip, bytes)) = kit_clip(blam_tags::game::GameId::HaloReach, r"objects\characters\spartans\spartans", "combat:rifle:idle") else { return };
        let chains = ReachIkChains::of(&graphs, clip, &bytes).expect("the idle's chains");
        let mut tracks: Vec<_> = chains.0.iter().collect();
        tracks.sort_by_key(|track| track.rank);
        let names = &graphs[0].nodes.nodes;
        let summary: Vec<_> = tracks.iter().map(|track| {
            (track.rank, names[track.effector].name.as_str(), track.marker.as_str(), track.holder)
        }).collect();
        assert_eq!(summary, [
            (2, "b_l_hand", "left_hand_spartan", IkHolder::Weapon(1)),
            (3, "b_r_hand", "right_hand_spartan", IkHolder::Weapon(1)),
        ]);
        assert!(tracks.iter().all(|track| track.weights.iter().all(|weight| (weight - 1.0).abs() < 1e-3)));
        assert!(tracks.iter().all(|track| track.effector_frames.len() == 156), "a target a frame");
    }

    /// Halo 4's AR reload: its chain events, whose unused data indices are
    /// 0xFF, become chain tracks on the held weapon, with finite targets.
    #[test]
    fn h4_chief_reload_reads_its_ik_chains() {
        let Some((graphs, clip, bytes)) = kit_clip(blam_tags::game::GameId::Halo4, r"objects\characters\storm_masterchief\storm_masterchief", "combat:rifle:ar:reload_1") else { return };
        let chains = ReachIkChains::of(&graphs, clip, &bytes).expect("the reload's chains");
        assert!(chains.0.iter().any(|track| track.holder == IkHolder::Weapon(1)), "{chains:?}");
        for track in chains.0.iter() {
            assert!(track.weights.iter().all(|weight| weight.is_finite()));
            assert!(track.effector_frames.iter().all(|(turn, place)| {
                [turn.i, turn.j, turn.k, turn.w, place.x, place.y, place.z].iter().all(|value| value.is_finite())
            }));
        }
    }
}
