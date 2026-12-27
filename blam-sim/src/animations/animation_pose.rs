//! Posing a skeleton: a clip sampled on its clock, the overlays laid over it,
//! inverse kinematics and the hand pose, then where each node stands and the
//! rows that skin a vertex. One walk for a level's objects, an opened object
//! and whoever asks where a posed node is.

use std::sync::Arc;

use blam_tags::OverlayDelta;
use blam_tags::animation::{
    AnimationClip, AnimationType, ModelAnimationGraph, ObjectSpaceParentNode, OrientationComponents, Skeleton,
    SkeletonNode,
};
use blam_tags::animation::pose::replacement_corrections;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::{Matrix4, rotate_by_rows, rows_transform_point};
use blam_tags::math::real_math::{Aabb, BoundingSphere, length};
use blam_tags::math::{RealOrientation, RealPoint3d, RealQuaternion};

use crate::animations::animation_ik::solve::{BoundSolver, IkMarker, PoseSolver};
use crate::animations::animation_ik::weapon::WeaponIk;
use crate::animations::blend_screens_reach::{BlendScreen, EPS, blend_into, lay};
use crate::animations::clip_poses::{ClipPlay, ClipPose, OverlayPlay};
use crate::animations::skeleton_pose::LocalPose;
use crate::models::render_model_markers::RenderModelPreviewNode;

// =============================================================================
// The skeleton
// =============================================================================

/// What posing needs of a model's nodes, worked out once per model: who hangs
/// on whom, parents first, the bind pose and a box around what each node
/// carries. Cheap to clone.
#[derive(Debug, Clone)]
pub struct SkeletonCache {
    pub(super) shape: Arc<SkeletonShape>,
    /// Each node relative to its parent where nothing moves it: the bind pose,
    /// or the pose beneath a hand pose ([`Self::over`]).
    pub(super) rest: Arc<[RealOrientation]>,
}

#[derive(Debug, Clone)]
pub(super) struct SkeletonShape {
    /// The nodes with only the parents that hold, so that no walk of it can
    /// run in a circle or out of the list.
    skeleton: Skeleton,
    parents: Box<[Option<usize>]>,
    children: Box<[Vec<usize>]>,
    /// The nodes, each after its parent, and each one's place in that order.
    order: Box<[usize]>,
    rank: Box<[usize]>,
    inverse_binds: Box<[Matrix4]>,
    /// In each node's own space.
    boxes: Box<[Aabb]>,
}

impl SkeletonCache {
    /// The boxes hold each node's origin and those of its children; a model
    /// whose vertices are at hand has better ones
    /// ([`with_vertices`](Self::with_vertices)).
    pub fn of(nodes: &[RenderModelPreviewNode]) -> Self {
        let parents = sound_parents(nodes);
        let mut children = vec![Vec::new(); nodes.len()];
        for (node, parent) in parents.iter().enumerate() {
            if let Some(parent) = parent {
                children[*parent].push(node);
            }
        }
        let mut order: Vec<usize> = (0..nodes.len()).filter(|&node| parents[node].is_none()).collect();
        let mut at = 0;
        while let Some(&node) = order.get(at) {
            order.extend_from_slice(&children[node]);
            at += 1;
        }
        let mut rank = vec![0; nodes.len()];
        for (place, &node) in order.iter().enumerate() {
            rank[node] = place;
        }
        let index = |node: Option<&usize>| node.and_then(|&node| i16::try_from(node).ok()).unwrap_or(-1);
        let skeleton = nodes
            .iter()
            .enumerate()
            .map(|(at, node)| {
                let beside = parents[at].map(|parent| children[parent].as_slice()).unwrap_or_default();
                let next = beside.iter().skip_while(|&&child| child != at).nth(1);
                SkeletonNode {
                    name: node.name.clone(),
                    first_child: index(children[at].first()),
                    next_sibling: index(next),
                    parent: index(parents[at].as_ref()),
                }
            })
            .collect();
        let rest: Arc<[RealOrientation]> = nodes.iter().map(bind_transform).collect();
        let boxes = children
            .iter()
            .map(|below| Aabb::from_points(below.iter().map(|&child| nodes[child].bind_translation)).with_point([0.0; 3]))
            .collect();
        let inverse_binds = nodes
            .iter()
            .map(|node| {
                let [x, y, z] = node.inverse_bind;
                Matrix4 { m: [x, y, z, [0.0, 0.0, 0.0, 1.0]] }
            })
            .collect();
        let shape = SkeletonShape {
            skeleton: Skeleton { nodes: skeleton },
            parents: parents.into(),
            children: children.into(),
            order: order.into(),
            rank: rank.into(),
            inverse_binds,
            boxes,
        };
        Self { shape: Arc::new(shape), rest }
    }

    /// The same skeleton with each node's box grown to hold the vertices it
    /// carries: a vertex's place in the bind pose, its nodes and their weights.
    pub fn with_vertices(self, vertices: impl IntoIterator<Item = ([f32; 3], [u16; 4], [f32; 4])>) -> Self {
        let mut shape = Arc::unwrap_or_clone(self.shape);
        for (point, nodes, weights) in vertices {
            for (node, weight) in nodes.into_iter().map(usize::from).zip(weights) {
                if weight > 0.0
                    && let (Some(bounds), Some(inverse)) = (shape.boxes.get_mut(node), shape.inverse_binds.get(node))
                {
                    *bounds = bounds.with_point(rows_transform_point(&inverse.m, point));
                }
            }
        }
        Self { shape: Arc::new(shape), rest: self.rest }
    }

    /// The same skeleton with `beneath` as the pose that nothing moves: what a
    /// hand pose is dragged over while a clip plays.
    pub fn over(&self, beneath: &PosedSkeleton) -> Self {
        let world = |node: usize| beneath.worlds.get(node).map(matrix_of_columns);
        let rest = self.rest.iter().enumerate().map(|(node, rest)| {
            let Some(own) = world(node) else { return *rest };
            let local = match self.parent(node).and_then(world) {
                Some(parent) => parent.inverse() * own,
                None => own,
            };
            orientation_of(&local)
        });
        Self { shape: self.shape.clone(), rest: rest.collect() }
    }

    pub fn len(&self) -> usize {
        self.shape.parents.len()
    }

    pub fn is_empty(&self) -> bool {
        self.shape.parents.is_empty()
    }

    /// The node `node` hangs on. A parent the tag names that is not in the
    /// list, or that would close a circle, is none.
    pub fn parent(&self, node: usize) -> Option<usize> {
        self.shape.parents.get(node).copied().flatten()
    }

    /// The nodes that hang on `node` itself.
    pub fn children(&self, node: usize) -> &[usize] {
        self.shape.children.get(node).map(Vec::as_slice).unwrap_or_default()
    }

    /// Whether `node` is `ancestor` or hangs anywhere below it.
    pub fn descends(&self, node: usize, ancestor: usize) -> bool {
        std::iter::successors(Some(node), |&at| self.parent(at)).any(|at| at == ancestor)
    }

    /// The node of a name, letter case aside.
    pub fn find(&self, name: &str) -> Option<usize> {
        self.shape.skeleton.nodes.iter().position(|node| node.name.eq_ignore_ascii_case(name))
    }

    /// Which nodes a variant's `muted nodes` hold still: each named node and
    /// all that hangs below it (`model_postprocess_muted_nodes`, X360
    /// 0x82D96890, through `model_set_muted_flag_subtree`).
    pub fn muted(&self, names: &[String]) -> Arc<[bool]> {
        let mut muted = vec![false; self.len()];
        if !names.is_empty() {
            for &node in &self.shape.order {
                let above = self.parent(node).is_some_and(|parent| muted[parent]);
                muted[node] = above || names.contains(&self.shape.skeleton.nodes[node].name);
            }
        }
        muted.into()
    }

    /// Where `node` stands among the nodes sorted parents first.
    pub(super) fn rank(&self, node: usize) -> usize {
        self.shape.rank.get(node).copied().unwrap_or(usize::MAX)
    }

    /// The nodes, each after its parent.
    pub(super) fn order(&self) -> &[usize] {
        &self.shape.order
    }

    /// Each node's place in the model, from its place on its parent.
    fn worlds(&self, locals: &[RealOrientation]) -> Vec<Matrix4> {
        let mut places = vec![RealOrientation::IDENTITY; self.len()];
        for &node in &self.shape.order {
            places[node] = on_parent(self.parent(node).map(|parent| places[parent]), locals[node]);
        }
        places
            .iter()
            .map(|place| Matrix4::from_loc_rot_scale(place.translation, place.rotation, place.scale))
            .collect()
    }
}

/// A node placed on its parent: turned and scaled with it.
pub(super) fn on_parent(parent: Option<RealOrientation>, local: RealOrientation) -> RealOrientation {
    let place = parent.map_or(local, |parent| parent.multiply(local));
    RealOrientation { rotation: place.rotation.normalized(), ..place }
}

/// Each node's parent, but for one past the list, a node that names itself and
/// the link that closes a circle: those nodes are roots.
fn sound_parents(nodes: &[RenderModelPreviewNode]) -> Vec<Option<usize>> {
    let mut parents: Vec<Option<usize>> = nodes
        .iter()
        .map(|node| usize::try_from(node.parent).ok().filter(|&parent| parent < nodes.len()))
        .collect();
    for node in 0..parents.len() {
        // A circle this node only leads into is cut at one of its own nodes.
        let circle = std::iter::successors(parents[node], |&at| parents[at]).take(nodes.len()).any(|at| at == node);
        if circle {
            parents[node] = None;
        }
    }
    parents
}

/// A node's place on its parent in the bind pose, which is also what a muted
/// node keeps (`object_handle_muted_nodes`, X360 0x84A476D0): scale 1.
fn bind_transform(node: &RenderModelPreviewNode) -> RealOrientation {
    let ([i, j, k, w], [x, y, z]) = (node.bind_rotation, node.bind_translation);
    finite_transform(RealOrientation {
        rotation: RealQuaternion { i, j, k, w },
        translation: RealPoint3d { x, y, z },
        scale: 1.0,
    })
}

pub(super) fn orientation_of(matrix: &Matrix4) -> RealOrientation {
    let (translation, rotation, scale) = matrix.decompose();
    RealOrientation { rotation, translation, scale }
}

fn columns_of(matrix: &Matrix4) -> [f32; 12] {
    std::array::from_fn(|at| matrix.m[at % 3][at / 3])
}

pub(super) fn matrix_of_columns(columns: &[f32; 12]) -> Matrix4 {
    let mut matrix = Matrix4::IDENTITY;
    for (at, value) in columns.iter().enumerate() {
        matrix.m[at % 3][at / 3] = *value;
    }
    matrix
}

// =============================================================================
// Clips on a skeleton
// =============================================================================

/// Clip node -> model node, and what a clip of a parent graph has to be fitted
/// by.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeMap {
    /// `None`: each node to itself. A node without a target is left alone.
    pub to: Option<Box<[Option<u16>]>>,
    /// Times the height of the clip's root.
    pub z_scale: f32,
    /// Every node but the root keeps the model's own place and scale and takes
    /// the turn alone (ODST 0x1407B9A40).
    pub root_only: bool,
}

impl NodeMap {
    /// Each node to itself.
    pub const SAME: Self = Self { to: None, z_scale: 1.0, root_only: false };

    pub fn node(&self, clip_node: usize) -> Option<usize> {
        match &self.to {
            Some(to) => to.get(clip_node).copied().flatten().map(usize::from),
            None => Some(clip_node),
        }
    }

    /// The same map without the nodes that `keep` leaves out: an overlay's node
    /// mask. A clip node past `keep` is left out too.
    pub fn masked(&self, keep: &[bool]) -> Self {
        let to = keep.iter().enumerate().map(|(node, &keep)| {
            let target = if keep { self.node(node) } else { None };
            target.and_then(|target| u16::try_from(target).ok())
        });
        Self { to: Some(to.collect()), ..*self }
    }

    /// `own`, a whole transform of clip node `node`, for a model whose node is
    /// at `below` (ODST 0x1407D0A33: the root's height alone is scaled).
    fn fit(&self, node: usize, own: &mut RealOrientation, below: &RealOrientation) {
        if node == 0 {
            own.translation.z *= self.z_scale;
        } else if self.root_only {
            own.translation = below.translation;
            own.scale = below.scale;
        }
    }

    /// [`Self::fit`] for what an overlay adds.
    fn fit_delta(&self, node: usize, delta: &mut OverlayDelta) {
        if node == 0 {
            if let Some(moved) = &mut delta.translation {
                moved.z *= self.z_scale;
            }
        } else if self.root_only {
            delta.translation = None;
            delta.scale = None;
        }
    }
}

/// A decoded transform as every pose takes it, called where a clip's frames
/// are kept (`ClipPose::transforms`).
///
/// The clips are decoded exactly as the games do it, and the games have no
/// zero-to-identity rule: their normalize multiplies by 1/sqrt(dot(q, q))
/// unguarded, so a corrupt key can come out NaN. The picture must still be
/// drawn, so a rotation that is not finite is the identity. A scale of 0 is
/// real data: a clip hides a node (a magazine, a grenade) by scaling it to
/// nothing, and all below it with it. Only a scale that is not finite is junk.
pub fn finite_transform(transform: RealOrientation) -> RealOrientation {
    let rotation = transform.rotation.normalized();
    let finite = rotation.to_array().iter().all(|value| value.is_finite());
    RealOrientation {
        rotation: if finite { rotation } else { RealQuaternion::IDENTITY },
        translation: if transform.translation.to_array().iter().all(|value| value.is_finite()) {
            transform.translation
        } else {
            RealPoint3d::ZERO
        },
        scale: if transform.scale.is_finite() { transform.scale } else { 1.0 },
    }
}

/// How a clip lies over a pose: an overlay's or a replacement's own values for
/// the components it animates, a frame at a time, so that no pose is built that
/// is not shown. `ClipPose::transforms` has such a clip already laid over its
/// base, as it looks when it is played alone.
///
/// It is the first of `ClipPose::solvers`, where `read_pose_solvers` puts it. A
/// clip that has none was not read from a graph; laid over a pose, it adds its
/// transforms.
#[derive(Debug, Clone)]
pub struct ClipLayer {
    kind: LayerKind,
    /// How many nodes a frame has.
    nodes: usize,
    /// Node after node, frame after frame. A base clip has none.
    values: Box<[OverlayDelta]>,
    /// Reach and later: how its frames lie over the aim.
    screen: Option<BlendScreen>,
}

#[derive(Debug, Clone)]
enum LayerKind {
    /// A base clip: each node takes its whole transform, as a device's power
    /// clip does over its position.
    Whole,
    /// Deltas.
    Overlay,
    /// Whole values, and the `object-space parent nodes` that correct them.
    Replacement(Box<[ObjectSpaceParentNode]>),
}

impl ClipLayer {
    /// The layer of clip `clip` of `graph`, `decoded` from `bytes`. `None`:
    /// the graph has no such clip.
    pub fn of(graph: &ModelAnimationGraph, clip: usize, decoded: &AnimationClip, bytes: &[u8]) -> Option<Self> {
        let entry = graph.clips.get(clip)?;
        let (kind, screen) = match entry.kind {
            AnimationType::Base => {
                return Some(Self { kind: LayerKind::Whole, nodes: 0, values: Box::default(), screen: None });
            }
            AnimationType::Overlay => (LayerKind::Overlay, BlendScreen::of(graph, clip, bytes)),
            AnimationType::Replacement => {
                (LayerKind::Replacement(entry.object_space_parents.clone().into_boxed_slice()), None)
            }
        };
        // A Halo CE graph without nodes of its own: its clips count the model's.
        let unnamed;
        let skeleton = if graph.nodes.is_empty() {
            let node = SkeletonNode { name: String::new(), first_child: -1, next_sibling: -1, parent: -1 };
            unnamed = Skeleton { nodes: vec![node; usize::from(entry.node_count)] };
            &unnamed
        } else {
            &graph.nodes
        };
        let values = decoded.overlay_deltas(skeleton).into_iter().flatten().map(finite_delta).collect();
        Some(Self { kind, nodes: skeleton.len(), values, screen })
    }

    /// The layer among a clip's solvers.
    fn among(clip: &ClipPose) -> Option<&Self> {
        clip.solvers.iter().find_map(|solver| solver.layer())
    }
}

impl PoseSolver for ClipLayer {
    fn bind(&self, _markers: &[IkMarker], _nodes: &NodeMap) -> Option<Arc<dyn BoundSolver>> {
        None
    }

    fn layer(&self) -> Option<&ClipLayer> {
        Some(self)
    }
}

/// What `clip` has for `node` in a pass's frames, blended.
fn laid_value(clip: &ClipPose, layer: Option<&ClipLayer>, pass: &Pass, node: usize) -> Option<OverlayDelta> {
    let (nodes, values) = match layer {
        Some(layer) => (layer.nodes, layer.values.len()),
        None => (usize::from(clip.nodes), clip.transforms.len()),
    };
    if node >= nodes {
        return None;
    }
    let last = (values / nodes).checked_sub(1)?;
    pass.blend(|frame| {
        let at = frame.min(last) * nodes + node;
        match layer {
            Some(layer) => layer.values.get(at).copied(),
            None => clip.transforms.get(at).map(whole_delta),
        }
    })
}

/// An orientation as what an overlay adds, every component of it.
fn whole_delta(added: &RealOrientation) -> OverlayDelta {
    OverlayDelta { rotation: Some(added.rotation), translation: Some(added.translation), scale: Some(added.scale) }
}

/// A value of a corrupt key is no value: the pose below stays.
fn finite_delta(delta: OverlayDelta) -> OverlayDelta {
    OverlayDelta {
        rotation: delta.rotation.filter(|turn| turn.to_array().iter().all(|value| value.is_finite())),
        translation: delta.translation.filter(|moved| moved.to_array().iter().all(|value| value.is_finite())),
        scale: delta.scale.filter(|scale| scale.is_finite()),
    }
}

/// One time an overlay is laid: a frame with up to two more blended into it,
/// and how much of the result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Pass {
    pub base: usize,
    pub extras: [Option<(usize, f32)>; 2],
    pub weight: f32,
}

impl Pass {
    fn between((a, b, share): (u16, u16, f32), weight: f32) -> Self {
        let second = (share > 0.0 && a != b).then_some((usize::from(b), share));
        Self { base: usize::from(a), extras: [second, None], weight }
    }

    fn blend(&self, value: impl Fn(usize) -> Option<OverlayDelta>) -> Option<OverlayDelta> {
        let mut delta = value(self.base)?;
        for (frame, share) in self.extras.into_iter().flatten() {
            if let Some(other) = value(frame) {
                blend_into(&mut delta, &other, share);
            }
        }
        Some(delta)
    }
}

// =============================================================================
// The walk
// =============================================================================

/// Where the nodes of a model stand and what skins a vertex: three rows a
/// node, its place times the inverse of its bind pose.
#[derive(Debug, Clone, Default)]
pub struct PosedSkeleton {
    pub worlds: Vec<[f32; 12]>,
    pub rows: Vec<[f32; 4]>,
}

impl PosedSkeleton {
    /// Sphere of the posed node boxes.
    pub fn bounds(&self, model: &SkeletonCache) -> BoundingSphere {
        let bounds = self.worlds.iter().zip(&model.shape.boxes).fold(Aabb::EMPTY, |all, (world, bounds)| {
            if bounds.is_empty() { all } else { all.union(bounds.transformed(world)) }
        });
        if bounds.is_empty() { BoundingSphere::default() } else { bounds.sphere() }
    }

    fn take(&mut self, model: &SkeletonCache, worlds: &[Matrix4]) {
        self.worlds.clear();
        self.rows.clear();
        for (world, inverse_bind) in worlds.iter().zip(&model.shape.inverse_binds) {
            self.worlds.push(columns_of(world));
            let [x, y, z, _] = (*world * *inverse_bind).m;
            self.rows.extend([x, y, z]);
        }
    }
}

/// The only skinning walk of the crate and the app: clip -> locals -> overlays
/// -> IK -> hand pose -> node worlds -> rows. Muted nodes keep the bind pose.
///
/// The order after the clips is `biped_postprocess_node_matrices`' (X360
/// 0x84B1A738): the held weapon's IK, then what the clip itself solves, both
/// bound to this unit's markers in `ClipPlay::weapon_ik`.
pub fn pose_skeleton(model: &SkeletonCache, play: &ClipPlay, out: &mut PosedSkeleton) {
    let mut locals = model.rest.to_vec();
    let at = play.clock.at(&play.clip, play.time);
    lay_clip(&play.clip, &play.nodes, at, 1.0, &mut locals);
    if play.root_movement {
        let travelled = play.clip.movement.since_start(f32::from(at.0) + if at.1 > at.0 { at.2 } else { 0.0 });
        for (node, local) in locals.iter_mut().enumerate() {
            if model.parent(node).is_none() {
                *local = travelled.multiply(*local);
            }
        }
    }
    lay_overlays(model, play, &mut locals);
    for ((local, rest), muted) in locals.iter_mut().zip(model.rest.iter()).zip(play.muted.iter()) {
        if *muted {
            *local = *rest;
        }
    }
    let mut worlds = model.worlds(&locals);
    for ik in &play.weapon_ik {
        if let WeaponIk::Hand(hand) = ik {
            hand.apply(model, &mut worlds);
        }
    }
    for ik in &play.weapon_ik {
        if let WeaponIk::Clip(solver) = ik {
            solver.solve(model, &mut worlds, (usize::from(at.0), usize::from(at.1), at.2));
        }
    }
    if let Some(hand) = &play.hand_pose {
        hand.lay(model, &mut worlds);
    }
    out.take(model, &worlds);
}

/// [`pose_skeleton`] for a model that plays no clip: its bind pose under
/// `hand_pose`.
pub fn pose_at_rest(model: &SkeletonCache, hand_pose: Option<&LocalPose>, out: &mut PosedSkeleton) {
    let mut worlds = model.worlds(&model.rest);
    if let Some(hand) = hand_pose {
        hand.lay(model, &mut worlds);
    }
    out.take(model, &worlds);
}

/// `node` of a clip between two of its frames.
fn sampled(clip: &ClipPose, node: usize, (a, b, share): (u16, u16, f32)) -> Option<RealOrientation> {
    let at = |frame: u16| clip.transforms.get(usize::from(frame) * usize::from(clip.nodes) + node).copied();
    let first = at(a)?;
    if share <= 0.0 || a == b {
        return Some(first);
    }
    Some(blend_transforms(first, at(b)?, share))
}

/// Between two transforms: the turn along the shorter way, normalized.
fn blend_transforms(a: RealOrientation, b: RealOrientation, blend: f32) -> RealOrientation {
    let between = |a: f32, b: f32| a + (b - a) * blend;
    RealOrientation {
        rotation: a.rotation.nlerp(b.rotation, blend),
        translation: RealPoint3d {
            x: between(a.translation.x, b.translation.x),
            y: between(a.translation.y, b.translation.y),
            z: between(a.translation.z, b.translation.z),
        },
        scale: between(a.scale, b.scale),
    }
}

/// A base clip: each node it has takes its whole transform.
fn lay_clip(clip: &ClipPose, nodes: &NodeMap, at: (u16, u16, f32), weight: f32, locals: &mut [RealOrientation]) {
    for node in 0..usize::from(clip.nodes) {
        let Some(local) = nodes.node(node).and_then(|target| locals.get_mut(target)) else { continue };
        let Some(mut own) = sampled(clip, node, at) else { continue };
        nodes.fit(node, &mut own, local);
        *local = if weight > 1.0 - EPS { own } else { blend_transforms(*local, own, weight) };
    }
}

/// `ClipPlay::overlays` in their order, each over what those before it left
/// (Reach 0x14056FEE0, Halo 4 0x1405E3CA0). A weight is cut to 0..1 and one of
/// next to nothing is skipped.
fn lay_overlays(model: &SkeletonCache, play: &ClipPlay, locals: &mut [RealOrientation]) {
    // What a replacement measures the layers below it against.
    let corrects = |overlay: &OverlayPlay| match ClipLayer::among(&overlay.clip).map(|layer| &layer.kind) {
        Some(LayerKind::Replacement(entries)) => !entries.is_empty(),
        Some(LayerKind::Whole | LayerKind::Overlay) | None => false,
    };
    let start = if play.overlays.iter().any(corrects) { locals.to_vec() } else { Vec::new() };
    for overlay in &play.overlays {
        let weight = overlay.weight.clamp(0.0, 1.0);
        if weight.is_nan() || weight <= EPS {
            continue;
        }
        let at = overlay.clock.at(&overlay.clip, play.time);
        let layer = ClipLayer::among(&overlay.clip);
        let passes = match (overlay.screen, layer.and_then(|layer| layer.screen.as_ref())) {
            (None, _) => [Some(Pass::between(at, weight)), None],
            (Some([yaw, pitch]), Some(screen)) => screen.passes(yaw, pitch, weight),
            // Aimed, but nothing says how its frames lie.
            (Some(_), None) => continue,
        };
        match layer.map(|layer| &layer.kind) {
            Some(LayerKind::Whole) => lay_clip(&overlay.clip, &overlay.nodes, at, weight, locals),
            Some(LayerKind::Overlay) | None => lay_overlay(model, overlay, layer, &passes, locals),
            Some(LayerKind::Replacement(entries)) => {
                lay_replacement(model, overlay, layer, entries, &passes, &start, locals);
            }
        }
    }
}

/// An overlay: what it adds to each node, then the nodes it holds in the space
/// of the object.
fn lay_overlay(
    model: &SkeletonCache,
    overlay: &OverlayPlay,
    layer: Option<&ClipLayer>,
    passes: &[Option<Pass>; 2],
    locals: &mut [RealOrientation],
) {
    let mut held = HeldNodes::before(model, overlay, locals);
    for node in 0..usize::from(overlay.clip.nodes) {
        let Some(target) = overlay.nodes.node(node) else { continue };
        if held.as_ref().is_some_and(|held| held.slots.get(target).is_some_and(Option::is_some)) {
            continue;
        }
        let Some(local) = locals.get_mut(target) else { continue };
        for pass in passes.iter().flatten() {
            if let Some(mut delta) = laid_value(&overlay.clip, layer, pass, node) {
                overlay.nodes.fit_delta(node, &mut delta);
                lay(local, &delta, pass.weight);
            }
        }
    }
    if let Some(held) = &mut held {
        held.restore(model, overlay, passes, locals);
    }
}

/// Section eight offsets blend in object space. Reuse one workspace and walk
/// only through the last affected node in parent-first order (Halo 4
/// 0x1405DDA40, 0x1406A1C90).
struct HeldNodes {
    slots: Vec<Option<usize>>,
    worlds: Vec<RealOrientation>,
    through: usize,
}

impl HeldNodes {
    /// Those the overlay's mask lets through (0x1405D9BB0).
    fn before(model: &SkeletonCache, overlay: &OverlayPlay, locals: &[RealOrientation]) -> Option<Self> {
        let offsets = overlay.clip.offsets.as_ref()?;
        if offsets.frames.len() < offsets.nodes.len() {
            return None;
        }
        let mut slots = vec![None; locals.len()];
        let mut count = 0;
        for (slot, &node) in offsets.nodes.iter().enumerate() {
            if let Some(node) = overlay.nodes.node(usize::from(node)).filter(|&node| node < locals.len()) {
                slots[node].get_or_insert(slot);
                count = count.max(model.rank(node) + 1);
            }
        }
        if count == 0 {
            return None;
        }
        let mut worlds = vec![RealOrientation::IDENTITY; locals.len()];
        for &node in &model.order()[..count] {
            worlds[node] = on_parent(model.parent(node).map(|parent| worlds[parent]), locals[node]);
        }
        Some(Self { slots, worlds, through: count })
    }

    fn restore(
        &mut self,
        model: &SkeletonCache,
        overlay: &OverlayPlay,
        passes: &[Option<Pass>; 2],
        locals: &mut [RealOrientation],
    ) {
        let Some(offsets) = &overlay.clip.offsets else { return };
        let Some(frames) = offsets.frames.len().checked_div(offsets.nodes.len()).filter(|&frames| frames > 0) else {
            return;
        };
        for &node in &model.order()[..self.through] {
            let parent = model.parent(node).map(|parent| self.worlds[parent]);
            if let Some(slot) = self.slots[node] {
                // Use the stored orientation instead of the local clip delta (0x14069DF20).
                let mut place = self.worlds[node];
                let stored = |frame: usize| {
                    let offset = offsets.frames.get(slot * frames + frame.min(frames - 1))?;
                    Some(whole_delta(&finite_transform(*offset)))
                };
                for pass in passes.iter().flatten() {
                    if let Some(delta) = pass.blend(stored) {
                        lay(&mut place, &delta, pass.weight);
                    }
                }
                place.rotation = place.rotation.normalized();
                locals[node] = parent.map_or(place, |parent| parent.inverse().multiply(place));
                self.worlds[node] = place;
            } else {
                self.worlds[node] = on_parent(parent, locals[node]);
            }
        }
    }
}

/// A replacement: each component it animates takes the clip's value, corrected
/// by its `object-space parent nodes` against the pose below it and the one the
/// overlays began with, `start`.
fn lay_replacement(
    model: &SkeletonCache,
    overlay: &OverlayPlay,
    layer: Option<&ClipLayer>,
    entries: &[ObjectSpaceParentNode],
    passes: &[Option<Pass>; 2],
    start: &[RealOrientation],
    locals: &mut [RealOrientation],
) {
    let corrections = if entries.is_empty() {
        Vec::new()
    } else {
        let on_model = |entry: &ObjectSpaceParentNode| {
            let node = overlay.nodes.node(usize::try_from(entry.node_index).ok()?)?;
            Some(ObjectSpaceParentNode { node_index: i16::try_from(node).ok()?, ..*entry })
        };
        let entries: Vec<ObjectSpaceParentNode> = entries.iter().filter_map(on_model).collect();
        replacement_corrections(&model.shape.skeleton, locals, start, &entries)
    };
    for node in 0..usize::from(overlay.clip.nodes) {
        let Some(target) = overlay.nodes.node(node) else { continue };
        let Some(local) = locals.get_mut(target) else { continue };
        for pass in passes.iter().flatten() {
            let Some(mut value) = laid_value(&overlay.clip, layer, pass, node) else { continue };
            overlay.nodes.fit_delta(node, &mut value);
            let animated = OrientationComponents {
                rotation: value.rotation.is_some(),
                translation: value.translation.is_some(),
                scale: value.scale.is_some(),
            };
            if animated == OrientationComponents::default() {
                continue;
            }
            let mut own = RealOrientation {
                rotation: value.rotation.unwrap_or(local.rotation),
                translation: value.translation.unwrap_or(local.translation),
                scale: value.scale.unwrap_or(local.scale),
            };
            if let Some(Some(correction)) = corrections.get(target) {
                correction.apply(&mut own, animated);
            }
            *local = if pass.weight > 1.0 - EPS { own } else { blend_transforms(*local, own, pass.weight) };
        }
    }
}

// =============================================================================
// Skinning
// =============================================================================

/// How a game reads a vertex's weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightRule {
    /// Halo CE: two weights, each node's part as it is.
    AsStored,
    /// Halo 2: the first weight is what the others leave of 1; the stored one
    /// is never read.
    FirstIsRest,
    /// Halo 3 and later: divided by their sum.
    Normalized,
}

impl WeightRule {
    pub fn of(game: GameId) -> Self {
        match game {
            GameId::HaloCe | GameId::HaloCeSpeartest => Self::AsStored,
            GameId::Halo2 => Self::FirstIsRest,
            GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::Halo2Amp
            | GameId::CampaignEvolved
            | GameId::Halo5 => Self::Normalized,
        }
    }

    /// What of each node a vertex takes. `None`: none of any, so it stays
    /// where the tag has it.
    fn shares(self, stored: [f32; 4]) -> Option<[f32; 4]> {
        let positive = stored.map(|weight| weight.max(0.0));
        let total: f32 = positive.iter().sum();
        match self {
            Self::FirstIsRest => {
                let [_, b, c, d] = stored;
                Some([1.0 - (b + c + d), b, c, d])
            }
            Self::AsStored | Self::Normalized if total <= 0.0001 => None,
            Self::AsStored => Some(positive),
            Self::Normalized => Some(positive.map(|weight| weight / total)),
        }
    }
}

/// A point of the bind pose where `rows` ([`PosedSkeleton::rows`]) put it. A
/// node past the rows adds nothing.
pub fn skin_point(rows: &[[f32; 4]], nodes: [u16; 4], weights: [f32; 4], point: [f32; 3], rule: WeightRule) -> [f32; 3] {
    skinned(rows, nodes, weights, rule, |rows| rows_transform_point(rows, point)).unwrap_or(point)
}

/// A direction of the bind pose as `rows` turn it, unit length: a normal or a
/// tangent.
pub fn skin_vector(rows: &[[f32; 4]], nodes: [u16; 4], weights: [f32; 4], vector: [f32; 3], rule: WeightRule) -> [f32; 3] {
    let turned = skinned(rows, nodes, weights, rule, |rows| rotate_by_rows(rows, vector));
    turned.filter(|turned| length(*turned) > 1e-6).map_or(vector, |turned| {
        let long = length(turned);
        turned.map(|axis| axis / long)
    })
}

fn skinned(
    rows: &[[f32; 4]],
    nodes: [u16; 4],
    weights: [f32; 4],
    rule: WeightRule,
    place: impl Fn(&[[f32; 4]]) -> [f32; 3],
) -> Option<[f32; 3]> {
    let mut out = [0.0; 3];
    for (node, share) in nodes.into_iter().zip(rule.shares(weights)?) {
        let first = usize::from(node) * 3;
        if share == 0.0 {
            continue;
        }
        if let Some(rows) = rows.get(first..first + 3) {
            let placed = place(rows);
            out = std::array::from_fn(|axis| out[axis] + placed[axis] * share);
        }
    }
    Some(out)
}

// =============================================================================
// Root movement
// =============================================================================

/// One frame of a clip's root movement, in the root's horizontal plane.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RootMovementFrame {
    /// How far the root moves from this frame to the next, world units, in
    /// the root's heading at this frame (forward `dx`, left `dy`). The
    /// codec's values are world units: the JMA writer scales them by 100
    /// only on export (`blam_tags::animation::jma`, `write_transform`).
    pub dx: f32,
    pub dy: f32,
    /// How far the root turns about up over the frame, radians.
    pub dyaw: f32,
}

/// A clip's per-frame root movement (`MovementData`), as scene sound reads
/// it for the root's speed. Frame `i` is the travel from frame `i` to
/// `i + 1`, the last frame's toward the end of the clip, as the JMA writer
/// folds it (`advance_movement`: each delta in the heading accumulated
/// before it, then the frame's turn).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RootMovement {
    pub frames: Vec<RootMovementFrame>,
}

impl RootMovement {
    /// The horizontal part of `movement`. Delta kinds keep their per-frame
    /// `dx`, `dy` and turn (the yaw of the frame's rotation: a yaw-only
    /// quaternion for `dx,dy,dyaw` and `dx,dy,dz,dyaw`, the angle-axis
    /// rotation's yaw for `dx,dy,dz,dangle-axis`). `XyzAbsolute` holds a
    /// root position per frame, so frame `i`'s travel is the next frame's
    /// position less its own, and the last frame's is none **\[inferred\]**:
    /// nothing traced where an absolute path goes after its last frame.
    pub fn from_movement(movement: &blam_tags::MovementData) -> Self {
        if movement.kind.is_absolute() {
            let positions = &movement.frames;
            let frames = (0..positions.len())
                .map(|i| match positions.get(i + 1) {
                    Some(next) => RootMovementFrame { dx: next.dx - positions[i].dx, dy: next.dy - positions[i].dy, dyaw: 0.0 },
                    None => RootMovementFrame::default(),
                })
                .collect();
            return Self { frames };
        }
        let frames = movement
            .frames
            .iter()
            .map(|frame| {
                let q = frame.rotation;
                let dyaw = (2.0 * (q.w * q.k + q.i * q.j)).atan2(1.0 - 2.0 * (q.j * q.j + q.k * q.k));
                RootMovementFrame { dx: frame.dx, dy: frame.dy, dyaw: if dyaw.is_finite() { dyaw } else { 0.0 } }
            })
            .collect();
        Self { frames }
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Where the clip has taken its root by frame position `at`: the way and
    /// the turn since frame 0. Earlier rounds of a loop are not in it.
    fn since_start(&self, at: f32) -> RealOrientation {
        let mut run = Travel::default();
        for (index, frame) in self.frames.iter().enumerate() {
            let part = (at - index as f32).min(1.0);
            if part <= 0.0 {
                break;
            }
            run.step(frame, part);
        }
        RealOrientation {
            rotation: RealQuaternion::from_yaw(run.heading),
            translation: RealPoint3d { x: run.x, y: run.y, z: 0.0 },
            scale: 1.0,
        }
    }

    /// The root's horizontal travel, world units, as the clip runs from
    /// frame position `from` to `to` (unwrapped, as `ClipPlay` reports a
    /// step: past `frame_count` a looping clip continues from `loop_frame`,
    /// `looped_frame_position`; with `loop_frame` at `frame_count` the clip
    /// does not loop and stops at its end). Each frame's travel spreads
    /// evenly over it, turned by the heading the step has turned through so
    /// far (relative to where the step began: only the length is used).
    /// Also the clip frames it ran over, clamped to the clip.
    /// `None` without movement, for a step that does not run forward, or
    /// one that runs over no frame of the clip.
    pub fn horizontal_travel(&self, from: f32, to: f32, frame_count: f32, loop_frame: f32) -> Option<([f32; 2], f32)> {
        if self.frames.is_empty() || !(from.is_finite() && to.is_finite() && frame_count.is_finite() && loop_frame.is_finite()) {
            return None;
        }
        if to <= from || frame_count <= 0.0 || from < 0.0 {
            return None;
        }
        let lap = frame_count - loop_frame;
        let looping = loop_frame >= 0.0 && lap >= 1.0;
        let (mut at, mut end) = (from, to);
        let mut run = Travel::default();
        let mut ran = 0.0f32;
        // A step is at most a few frames (the preview's 0.1 s hitch cap);
        // the bound only keeps a corrupt one finite.
        for _ in 0..100_000 {
            if at >= end {
                break;
            }
            if at >= frame_count {
                if !looping {
                    break;
                }
                // Past the end: on from the loop frame, the rest of the
                // step with it.
                let back = ((at - frame_count) / lap).floor() * lap + lap;
                at -= back;
                end -= back;
                continue;
            }
            let index = at.floor();
            let stop = end.min(index + 1.0).min(frame_count);
            let part = stop - at;
            if let Some(frame) = self.frames.get(index as usize) {
                run.step(frame, part);
            }
            ran += part;
            at = stop;
        }
        (ran > 0.0 && run.x.is_finite() && run.y.is_finite()).then_some(([run.x, run.y], ran))
    }

    /// The root's horizontal speed, world units per second, over a step
    /// from `from` to `to` ([`Self::horizontal_travel`]): the travel's
    /// length over the clip seconds it ran (`frames_per_second`, the
    /// authored rate, 30). The clip's own seconds, not the preview's
    /// playback rate: a slowed preview plays the same gait.
    pub fn horizontal_speed(&self, from: f32, to: f32, frame_count: f32, loop_frame: f32, frames_per_second: f32) -> Option<f32> {
        let ([x, y], ran) = self.horizontal_travel(from, to, frame_count, loop_frame)?;
        if !frames_per_second.is_finite() || frames_per_second <= 0.0 {
            return None;
        }
        let speed = (x * x + y * y).sqrt() / (ran / frames_per_second);
        speed.is_finite().then_some(speed)
    }
}

/// A root under way: each frame's travel in the heading before it, then the
/// frame's turn.
#[derive(Default)]
struct Travel {
    x: f32,
    y: f32,
    heading: f32,
}

impl Travel {
    fn step(&mut self, frame: &RootMovementFrame, part: f32) {
        let (sin, cos) = self.heading.sin_cos();
        self.x += part * (frame.dx * cos - frame.dy * sin);
        self.y += part * (frame.dx * sin + frame.dy * cos);
        self.heading += part * frame.dyaw;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animations::clip_poses::PlaybackClock;
    use blam_tags::animation::{ObjectSpaceOffsets, ObjectSpaceRule};
    use blam_tags::math::real_math::distance;

    fn moved(x: f32, y: f32, z: f32) -> RealOrientation {
        RealOrientation { translation: RealPoint3d { x, y, z }, ..RealOrientation::IDENTITY }
    }

    /// A quarter turn about up.
    fn quarter() -> RealQuaternion {
        RealQuaternion::from_yaw(std::f32::consts::FRAC_PI_2)
    }

    /// Nodes on `parents`, each one unit along x from its parent in the bind
    /// pose; roots at the origin.
    fn skeleton(parents: &[i16]) -> Vec<RenderModelPreviewNode> {
        let mut places: Vec<f32> = Vec::new();
        parents
            .iter()
            .enumerate()
            .map(|(index, &parent)| {
                let x = if parent < 0 { 0.0 } else { 1.0 };
                let place = x + usize::try_from(parent).ok().and_then(|parent| places.get(parent)).unwrap_or(&0.0);
                places.push(place);
                RenderModelPreviewNode {
                    name: format!("node {index}"),
                    parent,
                    bind_rotation: [0.0, 0.0, 0.0, 1.0],
                    bind_translation: [x, 0.0, 0.0],
                    inverse_bind: [[1.0, 0.0, 0.0, -place], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                }
            })
            .collect()
    }

    /// A clip of one frame.
    fn clip(transforms: Vec<RealOrientation>, layer: Option<ClipLayer>) -> ClipPose {
        ClipPose {
            frames: 1,
            nodes: transforms.len() as u16,
            loop_frame: 0,
            transforms: transforms.into(),
            movement: RootMovement::default(),
            solvers: layer.into_iter().map(|layer| Arc::new(layer) as Arc<dyn PoseSolver>).collect(),
            offsets: None,
            facial: None,
        }
    }

    fn overlay(clip: ClipPose, weight: f32) -> OverlayPlay {
        OverlayPlay { clip: Arc::new(clip), nodes: Arc::new(NodeMap::SAME), clock: PlaybackClock::Once, weight, screen: None }
    }

    fn play(clip: ClipPose, overlays: Vec<OverlayPlay>) -> ClipPlay {
        ClipPlay {
            clip: Arc::new(clip),
            nodes: Arc::new(NodeMap::SAME),
            clock: PlaybackClock::Once,
            time: 0.0,
            overlays,
            muted: Vec::new().into(),
            root_movement: false,
            weapon_ik: Vec::new(),
            hand_pose: None,
        }
    }

    fn posed(model: &SkeletonCache, play: &ClipPlay) -> PosedSkeleton {
        let mut out = PosedSkeleton::default();
        pose_skeleton(model, play, &mut out);
        out
    }

    fn at(posed: &PosedSkeleton, node: usize) -> [f32; 3] {
        let world = posed.worlds[node];
        [world[9], world[10], world[11]]
    }

    fn near(a: [f32; 3], b: [f32; 3]) -> bool {
        distance(a, b) < 1e-4
    }

    /// The bind pose of three nodes in a line.
    fn line() -> (SkeletonCache, Vec<RealOrientation>) {
        (SkeletonCache::of(&skeleton(&[-1, 0, 1])), vec![moved(0.0, 0.0, 0.0), moved(1.0, 0.0, 0.0), moved(1.0, 0.0, 0.0)])
    }

    /// A NaN rotation from the decoder is drawn as identity rather than
    /// poisoning the node's matrix; a finite one passes through normalized. A
    /// scale of 0 hides a node and stays.
    #[test]
    fn a_nan_rotation_is_posed_as_identity() {
        let turned = |i, w| RealOrientation { rotation: RealQuaternion { i, j: 0.0, k: 0.0, w }, ..RealOrientation::IDENTITY };
        assert_eq!(finite_transform(turned(f32::NAN, f32::NAN)), RealOrientation::IDENTITY);
        assert_eq!(finite_transform(turned(0.0, 2.0)), RealOrientation::IDENTITY, "a finite rotation is only normalized");
        let scaled = |scale| finite_transform(RealOrientation { scale, ..RealOrientation::IDENTITY }).scale;
        assert_eq!([scaled(0.0), scaled(f32::NAN), scaled(f32::INFINITY)], [0.0, 1.0, 1.0]);
        assert_eq!(finite_transform(moved(f32::NAN, 0.0, 0.0)).translation, RealPoint3d::ZERO);
    }

    /// A node may stand before its parent, and a circle of parents is cut at
    /// its first node.
    #[test]
    fn nodes_are_posed_after_their_parents_whatever_their_order() {
        let mut nodes = skeleton(&[-1, -1, 0]);
        nodes[1].parent = 2;
        nodes[1].bind_translation = [0.0, 1.0, 0.0];
        let model = SkeletonCache::of(&nodes);
        let mut out = PosedSkeleton::default();
        pose_at_rest(&model, None, &mut out);
        assert!(near(at(&out, 1), [1.0, 1.0, 0.0]), "{:?}", at(&out, 1));
        assert!(model.descends(1, 0) && !model.descends(0, 1));

        let circle = SkeletonCache::of(&skeleton(&[-1, 0, 3, 2]));
        assert_eq!([circle.parent(1), circle.parent(2), circle.parent(3)], [Some(0), None, Some(2)]);
        assert!(!circle.descends(2, 3));
    }

    /// The bind pose skins every vertex to where it is.
    #[test]
    fn the_bind_pose_moves_nothing() {
        let (model, bind) = line();
        let out = posed(&model, &play(clip(bind, None), Vec::new()));
        assert!(near(at(&out, 2), [2.0, 0.0, 0.0]));
        assert_eq!(out.rows.len(), 9);
        let point = skin_point(&out.rows, [2, 1, 0, 0], [0.5, 0.5, 0.0, 0.0], [2.5, 1.0, 0.0], WeightRule::Normalized);
        assert!(near(point, [2.5, 1.0, 0.0]), "{point:?}");
    }

    /// A muted node keeps the bind pose, and so does all below it.
    #[test]
    fn a_muted_node_and_what_hangs_on_it_keep_the_bind_pose() {
        let (model, mut frames) = line();
        frames[1].translation.x = 5.0;
        frames[2].translation.x = 7.0;
        let mut play = play(clip(frames, None), Vec::new());
        assert!(near(at(&posed(&model, &play), 2), [12.0, 0.0, 0.0]));
        play.muted = model.muted(&["node 1".to_owned()]);
        assert_eq!(*play.muted, [false, true, true]);
        assert!(near(at(&posed(&model, &play), 2), [2.0, 0.0, 0.0]));
    }

    /// `rotation = pose x delta`, `translation = pose + delta`, `scale = pose x
    /// delta`, by the weight; one of next to nothing is not laid.
    #[test]
    fn overlays_add_up_in_their_order() {
        let (model, bind) = line();
        let lift = |weight| overlay(clip(vec![moved(0.0, 0.0, 2.0); 3], None), weight);
        let out = posed(&model, &play(clip(bind.clone(), None), vec![lift(1.0), lift(0.5), lift(0.0001), lift(9.0)]));
        assert!(near(at(&out, 0), [0.0, 0.0, 5.0]), "{:?}", at(&out, 0));
        let turn = RealOrientation { rotation: quarter(), scale: 2.0, ..RealOrientation::IDENTITY };
        let turn = overlay(clip(vec![turn, RealOrientation::IDENTITY, RealOrientation::IDENTITY], None), 1.0);
        let out = posed(&model, &play(clip(bind, None), vec![turn]));
        assert!(near(at(&out, 1), [0.0, 2.0, 0.0]), "turned and scaled with its parent: {:?}", at(&out, 1));
    }

    /// What a layer does not animate stays as the pose below has it, and an
    /// overlay's node mask leaves nodes alone.
    #[test]
    fn a_layer_moves_only_what_it_animates() {
        let (model, bind) = line();
        let own = OverlayDelta { translation: Some(RealPoint3d { x: 3.0, y: 0.0, z: 0.0 }), ..OverlayDelta::default() };
        let values = vec![OverlayDelta::default(), own, own];
        let laid = |kind, keep: &[bool]| {
            let layer = ClipLayer { kind, nodes: 3, values: values.clone().into(), screen: None };
            let mut overlay = overlay(clip(bind.clone(), Some(layer)), 1.0);
            overlay.nodes = Arc::new(NodeMap::SAME.masked(keep));
            let out = posed(&model, &play(clip(bind.clone(), None), vec![overlay]));
            [at(&out, 1)[0], at(&out, 2)[0]]
        };
        assert_eq!(laid(LayerKind::Overlay, &[true; 3]), [4.0, 8.0]);
        assert_eq!(laid(LayerKind::Overlay, &[true, true, false]), [4.0, 5.0]);
        assert_eq!(laid(LayerKind::Replacement(Box::default()), &[true; 3]), [3.0, 6.0]);
    }

    /// Halo 4's entry names the replaced node: what the overlays below have
    /// added since the stack began is kept on top of the clip's value.
    #[test]
    fn a_replacement_keeps_what_the_overlays_before_it_added() {
        let (model, bind) = line();
        let components = OrientationComponents { rotation: true, translation: true, scale: true };
        let entry = ObjectSpaceParentNode {
            node_index: 1,
            translation: RealPoint3d::ZERO,
            rotation: RealQuaternion::IDENTITY,
            scale: 1.0,
            rule: ObjectSpaceRule::Node { components, motion_root: false },
        };
        let own = OverlayDelta { translation: Some(RealPoint3d { x: 3.0, y: 0.0, z: 0.0 }), ..OverlayDelta::default() };
        let values = vec![OverlayDelta::default(), own, OverlayDelta::default()];
        let replaced = |entries: Vec<ObjectSpaceParentNode>| {
            let kind = LayerKind::Replacement(entries.into());
            let layer = ClipLayer { kind, nodes: 3, values: values.clone().into(), screen: None };
            let lift = overlay(clip(vec![RealOrientation::IDENTITY, moved(0.0, 0.0, 2.0), RealOrientation::IDENTITY], None), 1.0);
            let replacement = overlay(clip(bind.clone(), Some(layer)), 1.0);
            at(&posed(&model, &play(clip(bind.clone(), None), vec![lift, replacement])), 1)
        };
        assert!(near(replaced(Vec::new()), [3.0, 0.0, 0.0]));
        assert!(near(replaced(vec![entry]), [3.0, 0.0, 2.0]));
    }

    /// A node of the `object space offset nodes` stays where it was in the
    /// object, plus its own offset, however the overlay turns its parents; its
    /// children go with it.
    #[test]
    fn a_node_held_in_object_space_does_not_follow_its_parent() {
        let model = SkeletonCache::of(&skeleton(&[-1, 0, 1, 2]));
        let mut bind = vec![moved(1.0, 0.0, 0.0); 4];
        bind[0] = RealOrientation::IDENTITY;
        let turn = RealOrientation { rotation: quarter(), ..RealOrientation::IDENTITY };
        let aim = || {
            let mut aim = clip(vec![turn, RealOrientation::IDENTITY, turn, RealOrientation::IDENTITY], None);
            aim.offsets = Some(ObjectSpaceOffsets { nodes: vec![2].into(), frames: vec![moved(0.0, 0.0, 0.5)].into() });
            overlay(aim, 1.0)
        };
        let out = posed(&model, &play(clip(bind.clone(), None), vec![aim()]));
        assert!(near(at(&out, 1), [0.0, 1.0, 0.0]), "its parent turned: {:?}", at(&out, 1));
        assert!(near(at(&out, 2), [2.0, 0.0, 0.5]), "{:?}", at(&out, 2));
        assert!(near(at(&out, 3), [3.0, 0.0, 0.5]), "with the held node, not turned: {:?}", at(&out, 3));

        let mut masked = aim();
        masked.nodes = Arc::new(NodeMap::SAME.masked(&[true, true, false, true]));
        let out = posed(&model, &play(clip(bind, None), vec![masked]));
        assert!(near(at(&out, 2), [0.0, 2.0, 0.0]), "the mask left it out: {:?}", at(&out, 2));
    }

    #[test]
    fn object_space_offsets_keep_nested_nodes_at_their_own_places() {
        let model = SkeletonCache::of(&skeleton(&[-1, 0, 1, 2]));
        let bind = vec![RealOrientation::IDENTITY, moved(1.0, 0.0, 0.0), moved(1.0, 0.0, 0.0), moved(1.0, 0.0, 0.0)];
        let turn = RealOrientation { rotation: quarter(), ..RealOrientation::IDENTITY };
        let mut layer = clip(vec![turn, RealOrientation::IDENTITY, RealOrientation::IDENTITY, RealOrientation::IDENTITY], None);
        layer.offsets = Some(ObjectSpaceOffsets {
            nodes: vec![2, 1].into(),
            frames: vec![moved(0.0, 0.0, 0.5), moved(0.0, 0.0, 1.0)].into(),
        });
        let out = posed(&model, &play(clip(bind, None), vec![overlay(layer, 1.0)]));
        assert!(near(at(&out, 1), [1.0, 0.0, 1.0]));
        assert!(near(at(&out, 2), [2.0, 0.0, 0.5]));
        assert!(near(at(&out, 3), [3.0, 0.0, 0.5]));
    }

    /// A clip of a parent graph: the root's height by the map's scale, and with
    /// `root_only` the bones of the model itself.
    #[test]
    fn a_clip_of_a_parent_graph_is_fitted_to_the_model() {
        let (model, _) = line();
        let mut long = clip(vec![moved(0.0, 0.0, 2.0), moved(3.0, 0.0, 0.0), moved(3.0, 0.0, 0.0)], None);
        long.transforms[1].rotation = quarter();
        let mut play = play(long, Vec::new());
        play.nodes = Arc::new(NodeMap { to: None, z_scale: 0.5, root_only: true });
        let out = posed(&model, &play);
        assert!(near(at(&out, 1), [1.0, 0.0, 1.0]) && near(at(&out, 2), [1.0, 1.0, 1.0]), "{:?}", at(&out, 2));
    }

    #[test]
    fn root_movement_carries_the_root_when_asked() {
        let (model, bind) = line();
        let mut walk = clip(bind.repeat(3), None);
        (walk.frames, walk.nodes) = (3, 3);
        walk.movement.frames = vec![RootMovementFrame { dx: 1.0, dy: 0.0, dyaw: std::f32::consts::FRAC_PI_2 }; 3];
        let since = walk.movement.since_start(1.5);
        assert!(near(since.translation.to_array(), [1.0, 0.5, 0.0]), "{since:?}");
        let mut play = play(walk, Vec::new());
        // Half way from frame 1 to frame 2.
        play.clock = PlaybackClock::Ratio(0.75);
        assert!(near(at(&posed(&model, &play), 0), [0.0; 3]));
        play.root_movement = true;
        assert!(near(at(&posed(&model, &play), 0), [1.0, 0.5, 0.0]));
    }

    #[test]
    fn the_sphere_holds_what_the_nodes_carry() {
        let (model, bind) = line();
        let model = model.with_vertices([([2.0, 0.0, 3.0], [2, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])]);
        let sphere = posed(&model, &play(clip(bind, None), Vec::new())).bounds(&model);
        assert!(near(sphere.center, [1.0, 0.0, 1.5]), "{sphere:?}");
        assert!((sphere.radius - (1.0f32 + 1.5 * 1.5).sqrt()).abs() < 1e-4);
        assert_eq!(PosedSkeleton::default().bounds(&SkeletonCache::of(&[])), BoundingSphere::default());
    }

    /// Node 0 stays put; node 1 moves everything one unit along x.
    const ROWS: [[f32; 4]; 6] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ];

    /// The sum is over every weight, so an influence past the rows still counts
    /// in it.
    #[test]
    fn later_games_divide_by_the_sum_of_the_weights() {
        let point = |nodes, weights, point| skin_point(&ROWS, nodes, weights, point, WeightRule::Normalized);
        assert_eq!(point([0, 1, 0, 0], [0.5, 0.5, 0.0, 0.0], [0.0; 3]), [0.5, 0.0, 0.0]);
        assert_eq!(point([0, 1, 0, 0], [0.25, 0.25, 0.0, 0.0], [0.0; 3]), [0.5, 0.0, 0.0]);
        assert_eq!(point([1, 0, 0, 0], [0.0; 4], [2.0, 0.0, 0.0]), [2.0, 0.0, 0.0], "no weight: where it is");
        assert_eq!(point([1, 9, 0, 0], [0.5, 0.5, 0.0, 0.0], [0.0; 3]), [0.5, 0.0, 0.0]);
    }

    /// Halo CE takes its weights as they are; Halo 2 never reads the first.
    #[test]
    fn the_classic_games_do_not_divide() {
        let x = |weights, rule| skin_point(&ROWS, [1, 0, 0, 0], weights, [0.0; 3], rule)[0];
        assert_eq!(x([0.25, 0.25, 0.0, 0.0], WeightRule::of(GameId::HaloCe)), 0.25);
        assert_eq!(x([0.0, 0.25, 0.0, 0.0], WeightRule::of(GameId::Halo2)), 0.75);
        assert_eq!(x([0.25, 0.25, 0.0, 0.0], WeightRule::of(GameId::Halo3)), 0.5);
    }

    #[test]
    fn a_skinned_direction_is_turned_and_unit_length() {
        let turned = [[0.0, -2.0, 0.0, 5.0], [2.0, 0.0, 0.0, 5.0], [0.0, 0.0, 2.0, 5.0]];
        let turned = skin_vector(&turned, [0; 4], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0], WeightRule::Normalized);
        assert!(near(turned, [0.0, 1.0, 0.0]), "{turned:?}");
    }

    /// A node the clip does not have stays at its bind pose under its parent,
    /// not at the origin.
    #[test]
    fn a_node_missing_from_the_pose_stays_at_bind() {
        let (model, _) = line();
        let out = posed(&model, &play(clip(vec![moved(0.5, 0.0, 0.0)], None), Vec::new()));
        assert!(near(at(&out, 0), [0.5, 0.0, 0.0]), "{:?}", at(&out, 0));
        assert!(near(at(&out, 2), [2.5, 0.0, 0.0]), "{:?}", at(&out, 2));
        let row = out.rows[6];
        assert!((row[0] - 1.0).abs() < 1e-4 && (row[3] - 0.5).abs() < 1e-4, "the child's skin is its parent's move: {row:?}");
    }

    /// Scale compounds down the parent chain: under scales of 2 and 2 a
    /// grandchild's link reaches 4 times out; a sibling takes only its
    /// parent's.
    #[test]
    fn pose_reach_compounds_scale_down_the_chain() {
        let model = SkeletonCache::of(&skeleton(&[-1, 0, 1, 0]));
        let scaled = |x, y, scale| RealOrientation { scale, ..moved(x, y, 0.0) };
        let frames = vec![scaled(0.0, 0.0, 2.0), scaled(1.0, 0.0, 2.0), scaled(1.0, 0.0, 1.0), scaled(0.0, 2.0, 1.0)];
        let out = posed(&model, &play(clip(frames, None), Vec::new()));
        assert!(near(at(&out, 1), [2.0, 0.0, 0.0]), "{:?}", at(&out, 1));
        assert!(near(at(&out, 2), [6.0, 0.0, 0.0]), "{:?}", at(&out, 2));
        assert!(near(at(&out, 3), [0.0, 4.0, 0.0]), "{:?}", at(&out, 3));
    }

    /// A clip hides a node by scaling it to 0, and all below it with it.
    #[test]
    fn a_node_a_clip_scales_to_zero_stays_hidden() {
        let (model, mut frames) = line();
        frames[1].scale = 0.0;
        let out = posed(&model, &play(clip(frames, None), Vec::new()));
        assert!(near(at(&out, 2), at(&out, 1)), "the child folds onto its parent: {:?}", at(&out, 2));
        let world = out.worlds[2];
        assert!(world[..9].iter().all(|value| value.abs() < 1e-6), "{world:?}");
    }
}

#[cfg(test)]
mod root_movement_tests {
    use super::{RootMovement, RootMovementFrame};
    use blam_tags::math::RealQuaternion;
    use blam_tags::{MovementData, MovementFrame, MovementKind};

    fn steady(frames: usize, dx: f32) -> RootMovement {
        RootMovement { frames: vec![RootMovementFrame { dx, dy: 0.0, dyaw: 0.0 }; frames] }
    }

    /// 0.075 world units a frame at 30 frames a second is 2.25 world units
    /// a second, whatever the step's length; a fractional step counts its
    /// share of each frame.
    #[test]
    fn a_steady_track_reads_its_speed_over_any_step() {
        let track = steady(20, 0.075);
        for (from, to) in [(0.0, 1.0), (2.0, 5.0), (3.25, 3.75), (0.5, 19.5)] {
            let speed = track.horizontal_speed(from, to, 20.0, 0.0, 30.0).unwrap();
            assert!((speed - 2.25).abs() < 1e-4, "{from}..{to}: {speed}");
        }
    }

    /// The travel sums the frames crossed: two slow frames and one fast.
    #[test]
    fn the_travel_sums_the_frames_crossed() {
        let track = RootMovement {
            frames: vec![
                RootMovementFrame { dx: 0.02, dy: 0.0, dyaw: 0.0 },
                RootMovementFrame { dx: 0.02, dy: 0.0, dyaw: 0.0 },
                RootMovementFrame { dx: 0.11, dy: 0.0, dyaw: 0.0 },
            ],
        };
        let ([x, y], ran) = track.horizontal_travel(0.0, 3.0, 3.0, 3.0).unwrap();
        assert!((x - 0.15).abs() < 1e-6 && y.abs() < 1e-6 && (ran - 3.0).abs() < 1e-6);
        let speed = track.horizontal_speed(0.0, 3.0, 3.0, 3.0, 30.0).unwrap();
        assert!((speed - 1.5).abs() < 1e-4, "{speed}");
    }

    /// A sideways track reads the same speed as a forward one: the length
    /// of (dx, dy).
    #[test]
    fn sideways_travel_counts_its_length() {
        let track = RootMovement { frames: vec![RootMovementFrame { dx: 0.03, dy: 0.04, dyaw: 0.0 }; 10] };
        let speed = track.horizontal_speed(0.0, 2.0, 10.0, 0.0, 30.0).unwrap();
        assert!((speed - 1.5).abs() < 1e-4, "{speed}");
    }

    /// A step that wraps a looping clip continues from the loop frame: the
    /// frames after it are the ones crossed, not those before.
    #[test]
    fn a_wrapping_step_continues_from_the_loop_frame() {
        let mut frames = vec![RootMovementFrame { dx: 1.0, dy: 0.0, dyaw: 0.0 }; 2];
        frames.extend(vec![RootMovementFrame { dx: 0.05, dy: 0.0, dyaw: 0.0 }; 8]);
        let track = RootMovement { frames };
        // 9 → 12 unwrapped, loop frame 2: frames 9, then 2 and 3.
        let ([x, _], ran) = track.horizontal_travel(9.0, 12.0, 10.0, 2.0).unwrap();
        assert!((x - 0.15).abs() < 1e-5 && (ran - 3.0).abs() < 1e-5, "{x} {ran}");
    }

    /// A clip that does not loop stops at its end: the time past it runs
    /// over no frame and is not counted.
    #[test]
    fn a_clip_that_does_not_loop_stops_at_its_end() {
        let track = steady(10, 0.075);
        let ([x, _], ran) = track.horizontal_travel(8.0, 13.0, 10.0, 10.0).unwrap();
        assert!((x - 0.15).abs() < 1e-5 && (ran - 2.0).abs() < 1e-5);
        assert!((track.horizontal_speed(8.0, 13.0, 10.0, 10.0, 30.0).unwrap() - 2.25).abs() < 1e-4);
        assert_eq!(track.horizontal_travel(10.0, 12.0, 10.0, 10.0), None, "past the end it ran over no frame");
    }

    /// No movement, a paused step and a backward one give no speed.
    #[test]
    fn no_track_or_no_forward_step_gives_none() {
        assert_eq!(RootMovement::default().horizontal_speed(0.0, 3.0, 10.0, 0.0, 30.0), None);
        let track = steady(10, 0.075);
        assert_eq!(track.horizontal_speed(4.0, 4.0, 10.0, 0.0, 30.0), None);
        assert_eq!(track.horizontal_speed(5.0, 4.0, 10.0, 0.0, 30.0), None);
        assert_eq!(track.horizontal_speed(f32::NAN, 4.0, 10.0, 0.0, 30.0), None);
    }

    /// A turning track: half a turn over a step that moves 1 forward each
    /// frame comes back on itself, shorter than the frames' sum.
    #[test]
    fn a_turning_track_sums_its_travel_as_vectors() {
        let track = RootMovement { frames: vec![RootMovementFrame { dx: 1.0, dy: 0.0, dyaw: std::f32::consts::PI }; 4] };
        let ([x, y], _) = track.horizontal_travel(0.0, 2.0, 4.0, 0.0).unwrap();
        assert!(x.abs() < 1e-5 && y.abs() < 1e-5, "{x} {y}");
    }

    /// The codec's movement converts: a delta kind keeps dx, dy and the
    /// yaw of its rotation; an absolute track becomes the differences of
    /// its positions, its last frame still.
    #[test]
    fn movement_data_converts_by_its_kind() {
        let yaw = 0.25f32;
        let delta = MovementData {
            kind: MovementKind::DxDyDyaw,
            frames: vec![MovementFrame { dx: 0.1, dy: -0.2, dz: 0.0, rotation: RealQuaternion { i: 0.0, j: 0.0, k: (yaw / 2.0).sin(), w: (yaw / 2.0).cos() } }],
        };
        let converted = RootMovement::from_movement(&delta);
        assert_eq!(converted.frames.len(), 1);
        let frame = converted.frames[0];
        assert!((frame.dx - 0.1).abs() < 1e-6 && (frame.dy + 0.2).abs() < 1e-6 && (frame.dyaw - yaw).abs() < 1e-5, "{frame:?}");

        let at = |x: f32, y: f32| MovementFrame { dx: x, dy: y, ..Default::default() };
        let absolute = MovementData { kind: MovementKind::XyzAbsolute, frames: vec![at(1.0, 1.0), at(1.5, 1.0), at(1.5, 2.0)] };
        let converted = RootMovement::from_movement(&absolute);
        assert_eq!(
            converted.frames,
            vec![
                RootMovementFrame { dx: 0.5, dy: 0.0, dyaw: 0.0 },
                RootMovementFrame { dx: 0.0, dy: 1.0, dyaw: 0.0 },
                RootMovementFrame::default(),
            ]
        );
        assert!(RootMovement::from_movement(&MovementData::default()).is_empty());
    }

}
