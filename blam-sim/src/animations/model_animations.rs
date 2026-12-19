//! A model's animations read through the kit: its graph and each parent
//! graph above it, listed in the inherited order, and one decoded into
//! poses (a held weapon's layers over it, overlays laid at rest, an
//! overlay's frame laid over other rows); Halo CE's from the object's
//! `model_animations` ([`crate::animations::animation_data_halo1`]).
//!
//! Every read goes through the caller's [`ReadTag`] (a reference's path, its
//! extension and group), so the host's documents answer for their files.
//! The functions take the tag the object names its graph from: a `.model`
//! (a later object's, which the caller finds), or a Halo CE object.

use std::borrow::Borrow;

use blam_tags::paths::tag_ref_path;
use blam_tags::{Animation, AnimationGraph, JmaKind, Skeleton, TagFile};

use crate::animations::animation_playback::PreviewAnimationEntry;
use crate::animations::animation_pose::DecodedAnimationPose;
use crate::tag_files::tag_fields::object_reference;

/// A tag read by reference: its path without the extension, the extension
/// and the group.
pub type ReadTag<'a> = &'a dyn Fn(&str, &str, [u8; 4]) -> anyhow::Result<TagFile>;

/// The animations `model` (a `.model`) lists through its graph chain.
pub fn list_model_animations(read: ReadTag<'_>, model: &TagFile) -> Result<Vec<PreviewAnimationEntry>, String> {
    let jmad_ref = tag_ref_path(&model.root(), "animation")
        .ok_or("This model references no animation graph.")?;
    let chain = load_graph_chain(read, &jmad_ref)?;
    let animations = chain
        .iter()
        .map(|jmad| Animation::new(jmad).map_err(|error| error.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(inherited_animation_order(&animations)
        .into_iter()
        .filter_map(|(graph, index)| animations[graph].get(index))
        .map(|group| PreviewAnimationEntry {
            name: group
                .name
                .clone()
                .unwrap_or_else(|| format!("animation {}", group.index)),
            frame_count: group.frame_count.max(0) as u16,
            kind: blam_tags::extract::animation::jma_extension_for(group),
            playable: !group.blob.is_empty(),
        })
        .collect())
}

/// A model's graph, then each `parent animation graph` above it. A parent
/// that will not load ends the chain rather than losing the graph's own list.
pub fn load_graph_chain(read: ReadTag<'_>, first: &str) -> Result<Vec<TagFile>, String> {
    read_graph_chain(first, |path| read(path, "model_animation_graph", *b"jmad").map_err(|error| error.to_string()))
}

/// Walk the same chain when the caller holds shared tags.
pub(crate) fn read_graph_chain<T: Borrow<TagFile>>(
    first: &str,
    load: impl Fn(&str) -> Result<T, String>,
) -> Result<Vec<T>, String> {
    let mut seen = vec![first.to_owned()];
    let mut chain = vec![load(first)?];
    loop {
        let parent = chain.last().and_then(|jmad| {
            let parent = Animation::new(jmad.borrow()).ok()?.parent()?.to_owned();
            (!seen.contains(&parent)).then_some(parent)
        });
        let Some(jmad) = parent.and_then(|parent| {
            let jmad = load(&parent).ok()?;
            seen.push(parent);
            Some(jmad)
        }) else {
            return Ok(chain);
        };
        chain.push(jmad);
    }
}

/// Every animation of a graph chain as (graph, index): a graph's own, then
/// what it inherits. A name a nearer graph holds replaces the one above it.
pub fn inherited_animation_order(animations: &[Animation<'_>]) -> Vec<(usize, usize)> {
    let mut names = std::collections::HashSet::new();
    let mut order = Vec::new();
    for (graph, animation) in animations.iter().enumerate() {
        let start = order.len();
        for group in animation.iter() {
            if group
                .name
                .as_ref()
                .is_none_or(|name| !names.contains(name.as_str()))
            {
                order.push((graph, group.index));
            }
        }
        names.extend(
            order[start..]
                .iter()
                .filter_map(|&(graph, index)| animations[graph].get(index)?.name.as_deref()),
        );
    }
    order
}

/// Where `clip` is found in the graph chain, nearest first: the graph that
/// holds it and its group. The layer was chosen from the whole inherited list,
/// so it is looked up the way that list resolves a name, a child's override
/// before its parent's clip.
fn find_in_chain<'a, 'b>(
    animations: &'b [Animation<'a>],
    clip: &str,
) -> Option<(usize, &'b blam_tags::AnimationGroup<'a>)> {
    animations
        .iter()
        .enumerate()
        .find_map(|(graph, animation)| animation.find(clip).map(|group| (graph, group)))
}

/// For each node of `layer`, the node of `base` of the same name, if any:
/// how a layer from another graph of the chain reaches the base clip's
/// skeleton.
pub fn nodes_by_name(layer: &Skeleton, base: &Skeleton) -> Vec<Option<usize>> {
    layer
        .nodes
        .iter()
        .map(|node| base.nodes.iter().position(|other| other.name == node.name))
        .collect()
}

/// Lay `layer` over every frame of `pose`, leaving the arm it does not reach.
/// `pose` is in `skeleton`, the skeleton of graph `base_graph` of `chain`; the
/// layer's clip may come from another graph of the chain, and then decodes
/// against that graph's skeleton and reaches `pose` by node name.
fn lay_over(
    pose: &mut blam_tags::Pose,
    chain: &[&TagFile],
    animations: &[Animation<'_>],
    base_graph: usize,
    skeleton: &Skeleton,
    left_arm: &[bool],
    layer: &crate::units::unit_animation::PoseLayer,
) {
    use crate::units::unit_animation::Arm;
    let Some((graph, group)) = find_in_chain(animations, &layer.clip) else {
        return;
    };
    let Ok(clip) = group.decode() else {
        return;
    };
    let own_skeleton;
    let (layer_skeleton, to_base) = if graph == base_graph {
        (skeleton, None)
    } else {
        let Some(&tag) = chain.get(graph) else {
            return;
        };
        own_skeleton = Skeleton::from_tag(tag);
        let to_base = nodes_by_name(&own_skeleton, skeleton);
        (&own_skeleton, Some(to_base))
    };
    let kind = blam_tags::extract::animation::jma_kind_for(group);
    for row in &mut pose.frames {
        // The base row as the layer's skeleton lists its nodes; one the base
        // does not have rests where nothing moves it.
        let layer_row: std::borrow::Cow<'_, [blam_tags::NodeTransform]> = match &to_base {
            None => std::borrow::Cow::Borrowed(row.as_slice()),
            Some(to_base) => to_base
                .iter()
                .map(|at| at.and_then(|at| row.get(at).copied()).unwrap_or(blam_tags::NodeTransform::IDENTITY))
                .collect(),
        };
        let composed = match kind {
            JmaKind::Jmo => clip.runtime_overlay_pose(layer_skeleton, &layer_row),
            JmaKind::Jmr => {
                clip.retargeted_replacement_pose(layer_skeleton, &layer_row, &group.object_space_parents)
            }
            _ => clip.replacement_pose(layer_skeleton, &layer_row),
        };
        let Some(composed) = composed.frames.into_iter().next() else {
            continue;
        };
        for (layer_node, new) in composed.into_iter().enumerate() {
            let node = match &to_base {
                None => Some(layer_node),
                Some(to_base) => to_base.get(layer_node).copied().flatten(),
            };
            let Some(node) = node else {
                continue;
            };
            let on_left = left_arm.get(node).copied().unwrap_or(false);
            let reached = match layer.arm {
                None => true,
                Some(Arm::Left) => on_left,
                Some(Arm::NotLeft) => !on_left,
            };
            if let (true, Some(old)) = (reached, row.get_mut(node)) {
                *old = new;
            }
        }
    }
}

/// Worker half of the decode request: the extractor's exact composition
/// recipe (`write_group_jma`), minus the file write, with what a held weapon
/// lays over the clip.
///
/// `model` is the `.model` the graph is named from.
pub fn decode_held_animation(
    read: ReadTag<'_>,
    model: &TagFile,
    animation_index: usize,
    layers: &[crate::units::unit_animation::PoseLayer],
) -> Result<DecodedAnimationPose, String> {
    let root = model.root();
    let jmad_ref =
        tag_ref_path(&root, "animation").ok_or("This model references no animation graph.")?;
    let chain = load_graph_chain(read, &jmad_ref)?;
    let animations = chain
        .iter()
        .map(|jmad| Animation::new(jmad).map_err(|error| error.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let (graph, animation_index) = inherited_animation_order(&animations)
        .get(animation_index)
        .copied()
        .ok_or("The graph no longer lists this animation.")?;
    let render_tag = tag_ref_path(&root, "render model").and_then(|reference| {
        read(&reference, "render_model", *b"mode").ok()
    });
    let chain: Vec<_> = chain.iter().collect();
    decode_graph_animation(&chain, &animations, (graph, animation_index), render_tag.as_ref(), layers)
}

/// Decode a graph-local row selected from this chain, against its owner's
/// skeleton, with defaults from the model's render tag.
pub(crate) fn decode_graph_animation(
    chain: &[&TagFile],
    animations: &[Animation<'_>],
    (graph, animation_index): (usize, usize),
    render_tag: Option<&TagFile>,
    layers: &[crate::units::unit_animation::PoseLayer],
) -> Result<DecodedAnimationPose, String> {
    let (jmad, animation) = (chain[graph], &animations[graph]);
    let skeleton = Skeleton::from_tag(jmad);
    let object_space =
        blam_tags::extract::animation::additional_node_data_is_object_space(animation);
    let defaults = blam_tags::extract::animation::build_defaults(
        &skeleton,
        jmad,
        render_tag,
        object_space,
    );
    let group = animation
        .get(animation_index)
        .ok_or("The graph no longer lists this animation.")?;
    if group.blob.is_empty() {
        return Err(
            "This animation has no payload — a composite/runtime blend, or data the build \
             never kept."
                .to_owned(),
        );
    }
    let clip = group.decode().map_err(|error| error.to_string())?;

    let kind = blam_tags::extract::animation::jma_kind_for(group);
    let base = match kind {
        JmaKind::Jmo | JmaKind::Jmr => {
            let graph = AnimationGraph::from_tag(jmad);
            animation
                .overlay_base_pose(&graph, group, &skeleton, &defaults)
                .unwrap_or_else(|| defaults.clone())
        }
        _ => defaults.clone(),
    };
    // Halo 2, Halo 3 and ODST compose as their solver does. Graphs with
    // Reach's data-driven blocks (Reach, Halo 4, H2A, Campaign Evolved) keep
    // the export composition until their solver's rules are checked.
    let solver_rules = jmad
        .root()
        .field_path("definitions/NEW blend screens")
        .is_none();
    let mut pose = match kind {
        JmaKind::Jmo if solver_rules => clip.runtime_overlay_pose(&skeleton, &base),
        JmaKind::Jmr if solver_rules => {
            clip.retargeted_replacement_pose(&skeleton, &base, &group.object_space_parents)
        }
        JmaKind::Jmo => {
            let (mut reference, mut body) = clip.overlay_pose(&skeleton, &base);
            body.apply_object_space_corrections(
                &mut reference,
                &skeleton,
                &base,
                &group.object_space_parents,
            );
            body
        }
        JmaKind::Jmr => {
            let mut body = clip.replacement_pose(&skeleton, &base);
            let mut reference = base.clone();
            body.apply_object_space_corrections(
                &mut reference,
                &skeleton,
                &base,
                &group.object_space_parents,
            );
            body
        }
        _ => clip.pose(&skeleton, Some(&defaults)),
    };
    // Reach's data-driven board lays the state's blend screens over an
    // action: at rest, aiming and looking ahead.
    if !matches!(kind, JmaKind::Jmo | JmaKind::Jmr) {
        crate::animations::blend_screens_reach::lay_blend_screens(
            jmad,
            animation,
            &skeleton,
            animation_index,
            &mut pose,
        );
    }
    if !layers.is_empty() {
        let left_arm = crate::units::unit_animation::left_arm_nodes(jmad);
        for layer in layers {
            lay_over(&mut pose, chain, animations, graph, &skeleton, &left_arm, layer);
        }
    }

    let loop_frame = usize::try_from(group.loop_frame_index).unwrap_or(0);
    // The clip's root movement, for the root's speed (scene sound's
    // footstep gait); never folded into the drawn pose, which plays in
    // place. Only the base kinds carry movement (the JMA writer folds it
    // for JMA / JMT / JMZ alone, `compose_frame_bone`); an overlay or a
    // replacement has none to give.
    let movement = if matches!(kind, JmaKind::Jmo | JmaKind::Jmr) {
        crate::animations::animation_pose::RootMovement::default()
    } else {
        crate::animations::animation_pose::RootMovement::from_movement(&clip.movement)
    };
    Ok(DecodedAnimationPose {
        solvers: crate::animations::animation_ik::solve::read_pose_solvers(&chain[graph..], group),
        movement,
        ..DecodedAnimationPose::new(&skeleton, &pose, loop_frame)
    })
}

/// One overlay [`decode_overlays_at_rest`] lays: an animation (its index in
/// the inherited list, `list_model_animations`' order) at a ratio of its
/// length.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RestOverlay {
    pub animation_index: usize,
    pub ratio: f32,
}

/// The frame an overlay at `ratio` plays, as Halo 2 places it
/// (`animation_frame_from_ratio` MCC Sapien S `0x68A9A0`): `ratio` of
/// `frame count − 1` (plus 0.0001), kept in `[0, frame count − 1 + 0.0001]`;
/// its whole frame and the fraction toward the next
/// (`animation_compute_orientations` S `0x7CABC0` truncates the frame and
/// keeps the remainder as the blend).
fn overlay_frame_at(frame_count: usize, ratio: f32) -> (usize, f32) {
    let last = frame_count.max(1) as f32 - 1.0 + 0.0001;
    let at = last * ratio;
    let at = if at >= 0.0 { at.min(last) } else { 0.0 };
    let whole = at.trunc();
    (whole as usize, at - whole)
}

/// `a` toward `b` by `blend`: rotation nlerp on the shorter arc,
/// translation and scale linear (the overlay's own deltas blend so; the
/// base is shared, so blending the composed rows is the same).
fn blend_rows(a: &[blam_tags::NodeTransform], b: &[blam_tags::NodeTransform], blend: f32) -> Vec<blam_tags::NodeTransform> {
    a.iter()
        .zip(b)
        .map(|(a, b)| blam_tags::NodeTransform {
            rotation: a.rotation.nlerp(b.rotation, blend),
            translation: blam_tags::math::RealPoint3d {
                x: a.translation.x + (b.translation.x - a.translation.x) * blend,
                y: a.translation.y + (b.translation.y - a.translation.y) * blend,
                z: a.translation.z + (b.translation.z - a.translation.z) * blend,
            },
            scale: a.scale + (b.scale - a.scale) * blend,
        })
        .collect()
}

/// The `.model` `model` with no base animation (its default pose,
/// `build_defaults` over the model's own graph's skeleton) and `overlays`
/// laid over it in order, each at full weight and its ratio, as Halo 2's
/// animation manager plays overlays over an empty base channel
/// (`runtime_overlay_frame`, the game's `k_overlay_blend`; G-H2f: a
/// vehicle at rest, `vehicles.cpp` S `0xA3AB30`). An overlay from a parent
/// graph decodes against that graph's skeleton and reaches the model's by
/// node name. One frame. `Err` for an overlay that is not one (not a JMO),
/// has no payload, or is not listed.
pub fn decode_overlays_at_rest(
    read: ReadTag<'_>,
    model: &TagFile,
    overlays: &[RestOverlay],
) -> Result<DecodedAnimationPose, String> {
    let root = model.root();
    let jmad_ref =
        tag_ref_path(&root, "animation").ok_or("This model references no animation graph.")?;
    let chain = load_graph_chain(read, &jmad_ref)?;
    let animations = chain
        .iter()
        .map(|jmad| Animation::new(jmad).map_err(|error| error.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let order = inherited_animation_order(&animations);
    let render_tag = tag_ref_path(&root, "render model").and_then(|reference| {
        read(&reference, "render_model", *b"mode").ok()
    });
    let selected = overlays.iter().map(|overlay| {
        order.get(overlay.animation_index).copied()
            .map(|selection| (selection, overlay.ratio))
            .ok_or("The graph no longer lists this animation.")
    });
    let chain: Vec<_> = chain.iter().collect();
    decode_graph_overlays_at_rest(&chain, &animations, render_tag.as_ref(), selected)
}

/// Compose already-selected overlays on the model graph's default pose.
pub(crate) fn decode_graph_overlays_at_rest(
    chain: &[&TagFile],
    animations: &[Animation<'_>],
    render_tag: Option<&TagFile>,
    overlays: impl IntoIterator<Item = Result<((usize, usize), f32), &'static str>>,
) -> Result<DecodedAnimationPose, String> {
    let jmad = chain[0];
    let skeleton = Skeleton::from_tag(jmad);
    let object_space =
        blam_tags::extract::animation::additional_node_data_is_object_space(&animations[0]);
    let mut row = blam_tags::extract::animation::build_defaults(
        &skeleton,
        jmad,
        render_tag,
        object_space,
    );
    for overlay in overlays {
        let ((graph, index), ratio) = overlay?;
        let group = animations[graph]
            .get(index)
            .ok_or("The graph no longer lists this animation.")?;
        let name = group.name.clone().unwrap_or_else(|| format!("animation {index}"));
        if group.blob.is_empty() {
            return Err(format!("{name}: no payload"));
        }
        if blam_tags::extract::animation::jma_kind_for(group) != JmaKind::Jmo {
            return Err(format!("{name}: not an overlay"));
        }
        let clip = group.decode().map_err(|error| format!("{name}: {error}"))?;
        let own_skeleton;
        let (layer_skeleton, to_base) = if graph == 0 {
            (&skeleton, None)
        } else {
            own_skeleton = Skeleton::from_tag(chain[graph]);
            let to_base = nodes_by_name(&own_skeleton, &skeleton);
            (&own_skeleton, Some(to_base))
        };
        // The base row as the layer's skeleton lists its nodes; one the
        // base does not have rests where nothing moves it.
        let layer_row: Vec<blam_tags::NodeTransform> = match &to_base {
            None => row.clone(),
            Some(to_base) => to_base
                .iter()
                .map(|at| at.and_then(|at| row.get(at).copied()).unwrap_or(blam_tags::NodeTransform::IDENTITY))
                .collect(),
        };
        let (frame, blend) = overlay_frame_at(usize::from(clip.frame_count), ratio);
        let last = usize::from(clip.frame_count.max(1)) - 1;
        let at = clip.runtime_overlay_frame(layer_skeleton, &layer_row, frame.min(last));
        let composed = if blend > 0.0 && frame < last {
            let next = clip.runtime_overlay_frame(layer_skeleton, &layer_row, frame + 1);
            blend_rows(&at, &next, blend)
        } else {
            at
        };
        for (layer_node, new) in composed.into_iter().enumerate() {
            let node = match &to_base {
                None => Some(layer_node),
                Some(to_base) => to_base.get(layer_node).copied().flatten(),
            };
            if let Some(old) = node.and_then(|node| row.get_mut(node)) {
                *old = new;
            }
        }
    }
    let pose = blam_tags::Pose { frames: vec![row] };
    Ok(DecodedAnimationPose::new(&skeleton, &pose, 0))
}

/// Frame `frame` of the overlay `animation_index` of the `.model` `model` (its index in
/// the inherited list, `list_model_animations`' order) laid over each of
/// `frames` (rows in `skeleton_names`' order, reached by node name), as Halo
/// 3's runtime plays an overlay channel over the channels before it
/// (`runtime_overlay_frame`: on its animated tracks rotation `base × delta`,
/// translation `base + delta`, scale `base × delta`). A node the rows do not
/// name is left alone. `Err` for an animation that is not an overlay (not a
/// JMO), has no payload, or is not listed.
pub fn lay_overlay_frame(
    read: ReadTag<'_>,
    model: &TagFile,
    animation_index: usize,
    frame: usize,
    skeleton_names: &[String],
    frames: &mut [Vec<crate::animations::animation_pose::PreviewNodeTransform>],
) -> Result<(), String> {
    let jmad_ref =
        tag_ref_path(&model.root(), "animation").ok_or("This model references no animation graph.")?;
    let chain = load_graph_chain(read, &jmad_ref)?;
    let animations = chain
        .iter()
        .map(|jmad| Animation::new(jmad).map_err(|error| error.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let (graph, index) = inherited_animation_order(&animations)
        .get(animation_index)
        .copied()
        .ok_or("The graph no longer lists this animation.")?;
    lay_graph_overlay_frame(&chain[graph], &animations[graph], index, frame, skeleton_names, frames)
}

/// Lay an overlay already selected in its owning graph over the given rows.
pub(crate) fn lay_graph_overlay_frame(
    tag: &TagFile,
    animation: &Animation<'_>,
    index: usize,
    frame: usize,
    skeleton_names: &[String],
    frames: &mut [Vec<crate::animations::animation_pose::PreviewNodeTransform>],
) -> Result<(), String> {
    use crate::animations::animation_pose::PreviewNodeTransform;
    use blam_tags::math::{RealPoint3d, RealQuaternion};
    let group = animation.get(index).ok_or("The graph no longer lists this animation.")?;
    let name = group.name.clone().unwrap_or_else(|| format!("animation {index}"));
    if group.blob.is_empty() {
        return Err(format!("{name}: no payload"));
    }
    if blam_tags::extract::animation::jma_kind_for(group) != JmaKind::Jmo {
        return Err(format!("{name}: not an overlay"));
    }
    let clip = group.decode().map_err(|error| format!("{name}: {error}"))?;
    let skeleton = Skeleton::from_tag(tag);
    let to_rows: Vec<Option<usize>> =
        skeleton.nodes.iter().map(|node| skeleton_names.iter().position(|other| *other == node.name)).collect();
    let frame = frame.min(usize::from(clip.frame_count.max(1)) - 1);
    for row in frames.iter_mut() {
        let base: Vec<blam_tags::NodeTransform> = to_rows
            .iter()
            .map(|at| match at.and_then(|at| row.get(at)) {
                Some(t) => blam_tags::NodeTransform {
                    rotation: RealQuaternion { i: t.rotation[0], j: t.rotation[1], k: t.rotation[2], w: t.rotation[3] },
                    translation: RealPoint3d { x: t.translation[0], y: t.translation[1], z: t.translation[2] },
                    scale: t.scale,
                },
                None => blam_tags::NodeTransform::IDENTITY,
            })
            .collect();
        let composed = clip.runtime_overlay_frame(&skeleton, &base, frame);
        for (new, at) in composed.iter().zip(&to_rows) {
            if let Some(old) = at.and_then(|at| row.get_mut(at)) {
                *old = PreviewNodeTransform::from_node_transform(new);
            }
        }
    }
    Ok(())
}

/// A Halo CE object's `model_animations`.
pub fn load_object_animations(read: ReadTag<'_>, object: &TagFile) -> Result<TagFile, String> {
    let reference = object_reference(object, "animation graph").ok_or("This object references no model_animations.")?;
    read(&reference, "model_animations", *b"antr").map_err(|error| error.to_string())
}

/// A Halo CE object's animations as the preview lists them, from the
/// `model_animations` it names.
pub fn list_ce_animations(read: ReadTag<'_>, object: &TagFile) -> Result<Vec<PreviewAnimationEntry>, String> {
    let antr = load_object_animations(read, object)?;
    Ok(crate::animations::animation_data_halo1::ce_animation_entries(&antr))
}

/// One of a Halo CE object's animations: its graph and gbxmodel, decoded by
/// [`crate::animations::animation_data_halo1::decode_ce_animation`].
pub fn decode_ce_animation(read: ReadTag<'_>, object: &TagFile, animation_index: usize) -> Result<DecodedAnimationPose, String> {
    let antr = load_object_animations(read, object)?;
    let gbxmodel = object_reference(object, "model").and_then(|reference| read(&reference, "gbxmodel", *b"mod2").ok());
    crate::animations::animation_data_halo1::decode_ce_animation(&antr, gbxmodel.as_ref(), animation_index)
}

#[cfg(test)]
mod rest_overlay_tests {
    use super::overlay_frame_at;

    /// Halo 2's ratio-to-frame rule (S `0x68A9A0`): ratio 0 is the first
    /// frame, 1 the last, 0.5 of 21 frames frame 10 (the 0.0001 past it
    /// rounds nothing up), 0.5 of 2 frames halfway between them; out of
    /// range clamps. The control (must disagree): 0.5 of 21 frames is not
    /// frame 0.
    #[test]
    fn overlay_ratios_place_frames_as_the_game() {
        assert_eq!(overlay_frame_at(21, 0.0), (0, 0.0));
        let (frame, blend) = overlay_frame_at(21, 1.0);
        assert_eq!(frame, 20);
        assert!(blend < 0.001);
        let (frame, blend) = overlay_frame_at(21, 0.5);
        assert_eq!(frame, 10);
        assert!(blend < 0.001);
        let (frame, blend) = overlay_frame_at(2, 0.5);
        assert_eq!(frame, 0);
        assert!((blend - 0.50005).abs() < 1e-4);
        assert_eq!(overlay_frame_at(21, -1.0), (0, 0.0));
        assert_eq!(overlay_frame_at(21, 3.0).0, 20);
        let (frame, blend) = overlay_frame_at(1, 0.5);
        assert_eq!(frame, 0, "one frame: always it");
        assert!(blend < 0.001);
        assert_ne!(overlay_frame_at(21, 0.5).0, 0);
    }
}
