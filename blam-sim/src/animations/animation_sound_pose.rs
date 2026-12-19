//! Pose Halo 2 animation sound markers on a unit playing a scripted clip.

use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::math::matrix_math::{Matrix4, axis_of, compose, frame, place_of};
use blam_tags::paths::tag_ref_path;
use blam_tags::{Animation, RenderModel};
use blam_tags_definitions::runtime::TagReference;

use crate::animations::animation_pose::{DecodedAnimationPose, blend_transforms};
use crate::animations::model_animations::{decode_graph_animation, inherited_animation_order, read_graph_chain};
use crate::game::game_time::AUTHORED_TICK_RATE;
use crate::models::render_model_markers::{RenderModelPreviewMarker, RenderModelPreviewNode, skin_rows};
use crate::objects::object_definitions::{halo3_object_definition, tag_ref};
use crate::objects::object_marker_table::{MarkerFrames, eligible_model_markers};
use crate::objects::object_rest_pose_halo2::posed_markers;
use crate::sound::game_sound::AnimationClip;
use crate::tag_files::tag_fields::object_struct;
use crate::tag_files::{BackendTags, normalize_tag_path};

/// A decoded Halo 2 clip and the markers of one object variant. The pose
/// plays in place; root movement is sampled separately for sound speed.
#[derive(Debug)]
pub struct AnimationSoundPose {
    clip: DecodedAnimationPose,
    nodes: Vec<RenderModelPreviewNode>,
    clip_nodes: Vec<Option<usize>>,
    markers: Vec<RenderModelPreviewMarker>,
}

impl AnimationSoundPose {
    /// Decode the exact graph, local animation index and name selected for
    /// audition, then bind its skeleton to the render model by node name.
    pub fn load(tags: &BackendTags, definition: &TagReference, variant: &str, clip: &AnimationClip) -> Result<Self, String> {
        if tags.game() != GameId::Halo2 {
            return Err("Animation sound poses are only supported for Halo 2.".to_owned());
        }
        let object_tag = tags.read_reference_shared(definition).map_err(|error| error.to_string())?;
        let model_ref = object_struct(&object_tag)
            .and_then(|object| tag_ref(&object, "model"))
            .ok_or_else(|| format!("{}: no model reference", definition.path))?;
        let model_tag = tags.read_reference_shared(&model_ref).map_err(|error| error.to_string())?;
        let graph_path = tag_ref_path(&model_tag.root(), "animation")
            .ok_or_else(|| format!("{}: no animation graph reference", model_ref.path))?;

        let chain = read_graph_chain(&graph_path, |path| {
            tags.read_tag_shared("model_animation_graph", path).map_err(|error| error.to_string())
        })?;
        let chain: Vec<_> = chain.iter().map(|tag| tag.as_ref()).collect();
        let animations = chain.iter()
            .map(|&tag| Animation::new(tag))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())?;
        // The first tag was named by the model; every later one was named
        // by the preceding graph. A graph-local index is not a list index.
        let clip_graph = normalize_tag_path(&clip.graph);
        let graph_index = std::iter::once(graph_path.as_str())
            .chain(animations.iter().filter_map(Animation::parent))
            .take(animations.len())
            .position(|path| normalize_tag_path(path) == clip_graph);
        let selection = inherited_animation_order(&animations)
            .into_iter()
            .find(|&(graph, index)| {
                Some(graph) == graph_index
                    && index == usize::from(clip.animation)
                    && animations[graph].get(index).is_some_and(|group| {
                        group.index == index && group.name.as_deref() == Some(clip.name.as_str())
                    })
            })
            .ok_or_else(|| format!("{}: {} [{}] is not an eligible clip of {graph_path}", clip.graph, clip.name, clip.animation))?;

        let mut notes = Vec::new();
        let (object, model) = halo3_object_definition(tags, definition, &mut notes)
            .and_then(|(object, model)| Some((object, model?)))
            .ok_or_else(|| format!("{}: no render model ({})", definition.path, notes.join("; ")))?;
        let render_tag = tags.read_tag_shared("render_model", &model.render_model).map_err(|error| error.to_string())?;
        let decoded = decode_graph_animation(&chain, &animations, selection, Some(render_tag.as_ref()), &[])
            .map_err(|error| format!("{}: {}: {error}", clip.graph, clip.name))?;
        if decoded.frames.is_empty() {
            return Err(format!("{}: {} has no pose frames", clip.graph, clip.name));
        }
        let render = RenderModel::from_tag(&render_tag).map_err(|error| format!("{}: {error}", model.render_model))?;
        let marker_nodes: Vec<_> = render.marker_groups
            .iter()
            .flat_map(|group| group.markers.iter().map(|marker| marker.node_index))
            .collect();
        // The object model keeps the same flattened order as the render
        // model, with each marker already transformed to its bind pose.
        if marker_nodes.len() != model.markers.len() {
            return Err(format!("{}: render model markers changed while loading", model.render_model));
        }
        let markers = eligible_model_markers(&object, &model, variant)
            .map(|(index, marker)| {
                let [fx, fy, fz, lx, ly, lz, ux, uy, uz, x, y, z] = marker.frame;
                RenderModelPreviewMarker {
                    name: marker.group.clone(),
                    node_index: marker_nodes[index],
                    position: [x, y, z],
                    axes: [[fx, fy, fz], [lx, ly, lz], [ux, uy, uz]],
                    scale: 1.0,
                    only_under: None,
                }
            })
            .collect();
        let clip_nodes = model.nodes
            .iter()
            .map(|node| decoded.skeleton_names.iter().position(|name| name == &node.name))
            .collect();
        Ok(Self { clip: decoded, nodes: model.nodes, clip_nodes, markers })
    }

    /// Sample the current wrapped fractional frame, holding the last frame
    /// until the caller wraps. Returns world-space marker frames and node
    /// zero (the fallback for a nonempty marker name the model lacks).
    pub fn sample(&self, position: f32, world: &[f32; 12]) -> (MarkerFrames, Option<[f32; 12]>) {
        let last = self.clip.frames.len() - 1;
        let position = if position.is_nan() { 0.0 } else { position.clamp(0.0, last as f32) };
        let first = position.floor() as usize;
        let next = (first + 1).min(last);
        let blend = position.fract();
        let local = |index: usize, node: &RenderModelPreviewNode| {
            let animated = self.clip_nodes[index];
            let at = |frame: usize| animated.and_then(|index| self.clip.frames[frame].get(index));
            blend_transforms(at(first), at(next), blend, node)
        };
        // Node zero has no preceding parent, so its local transform is
        // already in model space.
        let node_zero = self.nodes.first().map(|node| {
            let (rotation, translation, scale) = local(0, node);
            let matrix = Matrix4::from_loc_rot_scale(RealPoint3d { x: translation.i, y: translation.j, z: translation.k }, rotation, scale);
            compose(world, &frame([axis_of(&matrix, 0), axis_of(&matrix, 1), axis_of(&matrix, 2)], place_of(&matrix), 1.0))
        });
        let rows = skin_rows(&self.nodes, local);
        let markers = posed_markers(&self.markers, Some(&rows))
            .into_iter()
            .zip(&self.markers)
            .map(|(posed, bind)| {
                // A marker without a node is already object-local.
                let marker = if bind.node_index < 0 { bind } else { &posed };
                let placed = compose(world, &frame(marker.axes, marker.position, marker.scale));
                (posed.name, placed)
            })
            .collect();
        (markers, node_zero)
    }

    /// Horizontal speed over the forward, unwrapped playback interval, in
    /// world units per authored second. `None` without root movement data
    /// or when the interval did not advance.
    pub fn speed(&self, from: f32, to: f32, frame_count: f32, loop_frame: f32) -> Option<f32> {
        self.clip.movement.horizontal_speed(from, to, frame_count, loop_frame, AUTHORED_TICK_RATE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animations::animation_pose::{PreviewNodeTransform, RootMovement, RootMovementFrame};
    use crate::sound::game_sound::read_animation_sounds;
    use crate::tag_files::test_kits::{definitions_root, kit_root};

    #[test]
    #[ignore = "reads the Halo 2 editing kit (BLAM_TEST_H2EK)"]
    fn kit_halo2_elite_cued_melee_moves_the_hand_marker() {
        let Some(root) = kit_root(GameId::Halo2) else { return };
        let tags = BackendTags::kit_folder(GameId::Halo2, root, definitions_root());
        let elite = "objects\\characters\\elite\\elite";
        let definition = TagReference { group: Some(u32::from_be_bytes(*b"bipd")), path: elite.to_owned() };
        let sounds = read_animation_sounds(&tags, elite);
        let clip = sounds.cued_clips().find(|clip| clip.name == "combat:sword:melee:var0").expect("elite sword melee has cues");
        let cues = [(1, "sound\\characters\\elite\\shortmove"), (9, "sound\\characters\\elite\\rifle_melee")];
        for (position, sound) in cues {
            assert!(sounds.of(&clip.graph, clip.animation).any(|cue| cue.frame == position && cue.sound == sound), "{sound} at frame {position}");
        }
        let pose = AnimationSoundPose::load(&tags, &definition, "", clip).expect("elite sword melee pose");
        let world = frame([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [10.0, 20.0, 30.0], 1.0);
        let frames = cues.map(|(position, _)| position);
        let hand = frames.map(|position| {
            let (markers, node_zero) = pose.sample(f32::from(position), &world);
            let (_, hand) = markers.into_iter().find(|(name, _)| name == "right_hand_elite").expect("elite right hand marker");
            assert!(hand.iter().all(|value| value.is_finite()), "frame {position}: {hand:?}");
            assert!(node_zero.expect("elite node zero").iter().all(|value| value.is_finite()), "frame {position}");
            hand
        });
        eprintln!("{}: right_hand_elite at frames {frames:?}: {:?}", clip.name, hand.map(|frame| [frame[9], frame[10], frame[11]]));
        assert!(hand[0][9..].iter().zip(&hand[1][9..]).any(|(a, b)| (a - b).abs() > 1e-4), "{hand:?}");
    }

    #[test]
    fn stationary_root_samples_a_moving_marker_and_supplies_the_missing_marker_fallback() {
        let rotation = [0.0, 0.0, 0.0, 1.0];
        let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let inverse_bind = [[1.0, 0.0, 0.0, -1.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let node = |name: &str, parent, x| RenderModelPreviewNode {
            name: name.to_owned(),
            parent,
            bind_rotation: rotation,
            bind_translation: [x, 0.0, 0.0],
            inverse_bind,
        };
        let at = |x| PreviewNodeTransform { rotation, translation: [x, 0.0, 0.0], scale: 1.0 };
        let marker = |name: &str, node_index, x| RenderModelPreviewMarker {
            name: name.to_owned(),
            node_index,
            position: [x, 0.0, 0.0],
            axes,
            scale: 1.0,
            only_under: None,
        };
        let pose = AnimationSoundPose {
            // Graph and render-model order differ. Node zero holds an
            // animated offset from the bind pose without moving over time.
            clip: DecodedAnimationPose {
                skeleton_names: vec!["hand".into(), "root".into()],
                frames: vec![vec![at(0.0), at(2.0)], vec![at(4.0), at(2.0)]],
                loop_frame: 0,
                solvers: Vec::new(),
                movement: RootMovement { frames: vec![RootMovementFrame::default(); 2] },
            },
            nodes: vec![node("root", -1, 1.0), node("hand", 0, 0.0)],
            clip_nodes: vec![Some(1), Some(0)],
            markers: vec![marker("hand", 1, 2.0), marker("object", -1, 3.0)],
        };
        let world_axes = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let world = frame(world_axes, [10.0, 20.0, 30.0], 2.0);
        let placed_at = |y| frame(world_axes, [10.0, y, 30.0], 2.0);
        for (position, hand_y) in [(0.0, 26.0), (0.5, 30.0), (1.0, 34.0), (1.75, 34.0)] {
            let (markers, fallback) = pose.sample(position, &world);
            assert_eq!(markers, vec![("hand".to_owned(), placed_at(hand_y)), ("object".to_owned(), placed_at(26.0))]);
            assert!(!markers.iter().any(|(name, _)| name == "missing"));
            assert_eq!(fallback, Some(placed_at(24.0)));
            assert_ne!(fallback, Some(world), "a named miss uses posed node zero, not object origin");
        }
        assert_eq!(pose.speed(1.5, 2.5, 2.0, 0.0), Some(0.0), "stationary through a wrap");
        assert_eq!(pose.speed(0.5, 0.5, 2.0, 0.0), None, "no playback interval");
    }
}
