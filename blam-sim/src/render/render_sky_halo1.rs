//! Halo CE's animated skies: the sky's `animations` run as overlays on its
//! model's nodes each frame (`render_sky`, MCC `0x831FC0`).
//!
//! The rules, read from MCC (`haloce_mcc_tag_test.exe`):
//!
//! - **Entries.** For entry `k` of the sky's `animations` (36 bytes:
//!   `animation index` short, `period` float) whose index lies inside the
//!   graph's `animations` and whose period is not 0, the game takes the
//!   graph's animation **`k`** (`tag_block_get_element_with_size(antr +
//!   116, k, 180)`: the entry's position, not its index, which the game only
//!   range-checks), and only when that animation's node count (+44) is the
//!   model's (+184).
//! - **Phase.** `phase_k = fmod(dt / period + phase_k, 1)` from 0 at the
//!   level's start: on the scene's clock that is `fract(t / period)`
//!   (`sky_phase`), so a view whose time is held holds one moment.
//! - **Pose** (`sub_7D8C00`): applied only for an `overlay` (+32 = 1; any
//!   other type leaves the orientations alone) at the fractional frame
//!   `frame count × phase`, between frame `⌊f⌋` and the next (frame 0 after
//!   the last): [`PlaybackClock::SkyOverlay`]. Each node's delta, interpolated
//!   by `f − ⌊f⌋`, is laid over the orientations so far (`sub_7BAFB0`
//!   rotation, translation added, scale multiplied). Every entry applies in
//!   turn over the model's default orientations (`sub_7DBC70`).
//! - **Matrices** (`sub_7DBE40`): each node matrix is pre-multiplied by the
//!   sky's placement (scale 1/1024, `0.99902344 × eye`). The bones here are
//!   the model's own skinning rows and the placement stays the sky object's
//!   transform, which is the same product.

use std::sync::{Arc, Mutex, PoisonError};

use blam_tags::animation::AnimationType;
use blam_tags::math::{RealOrientation, RealPoint3d, RealQuaternion};

use crate::animations::animation_playback::PlaybackClock;
use crate::animations::animation_pose::{NodeMap, PosedSkeleton, RootMovement, SkeletonCache, pose_skeleton};
use crate::animations::clip_poses::{ClipPlay, ClipPose, ObjectClips, OverlayPlay};
use crate::animations::model_animations::{AnimationGraphChain, ClipRef};
use crate::models::render_model_markers::RenderModelPreviewNode;

/// The phase of an entry of `period` seconds at scene time `time`
/// (`fmod(dt / period + phase, 1)` accumulated from 0): in `[0, 1)`; 0 for a
/// period of 0 (the game skips such an entry).
fn sky_phase(time: f64, period: f32) -> f32 {
    if period == 0.0 || !period.is_finite() || !time.is_finite() {
        return 0.0;
    }
    let phase = (time / f64::from(period)).rem_euclid(1.0) as f32;
    if phase >= 1.0 { 0.0 } else { phase }
}

/// One entry the game applies.
struct SkyTrack {
    /// Shared with everyone who plays this clip.
    clip: Arc<ClipPose>,
    /// Seconds.
    period: f32,
}

/// The bits of a time and the bones of that time.
type LastBones = Option<(u64, Arc<[[f32; 4]]>)>;

/// A sky's animation: the overlays its entries run over its model's default
/// orientations.
pub struct CeSkyAnimation {
    skeleton: SkeletonCache,
    /// The model's default orientations, as a clip of one frame.
    rest: Arc<ClipPose>,
    /// From the nodes of `rest` to the model's: each to itself.
    rest_nodes: Arc<NodeMap>,
    tracks: Vec<SkyTrack>,
    /// From the graph's nodes to the model's.
    track_nodes: Arc<NodeMap>,
    /// No node is.
    muted: Arc<[bool]>,
    /// The parts, the markers and the flares of a sky all ask for one time a
    /// frame.
    last: Mutex<LastBones>,
}

impl std::fmt::Debug for CeSkyAnimation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CeSkyAnimation").field("tracks", &self.tracks.len()).field("nodes", &self.rest.nodes).finish()
    }
}

/// What reading a sky's animation found.
pub enum SkyAnimationRead {
    /// Entries the game applies.
    Animated(Box<CeSkyAnimation>),
    /// None it applies, and why (the sky draws its default orientations).
    Still(String),
}

impl CeSkyAnimation {
    /// The sky whose model has `nodes`, animated by `graph` (its `animation
    /// graph`) through `entries` (`(animation index, period)`), as
    /// `render_sky` picks them (module doc). Decodes the clips: for a worker.
    pub fn read(clips: &ObjectClips, graph: &Arc<AnimationGraphChain>, entries: &[(i16, f32)], nodes: &[RenderModelPreviewNode]) -> SkyAnimationRead {
        let animations = graph.graphs.first().map_or(0, |own| own.clips.len());
        let mut tracks = Vec::new();
        let mut skipped = Vec::new();
        for (k, &(index, period)) in entries.iter().enumerate() {
            if !usize::try_from(index).is_ok_and(|index| index < animations) || period == 0.0 {
                skipped.push(format!("entry {k} (index {index}, period {period}) is skipped by the game"));
                continue;
            }
            // The game reads the graph's animation at the entry's position.
            let Some(clip) = u16::try_from(k).ok().filter(|_| k < animations).map(|clip| ClipRef { graph: 0, clip }) else {
                skipped.push(format!("entry {k}: the graph has no animation {k}"));
                continue;
            };
            let animation = graph.clip(clip);
            let name = &animation.name;
            if animation.kind != AnimationType::Overlay {
                skipped.push(format!("entry {k}: animation `{name}` is no overlay (`sub_7D8C00` applies only overlays)"));
                continue;
            }
            if animation.frame_count == 0 {
                skipped.push(format!("entry {k}: animation `{name}` has no frames"));
                continue;
            }
            let pose = match clips.load(graph, clip) {
                Ok(pose) => pose,
                Err(why) => {
                    skipped.push(format!("entry {k}: animation `{name}`: {why}"));
                    continue;
                }
            };
            if usize::from(pose.nodes) != nodes.len() {
                skipped.push(format!("entry {k}: animation `{name}` animates {} nodes, the model has {}", pose.nodes, nodes.len()));
                continue;
            }
            tracks.push(SkyTrack { clip: pose, period });
        }
        if tracks.is_empty() {
            return SkyAnimationRead::Still(if skipped.is_empty() { "no animations".to_owned() } else { skipped.join("; ") });
        }
        SkyAnimationRead::Animated(Box::new(Self::over(nodes, tracks, graph.node_map(0, nodes))))
    }

    /// `tracks` over the default orientations of `nodes`.
    fn over(nodes: &[RenderModelPreviewNode], tracks: Vec<SkyTrack>, track_nodes: Arc<NodeMap>) -> Self {
        let rest = ClipPose {
            frames: 1,
            nodes: nodes.len() as u16,
            loop_frame: 0,
            transforms: nodes.iter().map(default_orientation).collect(),
            movement: RootMovement::default(),
            solvers: Vec::new(),
            offsets: None,
            facial: None,
        };
        Self {
            skeleton: SkeletonCache::of(nodes),
            rest: Arc::new(rest),
            rest_nodes: Arc::new(NodeMap { to: None, z_scale: 1.0, root_only: false }),
            tracks,
            track_nodes,
            muted: vec![false; nodes.len()].into(),
            last: Mutex::new(None),
        }
    }

    /// The entries applied.
    pub fn tracks(&self) -> usize {
        self.tracks.len()
    }

    /// Every entry at its own phase over the default orientations.
    fn play_at(&self, time: f64) -> ClipPlay {
        let overlays = self
            .tracks
            .iter()
            .map(|track| OverlayPlay {
                clip: Arc::clone(&track.clip),
                nodes: Arc::clone(&self.track_nodes),
                clock: PlaybackClock::SkyOverlay { phase: sky_phase(time, track.period) },
                weight: 1.0,
                screen: None,
            })
            .collect();
        ClipPlay {
            clip: Arc::clone(&self.rest),
            nodes: Arc::clone(&self.rest_nodes),
            clock: PlaybackClock::Once,
            // The phases hold the time.
            time: 0.0,
            overlays,
            muted: Arc::clone(&self.muted),
            root_movement: false,
            weapon_ik: Vec::new(),
            hand_pose: None,
        }
    }

    /// The model's skinning rows at scene time `time`, three a node in the
    /// model's order; an unanimated node lands on its bind pose. Posed once for
    /// all who ask for the same time in a row.
    pub fn bones_at(&self, time: f64) -> Arc<[[f32; 4]]> {
        let mut last = self.last.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((at, bones)) = last.as_ref()
            && *at == time.to_bits()
        {
            return Arc::clone(bones);
        }
        let mut posed = PosedSkeleton::default();
        pose_skeleton(&self.skeleton, &self.play_at(time), &mut posed);
        let bones: Arc<[[f32; 4]]> = posed.rows.into();
        *last = Some((time.to_bits(), Arc::clone(&bones)));
        bones
    }
}

/// A model node's default orientation, relative to its parent. A rotation that
/// is not finite stands as identity.
fn default_orientation(node: &RenderModelPreviewNode) -> RealOrientation {
    let [i, j, k, w] = node.bind_rotation;
    let [x, y, z] = node.bind_translation;
    let turn = RealQuaternion { i, j, k, w }.normalized();
    let finite = [turn.i, turn.j, turn.k, turn.w].iter().all(|v| v.is_finite());
    RealOrientation { rotation: if finite { turn } else { RealQuaternion::IDENTITY }, translation: RealPoint3d { x, y, z }, scale: 1.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An overlay of ten frames for one node that lifts it by the number of
    /// the frame.
    fn lift() -> Arc<ClipPose> {
        Arc::new(ClipPose {
            frames: 10,
            nodes: 1,
            loop_frame: 0,
            transforms: (0..10).map(|frame| RealOrientation { translation: RealPoint3d { x: 0.0, y: 0.0, z: frame as f32 }, ..RealOrientation::IDENTITY }).collect(),
            movement: RootMovement::default(),
            solvers: Vec::new(),
            offsets: None,
            facial: None,
        })
    }

    fn sky(periods: &[f32]) -> CeSkyAnimation {
        let node = RenderModelPreviewNode {
            name: "frame".to_owned(),
            parent: -1,
            bind_rotation: [0.0, 0.0, 0.0, 1.0],
            bind_translation: [0.0; 3],
            inverse_bind: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        };
        let tracks = periods.iter().map(|&period| SkyTrack { clip: lift(), period }).collect();
        CeSkyAnimation::over(&[node], tracks, Arc::new(NodeMap { to: None, z_scale: 1.0, root_only: false }))
    }

    /// How high the sky's node stands at `time`.
    fn height(sky: &CeSkyAnimation, time: f64) -> f32 {
        sky.bones_at(time)[2][3]
    }

    /// The phase runs from 0 over each period and wraps; a period of 0 holds 0.
    #[test]
    fn the_phase_wraps_each_period() {
        assert_eq!(sky_phase(0.0, 200.0), 0.0);
        assert!((sky_phase(50.0, 200.0) - 0.25).abs() < 1e-6);
        assert!((sky_phase(250.0, 200.0) - 0.25).abs() < 1e-6, "one period on is the same moment");
        assert_eq!(sky_phase(10.0, 0.0), 0.0);
        assert!((sky_phase(-50.0, 200.0) - 0.75).abs() < 1e-6);
    }

    /// The frame is `frame count × phase`, between its floor and the next, and
    /// after the last frame comes frame 0.
    #[test]
    fn an_overlay_runs_between_two_frames() {
        let sky = sky(&[10.0]);
        assert_eq!(height(&sky, 0.0), 0.0);
        assert!((height(&sky, 2.5) - 2.5).abs() < 1e-4);
        assert!((height(&sky, 12.5) - 2.5).abs() < 1e-4, "one period on is the same pose");
        assert!((height(&sky, 9.5) - 4.5).abs() < 1e-3, "half way from frame 9 to frame 0");
    }

    /// Each entry runs at its own phase and is laid over the ones before it.
    #[test]
    fn every_entry_is_laid_over_the_ones_before() {
        assert!((height(&sky(&[10.0, 20.0]), 2.5) - 3.75).abs() < 1e-4);
    }

    #[test]
    fn one_time_is_posed_once() {
        let sky = sky(&[10.0]);
        let bones = sky.bones_at(2.5);
        assert!(Arc::ptr_eq(&bones, &sky.bones_at(2.5)));
        assert!(!Arc::ptr_eq(&bones, &sky.bones_at(3.0)));
    }

    /// With the Halo CE kit: its one animated sky (`sky\sky_x10\space_x10`)
    /// reads as an overlay on its model's nodes, and its bones move between
    /// two moments a quarter period apart and come back one whole period on.
    /// The control: a period of 0 is skipped and the sky stands still.
    /// (Ported from Baboon `next/games/halo_ce/sky_animation.rs`, whose GPU
    /// draw stays with the host.)
    #[test]
    fn the_x10_sky_moves_over_its_period() {
        use blam_tags::game::GameId;
        use blam_tags_definitions::runtime::TagReference;

        use crate::animations::model_animations::AnimationGraphChain;
        use crate::models::render_models::render_model_geometry;
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::HaloCe) else { return };
        let tags = kit.tags();
        let sky = tags.tag((b"sky ", "sky\\sky_x10\\space_x10")).unwrap_or_else(|error| panic!("the x10 sky: {error}"));
        let root = sky.root();
        let reference = |name: &str| {
            let tag = root.reference(name).unwrap_or_else(|| panic!("the sky's {name}"));
            TagReference { group: Some(tag.group), path: tag.name.to_owned() }
        };
        let entries: Vec<(i16, f32)> = root.elements("animations").iter().map(|a| (a.int_or("animation index", -1) as i16, a.real("period"))).collect();
        // The sky keeps the group of the older `model`; the kit ships every
        // model as a `gbxmodel`, which is what the sky object draws
        // (`object_placement::sky_model`).
        let model = TagReference { group: Some(u32::from_be_bytes(*b"mod2")), ..reference("model") };
        let model = render_model_geometry(&model, None, &tags).unwrap_or_else(|error| panic!("the x10 sky model: {error}"));
        let graph = tags.runtime::<AnimationGraphChain>(&reference("animation_graph"), &()).unwrap_or_else(|error| panic!("the x10 sky graph: {error}"));
        let clips = crate::animations::clip_poses::ObjectClips::new(&tags);
        let animation = match CeSkyAnimation::read(&clips, &graph, &entries, &model.nodes) {
            SkyAnimationRead::Animated(animation) => animation,
            SkyAnimationRead::Still(why) => panic!("the x10 sky applies nothing: {why}"),
        };
        let period = f64::from(entries.iter().map(|(_, period)| *period).find(|period| *period > 0.0).expect("a period"));
        let (a, b, again) = (animation.bones_at(0.0), animation.bones_at(period / 4.0), animation.bones_at(period * 1.25));
        let largest = |x: &[[f32; 4]], y: &[[f32; 4]]| x.iter().zip(y).flat_map(|(p, q)| p.iter().zip(q).map(|(u, v)| (u - v).abs())).fold(0.0f32, f32::max);
        eprintln!("x10 sky: entries {entries:?}, {} nodes, {} tracks", model.nodes.len(), animation.tracks());
        assert_eq!(a.len(), model.nodes.len() * 3);
        assert!(largest(&a, &b) > 1e-3, "a quarter period on, the sky has turned");
        assert!(largest(&b, &again) < 1e-4, "one period on is the same moment");
        let stopped: Vec<(i16, f32)> = entries.iter().map(|(index, _)| (*index, 0.0)).collect();
        assert!(matches!(CeSkyAnimation::read(&clips, &graph, &stopped, &model.nodes), SkyAnimationRead::Still(_)), "the control: a period of 0 applies nothing");
    }
}
