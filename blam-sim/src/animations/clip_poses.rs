//! Clips decoded on workers, retained by version and sampled on the drawing thread.

use std::collections::HashMap;
use std::mem::{size_of, size_of_val};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, Weak};

use blam_tags::animation::{AnimationClip, AnimationType, ModelAnimationGraph, ObjectSpaceOffsets, Skeleton};
use blam_tags::game::GameId;
use blam_tags::math::{RealOrientation, RealPoint3d, RealQuaternion};
use blam_tags::{OverlayDelta, TagBytes, TagLoadError};

use super::animation_data_halo1;
use super::animation_ik::solve::{PoseSolver, read_pose_solvers};
use super::animation_ik::weapon::WeaponIk;
use super::animation_pose::{NodeMap, RootMovement, finite_transform};
use super::model_animations::{AnimationGraphChain, ClipRef};
use super::skeleton_pose::LocalPose;
use crate::objects::object_definitions::{ObjectDefinition, ObjectModel, object_struct};
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::{TagAddress, TagKit, Tags};

pub use super::animation_playback::PlaybackClock;

const CLIP_BUDGET: usize = 64 * 1024 * 1024;
const MODEL_GROUP: u32 = u32::from_be_bytes(*b"hlmt");

#[derive(Clone)]
pub struct ObjectClips {
    tags: Tags,
}

impl std::fmt::Debug for ObjectClips {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ObjectClips").finish_non_exhaustive()
    }
}

impl ObjectClips {
    pub fn new(tags: &Tags) -> Self {
        Self { tags: tags.clone() }
    }

    pub fn chain(&self, object: &ObjectDefinition) -> Option<Arc<AnimationGraphChain>> {
        let result = if object.tag.group == Some(MODEL_GROUP) {
            self.tags.runtime::<ModelGraph>(&object.tag, &()).map(|form| Arc::clone(&form.0))
        } else {
            self.tags.runtime::<ObjectGraph>(&object.tag, &()).map(|form| Arc::clone(&form.0))
        };
        self.tags.noted(result)
    }

    /// The exact chain is a versioned form. An old and an edited graph may
    /// both be open, and cannot share a cache entry by path alone.
    pub fn get(&self, chain: &Arc<AnimationGraphChain>, clip: ClipRef) -> Option<Arc<ClipPose>> {
        cache().get(CacheKey::of(chain, clip))
    }

    pub fn load(&self, chain: &Arc<AnimationGraphChain>, clip: ClipRef) -> Result<Arc<ClipPose>, String> {
        if self.tags.is_cancelled() { return Err(TagLoadError::Cancelled.to_string()); }
        let key = CacheKey::of(chain, clip);
        let flight = {
            let mut cache = cache();
            if let Some(pose) = cache.get(key) {
                return Ok(pose);
            }
            Arc::clone(cache.loading.entry(key).or_default())
        };
        // Nobody holds the cache lock while opening bytes or composing frames.
        let result = flight.get_or_init(|| build(self.tags.kit(), chain, clip).map(Arc::new)).clone();
        let mut cache = cache();
        if cache.loading.get(&key).is_some_and(|active| Arc::ptr_eq(active, &flight)) {
            cache.loading.remove(&key);
            if let Ok(pose) = &result {
                cache.save(key, Arc::downgrade(chain), Arc::clone(pose));
            }
        }
        result
    }
}

/// The model-independent graph form and retained model defaults are both
/// versioned dependencies. Two objects using the same model share its binding.
struct ModelGraph(Arc<AnimationGraphChain>);

impl RuntimeTag for ModelGraph {
    type Params = ();
    const LAYER: u8 = layer::MODEL + 1;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        let own = cx.own()?;
        let root = own.root();
        let reference = root.reference("animation").ok_or(TagLoadError::NoReference)?;
        bind(cx, reference, root.reference("render model")).map(Self)
    }

    fn heap_bytes(&self) -> usize {
        size_of::<AnimationGraphChain>()
    }

    fn same(&self, old: &Self) -> bool {
        self.0.same_binding(&old.0)
    }
}

struct ObjectGraph(Arc<AnimationGraphChain>);

impl RuntimeTag for ObjectGraph {
    type Params = ();
    const LAYER: u8 = layer::MODEL + 2;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        let own = cx.own()?;
        let object = object_struct(own.root(), 0).ok_or(TagLoadError::NoReference)?;
        if cx.game() == Some(GameId::HaloCe) {
            let graph = object.reference("animation graph").ok_or(TagLoadError::NoReference)?;
            return bind(cx, graph, object.reference("model")).map(Self);
        }
        let model = object.reference("model").ok_or(TagLoadError::NoReference)?;
        cx.runtime::<ModelGraph>(model, &()).map(|form| Self(Arc::clone(&form.0)))
    }

    fn heap_bytes(&self) -> usize {
        0
    }

    fn same(&self, old: &Self) -> bool {
        self.0.same_binding(&old.0)
    }
}

fn bind<'a>(
    cx: &BuildContext<'_>,
    graph: impl Into<TagAddress<'a>>,
    render: Option<blam_tags::TagReferenceAt<'a>>,
) -> Result<Arc<AnimationGraphChain>, TagLoadError> {
    let chain = cx.runtime::<AnimationGraphChain>(graph, &())?;
    let Some(render) = render else { return Ok(chain) };
    let Some(model) = cx.noted(cx.runtime::<ObjectModel>(render, &())) else { return Ok(chain) };
    let mut bound = (*chain).clone();
    bound.bind_model(Arc::clone(&model.nodes));
    if bound.game() == GameId::HaloCe {
        let tag = cx.skim(render)?;
        bound.ce_model_checksum = tag.root().read_int_any("node list checksum").and_then(|sum| i32::try_from(sum).ok());
    }
    Ok(Arc::new(bound))
}

#[derive(Debug)]
pub struct ClipPose {
    pub frames: u16,
    pub nodes: u16,
    pub loop_frame: u16,
    pub transforms: Box<[RealOrientation]>,
    pub movement: RootMovement,
    pub solvers: Vec<Arc<dyn PoseSolver>>,
    pub offsets: Option<ObjectSpaceOffsets>,
}

#[derive(Debug, Clone)]
pub struct ClipPlay {
    pub clip: Arc<ClipPose>,
    pub nodes: Arc<NodeMap>,
    pub clock: PlaybackClock,
    pub time: f64,
    pub overlays: Vec<OverlayPlay>,
    pub muted: Arc<[bool]>,
    pub root_movement: bool,
    pub weapon_ik: Vec<WeaponIk>,
    pub hand_pose: Option<Arc<LocalPose>>,
}

#[derive(Debug, Clone)]
pub struct OverlayPlay {
    pub clip: Arc<ClipPose>,
    pub nodes: Arc<NodeMap>,
    pub clock: PlaybackClock,
    pub weight: f32,
    pub screen: Option<[f32; 2]>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CacheKey {
    chain: usize,
    clip: ClipRef,
}

impl CacheKey {
    fn of(chain: &Arc<AnimationGraphChain>, clip: ClipRef) -> Self {
        Self { chain: Arc::as_ptr(chain) as usize, clip }
    }
}

struct Cached {
    // A weak reference reserves this allocation's identity while it is a key.
    chain: Weak<AnimationGraphChain>,
    pose: Arc<ClipPose>,
    bytes: usize,
    used: u64,
}

type DecodeResult = Result<Arc<ClipPose>, String>;
type Flight = Arc<OnceLock<DecodeResult>>;

#[derive(Default)]
struct Cache {
    kept: HashMap<CacheKey, Cached>,
    loading: HashMap<CacheKey, Flight>,
    bytes: usize,
    clock: u64,
}

fn cache() -> MutexGuard<'static, Cache> {
    static CACHE: LazyLock<Mutex<Cache>> = LazyLock::new(Mutex::default);
    CACHE.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl Cache {
    fn get(&mut self, key: CacheKey) -> Option<Arc<ClipPose>> {
        let kept = self.kept.get_mut(&key)?;
        self.clock += 1;
        kept.used = self.clock;
        Some(Arc::clone(&kept.pose))
    }

    fn save(&mut self, key: CacheKey, chain: Weak<AnimationGraphChain>, pose: Arc<ClipPose>) {
        let bytes = size_of::<Cached>() + size_of::<ClipPose>() + size_of_val(pose.transforms.as_ref())
            + size_of_val(pose.movement.frames.as_slice())
            + size_of_val(pose.solvers.as_slice())
            + pose.solvers.iter().map(|solver| size_of_val(solver.as_ref())).sum::<usize>()
            + pose.offsets.as_ref().map_or(0, |offsets| size_of_val(offsets.nodes.as_ref()) + size_of_val(offsets.frames.as_ref()));
        let layer = if pose.solvers.iter().any(|solver| solver.layer().is_some()) {
            // A replacement or overlay keeps per-component values as well.
            // A base layer has no such table.
            chain.upgrade().and_then(|chain| chain.get(key.clip).map(|entry| entry.kind))
                .filter(|kind| *kind != AnimationType::Base)
                .map_or(0, |_| pose.transforms.len() * size_of::<OverlayDelta>())
        } else {
            0
        };
        let bytes = bytes + layer;
        if bytes > CLIP_BUDGET { return; }
        let retained_bytes = &mut self.bytes;
        self.kept.retain(|_, entry| {
            let live = entry.chain.strong_count() != 0;
            if !live { *retained_bytes -= entry.bytes; }
            live
        });
        while self.bytes + bytes > CLIP_BUDGET {
            let Some((&oldest, _)) = self.kept.iter().min_by_key(|(_, entry)| entry.used) else { break };
            if let Some(old) = self.kept.remove(&oldest) { self.bytes -= old.bytes; }
        }
        self.clock += 1;
        self.bytes += bytes;
        self.kept.insert(key, Cached { chain, pose, bytes, used: self.clock });
    }
}

fn read(kit: &TagKit, chain: &AnimationGraphChain, clip: ClipRef) -> Result<(AnimationClip, Option<TagBytes>), String> {
    let entry = chain.get(clip).ok_or("The animation is no longer in the graph.")?;
    let bytes = entry.data.at.as_ref().map(|at| {
        let range = entry.data.range.start as usize..entry.data.range.end as usize;
        kit.read_data(&at.part(range))
    }).transpose().map_err(|error| error.to_string())?;
    let graph = &chain.graphs[usize::from(clip.graph)];
    let mut decoded = graph.decode(usize::from(clip.clip), bytes.as_deref().unwrap_or_default())
        .map_err(|error| format!("{}: {error}", entry.name))?;
    if chain.game() == GameId::HaloCe { animation_data_halo1::invert_clip(&mut decoded); }
    let factor = chain.translation_scale(clip);
    if factor != 1.0 {
        scale_translations(&mut decoded, if entry.world_relative { 4 } else { graph.nodes.len() }, factor);
    }
    Ok((decoded, bytes))
}

fn scale_translations(clip: &mut AnimationClip, nodes: usize, factor: f32) {
    let statics = clip.node_flags.as_ref().map_or(nodes, |flags| flags.static_translation.popcount_below(nodes));
    let animated = clip.node_flags.as_ref().map_or(0, |flags| flags.animated_translation.popcount_below(nodes));
    let scale = |point: &mut RealPoint3d| {
        point.x *= factor;
        point.y *= factor;
        point.z *= factor;
    };
    clip.static_tracks.translations.iter_mut().take(statics).flatten().for_each(scale);
    if let Some(tracks) = &mut clip.animated_tracks {
        tracks.translations.iter_mut().take(animated).flatten().for_each(scale);
    }
    if let Some(offsets) = &mut clip.object_space_offsets {
        for (&node, frames) in offsets.nodes.iter().zip(offsets.frames.chunks_mut(usize::from(clip.frame_count.max(1)))) {
            if usize::from(node) < nodes {
                for frame in frames { scale(&mut frame.translation); }
            }
        }
    }
}

fn build(kit: &TagKit, chain: &AnimationGraphChain, clip: ClipRef) -> Result<ClipPose, String> {
    let entry = chain.get(clip).ok_or("The animation is no longer in the graph.")?;
    let owner = usize::from(clip.graph);
    let graph = &chain.graphs[owner];
    let skeleton = skeleton(chain, graph, clip)?;
    if skeleton.is_empty() { return Err(format!("{}: the graph has no skeleton", entry.name)); }
    let (mut decoded, bytes) = read(kit, chain, clip)?;
    let defaults = defaults(chain, graph, &skeleton);
    let ce = chain.game() == GameId::HaloCe;
    let pose = match entry.kind {
        AnimationType::Base => decoded.pose(&skeleton, Some(&defaults)),
        AnimationType::Overlay | AnimationType::Replacement => {
            let beneath = chain.base_for(clip).filter(|&base| {
                ce || chain.get(base).is_some_and(|entry| entry.data.at.is_some())
            }).map(|base| {
                let graph = &chain.graphs[usize::from(base.graph)];
                let shape = self::skeleton(chain, graph, base)?;
                let (decoded, _) = read(kit, chain, base)?;
                let rest = self::defaults(chain, graph, &shape);
                Ok::<_, String>((shape, decoded, rest))
            }).transpose()?;
            let retarget = |frame: &[RealOrientation], shape: &Skeleton| {
                skeleton.nodes.iter().zip(&defaults).map(|(node, rest)| {
                    shape.nodes.iter().position(|other| other.name == node.name)
                        .and_then(|at| frame.get(at)).copied().unwrap_or(*rest)
                }).collect::<Vec<_>>()
            };
            if ce && let Some((shape, base, rest)) = &beneath {
                let frames = (0..usize::from(decoded.frame_count.max(1))).map(|frame| {
                    let base = base.pose_frame(shape, Some(rest), frame % usize::from(base.frame_count.max(1)));
                    let base = retarget(&base, shape);
                    if entry.kind == AnimationType::Overlay {
                        decoded.runtime_overlay_frame(&skeleton, &base, frame)
                    } else {
                        decoded.replacement_frame(&skeleton, &base, frame)
                    }
                }).collect();
                blam_tags::Pose { frames }
            } else {
                let base = beneath.map_or(defaults.clone(), |(shape, base, rest)| {
                    retarget(&base.pose_frame(&shape, Some(&rest), 0), &shape)
                });
                if entry.kind == AnimationType::Overlay {
                    decoded.runtime_overlay_pose(&skeleton, &base)
                } else {
                    decoded.retargeted_replacement_pose(&skeleton, &base, &base, &entry.object_space_parents)
                }
            }
        }
    };
    let frames = u16::try_from(pose.frames.len()).map_err(|_| "Too many animation frames.")?;
    let nodes = u16::try_from(skeleton.len()).map_err(|_| "Too many animation nodes.")?;
    let movement = if entry.kind == AnimationType::Base { RootMovement::from_movement(&decoded.movement) } else { RootMovement::default() };
    let solvers = read_pose_solvers(&chain.graphs[owner..], usize::from(clip.clip), &decoded, bytes.as_deref().unwrap_or_default());
    let offsets = if entry.kind == AnimationType::Overlay && matches!(chain.game(), GameId::Halo4 | GameId::Halo2Amp) {
        decoded.object_space_offsets.take().map(|mut offsets| {
            for transform in &mut offsets.frames { *transform = finite_transform(*transform); }
            offsets
        })
    } else {
        None
    };
    Ok(ClipPose {
        frames,
        nodes,
        loop_frame: entry.loop_frame.min(frames.saturating_sub(1)),
        transforms: pose.frames.into_iter().flatten().map(finite_transform).collect(),
        movement,
        solvers,
        offsets,
    })
}

fn skeleton(chain: &AnimationGraphChain, graph: &ModelAnimationGraph, clip: ClipRef) -> Result<Skeleton, String> {
    if chain.game() == GameId::HaloCe {
        animation_data_halo1::skeleton(chain, graph, clip)
    } else {
        Ok(graph.nodes.clone())
    }
}

fn defaults(chain: &AnimationGraphChain, graph: &ModelAnimationGraph, skeleton: &Skeleton) -> Vec<RealOrientation> {
    let graph_defaults: Vec<_> = skeleton.nodes.iter().map(|node| {
        graph.rest.iter().rev().find(|(name, _)| *name == node.name).map(|(_, rest)| *rest).unwrap_or_default()
    }).collect();
    let mut locals = match chain.game() {
        GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst => graph_defaults,
        GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 => {
            skeleton.object_to_local(&graph_defaults)
        }
    };
    for (node, local) in skeleton.nodes.iter().zip(&mut locals) {
        if let Some(model) = chain.model_nodes.iter().rev().find(|model| model.name == node.name) {
            let [i, j, k, w] = model.bind_rotation;
            let [x, y, z] = model.bind_translation;
            // The CE render-model reader has already conjugated this turn.
            *local = RealOrientation { rotation: RealQuaternion { i, j, k, w }, translation: RealPoint3d { x, y, z }, scale: 1.0 };
        }
        *local = finite_transform(*local);
    }
    locals
}
