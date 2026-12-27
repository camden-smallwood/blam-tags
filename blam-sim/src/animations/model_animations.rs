//! Shared graph metadata and game-specific inheritance and lookup.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::mem::{size_of, size_of_val};
use std::sync::Arc;

use blam_tags::animation::{AnimationId, GraphAction, GraphClip, GraphMode, GraphObjectOverlay, GraphSet,
    GraphSuspension, GraphWeaponClass, GraphWeaponType, ModelAnimationGraph, Skeleton};
use blam_tags::game::GameId;
use blam_tags::{JmaKind, TagKey, TagLoadError};

use super::animation_data_halo1;
use super::facial_animation::{FacialClip, FacialMeshes, FacialModel};
pub use super::animation_playback::PreviewAnimationEntry;
use super::animation_pose::NodeMap;
use crate::math::random_math::Random;
use crate::models::render_model_markers::RenderModelPreviewNode;
use crate::objects::object_placement::ObjectType;
use crate::tag_files::Tags;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

const ANY: &str = "any";
// The inheritance block has eight entries in addition to the root (H3 0x1405CF000).
const MAX_PARENTS: usize = 8;

#[derive(Debug, Clone)]
pub struct GraphInheritance {
    pub remap: Option<Arc<[Option<u16>]>>,
    pub z_scale: f32,
    pub root_only: bool,
}

#[derive(Debug, Clone)]
pub struct AnimationGraphChain {
    pub graphs: Vec<Arc<ModelAnimationGraph>>,
    game: GameId,
    inheritance: Arc<[GraphInheritance]>,
    // Uncompressed parent positions for ids read from the original graph.
    depths: Arc<[usize]>,
    names: Arc<HashMap<String, ClipRef>>,
    listed: Arc<[ClipRef]>,
    merged: Option<Arc<MergedSlots>>,
    groups: Arc<HashMap<ClipRef, (u8, u16)>>,
    translation_scales: Arc<[f32]>,
    bound_maps: Arc<[Arc<NodeMap>]>,
    facial: Arc<[Option<Arc<FacialModel>>]>,
    bound_render: Option<TagKey>,
    pub(super) model_nodes: Arc<[RenderModelPreviewNode]>,
    pub(super) ce_model_checksum: Option<i32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ClipRef {
    pub graph: u8,
    pub clip: u16,
}

impl RuntimeTag for ModelAnimationGraph {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        let game = game(cx)?;
        let skim = cx.own_skim()?;
        let mut graph = Self::read(skim.root(), game).map_err(|error| unusable(cx, error.to_string()))?;
        for (part, at) in graph.unread_shared_static().to_vec() {
            let bytes = cx.read_data(&at)?;
            graph.fill_shared_static(part, &bytes);
        }
        Ok(graph)
    }

    fn heap_bytes(&self) -> usize {
        self.clips.capacity() * size_of::<GraphClip>()
            + self.clips.iter().map(|clip| clip.name.capacity()).sum::<usize>()
            + self.nodes.nodes.capacity() * size_of::<blam_tags::animation::SkeletonNode>()
            + self.pca_animation.as_deref().map_or(0, str::len)
            + mode_bytes(&self.modes)
    }
}

impl RuntimeTag for AnimationGraphChain {
    type Params = ();
    const LAYER: u8 = layer::CHAIN;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        let game = game(cx)?;
        let first = cx.runtime::<ModelAnimationGraph>(cx.key(), &())?;
        let mut parent = first.parent.clone();
        let mut seen = HashSet::from([cx.key().clone()]);
        let mut facial = vec![facial_of(cx, &first)?];
        let mut graphs = vec![first];
        let mut depths = vec![0];
        let mut maps = vec![GraphInheritance { remap: None, z_scale: 1.0, root_only: false }];
        let mut root_only = false;
        for depth in 1..=MAX_PARENTS {
            let Some(path) = parent.take() else { break };
            let key = Tags::key(cx, (cx.key().group, path.as_str()))?;
            if !seen.insert(key.clone()) {
                cx.note(format!("{path}: circular parent animation graph"));
                break;
            }
            let graph = match cx.runtime::<ModelAnimationGraph>(&key, &()) {
                Ok(graph) => graph,
                Err(error @ (TagLoadError::Changed { .. } | TagLoadError::Cancelled)) => return Err(error),
                Err(error) => { cx.note(error.to_string()); break; }
            };
            parent.clone_from(&graph.parent);
            root_only |= graphs.last().is_some_and(|graph| graph.inheritance.root_only());
            let remap = if merges(game) {
                let Some(remap) = compatible(&graph.nodes, &graphs[0].nodes) else {
                    cx.note(format!("{path}: parent animation graph has an incompatible skeleton"));
                    root_only |= graph.inheritance.root_only();
                    continue;
                };
                remap
            } else {
                None
            };
            let scales_root = matches!(game, GameId::Halo3 | GameId::Halo3Odst);
            let z_scale = if scales_root && graph.root_height != 0.0 {
                graphs[0].root_height / graph.root_height
            } else {
                1.0
            };
            maps.push(GraphInheritance { remap, z_scale: if z_scale.is_finite() { z_scale } else { 1.0 }, root_only: scales_root && root_only });
            facial.push(facial_of(cx, &graph)?);
            graphs.push(graph);
            depths.push(depth);
        }
        if depths.last() == Some(&MAX_PARENTS) && parent.is_some() {
            cx.note("animation graph has more than eight parents");
        }
        let mut chain = Self::of(game, graphs, depths, maps);
        chain.facial = facial.into();
        Ok(chain)
    }

    fn heap_bytes(&self) -> usize {
        self.graphs.capacity() * size_of::<Arc<ModelAnimationGraph>>()
            + self.names.keys().map(|name| size_of::<(String, ClipRef)>() + name.capacity()).sum::<usize>()
            + self.listed.len() * size_of::<ClipRef>()
            + self.groups.capacity() * size_of::<(ClipRef, (u8, u16))>()
            + self.merged.as_ref().map_or(0, |merged| mode_bytes(&merged.modes))
    }
}

fn facial_of(cx: &BuildContext<'_>, owner: &ModelAnimationGraph) -> Result<Option<Arc<FacialModel>>, TagLoadError> {
    // The graph form carries the reference from its own version. Resolve it
    // for the clip's owner (Halo 4 MCC Sapien 0x14063D690) even in a merged chain.
    let Some(pca) = owner.pca_animation.as_deref() else { return Ok(None) };
    match cx.runtime::<FacialModel>((b"pcaa", pca), &()) {
        Ok(face) => Ok(Some(face)),
        Err(error @ (TagLoadError::Changed { .. } | TagLoadError::Cancelled)) => Err(error),
        Err(error) => {
            cx.note(error.to_string());
            Ok(None)
        }
    }
}

fn game(cx: &BuildContext<'_>) -> Result<GameId, TagLoadError> {
    cx.game().ok_or_else(|| unusable(cx, "the game's animation format is unknown"))
}

fn unusable(cx: &BuildContext<'_>, why: impl Into<Arc<str>>) -> TagLoadError {
    TagLoadError::NotUsable { file: cx.key().name.as_str().to_owned(), why: why.into() }
}

fn merges(game: GameId) -> bool {
    match game {
        GameId::HaloCe | GameId::HaloCeSpeartest | GameId::Halo2 => false,
        GameId::Halo2Amp | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach
        | GameId::Halo4 | GameId::CampaignEvolved | GameId::Halo5 => true,
    }
}

impl AnimationGraphChain {
    fn of(game: GameId, graphs: Vec<Arc<ModelAnimationGraph>>, depths: Vec<usize>, maps: Vec<GraphInheritance>) -> Self {
        let mut names = HashMap::new();
        let mut listed = Vec::new();
        for (graph, own) in graphs.iter().enumerate() {
            for (clip, entry) in own.clips.iter().enumerate() {
                let Ok(clip) = u16::try_from(clip) else { break };
                let id = ClipRef { graph: graph as u8, clip };
                if entry.name.is_empty() || names.get(&entry.name).is_none_or(|first: &ClipRef| first.graph == id.graph) {
                    listed.push(id);
                    if !entry.name.is_empty() { names.entry(entry.name.clone()).or_insert(id); }
                }
            }
        }
        for &id in &listed {
            if graphs[usize::from(id.graph)].clips[usize::from(id.clip)].name.is_empty() {
                names.entry(format!("animation {}", id.clip)).or_insert(id);
            }
        }
        let translation_scales = graphs.iter().enumerate().map(|(owner, graph)| {
            if owner == 0 || !matches!(game, GameId::Halo4 | GameId::Halo2Amp) { return 1.0; }
            // Halo 4 0x1404C0740 and 0x14069EC40: the pelvis-to-pedestal
            // distance of the receiver divided by that of the source.
            let scale = pelvis_height(&graphs[0]).zip(pelvis_height(graph)).map(|(child, parent)| child / parent);
            scale.filter(|scale| scale.is_finite() && (*scale - 1.0).abs() >= 0.0001).unwrap_or(1.0)
        }).collect();
        let mut chain = Self {
            graphs, game, inheritance: maps.into(), depths: depths.into(),
            names: Arc::new(names), listed: listed.into(), merged: None, groups: Arc::default(),
            translation_scales, bound_maps: Arc::default(), facial: Arc::default(), bound_render: None,
            model_nodes: Arc::default(), ce_model_checksum: None,
        };
        if merges(game) {
            chain.merged = Some(Arc::new(MergedSlots::of(&chain)));
            chain.groups = Arc::new(chain.read_groups());
        }
        chain
    }

    pub fn clip(&self, clip: ClipRef) -> &GraphClip {
        static MISSING: std::sync::LazyLock<GraphClip> = std::sync::LazyLock::new(GraphClip::default);
        self.get(clip).unwrap_or(&MISSING)
    }

    pub(super) fn get(&self, clip: ClipRef) -> Option<&GraphClip> {
        self.graphs.get(usize::from(clip.graph))?.clips.get(usize::from(clip.clip))
    }

    pub(super) fn game(&self) -> GameId {
        self.game
    }

    pub(super) fn translation_scale(&self, clip: ClipRef) -> f32 {
        self.translation_scales.get(usize::from(clip.graph)).copied().unwrap_or(1.0)
    }

    pub fn find(&self, name: &str) -> Option<ClipRef> {
        self.names.get(name).copied()
    }

    /// Resolve an id in the graph that owns the field, before merging.
    pub(crate) fn resolve(&self, owner: usize, id: AnimationId) -> Option<ClipRef> {
        let depth = *self.depths.get(owner)?;
        let target = usize::try_from(i32::from(id.graph) + 1).ok()?;
        let graph = self.depths.iter().position(|&at| at == depth + target)?;
        let clip = ClipRef { graph: u8::try_from(graph).ok()?, clip: u16::try_from(id.index).ok()? };
        self.get(clip)?;
        Some(clip)
    }

    pub(crate) fn merged_id(&self, id: AnimationId) -> Option<ClipRef> {
        let clip = ClipRef { graph: u8::try_from(i32::from(id.graph) + 1).ok()?, clip: u16::try_from(id.index).ok()? };
        self.get(clip)?;
        Some(clip)
    }

    pub fn find_action(&self, mode: &str, class: &str, kind: &str, action: &str) -> Option<ClipRef> {
        self.find_slot([mode, class, kind], ANY, action, false)
    }

    pub(crate) fn find_overlay(&self, names: [&str; 3], action: &str) -> Option<ClipRef> {
        self.find_slot(names, ANY, action, true)
    }

    fn find_slot(&self, names: [&str; 3], set: &str, action: &str, overlay: bool) -> Option<ClipRef> {
        let find = |modes: &[GraphMode], resolve: &dyn Fn(AnimationId) -> Option<ClipRef>| {
            fallback(names).find_map(|names| {
                let (_, _, kind) = levels(modes, names)?;
                let in_set = |set: &GraphSet| {
                    let actions = if overlay { &set.overlays } else { &set.actions };
                    actions.iter().filter(|row| row.label == action).find_map(|row| resolve(row.animation))
                };
                for label in [set, ANY] {
                    if let Some(clip) = kind.sets.iter().filter(|row| row.label == label).find_map(in_set) {
                        return Some(clip);
                    }
                }
                kind.sets.iter().find_map(in_set)
            })
        };
        if let Some(merged) = &self.merged {
            find(&merged.modes, &|id| self.merged_id(id))
        } else {
            self.graphs.iter().enumerate().find_map(|(owner, graph)| find(&graph.modes, &|id| self.resolve(owner, id)))
        }
    }

    pub fn idle(&self, kind: ObjectType, roll: &mut Random) -> Option<ClipRef> {
        let head = if self.game == GameId::HaloCe {
            animation_data_halo1::idle(self, kind)
        } else if self.game == GameId::HaloCeSpeartest {
            animation_data_halo1::speartest_idle(self, kind)
        } else {
            let named = || self.find("idle").or_else(|| self.find_action(ANY, ANY, ANY, "idle"));
            match kind {
                ObjectType::Biped | ObjectType::Vehicle | ObjectType::Giant | ObjectType::Creature => {
                    self.find_action("combat", "unarmed", ANY, "idle").or_else(named)
                }
                ObjectType::Scenery | ObjectType::Equipment | ObjectType::Weapon | ObjectType::Crate
                | ObjectType::Machine | ObjectType::Control | ObjectType::Terminal | ObjectType::LightFixture
                | ObjectType::ArgDevice | ObjectType::Dispenser | ObjectType::SoundScenery | ObjectType::EffectScenery
                | ObjectType::Spawner | ObjectType::Garbage | ObjectType::Projectile | ObjectType::Placeholder => named(),
            }
        }?;
        Some(self.pick_variation(head, roll))
    }

    /// The variation heads are supplied by the state tree, not by clip number order.
    pub(crate) fn pick_variation(&self, mut clip: ClipRef, roll: &mut Random) -> ClipRef {
        let draw = roll.unit();
        // At most one visit per clip even when an edited graph contains a loop.
        let limit = self.graphs.iter().map(|graph| graph.clips.len()).sum::<usize>();
        for _ in 0..limit {
            let Some(entry) = self.get(clip) else { break };
            if draw <= entry.weight { break; }
            let Some(next) = entry.next.and_then(|id| self.resolve(usize::from(clip.graph), id)) else { break };
            clip = next;
        }
        clip
    }

    pub fn overlay_group(&self, clip: ClipRef) -> Option<(u8, u16)> {
        self.groups.get(&clip).copied()
    }

    pub fn entries(&self) -> Vec<PreviewAnimationEntry> {
        self.listed.iter().filter_map(|&clip| {
            let entry = self.get(clip)?;
            Some(PreviewAnimationEntry {
                name: if entry.name.is_empty() { format!("animation {}", clip.clip) } else { entry.name.clone() },
                frame_count: entry.frame_count,
                kind: JmaKind::from_kinds(entry.kind, entry.movement, entry.world_relative).extension(),
                playable: entry.frame_count > 0 && (matches!(self.game, GameId::HaloCe | GameId::HaloCeSpeartest) || entry.data.at.is_some()),
            })
        }).collect()
    }

    pub fn node_map(&self, graph: u8, nodes: &[RenderModelPreviewNode]) -> Arc<NodeMap> {
        if std::ptr::eq(nodes, self.model_nodes.as_ref())
            && let Some(bound) = self.bound_maps.get(usize::from(graph))
        {
            return Arc::clone(bound);
        }
        let graph = usize::from(graph);
        let Some(own) = self.graphs.get(graph) else { return Arc::new(NodeMap::SAME) };
        let inherit = &self.inheritance[graph];
        let remap = if own.nodes.is_empty() {
            None
        } else if graph != 0 && self.merged.is_some() {
            // Compose the checked ancestor-to-child table with the child's model binding.
            compact(own.nodes.nodes.iter().enumerate().map(|(at, _)| {
                let child = inherit.remap.as_ref().map_or(Some(at), |remap| remap[at].map(usize::from))?;
                model_index(nodes, &self.graphs[0].nodes.nodes.get(child)?.name)
            }))
        } else {
            compact(own.nodes.nodes.iter().map(|node| model_index(nodes, &node.name)))
        };
        Arc::new(NodeMap { to: remap.map(Vec::into_boxed_slice), z_scale: inherit.z_scale, root_only: inherit.root_only })
    }

    pub(super) fn bind_model(&mut self, nodes: Arc<[RenderModelPreviewNode]>) {
        self.model_nodes = nodes;
        self.bound_maps = (0..self.graphs.len()).map(|index| self.node_map(index as u8, &self.model_nodes)).collect();
    }

    pub(super) fn bind_render(&mut self, render: TagKey) {
        self.bound_render = Some(render);
    }

    /// The matched facial tracks of this clip's owning graph, if its PCA tag
    /// names the same render model as this binding.
    pub fn facial_clip(&self, clip: ClipRef) -> Option<Arc<FacialClip>> {
        let model = self.facial.get(usize::from(clip.graph))?.as_ref()?;
        if self.bound_render.as_ref()? != &model.render {
            return None;
        }
        model.clip(&self.get(clip)?.name)
    }

    /// The meshes of the bound render model whose face some clip of the chain
    /// can move. `None`: there is none.
    pub fn facial_meshes(&self) -> Option<FacialMeshes> {
        let render = self.bound_render.as_ref()?;
        let models = self.facial.iter().flatten().filter(|model| &model.render == render);
        let meshes: BTreeSet<usize> = models.flat_map(|model| model.mesh_indices()).collect();
        (!meshes.is_empty()).then(|| FacialMeshes { render: render.clone(), meshes: meshes.into_iter().collect() })
    }

    pub(super) fn same_binding(&self, old: &Self) -> bool {
        self.game == old.game
            && self.depths == old.depths
            && self.ce_model_checksum == old.ce_model_checksum
            && self.bound_render == old.bound_render
            && Arc::ptr_eq(&self.model_nodes, &old.model_nodes)
            && self.graphs.len() == old.graphs.len()
            && self.graphs.iter().zip(&old.graphs).all(|(current, old)| Arc::ptr_eq(current, old))
            && self.facial.len() == old.facial.len()
            && self.facial.iter().zip(old.facial.iter()).all(|(current, old)| match (current, old) {
                (Some(current), Some(old)) => Arc::ptr_eq(current, old),
                (None, None) => true,
                (Some(_), None) | (None, Some(_)) => false,
            })
    }

    pub(crate) fn modes(&self) -> &[GraphMode] {
        self.merged.as_ref().map_or_else(|| self.graphs.first().map_or(&[][..], |graph| graph.modes.as_slice()), |merged| &merged.modes)
    }

    pub(crate) fn merged_object_overlays(&self) -> Option<&[GraphObjectOverlay]> {
        self.merged.as_ref().map(|merged| merged.overlays.as_slice())
    }

    pub(crate) fn merged_suspensions(&self) -> Option<&[GraphSuspension]> {
        self.merged.as_ref().map(|merged| merged.suspensions.as_slice())
    }

    pub(super) fn base_for(&self, clip: ClipRef) -> Option<ClipRef> {
        use blam_tags::animation::{AnimationName, AnimationStateType, AnimationType};
        use blam_tags::animation::name::base_state_candidates;
        let entry = self.get(clip)?;
        if self.game == GameId::HaloCe { return animation_data_halo1::idle_beneath(self, &entry.name); }
        if self.game == GameId::HaloCeSpeartest { return animation_data_halo1::speartest_beneath(self, clip); }
        let name = AnimationName::parse(&entry.name);
        let is_base = |id| id != clip && self.get(id).is_some_and(|base| {
            base.kind == AnimationType::Base && base.frame_count > 0
        });
        let stored = entry.overlay_base.and_then(|id| self.resolve(usize::from(clip.graph), id)).filter(|&id| is_base(id));
        if !name.valid || name.custom || name.state_type != AnimationStateType::Action || name.state == "aim_spine" {
            return stored;
        }
        base_state_candidates(&name.state).iter().find_map(|state| {
            self.find_slot([&name.mode, &name.weapon_class, &name.weapon_type], &name.set, state, false)
                .filter(|&id| is_base(id))
        }).or(stored)
    }

    fn read_groups(&self) -> HashMap<ClipRef, (u8, u16)> {
        let mut groups = HashMap::new();
        let mut heads = Vec::new();
        let mut seen = HashSet::new();
        for mode in self.modes() {
            for class in &mode.weapon_classes {
                for kind in &class.weapon_types {
                    for set in &kind.sets {
                        for action in &set.actions {
                            let Some(clip) = self.merged_id(action.animation) else { continue };
                            if !seen.insert(clip) { continue; }
                            let names = [&mode.label[..], &class.label, &kind.label];
                            let group = fallback(names).find_map(|names| {
                                self.graphs.iter().enumerate().find_map(|(owner, graph)| {
                                    let [mode, class, kind] = names;
                                    let mode = graph.modes.iter().find(|row| row.label == mode)?;
                                    let class = mode.weapon_classes.iter().find(|row| row.label == class);
                                    let kind = class.and_then(|class| class.weapon_types.iter().find(|row| row.label == kind));
                                    let set = kind.and_then(|kind| kind.sets.iter().find(|row| row.label == set.label));
                                    let from = |rows: &[GraphAction]| rows.iter().find(|row| row.label == action.label).and_then(|row| row.overlay_group);
                                    [
                                        set.and_then(|set| from(&set.actions)),
                                        set.and_then(|set| from(&set.overlays)),
                                        set.and_then(|set| set.overlay_group),
                                        kind.and_then(|kind| kind.overlay_group),
                                        class.and_then(|class| class.overlay_group),
                                        mode.overlay_group,
                                    ].into_iter().flatten()
                                        .find(|group| graph.overlay_groups.get(usize::from(*group)).is_some())
                                        .map(|group| (owner as u8, group))
                                })
                            });
                            if let Some(group) = group {
                                groups.insert(clip, group);
                                heads.push((clip, group));
                            }
                        }
                    }
                }
            }
        }
        for (mut clip, group) in heads {
            while let Some(next) = self.get(clip).and_then(|entry| entry.next).and_then(|id| self.resolve(usize::from(clip.graph), id)) {
                if groups.contains_key(&next) || seen.contains(&next) { break; }
                groups.insert(next, group);
                clip = next;
            }
        }
        groups
    }
}

fn pelvis_height(graph: &ModelAnimationGraph) -> Option<f32> {
    let height = |bone: &str| graph.rest.iter().find(|(name, _)| name == bone).map(|(_, rest)| rest.translation.z);
    Some((height("pelvis")? - height("pedestal")?).abs())
}

fn fallback(names: [&str; 3]) -> impl Iterator<Item = [&str; 3]> {
    (0..8).map(move |bits| std::array::from_fn(|level| if bits & (4 >> level) == 0 { names[level] } else { ANY }))
}

fn levels<'a>(modes: &'a [GraphMode], [mode, class, kind]: [&str; 3]) -> Option<(&'a GraphMode, &'a GraphWeaponClass, &'a GraphWeaponType)> {
    let mode = modes.iter().find(|row| row.label == mode)?;
    let class = mode.weapon_classes.iter().find(|row| row.label == class)?;
    let kind = class.weapon_types.iter().find(|row| row.label == kind)?;
    Some((mode, class, kind))
}

fn model_index(nodes: &[RenderModelPreviewNode], name: &str) -> Option<u16> {
    u16::try_from(nodes.iter().position(|node| node.name == name)?).ok()
}

fn compact(map: impl Iterator<Item = Option<u16>>) -> Option<Vec<Option<u16>>> {
    let map: Vec<_> = map.collect();
    (!map.iter().enumerate().all(|(at, target)| target.map(usize::from) == Some(at))).then_some(map)
}

/// A common node under a different parent invalidates the ancestor (H3 0x1405CF310).
fn compatible(parent: &Skeleton, child: &Skeleton) -> Option<Option<Arc<[Option<u16>]>>> {
    fn parent_name(skeleton: &Skeleton, node: usize) -> Option<&str> {
        skeleton.parent_of(node).map(|at| skeleton.nodes[at].name.as_str())
    }
    let mut map = Vec::with_capacity(parent.len());
    for (at, node) in parent.nodes.iter().enumerate() {
        let target = child.nodes.iter().position(|target| target.name == node.name);
        if let Some(target) = target
            && parent_name(parent, at) != parent_name(child, target)
        {
            return None;
        }
        map.push(target.and_then(|target| u16::try_from(target).ok()));
    }
    map.iter().any(Option::is_some).then(|| compact(map.into_iter()).map(Arc::from))
}

#[derive(Debug, Default)]
struct MergedSlots {
    modes: Vec<GraphMode>,
    overlays: Vec<GraphObjectOverlay>,
    suspensions: Vec<GraphSuspension>,
}

impl MergedSlots {
    fn of(chain: &AnimationGraphChain) -> Self {
        let mut merged = Self::default();
        for (owner, graph) in chain.graphs.iter().enumerate().rev() {
            // An immediate parent's already merged entries supply the gaps
            // (H3 0x1405D4120, Reach 0x140590070).
            let id = |id: AnimationId| {
                if id.graph != -1 { return None; }
                let clip = chain.resolve(owner, id)?;
                Some(AnimationId { graph: i16::from(clip.graph) - 1, index: id.index })
            };
            let action = |row: &mut GraphAction| {
                row.animation = id(row.animation)?;
                if owner > 0 { row.overlay_group = None; row.ik_set = None; }
                Some(())
            };
            let mut modes = graph.modes.clone();
            for mode in &mut modes {
                if owner > 0 { mode.overlay_group = None; mode.ik_set = None; }
                for class in &mut mode.weapon_classes {
                    if owner > 0 { class.overlay_group = None; class.ik_set = None; }
                    for kind in &mut class.weapon_types {
                        if owner > 0 { kind.overlay_group = None; kind.ik_set = None; }
                        for set in &mut kind.sets {
                            if owner > 0 { set.overlay_group = None; set.ik_set = None; }
                            set.actions.retain_mut(|row| action(row).is_some());
                            set.overlays.retain_mut(|row| action(row).is_some());
                            set.damage.retain_mut(|row| {
                                for clip in row.directions.iter_mut().flatten() { *clip = id(*clip).unwrap_or_default(); }
                                row.directions.iter().flatten().any(|clip| clip.index >= 0)
                            });
                            set.transitions.retain_mut(|row| {
                                row.destinations.retain_mut(|destination| {
                                    let Some(clip) = id(destination.animation) else { return false };
                                    destination.animation = clip;
                                    true
                                });
                                !row.destinations.is_empty()
                            });
                        }
                    }
                }
            }
            merge(&mut modes, merged.modes, |row| &row.label, |mode, from| {
                merge(&mut mode.weapon_classes, from.weapon_classes, |row| &row.label, |class, from| {
                    merge(&mut class.weapon_types, from.weapon_types, |row| &row.label, |kind, from| {
                        merge(&mut kind.sets, from.sets, |row| &row.label, merge_set);
                    });
                });
            });
            let mut overlays = graph.object_overlays.iter().filter_map(|row| {
                Some(GraphObjectOverlay { animation: id(row.animation)?, ..row.clone() })
            }).collect();
            let mut suspensions = graph.suspensions.iter().filter_map(|row| {
                Some(GraphSuspension { animation: id(row.animation)?, ..row.clone() })
            }).collect();
            merge(&mut overlays, merged.overlays, |row| &row.label, |_, _| {});
            merge(&mut suspensions, merged.suspensions, |row| &row.label, |_, _| {});
            if graph.inheritance.for_use_on_player() {
                let usable = |id| chain.merged_id(id).is_some_and(|clip| usize::from(clip.graph) == owner || chain.clip(clip).inheritable);
                for set in sets_mut(&mut modes) {
                    set.actions.retain(|row| usable(row.animation));
                    set.overlays.retain(|row| usable(row.animation));
                    set.damage.retain_mut(|row| {
                        for clip in row.directions.iter_mut().flatten() {
                            if !usable(*clip) { *clip = AnimationId::default(); }
                        }
                        row.directions.iter().flatten().any(|clip| clip.index >= 0)
                    });
                    set.transitions.retain_mut(|row| {
                        row.destinations.retain(|destination| usable(destination.animation));
                        !row.destinations.is_empty()
                    });
                }
                overlays.retain(|row| usable(row.animation));
                suspensions.retain(|row| usable(row.animation));
            }
            merged = Self { modes, overlays, suspensions };
        }
        sort(&mut merged.modes, |row| &row.label);
        for mode in &mut merged.modes {
            sort(&mut mode.weapon_classes, |row| &row.label);
            for class in &mut mode.weapon_classes {
                sort(&mut class.weapon_types, |row| &row.label);
                for kind in &mut class.weapon_types { sort(&mut kind.sets, |row| &row.label); }
            }
        }
        for set in sets_mut(&mut merged.modes) {
            sort(&mut set.actions, |row| &row.label);
            sort(&mut set.overlays, |row| &row.label);
            sort(&mut set.damage, |row| &row.label);
            sort(&mut set.transitions, |row| &row.source_state);
        }
        sort(&mut merged.overlays, |row| &row.label);
        sort(&mut merged.suspensions, |row| &row.label);
        merged
    }
}

fn sets_mut(modes: &mut [GraphMode]) -> impl Iterator<Item = &mut GraphSet> {
    modes.iter_mut().flat_map(|mode| &mut mode.weapon_classes)
        .flat_map(|class| &mut class.weapon_types).flat_map(|kind| &mut kind.sets)
}

fn merge<T>(own: &mut Vec<T>, source: impl IntoIterator<Item = T>, label: impl Fn(&T) -> &str, nested: impl Fn(&mut T, T)) {
    for entry in source {
        let name = label(&entry);
        if let Some(existing) = own.iter_mut().find(|row| label(row) == name) {
            nested(existing, entry);
        } else {
            own.push(entry);
        }
    }
}

fn sort<T>(rows: &mut [T], label: impl Fn(&T) -> &str) {
    rows.sort_by(|a, b| (label(a) != ANY, label(a)).cmp(&(label(b) != ANY, label(b))));
}

fn merge_set(own: &mut GraphSet, source: GraphSet) {
    merge(&mut own.actions, source.actions, |row| &row.label, |_, _| {});
    merge(&mut own.overlays, source.overlays, |row| &row.label, |_, _| {});
    merge(&mut own.damage, source.damage, |row| &row.label, |_, _| {});
    merge(&mut own.transitions, source.transitions, |row| &row.source_state, |_, _| {});
}

fn mode_bytes(modes: &[GraphMode]) -> usize {
    size_of_val(modes) + modes.iter().map(|mode| {
        size_of_val(mode.weapon_classes.as_slice()) + mode.weapon_classes.iter().map(|class| {
            size_of_val(class.weapon_types.as_slice()) + class.weapon_types.iter().map(|kind| {
                size_of_val(kind.sets.as_slice()) + kind.sets.iter().map(|set| {
                    size_of_val(set.actions.as_slice()) + size_of_val(set.overlays.as_slice())
                }).sum::<usize>()
            }).sum::<usize>()
        }).sum::<usize>()
    }).sum::<usize>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::animation::{AnimationType, GraphOverlayGroup, InheritanceFlags, SkeletonNode};

    fn mode(class: &str, actions: &[(&str, AnimationId)]) -> GraphMode {
        let actions = actions.iter().map(|&(label, animation)| GraphAction {
            label: label.into(), animation, ..GraphAction::default()
        }).collect();
        GraphMode {
            label: "combat".into(),
            weapon_classes: vec![GraphWeaponClass {
                label: class.into(),
                weapon_types: vec![GraphWeaponType {
                    label: ANY.into(),
                    sets: vec![GraphSet { label: ANY.into(), actions, ..GraphSet::default() }],
                    ..GraphWeaponType::default()
                }],
                ..GraphWeaponClass::default()
            }],
            ..GraphMode::default()
        }
    }

    const fn local(index: i16) -> AnimationId {
        AnimationId { graph: -1, index }
    }

    fn clip(name: &str) -> GraphClip {
        GraphClip { name: name.into(), frame_count: 10, ..GraphClip::default() }
    }

    fn chain(game: GameId, graphs: impl IntoIterator<Item = ModelAnimationGraph>) -> AnimationGraphChain {
        let graphs: Vec<_> = graphs.into_iter().map(Arc::new).collect();
        let maps = vec![GraphInheritance { remap: None, z_scale: 1.0, root_only: false }; graphs.len()];
        let depths = (0..graphs.len()).collect();
        AnimationGraphChain::of(game, graphs, depths, maps)
    }

    #[test]
    fn facial_dependencies_follow_each_owners_graph_version_without_a_second_skim() {
        use blam_tags::{OpenTags, StringIdData, TagFieldData, TagFile, TagReferenceData, TagVersion};
        use crate::tag_files::test_kits::{definitions_root, documents_in, open_document};

        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let open = OpenTags::default();
            let kit = documents_in(game, &open);
            let definitions = definitions_root().join(game.as_str());
            let new_tag = |name: &str| TagFile::new(definitions.join(name)).unwrap();
            let set_reference = |tag: &mut TagFile, field: &str, group: &[u8; 4], name: &str| {
                tag.root_mut().field_path_mut(field).unwrap().set(TagFieldData::TagReference(TagReferenceData {
                    group_tag_and_name: Some((u32::from_be_bytes(*group), name.to_owned())),
                })).unwrap();
            };
            let graph = |pca, parent| {
                let mut tag = new_tag("model_animation_graph.json");
                let mut root = tag.root_mut();
                root.field_path_mut("definitions/skeleton nodes").unwrap().as_block_mut().unwrap().add_element();
                root.field_path_mut("definitions/skeleton nodes[0]/name").unwrap()
                    .set(TagFieldData::StringId(StringIdData { string: "root".into() })).unwrap();
                set_reference(&mut tag, "definitions/pca data/pca animation", b"pcaa", pca);
                if let Some(parent) = parent {
                    set_reference(&mut tag, "definitions/parent animation graph", b"jmad", parent);
                }
                tag
            };
            let face = || {
                let mut tag = new_tag("pca_animation.json");
                set_reference(&mut tag, "RenderModel", b"mode", "render");
                tag
            };
            open_document(&kit, &open, *b"mode", "render", new_tag("render_model.json"));
            open_document(&kit, &open, *b"pcaa", "old face", face());
            open_document(&kit, &open, *b"jmad", "child", graph("child face", Some("parent")));
            open_document(&kit, &open, *b"jmad", "parent", graph("old face", None));
            let old_job = kit.tags_with_load_stats();
            open_document(&kit, &open, *b"jmad", "parent", graph("new face", None));
            let new_job = kit.tags_with_load_stats();

            let load = |job: &Tags| job.runtime::<AnimationGraphChain>((b"jmad", "child"), &()).unwrap();
            let old = load(&old_job);
            let new = load(&new_job);
            let render = new_job.key((b"mode", "render")).unwrap();
            let old_face = new_job.key((b"pcaa", "old face")).unwrap();
            let new_face = new_job.key((b"pcaa", "new face")).unwrap();
            let child_face = new_job.key((b"pcaa", "child face")).unwrap();
            assert!(old.facial[0].is_none());
            assert_eq!(old.facial[1].as_ref().map(|face| &face.render), Some(&render));
            assert!(old_job.finish().get(&old_face).is_some());
            assert_eq!(old_job.load_stats().unwrap().skim_requests, 2);

            assert!(new.facial[1].is_none());
            let reads = new_job.finish();
            assert!(reads.get(&old_face).is_none());
            assert!(matches!(reads.get(&new_face), Some(TagVersion::Missing)));
            assert!(matches!(reads.get(&child_face), Some(TagVersion::Missing)));
            assert_eq!(new_job.load_stats().unwrap().skim_requests, 1);

            open_document(&kit, &open, *b"pcaa", "new face", face());
            let repaired_job = kit.tags_with_load_stats();
            let repaired = load(&repaired_job);
            assert_eq!(repaired.facial[1].as_ref().map(|face| &face.render), Some(&render));
            assert_eq!(repaired_job.load_stats().unwrap().skim_requests, 0);
        }
    }

    #[test]
    fn exact_inherited_action_beats_child_wildcard() {
        let child = ModelAnimationGraph {
            modes: vec![mode(ANY, &[("idle", local(0))])],
            clips: vec![clip("child idle")],
            ..ModelAnimationGraph::default()
        };
        let parent = ModelAnimationGraph {
            modes: vec![mode("rifle", &[("idle", local(0))])],
            clips: vec![clip("parent idle")],
            ..ModelAnimationGraph::default()
        };
        let later = chain(GameId::Halo3, [child.clone(), parent.clone()]);
        assert_eq!(later.find_action("combat", "rifle", ANY, "idle"), later.find("parent idle"));
        let h2 = chain(GameId::Halo2, [child, parent]);
        assert_eq!(h2.find_action("combat", "rifle", ANY, "idle"), h2.find("child idle"));
    }

    #[test]
    fn filtered_parent_slot_does_not_resurrect_a_shadowed_grandparent_slot() {
        let child = ModelAnimationGraph {
            inheritance: InheritanceFlags(2),
            ..ModelAnimationGraph::default()
        };
        let parent = ModelAnimationGraph {
            modes: vec![mode("rifle", &[("idle", local(0))])],
            clips: vec![GraphClip { inheritable: false, ..clip("parent idle") }],
            ..ModelAnimationGraph::default()
        };
        let grandparent = ModelAnimationGraph {
            modes: vec![mode("rifle", &[("idle", local(0)), ("fire", local(1))])],
            clips: vec![clip("grandparent idle"), clip("grandparent fire")],
            ..ModelAnimationGraph::default()
        };
        let chain = chain(GameId::HaloReach, [child, parent, grandparent]);
        assert_eq!(chain.find_action("combat", "rifle", ANY, "idle"), None);
        assert_eq!(chain.find_action("combat", "rifle", ANY, "fire"), chain.find("grandparent fire"));
    }

    #[test]
    fn overlay_uses_inherited_base_and_idle_variants_keep_the_group() {
        let child = ModelAnimationGraph {
            modes: vec![mode("rifle", &[("aim_still", local(0))])],
            clips: vec![GraphClip { kind: AnimationType::Overlay, ..clip("combat:rifle:aim_still") }],
            ..ModelAnimationGraph::default()
        };
        let parent = ModelAnimationGraph {
            modes: vec![GraphMode { overlay_group: Some(0), ..mode("rifle", &[("idle", local(0))]) }],
            clips: vec![
                GraphClip { next: Some(local(1)), weight: 0.0, ..clip("parent idle") },
                clip("parent idle:var1"),
            ],
            overlay_groups: vec![GraphOverlayGroup::default()],
            ..ModelAnimationGraph::default()
        };
        let chain = chain(GameId::Halo4, [child, parent]);
        let overlay = ClipRef { graph: 0, clip: 0 };
        let idle = ClipRef { graph: 1, clip: 0 };
        let variant = ClipRef { graph: 1, clip: 1 };
        assert_eq!(chain.base_for(overlay), Some(idle));
        assert_eq!(chain.overlay_group(overlay), Some((1, 0)));
        assert_eq!(chain.pick_variation(idle, &mut Random(0)), variant);
        assert_eq!(chain.overlay_group(variant), Some((1, 0)));
    }

    #[test]
    fn ancestor_maps_by_name_but_rejects_incompatible_parent_links() {
        let node = |name: &str, parent| SkeletonNode { name: name.into(), parent, first_child: -1, next_sibling: -1 };
        let source = Skeleton { nodes: vec![node("root", -1), node("hand", 0)] };
        let model = Skeleton { nodes: vec![node("root", -1), node("extra", 0), node("hand", 0)] };
        let mapped = compatible(&source, &model).flatten();
        assert_eq!(mapped.as_deref(), Some([Some(0), Some(2)].as_slice()));
        let broken = Skeleton { nodes: vec![node("root", -1), node("extra", 0), node("hand", 1)] };
        assert!(compatible(&source, &broken).is_none());
    }

    /// `(mode, class, set, actions, overlays)` of a made-up unit graph.
    type UnitRow<'a> = (&'a str, &'a str, &'a str, &'a [&'a str], &'a [&'a str]);
    /// A unit's graph of `(mode, class, kind, actions, overlays)` rows, each
    /// clip named `mode:class:action` (`mode:class:kind:action` for a kind
    /// other than `any`), and `(mode, class, marker, attach to)` weapon IK.
    fn unit_graph(rows: &[UnitRow<'_>], ik: &[(&str, &str, &str, &str)]) -> ModelAnimationGraph {
        fn class_of<'a>(modes: &'a mut Vec<GraphMode>, mode: &str, class: &str) -> &'a mut GraphWeaponClass {
            let at = modes.iter().position(|row| row.label == mode).unwrap_or_else(|| {
                modes.push(GraphMode { label: mode.into(), ..GraphMode::default() });
                modes.len() - 1
            });
            let classes = &mut modes[at].weapon_classes;
            let at = classes.iter().position(|row| row.label == class).unwrap_or_else(|| {
                classes.push(GraphWeaponClass { label: class.into(), ..GraphWeaponClass::default() });
                classes.len() - 1
            });
            &mut classes[at]
        }
        let mut graph = ModelAnimationGraph::default();
        for &(mode, class, kind, actions, overlays) in rows {
            let mut set = GraphSet { label: ANY.into(), ..GraphSet::default() };
            for (list, names, kind_of) in [(&mut set.actions, actions, AnimationType::Base), (&mut set.overlays, overlays, AnimationType::Overlay)] {
                for &action in names {
                    let name = if kind == ANY { format!("{mode}:{class}:{action}") } else { format!("{mode}:{class}:{kind}:{action}") };
                    list.push(GraphAction { label: action.into(), animation: local(graph.clips.len() as i16), ..GraphAction::default() });
                    graph.clips.push(GraphClip { kind: kind_of, ..clip(&name) });
                }
            }
            class_of(&mut graph.modes, mode, class).weapon_types.push(GraphWeaponType { label: kind.into(), sets: vec![set], ..GraphWeaponType::default() });
        }
        for &(mode, class, marker, attach_to) in ik {
            class_of(&mut graph.modes, mode, class).weapon_ik.push(blam_tags::animation::GraphMarkerIk { marker: marker.into(), attach_to: attach_to.into() });
        }
        graph
    }

    fn weapon(name: &str, class: &str, kind: &str, dual: bool, only_dual: bool) -> crate::units::units::Equippable {
        crate::units::units::Equippable {
            option: blam_tags_definitions::runtime::TagReference { group: Some(u32::from_be_bytes(*b"weap")), path: name.into() },
            kind: kind.into(), class: class.into(), dual, only_dual,
        }
    }

    /// The holds of a Halo 3 unit with `graph` and the weapons `known`. The
    /// unit is a biped tag with nothing set; only its graph speaks.
    fn holds(graph: ModelAnimationGraph, known: &[crate::units::units::Equippable]) -> (AnimationGraphChain, crate::units::unit_animation::UnitHolds) {
        use crate::objects::object_definitions::ObjectDefinition;
        use crate::tag_files::test_kits::{definitions_root, documents};
        let biped = blam_tags::TagFile::new(definitions_root().join("halo3_mcc").join("biped.json")).expect("the biped definition");
        let kit = documents(GameId::Halo3, vec![(b"bipd", "unit", biped)]);
        let unit = kit.tags().runtime::<ObjectDefinition>((b"bipd", "unit"), &()).unwrap_or_else(|error| panic!("{error}"));
        let chain = chain(GameId::Halo3, [graph]);
        let holds = crate::units::unit_animation::UnitHolds::read(&unit, &chain, known);
        (chain, holds)
    }

    /// `animation_weapon_ik_iterator_next`: the exact mode and class first,
    /// then the mode's `any` class, the `any` mode's class, and `any` of both.
    #[test]
    fn weapon_ik_walks_the_exact_entries_before_any() {
        let graph = unit_graph(
            &[("combat", "pistol", ANY, &["idle"], &[]), ("combat", ANY, ANY, &["idle"], &[]), (ANY, "pistol", ANY, &["idle"], &[]), (ANY, ANY, ANY, &["idle"], &[])],
            &[(ANY, ANY, "left_hand", "last"), (ANY, "pistol", "left_hand", "other"), ("combat", ANY, "left_hand", "any"), ("combat", "pistol", "left_hand", "left_hand_mc")],
        );
        let magnum = weapon("magnum", "pistol", "hp", false, false);
        let (chain, holds) = holds(graph, std::slice::from_ref(&magnum));
        let idle = chain.find("combat:pistol:idle").expect("the idle");
        let walked: Vec<_> = holds.ik(idle, Some(&magnum)).iter().map(|ik| ik.attach_to.as_str()).collect();
        assert_eq!(walked, ["left_hand_mc", "any", "other", "last"]);
        assert!(holds.ik(idle, None).is_empty(), "no weapon, no IK");
    }

    /// From Halo 2 on, weapon IK runs through actions but those named in
    /// `NO_IK_ACTIONS`, and through the aiming overlays and those of
    /// `IK_OVERLAYS`; another mode's points are not this one's.
    #[test]
    fn weapon_ik_stays_on_for_what_the_game_leaves_it_on_for() {
        let graph = unit_graph(
            &[
                ("combat", "pistol", ANY, &["idle", "exit", "enter_a", "flying_front"], &["aim_still_up", "reload_1"]),
                ("combat", "pistol", "hp", &[], &["fire_1"]),
                ("crouch", "pistol", ANY, &["idle"], &[]),
            ],
            &[("combat", "pistol", "left_hand", "left_hand_mc")],
        );
        let magnum = weapon("magnum", "pistol", "hp", false, false);
        let (chain, holds) = holds(graph, std::slice::from_ref(&magnum));
        let runs = |name: &str| !holds.ik(chain.find(name).unwrap_or_else(|| panic!("{name}")), Some(&magnum)).is_empty();
        for name in ["combat:pistol:idle", "combat:pistol:hp:fire_1", "combat:pistol:aim_still_up"] {
            assert!(runs(name), "{name}");
        }
        for name in ["combat:pistol:reload_1", "combat:pistol:exit", "combat:pistol:enter_a", "combat:pistol:flying_front"] {
            assert!(!runs(name), "{name}");
        }
        assert!(!runs("crouch:pistol:idle"), "another mode's points");
    }

    /// The search tries `any` for the type, then the class, before the mode:
    /// the `combat` mode's `any` class wins over the `any` mode's own pistol.
    #[test]
    fn a_clip_is_found_along_the_games_search_path() {
        let graph = unit_graph(
            &[("any", "pistol", "hp", &["grip"], &[]), ("combat", ANY, ANY, &["grip"], &[]), ("crouch", "pistol", ANY, &["grip"], &[])],
            &[],
        );
        let chain = chain(GameId::Halo3, [graph]);
        let find = |mode| chain.find_action(mode, "pistol", "hp", "grip").map(|clip| chain.clip(clip).name.as_str());
        assert_eq!(find("combat"), Some("combat:any:grip"));
        assert_eq!(find("crouch"), Some("crouch:pistol:grip"));
        assert_eq!(find("flying"), Some("any:pistol:hp:grip"), "the any mode last");
    }

    /// The search ends at the first slot with a clip, whichever graph of the
    /// chain the clip lies in, and goes on past a slot with none
    /// (`c_model_animation_graph::find_action`, Ares 0x1804DA130: the loop
    /// asks the next weapon type only while the id is not valid).
    #[test]
    fn a_slot_in_another_graph_ends_the_search_and_an_empty_one_does_not() {
        let child = unit_graph(&[("any", "pistol", "hp", &["grip"], &[])], &[]);
        let parent = unit_graph(&[("combat", ANY, ANY, &["grip"], &[])], &[]);
        let inherited = chain(GameId::Halo3, [child.clone(), parent]);
        let grip = inherited.find_action("combat", "pistol", "hp", "grip").expect("a grip");
        assert_eq!((grip.graph, inherited.clip(grip).name.as_str()), (1, "combat:any:grip"), "the parent's, before the child's any mode");

        let mut empty = unit_graph(&[("combat", ANY, ANY, &["grip"], &[])], &[]);
        empty.modes[0].weapon_classes[0].weapon_types[0].sets[0].actions[0].animation = AnimationId { graph: -1, index: -1 };
        let own = chain(GameId::Halo3, [child, empty]);
        let grip = own.find_action("combat", "pistol", "hp", "grip").expect("a grip");
        assert_eq!(own.clip(grip).name, "any:pistol:hp:grip", "an empty slot does not end it");
    }

    /// The pairs a unit may hold: what pairs goes in the left hand only beside
    /// a primary that pairs, and what only pairs is no primary.
    fn paired_unit(dual: bool) -> (AnimationGraphChain, crate::units::unit_animation::UnitHolds, [crate::units::units::Equippable; 3]) {
        let rows: [UnitRow<'_>; 3] = [
            ("combat", "pistol", ANY, &["idle"], &[]),
            ("combat", "missile", ANY, &["idle"], &[]),
            ("combat", "dual", ANY, &["idle"], &[]),
        ];
        let rows = if dual { &rows[..] } else { &rows[..2] };
        let weapons = [
            weapon("magnum", "pistol", "magnum", true, false),
            weapon("rocket", "missile", "rocket", false, false),
            weapon("shield", "pistol", "shield", true, true),
        ];
        let (chain, holds) = holds(unit_graph(rows, &[]), &weapons);
        (chain, holds, weapons)
    }

    fn names(weapons: Vec<&crate::units::units::Equippable>) -> Vec<&str> {
        let mut names: Vec<_> = weapons.into_iter().map(|weapon| weapon.option.path.as_str()).collect();
        names.sort_unstable();
        names
    }

    #[test]
    fn the_left_hand_opens_only_for_a_primary_that_pairs() {
        let (_, holds, [magnum, rocket, _]) = paired_unit(true);
        assert!(holds.secondaries(&rocket).is_empty());
        assert_eq!(names(holds.secondaries(&magnum)), ["magnum", "shield"]);
    }

    #[test]
    fn what_only_pairs_is_no_primary() {
        let (_, holds, _) = paired_unit(true);
        assert_eq!(names(holds.primaries()), ["magnum", "rocket"]);
    }

    #[test]
    fn a_unit_with_no_dual_clips_has_no_left_hand() {
        let (_, holds, [magnum, ..]) = paired_unit(false);
        assert!(holds.secondaries(&magnum).is_empty());
        assert_eq!(names(holds.primaries()), ["magnum", "rocket"]);
    }

    /// Reach keeps a type's actions and overlays in its `any` set, which the
    /// Spartan's rifles and its grip are read from. The grip is an overlay
    /// (`combat:rifle:ar`'s `any` set lists it under `overlay animations` and
    /// has no actions), found as the unit's grip is found (`find_overlay`).
    #[test]
    fn a_reach_graph_reads_its_slots_from_the_any_set() {
        use crate::animations::clip_poses::ObjectClips;
        use crate::objects::object_definitions::ObjectDefinition;
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let path = r"objects\characters\spartans\spartans";
        let spartan = tags.runtime::<ObjectDefinition>((b"bipd", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        let chain = ObjectClips::new(&tags).chain(&spartan).expect("the Spartan's graph");
        let grip = chain.find_overlay(["combat", "rifle", "ar"], "grip").expect("combat:rifle:ar grip");
        assert_eq!(chain.clip(grip).name, "combat:rifle:ar:grip");
        assert!(chain.find_action("combat", "rifle", ANY, "idle").is_some(), "the rifle class idles under any");
    }
}
