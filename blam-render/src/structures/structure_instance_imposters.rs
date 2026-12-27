//! Instance imposters: the low geometry that stands in for placed pieces of
//! the structure in the distance, in Reach, Halo 4 and Halo 2 Anniversary's
//! multiplayer.
//!
//! The geometry is the BSP connect's
//! ([`structure_instance_imposters_reach`](blam_sim::structures::structure_instance_imposters_reach)):
//! polygons and rainbow boxes with their light baked into the vertices, and
//! cards of the BSP's atlas. What draws them is each game's own:
//! [`structure_instance_imposters_reach`]
//! and [`structure_instance_imposters_halo4`].
//!
//! # Which ones a view draws
//!
//! [`InstanceImposters::select`] answers it once a view, together with the
//! visible set, so a piece and its stand-in go by one fade:
//!
//! - The walk's volumes are asked with the same collector as the pieces
//!   ([`InstanceCollector`]). Reach can reach a group absent from the cluster
//!   lists: its optimized MOPP path also visits partial hits as raw group
//!   indices. Without a walk or usable group data, the cluster lists and the
//!   view's frustum decide.
//! - Reach draws a group as its imposters at once when the camera is farther
//!   away than `maximum imposter distance x s + minimum centrifugal distance`.
//!   All pieces of the group are then out of the visible set.
//! - Halo 4 and Halo 2 Anniversary never do: the switch for it starts at 1,
//!   which is off, and nothing writes it (Halo 4 Sapien `0x14277DDD4`, read at
//!   `0x140B44013` and `0x140B441E5`; Halo 2 Anniversary Sapien `0x142782264`,
//!   read at `0x140B48713`).
//! - Otherwise the stand-in shows what its piece leaves: the piece's fade byte,
//!   cut and not rounded (Reach Sapien `0x140840710`, `0x140A54EA0`), goes to
//!   both draws, and the imposter takes the other half of the stipple pattern.
//!
//! # Runs of one draw
//!
//! All imposters of a BSP share one vertex buffer with positions in the world,
//! so neighbors with the same material and stencil reference are one draw: the
//! first of them leads and draws the triangles of all. Reach uses the BSP's
//! index buffer for contiguous runs; its backing packs materials together in
//! entry order when that creates adjacency. Other runs use [`ViewIndices`].
//! The draw order is the game's: polygons, then cards.

use std::collections::{BTreeMap, BTreeSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::engine_shaders::EngineShaderId;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::DefaultImage;
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_zone_state::LoadedBsp;
use blam_sim::structures::instance_collector::{CollectedInstances, CollectorRules, InstanceCollector};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structure_instance_group_visibility_reach::{CollectorView, InstanceGroupTree};
use blam_sim::structures::structure_instance_groups_halo4::{InstanceGroup, InstanceGroups};
use blam_sim::structures::structure_instance_imposters_reach::{
    BspInstanceImposters, ImposterBuild, InstanceImposter, InstanceImposterKind, group_draws_as_imposter, imposter_alpha,
};
use blam_sim::structures::structures::{InstanceInfo, StructureBspModel};
use blam_sim::visibility::visibility_collection::{FadeRange, VisibilityRegion, instance_lod_scale};
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::{Aabb, BoundingSphere, Plane, SphereTest, sphere_test};
use blam_tags::render_geometry::{GeometryBuffer, IndexFormat, IndexRange};

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_stencil_modes::fade_reference;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::{Halo4Slot, ReachSlot};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshPart};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{
    DrawOrder, DrawOverrides, DrawStage, PassFilter, Select, StageDesc, StageMeshIndices, StageView, StippleDraw, StippleMode, TargetRef, TargetSet,
    ViewIndices,
};
use crate::render::render_structure::{InstanceOrigin, StructureCluster, StructureLayer};
use crate::render::render_visibility::{VisibleLevel, VisibleSet};
use crate::render::views::game_views::{Halo4Game, ReachGame};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialId, MaterialTexture, next_revision};
use crate::render_methods::shader_pass::ShaderPass;
use crate::structures::structure_instance_imposters_reach::{IMPOSTER_STRIDE, ImposterWetness, imposter_layout, imposter_vertices};
use crate::structures::{structure_instance_imposters_halo4, structure_instance_imposters_reach};

/// Which stand-ins a view draws and how: written in `GameFrame::visible`
/// together with the visible set, where `replaced` pieces are already taken
/// out.
#[derive(Debug, Clone, Default)]
pub struct ImposterView {
    /// Instance imposters by scene slot, ascending, with how much of each
    /// shows.
    pub instances: Vec<(u32, f32)>,
    /// Slots of the pieces whose whole group draws as its imposters, ascending.
    pub replaced: Vec<u32>,
    /// Object imposters by scene slot, ascending.
    pub objects: Vec<(u32, ImposterDraw)>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImposterDraw {
    pub alpha: f32,
    pub mode: ImposterMode,
}

/// How an object imposter meets what is behind it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImposterMode {
    /// In the single pass, through the stencil where the game fades that way.
    Whole,
    /// Over the lit picture, while the model still draws.
    Blend,
    /// The same once the model is gone.
    BlendWritesDepth,
}

/// Reach: collected with the walk, faded group at once. Halo 4, H2A: each piece
/// by its own distance and `fade` byte.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImposterRules {
    pub game: GameId,
    /// No group ever draws as its imposters at once.
    pub per_piece: bool,
    /// The shader multiplies the baked light by the view's exposure.
    pub exposure_stops: bool,
    /// Rain darkens the imposters.
    pub wetness: bool,
    /// The performance throttle's factor on the transition distances.
    pub lod_modifier: f32,
    /// The group flags whose groups the performance throttle leaves out.
    pub hidden_groups: u16,
}

/// What every imposter is tagged with: the bit its own stages select, and one
/// that keeps it out of the walk, of picking and of every other stage.
pub(crate) const IMPOSTER_TAGS: DrawableTags = DrawableTags::IMPOSTER.union(DrawableTags::SHADOW_VOLUME);

/// The bits every imposter marks its pixels with (`set_fade_byte(byte, 160)`),
/// as decorators do: bit 7 is what Halo 4's composite of the single pass tests.
/// As a reference it has the level of a piece that is gone, which draws
/// everywhere.
pub(crate) const IMPOSTER_STENCIL_BITS: u32 = 0xA0;

const INSTANCE_IMPOSTER: EntryName = EntryName("instance_imposter");

/// Whose imposters a game draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImposterForm {
    Reach,
    /// Halo 2 Anniversary's multiplayer too.
    Halo4,
}

impl ImposterForm {
    /// `None`: the game has no imposters.
    pub(crate) fn of(game: GameId) -> Option<Self> {
        match game {
            GameId::HaloReach => Some(Self::Reach),
            GameId::Halo4 | GameId::Halo2Amp => Some(Self::Halo4),
            GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        }
    }

    /// The half of the pattern that a mesh with the same byte leaves.
    pub(crate) fn stipple(self) -> StippleMode {
        match self {
            Self::Reach => StippleMode::Reach { inverted: true },
            Self::Halo4 => StippleMode::Halo4 { inverted: true },
        }
    }
}

/// `alpha` as the games store a fade: cut (`(int)(alpha x 255)`).
pub(crate) fn fade_byte(alpha: f32) -> u8 {
    (alpha.clamp(0.0, 1.0) * 255.0) as u8
}

/// The imposter's alpha beside a piece that draws at `byte`.
fn alpha_beside(byte: u8) -> f32 {
    1.0 - f32::from(byte) / 255.0
}

/// The byte [`alpha_beside`] was given.
fn byte_beside(alpha: f32) -> u8 {
    u8::MAX - (alpha.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// The target set of every imposter of the single pass: the albedo (Reach's
/// shared surface 16, Halo 4's packed one) and the normal, over the depth.
pub(crate) fn single_pass_targets() -> TargetSet {
    TargetSet {
        color: vec![TargetRef::Frame(TargetId::Albedo), TargetRef::Frame(TargetId::Normal)],
        depth: Some(TargetRef::Depth),
        inputs: Vec::new(),
    }
}

/// The BSP's atlas as a card's shader reads it.
pub(super) struct CardAtlas {
    texture: MaterialTexture,
    /// `256 / (tile resolution x tile count)` an axis.
    tile_scale: [f32; 2],
}

impl CardAtlas {
    pub(super) fn on(self, pass: ShaderPass, texture_name: &'static str) -> ShaderPass {
        let [x, y] = self.tile_scale;
        pass.value("k_vs_atlas_tile_texcoord_scalar", UniformValue::Vec4([x, y, 0.0, 0.0])).texture(texture_name, self.texture)
    }
}

/// `shader` on the imposters' vertices, with what both games set alike. The
/// positions are the world's: `compression` names the scale and the offset the
/// shader undoes, which are nothing.
pub(super) fn instance_imposter_pass(
    cx: &MaterialBuild<'_>,
    shader: EngineShaderId,
    [scale, offset]: [&'static str; 2],
) -> Result<ShaderPass, String> {
    Ok(ShaderPass::engine(cx, shader, 0)?
        .entry(INSTANCE_IMPOSTER)
        .layout(imposter_layout().id())
        .value(scale, UniformValue::Vec4([1.0; 4]))
        .value(offset, UniformValue::Vec4([0.0; 4])))
}

/// One placed imposter.
#[derive(Debug, Clone)]
struct Entry {
    /// Its own scene instance.
    slot: u32,
    /// The connect's record without its geometry.
    imposter: InstanceImposter,
    material: MaterialId,
    /// Its triangles, as vertex numbers of the BSP's one buffer.
    indices: IndexRange,
    sphere: BoundingSphere,
    /// The clusters that list its piece.
    clusters: Vec<ClusterReference>,
}

impl Entry {
    fn is_card(&self) -> bool {
        self.imposter.kind == InstanceImposterKind::Card
    }
}

/// The imposters of one BSP.
struct BspImposters {
    bsp: BspIndex,
    /// Into [`InstanceImposters::entries`].
    entries: Range<usize>,
    /// The BSP's instance groups with the connect's distances.
    groups: Vec<InstanceGroup>,
    /// Scene slots replaced by each group, resolved once as the BSP loads.
    group_slots: Vec<Vec<u32>>,
    /// `None`: the BSP has no usable group data.
    query: Option<GroupQuery>,
}

/// What the game's own query of the groups reads.
struct GroupQuery {
    structure: Arc<StructureBspModel>,
    groups: QueriedGroups,
}

enum QueriedGroups {
    Mopps(Arc<InstanceGroupTree>),
    Spheres(Arc<InstanceGroups>),
}

/// How a view reaches an imposter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reached {
    No,
    /// By itself: it shows what its piece leaves.
    Piece,
    /// Its whole group draws as its imposters.
    Group,
}

/// What a view reaches of one BSP.
struct Reach {
    /// By entry of the BSP.
    entries: Vec<Reached>,
    /// Groups that draw as their imposters.
    groups: Vec<u16>,
}

/// The instance imposters of a level: one scene instance each.
pub struct InstanceImposters {
    rules: ImposterRules,
    form: Option<ImposterForm>,
    /// By BSP, then instance: the order of their slots.
    entries: Vec<Entry>,
    /// By BSP; only those with an entry.
    bsps: Vec<BspImposters>,
    /// By scene slot of the structure's pieces: the entry that stands in.
    stands_in: Vec<Option<u32>>,
    /// Original placement layout, retained only for the Reach span census.
    profiled_spans: Vec<ProfiledSpan>,
    profile: bool,
    runs: RunStore,
    /// Reach.
    wetness: ImposterWetness,
    /// No other layer of the process has it: it keeps the revisions of two
    /// levels' index lists apart.
    id: u64,
}

impl InstanceImposters {
    fn empty(rules: ImposterRules) -> Self {
        Self {
            rules,
            form: ImposterForm::of(rules.game),
            entries: Vec::new(),
            bsps: Vec::new(),
            stands_in: Vec::new(),
            profiled_spans: Vec::new(),
            profile: rules.game == GameId::HaloReach && profile_spans(),
            runs: RunStore::default(),
            wetness: ImposterWetness::default(),
            id: next_revision(),
        }
    }

    pub fn build(cx: &LoadCx<'_>, sink: &mut SceneSink, rules: ImposterRules, structure: &StructureLayer) -> Result<Self, LoadError> {
        let mut layer = Self::empty(rules);
        let (Some(form), Some(level)) = (layer.form, cx.level) else { return Ok(layer) };
        let mut bsps: Vec<(&LoadedBsp, &BspInstanceImposters)> =
            level.bsps.iter().filter_map(|bsp| Some((&**bsp, bsp.imposters.as_deref()?))).collect();
        if bsps.is_empty() {
            return Ok(layer);
        }
        bsps.sort_by_key(|(bsp, _)| bsp.index);

        let places = StructurePlaces::of(&structure.origins.instances, &structure.clusters);
        let mut materials = Materials { cx: cx.materials()?, form, made: Vec::new() };
        let mut left_out: BTreeMap<String, usize> = BTreeMap::new();
        let mut unreached = 0;
        for (bsp, found) in bsps {
            let query = group_query(form, bsp, &found.build.groups);
            let mopp_visibility = matches!(&query, Some(GroupQuery { groups: QueriedGroups::Mopps(_), .. }));
            let (placeable, missing) = placeable(&found.build, &bsp.structure.instances, mopp_visibility);
            unreached += missing;
            let mut placed = Vec::with_capacity(placeable.len());
            for imposter in placeable {
                match materials.of(sink, found, imposter) {
                    Ok(material) => placed.push((imposter, material)),
                    Err(why) => *left_out.entry(why).or_default() += 1,
                }
            }
            layer.place(sink, bsp.index, &placed, &places, &found.build.groups, query);
        }
        for (why, count) in left_out {
            cx.note(format!("{count} imposters left out: {why}"));
        }
        if unreached > 0 {
            cx.note(format!("{unreached} imposters left out: their instance group is in no cluster's list"));
        }
        Ok(layer)
    }

    /// Adds `placed`, the imposters of `bsp` by instance, with their materials.
    fn place(
        &mut self,
        sink: &mut SceneSink,
        bsp: BspIndex,
        placed: &[(&InstanceImposter, MaterialId)],
        places: &StructurePlaces,
        groups: &[InstanceGroup],
        query: Option<GroupQuery>,
    ) {
        if placed.is_empty() {
            return;
        }
        let vertex_count: usize = placed.iter().map(|(imposter, _)| imposter.vertices.len()).sum();
        let mut vertices = Vec::with_capacity(vertex_count * IMPOSTER_STRIDE as usize);
        let mut ranges = Vec::with_capacity(placed.len());
        for (imposter, _) in placed {
            ranges.push(((vertices.len() / IMPOSTER_STRIDE as usize) as u32, 0));
            vertices.extend(imposter_vertices(&imposter.vertices));
        }
        let vertices = GeometryBuffer::new(vertices);
        // The Kiva census found too few additional complete runs to pay
        // for sorting in ordinary loads. Keep this a measurement option.
        let order = if self.profile { index_pack_order(placed) } else { None };
        let (shared, ranges) = pack_indices(placed, ranges, order.as_deref());
        let layout = imposter_layout();

        if self.profile {
            let mut sizes = BTreeMap::new();
            for &(imposter, material) in placed {
                if usize::from(imposter.group) < groups.len() {
                    *sizes.entry((imposter.group, index_class(imposter, material))).or_default() += 1;
                }
            }
            let mut original_first = 0;
            for (&(imposter, material), &(_, count)) in placed.iter().zip(&ranges) {
                let group_class_size = sizes.get(&(imposter.group, index_class(imposter, material))).copied().unwrap_or(0);
                self.profiled_spans.push(ProfiledSpan { original_first, group_class_size });
                original_first += count;
            }
        }

        let first_entry = self.entries.len();
        for (&(imposter, material), (first, count)) in placed.iter().zip(ranges) {
            let bounds = Aabb::from_points(imposter.vertices.iter().map(|vertex| vertex.position));
            let indices = IndexRange { first, count, ..shared.clone() };
            let mesh = sink.mesh(MeshDesc::new(
                layout.clone(),
                vertices.clone(),
                indices.clone(),
                vec![MeshPart::new(0, count, material)],
                bounds,
            ));
            let slot = sink.instance(Instance {
                mesh,
                transform: IDENTITY_TRANSFORM,
                lighting: InstanceLighting::None,
                cubemap: None,
                fade: FadeRange::default(),
                cluster: None,
                tags: IMPOSTER_TAGS,
                pick: PickId::NONE,
                object: None,
                parts: PartChoice::All,
                layer: Layer::Imposters,
            });
            let pieces = places.pieces_of(bsp, imposter.instance);
            let entry = self.entries.len() as u32;
            for &piece in pieces {
                let piece = piece as usize;
                if self.stands_in.len() <= piece {
                    self.stands_in.resize(piece + 1, None);
                }
                self.stands_in[piece] = Some(entry);
            }
            let mut clusters: Vec<ClusterReference> = Vec::new();
            for cluster in pieces.iter().flat_map(|piece| places.clusters_of(*piece)) {
                if !clusters.contains(cluster) {
                    clusters.push(*cluster);
                }
            }
            self.entries.push(Entry { slot, imposter: without_geometry(imposter), material, indices, sphere: bounds.sphere(), clusters });
        }
        self.bsps.push(BspImposters {
            bsp,
            entries: first_entry..self.entries.len(),
            groups: groups.to_vec(),
            group_slots: groups.iter().map(|group| {
                group.instances.iter().flat_map(|&member| places.pieces_of(bsp, member)).copied().collect()
            }).collect(),
            query,
        });
    }

    /// Pure: same view, same answer.
    pub fn select(&self, view: &View, visible: &mut VisibleLevel) -> ImposterView {
        let mut out = ImposterView::default();
        if self.entries.is_empty() {
            return out;
        }
        let fades = self.piece_fades(&visible.set);
        let scale = instance_lod_scale(view, self.rules.lod_modifier);
        let frustum = view.frustum();
        let region = visible.walk.as_deref().map(|walk| &walk.region);
        for bsp in &self.bsps {
            let reach = region
                .and_then(|region| self.collected(bsp, region, view, scale))
                .unwrap_or_else(|| self.by_cluster(bsp, region, &frustum, view, scale));
            for (at, reached) in bsp.entries.clone().zip(&reach.entries) {
                let entry = &self.entries[at];
                let piece = match reached {
                    Reached::No => continue,
                    Reached::Group => 0.0,
                    // A piece that is not in the set is out of the picture or
                    // faded away: its distance says which.
                    Reached::Piece => fades[at].unwrap_or_else(|| 1.0 - imposter_alpha(&entry.imposter, None, view.position, scale)),
                };
                let byte = fade_byte(piece);
                if byte < u8::MAX {
                    out.instances.push((entry.slot, alpha_beside(byte)));
                }
            }
            for slots in reach.groups.iter().filter_map(|group| bsp.group_slots.get(usize::from(*group))) {
                out.replaced.extend_from_slice(slots);
            }
        }
        out.replaced.sort_unstable();
        out.replaced.dedup();
        if !out.replaced.is_empty() {
            visible.set.instances.retain(|(slot, _)| out.replaced.binary_search(slot).is_err());
        }
        out
    }

    /// By entry: the fade its piece draws with, the largest where the piece has
    /// several scene instances. `None`: it is not in the set.
    fn piece_fades(&self, set: &VisibleSet) -> Vec<Option<f32>> {
        let mut fades: Vec<Option<f32>> = vec![None; self.entries.len()];
        for &(slot, fade) in &set.instances {
            if let Some(entry) = self.stands_in.get(slot as usize).copied().flatten() {
                let kept = &mut fades[entry as usize];
                *kept = Some(kept.map_or(fade, |other| other.max(fade)));
            }
        }
        fades
    }

    /// What the walk's volumes reach through the instance groups, as the game
    /// asks. `None`: the BSP cannot be asked that way.
    fn collected(&self, bsp: &BspImposters, region: &VisibilityRegion, view: &View, scale: f32) -> Option<Reach> {
        let query = bsp.query.as_ref()?;
        let camera = CollectorView { camera: view.position, distance_scale: scale, flag_mask: self.rules.hidden_groups };
        let CollectedInstances { instances, imposter_groups, errors } = query.ask(bsp.bsp, region, camera);
        if !errors.is_empty() {
            return None;
        }
        let entries = &self.entries[bsp.entries.clone()];
        let mut reached = vec![Reached::No; entries.len()];
        for instance in instances {
            if let Ok(at) = entries.binary_search_by_key(&instance, |entry| entry.imposter.instance) {
                reached[at] = Reached::Piece;
            }
        }
        let groups = if self.rules.per_piece { Vec::new() } else { imposter_groups };
        mark_groups(entries, &groups, &mut reached);
        Some(Reach { entries: reached, groups })
    }

    /// What a view reaches of a BSP that cannot be asked by its groups, and
    /// without a walk (`region` is `None`: every cluster counts as seen).
    fn by_cluster(&self, bsp: &BspImposters, region: Option<&VisibilityRegion>, frustum: &[Plane], view: &View, scale: f32) -> Reach {
        let seen = |entry: &Entry| {
            if !listed_in_clusters(&bsp.groups, entry.imposter.group) {
                return false;
            }
            region.is_none_or(|region| match entry.clusters.as_slice() {
                // The piece has no individual cluster assignment. A camera
                // that reached nothing still draws no imposter.
                [] => !region.clusters.is_empty(),
                clusters => clusters.iter().any(|cluster| region.contains(*cluster)),
            })
        };
        let entries = &self.entries[bsp.entries.clone()];
        let mut reached: Vec<Reached> = entries
            .iter()
            .map(|entry| if seen(entry) && sphere_test(frustum, &entry.sphere) != SphereTest::Outside { Reached::Piece } else { Reached::No })
            .collect();
        let mut groups = Vec::new();
        if !self.rules.per_piece {
            let far = |group: &InstanceGroup| group.cluster_count > 0 && group_draws_as_imposter(group, view.position, scale);
            groups.extend(bsp.groups.iter().enumerate().filter(|(_, group)| far(group)).map(|(index, _)| index as u16));
            let unseen: Vec<bool> = reached.iter().map(|reached| *reached == Reached::No).collect();
            mark_groups(entries, &groups, &mut reached);
            for (reached, unseen) in reached.iter_mut().zip(unseen) {
                if unseen {
                    *reached = Reached::No;
                }
            }
        }
        Reach { entries: reached, groups }
    }

    /// The one stage of the imposters a view shows. `None`: it shows none.
    fn stage(&self, view: &View, shown: &[(u32, f32)], overrides: Option<Arc<DrawOverrides>>) -> Option<StageDesc> {
        let form = self.form?;
        let mut picks: Vec<Pick> = shown
            .iter()
            .filter_map(|&(slot, alpha)| {
                let at = self.entries.binary_search_by_key(&slot, |entry| entry.slot).ok()?;
                let entry = &self.entries[at];
                let byte = byte_beside(alpha);
                // One whose piece is gone draws in the material's own state,
                // over any pattern.
                let reference = if byte == 0 { None } else { Some(fade_reference(form.stipple(), byte, IMPOSTER_STENCIL_BITS)?) };
                Some(Pick { card: entry.is_card(), material: entry.material.0, reference, at, alpha, byte })
            })
            .collect();
        if picks.is_empty() {
            return None;
        }
        picks.sort_unstable_by_key(|pick| (pick.card, pick.material, pick.reference, pick.at));
        let mut runs: Vec<&[Pick]> = picks.chunk_by(|a, b| a.draws_with(b)).collect();

        // Keep the same leaders for resident and copied runs. Different runs
        // of one Reach material have different stipple references, so the
        // planner would not have joined their draws.
        let leaders: Vec<(u32, f32)> = runs.iter().map(|run| (self.entries[run[0].at].slot, run[0].alpha)).collect();
        let mut bytes: Vec<(u32, u8)> =
            runs.iter().filter(|run| run[0].reference.is_some()).map(|run| (self.entries[run[0].at].slot, run[0].byte)).collect();
        bytes.sort_unstable();
        let stipple = (!bytes.is_empty()).then(|| StippleDraw { mode: form.stipple(), bytes: bytes.into() });
        let profile = self.profile;
        if profile {
            self.report_span_eligibility(&runs);
        }
        let indices = self.runs.kept(self.run_revision(&runs), |view| self.run_indices(&mut runs, view));
        if profile {
            indices.report(self.id);
        }
        Some(stage_of(view, leaders, DrawStage {
            stipple, indices: indices.view, mesh_indices: indices.mesh, overrides, ..DrawStage::default()
        }))
    }

    /// Every material once, whole and faded: what a level's first picture has
    /// to have ready. The one buffer of each BSP comes with it.
    fn warm_stage(&self, view: &View) -> Option<StageDesc> {
        let form = self.form?;
        let mut seen = BTreeSet::new();
        let shown: Vec<(u32, f32)> =
            self.entries.iter().filter(|entry| seen.insert(entry.material.0)).map(|entry| (entry.slot, 1.0)).collect();
        // A stage with a stipple prepares the faded state of all it lists.
        let stipple = Some(StippleDraw { mode: form.stipple(), bytes: Arc::default() });
        (!shown.is_empty()).then(|| stage_of(view, shown, DrawStage { stipple, ..DrawStage::default() }))
    }

    /// Changes when the runs hold other imposters.
    fn run_revision(&self, runs: &[&[Pick]]) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.id.hash(&mut hasher);
        for run in runs {
            run.len().hash(&mut hasher);
            for pick in *run {
                pick.at.hash(&mut hasher);
            }
        }
        hasher.finish()
    }

    fn run_indices(&self, runs: &mut Vec<&[Pick]>, mut view: ViewIndices) -> ImposterRuns {
        #[cfg(feature = "test-support")]
        let mut measure = crate::render::render_world::frame_profile::timer();
        let mut mesh = Vec::new();
        let mut count = 0usize;
        // Size the streamed subset only. A resident run may be very large
        // and needs no CPU staging at all.
        runs.retain(|run| {
            let slot = self.entries[run[0].at].slot;
            if self.form == Some(ImposterForm::Reach) && let Some(count) = self.contiguous_count(run) {
                mesh.push((slot, 0, 0..count));
                return false;
            }
            let start = count;
            for pick in *run {
                count += self.entries[pick.at].indices.iter().len();
            }
            view.runs.push((slot, 0, start as u32..count as u32));
            true
        });
        if view.indices.capacity() > count.saturating_mul(2) {
            view.indices = Vec::new();
        }
        view.indices.reserve_exact(count);
        for run in runs.iter() {
            for pick in *run {
                append_indices(&mut view.indices, &self.entries[pick.at].indices);
            }
        }
        debug_assert_eq!(view.indices.len(), count);
        #[cfg(feature = "test-support")]
        {
            static VERIFY: OnceLock<bool> = OnceLock::new();
            if *VERIFY.get_or_init(|| std::env::var_os("BLAM_VERIFY_IMPOSTER_INDICES").is_some()) {
                let expected = runs.iter().flat_map(|run| run.iter()).flat_map(|pick| self.entries[pick.at].indices.iter());
                assert!(expected.eq(view.indices.iter().copied()), "imposter triangle order changed");
            }
        }
        view.runs.sort_unstable_by_key(|(slot, part, _)| (*slot, *part));
        mesh.sort_unstable_by_key(|(slot, part, _)| (*slot, *part));
        #[cfg(feature = "test-support")]
        measure(6);
        ImposterRuns {
            revision: view.revision,
            view: (!view.runs.is_empty()).then(|| Arc::new(view)),
            mesh: (!mesh.is_empty()).then(|| Arc::new(StageMeshIndices(mesh))),
        }
    }

    /// A run can use the leader's backing only when every entry follows it
    /// in the same order without a gap. The shared indices already address
    /// the BSP's vertex buffer; the binder adds the leader's first index.
    fn contiguous_count(&self, run: &[Pick]) -> Option<u32> {
        self.contiguous_count_at(run, |at| self.entries[at].indices.first)
    }

    fn contiguous_count_at(&self, run: &[Pick], first: impl Fn(usize) -> u32) -> Option<u32> {
        let leader = &self.entries[run[0].at].indices;
        let start = first(run[0].at);
        let mut end = start;
        for pick in run {
            let span = &self.entries[pick.at].indices;
            if first(pick.at) != end || span.count == 0 || span.format != leader.format || span.buffer.id() != leader.buffer.id() {
                return None;
            }
            end = end.checked_add(span.count)?;
        }
        let stride = match leader.format {
            IndexFormat::U16 => 2,
            IndexFormat::U32 => 4,
        };
        (u64::from(end) * stride <= leader.buffer.bytes().len() as u64).then_some(end - start)
    }

    fn span_counts(&self, runs: &[&[Pick]], first: impl Fn(usize) -> u32) -> SpanCounts {
        let mut counts = SpanCounts::default();
        for &run in runs {
            if let Some(count) = self.contiguous_count_at(run, &first) {
                counts.material_runs += 1;
                counts.material_bytes += u64::from(count) * 4;
            }
            if run[0].reference.is_some() {
                continue;
            }
            // A whole-state group/class must have every placed member together
            // in the run. This is geometric eligibility, not a visibility decision.
            for span in run.chunk_by(|a, b| (a.card, self.entries[a.at].imposter.group) == (b.card, self.entries[b.at].imposter.group)) {
                if span.len() == self.profiled_spans[span[0].at].group_class_size
                    && let Some(count) = self.contiguous_count_at(span, &first)
                {
                    counts.group_spans += 1;
                    counts.group_bytes += u64::from(count) * 4;
                }
            }
        }
        counts
    }

    fn report_span_eligibility(&self, runs: &[&[Pick]]) {
        let original = self.span_counts(runs, |at| self.profiled_spans[at].original_first);
        let backing = self.span_counts(runs, |at| self.entries[at].indices.first);
        // Like the upload plan, count unpadded u32 bytes. Group subspans can
        // overlap material runs and need not be separate draws.
        eprintln!(
            "imposter_span_eligibility layer={} original_material_runs={} original_material_bytes={} \
             backing_material_runs={} backing_material_bytes={} original_group_spans={} original_group_bytes={} \
             backing_group_spans={} backing_group_bytes={}",
            self.id, original.material_runs, original.material_bytes, backing.material_runs, backing.material_bytes,
            original.group_spans, original.group_bytes, backing.group_spans, backing.group_bytes,
        );
    }
}

/// BSP indices already address the final vertex buffer. Check the slice
/// once per piece instead of decoding every wide index individually.
fn append_indices(out: &mut Vec<u32>, span: &IndexRange) {
    let stride = match span.format { IndexFormat::U16 => 2, IndexFormat::U32 => 4 };
    if let Some(start) = (span.first as usize).checked_mul(stride)
        && let Some(len) = (span.count as usize).checked_mul(stride)
        && let Some(bytes) = span.buffer.bytes().get(start..).and_then(|tail| tail.get(..len))
    {
        if span.format == IndexFormat::U16 {
            out.extend(bytes.as_chunks::<2>().0.iter().map(|&pair| u32::from(u16::from_le_bytes(pair))));
            return;
        }
        if cfg!(target_endian = "little") && let Ok(indices) = bytemuck::try_cast_slice::<u8, u32>(bytes) {
            out.extend_from_slice(indices);
            return;
        }
    }
    out.extend(span.iter());
}

/// The scene slots of the structure are final from the start; the layer's own
/// slots and materials move.
impl LayerOutput for InstanceImposters {
    fn preload_meshes(&self) -> bool {
        // Only Reach can bind resident index runs. The later games build
        // every draw's indices in run_indices; warm their vertices instead.
        self.form != Some(ImposterForm::Halo4)
    }

    fn rebase(&mut self, at: SceneBase) {
        for entry in &mut self.entries {
            entry.slot += at.instance;
            entry.material.0 += at.material;
        }
    }
}

impl FrameFeature<ReachGame> for InstanceImposters {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        let Some(view) = cx.game.reach() else { return };
        if let Some(stage) = self.stage(&cx.input.view, &view.imposters.instances, self.wetness.of(self.rules, cx)) {
            out.push(ReachSlot::Imposters, stage);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        if let Some(stage) = self.warm_stage(&cx.input.view) {
            out.push(ReachSlot::Imposters, stage);
        }
    }
}

impl FrameFeature<Halo4Game> for InstanceImposters {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        let Some(view) = cx.game.halo4() else { return };
        if let Some(stage) = self.stage(&cx.input.view, &view.imposters.instances, None) {
            out.push(Halo4Slot::Imposters, stage);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        if let Some(stage) = self.warm_stage(&cx.input.view) {
            out.push(Halo4Slot::Imposters, stage);
        }
    }
}

/// An imposter that a view draws.
#[derive(Debug, Clone, Copy)]
struct Pick {
    card: bool,
    material: u32,
    /// `None`: it draws whole.
    reference: Option<u32>,
    /// Into [`InstanceImposters::entries`].
    at: usize,
    alpha: f32,
    /// Of its piece.
    byte: u8,
}

impl Pick {
    /// A material belongs to one BSP, so its imposters share their buffer.
    fn draws_with(&self, other: &Pick) -> bool {
        (self.material, self.reference) == (other.material, other.reference)
    }
}

fn index_class(imposter: &InstanceImposter, material: MaterialId) -> (bool, u32) {
    (imposter.kind == InstanceImposterKind::Card, material.0)
}

/// Storage order only. Increasing entry ordinal within a class is the order
/// `stage` picks for every compatible run, regardless of which entries show.
fn index_pack_order(placed: &[(&InstanceImposter, MaterialId)]) -> Option<Vec<usize>> {
    let class = |at: usize| {
        let (imposter, material) = placed[at];
        index_class(imposter, material)
    };
    // A second transition is necessary for any class to recur.
    (1..placed.len()).filter(|&at| class(at) != class(at - 1)).nth(1)?;
    let mut order: Vec<_> = (0..placed.len()).collect();
    order.sort_unstable_by_key(|&at| (class(at), at));
    // Every old within-class neighbor stays adjacent. Keep the old layout
    // if no pair that can draw together gains adjacency.
    order.windows(2).any(|pair| pair[1] != pair[0] + 1 && class(pair[0]) == class(pair[1])).then_some(order)
}

/// One BSP backing, with ranges returned in the unchanged logical entry order.
fn pack_indices(
    placed: &[(&InstanceImposter, MaterialId)],
    mut ranges: Vec<(u32, u32)>,
    order: Option<&[usize]>,
) -> (IndexRange, Vec<(u32, u32)>) {
    let mut indices = Vec::with_capacity(placed.iter().map(|(imposter, _)| imposter.triangles.len() * 3).sum());
    // Each ordinal is visited once. Reuse its temporary vertex base slot
    // for the final index range, including on the unpermuted path.
    for ordinal in 0..placed.len() {
        let at = order.map_or(ordinal, |order| order[ordinal]);
        let first = indices.len() as u32;
        let base = ranges[at].0;
        indices.extend(placed[at].0.triangles.iter().flatten().map(|index| base + index));
        ranges[at] = (first, indices.len() as u32 - first);
    }
    (IndexRange::new(&indices), ranges)
}

/// The stage that draws `shown`, `draw` with what every such stage selects.
fn stage_of(view: &View, shown: Vec<(u32, f32)>, draw: DrawStage) -> StageDesc {
    let visible = VisibleSet::new(shown, Vec::new());
    let draw = DrawStage {
        select: Select { tags: DrawableTags::IMPOSTER, pass: PassFilter::All },
        entry: INSTANCE_IMPOSTER,
        order: DrawOrder::AsListed,
        ..draw
    };
    StageDesc {
        targets: single_pass_targets(),
        view: Some(Arc::new(StageView { view: *view, visible: Some(visible), viewport: None })),
        stencil_reference: IMPOSTER_STENCIL_BITS,
        ..StageDesc::draw(StageId::Imposters, draw)
    }
}

/// How many lists made for a view are kept: those of a few views.
pub(super) const KEPT_LISTS: usize = 8;

struct ProfiledSpan {
    original_first: u32,
    group_class_size: usize,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct SpanCounts {
    material_runs: usize,
    material_bytes: u64,
    group_spans: usize,
    group_bytes: u64,
}

#[derive(Clone)]
struct ImposterRuns {
    revision: u64,
    view: Option<Arc<ViewIndices>>,
    mesh: Option<Arc<StageMeshIndices>>,
}

impl ImposterRuns {
    fn report(&self, layer: u64) {
        let (resident_runs, resident_indices) = self.mesh.as_ref().map_or((0, 0), |mesh| {
            (mesh.0.len(), mesh.0.iter().map(|(_, _, range)| range.len() as u64).sum::<u64>())
        });
        let (streamed_runs, streamed_indices) = self.view.as_ref().map_or((0, 0), |view| (view.runs.len(), view.indices.len() as u64));
        // Compare both paths in the old frame list's u32 units, before padding.
        eprintln!(
            "imposter_spans layer={layer} resident_runs={resident_runs} streamed_runs={streamed_runs} avoided_planned_index_bytes={} planned_streamed_index_bytes={}",
            resident_indices * 4, streamed_indices * 4,
        );
    }
}

fn profile_spans() -> bool {
    static PROFILE: OnceLock<bool> = OnceLock::new();
    *PROFILE.get_or_init(|| std::env::var_os("BLAM_PROFILE_IMPOSTER_SPANS").is_some_and(|value| value == "1"))
}

/// The index lists of the last views, so that a view which still shows the same
/// imposters draws them again without copying a triangle.
#[derive(Default)]
struct RunStore(Mutex<Vec<ImposterRuns>>);

impl RunStore {
    fn kept(&self, revision: u64, make: impl FnOnce(ViewIndices) -> ImposterRuns) -> ImposterRuns {
        let mut kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(at) = kept.iter().position(|runs| runs.revision == revision) {
            let runs = kept.remove(at);
            kept.push(runs.clone());
            return runs;
        }
        // Reuse the evicted vectors only after every outstanding frame
        // releases the view. A fresh Arc prevents a stale ring cache hit.
        let mut view = (kept.len() == KEPT_LISTS).then(|| kept.remove(0))
            .and_then(|old| old.view).and_then(Arc::into_inner).unwrap_or_default();
        view.indices.clear();
        view.runs.clear();
        view.revision = revision;
        let runs = make(view);
        kept.push(runs.clone());
        runs
    }
}

impl GroupQuery {
    fn ask(&self, bsp: BspIndex, region: &VisibilityRegion, view: CollectorView) -> CollectedInstances {
        let rules = match &self.groups {
            QueriedGroups::Mopps(tree) => CollectorRules::Mopp(tree),
            QueriedGroups::Spheres(groups) => CollectorRules::Spheres(groups),
        };
        let mut collector = InstanceCollector::new(&self.structure, rules, view);
        for seen in region.clusters.iter().filter(|seen| seen.cluster.bsp == bsp) {
            let volumes: Vec<Vec<[f32; 4]>> = region
                .cluster_volumes(seen)
                .iter()
                .map(|volume| volume.planes.iter().map(|plane| [plane.i, plane.j, plane.k, plane.d]).collect())
                .collect();
            collector.collect_cluster(seen.cluster.cluster, &volumes);
        }
        collector.finish()
    }
}

fn group_query(form: ImposterForm, bsp: &LoadedBsp, groups: &[InstanceGroup]) -> Option<GroupQuery> {
    let groups = match form {
        ImposterForm::Reach => {
            let tree = bsp.structure.parts.visibility.group_tree.as_ref().filter(|tree| tree.has_instance_groups && !tree.groups.is_empty())?;
            QueriedGroups::Mopps(tree.with_rebuilt_groups(groups))
        }
        ImposterForm::Halo4 => QueriedGroups::Spheres(Arc::clone(bsp.instance_groups.as_ref().filter(|groups| !groups.groups.is_empty())?)),
    };
    Some(GroupQuery { structure: Arc::clone(&bsp.structure), groups })
}

/// Every entry of `groups` is reached with its group.
fn mark_groups(entries: &[Entry], groups: &[u16], reached: &mut [Reached]) {
    let Some(&last) = groups.iter().max() else { return };
    let mut selected = vec![false; usize::from(last) + 1];
    for &group in groups {
        selected[usize::from(group)] = true;
    }
    for (entry, reached) in entries.iter().zip(reached) {
        if selected.get(usize::from(entry.imposter.group)) == Some(&true) {
            *reached = Reached::Group;
        }
    }
}

/// A group past the list has nothing known against it.
fn listed_in_clusters(groups: &[InstanceGroup], group: u16) -> bool {
    groups.get(usize::from(group)).is_none_or(|group| group.cluster_count > 0)
}

/// The imposters of one BSP that a view can show, by instance, and how many
/// were omitted because no cluster lists their group. Reach's MOPP query can
/// reach unlisted groups through raw partial hits (Sapien `0x140A55DBF`), so
/// keep them for the collector to decide.
fn placeable<'a>(build: &'a ImposterBuild, instances: &[InstanceInfo], mopp_visibility: bool) -> (Vec<&'a InstanceImposter>, usize) {
    let hidden = |imposter: &InstanceImposter| instances.get(usize::from(imposter.instance)).is_some_and(|info| CollectorRules::hides(&info.flags));
    let mut found: Vec<&InstanceImposter> =
        build.imposters.iter().filter(|imposter| mopp_visibility || listed_in_clusters(&build.groups, imposter.group)).collect();
    let unreached = build.imposters.len() - found.len();
    found.retain(|imposter| !hidden(imposter) && !imposter.triangles.is_empty());
    found.sort_by_key(|imposter| imposter.instance);
    (found, unreached)
}

fn without_geometry(imposter: &InstanceImposter) -> InstanceImposter {
    InstanceImposter {
        instance: imposter.instance,
        group: imposter.group,
        kind: imposter.kind,
        policy: imposter.policy,
        transition_distance: imposter.transition_distance,
        brightness: imposter.brightness,
        world_center: imposter.world_center,
        world_radius: imposter.world_radius,
        vertices: Vec::new(),
        triangles: Vec::new(),
    }
}

/// Where the structure layer put the pieces.
struct StructurePlaces {
    pieces: BTreeMap<(BspIndex, u16), Vec<u32>>,
    /// By scene slot.
    clusters: BTreeMap<u32, Vec<ClusterReference>>,
}

impl StructurePlaces {
    fn of(origins: &[InstanceOrigin], clusters: &[StructureCluster]) -> Self {
        let mut out = Self { pieces: BTreeMap::new(), clusters: BTreeMap::new() };
        for (slot, origin) in origins.iter().enumerate() {
            match *origin {
                InstanceOrigin::Instance { bsp, index } => out.pieces.entry((bsp, index)).or_default().push(slot as u32),
                InstanceOrigin::Cluster { .. } | InstanceOrigin::Layer { .. } => {}
            }
        }
        for cluster in clusters {
            for &slot in &cluster.instances {
                out.clusters.entry(slot).or_default().push(cluster.cluster);
            }
        }
        out
    }

    fn pieces_of(&self, bsp: BspIndex, instance: u16) -> &[u32] {
        self.pieces.get(&(bsp, instance)).map_or(&[], Vec::as_slice)
    }

    fn clusters_of(&self, slot: u32) -> &[ClusterReference] {
        self.clusters.get(&slot).map_or(&[], Vec::as_slice)
    }
}

/// What the imposters of one material have in common.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MaterialKey {
    bsp: BspIndex,
    card: bool,
    /// Halo 4's polygons: the instance's own brightness, by its bits.
    brightness: Option<u32>,
}

/// One material for each key, made when the first imposter asks.
struct Materials<'a> {
    cx: &'a MaterialBuild<'a>,
    form: ImposterForm,
    made: Vec<(MaterialKey, Result<MaterialId, String>)>,
}

impl Materials<'_> {
    fn of(&mut self, sink: &mut SceneSink, found: &BspInstanceImposters, imposter: &InstanceImposter) -> Result<MaterialId, String> {
        let card = imposter.kind == InstanceImposterKind::Card;
        let of_its_own = self.form == ImposterForm::Halo4 && !card;
        let key = MaterialKey { bsp: found.bsp, card, brightness: of_its_own.then(|| imposter.brightness.to_bits()) };
        if let Some((_, made)) = self.made.iter().find(|(made, _)| *made == key) {
            return made.clone();
        }
        let made = self.pass(found, card, imposter.brightness).map(|passes| sink.material(MaterialEntry { passes, origin: None, wants_scope_camera: false }));
        self.made.push((key, made.clone()));
        made
    }

    fn pass(&self, found: &BspInstanceImposters, card: bool, brightness: f32) -> Result<Arc<ShaderPass>, String> {
        let atlas = if card { Some(self.atlas(found)?) } else { None };
        match self.form {
            ImposterForm::Reach => structure_instance_imposters_reach::imposter_pass(self.cx, atlas),
            ImposterForm::Halo4 => structure_instance_imposters_halo4::imposter_pass(self.cx, brightness, atlas),
        }
    }

    fn atlas(&self, found: &BspInstanceImposters) -> Result<CardAtlas, String> {
        let Some(atlas) = &found.atlas else { return Err("a card in a BSP whose imposter tag names no atlas".to_owned()) };
        let texture = self.cx.textures.bitmap(self.cx.tags, Some(atlas), DefaultImage::White, TextureKind::D2, SamplerState::LINEAR_CLAMP);
        Ok(CardAtlas { texture, tile_scale: found.atlas_tile_scale })
    }
}

#[cfg(test)]
mod tests {
    use blam_sim::structures::structure_instance_group_visibility_reach::{GroupRecord, MoppCode};
    use blam_sim::structures::structure_instance_imposters_reach::ImposterVertex;
    use blam_sim::structures::structures::InstanceFlagsByName;
    use blam_sim::visibility::visibility_collection::VisibleCluster;
    use blam_sim::visibility::visibility_projections_and_volumes::VisibilityVolume;
    use blam_tags::math::RealPoint3d;

    use super::*;
    use crate::render::render_stages::StageKind;

    fn rules(game: GameId) -> ImposterRules {
        let reach = game == GameId::HaloReach;
        ImposterRules { game, per_piece: !reach, exposure_stops: reach, wetness: reach, lod_modifier: 1.0, hidden_groups: 0 }
    }

    #[test]
    fn bulk_indices_preserve_subranges_padding_and_truncation() {
        for indices in [[1, 2, 3, 4, 5], [1, 2, 65_535, 4, u32::MAX]] {
            let backing = IndexRange::new(&indices);
            for first in 0..=6 {
                for count in 0..=7 {
                    let span = IndexRange { first, count, ..backing.clone() };
                    let mut expected = vec![8];
                    expected.extend(span.iter());
                    let mut actual = vec![8];
                    append_indices(&mut actual, &span);
                    assert_eq!(actual, expected);
                }
            }
        }
    }

    #[test]
    fn retired_lists_reuse_storage_but_never_a_live_view_or_its_identity() {
        let store = RunStore::default();
        let make = |mut view: ViewIndices| {
            assert!(view.runs.is_empty() && view.indices.is_empty());
            view.indices.push(view.revision as u32);
            ImposterRuns { revision: view.revision, view: Some(Arc::new(view)), mesh: None }
        };
        let live = store.kept(0, make).view.unwrap();
        let old = store.kept(1, make).view.unwrap();
        let weak = Arc::downgrade(&old);
        let bytes = old.indices.as_ptr();
        drop(old);
        for revision in 2..=KEPT_LISTS {
            store.kept(revision as u64, make);
        }
        let revision = KEPT_LISTS as u64 + 1;
        let reused = store.kept(revision, make).view.unwrap();
        assert_eq!(live.indices, [0]);
        assert_eq!(reused.indices.as_ptr(), bytes);
        assert!(!weak.ptr_eq(&Arc::downgrade(&reused)));
        assert!(Arc::ptr_eq(&reused, &store.kept(revision, |_| unreachable!()).view.unwrap()));
    }

    /// A triangle at the origin that stands in from 100 units on.
    fn imposter(instance: u16, group: u16, kind: InstanceImposterKind) -> InstanceImposter {
        let corner = |position| ImposterVertex { position, color: 0 };
        InstanceImposter {
            instance,
            group,
            kind,
            transition_distance: 100.0,
            world_radius: 1.0,
            vertices: vec![corner([0.0; 3]), corner([1.0, 0.0, 0.0]), corner([0.0, 1.0, 0.0])],
            triangles: vec![[0, 1, 2]],
            ..InstanceImposter::default()
        }
    }

    fn group(instances: &[u16], maximum_imposter_distance: f32) -> InstanceGroup {
        InstanceGroup {
            center: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
            cluster_count: 1,
            maximum_imposter_distance,
            instances: instances.to_vec(),
            ..InstanceGroup::default()
        }
    }

    /// Pieces 0, 1, 2 of BSP 0 in scene slots 10, 11, 12, all of them listed by
    /// cluster 5.
    fn places() -> StructurePlaces {
        let mut origins: Vec<InstanceOrigin> = (0..10).map(|_| InstanceOrigin::Cluster { bsp: 0, cluster: 0 }).collect();
        origins.extend((0..3).map(|index| InstanceOrigin::Instance { bsp: 0, index }));
        let clusters = [StructureCluster { cluster: ClusterReference { bsp: 0, cluster: 5 }, parts: Vec::new(), instances: vec![10, 11, 12] }];
        StructurePlaces::of(&origins, &clusters)
    }

    fn layer(game: GameId, placed: &[(InstanceImposter, u32)], groups: &[InstanceGroup]) -> InstanceImposters {
        fixture(game, placed, groups, false)
    }

    fn fixture(game: GameId, placed: &[(InstanceImposter, u32)], groups: &[InstanceGroup], profile: bool) -> InstanceImposters {
        let mut layer = InstanceImposters::empty(rules(game));
        layer.profile = profile;
        let placed: Vec<_> = placed.iter().map(|(imposter, material)| (imposter, MaterialId(*material))).collect();
        layer.place(&mut SceneSink::default(), 0, &placed, &places(), groups, None);
        layer
    }

    fn seen(instances: &[(u32, f32)]) -> VisibleLevel {
        let mut set = VisibleSet::default();
        set.instances.extend_from_slice(instances);
        VisibleLevel { set, clusters: Vec::new(), start: None, outside: false, overflowed: false, walk: None }
    }

    fn view_at(distance: f32) -> View {
        View { position: [distance, 0.0, 0.0], ..View::default() }
    }

    const POLYGON: InstanceImposterKind = InstanceImposterKind::Polygon;
    const CARD: InstanceImposterKind = InstanceImposterKind::Card;

    /// The imposters' bit is their own, and the other one keeps them out of the
    /// walk and of every stage that does not ask for them.
    #[test]
    fn no_other_stage_draws_an_imposter() {
        assert!(IMPOSTER_TAGS.intersects(DrawableTags::RIG));
        assert_eq!(DrawableTags::NAMED.iter().filter(|named| named.intersects(DrawableTags::IMPOSTER)).count(), 1);
    }

    /// Cluster lists only exclude groups when no MOPP query can reach them.
    /// A hidden piece has no stand-in in either case.
    #[test]
    fn what_no_view_can_reach_is_not_placed() {
        let unlisted = InstanceGroup { cluster_count: 0, ..group(&[0], 0.0) };
        let build = ImposterBuild {
            imposters: vec![imposter(2, 1, POLYGON), imposter(0, 0, POLYGON), imposter(1, 1, POLYGON), imposter(3, 9, POLYGON)],
            groups: vec![unlisted, group(&[1, 2], 0.0)],
            ..ImposterBuild::default()
        };
        let cinema = InstanceFlagsByName { cinema_only: true, ..InstanceFlagsByName::default() };
        let mut instances = vec![InstanceInfo::default(); 4];
        instances[2].flags = cinema;
        let (found, unreached) = placeable(&build, &instances, false);
        assert_eq!(found.iter().map(|imposter| imposter.instance).collect::<Vec<_>>(), [1, 3], "by instance; a group past the list is not held against it");
        assert_eq!(unreached, 1);

        let (found, unreached) = placeable(&build, &instances, true);
        assert_eq!(found.iter().map(|imposter| imposter.instance).collect::<Vec<_>>(), [0, 1, 3]);
        assert_eq!(unreached, 0);
        let placed: Vec<_> = found.into_iter().map(|imposter| (imposter.clone(), 0)).collect();
        let layer = layer(GameId::HaloReach, &placed, &build.groups);
        let fallback = layer.by_cluster(&layer.bsps[0], None, &[], &view_at(200.0), 1.0);
        assert_eq!(fallback.entries, [Reached::No, Reached::Group, Reached::Piece], "retaining a group for the MOPP does not expose it in the fallback");
    }

    /// Past its distance a Reach group gives way at once, whatever the fades of
    /// its pieces say, and those pieces leave the visible set. In Halo 4 each
    /// piece goes by itself.
    #[test]
    fn only_reach_swaps_a_whole_group() {
        let placed = [(imposter(0, 0, POLYGON), 0), (imposter(1, 0, POLYGON), 0)];
        let groups = [group(&[0, 1, 2], 50.0)];
        let visible = [(3, 1.0), (10, 1.0), (11, 0.5), (12, 1.0)];

        let mut level = seen(&visible);
        let far = layer(GameId::HaloReach, &placed, &groups).select(&view_at(60.0), &mut level);
        assert_eq!(far.instances, [(0, 1.0), (1, 1.0)]);
        assert_eq!(far.replaced, [10, 11, 12], "also the piece that has no imposter");
        assert_eq!(level.set.instances, [(3, 1.0)]);

        let mut level = seen(&visible);
        let near = layer(GameId::HaloReach, &placed, &groups).select(&view_at(40.0), &mut level);
        assert_eq!(near.instances, [(1, alpha_beside(127))]);
        assert!(near.replaced.is_empty());
        assert_eq!(level.set.instances, visible);

        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let mut level = seen(&visible);
            let far = layer(game, &placed, &groups).select(&view_at(60.0), &mut level);
            assert_eq!(far.instances, [(1, alpha_beside(127))], "{game:?}");
            assert!(far.replaced.is_empty(), "{game:?}");
            assert_eq!(level.set.instances, visible, "{game:?}");
        }
    }

    #[test]
    fn reach_mopp_and_fallback_use_the_rebuilt_group_cutoff() {
        let leaf = MoppCode { scale: 65_536.0, data: vec![48], ..MoppCode::default() };
        let stored = Arc::new(InstanceGroupTree {
            has_instance_groups: true,
            has_imposters: true,
            groups: vec![GroupRecord {
                radius: 2.0,
                maximum_imposter_distance: 5.0,
                minimum_centrifugal_distance: 1.0,
                members: vec![0],
                ..GroupRecord::default()
            }],
            cluster_mopp: vec![Some(0)],
            cluster_groups: vec![(false, vec![0])],
            cluster_mopps: vec![leaf.clone()],
            group_mopps: vec![leaf],
            ..InstanceGroupTree::default()
        });
        let groups = [InstanceGroup {
            center: RealPoint3d { x: 40.0, y: 0.0, z: 0.0 },
            radius: 6.0,
            minimum_centrifugal_distance: 5.0,
            ..group(&[0], 20.0)
        }];
        let tree = stored.with_rebuilt_groups(&groups);
        assert_eq!(tree.groups[0].radius, 6.0);
        assert_eq!(stored.groups[0].radius, 2.0);
        assert!(Arc::ptr_eq(&tree, &tree.with_rebuilt_groups(&groups)));
        let mut structure = StructureBspModel::empty(GameId::HaloReach, 0);
        structure.instances.push(InstanceInfo::default());
        let mut layer = layer(GameId::HaloReach, &[(imposter(0, 0, POLYGON), 0)], &groups);
        layer.bsps[0].query = Some(GroupQuery { structure: Arc::new(structure), groups: QueriedGroups::Mopps(tree) });
        let bsp = &layer.bsps[0];
        let region = VisibilityRegion {
            clusters: vec![VisibleCluster { cluster: ClusterReference { bsp: 0, cluster: 0 }, first_volume: 0, volume_count: 1 }],
            volumes: vec![VisibilityVolume::default()],
            ..VisibilityRegion::default()
        };

        // The cutoff is at x = 40 + 20 + 5. Retaining any one stale term
        // would make the near view cross it.
        for (x, expected) in [(62.0, Reached::Piece), (66.0, Reached::Group)] {
            let view = view_at(x);
            let mopp = layer.collected(bsp, &region, &view, 1.0).unwrap();
            let fallback = layer.by_cluster(bsp, None, &[], &view, 1.0);
            assert_eq!(mopp.entries, [expected]);
            assert_eq!(fallback.entries, mopp.entries);
            assert_eq!(fallback.groups, mopp.groups);
        }
    }

    /// The piece's byte is cut, and its stand-in gets the same byte back.
    #[test]
    fn a_stand_in_shows_what_its_piece_leaves() {
        assert_eq!(fade_byte(0.999), 254, "cut, not rounded");
        for byte in 0..=u8::MAX {
            assert_eq!(byte_beside(alpha_beside(byte)), byte);
        }
        let one = layer(GameId::Halo4, &[(imposter(0, 0, POLYGON), 0)], &[group(&[0], 0.0)]);
        assert!(one.select(&view_at(10.0), &mut seen(&[(10, 1.0)])).instances.is_empty(), "the piece draws whole");
        assert!(one.select(&view_at(10.0), &mut seen(&[])).instances.is_empty(), "near, and out of the picture");
        assert_eq!(one.select(&view_at(200.0), &mut seen(&[])).instances, [(0, 1.0)], "faded away");
    }

    #[test]
    fn a_walk_shows_the_imposters_of_its_clusters() {
        let layer = layer(GameId::Halo4, &[(imposter(0, 0, POLYGON), 0), (imposter(7, 0, POLYGON), 0)], &[]);
        let region = |clusters: &[u16]| VisibilityRegion {
            clusters: clusters
                .iter()
                .map(|&cluster| VisibleCluster { cluster: ClusterReference { bsp: 0, cluster }, first_volume: 0, volume_count: 0 })
                .collect(),
            ..VisibilityRegion::default()
        };
        let reached = |region: Option<&VisibilityRegion>| layer.by_cluster(&layer.bsps[0], region, &[], &view_at(0.0), 1.0).entries;
        assert_eq!(reached(Some(&region(&[5]))), [Reached::Piece, Reached::Piece]);
        assert_eq!(reached(Some(&region(&[4]))), [Reached::No, Reached::Piece], "the second one's piece is in no cluster");
        assert_eq!(reached(Some(&region(&[]))), [Reached::No, Reached::No], "a lost camera");
        assert_eq!(reached(None), [Reached::Piece, Reached::Piece], "no walk");
    }

    /// Neighbors with one material and one reference are one draw; the cards
    /// come last.
    #[test]
    fn imposters_of_one_look_are_one_draw() {
        let placed = [(imposter(0, 0, POLYGON), 0), (imposter(1, 0, CARD), 1), (imposter(2, 0, POLYGON), 0)];
        let ordinary = layer(GameId::HaloReach, &placed, &[]);
        assert_eq!(ordinary.entries[1].indices.first, 3);
        assert_eq!(ordinary.entries[2].indices.first, 6);
        let layer = fixture(GameId::HaloReach, &placed, &[], true);
        let stage_draw = |shown: &[(u32, f32)]| {
            let stage = layer.stage(&view_at(0.0), shown, None).expect("something shows");
            assert_eq!(stage.stencil_reference, IMPOSTER_STENCIL_BITS);
            let leaders = stage.view.as_ref().and_then(|view| view.visible.as_ref()).map(|set| set.instances.clone()).unwrap_or_default();
            let StageKind::Draw(draw) = stage.kind else { panic!("a draw") };
            (leaders, draw)
        };

        let (leaders, draw) = stage_draw(&[(0, 1.0), (1, 1.0), (2, 1.0)]);
        assert_eq!(leaders, [(0, 1.0), (1, 1.0)]);
        assert!(draw.stipple.is_none(), "whole ones need no pattern");
        assert!(draw.indices.is_none(), "the interleaved card no longer separates the polygons");
        assert_eq!(layer.entries[0].indices.first, 0);
        assert_eq!(layer.entries[1].indices.first, 6);
        assert_eq!(layer.entries[2].indices.first, 3);
        let mesh = draw.mesh_indices.expect("resident runs");
        assert_eq!(mesh.0, [(0, 0, 0..6), (1, 0, 0..3)]);

        let (_, again) = stage_draw(&[(0, 1.0), (1, 1.0), (2, 1.0)]);
        assert!(Arc::ptr_eq(&mesh, &again.mesh_indices.expect("resident runs")));

        // A run spanning two adjacent entries keeps the original leader and
        // extends its mesh range rather than adding a draw.
        let adjacent = [(imposter(0, 0, CARD), 1), (imposter(1, 0, POLYGON), 0), (imposter(2, 0, POLYGON), 0)];
        let adjacent_layer = fixture(GameId::HaloReach, &adjacent, &[], true);
        assert_eq!(adjacent_layer.entries[0].indices.first, 0, "already adjacent classes need no repack");
        let stage = adjacent_layer.stage(&view_at(0.0), &[(1, 1.0), (2, 1.0)], None).unwrap();
        let visible = stage.view.as_ref().and_then(|view| view.visible.as_ref()).unwrap();
        assert_eq!(visible.instances, [(1, 1.0)]);
        let StageKind::Draw(draw) = stage.kind else { panic!("a draw") };
        assert!(draw.indices.is_none());
        assert_eq!(draw.mesh_indices.expect("resident runs").0, [(1, 0, 0..6)]);

        // One that fades leaves the run.
        let (leaders, draw) = stage_draw(&[(0, 1.0), (1, 1.0), (2, alpha_beside(200))]);
        assert_eq!(leaders.iter().map(|(slot, _)| *slot).collect::<Vec<_>>(), [0, 2, 1]);
        assert_eq!(draw.stipple.map(|stipple| stipple.bytes.to_vec()), Some(vec![(2, 200)]));
        assert!(layer.stage(&view_at(0.0), &[], None).is_none());
    }

    #[test]
    fn span_census_compares_the_same_selection_and_requires_a_complete_group_class() {
        let placed = [
            (imposter(0, 0, POLYGON), 0),
            (imposter(1, 0, CARD), 1),
            (imposter(2, 0, POLYGON), 0),
            (imposter(3, 1, POLYGON), 0),
        ];
        let layer = fixture(GameId::HaloReach, &placed, &[group(&[0, 1, 2], 0.0), group(&[3], 0.0)], true);
        let pick = |at, card| Pick { card, material: card as u32, reference: None, at, alpha: 1.0, byte: 0 };
        let polygons = [pick(0, false), pick(2, false), pick(3, false)];
        let cards = [pick(1, true)];
        let whole = [&polygons[..], &cards[..]];
        let original = layer.span_counts(&whole, |at| layer.profiled_spans[at].original_first);
        let packed = layer.span_counts(&whole, |at| layer.entries[at].indices.first);
        assert_eq!(original, SpanCounts { material_runs: 1, material_bytes: 12, group_spans: 2, group_bytes: 24 });
        assert_eq!(packed, SpanCounts { material_runs: 2, material_bytes: 48, group_spans: 3, group_bytes: 48 });

        let partial = [pick(0, false), pick(3, false)];
        assert_eq!(
            layer.span_counts(&[&partial], |at| layer.entries[at].indices.first),
            SpanCounts { material_runs: 0, material_bytes: 0, group_spans: 1, group_bytes: 12 },
        );
    }

    #[test]
    fn packing_keeps_each_entry_and_run_in_primitive_order() {
        let mut placed = [
            (imposter(0, 0, POLYGON), 2),
            (imposter(1, 0, CARD), 3),
            (imposter(2, 1, POLYGON), 1),
            (imposter(3, 0, POLYGON), 2),
            (imposter(4, 1, CARD), 3),
            (imposter(5, 1, POLYGON), 2),
        ];
        placed[0].0.triangles.push([2, 1, 0]);
        placed[3].0.triangles.push([1, 0, 2]);
        let input: Vec<_> = placed.iter().map(|(imposter, material)| (imposter, MaterialId(*material))).collect();
        let order = index_pack_order(&input).unwrap();
        assert_eq!(order, [2, 0, 3, 5, 1, 4]);
        for (last_base, format) in [(15, IndexFormat::U16), (65_536, IndexFormat::U32)] {
            let bases = [0, 3, 6, 9, 12, last_base].map(|base| (base, 0));
            let (original, original_ranges) = pack_indices(&input, bases.to_vec(), None);
            let (packed, packed_ranges) = pack_indices(&input, bases.to_vec(), Some(&order));
            assert_eq!((original.format, packed.format), (format, format));
            assert_eq!(original.buffer.bytes().len(), packed.buffer.bytes().len());
            for ((original_first, original_count), (packed_first, packed_count)) in original_ranges.into_iter().zip(packed_ranges) {
                let before = IndexRange { first: original_first, count: original_count, ..original.clone() };
                let after = IndexRange { first: packed_first, count: packed_count, ..packed.clone() };
                assert!(before.iter().eq(after.iter()));
            }
        }

        let groups = [group(&[0, 1, 3], 0.0), group(&[2, 4, 5], 0.0)];
        let packed = fixture(GameId::HaloReach, &placed, &groups, true);
        let mut original = layer(GameId::HaloReach, &placed, &groups);
        let (backing, ranges) = pack_indices(&input, [0, 3, 6, 9, 12, 15].map(|base| (base, 0)).to_vec(), None);
        for (entry, (first, count)) in original.entries.iter_mut().zip(ranges) {
            entry.indices = IndexRange { first, count, ..backing.clone() };
        }
        let commands = |layer: &InstanceImposters, shown: &[(u32, f32)]| {
            let stage = layer.stage(&view_at(0.0), shown, None).unwrap();
            let leaders = &stage.view.as_ref().unwrap().visible.as_ref().unwrap().instances;
            let StageKind::Draw(draw) = stage.kind else { panic!("a draw") };
            let by_leader = leaders.iter().map(|&(slot, alpha)| {
                let resident = draw.mesh_indices.iter().flat_map(|mesh| &mesh.0).find(|(leader, _, _)| *leader == slot);
                let indices = if let Some((_, _, range)) = resident {
                    let entry = layer.entries.iter().find(|entry| entry.slot == slot).unwrap();
                    let span = IndexRange { first: entry.indices.first + range.start, count: range.end - range.start, ..entry.indices.clone() };
                    span.iter().collect::<Vec<_>>()
                } else {
                    let view = draw.indices.as_ref().unwrap();
                    let (_, _, range) = view.runs.iter().find(|(leader, _, _)| *leader == slot).unwrap();
                    view.indices[range.start as usize..range.end as usize].to_vec()
                };
                (slot, alpha, indices)
            }).collect::<Vec<_>>();
            (by_leader, draw.stipple.map(|stipple| stipple.bytes.to_vec()))
        };
        for visible in 1..(1u32 << placed.len()) {
            for faded in [false, true] {
                let shown: Vec<_> = (0..placed.len() as u32)
                    .filter(|&at| visible & (1 << at) != 0)
                    .map(|at| (at, if faded && at % 2 == 1 { alpha_beside(200) } else { 1.0 }))
                    .collect();
                assert_eq!(commands(&packed, &shown), commands(&original, &shown), "{shown:?}");
            }
        }

        let stage = packed.stage(&view_at(0.0), &[(0, 1.0), (5, 1.0)], None).unwrap();
        let StageKind::Draw(draw) = stage.kind else { panic!("a draw") };
        assert!(draw.mesh_indices.is_none(), "packing must not draw member 3 through the hole");
        assert_eq!(draw.indices.unwrap().indices, [0, 1, 2, 2, 1, 0, 15, 16, 17]);
    }

    /// The layer's own numbers move with it, those of the structure do not.
    #[test]
    fn a_layer_moves_to_its_place_in_the_scene() {
        let mut layer = layer(GameId::HaloReach, &[(imposter(0, 0, POLYGON), 2)], &[]);
        layer.rebase(SceneBase { mesh: 3, material: 40, instance: 100 });
        assert_eq!((layer.entries[0].slot, layer.entries[0].material), (100, MaterialId(42)));
        let shown = layer.select(&view_at(10.0), &mut seen(&[(10, 0.0)]));
        assert_eq!(shown.instances, [(100, 1.0)]);
        assert!(layer.stage(&view_at(10.0), &shown.instances, None).is_some());
    }
}
