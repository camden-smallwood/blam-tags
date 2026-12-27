//! The draw plan: from a frame's stages, what its view sees and the instance
//! table to a list of draws, on the CPU alone.
//!
//! A stage names the parts it wants by tag and kind and the entry their
//! materials answer to; its [`DrawOrder`] is a rule of the game. The plan finds
//! the parts, asks each material once for its pass (`ResolvedPasses` keeps
//! the answers from frame to frame), puts the parts in order, gives each fade
//! its stencil reference and joins what one draw can hold.
//!
//! Parallel work is cut into chunks of 256 visible instances, and then by stage.
//! Results are joined by index, so a frame's plan is the same on any number of
//! threads. No order here comes from a hash map: they are only looked up.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Weak};

use blam_shade::engine_constants::ViewHeader;
use blam_shade::interface::BlockLifetime;
use blam_sim::render::render_primitive_halo2::{LAST_SORT_LAYER, TransparentNode, transparent_order};
use blam_sim::render::render_view::{View, posed_on};
use blam_sim::scenario::scenario_level_assembly_halo1::{Halo1TransparentKey, halo1_transparent_order, halo1_z_sort};
use blam_tags::game::GameId;
use blam_tags::math::RealPlane3d;
use blam_tags::math::matrix_math::{transform_point, transform_vector};
use blam_tags::math::real_math::{dot, length, unit_or_unchanged};
use blam_tags::sort::crt_qsort;

use crate::effects::effect_feed::{EffectStage, EffectStageDraw};
use crate::main::load_pool::LoadPool;
use crate::rasterizer::rasterizer_states::{BlendKey, CullKey, PassState, PipelineKey, StencilKey, TargetSetId, VertexLayoutId};
use crate::rasterizer::rasterizer_stencil_modes::{OdstStencilMode, StencilMode, fade_reference};
use crate::rasterizer::rasterizer_stipple_odst::{STIPPLE, STIPPLE_REFERENCE};
use crate::render::render::{pipeline_key, read_only_state};
use crate::render::render_frame_graph::{GraphCaps, PlannedReads, declares_sample, target_sets};
use crate::render_methods::engine_rows::view_texture_targets;
use blam_sim::render_methods::render_method_forms::ExternTexture;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_instance::{DrawableTags, Instance, PartChoice};
use crate::render::render_mesh::{CePartLink, MeshDesc, MeshEntry, MeshId, MeshPart, PartKind, SortPlane};
use crate::render::render_sort::{SortKey, back_to_front_split};
use crate::render::render_stages::{CopyWhen, DrawOrder, DrawStage, FrameDesc, HdrFormat, StageDesc, StageKind, StippleMode, TargetRef, ViewIndices};
use crate::render::render_visibility::VisibleSet;
use crate::render::studio_camouflage::goes_with_copy;
use crate::render_methods::gen3_entries::without_transfer;
use crate::render::render_world::{LevelAssets, WorldId, WorldRef};
use crate::render::views::render_view_frame::{FramePacket, ViewFrame};
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialId, MaterialPasses, MaterialSort, Pass, PassRef, Sharing, SortLayer, VertexKind,
};

/// Visible instances that one worker looks through at a time.
const CHUNK: usize = 256;

/// Instances looked at, over all stages, below which threads cost more than
/// they save.
const PARALLEL_FROM: usize = 16_384;

/// The entry of Halo CE's see-through surfaces that draw when they are
/// submitted (decals): the game never puts them in its sorted list.
const HALO1_IMMEDIATE: EntryName = EntryName("ce structure immediate");

/// The sort layers that stand for the first two rules of Halo CE's sort
/// (tag_test `0x83D720`): shaders with `draw before water`, then water.
const HALO1_DRAW_BEFORE_WATER: SortLayer = SortLayer(0);
const HALO1_WATER: SortLayer = SortLayer(1);

/// A mixed transparent list puts the sky model behind the world. Fog is
/// also tagged SKY but keeps its distance.
const SKY_SORT_OFFSET: f32 = 100_000.0;

/// The part flags an instance keeps in the high bits of the stencil when a
/// stand-in or a single pass draws it (Reach's 160, the high half of Halo 4's
/// 0xAF).
const INSTANCE_BITS: u32 = 0xA0;

/// The bit of a Reach stage's reference that says it draws in a single pass.
const REACH_SINGLE_PASS: u32 = 0x80;

/// A fade between shown and gone, for the frame that only loads.
const HALF_FADED: u8 = 128;

/// One instance of a draw: its slot in the instance table and its fade.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DrawInstance {
    pub slot: u32,
    pub fade: f32,
}

/// Every mesh draw of a frame. `stages`: one for each stage of the frame, empty
/// for those that draw no meshes.
pub(crate) struct FramePlan {
    pub stages: Vec<PlannedStage>,
    pub instances: Vec<DrawInstance>,
    pub indices: FrameIndices,
}

/// Draw ranges use one address space, but do not need a second, contiguous
/// copy on the CPU. Only the upload ring needs those bytes side by side.
#[derive(Default)]
pub(crate) struct FrameIndices {
    parts: Vec<IndexPart>,
    len: usize,
}

enum IndexPart {
    View(Arc<ViewIndices>),
    Effect(Arc<EffectStage>),
    Stage(Vec<u32>),
}

impl FrameIndices {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn parts(&self) -> impl Iterator<Item = &[u32]> {
        self.parts.iter().map(|part| match part {
            IndexPart::View(view) => view.indices.as_slice(),
            IndexPart::Effect(batch) => batch.indices.as_slice(),
            IndexPart::Stage(indices) => indices.as_slice(),
        })
    }

    /// Keep a large, unchanged view list in its existing ring slot. Small
    /// lists stay with the batch to avoid extra index-buffer switches.
    pub fn largest_view(&self) -> Option<(usize, Range<u32>, &Arc<ViewIndices>)> {
        let mut start = 0;
        let mut best = None;
        let mut largest = 16 * 1024;
        for (i, part) in self.parts.iter().enumerate() {
            let len = match part {
                IndexPart::View(view) => {
                    let len = view.indices.len();
                    if len >= largest {
                        largest = len;
                        best = Some((i, start as u32..(start + len) as u32, view));
                    }
                    len
                }
                IndexPart::Stage(list) => list.len(),
                IndexPart::Effect(batch) => batch.indices.len(),
            };
            start += len;
        }
        best
    }

    pub(super) fn view(&mut self, view: &Arc<ViewIndices>) -> u32 {
        let mut start = 0;
        for part in &self.parts {
            match part {
                IndexPart::View(known) if Arc::ptr_eq(known, view) => return start as u32,
                IndexPart::View(known) => start += known.indices.len(),
                IndexPart::Effect(batch) => start += batch.indices.len(),
                IndexPart::Stage(indices) => start += indices.len(),
            }
        }
        self.len += view.indices.len();
        self.parts.push(IndexPart::View(Arc::clone(view)));
        start as u32
    }

    fn append(&mut self, other: Self) {
        self.len += other.len;
        if self.parts.is_empty() {
            self.parts = other.parts;
        } else {
            self.parts.extend(other.parts);
        }
    }

    pub(super) fn extend_from_slice(&mut self, indices: &[u32]) {
        if !matches!(self.parts.last(), Some(IndexPart::Stage(_))) {
            self.parts.push(IndexPart::Stage(Vec::new()));
        }
        let Some(IndexPart::Stage(out)) = self.parts.last_mut() else { unreachable!() };
        out.extend_from_slice(indices);
        self.len += indices.len();
    }

    /// Unpadded CPU index bytes by origin, before the ring write.
    pub fn source_bytes(&self) -> [u64; 3] {
        let mut bytes = [0; 3];
        for part in &self.parts {
            match part {
                IndexPart::View(view) => bytes[0] += view.indices.len() as u64 * 4,
                IndexPart::Effect(batch) => bytes[1] += batch.indices.len() as u64 * 4,
                IndexPart::Stage(indices) => bytes[2] += indices.len() as u64 * 4,
            }
        }
        bytes
    }

    #[cfg(test)]
    pub fn flatten(&self) -> Vec<u32> {
        self.parts().flatten().copied().collect()
    }
}

impl FramePlan {
    /// What the frame graph has to know of the draws. `empty` says of every
    /// stage whether it has no draw here; only for a draw stage does that mean
    /// that it does nothing.
    pub fn reads(&self, recipe: &FrameDesc) -> PlannedReads {
        let mut planned = PlannedReads::default();
        debug_assert_eq!(self.stages.len(), recipe.stages.len());
        for (stage, desc) in self.stages.iter().zip(&recipe.stages) {
            let mut reads: Vec<TargetRef> = Vec::new();
            for target in stage.draws.iter().flat_map(|draw| draw.pass.reads.iter()) {
                if !reads.contains(target) {
                    reads.push(*target);
                }
            }
            // A view's texture is the first of its targets that the frame has
            // (`engine_rows::view_texture`), the scene copy where the pass
            // makes it; it counts where the stage names it (a CE mirror's
            // picture in a frame that has the mirror).
            for draw in &stage.draws {
                for &role in draw.pass.view_reads.iter() {
                    let has = |id: &&TargetId| recipe.targets.iter().any(|target| target.id == **id);
                    let Some(&id) = view_texture_targets(role).iter().find(has) else { continue };
                    let target = match draw.pass.frame_copy {
                        Some(copy) if id == TargetId::Behind => copy,
                        Some(_) | None => TargetRef::Frame(id),
                    };
                    if !reads.contains(&target) && declares_sample(desc, target) {
                        reads.push(target);
                    }
                }
            }
            // A stage may put a frame texture over a kit bitmap. The
            // material's load-time image list cannot see that substitution.
            if !stage.draws.is_empty() && let StageKind::Draw(draw) = &desc.kind
                && let Some(overrides) = &draw.overrides
            {
                for (slot, _, texture) in &overrides.textures {
                    let Some(target @ TargetRef::Frame(_)) = texture.frame_target() else { continue };
                    if !reads.contains(&target) && slot.is_none_or(|slot| stage.draws.iter().any(|draw| {
                        self.instances[draw.instances.start as usize..draw.instances.end as usize].iter().any(|row| row.slot == slot)
                    })) {
                        reads.push(target);
                    }
                }
            }
            reads.sort_unstable();
            planned.reads.push(reads);
            planned.empty.push(stage.draws.is_empty());
            planned.copy_masks.push(stage.draws.iter().fold(0, |bits, draw| bits | draw.copy_before));
        }
        planned
    }
}

#[derive(Default)]
pub(crate) struct PlannedStage {
    pub draws: Vec<PlannedDraw>,
    /// At this draw boundary, execute group `index` before continuing.
    pub(super) groups: Vec<(usize, usize)>,
}

pub(crate) struct PlannedDraw {
    pub mesh: MeshId,
    pub part: u16,
    pub material: MaterialId,
    pub pass: Arc<ResolvedPass>,
    /// Into [`FramePlan::instances`]; more than one: merged.
    pub instances: Range<u32>,
    /// `MeshPart::instances`: this range of the mesh's own instance stream;
    /// `instances` is one element then, for all of them.
    pub stream: Option<Range<u32>>,
    pub indices: PlannedIndices,
    /// The reference of a fade. `None`: the material's own, else the stage's.
    pub stencil: Option<u32>,
    /// Bit `i`: carry out `DrawStage::copy_before[i]` before this draw.
    pub copy_before: u8,
    pub effect: Option<EffectAt>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct EffectAt {
    batch: usize,
    draw: usize,
}

impl EffectAt {
    pub fn get(self, stage: &DrawStage) -> Option<(&EffectStage, &EffectStageDraw)> {
        let batch = stage.effects.get(self.batch)?;
        Some((batch, batch.draws.get(self.draw)?))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PlannedIndices {
    /// Relative to `IndexRange::first`: the part's own, `DrawOverrides::indices`
    /// or `MaterialPasses::live_indices`.
    Mesh(Range<u32>),
    /// Into [`FramePlan::indices`]: runs made for this view ([`ViewIndices`]:
    /// Halo CE's surfaces, imposters).
    Frame(Range<u32>),
}

/// What is asked of a material once per entry, vertex kind, target set and
/// override, for as long as its revision stays.
pub(crate) struct ResolvedPass {
    pub entry: EntryName,
    pub pass: PassRef,
    pub key: PipelineKey,
    pub facts: EntryFacts,
    /// Sizes by [`BlockLifetime`]. Our own WGSL has no interface to ask: its
    /// view block is the header alone, and the sizes of its other blocks come
    /// with their bytes.
    pub blocks: [Option<u32>; 4],
    /// `Frame` targets its textures name. A material lists its textures for all
    /// of its entries together, so this is empty where it has several: a target
    /// that only another entry samples would be an error of this stage.
    pub reads: Arc<[TargetRef]>,
    /// The view's textures this entry binds ([`MaterialPasses::view_inputs`]):
    /// a frame target sampled where the frame has it and the stage declares it.
    pub view_reads: Arc<[ExternTexture]>,
    /// Destination selected by this stage for the material's scene copy.
    pub frame_copy: Option<TargetRef>,
    ce_writer: bool,
}

/// The state a pass draws in, beside its own or the stage's override.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Variant {
    Own,
    /// Its stencil tests a fade's pattern.
    Pattern(StencilMode),
    /// ODST's pattern draw before the part's own: the entry is that of the part.
    PrePass,
}

/// What a stage asks of every material it draws.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Question {
    entry: EntryName,
    targets: TargetSetId,
    state_override: Option<PassState>,
    read_only: bool,
    variant: Variant,
    copies: [Option<TargetRef>; 3],
    group_background: Option<TargetRef>,
    counted: Option<Counted>,
    /// [`DrawStage::back_faces`].
    back_faces: bool,
    /// [`DrawStage::without_transfer`].
    without_transfer: bool,
}

/// What a stage does to the coverage of an object alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Counted {
    /// Draws into the light. `packed`: which has no alpha in the game.
    Light { packed: bool },
    /// Active camouflage into the light.
    Camouflage { packed: bool },
    /// What the camouflage lets through of the backdrop.
    Through,
    /// What the surfaces that multiply leave of the backdrop.
    Kept,
}

impl Counted {
    fn of(recipe: &FrameDesc, desc: &StageDesc) -> Option<Self> {
        if !recipe.coverage {
            return None;
        }
        let packed = recipe.hdr == HdrFormat::Wide;
        match (desc.id, desc.targets.color.first()) {
            (StageId::CamoBackdrop, _) => Some(Self::Through),
            (StageId::BackdropKept, _) => Some(Self::Kept),
            (StageId::Camo, Some(TargetRef::Hdr)) => Some(Self::Camouflage { packed }),
            (_, Some(TargetRef::Hdr)) => Some(Self::Light { packed }),
            _ => None,
        }
    }

    /// `None`: the pass draws nothing in the stage.
    fn state(self, state: PassState) -> Option<PassState> {
        match self {
            Self::Light { packed } => Some(state.counting_coverage(packed)),
            Self::Camouflage { packed } => Some(state.counting_from_nothing(packed)),
            Self::Through => Some(state.letting_through()),
            Self::Kept => state.keeping_backdrop(),
        }
    }
}

fn copy_index(when: CopyWhen) -> usize {
    match when {
        CopyWhen::EachDraw => 0,
        CopyWhen::EachGroup => 1,
        CopyWhen::Once => 2,
    }
}

/// Whether a pass tests its fade against the screen's pattern on its own
/// account, without the stage saying so.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FadeTest {
    None,
    /// Halo 3's stencil mode 16.
    Halo3,
    /// Halo 4's and Halo 2 Anniversary's stencil mode 16.
    Halo4,
}

/// A material's answer to one question, for one vertex kind.
struct Answer {
    pass: Arc<ResolvedPass>,
    /// Equal for equal pipelines.
    pipeline: u32,
    fades: FadeTest,
}

/// What is known of one material.
struct Answers {
    revision: u64,
    sort: MaterialSort,
    /// Worked out with the first question.
    about: Option<About>,
    /// Sorted by [`ask`].
    known: Vec<(u32, Option<Answer>)>,
}

/// What a material says of itself, whatever the question.
struct About {
    /// [`ResolvedPass::reads`].
    reads: Arc<[TargetRef]>,
    /// It has a pass for [`HALO1_IMMEDIATE`].
    at_once: bool,
}

impl Answers {
    fn new(entry: &MaterialEntry, revision: u64) -> Self {
        Self { revision, sort: entry.passes.sort(), about: None, known: Vec::new() }
    }

    /// `None`: not asked yet.
    fn answer(&self, question: u32, kind: VertexKind) -> Option<&Option<Answer>> {
        let at = self.known.binary_search_by_key(&ask(question, kind), |(ask, _)| *ask).ok()?;
        Some(&self.known[at].1)
    }

    /// The first pass of `kinds` that reads the mesh's vertices.
    fn find(&self, question: u32, kinds: &[VertexKind], layouts: MeshLayouts) -> Option<&Answer> {
        kinds.iter().find_map(|&kind| self.answer(question, kind)?.as_ref().filter(|answer| layouts.fit(kind, answer)))
    }

    /// Adds to `requests` what [`Self::find`] still lacks for these arguments.
    fn unanswered(&self, material: MaterialId, question: u32, kinds: &[VertexKind], layouts: MeshLayouts, requests: &mut Vec<Request>) {
        for &kind in kinds {
            match self.answer(question, kind) {
                Some(Some(answer)) if layouts.fit(kind, answer) => return,
                Some(Some(_) | None) => {}
                None => {
                    let request = Request { material, question, kind };
                    if requests.last() != Some(&request) {
                        requests.push(request);
                    }
                }
            }
        }
    }
}

/// The vertex layouts a mesh is drawn in.
#[derive(Clone, Copy)]
struct MeshLayouts {
    own: VertexLayoutId,
    /// While its face moves ([`MeshDesc::blendshaped_layout_id`]).
    blendshaped: Option<VertexLayoutId>,
}

impl MeshLayouts {
    fn of(mesh: &MeshDesc) -> Self {
        Self { own: mesh.layout_id(), blendshaped: mesh.blendshaped_layout_id() }
    }

    /// Whether a pass that a material gave for `kind` reads the mesh.
    fn fit(self, kind: VertexKind, answer: &Answer) -> bool {
        let wanted = match kind {
            VertexKind::World | VertexKind::Rigid | VertexKind::Skinned => Some(self.own),
            VertexKind::SkinnedBlendshaped => self.blendshaped,
        };
        wanted == Some(answer.pass.pass.layout)
    }
}

/// A question to a material that has not answered it yet.
#[derive(Clone, Copy, PartialEq)]
struct Request {
    material: MaterialId,
    question: u32,
    kind: VertexKind,
}

/// A question and a vertex kind as one number.
fn ask(question: u32, kind: VertexKind) -> u32 {
    question * 4
        + match kind {
            VertexKind::World => 0,
            VertexKind::Rigid => 1,
            VertexKind::Skinned => 2,
            VertexKind::SkinnedBlendshaped => 3,
        }
}

/// The materials' answers, by material, entry and vertex kind: one per view,
/// kept from frame to frame. A material that changed (another revision) is
/// asked again.
#[derive(Default)]
pub(crate) struct ResolvedPasses {
    world: Option<WorldId>,
    /// The mesh list that `layouts` was made from. Weak: a list that is gone
    /// must go, and while this is held its address is not given to another.
    meshes: Weak<Vec<MeshEntry>>,
    layouts: Vec<MeshLayouts>,
    questions: HashMap<Question, u32>,
    asked: Vec<Question>,
    pipelines: HashMap<PipelineKey, u32>,
    materials: Vec<Answers>,
}

impl ResolvedPasses {
    pub fn new() -> Self {
        Self::default()
    }

    /// Lets go of what another world or an edit made out of date.
    fn begin(&mut self, world: WorldId, assets: &LevelAssets) {
        if self.world != Some(world) {
            *self = Self { world: Some(world), ..Self::default() };
        }
        if !std::ptr::eq(self.meshes.as_ptr(), Arc::as_ptr(&assets.meshes)) {
            self.layouts = assets.meshes.iter().map(|mesh| MeshLayouts::of(&mesh.desc)).collect();
            self.meshes = Arc::downgrade(&assets.meshes);
        }
        self.materials.truncate(assets.materials.len());
        for (at, entry) in assets.materials.iter().enumerate() {
            let revision = entry.passes.revision();
            match self.materials.get_mut(at) {
                Some(row) if row.revision == revision => {}
                Some(row) => *row = Answers::new(entry, revision),
                None => self.materials.push(Answers::new(entry, revision)),
            }
        }
    }

    fn question(&mut self, question: Question) -> u32 {
        if let Some(known) = self.questions.get(&question) {
            return *known;
        }
        let next = self.asked.len() as u32;
        self.asked.push(question.clone());
        self.questions.insert(question, next);
        next
    }

    /// What a stage asks, by number.
    fn asks(&mut self, recipe: &FrameDesc, desc: &StageDesc, draw: &DrawStage, targets: TargetSetId) -> Asks {
        let counted = Counted::of(recipe, desc);
        let mut copies = [None; 3];
        for copy in &draw.copy_before {
            copies[copy_index(copy.when)] = Some(copy.to);
        }
        let group_background = desc.reads.iter().find_map(|(id, _)| (*id == TargetRef::Frame(TargetId::HologramBackground)).then_some(*id));
        let mut ask = |variant| {
            self.question(Question {
                entry: draw.entry,
                targets,
                state_override: draw.state_override.clone(),
                read_only: desc.depth_read_only,
                variant,
                copies,
                group_background,
                counted,
                back_faces: draw.back_faces,
                without_transfer: draw.without_transfer,
            })
        };
        let whole = ask(Variant::Own);
        let mode = draw.stipple.as_ref().map(|stipple| stipple.mode);
        Asks {
            whole,
            faded: mode.map(|mode| ask(Variant::Pattern(pattern_of(mode)))),
            pre_pass: mode.filter(|mode| *mode == StippleMode::OdstPairs).map(|_| ask(Variant::PrePass)),
        }
    }

    /// Asks a material what `request` says, unless it was asked before.
    fn resolve(&mut self, assets: &LevelAssets, request: Request) {
        let Self { asked, pipelines, materials, .. } = self;
        let at = request.material.0 as usize;
        let (Some(entry), Some(row), Some(question)) = (assets.materials.get(at), materials.get_mut(at), asked.get(request.question as usize)) else {
            return;
        };
        let ask = ask(request.question, request.kind);
        let Err(place) = row.known.binary_search_by_key(&ask, |(ask, _)| *ask) else { return };
        let about = row.about.get_or_insert_with(|| About::of(&*entry.passes));
        let answer = pass_and_state(&*entry.passes, question, request.kind).map(|(entry_name, pass, state)| {
            let key = pipeline_key(&pass, question.targets, Some(&state));
            let next = pipelines.len() as u32;
            let pipeline = *pipelines.entry(key.clone()).or_insert(next);
            let facts = entry.passes.facts(entry_name);
            let frame_copy = question.group_background.or_else(|| facts.copies_frame.and_then(|when| question.copies[copy_index(when)]));
            let mut reads = frame_copy.map_or_else(|| Arc::clone(&about.reads), |copy| {
                let mut reads: Vec<_> = about.reads.iter().map(|&id| if id == TargetRef::Frame(TargetId::Behind) { copy } else { id }).collect();
                if !reads.contains(&copy) {
                    reads.push(copy);
                }
                reads.into()
            });
            entry.passes.frame_inputs(entry_name, &mut |target| {
                if !reads.contains(&target) {
                    reads = reads.iter().copied().chain([target]).collect();
                }
            });
            let mut view_reads: Vec<ExternTexture> = Vec::new();
            entry.passes.view_inputs(entry_name, &mut |role| {
                if !view_reads.contains(&role) && !view_texture_targets(role).is_empty() {
                    view_reads.push(role);
                }
            });
            let ce_writer = assets.game == Some(GameId::HaloCe) && entry.passes.may_write_ce_carry(entry_name);
            let resolved = ResolvedPass {
                entry: entry_name, key, facts, blocks: block_sizes(&pass), pass, reads, view_reads: view_reads.into(), frame_copy, ce_writer,
            };
            Answer { pass: Arc::new(resolved), pipeline, fades: fade_test(state.stencil) }
        });
        row.known.insert(place, (ask, answer));
    }

    /// Whether the material's surfaces draw when they are submitted.
    fn draws_at_once(&self, material: MaterialId) -> bool {
        self.materials.get(material.0 as usize).and_then(|row| row.about.as_ref()).is_some_and(|about| about.at_once)
    }
}

/// The pass that answers `question`, the entry it was asked by, and the state
/// it draws in.
fn pass_and_state(passes: &dyn MaterialPasses, question: &Question, kind: VertexKind) -> Option<(EntryName, PassRef, PassState)> {
    // The PRT switch off: a part with transfer answers by its entry without it.
    let without = question.without_transfer.then(|| without_transfer(question.entry)).flatten();
    let (asked, pass) = match without.and_then(|entry| Some((entry, passes.pass(entry, kind)?))) {
        Some(found) => found,
        None => (question.entry, passes.pass(question.entry, kind)?),
    };
    let mut state = question.state_override.clone().unwrap_or_else(|| pass.state.clone());
    // Render Backfaces lifts only the view's own culling, never a stage's.
    if question.back_faces && question.state_override.is_none() && state.cull == CullKey::BACK && passes.culls_by_frame(asked) {
        state.cull = CullKey::NONE;
    }
    if passes.two_sided() {
        state.cull = CullKey::NONE;
    }
    let (entry, pass) = match question.variant {
        Variant::Own => (asked, pass),
        Variant::Pattern(mode) => {
            state.stencil = mode.key();
            (asked, pass)
        }
        Variant::PrePass => {
            let pattern = passes.pass(STIPPLE, kind)?;
            if pattern.layout != pass.layout {
                return None;
            }
            // The pair must cover the same pixels and let the same fragments
            // pass the depth test, and it writes depth alike: the game turns
            // off nothing but the color writes for the first draw (ODST Sapien
            // 0x1408E4B20).
            state = PassState {
                blend: pattern.state.blend,
                stencil: StencilMode::Odst(OdstStencilMode::StipplePrePass).key(),
                write_mask: [0; 4],
                ..state
            };
            (STIPPLE, pattern)
        }
    };
    if question.read_only {
        state = read_only_state(state);
    }
    if let Some(counted) = question.counted {
        state = counted.state(state)?;
    }
    Some((entry, pass, state))
}

fn block_sizes(pass: &Pass) -> [Option<u32>; 4] {
    match &pass.interface {
        Some(interface) => std::array::from_fn(|at| interface.blocks[at].as_ref().map(|block| block.size)),
        None => {
            let mut sizes = [None; 4];
            sizes[BlockLifetime::View as usize] = Some(std::mem::size_of::<ViewHeader>() as u32);
            sizes
        }
    }
}

impl About {
    fn of(passes: &dyn MaterialPasses) -> Self {
        let mut first = None;
        let (mut several, mut at_once) = (false, false);
        passes.passes(&mut |entry, _, _| {
            several |= *first.get_or_insert(entry) != entry;
            at_once |= entry == HALO1_IMMEDIATE;
        });
        let mut targets: Vec<TargetRef> = Vec::new();
        // Only the one entry's: a queue's wrapper of an object material keeps
        // `h2 transparent` but wraps the active camo pass, whose frame copy
        // that entry neither reads nor copies.
        if let Some(entry) = first.filter(|_| !several) {
            passes.entry_images(entry, &mut |texture, _| {
                if let Some(target @ TargetRef::Frame(_)) = texture.frame_target()
                    && !targets.contains(&target)
                {
                    targets.push(target);
                }
            });
        }
        Self { reads: targets.into(), at_once }
    }
}

/// Which game's fade `stencil` tests. A state made read-only still tests it.
fn fade_test(stencil: StencilKey) -> FadeTest {
    if stencil == StencilKey::NONE {
        return FadeTest::None;
    }
    let own = stencil.state();
    let tests = |mode: StencilMode| {
        let mode = mode.key().state();
        own.front.compare == mode.front.compare && own.read_mask == mode.read_mask
    };
    if tests(StencilMode::Halo3) {
        FadeTest::Halo3
    } else if tests(StencilMode::Halo4(16)) {
        FadeTest::Halo4
    } else {
        FadeTest::None
    }
}

/// The stencil mode that a faded part of the stage draws in.
fn pattern_of(mode: StippleMode) -> StencilMode {
    match mode {
        StippleMode::Halo3 => StencilMode::Halo3,
        StippleMode::OdstPairs => StencilMode::Odst(OdstStencilMode::ObjectStipple),
        StippleMode::Reach { inverted } => StencilMode::Reach(if inverted { 20 } else { 16 }),
        StippleMode::Halo4 { inverted } => StencilMode::Halo4(if inverted { 20 } else { 16 }),
    }
}

/// Whether the stage draws stand-ins, which show what the mesh's byte leaves.
fn inverted(mode: StippleMode) -> bool {
    match mode {
        StippleMode::Halo3 | StippleMode::OdstPairs => false,
        StippleMode::Reach { inverted } | StippleMode::Halo4 { inverted } => inverted,
    }
}

/// The stencil bits that a fade of `mode` keeps beside its level.
///
/// Reach's opaque passes draw a placed instance with nothing but its level,
/// and with 160 in a single pass; the object bit of the stage's reference is
/// for objects (static lighting walk 0x140B64AE0 to 0x140BD2BD0).
fn pattern_bits(mode: StippleMode, stage: u32, tags: DrawableTags) -> u32 {
    if inverted(mode) {
        return INSTANCE_BITS;
    }
    match mode {
        StippleMode::Halo3 | StippleMode::OdstPairs | StippleMode::Halo4 { .. } => stage,
        StippleMode::Reach { .. } => {
            if tags.intersects(DrawableTags::OBJECT) || stage & REACH_SINGLE_PASS != 0 {
                stage
            } else {
                0
            }
        }
    }
}

/// The stencil bit of an object's pixels in Halo 3, ODST and Reach.
pub(crate) const OBJECT_BIT: u32 = 0x20;
/// The one beside it on a [`DrawableTags::SCOPE_TARGET`]: every part of such an
/// object has flag bit 4 (Halo 3 Sapien `0x1408608F0`, ODST `0x1408D5760`),
/// which the draw puts here (`0x14085DD90`, `0x1408D2880`; Reach `0x140BD2BD0`).
const SCOPE_TARGET_BIT: u32 = 0x40;

/// The reference of a stage for an instance of `tags`.
fn object_bits(stage: u32, tags: DrawableTags) -> u32 {
    if stage & OBJECT_BIT != 0 && tags.intersects(DrawableTags::SCOPE_TARGET) { stage | SCOPE_TARGET_BIT } else { stage }
}

/// `alpha` as the games store it: cut, not rounded (Reach 0x140A54EA0).
fn fade_byte(alpha: f32) -> u8 {
    (alpha.clamp(0.0, 1.0) * 255.0) as u8
}

/// The numbers of a stage's questions.
#[derive(Clone, Copy)]
struct Asks {
    whole: u32,
    /// For a part that the stage's stipple fades.
    faded: Option<u32>,
    /// ODST's draw before a faded part's own.
    pre_pass: Option<u32>,
}

/// One stage that draws meshes.
struct Stage<'a> {
    /// In the frame's list.
    index: usize,
    desc: &'a StageDesc,
    draw: &'a DrawStage,
    view: &'a View,
    visible: &'a VisibleSet,
    asks: Asks,
    effect_question: Option<u32>,
}

/// How a stage's stipple shows a part.
enum Shown {
    Nothing,
    Whole,
    Faded(u8),
}

impl Stage<'_> {
    /// The instance's byte. `None`: this stage does not fade it.
    fn byte_of(&self, slot: u32) -> Option<u8> {
        let bytes = &self.draw.stipple.as_ref()?.bytes;
        let at = bytes.binary_search_by_key(&slot, |(slot, _)| *slot).ok()?;
        Some(bytes[at].1)
    }

    /// See-through parts get no pattern: their byte says only whether they draw
    /// (Reach 0x140B62780 sets stencil mode 0 for them). A stand-in's byte is
    /// that of the mesh it replaces, so at 0 it draws whole.
    fn shown(&self, byte: Option<u8>, kind: PartKind) -> Shown {
        let (Some(byte), Some(stipple)) = (byte, &self.draw.stipple) else { return Shown::Whole };
        if inverted(stipple.mode) {
            return Shown::Faded(byte);
        }
        if byte == 0 {
            return Shown::Nothing;
        }
        if kind != PartKind::Opaque {
            return Shown::Whole;
        }
        match stipple.mode {
            // ODST's mode 23, no stipple: the part's own state.
            StippleMode::OdstPairs if byte == u8::MAX => Shown::Whole,
            StippleMode::Halo3 | StippleMode::OdstPairs | StippleMode::Reach { .. } | StippleMode::Halo4 { .. } => Shown::Faded(byte),
        }
    }
}

/// A stage's view and visible set: its own where it has them, else the frame's.
fn stage_view<'a>(desc: &'a StageDesc, frame: &'a ViewFrame) -> (&'a View, &'a VisibleSet) {
    match &desc.view {
        Some(own) => (&own.view, own.visible.as_ref().unwrap_or(&frame.visible.set)),
        None => (&frame.view, &frame.visible.set),
    }
}

/// The vertex kinds an instance's material is asked for, in turn. An object's
/// mesh with several nodes is posed; what else hangs on an object (its
/// particles) can have its vertices in the world.
///
/// `moves`: the mesh is a face that an animation moves in this frame. The game
/// then draws it with other vertices in every pass (Halo 4 Sapien
/// 0x140C7CF10). A shader of our own has no such pass, and gets the face
/// already moved (`render_facial::vertices`).
fn vertex_kinds(instance: &Instance, mesh: &MeshDesc, moves: bool) -> &'static [VertexKind] {
    if moves {
        &[VertexKind::SkinnedBlendshaped, VertexKind::Skinned, VertexKind::Rigid, VertexKind::World]
    } else if instance.tags.intersects(DrawableTags::OBJECT) || instance.object.is_some() {
        if mesh.nodes.len() > 1 {
            &[VertexKind::Skinned, VertexKind::Rigid, VertexKind::World]
        } else {
            &[VertexKind::Rigid, VertexKind::Skinned, VertexKind::World]
        }
    } else if instance.tags.intersects(DrawableTags::INSTANCE) {
        &[VertexKind::Rigid]
    } else {
        &[VertexKind::World]
    }
}

/// Whether `ViewFrame::only` leaves the instance out: it belongs to an object
/// that is not selected. The sky's objects stay.
pub(super) fn left_out(only: Option<&[u32]>, instance: &Instance, slot: u32) -> bool {
    instance.object.is_some()
        && !instance.tags.intersects(DrawableTags::SKY)
        && only.is_some_and(|slots| slots.binary_search(&slot).is_err())
}

/// A part in view that a stage selects, whether or not its material has a pass
/// for it.
#[derive(Clone, Copy)]
struct Found {
    slot: u32,
    fade: f32,
    mesh: MeshId,
    part: u16,
    material: MaterialId,
    /// In `ViewIndices::runs`: these indices in place of the part's.
    run: Option<u32>,
    /// The stage's stipple fades it by this byte.
    byte: Option<u8>,
    /// Its face moves in this frame.
    moves: bool,
    effect: Option<EffectAt>,
}

/// A part with its pass.
struct Item<'a> {
    /// In the stage's list of found parts.
    at: usize,
    found: Found,
    answer: &'a Answer,
    pre_pass: Option<&'a Answer>,
    /// Of its whole draw, also while it fades: an order by pipeline does not
    /// change when a fade begins, or surfaces at one depth would change places.
    pipeline: u32,
    sort: MaterialSort,
}

/// What one worker looks through.
struct Chunk {
    stage: usize,
    walk: Walk,
}

enum Walk {
    /// The stage's runs of structure: what the view sees of it is what has a
    /// run (Halo CE).
    Runs,
    /// These of the visible instances.
    Instances(Range<usize>),
    Effects,
}

#[derive(Default)]
struct Gathered {
    found: Vec<Found>,
    requests: Vec<Request>,
}

/// What a stage draws, before its places in the plan's lists are known.
#[derive(Default)]
struct Drawn {
    draws: Vec<PlannedDraw>,
    groups: Vec<(usize, usize)>,
    /// `PlannedDraw::instances` counts from the first of these.
    instances: Vec<DrawInstance>,
    /// `PlannedIndices::Frame` counts through the stage's [`ViewIndices`] and
    /// then on through these.
    indices: FrameIndices,
}

/// An object, or an instance that belongs to none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Owner {
    Object(u32),
    Slot(u32),
}

/// The frame's mesh draws. `sets`: the formats each stage draws into, by stage
/// index.
pub(crate) fn plan(packet: &FramePacket, frame: &ViewFrame, sets: &[TargetSetId], passes: &mut ResolvedPasses, pool: &LoadPool) -> FramePlan {
    let world = WorldRef { assets: &packet.assets, instances: &packet.instances, objects: &packet.objects };
    let warm = packet.warm.as_ref().is_some_and(|warm| std::ptr::eq(&warm.frame, frame));
    let looked_at: usize = frame
        .stages
        .stages
        .iter()
        .filter(|desc| matches!(desc.kind, StageKind::Draw(_)))
        .map(|desc| stage_view(desc, frame).1.instances.len())
        .sum();
    if looked_at < PARALLEL_FROM {
        plan_recipe(world, frame, &frame.stages, warm, sets, passes, None)
    } else {
        plan_on(world, frame, warm, sets, passes, pool)
    }
}

/// Plan the sorted groups as ordinary stages, then splice them into the
/// recipe where the same sort that orders the parts placed their nodes.
pub(crate) fn plan_with_groups(
    packet: &FramePacket, frame: &ViewFrame, caps: &GraphCaps, passes: &mut ResolvedPasses, pool: &LoadPool,
) -> (FramePlan, Option<FrameDesc>, Vec<TargetSetId>) {
    let base = &frame.stages;
    let groups_of = |stage: &StageDesc| matches!(&stage.kind, StageKind::Draw(draw) if !draw.sorted_groups.is_empty());
    if !base.stages.iter().any(groups_of) {
        let sets = target_sets(base, caps);
        return (plan(packet, frame, &sets, passes, pool), None, sets);
    }
    let mut recipe = base.clone();
    let mut groups = Vec::with_capacity(base.stages.len());
    for stage in &base.stages {
        let mut ranges = Vec::new();
        if let StageKind::Draw(draw) = &stage.kind {
            for group in draw.sorted_groups.iter() {
                let first = recipe.stages.len();
                recipe.stages.extend(group.stages.iter().cloned());
                ranges.push(first..recipe.stages.len());
            }
        }
        groups.push(ranges);
    }
    let sets = target_sets(&recipe, caps);
    let world = WorldRef { assets: &packet.assets, instances: &packet.instances, objects: &packet.objects };
    let warm = packet.warm.as_ref().is_some_and(|warm| std::ptr::eq(&warm.frame, frame));
    let mut plan = plan_recipe(world, frame, &recipe, warm, &sets, passes, Some(pool));
    let (stages, planned) = splice_groups(std::mem::take(&mut recipe.stages), std::mem::take(&mut plan.stages), groups);
    recipe.stages = stages;
    plan.stages = planned;
    let sets = target_sets(&recipe, caps);
    (plan, Some(recipe), sets)
}

/// `stages` and their plan `planned` with the groups of each list spliced in
/// where the list's sort drew them. `groups`: for each list, the ranges of its
/// groups' stages, which follow the lists in `stages`.
pub(super) fn splice_groups(
    stages: Vec<StageDesc>, mut planned: Vec<PlannedStage>, groups: Vec<Vec<Range<usize>>>,
) -> (Vec<StageDesc>, Vec<PlannedStage>) {
    let mut recipes: Vec<_> = stages.into_iter().map(Some).collect();
    let mut out = Vec::with_capacity(recipes.len());
    let mut plan = Vec::with_capacity(recipes.len());
    for (at, groups) in groups.into_iter().enumerate() {
        let Some(mut stage) = recipes[at].take() else { continue };
        let PlannedStage { draws, groups: boundaries } = std::mem::take(&mut planned[at]);
        if boundaries.is_empty() {
            out.push(stage);
            plan.push(PlannedStage { draws, ..PlannedStage::default() });
            continue;
        }
        if let StageKind::Draw(draw) = &mut stage.kind {
            draw.sorted_groups = Arc::default();
        }
        let mut children: Vec<Vec<usize>> = groups.into_iter().map(|range| range.collect()).collect();
        list_copies_with_first_group(&recipes, &mut children, boundaries[0].1);
        let mut draws = draws.into_iter();
        let mut previous = 0;
        for (boundary, group) in boundaries {
            let before: Vec<_> = draws.by_ref().take(boundary - previous).collect();
            if !before.is_empty() || stage.clear.is_some() {
                out.push(stage.clone());
                plan.push(PlannedStage { draws: before, ..PlannedStage::default() });
                stage.clear = None;
            }
            for &child in &children[group] {
                if let Some(desc) = recipes[child].take() {
                    out.push(desc);
                    plan.push(std::mem::take(&mut planned[child]));
                }
            }
            previous = boundary;
        }
        if draws.len() != 0 {
            out.push(stage);
            plan.push(PlannedStage { draws: draws.collect(), ..PlannedStage::default() });
        }
    }
    (out, plan)
}

/// A copy of the picture that leads one group of a list alone, and that the
/// list's other groups read, is the list's: it is made at the first group the
/// sort reaches, whichever that is. Halo 3 and ODST resolve the picture behind
/// camouflage once, at the first camouflage element of the see-through sort
/// (Halo 3 Sapien `0x14084BDD0`, armed at the start of the list by
/// `0x14084BDA0`); the layers and planes of the sort may put any camouflaged
/// object first. A copy that leads every group (Halo CE's) stays with each.
/// What an object page lays after the copy for its backdrop goes with it
/// ([`goes_with_copy`]). `first`: the group drawn first.
fn list_copies_with_first_group(recipes: &[Option<StageDesc>], children: &mut [Vec<usize>], first: usize) {
    let copy_to = |child: usize| match recipes[child].as_ref().map(|stage| &stage.kind) {
        Some(StageKind::Copy { to, .. }) => Some(*to),
        _ => None,
    };
    let reads = |child: usize, target: TargetRef| recipes[child].as_ref().is_some_and(|stage| stage.reads.iter().any(|(read, _)| *read == target));
    for group in 0..children.len() {
        if group == first {
            continue;
        }
        let Some(&lead) = children[group].first() else { continue };
        let Some(target) = copy_to(lead) else { continue };
        let (mut led_elsewhere, mut read_elsewhere) = (false, false);
        for (other, stages) in children.iter().enumerate() {
            if other != group {
                led_elsewhere |= stages.first().is_some_and(|&child| copy_to(child) == Some(target));
                read_elsewhere |= stages.iter().any(|&child| reads(child, target));
            }
        }
        if !led_elsewhere && read_elsewhere {
            let mut taken = 1;
            while children[group].get(taken).is_some_and(|&child| recipes[child].as_ref().is_some_and(goes_with_copy)) {
                taken += 1;
            }
            let moved: Vec<usize> = children[group].drain(..taken).collect();
            let rest = std::mem::replace(&mut children[first], moved);
            children[first].extend(rest);
        }
    }
}

/// [`plan`] on all of `pool`. `warm`: the frame is only loaded, so what draws
/// nothing at this moment stays in, and a fade's passes are asked for before
/// anything fades.
pub(super) fn plan_on(
    world: WorldRef<'_>,
    frame: &ViewFrame,
    warm: bool,
    sets: &[TargetSetId],
    passes: &mut ResolvedPasses,
    pool: &LoadPool,
) -> FramePlan {
    plan_recipe(world, frame, &frame.stages, warm, sets, passes, Some(pool))
}

fn plan_recipe(
    world: WorldRef<'_>, frame: &ViewFrame, recipe: &FrameDesc, warm: bool,
    sets: &[TargetSetId], passes: &mut ResolvedPasses, pool: Option<&LoadPool>,
) -> FramePlan {
    passes.begin(frame.world, world.assets);
    let stages: Vec<Stage<'_>> = recipe
        .stages
        .iter()
        .enumerate()
        .filter_map(|(index, desc)| match &desc.kind {
            StageKind::Draw(draw) => {
                let (view, visible) = stage_view(desc, frame);
                let asks = passes.asks(recipe, desc, draw, *sets.get(index)?);
                // A stage drawn again into what is kept of an object page's
                // backdrop asks its particles as the stage it copies did.
                let effect_question = (!draw.effects.is_empty() && matches!(desc.id, StageId::Transparents | StageId::BackdropKept)
                    && draw.entry != crate::render::render_transparents::TRANSPARENT_ENTRY).then(|| {
                    let effect_stage = DrawStage { entry: crate::render::render_transparents::TRANSPARENT_ENTRY, ..draw.clone() };
                    passes.asks(recipe, desc, &effect_stage, sets[index]).whole
                });
                Some(Stage { index, desc, draw, view, visible, asks, effect_question })
            }
            StageKind::FullScreen(_) | StageKind::Copy { .. } | StageKind::Clear | StageKind::Hook(_) => None,
        })
        .collect();
    let separate_sky = stages.iter().any(|stage| stage.desc.id == StageId::SkyTransparents);
    let planner = Planner { world, frame, warm, separate_sky };

    let Some(pool) = pool.filter(|pool| pool.threads() > 1) else {
        let mut out = Gathered::default();
        let found: Vec<_> = stages.iter().map(|stage| {
            if stage.draw.indices.is_some() {
                planner.gather(passes, stage, &Walk::Runs, &mut out);
            }
            planner.gather(passes, stage, &Walk::Instances(0..stage.visible.instances.len()), &mut out);
            if !stage.draw.effects.is_empty() {
                planner.gather(passes, stage, &Walk::Effects, &mut out);
            }
            std::mem::take(&mut out.found)
        }).collect();
        // Gather against the old answers, just as the parallel workers do.
        // Resolving one stage early could suppress a later vertex-kind request.
        for request in out.requests {
            passes.resolve(world.assets, request);
        }
        let drawn = stages.iter().zip(found).map(|(stage, found)| planner.draws(passes, stage, &found)).collect();
        return join(recipe.stages.len(), &stages, drawn);
    };

    let mut chunks = Vec::new();
    for (at, stage) in stages.iter().enumerate() {
        if stage.draw.indices.is_some() {
            chunks.push(Chunk { stage: at, walk: Walk::Runs });
        }
        let count = stage.visible.instances.len();
        chunks.extend((0..count).step_by(CHUNK).map(|start| Chunk { stage: at, walk: Walk::Instances(start..count.min(start + CHUNK)) }));
        if !stage.draw.effects.is_empty() {
            chunks.push(Chunk { stage: at, walk: Walk::Effects });
        }
    }
    let gathered = {
        let passes = &*passes;
        pool.map(&chunks, |chunk| {
            let mut out = Gathered::default();
            planner.gather(passes, &stages[chunk.stage], &chunk.walk, &mut out);
            out
        })
    };
    let mut found: Vec<Vec<Found>> = stages.iter().map(|_| Vec::new()).collect();
    for (chunk, mut gathered) in chunks.iter().zip(gathered) {
        let stage = &mut found[chunk.stage];
        // A stage with one nonempty chunk can use that chunk's buffer directly.
        if stage.is_empty() {
            *stage = gathered.found;
        } else {
            stage.append(&mut gathered.found);
        }
        for request in gathered.requests {
            passes.resolve(world.assets, request);
        }
    }

    let work: Vec<(&Stage<'_>, Vec<Found>)> = stages.iter().zip(found).collect();
    let drawn = {
        let passes = &*passes;
        pool.map(&work, |(stage, found)| planner.draws(passes, stage, found))
    };
    join(recipe.stages.len(), &stages, drawn)
}

/// The stages' draws in one plan. A view's index list goes in once, whatever
/// the number of stages that draw from it.
fn join(count: usize, stages: &[Stage<'_>], drawn: Vec<Drawn>) -> FramePlan {
    let instances = drawn.iter().map(|stage| stage.instances.len()).sum();
    let mut plan = FramePlan {
        stages: std::iter::repeat_with(PlannedStage::default).take(count).collect(),
        instances: Vec::with_capacity(instances),
        indices: FrameIndices::default(),
    };
    for (stage, mut drawn) in stages.iter().zip(drawn) {
        let first_instance = plan.instances.len() as u32;
        plan.instances.append(&mut drawn.instances);
        let own = view_indices(stage.draw).len() as u32;
        let takes_the_views = |draw: &PlannedDraw| matches!(&draw.indices, PlannedIndices::Frame(range) if range.start < own);
        let of_view = match &stage.draw.indices {
            Some(indices) if drawn.draws.iter().any(takes_the_views) => plan.indices.view(indices),
            Some(_) | None => 0,
        };
        let of_stage = plan.indices.len() as u32;
        plan.indices.append(drawn.indices);
        for draw in &mut drawn.draws {
            draw.instances = draw.instances.start + first_instance..draw.instances.end + first_instance;
            if let PlannedIndices::Frame(range) = &mut draw.indices {
                *range = if range.start < own {
                    range.start + of_view..range.end + of_view
                } else {
                    range.start - own + of_stage..range.end - own + of_stage
                };
            }
        }
        plan.stages[stage.index].draws = drawn.draws;
        plan.stages[stage.index].groups = drawn.groups;
    }
    plan
}

/// The index list a stage's runs lie in.
fn view_indices(draw: &DrawStage) -> &[u32] {
    match &draw.indices {
        Some(view) => &view.indices,
        None => &[],
    }
}

/// What every worker reads.
struct Planner<'a> {
    world: WorldRef<'a>,
    frame: &'a ViewFrame,
    warm: bool,
    separate_sky: bool,
}

impl<'a> Planner<'a> {
    /// The parts of a chunk that the stage selects, in the order they are
    /// listed, and what their materials still have to say.
    fn gather(&self, passes: &ResolvedPasses, stage: &Stage<'_>, walk: &Walk, out: &mut Gathered) {
        match walk {
            Walk::Runs => {
                let runs = stage.draw.indices.iter().flat_map(|view| view.runs.iter().enumerate());
                for (run, (slot, part, _)) in runs {
                    if let Some((instance, mesh)) = self.instance(stage, *slot)
                        && instance.tags == DrawableTags::STRUCTURE
                    {
                        self.part(passes, stage, Placed { slot: *slot, fade: 1.0, instance, mesh }, *part, Some(run), out);
                    }
                }
            }
            Walk::Instances(range) => {
                for &(slot, fade) in &stage.visible.instances[range.clone()] {
                    if let Some((instance, mesh)) = self.instance(stage, slot) {
                        self.parts(passes, stage, Placed { slot, fade, instance, mesh }, out);
                    }
                }
            }
            Walk::Effects => {
                for (batch, effects) in stage.draw.effects.iter().enumerate() {
                    for (draw, record) in effects.draws.iter().enumerate() {
                        if record.indices.is_empty() || record.indices.end as usize > effects.indices.len() {
                            continue;
                        }
                        let slot = record.instance;
                        if slot as usize >= self.world.instances.len() {
                            continue;
                        }
                        let instance = self.world.instance(slot);
                        let Some(mesh) = self.world.assets.meshes.get(instance.mesh.0 as usize) else { continue };
                        let Some(part) = mesh.desc.parts.first() else { continue };
                        self.add(passes, stage, instance, &mesh.desc, Found {
                            slot, fade: 1.0, mesh: instance.mesh, part: 0, material: part.material,
                            run: None, byte: None, moves: false, effect: Some(EffectAt { batch, draw }),
                        }, out);
                    }
                }
            }
        }
    }

    /// The instance in `slot` and its mesh, if the stage takes it.
    fn instance(&self, stage: &Stage<'_>, slot: u32) -> Option<(&'a Instance, &'a MeshDesc)> {
        let world = self.world;
        if slot as usize >= world.instances.len() {
            return None;
        }
        let instance = world.instance(slot);
        if !instance.tags.intersects(stage.draw.select.tags) || left_out(self.frame.only.as_deref(), instance, slot) {
            return None;
        }
        // H3 and ODST mark sky scenery as OBJECT for the opaque passes.
        // A separate sky sort already submitted those blended parts. Fog
        // sheets use SKY for visibility alone and belong in the scene sort.
        if self.separate_sky && stage.desc.id == StageId::Transparents
            && instance.tags == DrawableTags::SKY.union(DrawableTags::OBJECT)
        {
            return None;
        }
        // It can be shown again in the next frame, so a loading one asks for it.
        if !self.warm && world.object_of(slot).is_some_and(|object| !object.shown) {
            return None;
        }
        Some((instance, &world.assets.meshes.get(instance.mesh.0 as usize)?.desc))
    }

    /// The parts of one visible instance: what the stage lists wins, then the
    /// view's choice, then the instance's own.
    fn parts(&self, passes: &ResolvedPasses, stage: &Stage<'_>, placed: Placed<'_>, out: &mut Gathered) {
        // Pure structure is submitted only by Walk::Runs, even if there was
        // no run for this slot. Instance part choices do not apply there.
        if stage.draw.indices.is_some() && placed.instance.tags == DrawableTags::STRUCTURE {
            return;
        }
        let listed = stage.draw.parts.as_ref().and_then(|parts| {
            let at = parts.0.binary_search_by_key(&placed.slot, |(slot, _)| *slot).ok()?;
            Some(&parts.0[at].1)
        });
        let chosen: Option<&[u16]> = match listed.or_else(|| stage.visible.parts_of(placed.slot)) {
            Some(parts) => Some(parts),
            None => match &placed.instance.parts {
                PartChoice::All => None,
                PartChoice::Some(parts) => Some(parts),
                PartChoice::None => Some(&[]),
            },
        };
        if let Some(view) = &stage.draw.indices {
            // The view's own index list says which of the parts it sees.
            let first = view.runs.partition_point(|(slot, _, _)| *slot < placed.slot);
            let tail = &view.runs[first..];
            if tail.first().is_some_and(|(slot, _, _)| *slot == placed.slot) {
                for (at, (_, part, _)) in tail.iter().take_while(|(slot, _, _)| *slot == placed.slot).enumerate() {
                    if chosen.is_none_or(|chosen| chosen.contains(part)) {
                        self.part(passes, stage, placed, *part, Some(first + at), out);
                    }
                }
                return;
            }
        }
        match chosen {
            Some(chosen) => chosen.iter().for_each(|part| self.part(passes, stage, placed, *part, None, out)),
            None => (0..placed.mesh.parts.len()).for_each(|part| self.part(passes, stage, placed, part as u16, None, out)),
        }
    }

    fn part(&self, passes: &ResolvedPasses, stage: &Stage<'_>, placed: Placed<'_>, part: u16, run: Option<usize>, out: &mut Gathered) {
        let Placed { slot, fade, instance, mesh } = placed;
        let Some(desc) = mesh.parts.get(usize::from(part)) else { return };
        if !stage.draw.select.pass.admits(desc.kind) {
            return;
        }
        if let (Some(run), Some(view)) = (run, &stage.draw.indices) {
            let range = &view.runs[run].2;
            if range.is_empty() || range.end as usize > view.indices.len() {
                return;
            }
        }
        let found = Found {
            slot, fade, mesh: instance.mesh, part, material: desc.material, run: run.map(|run| run as u32), byte: None,
            moves: !self.warm && super::render_facial::sample(self.world, mesh, slot).is_some(), effect: None,
        };
        let mut add = |found| self.add(passes, stage, instance, mesh, found, out);
        if self.warm {
            // A face at rest can move in any later frame.
            for moves in [false, true].into_iter().take(if mesh.facial.is_some() { 2 } else { 1 }) {
                add(Found { moves, ..found });
                if stage.asks.faded.is_some() && desc.kind == PartKind::Opaque {
                    add(Found { byte: Some(HALF_FADED), moves, ..found });
                }
            }
            return;
        }
        match stage.shown(stage.byte_of(slot), desc.kind) {
            Shown::Nothing => {}
            Shown::Whole => add(found),
            Shown::Faded(byte) => add(Found { byte: Some(byte), ..found }),
        }
    }

    fn add(&self, passes: &ResolvedPasses, stage: &Stage<'_>, instance: &Instance, mesh: &MeshDesc, found: Found, out: &mut Gathered) {
        if let Some(row) = passes.materials.get(found.material.0 as usize) {
            let kinds = vertex_kinds(instance, mesh, found.moves);
            let layouts = passes.layouts[found.mesh.0 as usize];
            let mut ask = |question| row.unanswered(found.material, question, kinds, layouts, &mut out.requests);
            ask(stage.asks.whole);
            if found.effect.is_some() {
                stage.effect_question.into_iter().for_each(&mut ask);
            }
            if found.byte.is_some() {
                stage.asks.faded.into_iter().for_each(&mut ask);
                stage.asks.pre_pass.into_iter().for_each(&mut ask);
            }
        }
        // Missing materials still take up space in the game's queues.
        out.found.push(found);
    }

    fn mesh(&self, found: &Found) -> &'a MeshDesc {
        &self.world.mesh(found.mesh).desc
    }

    /// The draws of one stage, in order. Every material has answered.
    fn draws(&self, passes: &ResolvedPasses, stage: &Stage<'_>, found: &[Found]) -> Drawn {
        if found.is_empty() && stage.draw.sorted_groups.is_empty() {
            return Drawn::default();
        }
        let mut copy_masks = [0; 3];
        for (at, copy) in stage.draw.copy_before.iter().take(8).enumerate() {
            copy_masks[copy_index(copy.when)] |= 1u8 << at;
        }
        let mut emitter = Emitter {
            planner: self, stage, out: Drawn::default(), group: None, copied_once: false, copy_masks,
            effect_indices: vec![None; stage.draw.effects.len()],
        };
        // Warming sees all clusters at once. A part beyond a live queue's
        // capacity here can be the first visible part on a later turn.
        if self.warm || stage.draw.order == DrawOrder::AsListed {
            for (at, &found) in found.iter().enumerate() {
                if let Some(item) = self.item(passes, stage, found, at) {
                    emitter.draw(&item);
                }
            }
        } else {
            self.draw_ordered(passes, stage, found, &mut emitter);
        }
        if self.warm {
            for group in 0..stage.draw.sorted_groups.len() {
                emitter.group_boundary(group);
            }
        }
        emitter.out
    }

    fn draw_ordered(&self, passes: &ResolvedPasses, stage: &Stage<'_>, found: &[Found], emitter: &mut Emitter<'_>) {
        let item = |at| self.item(passes, stage, found[at], at);
        let items: Vec<Item<'_>> = match stage.draw.order {
            DrawOrder::ShadowedTransparents { capacity } => {
                self.shadow_queue(found, capacity as usize).into_iter().filter_map(item).collect()
            }
            _ => (0..found.len()).filter_map(item).collect(),
        };
        if stage.draw.order == DrawOrder::Halo2Transparents {
            for node in self.halo2_order(stage, &items) {
                match node {
                    Halo2Node::Parts(parts) => items[parts].iter().for_each(|item| emitter.draw(item)),
                    Halo2Node::Group(group) => emitter.group_boundary(group),
                }
            }
        } else if let Some(order) = self.order(passes, stage, found, &items) {
            // The places past the items are the stage's groups.
            order.into_iter().for_each(|at| match items.get(at) {
                Some(item) => emitter.draw(item),
                None => emitter.group_boundary(at - items.len()),
            });
        } else {
            items.iter().for_each(|item| emitter.draw(item));
        }
    }

    /// `None`: the material has no pass here, or one for other vertices.
    fn item<'p>(&self, passes: &'p ResolvedPasses, stage: &Stage<'_>, found: Found, at: usize) -> Option<Item<'p>> {
        let instance = self.world.instance(found.slot);
        if instance.tags.intersects(DrawableTags::PATCHY_FOG) {
            // The sky tag only keeps the sheet visible. Even during warm-up
            // the sky sort precedes Halo 4's optical depth and color passes.
            if stage.desc.id == StageId::SkyTransparents {
                return None;
            }
            if !self.warm && stage.desc.id == StageId::Transparents {
                // Halo 4's volume fog apply is such a row too, queued by
                // itself (QueueVolumeFog, Sapien 0x140C732F0) whether or not
                // the patchy fog is: either queue keeps the rows, and each
                // row's material draws only for its own
                // (`live_indices`).
                let game = &self.frame.game;
                let queued = game.halo3().is_some_and(|v| v.patchy.sort.is_some())
                    || game.reach().is_some_and(|v| v.patchy.sort.is_some())
                    || game.halo4().is_some_and(|v| v.patchy.sort.is_some() || !v.volume_fog.parts.is_empty());
                if !queued {
                    return None;
                }
            }
        }
        let row = passes.materials.get(found.material.0 as usize)?;
        let kinds = vertex_kinds(instance, self.mesh(&found), found.moves);
        let layouts = passes.layouts[found.mesh.0 as usize];
        let find = |question| row.find(question, kinds, layouts);
        let whole = find(stage.asks.whole).or_else(|| found.effect.and(stage.effect_question).and_then(find))?;
        let answer = if found.byte.is_some() { find(stage.asks.faded?)? } else { whole };
        let pre_pass = match stage.asks.pre_pass {
            Some(question) if found.byte.is_some() => Some(find(question)?),
            Some(_) | None => None,
        };
        Some(Item { at, found, answer, pre_pass, pipeline: whole.pipeline, sort: row.sort })
    }

    /// The parts of Halo 4's two queues beside the sorted list (Halo 4 MCC
    /// 0x1408B7900, H2AMP 0x1408B4780): structure, then objects, then the sky,
    /// each as submitted. All three share the room, and a part whose shader has
    /// no pass takes a place all the same.
    fn shadow_queue(&self, found: &[Found], capacity: usize) -> Vec<usize> {
        let mut queues = [Vec::new(), Vec::new(), Vec::new()];
        for (at, part) in found.iter().enumerate() {
            let tags = self.world.instance(part.slot).tags;
            let group = if tags.intersects(DrawableTags::SKY) {
                2
            } else if tags.intersects(DrawableTags::OBJECT) {
                1
            } else {
                0
            };
            if queues[group].len() < capacity {
                queues[group].push(at);
            }
            if queues[0].len() == capacity {
                break;
            }
        }
        queues.into_iter().flatten().take(capacity).collect()
    }

    /// The sort's indices into `items`, or `None` to draw the list directly.
    /// A group of the stage is an index past them.
    fn order(&self, passes: &ResolvedPasses, stage: &Stage<'_>, found: &[Found], items: &[Item<'_>]) -> Option<Vec<usize>> {
        let order = match stage.draw.order {
            DrawOrder::ShadowedTransparents { .. } | DrawOrder::AsListed | DrawOrder::Halo2Transparents => return None,
            DrawOrder::StateSorted => {
                // Halo CE's runs already follow lightmap and material.
                let of_runs = |item: &Item<'_>| item.found.run.is_some() && self.world.instance(item.found.slot).tags == DrawableTags::STRUCTURE;
                if items.iter().any(of_runs) {
                    return None;
                }
                let mut order: Vec<_> = (0..items.len()).collect();
                self.state_order(stage, items, &mut order);
                order
            }
            DrawOrder::FrontToBack => {
                let mut order: Vec<_> = (0..items.len()).collect();
                self.front_to_back(stage, items, &mut order);
                order
            }
            DrawOrder::BackToFront => {
                let waters = |item: &Item<'_>| item.sort.layer == HALO1_WATER || item.sort.layer == HALO1_DRAW_BEFORE_WATER;
                let halo1 = self.world.assets.game == Some(GameId::HaloCe);
                let order = if halo1 && items.iter().any(waters) {
                    self.halo1_water_order(passes, stage, found, items)
                } else {
                    self.back_to_front(stage, items)
                };
                if halo1 {
                    linked_halo1_order(order, |at| {
                        let found = &items.get(at)?.found;
                        if found.effect.is_some() {
                            return None;
                        }
                        let link = self.mesh(found).parts[usize::from(found.part)].ce_link?;
                        Some((self.owner(found.slot), link))
                    })
                } else {
                    order
                }
            }
            DrawOrder::ClusterTwoPass => {
                // Within a group the list's order, not the pipelines': Reach
                // (reach_tag_test 0x140809250, Sapien 0x140B64AE0) walks each
                // cluster's instances as they were collected, then each one's
                // parts. Of two at one depth the last one's light stays, and
                // sorted by pipeline that could be the wrong one.
                let keys = self.cluster_keys(items);
                let mut order: Vec<_> = (0..items.len()).collect();
                order.sort_by_key(|&at| (keys[at], at));
                order
            }
        };
        Some(order)
    }

    /// What draws alike lies together: pipelines as they first appear, so that
    /// the list's order shows through, then material, mesh and part.
    fn state_keys(items: &[Item<'_>], mut depth: impl FnMut(&Item<'_>) -> f32) -> Vec<(StateKey, f32)> {
        let mut ranks: HashMap<u32, u32> = HashMap::new();
        let mut last = None;
        items
            .iter()
            .map(|item| {
                let rank = match last {
                    Some((pipeline, rank)) if pipeline == item.pipeline => rank,
                    _ => {
                        let next = ranks.len() as u32;
                        let rank = *ranks.entry(item.pipeline).or_insert(next);
                        last = Some((item.pipeline, rank));
                        rank
                    }
                };
                ((rank, item.found.material.0, item.found.mesh.0, item.found.part), depth(item))
            })
            .collect()
    }

    /// Fewest state changes; within a batch (one part of one mesh in one
    /// material) near to far, where that only saves shading. The batches
    /// themselves keep an order that does not follow the camera: two surfaces
    /// at one depth would change places as it moves.
    fn state_order(&self, stage: &Stage<'_>, items: &[Item<'_>], order: &mut [usize]) {
        let keys = Self::state_keys(items, |item| {
            let state = &item.answer.pass.key.state;
            if state.depth_write && state.blend == [BlendKey::NONE; 4] { self.depth(stage, item) } else { 0.0 }
        });
        order.sort_by(|&a, &b| keys[a].0.cmp(&keys[b].0).then(keys[a].1.total_cmp(&keys[b].1)));
    }

    /// Batches stay whole; they draw nearest first, and within each the
    /// instances near to far.
    fn front_to_back(&self, stage: &Stage<'_>, items: &[Item<'_>], order: &mut [usize]) {
        let keys = Self::state_keys(items, |item| self.depth(stage, item));
        let mut nearest: HashMap<StateKey, f32> = HashMap::new();
        for &(key, depth) in &keys {
            let entry = nearest.entry(key).or_insert(f32::INFINITY);
            *entry = entry.min(depth);
        }
        let batches: Vec<f32> = keys.iter().map(|(key, _)| nearest[key]).collect();
        order.sort_by(|&a, &b| batches[a].total_cmp(&batches[b]).then(keys[a].0.cmp(&keys[b].0)).then(keys[a].1.total_cmp(&keys[b].1)));
    }

    fn depth(&self, stage: &Stage<'_>, item: &Item<'_>) -> f32 {
        if let Some(key) = item.found.effect.and_then(|at| at.get(stage.draw)).and_then(|(_, draw)| draw.sort) {
            return -key.z_sort;
        }
        stage.view.depth_of(self.world.sphere(item.found.slot).center)
    }

    /// Where the instance is in this frame.
    fn transform(&self, slot: u32) -> &'a [f32; 12] {
        self.world.object_of(slot).map_or(&self.world.instance(slot).transform, |object| &object.transform)
    }

    /// Where a part sorts from: its sorting point, posed and placed. Without
    /// one, structure sorts from its mesh's center and the rest from the
    /// instance's origin.
    fn sort_center(&self, found: &Found) -> [f32; 3] {
        let mesh = self.mesh(found);
        let transform = self.transform(found.slot);
        match mesh.parts[usize::from(found.part)].sort {
            Some(sort) => {
                let pose = self.world.object_of(found.slot).and_then(|object| object.pose.as_deref());
                transform_point(transform, posed_point(self.world.assets.game, &mesh.nodes, pose, sort.position))
            }
            None if self.world.instance(found.slot).tags.intersects(DrawableTags::STRUCTURE) => transform_point(transform, mesh.bounds.center()),
            None => [transform[9], transform[10], transform[11]],
        }
    }

    /// How much farther than its point the part is taken to lie.
    fn farther(&self, found: &Found) -> f32 {
        self.mesh(found).parts[usize::from(found.part)].sort.map_or(0.0, |sort| sort.farther)
    }

    /// The part's sorting plane in the world (`matrix4x3_transform_plane`, Ares
    /// `render_structure.cpp:579`); `None` for a part that sorts as a point.
    fn sort_plane(&self, found: &Found) -> Option<SortPlane> {
        let sort = self.mesh(found).parts[usize::from(found.part)].sort?.plane?;
        let [i, j, k, d] = sort.plane;
        let scale = length([i, j, k]);
        if scale <= 0.0 {
            return Some(sort);
        }
        let unit = [i / scale, j / scale, k / scale];
        let transform = self.transform(found.slot);
        let normal = unit_or_unchanged(transform_vector(transform, unit));
        let on_plane = transform_point(transform, unit.map(|x| x * d / scale));
        // The normal keeps its length, which `add_element` tests.
        Some(SortPlane { plane: [normal[0] * scale, normal[1] * scale, normal[2] * scale, dot(normal, on_plane) * scale], radius: sort.radius })
    }

    /// Layer, then far to near, split by the planes. An element that its
    /// material queues for the view sorts from its own point and plane, with no
    /// offset.
    fn back_to_front(&self, stage: &Stage<'_>, items: &[Item<'_>]) -> Vec<usize> {
        let reach = self.world.assets.game == Some(GameId::HaloReach) && stage.desc.id == StageId::Transparents;
        let mut reach_bucketed = reach.then(|| Vec::with_capacity(items.len()));
        let mut keys = Vec::with_capacity(items.len());
        let mut centers = Vec::with_capacity(items.len());
        let mut planes = Vec::with_capacity(items.len());
        for item in items {
            let effect = item.found.effect.and_then(|at| at.get(stage.draw)).map(|(_, draw)| draw);
            if let Some(bucketed) = &mut reach_bucketed {
                bucketed.push(effect.is_some_and(|draw| draw.reach_bucketed()));
            }
            if let Some((draw, key)) = effect.and_then(|draw| draw.sort.map(|key| (draw, key))) {
                keys.push(key);
                centers.push(draw.sort_center().unwrap_or_else(|| {
                    std::array::from_fn(|axis| stage.view.position[axis] - stage.view.forward[axis] * key.z_sort)
                }));
                planes.push(None);
                continue;
            }
            let layer = item.sort.layer;
            let (center, plane, offset) = match self.world.material(item.found.material).passes.view_sort(stage.view) {
                Some((center, plane)) => (center, Some(plane), 0.0),
                None => {
                    let tags = self.world.instance(item.found.slot).tags;
                    let sky = if tags == DrawableTags::SKY.union(DrawableTags::OBJECT) { SKY_SORT_OFFSET } else { 0.0 };
                    (self.sort_center(&item.found), self.sort_plane(&item.found), item.sort.offset + self.farther(&item.found) + sky)
                }
            };
            // A model's region order is no part of the key: see `order_regions`.
            keys.push(SortKey::new(stage.view, &MaterialSort { layer, offset }, 0, center));
            centers.push(center);
            planes.push(plane);
        }
        for group in stage.draw.sorted_groups.iter() {
            // A group is one element of the list, never one of the buckets.
            if let Some(bucketed) = &mut reach_bucketed {
                bucketed.push(false);
            }
            keys.push(SortKey::new(stage.view, &MaterialSort { offset: group.offset, ..MaterialSort::default() }, 0, group.center));
            centers.push(group.center);
            planes.push(None);
        }
        let mut order = match reach_bucketed {
            Some(bucketed) if bucketed.iter().any(|&yes| yes) => {
                crate::effects::effect_feed::reach_transparent_order(stage.view, &keys, &centers, &planes, &bucketed)
            }
            _ => back_to_front_split(stage.view, &keys, &centers, &planes),
        };
        self.order_regions(items, &mut order);
        order
    }

    /// Puts each object's listed parts in the order of its model's `region
    /// sort`, among the places the sort gave these parts: the game sorts
    /// everything by distance first and then exchanges only them (ODST
    /// 0x1408D7000, Reach 0x140BB6890). Other parts stay where they are, so a
    /// model cannot draw over what lies in front of it.
    fn order_regions(&self, items: &[Item<'_>], order: &mut [usize]) {
        let region = |at: usize| {
            let Some(Item { found, .. }) = items.get(at) else { return 0 };
            self.mesh(found).parts[usize::from(found.part)].sort_region
        };
        let mut listed: Vec<(Owner, usize)> = (0..order.len())
            .filter(|&place| region(order[place]) != 0)
            .map(|place| (self.owner(items[order[place]].found.slot), place))
            .collect();
        listed.sort_unstable();
        for places in listed.chunk_by(|a, b| a.0 == b.0) {
            let mut parts: Vec<usize> = places.iter().map(|&(_, place)| order[place]).collect();
            parts.sort_by_key(|&at| region(at));
            for (&(_, place), at) in places.iter().zip(parts) {
                order[place] = at;
            }
        }
    }

    fn owner(&self, slot: u32) -> Owner {
        self.world.instance(slot).object.map_or(Owner::Slot(slot), |object| Owner::Object(object.0))
    }

    /// Whether two parts are passes over the same triangles of one instance.
    fn surface(&self, found: &Found) -> (u32, u32, u32) {
        let part = &self.mesh(found).parts[usize::from(found.part)];
        (found.slot, part.index_start, part.index_count)
    }

    /// Halo 2's list. A part's passes, one item each, are one node of it, whose
    /// draw runs them all (MCC Sapien 0x81F630). Nodes past the end of the list
    /// are left out.
    fn halo2_order(&self, stage: &Stage<'_>, items: &[Item<'_>]) -> Vec<Halo2Node> {
        let mut nodes = Vec::new();
        let mut payloads = Vec::new();
        let mut start = 0;
        for run in items.chunk_by(|a, b| match (a.found.effect, b.found.effect) {
            (None, None) => self.surface(&a.found) == self.surface(&b.found),
            // The turns of an inline beam share one range and one queue node.
            (Some(a), Some(b)) if a.batch == b.batch => a.get(stage.draw).zip(b.get(stage.draw))
                .is_some_and(|((_, a), (_, b))| a.indices == b.indices),
            (Some(_), Some(_)) | (None, Some(_)) | (Some(_), None) => false,
        }) {
            let end = start + run.len();
            payloads.push(Halo2Node::Parts(start..end));
            start = end;
            let Item { found, sort, .. } = &run[0];
            if let Some((_, draw)) = found.effect.and_then(|at| at.get(stage.draw))
                && let Some(key) = draw.sort
            {
                nodes.push(TransparentNode {
                    layer: LAST_SORT_LAYER,
                    z: key.z_sort,
                    center: draw.sort_center().unwrap_or_else(|| {
                        std::array::from_fn(|axis| stage.view.position[axis] - stage.view.forward[axis] * key.z_sort)
                    }),
                    plane: None,
                });
                continue;
            }
            // No shader's flags place an effect's node.
            let effect = self.world.instance(found.slot).tags.intersects(DrawableTags::PARTICLES);
            let layer = if effect { SortLayer(LAST_SORT_LAYER) } else { sort.layer };
            let center = self.sort_center(found);
            let offset = sort.offset + self.farther(found);
            nodes.push(TransparentNode {
                layer: layer.0,
                z: SortKey::new(stage.view, &MaterialSort { layer, offset }, 0, center).z_sort,
                center,
                plane: self.sort_plane(found).map(|SortPlane { plane: [i, j, k, d], .. }| RealPlane3d { i, j, k, d }),
            });
        }
        for (index, group) in stage.draw.sorted_groups.iter().enumerate() {
            payloads.push(Halo2Node::Group(index));
            let sort = MaterialSort { layer: SortLayer(LAST_SORT_LAYER), offset: group.offset };
            nodes.push(TransparentNode {
                layer: LAST_SORT_LAYER,
                z: SortKey::new(stage.view, &sort, 0, group.center).z_sort,
                center: group.center,
                plane: None,
            });
        }
        transparent_order(&nodes, stage.view.position).into_iter().map(|node| payloads[node].clone()).collect()
    }

    /// The order `rasterizer_transparent_geometry_draw` (tag_test 0x83D980)
    /// gives Halo CE's `draw before water` and water groups. It sorts every
    /// queued group in one list and draws the head of it before the detail
    /// objects. The comparator never orders two waters
    /// ([`halo1_transparent_order`]), so where the sort's exchanges leave them
    /// depends on the whole list: `found`, every see-through part in view. A
    /// surface's passes, one part each, are one group.
    fn halo1_water_order(&self, passes: &ResolvedPasses, stage: &Stage<'_>, found: &[Found], items: &[Item<'_>]) -> Vec<usize> {
        struct Group {
            key: Halo1TransparentKey,
            structure: bool,
            items: Range<usize>,
        }
        let mut groups = Vec::new();
        let (mut at, mut next) = (0, 0);
        for run in found.chunk_by(|a, b| self.surface(a) == self.surface(b)) {
            let start = next;
            for _ in run {
                if items.get(next).is_some_and(|item| item.at == at) {
                    next += 1;
                }
                at += 1;
            }
            // A decal draws when it is submitted and is never queued.
            if start == next && run.iter().all(|part| passes.draws_at_once(part.material)) {
                continue;
            }
            let layer = items[start..next].first().map(|item| item.sort.layer);
            groups.push(Group {
                key: Halo1TransparentKey {
                    draw_before_water: layer == Some(HALO1_DRAW_BEFORE_WATER),
                    water: layer == Some(HALO1_WATER),
                    first_person: false,
                    z_sort: halo1_z_sort(stage.view.position, stage.view.forward, self.sort_center(&run[0])),
                    effect_object: 0,
                    cortana: false,
                },
                structure: !self.world.instance(run[0].slot).tags.intersects(DrawableTags::OBJECT),
                items: start..next,
            });
        }
        // The objects are submitted before the structure (`render_window`,
        // tag_test 0x827110).
        groups.sort_by_key(|group| group.structure);
        crt_qsort(&mut groups, |a, b| halo1_transparent_order(&a.key, &b.key));
        groups.into_iter().flat_map(|group| group.items).collect()
    }

    /// [`DrawOrder::ClusterTwoPass`]'s group of each item: 0 objects, 1
    /// structure and instanced geometry, 2 the rest; then the cluster by when
    /// the list first reaches it; then instanced geometry (0) before structure
    /// (1).
    ///
    /// The list holds each cluster's instances and then its structure, so an
    /// instance takes the cluster of the next structure part after it, not the
    /// first cluster it lies in. Without a cluster it ranks after all.
    fn cluster_keys(&self, items: &[Item<'_>]) -> Vec<(u8, u32, u8)> {
        let mut following = None;
        let mut clusters: Vec<Option<(u8, u16)>> = items
            .iter()
            .rev()
            .map(|item| {
                let Instance { tags, cluster, .. } = self.world.instance(item.found.slot);
                if tags.intersects(DrawableTags::INSTANCE) {
                    return following.or(*cluster);
                }
                if tags.intersects(DrawableTags::STRUCTURE) && !tags.intersects(DrawableTags::OBJECT) && cluster.is_some() {
                    following = *cluster;
                }
                *cluster
            })
            .collect();
        clusters.reverse();
        let mut ranks: HashMap<(u8, u16), u32> = HashMap::new();
        items
            .iter()
            .zip(clusters)
            .map(|(item, cluster)| {
                let tags = self.world.instance(item.found.slot).tags;
                if tags.intersects(DrawableTags::OBJECT) {
                    return (0, 0, 0);
                }
                let instanced = tags.intersects(DrawableTags::INSTANCE);
                if !instanced && !tags.intersects(DrawableTags::STRUCTURE) {
                    return (2, 0, 0);
                }
                let rank = cluster.map_or(u32::MAX, |cluster| {
                    let next = ranks.len() as u32;
                    *ranks.entry(cluster).or_insert(next)
                });
                (1, rank, u8::from(!instanced))
            })
            .collect()
    }
}

/// Pipeline by first appearance, material, mesh, part.
type StateKey = (u32, u32, u32, u16);

/// Sapien 0x753E10 marks a group visited, visits its positive next link,
/// draws the group, then visits its previous link. The first sorted encounter
/// therefore anchors the chain even when its first item is not its head.
pub(super) fn linked_halo1_order(order: Vec<usize>, link: impl Fn(usize) -> Option<(Owner, CePartLink)>) -> Vec<usize> {
    // 0x581D20: the first 32 submitted groups of each model, across regions.
    // Keep each group's already sorted pieces together, even across GPU meshes.
    let mut queued = Vec::new();
    for (place, &at) in order.iter().enumerate() {
        if let Some((owner, part)) = link(at) {
            queued.push((owner, part, place));
        }
    }
    if !queued.iter().any(|(_, part, _)| part.next.is_some()) {
        return order;
    }
    let key = |&(_, part, _): &(Owner, CePartLink, usize)| (part.region, part.part, part.permutation, part.geometry);
    queued.sort_unstable_by_key(|row| (row.0, key(row), row.2));
    let mut groups = Vec::new();
    let mut membership = vec![None; order.len()];
    for model in queued.chunk_by(|a, b| a.0 == b.0) {
        let start = groups.len();
        for pieces in model.chunk_by(|a, b| key(a) == key(b)).take(32) {
            groups.push((pieces, None, None));
        }
        for from in start..groups.len() {
            let Some(part) = groups[from].0[0].1.next else { continue };
            let Some(to) = (start..groups.len()).find(|&i| groups[i].0[0].1.part == u16::from(part)) else { continue };
            if from != to && groups[to].2.is_none() {
                groups[from].1 = Some(to);
                groups[to].2 = Some(from);
            }
        }
    }
    for (id, &(pieces, next, previous)) in groups.iter().enumerate() {
        if next.is_some() || previous.is_some() {
            for &(_, _, place) in pieces {
                membership[place] = Some(id);
            }
        }
    }
    let mut output = Vec::with_capacity(order.len());
    let mut visited = vec![false; groups.len()];
    let mut visit = Vec::new();
    for (place, &at) in order.iter().enumerate() {
        let Some(surface) = membership[place] else {
            output.push(at);
            continue;
        };
        visit.push((surface, false));
        while let Some((surface, draw)) = visit.pop() {
            let (pieces, next, previous) = groups[surface];
            if draw {
                output.extend(pieces.iter().map(|&(_, _, place)| order[place]));
            } else if !std::mem::replace(&mut visited[surface], true) {
                if let Some(before) = previous {
                    visit.push((before, false));
                }
                visit.push((surface, true));
                if let Some(after) = next {
                    visit.push((after, false));
                }
            }
        }
    }
    output
}

#[derive(Clone)]
enum Halo2Node {
    Parts(Range<usize>),
    Group(usize),
}

/// One instance in view.
#[derive(Clone, Copy)]
struct Placed<'a> {
    slot: u32,
    fade: f32,
    instance: &'a Instance,
    mesh: &'a MeshDesc,
}

/// `point` of a mesh, in its model's space, where `pose` (skinning rows, three
/// a node) puts it.
pub(super) fn posed_point(game: Option<GameId>, nodes: &[u16], pose: Option<&[[f32; 4]]>, point: [f32; 3]) -> [f32; 3] {
    match sort_node(game, nodes) {
        Some(node) => posed_on(usize::from(node), point, [0.0; 3], pose).0,
        None => point,
    }
}

/// The node that carries the sorting points of a mesh with these nodes.
fn sort_node(game: Option<GameId>, nodes: &[u16]) -> Option<u16> {
    let first = nodes.first().copied();
    match game? {
        // What is posed by several nodes sorts from where it rests.
        GameId::HaloCe => first.filter(|_| nodes.len() == 1),
        // A section on one node takes it, a skinned one node 0 (0x82C500).
        GameId::Halo2 => first.map(|node| if nodes.len() == 1 { node } else { 0 }),
        // The mesh's first skinning matrix (Halo 3 0x14085B620, Reach
        // 0x140BAE790, Halo 4 0x140C7B7B0).
        GameId::Halo2Amp
        | GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => first,
    }
}

/// The reference a draw sets for its fade.
enum Reference {
    /// It draws nothing.
    Nothing,
    /// `None`: no fade says one.
    Of(Option<u32>),
}

/// Writes a stage's items as draws, joining neighbors that one draw can hold.
struct Emitter<'a> {
    planner: &'a Planner<'a>,
    stage: &'a Stage<'a>,
    out: Drawn,
    /// Whose draw was the last one, and whether its group has had its copy.
    group: Option<(Owner, bool)>,
    /// The stage's one copy ([`CopyWhen::Once`]) is made.
    copied_once: bool,
    copy_masks: [u8; 3],
    effect_indices: Vec<Option<u32>>,
}

impl Emitter<'_> {
    fn group_boundary(&mut self, group: usize) {
        self.out.groups.push((self.out.draws.len(), group));
        self.group = None;
    }

    fn draw(&mut self, item: &Item<'_>) {
        let warm = self.planner.warm;
        let stencil = match self.reference(item) {
            Reference::Of(stencil) => stencil,
            Reference::Nothing if warm => None,
            Reference::Nothing => return,
        };
        let found = &item.found;
        let mesh = self.planner.mesh(found);
        let part = &mesh.parts[usize::from(found.part)];
        let stream = part.instances.clone().or_else(|| mesh.stream_instances().map(|count| 0..count));
        let indices = self.indices(item, part);
        let (PlannedIndices::Mesh(range) | PlannedIndices::Frame(range)) = &indices;
        if !warm && (range.is_empty() || stream.as_ref().is_some_and(Range::is_empty)) {
            return;
        }
        let copy_before = self.copies(item);
        let after_group = self.out.groups.last().is_some_and(|(boundary, _)| *boundary == self.out.draws.len());
        // CE updates device registers at each submission. A merged draw
        // would erase the intermediate writes or make one snapshot stand in
        // for several authored submissions.
        if !item.answer.pass.ce_writer
            && found.effect.is_none() && !after_group && copy_before == 0 && item.pre_pass.is_none()
            && self.joined(item, stencil, &indices, stream.as_ref())
        {
            return;
        }
        let first = self.out.instances.len() as u32;
        self.out.instances.push(DrawInstance { slot: found.slot, fade: found.fade });
        let drawn = |pass: &Arc<ResolvedPass>, stencil, copy_before| PlannedDraw {
            mesh: found.mesh,
            part: found.part,
            material: found.material,
            pass: Arc::clone(pass),
            instances: first..first + 1,
            stream: stream.clone(),
            indices: indices.clone(),
            stencil,
            copy_before,
            effect: found.effect,
        };
        // ODST marks the pixels a fading part keeps and draws the part right
        // after, neighbors in one pass (Sapien 0x1408D2880): a part between the
        // two would borrow the mark or use it up.
        if let Some(pattern) = item.pre_pass {
            self.out.draws.push(drawn(&pattern.pass, Some(STIPPLE_REFERENCE), copy_before));
        }
        let copy_before = if item.pre_pass.is_some() { 0 } else { copy_before };
        self.out.draws.push(drawn(&item.answer.pass, stencil, copy_before));
    }

    fn reference(&self, item: &Item<'_>) -> Reference {
        let found = &item.found;
        let tags = self.planner.world.instance(found.slot).tags;
        let stage_reference = object_bits(self.stage.desc.stencil_reference, tags);
        let of = |reference: Option<u32>| reference.map_or(Reference::Nothing, |reference| Reference::Of(Some(reference)));
        if let (Some(byte), Some(stipple)) = (found.byte, &self.stage.draw.stipple) {
            return of(fade_reference(stipple.mode, byte, pattern_bits(stipple.mode, stage_reference, tags)));
        }
        match item.answer.fades {
            // The game calls no draw for a byte of 0 (0x1407F4F00), whose level
            // would still pass two pixels in 64.
            FadeTest::Halo3 => of(fade_reference(StippleMode::Halo3, fade_byte(found.fade), stage_reference)),
            // An object's setter gives every pass that draws it in this mode
            // its byte: albedo, lighting, spotlights and the transparent queues
            // alike (Halo 4 0x140C7E960, H2AMP 0x140C7CFD0); at 0 it draws
            // nothing (0x140C7C6A0, 0x140C7AD10). What else draws in the mode is
            // whole unless the stage lists its byte.
            FadeTest::Halo4 if tags.intersects(DrawableTags::OBJECT) => match fade_byte(found.fade) {
                0 => Reference::Nothing,
                u8::MAX if stage_reference & 0x0F == 0x0F => Reference::Of(None),
                byte => of(fade_reference(StippleMode::Halo4 { inverted: false }, byte, stage_reference)),
            },
            FadeTest::Halo4 | FadeTest::None => {
                Reference::Of((stage_reference != self.stage.desc.stencil_reference).then_some(stage_reference))
            }
        }
    }

    /// The view's run, else what the stage thinned out, else what lives now,
    /// else the whole part.
    fn indices(&mut self, item: &Item<'_>, part: &MeshPart) -> PlannedIndices {
        let Item { found, answer, .. } = item;
        let draw = self.stage.draw;
        if let Some(at) = found.effect && let Some((batch, effect_draw)) = at.get(draw) {
            let first = *self.effect_indices[at.batch].get_or_insert_with(|| {
                let first = view_indices(draw).len() + self.out.indices.len();
                self.out.indices.parts.push(IndexPart::Effect(Arc::clone(&draw.effects[at.batch])));
                self.out.indices.len += batch.indices.len();
                first as u32
            });
            return PlannedIndices::Frame(first + effect_draw.indices.start..first + effect_draw.indices.end);
        }
        let live = || {
            let world = self.planner.world;
            let context = DrawContext {
                stage: self.stage.desc.id,
                view: self.stage.view,
                world,
                frame: self.planner.frame,
                instance: found.slot,
                instances: &[found.slot],
                mesh: found.mesh,
                part: u32::from(found.part),
                pass: &answer.pass.pass,
                overrides: draw.overrides.as_deref(),
                effect: None,
                effect_draw: None,
                ce_carry: None,
            };
            world.material(found.material).passes.live_indices(answer.pass.entry, &context)
        };
        if let (Some(run), Some(view)) = (found.run, &draw.indices) {
            // The view already clipped the index list, but shader LOD or
            // visibility can still reject the entire part.
            return if live().is_some_and(|range| range.is_empty()) {
                PlannedIndices::Frame(0..0)
            } else {
                PlannedIndices::Frame(view.runs[run as usize].2.clone())
            };
        }
        if let Some(indices) = &draw.mesh_indices
            && let Ok(at) = indices.0.binary_search_by_key(&(found.slot, found.part), |(slot, part, _)| (*slot, *part))
        {
            // A resident run has already selected its triangles, just like a view run.
            return if live().is_some_and(|range| range.is_empty()) {
                PlannedIndices::Mesh(0..0)
            } else {
                PlannedIndices::Mesh(indices.0[at].2.clone())
            };
        }
        let thinned = draw.overrides.as_ref().and_then(|overrides| {
            let at = overrides.indices.binary_search_by_key(&(found.slot, found.part), |(slot, part, _)| (*slot, *part)).ok()?;
            Some(overrides.indices[at].2.clone())
        });
        PlannedIndices::Mesh(thinned.or_else(live).unwrap_or_else(|| part.index_start..part.index_start.saturating_add(part.index_count)))
    }

    /// The copies of the picture that go just before this draw.
    fn copies(&mut self, item: &Item<'_>) -> u8 {
        // Even a draw that doesn't copy can end another owner's group.
        if self.copy_masks[copy_index(CopyWhen::EachGroup)] != 0 {
            let owner = self.planner.owner(item.found.slot);
            if !self.group.is_some_and(|(previous, _)| previous == owner) {
                self.group = Some((owner, false));
            }
        }
        let Some(when) = item.answer.pass.facts.copies_frame else { return 0 };
        let mask = self.copy_masks[copy_index(when)];
        if mask == 0 {
            return 0;
        }
        let made = match when {
            CopyWhen::EachDraw => false,
            CopyWhen::EachGroup => {
                let (_, copied) = self.group.as_mut().expect("draw has a copy group");
                std::mem::replace(copied, true)
            }
            CopyWhen::Once => std::mem::replace(&mut self.copied_once, true),
        };
        if made { 0 } else { mask }
    }

    /// Lets the last draw hold this one too, if that changes nothing.
    fn joined(&mut self, item: &Item<'_>, stencil: Option<u32>, indices: &PlannedIndices, stream: Option<&Range<u32>>) -> bool {
        let Drawn { draws, instances, indices: own, .. } = &mut self.out;
        let Some(last) = draws.last_mut() else { return false };
        let (found, pass) = (&item.found, &item.answer.pass);
        if last.effect.is_some() || !Arc::ptr_eq(&last.pass, pass) || last.material != found.material || last.stencil != stencil || last.stream.as_ref() != stream {
            return false;
        }
        let world = self.planner.world;
        let last_slot = instances[last.instances.start as usize].slot;
        if (last.mesh, last_slot) != (found.mesh, found.slot)
            && (found.moves || super::render_facial::sample(world, &world.mesh(last.mesh).desc, last_slot).is_some())
        {
            // An instance's facial pose changes which vertex bytes it binds.
            return false;
        }
        match (&mut last.indices, indices) {
            (PlannedIndices::Mesh(drawn), PlannedIndices::Mesh(range)) => {
                let same = pass.facts.instanced
                    && (last.mesh, last.part) == (found.mesh, found.part)
                    && *drawn == *range
                    && stream.is_none();
                if same {
                    instances.push(DrawInstance { slot: found.slot, fade: found.fade });
                    last.instances.end += 1;
                }
                same
            }
            (PlannedIndices::Frame(drawn), PlannedIndices::Frame(run)) => {
                let same_instance = last_slot == found.slot;
                let alike = if same_instance { pass.facts.sharing != Sharing::Draw } else { reads_no_instance(pass) };
                if !alike || !same_vertices(&world.mesh(last.mesh).desc, &world.mesh(found.mesh).desc) || !draws_a_list(pass) {
                    return false;
                }
                let view = view_indices(self.stage.draw);
                let first_own = view.len() as u32;
                if drawn.start < first_own && drawn.end == run.start {
                    drawn.end = run.end;
                    return true;
                }
                // Not one stretch of the view's list: a copy of the stage's own,
                // whose tail is always this draw's.
                if drawn.start < first_own {
                    let start = first_own + own.len() as u32;
                    own.extend_from_slice(&view[drawn.start as usize..drawn.end as usize]);
                    drawn.start = start;
                }
                own.extend_from_slice(&view[run.start as usize..run.end as usize]);
                drawn.end = first_own + own.len() as u32;
                true
            }
            (PlannedIndices::Mesh(_), PlannedIndices::Frame(_)) | (PlannedIndices::Frame(_), PlannedIndices::Mesh(_)) => false,
        }
    }
}

/// Whether the draws of a pass are the same for every instance: a translated
/// pass over vertices in the world, with no block of an object or a draw.
fn reads_no_instance(pass: &ResolvedPass) -> bool {
    pass.facts.sharing == Sharing::Stage
        && pass.pass.interface.is_some()
        && pass.blocks[BlockLifetime::Object as usize].is_none()
        && pass.blocks[BlockLifetime::Draw as usize].is_none()
}

/// Whether the indices of one mesh mean the same in the other.
pub(super) fn same_vertices(a: &MeshDesc, b: &MeshDesc) -> bool {
    std::ptr::eq(a, b)
        || (a.streams.is_empty() && b.streams.is_empty() && a.vertices.buffer.id() == b.vertices.buffer.id()
            && a.vertices.offset == b.vertices.offset && a.vertices.len == b.vertices.len)
}

/// Two index ranges can be drawn as one only as a list of points, lines or
/// triangles.
fn draws_a_list(pass: &ResolvedPass) -> bool {
    match pass.key.state.polygon.topology() {
        wgpu::PrimitiveTopology::PointList | wgpu::PrimitiveTopology::LineList | wgpu::PrimitiveTopology::TriangleList => true,
        wgpu::PrimitiveTopology::LineStrip | wgpu::PrimitiveTopology::TriangleStrip => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_shade::engine_constants::ConstantFamily;
    use blam_shade::stage::ShaderStage;
    use blam_sim::visibility::visibility_collection::FadeRange;
    use blam_tags::math::real_math::Aabb;
    use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
    use crate::render::render_instance::{InstanceLighting, PickId};
    use crate::render::render_layer_filter::Layer;
    use crate::render_methods::render_method_submit::{ObjectRows, PassRows, ViewVariant};

    fn test_pass(entry: EntryName, layout: VertexLayoutId) -> Arc<ResolvedPass> {
        let pass = Arc::new(Pass {
            vertex: ShaderStage::wgsl("plan join test", "@vertex fn vs() {}", "vs"),
            fragment: None,
            layout,
            interface: None,
            state: PassState::opaque(),
            rows: PassRows { family: ConstantFamily::Plain, object: ObjectRows::None },
        });
        Arc::new(ResolvedPass {
            entry,
            key: pipeline_key(&pass, TargetSetId(0), None),
            blocks: block_sizes(&pass),
            pass,
            facts: EntryFacts { sharing: Sharing::Draw, animates: false, variant: ViewVariant(0), copies_frame: None, instanced: false },
            reads: Arc::default(),
            view_reads: Arc::default(),
            frame_copy: None,
            ce_writer: false,
        })
    }

    #[test]
    fn material_row_requests_preferred_unknown_kind_before_using_cached_fallback() {
        let layout = VertexLayoutId(1);
        let entry = EntryName("plan layout test");
        let answer = |layout, pipeline| Some(Answer { pass: test_pass(entry, layout), pipeline, fades: FadeTest::None });
        let mut row = Answers {
            revision: 0,
            sort: MaterialSort::default(),
            about: None,
            known: vec![(ask(0, VertexKind::World), answer(layout, 7)), (ask(0, VertexKind::Rigid), answer(VertexLayoutId(2), 8))],
        };
        let kinds = [VertexKind::Skinned, VertexKind::Rigid, VertexKind::World];
        let mut requests = Vec::new();
        let layouts = MeshLayouts { own: layout, blendshaped: None };
        row.unanswered(MaterialId(3), 0, &kinds, layouts, &mut requests);
        row.unanswered(MaterialId(3), 0, &kinds, layouts, &mut requests);
        assert!(matches!(requests.as_slice(), [Request { material: MaterialId(3), question: 0, kind: VertexKind::Skinned }]));
        assert_eq!(row.find(0, &kinds, layouts).unwrap().pipeline, 7);
        row.known.push((ask(0, VertexKind::Skinned), answer(layout, 9)));
        assert_eq!(row.find(0, &kinds, layouts).unwrap().pipeline, 9);
    }

    /// A material with a pass for moving faces draws one with it, and only a
    /// mesh that has the stream. A shader of ours answers every kind with its
    /// one pass, which reads the mesh alone.
    #[test]
    fn a_moving_face_takes_the_pass_that_reads_its_stream() {
        let (own, face) = (VertexLayoutId(1), VertexLayoutId(2));
        let entry = EntryName("plan face test");
        let answer = |layout, pipeline| Some(Answer { pass: test_pass(entry, layout), pipeline, fades: FadeTest::None });
        let row = |of_a_face| Answers {
            revision: 0,
            sort: MaterialSort::default(),
            about: None,
            known: vec![(ask(0, VertexKind::Skinned), answer(own, 5)), (ask(0, VertexKind::SkinnedBlendshaped), answer(of_a_face, 6))],
        };
        let instance = Instance {
            mesh: MeshId(0),
            transform: [0.0; 12],
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags: DrawableTags::OBJECT,
            pick: PickId::default(),
            object: None,
            parts: PartChoice::All,
            layer: Layer::Objects,
        };
        let mesh = MeshDesc::new(VertexLayout::plain(), Vec::<u8>::new(), Vec::<u32>::new(), Vec::new(), Aabb::default()).with_nodes([0, 1].into());
        let moving = vertex_kinds(&instance, &mesh, true);
        let still = vertex_kinds(&instance, &mesh, false);
        assert!(!still.contains(&VertexKind::SkinnedBlendshaped));
        let layouts = MeshLayouts { own, blendshaped: Some(face) };
        let drawn = |row: &Answers, kinds, layouts| row.find(0, kinds, layouts).map(|answer| answer.pipeline);
        assert_eq!(drawn(&row(face), moving, layouts), Some(6));
        assert_eq!(drawn(&row(face), still, layouts), Some(5));
        assert_eq!(drawn(&row(own), moving, layouts), Some(5), "a shader without the pass");
        assert_eq!(drawn(&row(face), moving, MeshLayouts { own, blendshaped: None }), Some(5));
    }

    #[test]
    fn state_keys_keep_first_seen_pipeline_ranks_and_equal_batches() {
        let answer = Answer { pass: test_pass(EntryName("plan state test"), VertexLayoutId(0)), pipeline: 1, fades: FadeTest::None };
        let items: Vec<_> = [9, 9, 3, 9, 3].into_iter().enumerate().map(|(at, pipeline)| Item {
            at,
            found: Found {
                slot: at as u32, fade: 1.0, mesh: MeshId(2), part: 4, material: MaterialId(5),
                run: None, byte: Some(HALF_FADED), moves: false, effect: None,
            },
            answer: &answer, pre_pass: None, pipeline, sort: MaterialSort::default(),
        }).collect();
        let keys = Planner::state_keys(&items, |_| -0.0);
        assert_eq!(keys.iter().map(|(key, _)| *key).collect::<Vec<_>>(), [
            (0, 5, 2, 4), (0, 5, 2, 4), (1, 5, 2, 4), (0, 5, 2, 4), (1, 5, 2, 4),
        ]);
        assert!(keys.iter().all(|(_, depth)| depth.to_bits() == (-0.0f32).to_bits()));
    }

    #[test]
    fn joined_stages_keep_their_instance_ranges_and_share_view_indices() {
        let view = View::default();
        let visible = VisibleSet::default();
        let indices = Arc::new(ViewIndices { indices: vec![10, 11, 12], runs: Vec::new(), revision: 0 });
        let draw = DrawStage { indices: Some(indices), ..DrawStage::default() };
        let desc = StageDesc::draw(StageId::Transparents, draw.clone());
        let stage = |index| Stage {
            index, desc: &desc, draw: &draw, view: &view, visible: &visible,
            asks: Asks { whole: 0, faded: None, pre_pass: None }, effect_question: None,
        };
        let pass = test_pass(draw.entry, VertexLayoutId(0));
        let planned = |instances, indices| PlannedDraw {
            mesh: MeshId(0), part: 0, material: MaterialId(0), pass: Arc::clone(&pass),
            instances, indices: PlannedIndices::Frame(indices), stream: None, stencil: None, copy_before: 0, effect: None,
        };
        let drawn = |slot, own: &[u32]| {
            let mut stage = Drawn {
                draws: vec![planned(0..2, 0..3), planned(1..2, 3..6)],
                instances: vec![DrawInstance { slot, fade: 1.0 }, DrawInstance { slot: slot + 1, fade: 0.5 }],
                ..Drawn::default()
            };
            stage.indices.extend_from_slice(own);
            stage
        };
        let plan = join(3, &[stage(0), stage(2)], vec![drawn(3, &[1, 2, 3]), drawn(8, &[4, 5, 6])]);

        let instances: Vec<_> = plan.instances.iter().map(|row| (row.slot, row.fade)).collect();
        assert_eq!(instances, [(3, 1.0), (4, 0.5), (8, 1.0), (9, 0.5)]);
        assert!(plan.stages[1].draws.is_empty());
        for (index, slots, own) in [(0, 0..2, 3..6), (2, 2..4, 6..9)] {
            let draws = &plan.stages[index].draws;
            assert_eq!(draws[0].instances, slots);
            assert_eq!(draws[1].instances, slots.start + 1..slots.end);
            assert_eq!(draws[0].indices, PlannedIndices::Frame(0..3));
            assert_eq!(draws[1].indices, PlannedIndices::Frame(own));
        }
        assert_eq!(plan.indices.flatten(), [10, 11, 12, 1, 2, 3, 4, 5, 6]);
        assert_eq!(plan.indices.source_bytes(), [12, 0, 24]);
        assert_eq!(plan.indices.parts().next().unwrap().as_ptr(), draw.indices.unwrap().indices.as_ptr());
    }
}
