//! Runs a frame's stages. Owned by B-2.
//!
//! Planning is CPU only ([`plan_frame`]): each draw stage selects the visible
//! instances' parts by tag and part kind, takes each part's pass from its
//! material for the stage's entry, orders the parts as the stage says, and
//! merges runs of the same (pipeline, mesh, part, material) into one
//! instanced draw. Each draw's instances are a contiguous run of 80-byte
//! records in one storage buffer (group 3), read by `instance_index`
//! (which includes `first_instance`, finding 16).
//!
//! [`run_frame`] then uploads what the draws need (meshes, textures, the
//! uniform ring and the records), asks the pipeline cache for each
//! pipeline (a draw whose pipeline is still being built is skipped and
//! counted), and records the stages in order.
//!
//! A mesh with a bound per-instance stream ([`StreamDesc`](crate::render::render_mesh::StreamDesc))
//! draws each part as its stream's elements, instances `0..n`
//! (`DrawIndexedInstanced(index count, n)`), its streams bound at vertex
//! buffer slots 1, 2, ... after its vertices; its records are not read.
//!
//! A stage can draw from its own camera ([`StageView`](crate::render::render_stages::StageView): the header, the
//! order and the materials' [`DrawContext`] take its view, and it can name
//! its own instances and viewport), set a stencil reference, and attach the
//! depth target read-only. Materials can sample the frame's own targets
//! ([`MaterialTexture::frame`](crate::render_methods::render_method_submit::MaterialTexture::frame)),
//! and answer per draw from the view and the instances drawn.
//!
//! A stage can cut its draws to a scissor rectangle ([`StageDesc::scissor`],
//! [`stage_scissor`]). A copy between two targets with a depth aspect is
//! made by render passes ([`StageKind::Copy`]): the depth written as
//! fragment depth, the stencil one bit a pass, since wgpu copies a
//! depth-stencil texture only whole, within one format, into a `COPY_DST`
//! texture.
//!
//! Halo 3's transparents stage (structure, instance and object parts in one
//! sort, with patchy fog among them), and the plumbing B-8's other layers
//! share: the frame slots they draw in, the materials they ask the frame
//! for, and the uniform-block writer their explicit shaders use. Package B-8.
//!
//! # Where each layer draws (`c_player_view::render`, MCC `0x180285378`, 1-h3 §1.2)
//!
//! | Slot | Engine stage | B-8 drawables |
//! |---|---|---|
//! | [`FrameSlot::AlbedoFirst`] | albedo (a): decorators, before objects and structure | `decorators.rs` |
//! | [`FrameSlot::AlbedoDecals`] | albedo (g): decals `_pass_post_albedo` | `decals.rs` |
//! | [`FrameSlot::StaticLightingDecals`] | static lighting (e): decals `_pass_post_static_lighting` | `decals.rs` |
//! | [`FrameSlot::Water`] | stage 8, after first-person opaque | `water.rs` |
//! | [`FrameSlot::Transparents`] | stage 10 (d): `c_transparency_renderer::sort` + `render` | this file |
//!
//! The frame (B-6) owns the order of the slots; each layer function returns
//! its stages tagged with the slot they go in.
//!
//! # Transparents (1-h3 §1.2 stage 10, §2.2, §2.3)
//!
//! Transparent structure and instance parts (`get_is_transparent`: the
//! render method's post-process blend mode is not opaque) draw with entry 3
//! `static_per_pixel` through the transparent callbacks (MCC `0x1802800D8`,
//! `0x1802800E8`), sorted with the object parts and patchy fog by sort layer,
//! then far to near (`transparent_layer_and_z_sort_proc`, MCC `0x1806CE870`;
//! the executor's [`DrawOrder::BackToFront`]). A structure part sorts from its
//! `part sorting position`, placed by the instance (the level scene keeps it
//! as `MeshPart::sort`). The sky's transparents draw before this stage (sky
//! transparents, B-6's `sky.rs`); effects would draw between, but the new
//! renderer has no particle system yet (`effects.rs`).
//!
//! # Patchy fog (1-h3 D.5)
//!
//! `queue_patchy_fog` (MCC `0x18028431C`) adds one transparent element at
//! `eye + forward × Transparent sort distance` in the skya's `Transparent sort
//! layer`; its callback draws explicit shader 56 (`patchy_fog`) as one quad at
//! view depth 1, blended `dst = src + dst·(1 − src.a)`, depth read, when the
//! weighted `patchy_fog_density > 0.001` and the skya has a `Fog Bitmap`. The
//! eight sheets' constants are `render_patchy_fog.cpp:294-412`'s; a still
//! camera moves the noise only by the weighted `Wind direction` (D.5.3).
//!
//! Ares `render/render`: the level clock, the scene at a time, and the stage executor.
//!
//! The level's clock and its moment (moved from Baboon's
//! `next::level::debug_frame`). Time (F8-TIME): a still view holds one
//! moment, never the wall clock. The live view runs a [`LevelClock`] on the
//! host's frame time and hands each frame its [`LevelMoment`]: [`scene_at`]
//! gives the executor the scene at that time (`ViewConstants::time`, which
//! every layer's time functions, water, skies, wind and scrolling read per
//! draw), and [`advance_level`] steps what runs by steps (Halo 3's patchy
//! fog by the frame's `dt`, the effect scenery and weather particles to
//! `STILL_TIME` + time, Halo 3's light functions). Tests and stills pass a
//! fixed moment (`LevelMoment::still`: no step), so they stay
//! deterministic.

use std::cell::Cell;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, LazyLock};

use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::FrameDesc;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::TargetFormats;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::TargetSet;
use crate::render::render_plain as plain;
use crate::render::render_sky::{SKY_SORT_OFFSET, SKY_TAGS};
use crate::render::render_sort::SortKey;
use crate::render::render_sort::back_to_front_split;
use crate::cache::ResourceCaches;
use crate::cache::texture_cache::Refusal;
use crate::cache::geometry_cache::GpuMesh;
use crate::rasterizer::rasterizer_shader_definitions::{FullScreenBindings, FullScreenSlot};
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::rasterizer::rasterizer_shader_definitions::StandardLayout;
use blam_sim::render::render_primitive_halo2::{LAST_SORT_LAYER, TransparentNode, transparent_order};
use blam_sim::render::render_view::View;
use blam_sim::render::render_view::DepthConvention;
use blam_sim::scenario::scenario_level_assembly_halo1::{Halo1TransparentKey, halo1_transparent_order, halo1_z_sort};
use crate::render::render_structure_halo1::{DRAW_BEFORE_WATER_LAYER, IMMEDIATE, TRANSPARENT_WATER, WATER_LAYER};
use crate::rasterizer::rasterizer_states::CompareKey;
use crate::rasterizer::rasterizer_states::PipelineLayoutKey;
use crate::rasterizer::rasterizer_states::PolygonKey;
use crate::rasterizer::rasterizer_states::StencilKey;
use crate::rasterizer::rasterizer_stipple_halo3::{fade_value, tests_fade};
use crate::rasterizer::rasterizer_stipple_odst::fade_byte;
use crate::decorators::decorators_halo4::{h4_fade_value, h4_tests_fade};
use crate::rasterizer::Filter;
use crate::rasterizer::Gpu;
use crate::rasterizer::GpuTexture;
use crate::rasterizer::PassState;
use crate::rasterizer::PipelineDesc;
use crate::rasterizer::PipelineKey;
use crate::rasterizer::PipelineState;
use crate::rasterizer::SamplerState;
use crate::rasterizer::SceneTargets;
use crate::rasterizer::TargetSetId;
use crate::rasterizer::VertexLayoutId;
use crate::rasterizer::with_error_scope;
use blam_tags::math::RealPlane3d;
use blam_tags::math::real_math::dot;
use blam_tags::math::real_math::length;
use blam_tags::math::real_math::unit_or_unchanged as normalize;
use blam_tags::math::matrix_math::transform_point;
use blam_tags::math::matrix_math::transform_vector;
use blam_tags::sort::crt_qsort;
use crate::render::render_visibility::instance_sphere;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render::render_mesh::MeshId;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_scene::Scene;
use crate::render::render_mesh::SortPlane;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_visibility::VisibleSet;
use blam_shade::interface::{
    INSTANCE_GROUP, STORAGE_GROUP, TEXTURE_GROUP, TextureKind as InterfaceTextureKind, UNIFORM_GROUP, WgpuInterface,
};

/// Bytes of one instance record: the transform's three rows, the fade, and
/// the ids (material, cluster, instance, pick).
pub const RECORD_BYTES: usize = 80;

/// Bytes of the per-draw header every pass's uniform block starts with:
/// view-projection, eye (w: exposure), params (x: GL depth fix-up, y and z:
/// viewport, w: time). The material's own uniforms follow.
pub const HEADER_BYTES: usize = 96;

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// POP-IN's control, the old ordering: a draw meeting a texture still
    /// being decoded stops there, asking for neither its other textures nor
    /// its pipeline until that one lands (each a frame's round trip after
    /// the last). Per thread, so other tests drawing at once keep the new.
    pub static OLD_TEXTURE_WAIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// FRAME-PERF: where [`run_frame`] writes each render pass's GPU
    /// begin and end timestamps (`level::frame_perf`), when set.
    pub static STAGE_TIMER: std::cell::RefCell<Option<StageTimer>> = const { std::cell::RefCell::new(None) };
    /// FRAME-PERF's control: the per-frame work as it was before its
    /// caches (every texture group made, Halo 4's globals looked up for
    /// every pass's names and its bound textures made per draw).
    pub static FRAME_CACHES_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// FRAME-PERF's control for one part alone ([`frame_caches_off`]'s names).
    pub static FRAME_PART_OFF: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
    /// Opt-in traces restricted to the measured frames of the editor benchmark.
    pub static TRACE_SUBMISSION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// 1: buffer stage measurements. 2: additionally isolate busy passes
    /// into separate command buffers to time backend encoding at finish.
    pub static PROFILE_STAGES: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    /// Host-provided calling-thread CPU time in microseconds, for separating
    /// scheduled work from elapsed time in the optional stage diagnostic.
    pub static PROFILE_CPU_CLOCK: std::cell::Cell<Option<fn() -> u64>> = const { std::cell::Cell::new(None) };
}

/// FRAME-PERF's optimisations, by the names [`frame_caches_off`] takes.
#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
pub const FRAME_PARTS: [&str; 16] = ["groups", "lights", "globals", "bound", "lightshafts", "bloom", "decorators", "constants", "stage_bindings", "imposter_runs", "compatible_layouts", "buffer_groups", "particle_corners", "pass_inputs", "uniform_last", "campaign"];

/// Whether FRAME-PERF's optimisation `part` is off: all of them under
/// `FRAME_CACHES_OFF`, or those `BABOON_FRAME_OFF` lists (`groups`,
/// `lights`, `globals`, `bound`; for A/B shots). Always on outside tests.
pub fn frame_caches_off(part: &str) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        static LISTED: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        let listed = LISTED.get_or_init(|| std::env::var("BABOON_FRAME_OFF").map(|v| v.split(',').map(str::to_owned).collect()).unwrap_or_default());
        FRAME_CACHES_OFF.get() || FRAME_PART_OFF.get() == Some(part)
            || (FRAME_PART_OFF.get() == Some("campaign") && part.starts_with("campaign_"))
            || (matches!(FRAME_PART_OFF.get(), Some("reach_stages" | "reach_draws")) && matches!(part, "buffer_groups" | "block_spheres" | "particle_corners" | "pass_inputs"))
            || (FRAME_PART_OFF.get() == Some("reach_draws") && matches!(part, "constants" | "stage_bindings" | "imposter_runs" | "compatible_layouts"))
            || listed.iter().any(|p| p == part || (p == "campaign" && part.starts_with("campaign_")))
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        let _ = part;
        false
    }
}

/// FRAME-PERF: a query set taking two timestamps per render pass, and the
/// stage each pair belongs to, in the order written.
#[cfg(any(test, feature = "test-support"))]
pub struct StageTimer {
    pub set: wgpu::QuerySet,
    pub capacity: u32,
    pub names: Vec<&'static str>,
}

#[cfg(any(test, feature = "test-support"))]
impl StageTimer {
    /// The next pair's first index, or `None` when the set is full.
    fn next(&mut self, name: &'static str) -> Option<(wgpu::QuerySet, u32)> {
        let at = self.names.len() as u32 * 2;
        if at + 2 > self.capacity {
            return None;
        }
        self.names.push(name);
        Some((self.set.clone(), at))
    }
}

#[cfg(any(test, feature = "test-support"))]
#[derive(Debug, Clone, Default)]
pub struct StageCost {
    pub name: &'static str,
    pub draws: usize,
    pub groups: u32,
    pub pipelines: u32,
    pub prepare_us: u32,
    pub finish_us: Option<u32>,
    pub prepare_cpu_us: Option<u64>,
    pub finish_cpu_us: Option<u64>,
    /// Combined finish time for commands before this isolated render pass.
    pub preceding_us: u32,
    pub preceding_cpu_us: u64,
    pub storage: u32,
    pub empty_storage: u32,
}

/// What a frame did.
#[derive(Debug, Clone, Default)]
pub struct FrameStats {
    /// Stages recorded.
    pub stages: u32,
    /// Unsupported or provably empty stages.
    pub stages_skipped: u32,
    /// Adjacent stages that continued an open render pass.
    #[cfg(any(test, feature = "test-support"))]
    pub passes_joined: u32,
    /// Instanced draws recorded.
    pub draws: u32,
    /// Instances drawn, over all draws.
    pub instances: u64,
    pub triangles: u64,
    /// Draws skipped because their pipeline is still being built.
    pub draws_waiting: u32,
    /// Of `draws_waiting` (POP-IN's breakdown): draws and depth copies
    /// whose own pipeline is being built ...
    pub waiting_pipelines: u32,
    /// ... full-screen stages whose pipeline is being built ...
    pub waiting_screens: u32,
    /// A required pass is still loading. No frame targets were written;
    /// keep the picture and skip this frame's reads. A pass that failed for
    /// good never holds it: it is in `errors`, and the rest is drawn.
    pub picture_held: bool,
    /// ... and draws waiting on a texture being decoded.
    pub waiting_textures: u32,
    /// Pipeline requests not yet built, after this frame.
    pub pipelines_pending: u32,
    /// Draws skipped because their pipeline failed.
    pub pipelines_failed: u32,
    /// Parts whose material has no pass for the stage's entry.
    pub parts_without_pass: u32,
    /// Parts whose mesh layout is not the one their pass reads.
    pub layout_mismatches: u32,
    /// Textures that could not be made, drawn white instead (a frame
    /// target a stage may not sample included).
    pub missing_textures: u32,
    /// Frame targets bound as material textures.
    pub frame_textures: u32,
    /// Draws dropped because wgpu refused their bind groups.
    pub bind_groups_refused: u32,
    pub texture_uploads: u64,
    pub texture_evictions: u64,
    pub mesh_uploads: u64,
    pub mesh_evictions: u64,
    /// FRAME-PERF: pipelines set (each draw's `set_pipeline` where it
    /// differs from the last in its pass, full-screen stages included).
    pub pipeline_switches: u32,
    /// FRAME-PERF: bind groups made this frame (texture, storage, shared
    /// and full-screen groups).
    pub bind_groups_made: u32,
    /// FRAME-PERF: bytes written to the GPU this frame: the uniform ring
    /// and the instance records.
    pub uniform_bytes: u64,
    pub record_bytes: u64,
    /// FRAME-PERF: CPU microseconds in [`plan_frame`], in preparing the
    /// draws (textures, pipelines, bind groups, uniforms) and in recording
    /// the passes.
    pub plan_us: u32,
    pub prepare_us: u32,
    pub record_us: u32,
    /// Reach player-view queries issued, available and consumed for culling.
    pub occlusion_issued: u32,
    pub occlusion_returned: u32,
    pub occlusion_rejected: u32,
    pub occlusion_clipped: u32,
    /// Returned batches, elapsed µs to collection, GPU ns and age-one results.
    #[cfg(any(test, feature = "test-support"))]
    pub query_timing: [u64; 4],
    #[cfg(any(test, feature = "test-support"))]
    pub viewport_finish_us: u32,
    #[cfg(any(test, feature = "test-support"))]
    pub viewport_submit_us: u32,
    /// Host prefix, through albedo and the viewport tail. Each holds wall
    /// finish/submit and calling-thread CPU finish/submit in microseconds.
    #[cfg(any(test, feature = "test-support"))]
    pub submissions: [[u32; 4]; 3],
    #[cfg(any(test, feature = "test-support"))]
    pub reused_bindings: u32,
    #[cfg(any(test, feature = "test-support"))]
    pub uniform_last_draws: u32,
    #[cfg(any(test, feature = "test-support"))]
    pub stage_costs: Vec<StageCost>,
    #[cfg(any(test, feature = "test-support"))]
    pub storage_counts: [u32; 2],
    /// Distinct failures.
    pub errors: Vec<String>,
    /// Distinct departures from a pass's declarations that the game makes
    /// too (a texture array's layer 0 read through a 2D binding,
    /// `BindNote::as_the_game`): what was bound, not a failure.
    pub notes: Vec<String>,
}

impl FrameStats {
    fn error(&mut self, why: String) {
        if !self.errors.contains(&why) {
            self.errors.push(why);
        }
    }

    fn note(&mut self, what: String) {
        if !self.notes.contains(&what) {
            self.notes.push(what);
        }
    }
}

/// `state` drawn against a read-only depth-stencil attachment
/// ([`StageDesc::depth_read_only`]): depth and stencil writes off.
pub fn read_only_state(mut state: PassState) -> PassState {
    state.depth_write = false;
    if state.stencil != StencilKey::NONE {
        let stencil = wgpu::StencilState { write_mask: 0, ..state.stencil.state() };
        state.stencil = StencilKey::new(&stencil);
    }
    state
}

/// A stage's view and visible set: its own ([`StageDesc::view`]) where it
/// has them, else the frame's.
pub fn stage_view<'a>(stage: &'a StageDesc, view: &'a View, vis: &'a VisibleSet) -> (&'a View, &'a VisibleSet) {
    match &stage.view {
        Some(own) => (&own.view, own.visible.as_ref().unwrap_or(vis)),
        None => (view, vis),
    }
}

/// The key of `pass` drawn into `targets`, with `state_override` (a stage's)
/// replacing the pass's own state. The bind layout is filled in at draw preparation.
pub fn pipeline_key(pass: &PassRef, targets: TargetSetId, state_override: Option<&PassState>) -> PipelineKey {
    PipelineKey {
        vertex: pass.vertex,
        fragment: pass.fragment,
        layout: pass.layout,
        bind_layout: PipelineLayoutKey::Unspecified,
        targets,
        state: state_override.unwrap_or(&pass.state).clone(),
    }
}

/// One instanced draw.
#[derive(Debug, Clone)]
pub struct PlannedBatch {
    /// Run in the frame index buffer (CE surfaces or packed imposters).
    pub frame_indices: Option<Range<u32>>,
    pub key: PipelineKey,
    pub pass: PassRef,
    pub mesh: MeshId,
    pub part: u32,
    pub material: MaterialId,
    /// The scene instance the first record places.
    pub instance: u32,
    /// The walk's unquantized alpha for that instance. A placed decal
    /// consumes this in its own uniform block, outside the instance buffer.
    pub fade: f32,
    /// A Halo 4-family object's fade byte, whose high nibble its stencil
    /// reference holds in the low bits.
    pub object_byte: Option<u8>,
    /// The first record.
    pub first: u32,
    pub count: u32,
}

/// One stage's draws, in order.
#[derive(Debug, Clone, Default)]
pub struct PlannedStage {
    pub batches: Vec<PlannedBatch>,
    /// Parallel to the colour batches, only for ODST's paired stage.
    odst_stipple: Vec<PlannedStipple>,
}

#[derive(Debug, Clone)]
struct PlannedStipple {
    pass: PassRef,
    fade: u8,
}

/// A frame's draws and records.
#[derive(Debug, Clone, Default)]
pub struct FramePlan {
    pub frame_indices: Vec<u32>,
    /// [`RECORD_BYTES`] per record.
    pub records: Vec<u8>,
    /// Each record's scene instance (what [`DrawContext::instances`] holds).
    pub record_instances: Vec<u32>,
    /// One per stage of the frame, in order (empty for non-draw stages).
    pub stages: Vec<PlannedStage>,
    pub parts_without_pass: u32,
    pub layout_mismatches: u32,
    /// Only asks for what its draws need (a loading card's), so it keeps
    /// the instances that draw nothing at this moment.
    pub(crate) warming: bool,
}

impl FramePlan {
    pub fn record_count(&self) -> u32 {
        (self.records.len() / RECORD_BYTES) as u32
    }

    /// Record `index`'s instance index (its third id).
    #[cfg(any(test, feature = "test-support"))]
    pub fn record_instance(&self, index: u32) -> u32 {
        let at = index as usize * RECORD_BYTES + 64 + 8;
        u32::from_le_bytes(self.records[at..at + 4].try_into().expect("four bytes"))
    }
}

struct Item {
    key: PipelineKey,
    pass: PassRef,
    /// The material keeps each instance its own draw
    /// (`MaterialPasses::merges_instances` false): never merged.
    per_instance: bool,
    instance: u32,
    fade: f32,
    mesh: MeshId,
    part: u32,
    material: MaterialId,
}

fn push_record(records: &mut Vec<u8>, scene: &Scene, item: &Item) {
    let instance = &scene.instances[item.instance as usize];
    // A moving instance's transform this frame (`Scene::moving`); `gather`
    // keeps none that is nowhere.
    let placed = scene.placed(item.instance).unwrap_or(instance.transform);
    let cluster = instance.cluster.map_or(u32::MAX, |(bsp, cluster)| u32::from(bsp) << 16 | u32::from(cluster));
    // Append one packed record, instead of twenty independent extensions.
    let t = placed.map(f32::to_bits);
    let words: [u32; RECORD_BYTES / 4] = [
        t[0], t[3], t[6], t[9], t[1], t[4], t[7], t[10], t[2], t[5], t[8], t[11],
        item.fade.to_bits(), 0, 0, 0, item.material.0, cluster, item.instance, instance.pick.0,
    ];
    records.extend_from_slice(bytemuck::cast_slice(&words.map(u32::to_le)));
}

/// The vertex type a material draws an instance with: instanced geometry
/// and objects are `rigid` (each part one node, the instance's matrix,
/// 4-h3-odst-digest instanced geometry), structure is `world`.
pub fn vertex_kind(tags: DrawableTags) -> VertexKind {
    if tags.intersects(DrawableTags::INSTANCE.union(DrawableTags::OBJECT)) { VertexKind::Rigid } else { VertexKind::World }
}

struct VisiblePart<'a> {
    instance: u32,
    fade: f32,
    tags: DrawableTags,
    mesh: MeshId,
    desc: &'a crate::render::render_mesh::MeshDesc,
    part: u32,
    material: MaterialId,
}

/// `part` drawn in `stage` with `pass`.
fn stage_item(stage: &StageDesc, target: TargetSetId, part: &VisiblePart<'_>, pass: PassRef, per_instance: bool) -> Item {
    let mut key = pipeline_key(&pass, target, stage.state_override.as_ref());
    if stage.depth_read_only {
        key.state = read_only_state(key.state);
    }
    Item { key, pass, per_instance, instance: part.instance, fade: part.fade, mesh: part.mesh, part: part.part, material: part.material }
}

/// The draws of `stage` that are not in the frame now but can be in another
/// one ([`MaterialPasses::other_passes`]), which a loading card asks for too.
fn other_items(stage: &StageDesc, scene: &Scene, vis: &VisibleSet, target: TargetSetId) -> Vec<Item> {
    let mut items = Vec::new();
    for &(index, fade) in &vis.instances {
        let Some(instance) = scene.instances.get(index as usize).filter(|instance| instance.tags.intersects(stage.select.tags)) else { continue };
        let Some(mesh) = scene.meshes.get(instance.mesh.0 as usize) else { continue };
        for (p, part) in mesh.desc.parts.iter().enumerate().filter(|(_, part)| stage.select.pass.admits(part.kind)) {
            let Some(material) = scene.materials.get(part.material.0 as usize) else { continue };
            for pass in material.passes.other_passes(stage.entry, vertex_kind(instance.tags)) {
                if pass.layout != mesh.desc.layout_id() {
                    continue;
                }
                let part = VisiblePart {
                    instance: index, fade, tags: instance.tags, mesh: instance.mesh,
                    desc: &mesh.desc, part: p as u32, material: part.material,
                };
                items.push(stage_item(stage, target, &part, pass, true));
            }
        }
    }
    items
}

/// The parts in view that `stage` selects, whether or not their material has
/// a pass for it: Halo CE's structure `runs`, then the visible instances'.
fn visible_parts<'a>(
    stage: &'a StageDesc, scene: &'a Scene, vis: &'a VisibleSet,
    runs: Option<&'a [Option<crate::render::render_structure_halo1::surfaces::Run>]>, warming: bool,
) -> impl Iterator<Item = VisiblePart<'a>> {
    let structure = runs.into_iter().flatten().flatten().filter_map(move |run| {
        let instance = scene.instances.get(run.instance as usize)?;
        if !instance.tags.intersects(stage.select.tags) {
            return None;
        }
        let desc = &scene.meshes[instance.mesh.0 as usize].desc;
        let part = desc.parts.get(run.part as usize)?;
        stage.select.pass.admits(part.kind).then_some(VisiblePart {
            instance: run.instance, fade: 1.0, tags: instance.tags, mesh: instance.mesh,
            desc, part: run.part, material: part.material,
        })
    });
    let instances = vis.instances.iter().filter_map(move |&(index, fade)| {
        let instance = scene.instances.get(index as usize)?;
        if runs.is_some() && instance.tags == DrawableTags::STRUCTURE {
            return None;
        }
        if !instance.tags.intersects(stage.select.tags) {
            return None;
        }
        // A moving instance that is nowhere this frame draws nothing. A
        // loading card still asks for it: it can be somewhere the next.
        if !warming && scene.moving.contains_key(&index) && scene.placed(index).is_none() {
            return None;
        }
        let mesh = scene.meshes.get(instance.mesh.0 as usize)?;
        Some((index, fade, instance, &mesh.desc))
    }).flat_map(move |(index, fade, instance, mesh)| {
        let receivers = if let StageKind::CeReceivers(receivers) = &stage.kind { Some(receivers) } else { None };
        let selected = receivers.into_iter().flat_map(move |r| r.parts(index)).map(|p| p as usize);
        let halo3_parts = match &stage.kind {
            StageKind::Halo3ClusterParts(parts) => parts.get(&index),
            _ => None,
        };
        let ordinary = 0..if receivers.is_some() || halo3_parts.is_some() { 0 } else { mesh.parts.len() };
        let mixed = match &stage.kind {
            StageKind::ReachMixed { two_pass, far } => two_pass.get(&index).map(|parts| (parts, *far)),
            _ => None,
        };
        ordinary.chain(selected).chain(halo3_parts.into_iter().flatten().copied()).filter_map(move |p| {
            if mixed.is_some_and(|(parts, far)| parts.contains(&p) == far) {
                return None;
            }
            let part = mesh.parts.get(p)?;
            stage.select.pass.admits(part.kind).then_some(VisiblePart {
                instance: index,
                fade,
                tags: instance.tags,
                mesh: instance.mesh,
                desc: mesh,
                part: p as u32,
                material: part.material,
            })
        })
    });
    structure.chain(instances)
}

fn gather(
    stage: &StageDesc, scene: &Scene, vis: &VisibleSet, target: TargetSetId,
    layouts: &mut [Option<VertexLayoutId>], plan: &mut FramePlan,
    runs: Option<&[Option<crate::render::render_structure_halo1::surfaces::Run>]>,
) -> Vec<Item> {
    let visible_parts = visible_parts(stage, scene, vis, runs, plan.warming);
    let shadow_policy_queue = matches!(stage.order, DrawOrder::ShadowedTransparents { .. });
    let item_of = |part: VisiblePart<'_>| {
        let material = scene.materials.get(part.material.0 as usize)?;
        let Some(pass) = material.passes.pass(stage.entry, vertex_kind(part.tags)) else {
            plan.parts_without_pass += 1;
            return None;
        };
        // Each drawn mesh's layout id is worked out once per frame.
        let layout = *layouts[part.mesh.0 as usize].get_or_insert_with(|| part.desc.layout_id());
        if pass.layout != layout {
            plan.layout_mismatches += 1;
            return None;
        }
        let per_instance = shadow_policy_queue || matches!(stage.kind, StageKind::OdstStipplePairs) || !material.passes.merges_instances(stage.entry);
        Some(stage_item(stage, target, &part, pass, per_instance))
    };
    let DrawOrder::ShadowedTransparents { capacity } = stage.order else {
        return visible_parts.filter_map(item_of).collect();
    };
    // render_albedo submits structure, then objects, then the sky (Halo 4
    // MCC 0x1408B7900, H2AMP 0x1408B4780). Partition only matching parts,
    // preserving traversal order within each group. All groups share the
    // cap, and a missing shader still uses its slot before drawing is tried.
    let mut queues = [Vec::new(), Vec::new(), Vec::new()];
    for part in visible_parts {
        let group = if part.tags.intersects(DrawableTags::SKY) {
            2
        } else if part.tags.intersects(DrawableTags::OBJECT) {
            1
        } else {
            0
        };
        if queues[group].len() < capacity {
            queues[group].push(part);
        }
        if queues[0].len() == capacity {
            break;
        }
    }
    queues.into_iter().flatten().take(capacity).filter_map(item_of).collect()
}

/// Where a transparent part sorts from: its sorting record placed by the
/// instance, else the instance's origin (1-h3-level §2.2); a structure part
/// with no record sorts from its mesh's centre.
fn sort_centroid(scene: &Scene, index: u32, part: u32) -> [f32; 3] {
    let instance = &scene.instances[index as usize];
    let mesh = &scene.meshes[instance.mesh.0 as usize];
    // A moving instance sorts from where it is this frame.
    let t = scene.placed(index).unwrap_or(instance.transform);
    match mesh.desc.parts[part as usize].sort {
        Some(sort) => {
            let time = scene.constants.view.time;
            let point = scene.moving.get(&index).map_or(sort.position, |motion| motion.pose_sort_point(part as usize, sort.position, time));
            transform_point(&t, point)
        }
        None if instance.tags.intersects(DrawableTags::STRUCTURE) => transform_point(&t, mesh.desc.bounds.center()),
        None => [t[9], t[10], t[11]],
    }
}

/// A transparent part's sorting plane placed by its instance
/// (`matrix4x3_transform_plane` of the record's plane by the instance's
/// transform, Ares `render_structure.cpp:579`); `None` for a part that
/// sorts as a point.
fn sort_plane(scene: &Scene, item: &Item) -> Option<SortPlane> {
    let instance = &scene.instances[item.instance as usize];
    let sort = scene.meshes[item.mesh.0 as usize].desc.parts[item.part as usize].sort?.plane?;
    let [i, j, k, d] = sort.plane;
    let scale = length([i, j, k]);
    if scale <= 0.0 {
        return Some(sort);
    }
    let unit = [i / scale, j / scale, k / scale];
    let t = scene.placed(item.instance).unwrap_or(instance.transform);
    let normal = normalize(transform_vector(&t, unit));
    let on_plane = transform_point(&t, unit.map(|x| x * d / scale));
    // The normal keeps its length, which `add_element` tests.
    Some(SortPlane { plane: [normal[0] * scale, normal[1] * scale, normal[2] * scale, dot(normal, on_plane) * scale], radius: sort.radius })
}

fn order(stage: &StageDesc, items: Vec<Item>, scene: &Scene, view: &View) -> Vec<Item> {
    if items.len() < 2 && stage.order != DrawOrder::BackToFront {
        return items;
    }
    if matches!(stage.kind, StageKind::CeStructure(_) | StageKind::CeReceivers(_)) && stage.order == DrawOrder::StateSorted {
        // The run table already follows lightmap and material tag order.
        return items;
    }
    if matches!(stage.order, DrawOrder::ShadowedTransparents { .. }) {
        return items;
    }
    // Pipelines rank by first appearance, so state sorting keeps the
    // pipeline order the visible set suggests. Keys are worked out once per
    // item, not per comparison.
    let state_keys = || {
        let mut ranks: HashMap<&PipelineKey, u32> = HashMap::new();
        items.iter().map(|item| {
            let next = ranks.len() as u32;
            let rank = *ranks.entry(&item.key).or_insert(next);
            (rank, item.material.0, item.mesh.0, item.part)
        }).collect::<Vec<_>>()
    };
    let mut order: Vec<usize> = (0..items.len()).collect();
    match stage.order {
        DrawOrder::StateSorted => {
            let state = state_keys();
            order.sort_by_key(|&i| state[i]);
        }
        DrawOrder::FrontToBack => {
            let state = state_keys();
            // Batches stay whole; they draw nearest first, and within each
            // the instances near to far.
            let depths: Vec<f32> = items
                .iter()
                .map(|item| instance_sphere(scene, item.instance).map_or(0.0, |s| view.depth_of(s.center)))
                .collect();
            let mut nearest: HashMap<(u32, u32, u32, u32), f32> = HashMap::new();
            for (key, depth) in state.iter().zip(&depths) {
                let entry = nearest.entry(*key).or_insert(f32::INFINITY);
                *entry = entry.min(*depth);
            }
            let group: Vec<f32> = state.iter().map(|key| nearest[key]).collect();
            order.sort_by(|&a, &b| {
                group[a].total_cmp(&group[b]).then(state[a].cmp(&state[b])).then(depths[a].total_cmp(&depths[b]))
            });
        }
        DrawOrder::BackToFront => {
            // An element the material queues per view (`view_sort`) sorts
            // from its own point and plane with offset 0.
            let queued: Vec<Option<([f32; 3], SortPlane)>> = items.iter().map(|item| scene.materials[item.material.0 as usize].passes.view_sort(view)).collect();
            let centroids: Vec<[f32; 3]> = items.iter().zip(&queued).map(|(item, queued)| queued.map_or_else(|| sort_centroid(scene, item.instance, item.part), |(point, _)| point)).collect();
            let keys: Vec<SortKey> = items
                .iter()
                .zip(&centroids)
                .zip(&queued)
                .map(|((item, &centroid), queued)| {
                    let material = &scene.materials[item.material.0 as usize].passes;
                    let farther = scene.meshes[item.mesh.0 as usize].desc.parts[item.part as usize].sort.map_or(0.0, |sort| sort.farther);
                    let sky = if scene.instances[item.instance as usize].tags == SKY_TAGS { SKY_SORT_OFFSET } else { 0.0 };
                    let offset = if queued.is_some() { 0.0 } else { material.sort_offset() + farther + sky };
                    SortKey::new(view, material.sort_layer(), centroid, offset)
                })
                .collect();
            let planes: Vec<Option<SortPlane>> = items.iter().zip(&queued).map(|(item, queued)| queued.map_or_else(|| sort_plane(scene, item), |(_, plane)| Some(plane))).collect();
            order = back_to_front_split(view, &keys, &centroids, &planes);
        }
        DrawOrder::Halo2Transparents => order = halo2_transparent_order(scene, &items, view),
        DrawOrder::ClusterTwoPass => {
            // Within a group the visible set's order, not the pipelines':
            // MCC Reach's `s_visible_structure_part_iterator_two_pass__iterate_all_parts`
            // (reach_tag_test `0x140809250`) walks each visible cluster's
            // instances in the visible instance list's order as collected
            // (`collect_cluster_instanced_geometry_from_projections`), then
            // each instance's parts in order. A clipped card's lit draw
            // passes over what is behind it (its clip reads the albedo
            // target's alpha, the far tree's), and what draws after it there
            // relights the pixel: sorted by pipeline, a near pine card could
            // come after the far pines it covers and darken them (FALLS-3,
            // the user's f15 shots 442/443).
            let keys = cluster_two_pass_keys(scene, &items);
            order.sort_by_key(|&i| (keys[i], i));
        }
        DrawOrder::ShadowedTransparents { .. } => unreachable!("already in queue order"),
    }
    if frame_caches_off("campaign_order") {
        let mut slots: Vec<Option<Item>> = items.into_iter().map(Some).collect();
        return order.iter().filter_map(|&i| slots[i].take()).collect();
    }
    let mut items = items;
    // Halo 2's list holds only so many nodes: the items past them go.
    items.truncate(order.len());
    permute(&mut items, &mut order);
    items
}

/// [`DrawOrder::Halo2Transparents`]' order of `items`. A part's passes, one
/// item each, are one node of the game's list, whose draw runs them all
/// (MCC Sapien `0x81F630`). The items of nodes past the end of the list are
/// left out.
fn halo2_transparent_order(scene: &Scene, items: &[Item], view: &View) -> Vec<usize> {
    let part = |item: &Item| &scene.meshes[item.mesh.0 as usize].desc.parts[item.part as usize];
    let range = |item: &Item| (item.instance, part(item).index_start, part(item).index_count);
    let mut nodes = Vec::new();
    let mut runs: Vec<Range<usize>> = Vec::new();
    for run in items.chunk_by(|a, b| range(a) == range(b)) {
        let start = runs.last().map_or(0, |run| run.end);
        runs.push(start..start + run.len());
        let item = &run[0];
        let passes = &scene.materials[item.material.0 as usize].passes;
        // No shader's flags place an effect's node.
        let effect = scene.instances[item.instance as usize].tags.intersects(DrawableTags::PARTICLES);
        let layer = if effect { SortLayer(LAST_SORT_LAYER) } else { passes.sort_layer() };
        let center = sort_centroid(scene, item.instance, item.part);
        let farther = part(item).sort.map_or(0.0, |sort| sort.farther);
        nodes.push(TransparentNode {
            layer: layer.0,
            z: SortKey::new(view, layer, center, passes.sort_offset() + farther).z_sort,
            center,
            plane: sort_plane(scene, item).map(|SortPlane { plane: [i, j, k, d], .. }| RealPlane3d { i, j, k, d }),
        });
    }
    transparent_order(&nodes, view.position).into_iter().flat_map(|node| runs[node].clone()).collect()
}

/// The order `rasterizer_transparent_geometry_draw` (tag_test `0x83D980`)
/// gives Halo CE's `draw before water` and water groups, `items`. It sorts
/// every queued group in one list and draws the head of it before the detail
/// objects. The comparator never orders two waters
/// ([`halo1_transparent_order`]), so where the sort's swaps leave them
/// depends on the whole list: `parts` is every transparent part in view, in
/// the order `items` came from. A surface's passes, one part each, are one
/// group.
///
/// Particles and other effects are queued too, last, but are not in `parts`.
fn ce_water_order<'a>(scene: &Scene, items: &[Item], parts: impl Iterator<Item = VisiblePart<'a>>, view: &View) -> Vec<usize> {
    struct Group {
        key: Halo1TransparentKey,
        structure: bool,
        items: Range<usize>,
    }
    if items.len() < 2 {
        return (0..items.len()).collect();
    }
    let parts: Vec<VisiblePart<'_>> = parts.collect();
    let surfaces = |part: &VisiblePart<'_>| {
        let range = &part.desc.parts[part.part as usize];
        (part.instance, range.index_start, range.index_count)
    };
    let passes = |material: MaterialId| scene.materials.get(material.0 as usize).map(|entry| &entry.passes);
    let mut groups = Vec::new();
    let mut next = 0;
    for run in parts.chunk_by(|a, b| surfaces(a) == surfaces(b)) {
        let start = next;
        for part in run {
            if items.get(next).is_some_and(|item| (item.instance, item.part) == (part.instance, part.part)) {
                next += 1;
            }
        }
        // A decal draws when it is submitted and is never queued.
        let at_once = |part: &VisiblePart<'_>| passes(part.material).is_some_and(|passes| passes.pass(IMMEDIATE, vertex_kind(part.tags)).is_some());
        if start == next && run.iter().all(at_once) {
            continue;
        }
        let layer = items[start..next].first().and_then(|item| passes(item.material)).map(|passes| passes.sort_layer());
        let VisiblePart { instance, part, tags, .. } = run[0];
        groups.push(Group {
            key: Halo1TransparentKey {
                draw_before_water: layer == Some(DRAW_BEFORE_WATER_LAYER),
                water: layer == Some(WATER_LAYER),
                first_person: false,
                z_sort: halo1_z_sort(view.position, view.forward, sort_centroid(scene, instance, part)),
                effect_object: 0,
                cortana: false,
            },
            structure: !tags.intersects(DrawableTags::OBJECT),
            items: start..next,
        });
    }
    // The objects are submitted before the structure (`render_window`
    // tag_test `0x827110`).
    groups.sort_by_key(|group| group.structure);
    crt_qsort(&mut groups, |a, b| halo1_transparent_order(&a.key, &b.key));
    groups.into_iter().flat_map(|group| group.items).collect()
}

/// [`DrawOrder::ClusterTwoPass`]'s group of each item: (0 objects, 1
/// structure and instanced geometry, 2 the rest), the cluster's rank in
/// the order the items first reach it, then 0 for instanced geometry and
/// 1 for structure. An instanced item takes the cluster of the next
/// structure item after it (the visible set lists each cluster's collected
/// instances, then its structure: Reach's `ReachInstanceOrder::arrange`),
/// else its own. An instance or structure part without a cluster ranks
/// after every cluster.
fn cluster_two_pass_keys(scene: &Scene, items: &[Item]) -> Vec<(u8, u32, u8)> {
    let mut ranks: HashMap<(u8, u16), u32> = HashMap::new();
    // The cluster of the next structure item after each item.
    let mut next_structure: Vec<Option<(u8, u16)>> = vec![None; items.len()];
    let mut following = None;
    for (i, item) in items.iter().enumerate().rev() {
        next_structure[i] = following;
        let instance = &scene.instances[item.instance as usize];
        if instance.tags.intersects(DrawableTags::STRUCTURE) && !instance.tags.intersects(DrawableTags::OBJECT) && instance.cluster.is_some() {
            following = instance.cluster;
        }
    }
    items
        .iter()
        .enumerate()
        .map(|(i, item)| {
            let instance = &scene.instances[item.instance as usize];
            let tags = instance.tags;
            if tags.intersects(DrawableTags::OBJECT) {
                return (0, 0, 0);
            }
            let instanced = tags.intersects(DrawableTags::INSTANCE);
            if !instanced && !tags.intersects(DrawableTags::STRUCTURE) {
                return (2, 0, 0);
            }
            #[cfg(any(test, feature = "test-support"))]
            let own = OWN_CLUSTER_KEYS.with(std::cell::Cell::get);
            #[cfg(not(any(test, feature = "test-support")))]
            let own = false;
            let cluster = if instanced && !own { next_structure[i].or(instance.cluster) } else { instance.cluster };
            let rank = cluster.map_or(u32::MAX, |cluster| {
                let next = ranks.len() as u32;
                *ranks.entry(cluster).or_insert(next)
            });
            (1, rank, u8::from(!instanced))
        })
        .collect()
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test control: [`DrawOrder::ClusterTwoPass`] keys instanced items by
    /// their own (first bucket) cluster, and the Reach walk leaves the cull's
    /// order (`debug_frame::walk_level`): the order before IGORDER.
    pub static OWN_CLUSTER_KEYS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `order[destination]` is the source. Walk each permutation cycle once,
/// returning the indices to identity as we go. Already sorted runs do not
/// move, and no second array of shader passes is allocated.
fn permute<T>(items: &mut [T], order: &mut [usize]) {
    assert_eq!(items.len(), order.len());
    for start in 0..order.len() {
        let mut at = start;
        while order[at] != start {
            let next = std::mem::replace(&mut order[at], at);
            assert_ne!(at, next, "draw order is not a permutation");
            items.swap(at, next);
            at = next;
        }
        order[at] = at;
    }
}

/// Plan `frame`'s draws of `vis` from `view` into targets of `formats`
/// (a stage with its own view draws its own view and visible set).
pub fn plan_frame(frame: &FrameDesc, scene: &Scene, vis: &VisibleSet, view: &View, formats: &TargetFormats) -> FramePlan {
    let prepared = crate::render::render_lens_flares_halo4::prepare_level_flare_stages(frame, scene, vis);
    plan_prepared_frame(prepared.as_ref().unwrap_or(frame), scene, vis, view, formats, false, false)
}

fn plan_prepared_frame(frame: &FrameDesc, scene: &Scene, vis: &VisibleSet, view: &View, formats: &TargetFormats, defer_cards: bool, warming: bool) -> FramePlan {
    use crate::effects::decals::{DECAL_ALBEDO_ENTRY, DECAL_BUMP_ENTRY, DECAL_LIT_ENTRY};
    let mut plan = FramePlan { stages: Vec::with_capacity(frame.stages.len()), warming, ..Default::default() };
    let mut layouts: Vec<Option<VertexLayoutId>> = vec![None; scene.meshes.len()];
    let mut ce_parts = crate::render::render_structure_halo1::clip::PartClip::default();
    let mut lists = HashMap::new();
    for stage in &frame.stages {
        let mut planned = PlannedStage::default();
        if defer_cards && stage.entry == crate::structures::structure_instance_imposters_reach::IMPOSTER {
            plan.stages.push(planned);
            continue;
        }
        if stage.kind.is_draw() {
            let (view, vis) = stage_view(stage, view, vis);
            let runs = if let StageKind::CeStructure(surface) = &stage.kind {
                let key = (Arc::as_ptr(surface), std::ptr::from_ref(vis));
                let runs = lists.entry(key).or_insert_with(|| surface.collect(scene, vis, &mut plan.frame_indices));
                Some(runs.as_slice())
            } else { None };
            let items = gather(stage, scene, vis, stage.targets.id(formats), &mut layouts, &mut plan, runs);
            // Reach marks receivers for the entire visible decal system.
            // Only the final draw can be dropped for a clipped world-space
            // projector. Keep the marks, sorting ranks and loading requests.
            let decal_clip = if !warming && matches!(stage.entry, DECAL_ALBEDO_ENTRY | DECAL_BUMP_ENTRY | DECAL_LIT_ENTRY)
                && frame.stages.iter().any(|s| s.entry == crate::render::views::render_player_view_reach::SINGLE_PASS_FAR)
                && !frame_caches_off("campaign_reach_decals")
            {
                crate::render::render_visibility::WorldClipVolume::new(view)
            } else { None };
            let mut clip = if !warming && runs.is_none() && !matches!(stage.kind, StageKind::CeReceivers(_)) {
                ce_parts.for_stage(stage.entry, view, scene)
            } else { None };
            let imposter_runs = stage.entry == crate::structures::structure_instance_imposters_reach::IMPOSTER
                && !frame_caches_off("imposter_runs");
            let h4_runs = crate::structures::structure_instance_imposters_halo4::h4_imposter_runs(stage);
            // The preload walk records nothing. Sorting, packing dynamic
            // index runs and writing GPU records would all be thrown away.
            let items = if warming {
                let mut items = items;
                items.extend(other_items(stage, scene, vis, stage.targets.id(formats)));
                items
            } else if matches!(stage.kind, StageKind::CeStructure(_)) && stage.entry == TRANSPARENT_WATER {
                let mut order = ce_water_order(scene, &items, visible_parts(stage, scene, vis, runs, warming), view);
                let mut items = items;
                permute(&mut items, &mut order);
                items
            } else {
                order(stage, items, scene, view)
            };
            for mut item in items {
                // Cull after ordering so first-appearance pipeline ranks
                // remain identical for coplanar surfaces.
                if clip.as_mut().is_some_and(|c| c.excludes(scene, item.instance, item.mesh, item.part)) {
                    continue;
                }
                if let Some(clip) = &decal_clip
                    && !scene.moving.contains_key(&item.instance)
                    && scene.instances[item.instance as usize].transform == blam_tags::math::matrix_math::IDENTITY_TRANSFORM
                    && clip.excludes(&scene.meshes[item.mesh.0 as usize].desc.bounds)
                {
                    continue;
                }
                // Keep the original sort keys. The captured stencil state
                // affects the draw and its run boundaries, not its order.
                let stipple = stage.h4_stipple_byte(item.instance);
                if let Some((byte, inverted)) = stipple {
                    if !warming && !inverted && byte == 0 {
                        continue;
                    }
                    item.key.state.stencil = crate::decorators::decorators_halo4::h4_stencil_mode(if inverted { 20 } else { 16 });
                    if stage.depth_read_only {
                        item.key.state = read_only_state(item.key.state);
                    }
                }
                // Halo 3 calls no draw for a fade byte of zero (halo3_sapien
                // 0x1407F4F00), whose level would still pass two pixels in 64.
                let dithered = tests_fade(item.key.state.stencil);
                if !warming && dithered && fade_byte(item.fade) == 0 {
                    continue;
                }
                let object_byte = if stipple.is_none() { h4_object_byte(scene, &item) } else { None };
                if !warming && object_byte == Some(0) {
                    continue;
                }
                let same_reference = |last: &PlannedBatch| {
                    let level = |fade: Option<(u8, bool)>| fade.map(|(byte, _)| byte >> 4);
                    level(stipple) == level(stage.h4_stipple_byte(last.instance))
                        && object_byte.map(|byte| byte >> 4) == last.object_byte.map(|byte| byte >> 4)
                        && (!dithered || fade_value(fade_byte(item.fade), 0) == fade_value(fade_byte(last.fade), 0))
                };
                let frame_indices = match &stage.kind {
                    StageKind::CeReceivers(source) => source.collect(item.instance, item.part, scene, &mut plan.frame_indices),
                    // Explicit 117 reads world-space vertices, the BSP atlas
                    // and the view. Append only consecutive parts with the
                    // same stencil reference in the existing order.
                    StageKind::Draw | StageKind::H4InstanceStipple { .. } if !warming && (imposter_runs || h4_runs) => {
                        let desc = &scene.meshes[item.mesh.0 as usize].desc;
                        let part = &desc.parts[item.part as usize];
                        let indices = if h4_runs {
                            if item.key.state.polygon.topology() == wgpu::PrimitiveTopology::TriangleList
                                && scene.materials[item.material.0 as usize].passes.shares_imposter_parameters(stage.entry)
                            {
                                crate::structures::structure_instance_imposters_halo4::h4_imposter_run_indices(desc, item.part)
                            } else {
                                None
                            }
                        } else {
                            let from = part.index_start as usize;
                            Some(&desc.indices[from..from + part.index_count as usize])
                        };
                        if let Some(indices) = indices {
                            let start = plan.frame_indices.len() as u32;
                            plan.frame_indices.extend_from_slice(indices);
                            let end = plan.frame_indices.len() as u32;
                            if let Some(last) = planned.batches.last_mut()
                                && last.material == item.material && last.key == item.key
                                && same_reference(last)
                                && Arc::ptr_eq(&scene.meshes[last.mesh.0 as usize].desc.vertices, &desc.vertices)
                                && let Some(range) = &mut last.frame_indices
                            {
                                range.end = end;
                                continue;
                            }
                            Some(start..end)
                        } else {
                            None
                        }
                    }
                    _ => runs.and_then(|runs| runs.get(item.material.0 as usize)?.as_ref().map(|r| r.indices.clone())),
                };
                if frame_indices.as_ref().is_some_and(Range::is_empty) {
                    continue;
                }
                if matches!(stage.kind, StageKind::OdstStipplePairs) {
                    use crate::rasterizer::rasterizer_stipple_odst::STIPPLE;

                    let material = &scene.materials[item.material.0 as usize].passes;
                    let vertex = vertex_kind(scene.instances[item.instance as usize].tags);
                    let Some(pass) = material.pass(STIPPLE, vertex) else {
                        plan.parts_without_pass += 1;
                        continue;
                    };
                    if pass.layout != item.pass.layout {
                        plan.layout_mismatches += 1;
                        continue;
                    }
                    planned.odst_stipple.push(PlannedStipple { pass, fade: fade_byte(item.fade) });
                }
                let first = plan.record_instances.len() as u32;
                if !warming {
                    push_record(&mut plan.records, scene, &item);
                }
                plan.record_instances.push(item.instance);
                let merged = !item.per_instance && planned.batches.last_mut().is_some_and(|last| {
                    let same = last.key == item.key && last.mesh == item.mesh && last.part == item.part && last.material == item.material
                        && same_reference(last);
                    if same && last.first + last.count == first {
                        last.count += 1;
                        true
                    } else {
                        false
                    }
                });
                if !merged {
                    planned.batches.push(PlannedBatch {
                        frame_indices,
                        key: item.key,
                        pass: item.pass,
                        mesh: item.mesh,
                        part: item.part,
                        material: item.material,
                        instance: item.instance,
                        fade: item.fade,
                        object_byte,
                        first,
                        count: 1,
                    });
                }
            }
        }
        plan.stages.push(planned);
    }
    plan
}

/// The fade byte a Halo 4-family object draws under. The object's setter
/// gives every pass that draws it in stencil mode 16 its own byte, the
/// albedo, the lighting, the spots and the transparent queues alike (Halo 4
/// Sapien 0x140C7E960, H2AMP Sapien 0x140C7CFD0), and a byte of zero draws
/// nothing (0x140C7C6A0, 0x140C7AD10). What else draws in that mode has a
/// byte of its own.
fn h4_object_byte(scene: &Scene, item: &Item) -> Option<u8> {
    let object = h4_tests_fade(item.key.state.stencil) && scene.instances[item.instance as usize].tags.intersects(DrawableTags::OBJECT);
    object.then(|| fade_byte(item.fade))
}

/// The per-draw header.
fn header(view: &View, scene: &Scene) -> Vec<u8> {
    let vp = view.view_projection();
    let mut bytes = Vec::with_capacity(HEADER_BYTES);
    for column in vp {
        for value in column {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    let exposure = scene.constants.view.exposure;
    let fixup = if view.depth == DepthConvention::GlFixup { 1.0 } else { 0.0 };
    let p = view.position;
    for value in [p[0], p[1], p[2], exposure, fixup, view.size[0] as f32, view.size[1] as f32, scene.constants.view.time] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// A draw ready to record.
#[derive(Clone)]
struct Prepared {
    uniform_last: bool,
    scissor: Option<[u32; 4]>,
    frame_indices: bool,
    pipeline: Arc<wgpu::RenderPipeline>,
    layout: Arc<StandardLayout>,
    mesh: Arc<GpuMesh>,
    textures: wgpu::BindGroup,
    offset: u32,
    indices: Range<u32>,
    /// The GPU instances: the batch's records, or `0..n` for a mesh with a
    /// per-instance stream.
    instances: Range<u32>,
    /// The bound streams' buffers, at vertex buffer slots 1, 2, ...
    streams: Vec<usize>,
    /// The material's blend constant, if it has one.
    blend_constant: Option<[f64; 4]>,
    /// The material's own stencil reference, if it has one.
    stencil_reference: Option<u32>,
    /// The draw's storage group, when its pass reads storage buffers (the
    /// layout's group 2 then has their bindings; else the shared empty
    /// group is bound).
    storage: Option<wgpu::BindGroup>,
}

/// A full-screen stage ready to record.
struct PreparedFullScreen {
    pipeline: Arc<wgpu::RenderPipeline>,
    inputs: wgpu::BindGroup,
    remember: Option<(FullScreenSlot, FullScreenBindings)>,
}

/// What preparing a draw reads.
struct Context<'a> {
    gpu: &'a Gpu,
    scene: &'a Scene,
    frame: &'a FrameDesc,
    formats: &'a TargetFormats,
    out: &'a SceneTargets,
    extra: &'a [Arc<GpuTexture>],
    /// Per [`TargetRef::index`]: a depth-only view of a target with a
    /// stencil aspect, what sampling it binds.
    depth_views: &'a [Option<wgpu::TextureView>],
    empty_distortion: Option<crate::render::render_distortions::EmptyDistortion>,
    preparing_stage: Cell<usize>,
    distortion_sampled: Cell<bool>,
}

impl Context<'_> {
    fn target(&self, target: TargetRef) -> Option<&GpuTexture> {
        match target {
            TargetRef::Hdr => Some(&self.out.hdr),
            TargetRef::Ldr => Some(&self.out.ldr),
            TargetRef::Depth => Some(&self.out.depth),
            TargetRef::Frame(i) => self.extra.get(i as usize).map(|t| &**t),
        }
    }

    fn distortion_to_skip(&self) -> Option<&crate::render::render_distortions::EmptyDistortion> {
        let chain = self.empty_distortion.as_ref()?;
        if self.distortion_sampled.get() {
            return None;
        }
        let color = self.target(chain.targets.color)?;
        let copy = self.target(chain.targets.copy)?;
        let map = self.target(chain.targets.distortion)?;
        if color.format.has_depth_aspect() || color.format != copy.format || color.size != copy.size
            || map.format != crate::render::render_distortions::DISTORTION_FORMAT
        {
            return None;
        }
        let viewport = self.frame.stages[chain.accumulate].view.as_ref().and_then(|view| view.viewport);
        if let Some([x, y, w, h]) = viewport
            && (w == 0 || h == 0 || u64::from(x) + u64::from(w) > u64::from(map.size[0])
                || u64::from(y) + u64::from(h) > u64::from(map.size[1]))
        {
            return None;
        }
        Some(chain)
    }

    /// Whether copying `from` to `to` is a depth copy: both targets exist
    /// and have a depth aspect.
    fn depth_copy(&self, from: TargetRef, to: TargetRef) -> bool {
        let depth = |target| self.target(target).is_some_and(|t| t.format.has_depth_aspect());
        depth(from) && depth(to)
    }

    /// The view a pass samples `target` through: its depth aspect alone
    /// for a depth-stencil format.
    fn sample_view(&self, target: TargetRef) -> Option<&wgpu::TextureView> {
        self.depth_views
            .get(target.index() as usize)
            .and_then(Option::as_ref)
            .or_else(|| self.target(target).map(|t| &t.view))
    }

    /// Whether `stage` may sample `target` as a material texture of
    /// `kind`: whether it can be filtered, or why it cannot be bound.
    fn frame_texture(&self, stage: &StageDesc, target: TargetRef, kind: InterfaceTextureKind) -> Result<bool, String> {
        let name = stage.name;
        let format = self.formats.of(target).ok_or_else(|| format!("stage {name} samples frame target {target:?}, which the frame does not have"))?;
        if !matches!(kind, InterfaceTextureKind::D2) {
            return Err(format!("stage {name} samples frame target {target:?} as a {kind:?} texture; frame targets are 2D"));
        }
        if stage.targets.color.contains(&target) {
            return Err(format!("stage {name} samples frame target {target:?}, which it renders to"));
        }
        if stage.targets.depth == Some(target) && !stage.depth_read_only {
            return Err(format!("stage {name} samples its depth target {target:?} without depth_read_only"));
        }
        let aspect = format.is_depth_stencil_format().then_some(wgpu::TextureAspect::DepthOnly);
        let features = if self.gpu.has(wgpu::Features::FLOAT32_FILTERABLE) { wgpu::Features::FLOAT32_FILTERABLE } else { wgpu::Features::empty() };
        match format.sample_type(aspect, Some(features)) {
            Some(wgpu::TextureSampleType::Float { filterable }) => Ok(filterable),
            Some(wgpu::TextureSampleType::Depth) => Ok(false),
            _ => Err(format!("stage {name} samples frame target {target:?} of format {format:?}, which a float texture cannot read")),
        }
    }
}

/// What one draw is drawn with, from its stage.
#[derive(Clone, Copy)]
struct DrawInputs<'a> {
    view: &'a View,
    /// The per-draw header of the stage's view.
    header: &'a [u8],
    /// The draw's scene instances, in record order.
    instances: &'a [u32],
    odst_fade: Option<u8>,
}

/// What a texture slot binds.
enum Slot {
    Cached(Arc<GpuTexture>),
    Target(TargetRef),
}

fn use_uniform_last(shaders: &crate::rasterizer::rasterizer_shader_definitions::ShaderCache, key: &mut PipelineKey) -> bool {
    let Some((vertex, stage)) = shaders.uniform_last(key.vertex) else { return false };
    if frame_caches_off("campaign_metal") && !matches!(stage.label, "reach object" | "reach decorator") {
        return false;
    }
    if let Some(id) = key.fragment {
        let Some(&(fragment, _)) = shaders.uniform_last(id) else { return false };
        key.fragment = Some(fragment);
    }
    key.vertex = *vertex;
    true
}

/// The pipeline for `key`, requesting it with `build` if it is unknown.
fn pipeline(
    caches: &ResourceCaches,
    key: &PipelineKey,
    stats: &mut FrameStats,
    build: impl FnOnce() -> PipelineDesc + Send + 'static,
) -> Option<Arc<wgpu::RenderPipeline>> {
    let state = caches.pipelines.peek(key).unwrap_or_else(|| caches.pipelines.get_or_request(key, build));
    pipeline_state(state, stats)
}

/// `key`'s state, requested to be built before every draw's (LOAD-PERF B):
/// a full-screen stage (the post chain, the composite) that waits behind a
/// level's hundreds of material pipelines leaves the whole picture the
/// clear colour.
fn request_first(caches: &ResourceCaches, key: &PipelineKey, build: impl FnOnce() -> PipelineDesc + Send + 'static) -> PipelineState {
    caches.pipelines.peek(key).unwrap_or_else(|| caches.pipelines.get_or_request_first(key, build))
}

fn pipeline_state(state: PipelineState, stats: &mut FrameStats) -> Option<Arc<wgpu::RenderPipeline>> {
    match state {
        PipelineState::Ready(pipeline) => Some(pipeline),
        PipelineState::Pending => {
            stats.draws_waiting += 1;
            stats.waiting_pipelines += 1;
            None
        }
        PipelineState::Failed(why) => {
            stats.pipelines_failed += 1;
            stats.error(why);
            None
        }
    }
}

use crate::cache::geometry_cache::StorageGroups;

/// Layouts already resolved during this frame's draw preparation. A
/// translated pass's immutable interface defines its texture kinds and
/// sampler slots. WGSL passes without an interface use one 2D texture and
/// sampler per slot. The actual filterability and storage count still key
/// each layout, since draws of the same pass can bind different resources.
type DrawLayoutKey = (Option<*const WgpuInterface>, usize, u64, u32);
type DrawLayouts = HashMap<DrawLayoutKey, (Option<Arc<WgpuInterface>>, Arc<StandardLayout>)>;

struct DrawResources {
    layouts: Option<DrawLayouts>,
    storage: StorageGroups,
    /// Loading-card requests for alternate distance and stencil variants.
    /// These only need the textures and final, device-specific pipeline.
    preload: bool,
}

fn draw_layout(
    cx: &Context<'_>,
    caches: &mut ResourceCaches,
    layouts: &mut Option<DrawLayouts>,
    interface: Option<&Arc<WgpuInterface>>,
    texture_count: usize,
    unfilterable: u64,
    storage: u32,
) -> Arc<StandardLayout> {
    let mut make = || {
        let (kinds, sampler_slots): (Vec<_>, Vec<_>) = match interface {
            Some(interface) => (
                interface.textures.iter().map(|t| t.kind).collect(),
                interface.textures.iter().map(|t| t.sampler_slot).collect(),
            ),
            None => (vec![InterfaceTextureKind::D2; texture_count], (0..texture_count as u32).collect()),
        };
        caches.shaders.standard_layout_slotted(cx.gpu, &kinds, &sampler_slots, unfilterable, storage)
    };
    let Some(layouts) = layouts else { return make() };
    let key = (interface.map(Arc::as_ptr), texture_count, unfilterable, storage);
    // Keep the interface alive for the address key, even for temporary passes.
    layouts.entry(key).or_insert_with(|| (interface.cloned(), make())).1.clone()
}

impl PlannedBatch {
    fn block<'a>(&self, stage: &StageDesc, material: &dyn MaterialPasses, draw: &DrawContext<'_>, header: &'a [u8]) -> (&'a [u8], Vec<u8>) {
        use crate::effects::decals::{DECAL_ALBEDO_ENTRY, DECAL_BUMP_ENTRY, DECAL_LIT_ENTRY, write_decal_fade};
        let (prefix, mut block) = stage.draw_block_parts(material, draw, header);
        if matches!(stage.entry, DECAL_ALBEDO_ENTRY | DECAL_BUMP_ENTRY | DECAL_LIT_ENTRY)
            && let Some(interface) = self.pass.interface.as_deref()
        {
            write_decal_fade(&mut block, interface, self.fade);
        }
        (prefix, block)
    }

    /// The draw's own stencil reference; `None` takes the stage's. A draw
    /// that tests its fade (Halo 3) holds it in the low bits, over its
    /// flags; Halo 4's objects and instance stipple likewise.
    fn stencil_reference(&self, stage: &StageDesc, material: &dyn MaterialPasses) -> Option<u32> {
        let reference = material.stencil_reference(stage.entry);
        if tests_fade(self.key.state.stencil) {
            return Some(fade_value(fade_byte(self.fade), reference.unwrap_or(stage.stencil_reference)));
        }
        if let Some(byte) = self.object_byte {
            return Some(h4_fade_value(byte, reference.unwrap_or(stage.stencil_reference)));
        }
        stage.h4_stipple_reference(self.instance, reference).or(reference)
    }
}

fn prepare_batch(
    cx: &Context<'_>,
    stage: &StageDesc,
    batch: &PlannedBatch,
    inputs: &DrawInputs<'_>,
    resources: &mut DrawResources,
    caches: &mut ResourceCaches,
    stats: &mut FrameStats,
) -> Option<Prepared> {
    let gpu = cx.gpu;
    if batch.key.state.polygon == PolygonKey::LINE && !gpu.has(wgpu::Features::POLYGON_MODE_LINE) {
        return None;
    }
    let mesh_entry = &cx.scene.meshes[batch.mesh.0 as usize];
    let part = &mesh_entry.desc.parts[batch.part as usize];
    let material = &cx.scene.materials[batch.material.0 as usize].passes;
    // A bound stream must have its bytes; a per-instance stream draws its
    // elements, the records unread (one draw for the batch: its passes read
    // no record, so every record would draw the same picture).
    let streams: Vec<usize> = mesh_entry.desc.bound_streams().map(|(i, _)| i).collect();
    if let Some((i, _)) = mesh_entry.desc.bound_streams().find(|(_, s)| s.bytes.is_none()) {
        stats.error(format!("stage {}: mesh {} binds stream {i}, which has no bytes", stage.name, batch.mesh.0));
        return None;
    }
    let instances = match mesh_entry.desc.stream_instances() {
        Some(0) => return None,
        Some(n) => 0..n,
        None => batch.first..batch.first + batch.count,
    };
    // A material's own stages, registered the first time they are needed.
    for id in [Some(batch.pass.vertex), batch.pass.fragment].into_iter().flatten() {
        if caches.shaders.stage(id).is_some() {
            // Registered by another tab, or by this one before: noted as
            // this tab's too, so closing the other keeps it.
            caches.shaders.note_use(id);
        } else if let Some(own) = material.stage(id) {
            caches.shaders.register(own);
        }
    }
    let draw = DrawContext {
        stage: stage.name,
        view: inputs.view,
        scene: cx.scene,
        instance: batch.instance,
        instances: inputs.instances,
        mesh: batch.mesh,
        part: batch.part,
        pass: &batch.pass,
    };
    let mut textures = material.draw_textures(stage.entry, &draw);
    for (index, texture) in stage.kind.draw_textures() {
        let Some(slot) = textures.get_mut(*index) else {
            stats.error(format!("stage {} overrides texture {index}, which its material does not bind", stage.name));
            return None;
        };
        *slot = texture.clone();
    }
    let interface = batch.pass.interface.as_deref();
    let texture_count = interface.map_or(textures.len(), |interface| interface.textures.len());
    // What each slot binds: a cached texture, a frame target, or white
    // where one cannot be made, may not be sampled, or the pass declares
    // more than the material gives.
    let mut slots: Vec<(Slot, SamplerState)> = Vec::with_capacity(texture_count);
    let mut unfilterable = 0u64;
    let mut textures_pending = false;
    for i in 0..texture_count {
        let kind = interface.map_or(InterfaceTextureKind::D2, |interface| interface.textures[i].kind);
        let resolved = match textures.get(i) {
            Some(texture) => match texture.frame_target() {
                Some(target) => match cx.frame_texture(stage, target, kind) {
                    Ok(true) => Some((Slot::Target(target), texture.sampler)),
                    Ok(false) if i < 64 => {
                        unfilterable |= 1 << i;
                        let point = SamplerState { filter: Filter::Point, anisotropy: 1, ..texture.sampler };
                        Some((Slot::Target(target), point))
                    }
                    Ok(false) => {
                        stats.error(format!("stage {} samples an unfilterable frame target past texture 64", stage.name));
                        None
                    }
                    Err(why) => {
                        stats.error(why);
                        None
                    }
                },
                // A texture of the binding's shape and a float sample type,
                // else the stand-in: anything else makes the bind group
                // invalid, and recording it fails the frame's command buffer.
                None => match caches.textures.get_or_upload_noting(gpu, texture, kind).map(|(cached, filterable, note)| {
                    // An array or cube on a 2D binding: its layer 0 is
                    // bound, and the mismatch still reported, with the
                    // binding it went to: a note where the game binds the
                    // same (an array's first slice), else an error.
                    if let Some(note) = note {
                        let binding = batch.pass.interface.as_ref().and_then(|interface| interface.textures.get(i)).map_or_else(|| format!("texture {i}"), |binding| binding.name.clone());
                        let text = format!("stage {}: {binding}: {}", stage.name, note.text);
                        if note.as_the_game {
                            stats.note(text);
                        } else {
                            stats.error(text);
                        }
                    }
                    (cached, filterable)
                }) {
                    Ok((cached, true)) => Some((Slot::Cached(cached), texture.sampler)),
                    Ok((cached, false)) if i < 64 => {
                        unfilterable |= 1 << i;
                        let point = SamplerState { filter: Filter::Point, anisotropy: 1, ..texture.sampler };
                        Some((Slot::Cached(cached), point))
                    }
                    Ok(_) => {
                        stats.error(format!("stage {} samples an unfilterable texture past texture 64", stage.name));
                        None
                    }
                    Err(Refusal::Mismatch(why)) => {
                        stats.error(format!("stage {}: {why}", stage.name));
                        None
                    }
                    Err(Refusal::Failed) => None,
                    // Being decoded on a worker (LOAD-PERF H): the draw
                    // waits for it, as for a pipeline, but asks for its
                    // other textures and its pipeline first (POP-IN), so
                    // they are decoded and built at once rather than one
                    // after another, a frame's round trip each.
                    Err(Refusal::Pending) => {
                        #[cfg(any(test, feature = "test-support"))]
                        if TRACE_SUBMISSION.get() && !textures_pending {
                            let binding = batch.pass.interface.as_ref().and_then(|v| v.textures.get(i)).map(|b| b.name.as_str());
                            eprintln!("texture-miss {} material={} {}#{} binding={binding:?} source={:?} instance={}", stage.name, batch.material.0, texture.key.tag, texture.key.image, texture.source.describe(), batch.instance);
                        }
                        #[cfg(any(test, feature = "test-support"))]
                        if OLD_TEXTURE_WAIT.get() {
                            stats.draws_waiting += 1;
                            stats.waiting_textures += 1;
                            return None;
                        }
                        textures_pending = true;
                        None
                    }
                },
            },
            None => None,
        };
        let resolved = match resolved {
            Some(found) => {
                if let Slot::Target(target) = found.0 {
                    stats.frame_textures += 1;
                    if let Some(chain) = &cx.empty_distortion
                        && chain.affects(cx.preparing_stage.get(), target)
                    {
                        cx.distortion_sampled.set(true);
                    }
                }
                found
            }
            None => {
                if !textures_pending {
                    stats.missing_textures += 1;
                }
                let sampler = match textures.get(i) {
                    Some(texture) => texture.sampler,
                    None => SamplerState::wrap(),
                };
                // A stand-in of the binding's kind: a 2D one on a cube,
                // array or volume binding fails validation.
                (Slot::Cached(caches.textures.white_of(gpu, kind)?), sampler)
            }
        };
        slots.push(resolved);
    }
    // The storage buffers the pass reads: its interface's, or as many as a
    // WGSL pass's material gives.
    let storage = material.draw_storage(stage.entry, &draw);
    let wanted = interface.map_or(storage.len(), |interface| interface.buffers.len());
    if storage.len() < wanted {
        stats.error(format!("stage {}: a pass reads {wanted} storage buffers, its material gives {}", stage.name, storage.len()));
        return None;
    }
    let layout = draw_layout(cx, caches, &mut resources.layouts, batch.pass.interface.as_ref(), texture_count, unfilterable, wanted as u32);
    let mut key = batch.key.clone();
    // wgpu-core replays every group starting at the first changed slot.
    // Move the dynamic offset last only if both generated stages agree.
    let uniform_last = gpu.info.backend == wgpu::Backend::Metal && !frame_caches_off("uniform_last")
        && use_uniform_last(&caches.shaders, &mut key);
    key.bind_layout = layout.pipeline_key(uniform_last);
    let pipeline = if let Some(known) = caches.pipelines.peek(&key) {
        pipeline_state(known, stats)
    } else {
        let lookup = |id| if uniform_last {
            caches.shaders.uniform_last(id).map(|(_, shader)| shader.clone())
        } else {
            caches.shaders.stage(id).cloned()
        };
        let Some(vertex) = lookup(batch.pass.vertex) else {
            stats.pipelines_failed += 1;
            stats.error(format!("vertex stage {:?} is not registered", batch.pass.vertex));
            return None;
        };
        let fragment = match batch.pass.fragment {
            Some(id) => match lookup(id) {
                Some(stage) => Some(stage),
                None => {
                    stats.pipelines_failed += 1;
                    stats.error(format!("fragment stage {id:?} is not registered"));
                    return None;
                }
            },
            None => None,
        };
        let (color_formats, depth_format) = stage.targets.formats(cx.formats);
        let buffers = mesh_entry.desc.buffer_descs();
        let mut groups = layout.groups.clone();
        if uniform_last { groups.swap(UNIFORM_GROUP as usize, INSTANCE_GROUP as usize); }
        let label = format!("{}: {}", stage.name, vertex.label);
        let build = move || PipelineDesc {
            label,
            vertex: vertex.desc(),
            fragment: fragment.map(|f| f.desc()),
            buffers,
            bind_group_layouts: groups.iter().map(|g| Some(g.clone())).collect(),
            color_formats,
            depth_format,
            state: PassState::default(),
            sample_count: 1,
        };
        pipeline_state(caches.pipelines.get_or_request(&key, build), stats)
    };
    if textures_pending {
        // Counted once: a pending pipeline counted the draw already.
        stats.draws_waiting += u32::from(pipeline.is_some());
        stats.waiting_textures += 1;
    }
    // The mesh is uploaded even while the draw waits, so it is ready with
    // the rest (POP-IN).
    let vertices = match (&stage.kind, &batch.frame_indices) {
        (StageKind::CeStructure(surface), Some(_)) => surface.vertices(part.kind)?,
        _ => &mesh_entry.desc,
    };
    let mesh = caches.meshes.get_or_upload(gpu, vertices);
    if resources.preload || textures_pending {
        return None;
    }
    let pipeline = pipeline?;
    // Placeholder vertices after the last corner collapse to one point in
    // the vertex shader. Leave partial triangles and custom indices alone.
    // Still request pipelines, meshes and textures for an empty emitter so
    // a later particle can appear without a first-use stall.
    let mut indices = batch.frame_indices.clone().unwrap_or(part.index_start..part.index_start + part.index_count);
    if wanted > 0 && part.index_start == 0 && batch.frame_indices.is_none()
        && batch.key.state.polygon == PolygonKey::FILL
        && let Some(stride) = material.corner_stride(stage.entry)
        && mesh.sequential_indices()
    {
        let reach_sprites = stage.entry == crate::render::views::render_player_view_reach::TRANSPARENT
            && batch.pass.vertex == crate::effects::particle_emitter::stage_ids().0;
        if !frame_caches_off(if reach_sprites { "particle_corners" } else { "campaign_corners" })
            && let Some(corners) = storage[0].bytes.len().checked_div(stride)
            && corners.is_multiple_of(3) && corners < indices.end as usize
        {
            if corners == 0 { return None; }
            indices.end = corners as u32;
        }
    }
    // A sampler a slot: a member's state; an unfilterable slot its
    // unfilterable member's (point) one.
    let samplers: Vec<Arc<wgpu::Sampler>> = layout.sampler_sources
        .iter()
        .map(|&pick| {
            caches.samplers.get(gpu, pick.and_then(|i| slots.get(i)).map_or_else(SamplerState::wrap, |s| s.1))
        })
        .collect();
    // FRAME-PERF: the group is kept, and taken again by any later draw
    // binding the same views (cached textures and frame targets) and
    // samplers through the same layout.
    let views = slots.iter().map(|(slot, _)| match slot {
        Slot::Cached(texture) => Some(&texture.view),
        Slot::Target(target) => cx.sample_view(*target),
    });
    let cache_groups = !frame_caches_off("groups");
    let kept = if cache_groups {
        caches.meshes.frame.texture_groups.get(&layout.groups[1], &views, &samplers)
    } else { None };
    let mut entries = Vec::new();
    if kept.is_none() {
        entries.reserve(slots.len() + samplers.len());
        for (i, (slot, _)) in slots.iter().enumerate() {
            let view = match slot {
                Slot::Cached(texture) => &texture.view,
                Slot::Target(target) => cx.sample_view(*target)?,
            };
            entries.push(wgpu::BindGroupEntry {
                binding: blam_shade::interface::texture_binding(i as u32),
                resource: wgpu::BindingResource::TextureView(view),
            });
        }
        for (slot, sampler) in samplers.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: blam_shade::interface::sampler_binding(slot as u32),
                resource: wgpu::BindingResource::Sampler(sampler),
            });
        }
    }
    let storage_key = (wanted == 1 && !frame_caches_off("groups"))
        .then(|| (Arc::as_ptr(&layout.groups[2]) as usize, storage[0].allocation_id()));
    let kept_storage = storage_key.and_then(|key| resources.storage.get(&key));
    // The draw's bind groups in their own error scope: one wgpu refuses
    // drops this draw (an invalid group recorded fails the whole command
    // buffer, which panics the app when egui submits it).
    let bind = || {
        let texture_group = match &kept {
            Some(group) => group.clone(),
            None => gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pass textures"),
                layout: &layout.groups[1],
                entries: &entries,
            }),
        };
        let bound_storage = kept_storage.clone().or_else(|| (wanted > 0).then(|| {
            let buffers: Vec<Arc<wgpu::Buffer>> = storage[..wanted].iter().map(|data| data.buffer(gpu)).collect();
            let entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
                .iter()
                .enumerate()
                .map(|(i, buffer)| wgpu::BindGroupEntry { binding: i as u32, resource: buffer.as_entire_binding() })
                .collect();
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("pass storage"), layout: &layout.groups[2], entries: &entries })
        }));
        (texture_group, bound_storage)
    };
    let creates_storage = wanted > 0 && kept_storage.is_none();
    #[cfg(any(test, feature = "test-support"))]
    if creates_storage && PROFILE_STAGES.get() != 0 {
        stats.storage_counts[0] += 1;
        stats.storage_counts[1] += u32::from(storage[..wanted].iter().all(|s| s.bytes.is_empty()));
    }
    let made = if kept.is_some() && !creates_storage { Ok(bind()) } else { with_error_scope(gpu, bind) };
    stats.bind_groups_made += u32::from(kept.is_none()) + u32::from(creates_storage);
    let (texture_group, storage) = match made {
        Ok(groups) => {
            if creates_storage && let (Some(key), Some(group)) = (storage_key, &groups.1) {
                resources.storage.insert(key, storage[0].clone(), Arc::clone(&layout.groups[2]), group.clone());
            }
            if kept.is_none() && cache_groups {
                caches.meshes.frame.texture_groups.insert(&layout.groups[1], views, &samplers, groups.0.clone());
            }
            groups
        }
        Err(error) => {
            let why = format!("stage {}: material {} mesh {} part {}: wgpu refused its bind groups, the draw is dropped: {error}", stage.name, batch.material.0, batch.mesh.0, batch.part);
            eprintln!("{why}");
            stats.bind_groups_refused += 1;
            stats.error(why);
            return None;
        }
    };
    let (prefix, mut block) = batch.block(stage, material.as_ref(), &draw, inputs.header);
    if let Some(fade) = inputs.odst_fade {
        crate::rasterizer::rasterizer_stipple_odst::write_collected_threshold(&mut block, batch.pass.interface.as_deref(), fade);
    }
    let scissor = draw_scissor(stage, material.as_ref(), &draw, &block, cx.out.size);
    if scissor.is_some_and(|[_, _, w, h]| w == 0 || h == 0) {
        return None;
    }
    let offset = caches.meshes.frame.uniforms.push_parts(prefix, &block);
    stats.draws += 1;
    stats.instances += u64::from(batch.count);
    stats.triangles += u64::from((indices.end - indices.start) / 3) * u64::from(instances.end - instances.start);
    Some(Prepared {
        uniform_last,
        scissor,
        frame_indices: batch.frame_indices.is_some(),
        pipeline,
        layout,
        mesh,
        textures: texture_group,
        offset,
        indices,
        instances,
        streams,
        blend_constant: material.blend_constant(stage.entry),
        stencil_reference: inputs.odst_fade.map(|_| crate::rasterizer::rasterizer_stipple_odst::STIPPLE_REFERENCE)
            .or_else(|| batch.stencil_reference(stage, material.as_ref())),
        storage,
    })
}

fn draw_scissor(stage: &StageDesc, material: &dyn MaterialPasses, draw: &DrawContext<'_>, block: &[u8], size: [u32; 2]) -> Option<[u32; 4]> {
    if stage.select.tags == DrawableTags::SCREEN && matches!(stage.kind, StageKind::Draw)
        && stage.scissor.is_none() && stage.view.as_ref().is_none_or(|v| v.viewport.is_none())
        && stage.state_override.is_none() && stage.targets.color.as_slice() == [TargetRef::Hdr]
        && stage.targets.depth.is_none() && draw.view.size == size
    {
        material.screen_scissor(draw, block).and_then(|rect| stage_scissor(Some(rect), None, size))
    } else {
        None
    }
}

fn odst_stipple_batch(batch: &PlannedBatch, stipple: &PlannedStipple) -> PlannedBatch {
    let mut state = stipple.pass.state.clone();
    let colour = &batch.key.state;
    // The pair must agree on geometry coverage and which fragments pass
    // depth, and writes it alike: the game turns only the colour writes off
    // for the pre-pass (ODST Sapien 0x1408E4B20). The render pass has colour
    // attachments all the same.
    state.cull = colour.cull;
    state.depth_compare = colour.depth_compare;
    state.bias = colour.bias;
    state.polygon = colour.polygon;
    state.depth_write = colour.depth_write;
    state.write_mask = [0; 4];
    let key = pipeline_key(&stipple.pass, batch.key.targets, Some(&state));
    PlannedBatch { key, pass: stipple.pass.clone(), ..batch.clone() }
}

/// A full-screen stage's pipeline and bind group: its inputs at bindings
/// 0, 1, …, and its `constants`, if any, at the binding after them. The
/// frame supplies the binding type and the shaders for the active device.
fn prepare_full_screen(
    cx: &Context<'_>,
    stage: &StageDesc,
    caches: &mut ResourceCaches,
    stats: &mut FrameStats,
    preload: bool,
) -> Option<PreparedFullScreen> {
    let gpu = cx.gpu;
    let (fragment, constants_type) = stage.kind.full_screen_program(cx.out.hdr.format, gpu.limits.max_uniform_buffer_binding_size)?;
    let constants = stage.kind.full_screen_constants();
    let state = stage.state_override.clone().unwrap_or_else(plain::full_screen_state);
    let inputs = stage.targets.inputs.len();
    let vertex = plain::full_screen_vertex();
    let (Some(vertex_stage), Some(fragment_stage)) = (caches.shaders.stage(vertex).cloned(), caches.shaders.stage(fragment).cloned()) else {
        stats.pipelines_failed += 1;
        stats.error(format!("full-screen stage {} has an unregistered shader", stage.name));
        return None;
    };
    let bytes = constants.map(|rows| (rows.len().max(1) as u64).saturating_mul(16));
    let storage = matches!(constants_type, Some(wgpu::BufferBindingType::Storage { .. }));
    if let Some(bytes) = bytes {
        let (kind, binding_limit) = if storage {
            ("read-only storage", gpu.limits.max_storage_buffer_binding_size)
        } else {
            ("uniform", gpu.limits.max_uniform_buffer_binding_size)
        };
        let limit = binding_limit.min(gpu.limits.max_buffer_size);
        if storage && gpu.limits.max_storage_buffers_per_shader_stage == 0 {
            stats.bind_groups_refused += 1;
            stats.error(format!("full-screen stage {} requires a read-only storage binding but the device allows no storage buffers per shader stage", stage.name));
            return None;
        }
        if bytes > limit {
            stats.bind_groups_refused += 1;
            stats.error(format!("full-screen stage {} needs {bytes} bytes of {kind} constants; device limit is {limit} bytes", stage.name));
            return None;
        }
    }
    let key = PipelineKey {
        vertex,
        fragment: Some(fragment),
        layout: VertexLayoutId(0),
        bind_layout: PipelineLayoutKey::FullScreen { inputs, constants: constants_type },
        targets: stage.targets.id(cx.formats),
        state: if stage.depth_read_only { read_only_state(state) } else { state },
    };
    let layout = match caches.shaders.full_screen_layout_for_constants(gpu, inputs, constants_type) {
        Ok(layout) => layout,
        Err(error) => {
            stats.bind_groups_refused += 1;
            stats.error(format!("full-screen stage {}: wgpu refused the storage layout: {error}", stage.name));
            return None;
        }
    };
    let (color_formats, depth_format) = stage.targets.formats(cx.formats);
    let group = layout.clone();
    let label = stage.name.to_owned();
    let build = move || PipelineDesc {
        label,
        vertex: vertex_stage.desc(),
        fragment: Some(fragment_stage.desc()),
        buffers: Vec::new(),
        bind_group_layouts: vec![Some(group)],
        color_formats,
        depth_format,
        state: PassState::default(),
        sample_count: 1,
    };
    if preload {
        // A neighboring view can add a screen pass (e.g. a CE shadow).
        // Request its pipeline without touching live or fallback inputs.
        if matches!(request_first(caches, &key, build), PipelineState::Pending) {
            stats.draws_waiting += 1;
            stats.waiting_screens += 1;
        }
        return None;
    }
    let views: Vec<&wgpu::TextureView> = stage.targets.inputs.iter().filter_map(|t| cx.sample_view(*t)).collect();
    if views.len() != inputs {
        stats.error(format!("full-screen stage {} reads a target the frame does not have", stage.name));
        return None;
    }
    let target_shape = |target: &TargetRef| {
        let name = match *target {
            TargetRef::Hdr => "HDR",
            TargetRef::Ldr => "LDR",
            TargetRef::Depth => "depth",
            TargetRef::Frame(index) => cx.frame.targets.get(index as usize)?.name,
        };
        cx.target(*target).map(|texture| (name, texture.format, texture.size))
    };
    let bindings = FullScreenBindings {
        targets: stage.targets.clone(),
        attachments: stage.targets.color.iter().chain(&stage.targets.depth).filter_map(target_shape).collect(),
        inputs: stage.targets.inputs.iter().filter_map(target_shape).collect(),
        hdr_variant: matches!(stage.kind, StageKind::FullScreenByHdr { .. }).then_some(cx.out.hdr.format),
        constants: constants.map(|rows| (fragment, rows.len())),
    };
    // A pending stage may use the last compatible pipeline with this
    // frame's textures. With no match, run_frame holds the entire picture
    // instead of letting a later stage sample untouched shared scratch.
    let slot = FullScreenSlot::new(stage.name, &key);
    let (pipeline, remember) = match request_first(caches, &key, build) {
        PipelineState::Ready(pipeline) => (pipeline, Some((slot, bindings))),
        PipelineState::Pending => {
            stats.draws_waiting += 1;
            stats.waiting_screens += 1;
            (caches.shaders.last_full_screen(&slot, &bindings)?, None)
        }
        PipelineState::Failed(why) => {
            stats.pipelines_failed += 1;
            stats.error(why);
            return None;
        }
    };
    let bind = || {
        let block = constants.map(|rows| {
            let usage = if storage { wgpu::BufferUsages::STORAGE } else { wgpu::BufferUsages::UNIFORM };
            // A full-screen constants block is at least one row.
            if rows.is_empty() {
                gpu.buffer_with_contents("full-screen constants", &[0; 16], usage)
            } else if cfg!(target_endian = "little") {
                gpu.buffer_with_contents("full-screen constants", bytemuck::cast_slice(rows), usage)
            } else {
                let bytes: Vec<u8> = rows.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
                gpu.buffer_with_contents("full-screen constants", &bytes, usage)
            }
        });
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = views
            .iter()
            .enumerate()
            .map(|(i, view)| wgpu::BindGroupEntry { binding: i as u32, resource: wgpu::BindingResource::TextureView(view) })
            .collect();
        if let Some(block) = &block {
            entries.push(wgpu::BindGroupEntry { binding: views.len() as u32, resource: block.as_entire_binding() });
        }
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("full-screen inputs"), layout: &layout, entries: &entries })
    };
    let inputs = if storage {
        match with_error_scope(gpu, bind) {
            Ok(inputs) => inputs,
            Err(error) => {
                stats.bind_groups_refused += 1;
                stats.error(format!("full-screen stage {}: wgpu refused the storage constants: {error}", stage.name));
                return None;
            }
        }
    } else {
        bind()
    };
    Some(PreparedFullScreen { pipeline, inputs, remember })
}

/// A depth copy ready to record: the depth pass and, where both targets
/// have a stencil aspect, the eight one-bit stencil passes.
struct PreparedDepthCopy {
    depth: Arc<wgpu::RenderPipeline>,
    depth_inputs: wgpu::BindGroup,
    /// Bit `b`'s pipeline at `b` (write mask `1 << b`), and the source's
    /// stencil view.
    stencil: Option<(Vec<Arc<wgpu::RenderPipeline>>, wgpu::BindGroup)>,
}

/// The full-screen triangle of a depth copy; its instance index is the
/// stencil bit a stencil pass copies.
macro_rules! depth_copy_vertex {
    () => {
        r#"
struct CopyOut {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) bit: u32,
};

@vertex fn vs_copy(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> CopyOut {
    let corner = vec2<f32>(f32((v << 1u) & 2u), f32(v & 2u));
    var out: CopyOut;
    out.position = vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
    out.bit = i;
    return out;
}
"#
    };
}

/// The depth pass: the source's depth, texel for texel, as fragment depth.
const DEPTH_COPY_WGSL: &str = concat!(
    depth_copy_vertex!(),
    r#"
@group(0) @binding(0) var source_depth: texture_2d<f32>;

@fragment fn fs_copy_depth(i: CopyOut) -> @builtin(frag_depth) f32 {
    return textureLoad(source_depth, vec2<i32>(i.position.xy), 0).x;
}
"#
);

/// A stencil pass: kept (and the pass's reference written under its
/// one-bit write mask) where the source's stencil has the instance's bit.
const STENCIL_COPY_WGSL: &str = concat!(
    depth_copy_vertex!(),
    r#"
@group(0) @binding(0) var source_stencil: texture_2d<u32>;

@fragment fn fs_copy_stencil(i: CopyOut) {
    let stencil = textureLoad(source_stencil, vec2<i32>(i.position.xy), 0).x;
    if ((stencil >> i.bit) & 1u) == 0u {
        discard;
    }
}
"#
);

struct DepthCopyShaders {
    depth_vertex: ShaderStage,
    depth: ShaderStage,
    stencil_vertex: ShaderStage,
    stencil: ShaderStage,
}

static DEPTH_COPY_SHADERS: LazyLock<DepthCopyShaders> = LazyLock::new(|| {
    let stage = |label: &'static str, source: &str, entry: &str| ShaderStage { label, source: StageSource::Wgsl(Arc::from(source)), entry: entry.to_owned() };
    DepthCopyShaders {
        depth_vertex: stage("depth copy", DEPTH_COPY_WGSL, "vs_copy"),
        depth: stage("depth copy", DEPTH_COPY_WGSL, "fs_copy_depth"),
        stencil_vertex: stage("stencil copy", STENCIL_COPY_WGSL, "vs_copy"),
        stencil: stage("stencil copy", STENCIL_COPY_WGSL, "fs_copy_stencil"),
    }
});

/// The pass states of a depth copy: depth written, always passing; and
/// stencil bit `bit` replaced with the reference, always passing, depth
/// neither tested nor written.
fn depth_copy_state() -> PassState {
    PassState { depth_write: true, depth_compare: CompareKey::new(wgpu::CompareFunction::Always), ..PassState::default() }
}

fn stencil_copy_state(bit: u32) -> PassState {
    let face = wgpu::StencilFaceState {
        compare: wgpu::CompareFunction::Always,
        fail_op: wgpu::StencilOperation::Keep,
        depth_fail_op: wgpu::StencilOperation::Replace,
        pass_op: wgpu::StencilOperation::Replace,
    };
    let stencil = wgpu::StencilState { front: face, back: face, read_mask: 0xff, write_mask: 1 << bit };
    PassState {
        depth_write: false,
        depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
        stencil: StencilKey::new(&stencil),
        ..PassState::default()
    }
}

/// The pipelines and inputs of a copy from `from` to `to`, both with a
/// depth aspect. `None` while a pipeline is built (counted as waiting) or
/// when the copy cannot be made (an error).
fn prepare_depth_copy(cx: &Context<'_>, stage: &StageDesc, from: TargetRef, to: TargetRef, caches: &ResourceCaches, stats: &mut FrameStats) -> Option<PreparedDepthCopy> {
    let name = stage.name;
    let (Some(source), Some(dest)) = (cx.target(from), cx.target(to)) else {
        stats.error(format!("stage {name} copies between targets that differ or are missing"));
        return None;
    };
    if from == to || source.size != dest.size {
        stats.error(format!("stage {name} copies between targets that differ or are missing"));
        return None;
    }
    if !source.texture.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING) || !dest.texture.usage().contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
        stats.error(format!("stage {name} copies depth from a target it cannot sample or into one it cannot render to"));
        return None;
    }
    let Some(depth_view) = cx.sample_view(from) else {
        stats.error(format!("stage {name} copies from a target the frame does not have"));
        return None;
    };
    let gpu = cx.gpu;
    let layout = |label: &str, sample_type| {
        Arc::new(gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                count: None,
            }],
        }))
    };
    let inputs = |label: &str, layout: &wgpu::BindGroupLayout, view: &wgpu::TextureView| {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) }],
        })
    };
    let targets = TargetSet { color: Vec::new(), depth: Some(to), inputs: Vec::new() }.id(cx.formats);
    let depth_format = Some(dest.format);
    let request = |vertex: &ShaderStage, fragment: &ShaderStage, state: PassState, group: &Arc<wgpu::BindGroupLayout>, stats: &mut FrameStats| {
        let key = PipelineKey {
            vertex: vertex.id(),
            fragment: Some(fragment.id()),
            layout: VertexLayoutId(0),
            bind_layout: PipelineLayoutKey::DepthCopy,
            targets,
            state,
        };
        let (vertex, fragment, group, label) = (vertex.clone(), fragment.clone(), group.clone(), name.to_owned());
        pipeline(caches, &key, stats, move || PipelineDesc {
            label,
            vertex: vertex.desc(),
            fragment: Some(fragment.desc()),
            buffers: Vec::new(),
            bind_group_layouts: vec![Some(group)],
            color_formats: Vec::new(),
            depth_format,
            state: PassState::default(),
            sample_count: 1,
        })
    };
    let shaders = &*DEPTH_COPY_SHADERS;
    let depth_layout = layout("depth copy source", wgpu::TextureSampleType::Float { filterable: false });
    // Every pipeline is requested before any is waited for, so they build
    // together.
    let depth = request(&shaders.depth_vertex, &shaders.depth, depth_copy_state(), &depth_layout, &mut *stats);
    let both_stencil = source.format.has_stencil_aspect() && dest.format.has_stencil_aspect();
    let stencil = both_stencil.then(|| {
        let stencil_layout = layout("stencil copy source", wgpu::TextureSampleType::Uint);
        let pipelines: Vec<Option<Arc<wgpu::RenderPipeline>>> =
            (0..8).map(|bit| request(&shaders.stencil_vertex, &shaders.stencil, stencil_copy_state(bit), &stencil_layout, &mut *stats)).collect();
        let view = source.texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("stencil copy source"),
            aspect: wgpu::TextureAspect::StencilOnly,
            ..wgpu::TextureViewDescriptor::default()
        });
        (pipelines, inputs("stencil copy source", &stencil_layout, &view))
    });
    let depth = depth?;
    let stencil = match stencil {
        Some((pipelines, group)) => Some((pipelines.into_iter().collect::<Option<Vec<_>>>()?, group)),
        None => None,
    };
    Some(PreparedDepthCopy { depth, depth_inputs: inputs("depth copy source", &depth_layout, depth_view), stencil })
}

/// Record a prepared depth copy into `dest`: its depth cleared then written
/// everywhere; its stencil cleared and copied bit by bit where the copy
/// has stencil passes, else kept.
fn record_depth_copy(enc: &mut wgpu::CommandEncoder, name: &str, dest: &GpuTexture, copy: &PreparedDepthCopy) {
    let stencil_ops = dest.format.has_stencil_aspect().then(|| wgpu::Operations {
        load: if copy.stencil.is_some() { wgpu::LoadOp::Clear(0) } else { wgpu::LoadOp::Load },
        store: wgpu::StoreOp::Store,
    });
    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(name),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &dest.view,
            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
            stencil_ops,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(&copy.depth);
    pass.set_bind_group(0, &copy.depth_inputs, &[]);
    pass.draw(0..3, 0..1);
    if let Some((pipelines, inputs)) = &copy.stencil {
        pass.set_stencil_reference(0xff);
        for (bit, pipeline) in (0u32..).zip(pipelines) {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, inputs, &[]);
            pass.draw(0..3, bit..bit + 1);
        }
    }
}

/// The rectangle a stage's draws are cut to, `[x, y, width, height]`: its
/// scissor clamped to its targets of `size`, met with its viewport (which
/// scissors to itself); `None` is the whole target. An empty rectangle
/// (width or height 0) draws nothing.
pub fn stage_scissor(scissor: Option<[u32; 4]>, viewport: Option<[u32; 4]>, size: [u32; 2]) -> Option<[u32; 4]> {
    let ends = |[x, y, w, h]: [u32; 4]| [x, y, x.saturating_add(w), y.saturating_add(h)];
    let Some([x0, y0, x1, y1]) = scissor.map(ends) else { return viewport };
    let [mut x0, mut y0, mut x1, mut y1] = [x0.min(size[0]), y0.min(size[1]), x1.min(size[0]), y1.min(size[1])];
    if let Some([vx0, vy0, vx1, vy1]) = viewport.map(ends) {
        x0 = x0.max(vx0);
        y0 = y0.max(vy0);
        x1 = x1.min(vx1);
        y1 = y1.min(vy1);
    }
    Some([x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)])
}

/// Groups 0, 2 and 3 of a standard layout: the uniform ring at a dynamic
/// offset, the empty storage group (`None` where the layout's storage group
/// has bindings: each draw then binds its own), the records.
fn shared_groups(
    gpu: &Gpu,
    layout: &StandardLayout,
    uniforms: &wgpu::Buffer,
    binding_size: u64,
    records: &wgpu::Buffer,
    empty_storage: bool,
) -> (wgpu::BindGroup, Option<wgpu::BindGroup>, wgpu::BindGroup) {
    let make = |label: &str, layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry<'_>]| {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries })
    };
    (
        make(
            "pass uniforms",
            &layout.groups[0],
            &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: uniforms,
                    offset: 0,
                    size: wgpu::BufferSize::new(binding_size),
                }),
            }],
        ),
        empty_storage.then(|| make("pass storage", &layout.groups[2], &[])),
        make("instance records", &layout.groups[3], &[wgpu::BindGroupEntry { binding: 0, resource: records.as_entire_binding() }]),
    )
}

fn load<T>(clear: Option<T>) -> wgpu::LoadOp<T> {
    clear.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear)
}

/// Resolve LUTs before either postprocess pass is prepared. A pending LUT
/// still holds the picture through normal texture preparation; a refused
/// LUT is removed from both passes instead of binding a white volume.
fn resolve_level_grading(gpu: &Gpu, frame: &FrameDesc, caches: &mut ResourceCaches, stats: &mut FrameStats) -> Option<FrameDesc> {
    let (index, bindings) = frame.stages.iter().enumerate().find_map(|(index, stage)| match &stage.kind {
        StageKind::LevelComposite(bindings) => Some((index, bindings)),
        _ => None,
    })?;
    let mut refused = [false; 2];
    for ((lookup, _), refused) in bindings.lookups.iter().zip(&mut refused) {
        let texture = &lookup.texture;
        let reason = match caches.textures.get_or_upload_noting(gpu, texture, InterfaceTextureKind::D3) {
            Err(Refusal::Failed) => caches.textures.failed.get(&texture.key).cloned().unwrap_or_else(|| "texture upload failed".to_owned()),
            Err(Refusal::Mismatch(reason)) => reason,
            Ok(_) | Err(Refusal::Pending) => continue,
        };
        *refused = true;
        stats.error(format!("level color grading LUT omitted: {reason}"));
    }
    if !refused.contains(&true) {
        return None;
    }
    let lookups: Vec<_> = bindings.lookups.iter().zip(refused).filter_map(|((lookup, weight), refused)| (!refused).then_some((lookup, *weight))).collect();
    let mut resolved = frame.clone();
    bindings.rebind(&mut resolved, index, &lookups);
    Some(resolved)
}

/// Record `frame` of `scene`'s visible set into `enc`, rendering to `out`.
/// If a required pass is still loading, leave the outputs alone and
/// return [`FrameStats::picture_held`].
#[allow(clippy::too_many_arguments, reason = "the frozen P0 signature: each is a separate owner's input")]
pub fn run_frame(
    gpu: &Gpu,
    frame: &FrameDesc,
    scene: &Scene,
    vis: &VisibleSet,
    caches: &mut ResourceCaches,
    view: &View,
    enc: &mut wgpu::CommandEncoder,
    out: &SceneTargets,
) -> FrameStats {
    run_frame_with_reach(gpu, frame, scene, vis, caches, view, enc, out, None)
}

/// Prefetching never issues queries or consumes the interactive view's
/// answers. Reach also requests alternate distance and stencil variants.
pub(crate) enum ReachFrame<'a> {
    Queries(&'a mut crate::render::render_visibility_reach::occlusion::History, &'a crate::render::render_visibility_reach::ReachInstanceOrder),
    Warm(Option<&'a crate::render::views::render_player_view_reach::ReachPart>),
}

#[allow(clippy::too_many_arguments, reason = "the normal frame inputs plus one viewport's optional Reach state")]
pub(crate) fn run_frame_with_reach(
    gpu: &Gpu, frame: &FrameDesc, scene: &Scene, vis: &VisibleSet, caches: &mut ResourceCaches, view: &View,
    enc: &mut wgpu::CommandEncoder, out: &SceneTargets,
    reach: Option<ReachFrame<'_>>,
) -> FrameStats {
    let preload = matches!(reach, Some(ReachFrame::Warm(_)));
    let (mut queries, warm) = match reach {
        Some(ReachFrame::Queries(history, order)) => (Some((history, order)), None),
        Some(ReachFrame::Warm(reach)) => (None, reach),
        None => (None, None),
    };
    if !preload {
        // The walk that follows a visible frame shares its upload budget
        // and LRU epoch. It must not evict the resources just displayed.
        caches.begin_frame();
        caches.meshes.frame.texture_groups.next_frame();
        caches.textures.upload_decoded(gpu, crate::cache::texture_cache::UPLOAD_BYTES_PER_FRAME);
    }
    // Caches made without `ResourceCaches::new` lack the built-in stages.
    if caches.shaders.stage(plain::full_screen_vertex()).is_none() {
        plain::register(&mut caches.shaders);
    }
    for shader in &frame.shaders {
        caches.shaders.register(shader.clone());
    }
    let mut stats = FrameStats::default();
    let uploads_before = (caches.textures.uploads, caches.meshes.uploads);
    let resolved = resolve_level_grading(gpu, frame, caches, &mut stats);
    let frame = resolved.as_ref().unwrap_or(frame);
    let flare_frame = crate::render::render_lens_flares_halo4::prepare_level_flare_stages(frame, scene, vis);
    let frame = flare_frame.as_ref().unwrap_or(frame);
    let legacy_ssao = crate::render::render_lightmap_shadows_reach::legacy_ssao_frame(frame, out.size);
    let frame = legacy_ssao.as_ref().unwrap_or(frame);
    let target_layout = frame.targets_for_output(gpu, out);
    let formats = TargetFormats {
        hdr: out.hdr.format,
        ldr: out.ldr.format,
        depth: out.depth.format,
        frame: target_layout.iter().map(|&(format, _, _)| format).collect(),
    };
    let planning = std::time::Instant::now();
    let defer_cards = queries.as_ref().is_some_and(|(history, _)| history.deferred());
    let mut plan = plan_prepared_frame(frame, scene, vis, view, &formats, defer_cards, preload);
    // Keep the BSP, picks and CPU plan in tag order. Only Metal needs the
    // coincident-face depth workaround, after shared runs have been joined.
    if gpu.info.backend == wgpu::Backend::Metal && !plan.frame_indices.is_empty() && !frame_caches_off("ce_water_order") {
        for (stage, planned) in frame.stages.iter().zip(&plan.stages) {
            if let StageKind::CeStructure(surface) = &stage.kind && stage.select.pass.is_transparent() {
                for batch in &planned.batches {
                    if let Some(range) = &batch.frame_indices {
                        surface.metal_water(batch.material.0, &mut plan.frame_indices[range.start as usize..range.end as usize]);
                    }
                }
            }
        }
    }
    stats.plan_us = planning.elapsed().as_micros() as u32;
    let preparing = std::time::Instant::now();
    stats.parts_without_pass = plan.parts_without_pass;
    stats.layout_mismatches = plan.layout_mismatches;
    // Each frame target is its own texture: two of one format and size
    // are told apart by their ordinal.
    // Prefetch needs formats for layout resolution, never the actual
    // attachments. In particular, leave this frame's exposure surface live.
    let extra = if preload { Vec::new() } else { caches.meshes.frame.frame_targets(gpu, &target_layout) };
    let depth_views: Vec<Option<wgpu::TextureView>> = [&out.hdr, &out.ldr, &out.depth]
        .into_iter()
        .chain(extra.iter().map(|t| &**t))
        .map(|t| t.format.has_stencil_aspect().then(|| caches.meshes.frame.texture_groups.depth_view(&t.texture)))
        .collect();
    // Each stage's header, from its own view where it has one.
    let headers: Vec<Vec<u8>> = frame.stages.iter().map(|stage| header(stage_view(stage, view, vis).0, scene)).collect();
    let empty_distortion = if frame_caches_off("campaign_gpu") {
        None
    } else {
        crate::render::render_distortions::empty_distortion(&frame.stages, |i| plan.stages[i].batches.is_empty())
    };
    let cx = Context {
        gpu, scene, frame, formats: &formats, out, extra: &extra, depth_views: &depth_views,
        empty_distortion, preparing_stage: Cell::new(0), distortion_sampled: Cell::new(false),
    };

    let mut draws: Vec<Vec<Prepared>> = Vec::with_capacity(frame.stages.len());
    let keep_buffers = !frame_caches_off("buffer_groups") && !frame_caches_off("groups");
    let mut resources = DrawResources {
        layouts: (!frame_caches_off("campaign_draw")).then(DrawLayouts::new),
        storage: if keep_buffers { std::mem::take(&mut caches.meshes.frame.storage_groups) } else { StorageGroups::default() },
        preload,
    };
    let mut pending_meshes = Vec::new();
    let mut full_screen: Vec<Option<PreparedFullScreen>> = Vec::with_capacity(frame.stages.len());
    let mut depth_copies: Vec<Option<PreparedDepthCopy>> = Vec::with_capacity(frame.stages.len());
    #[cfg(any(test, feature = "test-support"))]
    let profile = PROFILE_STAGES.get();
    #[cfg(any(test, feature = "test-support"))]
    let clock = PROFILE_CPU_CLOCK.get();
    for (index, ((stage, planned), header)) in frame.stages.iter().zip(&plan.stages).zip(&headers).enumerate() {
        cx.preparing_stage.set(index);
        if stage.entry == crate::render::views::render_player_view_reach::STATIC_LIGHTING
            && let Some((history, order)) = queries.as_mut()
            && history.ready(gpu)
        {
            history.finish_selection(gpu, order, view);
        }
        let late_filter = queries.as_ref().filter(|(history, _)| defer_cards && !history.deferred())
            .filter(|_| stage.view.as_ref().is_none_or(|own| own.view == *view))
            .and_then(|(history, _)| crate::render::render_visibility_reach::occlusion::History::mesh_stage(stage.entry)
                .map(|depth| (&**history, depth)));
        #[cfg(any(test, feature = "test-support"))]
        let trace = (profile != 0 || TRACE_SUBMISSION.get()).then(|| (std::time::Instant::now(), stats.draws_waiting, caches.meshes.uploads, stats.bind_groups_made));
        #[cfg(any(test, feature = "test-support"))]
        let (cpu, counts) = (clock.map(|read| read()), stats.storage_counts);
        let own_view = stage_view(stage, view, vis).0;
        let lines = stage.state_override.as_ref().is_some_and(|s| s.polygon == PolygonKey::LINE);
        if lines && !gpu.has(wgpu::Features::POLYGON_MODE_LINE) {
            stats.stages_skipped += 1;
        }
        let mut prepared = Vec::with_capacity(planned.batches.len());
        let mut screen = None;
        let mut depth_copy = None;
        match &stage.kind {
            StageKind::Draw | StageKind::H4InstanceStipple { .. } | StageKind::Halo3ClusterParts(_) | StageKind::OdstStipplePairs | StageKind::ReachMixed { .. } | StageKind::CeStructure(_) | StageKind::CeReceivers(_) | StageKind::DrawWith { .. } | StageKind::LevelComposite(_) | StageKind::H4LevelFlares(_) => {
                // CE's opaque world passes read only view, time and material.
                // Shared surfaces split a material across multiple cluster
                // meshes. Reuse its bindings within this stage, retaining
                // each mesh's own buffers, index range and instance records.
                let share = crate::render::render_structure_halo1::clip::opaque(stage.entry)
                    && !frame_caches_off("ce_parts") && matches!(stage.kind, StageKind::Draw);
                let pre_stage = matches!(stage.kind, StageKind::OdstStipplePairs).then(|| StageDesc {
                    entry: crate::rasterizer::rasterizer_stipple_odst::STIPPLE,
                    kind: StageKind::Draw,
                    ..stage.clone()
                });
                let mut previous = None;
                // Prepared draws include the stencil reference and pipeline.
                // The per-material shortcut does not distinguish either.
                let reuse = matches!(stage.kind, StageKind::Draw | StageKind::ReachMixed { .. })
                    && !frame_caches_off("stage_bindings") && !frame_caches_off("bound") && !frame_caches_off("groups");
                let mut bindings = HashMap::<MaterialId, usize>::new();
                for (index, batch) in planned.batches.iter().enumerate() {
                    if batch.count == 1 && late_filter.is_some_and(|(history, depth)| !history.keep(batch.instance, depth)) {
                        continue;
                    }
                    if share && previous == Some(batch.material)
                        && let Some(last) = prepared.last()
                    {
                        let previous_draw: &Prepared = last;
                        let desc = &scene.meshes[batch.mesh.0 as usize].desc;
                        if desc.streams.is_empty() && previous_draw.streams.is_empty() && previous_draw.storage.is_none() {
                            let part = &desc.parts[batch.part as usize];
                            let mesh = caches.meshes.get_or_upload(gpu, desc);
                            let indices = part.index_start..part.index_start + part.index_count;
                            let instances = batch.first..batch.first + batch.count;
                            stats.draws += 1;
                            stats.instances += u64::from(batch.count);
                            stats.triangles += u64::from(part.index_count / 3) * u64::from(batch.count);
                            let next = Prepared { mesh, indices, instances, ..previous_draw.clone() };
                            prepared.push(next);
                            continue;
                        }
                    }
                    previous = None;
                    let range = batch.first as usize..(batch.first + batch.count) as usize;
                    let inputs = DrawInputs { view: own_view, header, instances: &plan.record_instances[range], odst_fade: None };
                    let desc = &scene.meshes[batch.mesh.0 as usize].desc;
                    if preload && reuse && desc.streams.is_empty()
                        && scene.materials[batch.material.0 as usize].passes.shares_stage_bindings(stage.entry)
                    {
                        // The material promises identical bindings for all
                        // streamless placements. Each mesh still needs its
                        // own buffers for an immediate turn.
                        if bindings.insert(batch.material, 0).is_some() {
                            caches.meshes.get_or_upload(gpu, desc);
                            continue;
                        }
                    } else if !preload && desc.streams.is_empty() && let Some(&first) = bindings.get(&batch.material) {
                        let material = &scene.materials[batch.material.0 as usize].passes;
                        let draw = DrawContext {
                            stage: stage.name, view: own_view, scene, instance: batch.instance,
                            instances: inputs.instances, mesh: batch.mesh, part: batch.part, pass: &batch.pass,
                        };
                        let (prefix, block) = batch.block(stage, material.as_ref(), &draw, header);
                        let scissor = draw_scissor(stage, material.as_ref(), &draw, &block, cx.out.size);
                        if scissor.is_some_and(|[_, _, w, h]| w == 0 || h == 0) {
                            continue;
                        }
                        let offset = caches.meshes.frame.uniforms.push_parts(prefix, &block);
                        let mesh = caches.meshes.get_or_upload(gpu, desc);
                        let part = &desc.parts[batch.part as usize];
                        let indices = batch.frame_indices.clone().unwrap_or(part.index_start..part.index_start + part.index_count);
                        let frame_indices = batch.frame_indices.is_some();
                        let instances = batch.first..batch.first + batch.count;
                        stats.draws += 1;
                        stats.instances += u64::from(batch.count);
                        stats.triangles += (indices.len() / 3) as u64 * u64::from(batch.count);
                        #[cfg(any(test, feature = "test-support"))]
                        { stats.reused_bindings += 1; }
                        let stencil_reference = batch.stencil_reference(stage, material.as_ref());
                        prepared.push(Prepared { mesh, offset, indices, frame_indices, instances, scissor, stencil_reference, ..prepared[first].clone() });
                        continue;
                    }
                    if let Some(pre_stage) = &pre_stage {
                        let stipple = &planned.odst_stipple[index];
                        let pre_batch = odst_stipple_batch(batch, stipple);
                        let pre_inputs = DrawInputs { odst_fade: Some(stipple.fade), ..inputs };
                        let before = (stats.draws, stats.instances, stats.triangles);
                        let waiting = stats.draws_waiting;
                        // Ask for both pipelines and texture sets even when one
                        // is pending, but never record half a stencil pair.
                        let pre = prepare_batch(&cx, pre_stage, &pre_batch, &pre_inputs, &mut resources, caches, &mut stats);
                        let colour = prepare_batch(&cx, stage, batch, &inputs, &mut resources, caches, &mut stats);
                        if let (Some(pre), Some(colour)) = (pre, colour) {
                            prepared.extend([pre, colour]);
                        } else {
                            (stats.draws, stats.instances, stats.triangles) = before;
                            stats.picture_held |= stats.draws_waiting != waiting;
                        }
                        continue;
                    }
                    let before = stats.draws_waiting;
                    if let Some(draw) = prepare_batch(&cx, stage, batch, &inputs, &mut resources, caches, &mut stats) {
                        if reuse && desc.streams.is_empty() && scene.materials[batch.material.0 as usize].passes.shares_stage_bindings(stage.entry) {
                            bindings.insert(batch.material, prepared.len());
                        }
                        previous = Some(batch.material);
                        prepared.push(draw);
                    } else if stats.draws_waiting != before {
                        // A pass missing after a turn or a layer change can
                        // expose bare albedo, a depth clear or an old mask
                        // even after the initial loading card is gone. Only
                        // a late visibility decision can remove this draw.
                        if defer_cards && batch.count == 1 && desc.streams.is_empty() && own_view == view
                            && let Some(depth) = crate::render::render_visibility_reach::occlusion::History::mesh_stage(stage.entry)
                        {
                            pending_meshes.push((batch.instance, depth));
                        } else {
                            stats.picture_held = true;
                        }
                    }
                }
            }
            StageKind::FullScreen(_) | StageKind::FullScreenWith { .. } | StageKind::FullScreenByHdr { .. } => {
                let before = stats.draws_waiting;
                screen = prepare_full_screen(&cx, stage, caches, &mut stats, preload);
                // Hold only for a pass that will still arrive. One that can
                // never draw is reported and left out, like any other draw:
                // holding for it would keep the old picture up for good.
                stats.picture_held |= screen.is_none() && stats.draws_waiting != before;
            }
            StageKind::Copy { from, to } => {
                let (from, to) = (TargetRef::from_index(*from), TargetRef::from_index(*to));
                if !preload && cx.depth_copy(from, to) {
                    let before = stats.draws_waiting;
                    depth_copy = prepare_depth_copy(&cx, stage, from, to, caches, &mut stats);
                    // The next pass can sample this copy. Its old contents
                    // may even belong to another view sharing the cache.
                    stats.picture_held |= stats.draws_waiting != before;
                }
            }
            StageKind::Clear | StageKind::OdstStipplePrepass => {}
        }
        #[cfg(any(test, feature = "test-support"))]
        if let Some((start, waiting, uploads, groups)) = trace {
            let micros = start.elapsed().as_micros();
            if profile != 0 {
                stats.stage_costs.push(StageCost { name: stage.name, draws: prepared.len(), groups: stats.bind_groups_made - groups,
                    prepare_cpu_us: cpu.zip(clock).map(|(start, read)| read().saturating_sub(start)),
                    storage: stats.storage_counts[0] - counts[0], empty_storage: stats.storage_counts[1] - counts[1],
                    prepare_us: micros as u32, ..StageCost::default() });
            }
            if TRACE_SUBMISSION.get() && (micros >= 100 || waiting != stats.draws_waiting || uploads != caches.meshes.uploads) {
                eprintln!("stage {:?} us={micros} draws={} waiting={} uploads={} groups={}", stage.name, prepared.len(),
                    stats.draws_waiting - waiting, caches.meshes.uploads - uploads, stats.bind_groups_made - groups);
            }
        }
        draws.push(prepared);
        full_screen.push(screen);
        depth_copies.push(depth_copy);
    }

    if defer_cards && let Some((history, order)) = queries.as_mut() {
        use crate::render::render_visibility_reach::occlusion::History;
        use crate::structures::structure_instance_imposters_reach::IMPOSTER;
        if history.deferred() {
            history.finish_selection(gpu, order, view);
        }
        stats.picture_held |= pending_meshes.iter().any(|&(id, depth)| history.keep(id, depth));
        // Reach structure draws use one instance record each. Leave other
        // views and instanced streams (decorators etc.) alone.
        for (stage, list) in frame.stages.iter().zip(&mut draws) {
            let Some(depth) = History::mesh_stage(stage.entry) else { continue };
            if stage.view.as_ref().is_some_and(|v| v.view != *view) { continue; }
            list.retain(|draw| {
                if !draw.streams.is_empty() || draw.instances.len() != 1
                    || history.keep(plan.record_instances[draw.instances.start as usize], depth) {
                    return true;
                }
                stats.draws -= 1;
                stats.instances -= 1;
                stats.triangles -= (draw.indices.len() / 3) as u64;
                false
            });
        }
        // Resolve replacements only once, after the late poll. Keep their
        // original stage indices, stencil references and target layouts.
        let mut cards = FrameDesc {
            stages: frame.stages.iter().filter(|s| s.entry == IMPOSTER).cloned().collect(),
            ..Default::default()
        };
        history.select_cards(&mut cards, order, view);
        let card_plan = plan_prepared_frame(&cards, scene, vis, view, &formats, false, false);
        let first = plan.record_count();
        let index_base = plan.frame_indices.len() as u32;
        plan.records.extend(card_plan.records);
        plan.record_instances.extend(card_plan.record_instances);
        plan.frame_indices.extend(card_plan.frame_indices);
        stats.parts_without_pass += card_plan.parts_without_pass;
        stats.layout_mismatches += card_plan.layout_mismatches;
        let positions = frame.stages.iter().enumerate().filter_map(|(i, stage)| (stage.entry == IMPOSTER).then_some(i));
        let before = stats.draws_waiting;
        for ((i, stage), planned) in positions.zip(&cards.stages).zip(card_plan.stages) {
            cx.preparing_stage.set(i);
            for mut batch in planned.batches {
                batch.first += first;
                if let Some(range) = &mut batch.frame_indices {
                    range.start += index_base;
                    range.end += index_base;
                }
                let range = batch.first as usize..(batch.first + batch.count) as usize;
                let inputs = DrawInputs { view, header: &headers[i], instances: &plan.record_instances[range], odst_fade: None };
                if let Some(draw) = prepare_batch(&cx, stage, &batch, &inputs, &mut resources, caches, &mut stats) {
                    draws[i].push(draw);
                }
            }
        }
        // Rejected meshes may have just lost their hold. Their selected
        // replacement cards now supply the colour for this frame.
        stats.picture_held |= stats.draws_waiting != before;
    }
    if let Some(reach) = warm {
        reach.warm_variants(scene, vis, frame, &formats, |stage, batch| {
            let inputs = DrawInputs { view, header: &[], instances: std::slice::from_ref(&batch.instance), odst_fade: None };
            prepare_batch(&cx, stage, batch, &inputs, &mut resources, caches, &mut stats);
        });
    }
    if keep_buffers {
        if !preload { resources.storage.next_frame(); }
        caches.meshes.frame.storage_groups = resources.storage;
    }
    if preload {
        // Only immutable resources are needed for the other headings.
        // Keep all per-frame buffers, commands and render targets untouched.
        stats.prepare_us = preparing.elapsed().as_micros() as u32;
        return finish_frame_stats(caches, uploads_before, stats);
    }
    if stats.picture_held {
        // Preparation still requests every pipeline and texture, but no
        // pass (even an earlier clear) may touch the previous picture.
        caches.meshes.frame.uniforms.discard();
        stats.draws = 0;
        stats.instances = 0;
        stats.triangles = 0;
        stats.prepare_us = preparing.elapsed().as_micros() as u32;
        return finish_frame_stats(caches, uploads_before, stats);
    }

    stats.uniform_bytes = caches.meshes.frame.uniforms.len() as u64;
    stats.record_bytes = plan.records.len() as u64;
    caches.meshes.frame.uniforms.flush(gpu);
    let records = caches.meshes.frame.write_records(gpu, &plan.records).clone();
    let frame_indices = (!plan.frame_indices.is_empty()).then(|| {
        gpu.buffer_with_contents("visible index runs", bytemuck::cast_slice(&plan.frame_indices), wgpu::BufferUsages::INDEX)
    });
    let uniforms = caches.meshes.frame.uniforms.buffer().cloned();
    let binding_size = caches.meshes.frame.uniforms.binding_size();
    let mut temporary = crate::cache::geometry_cache::SharedGroups::default();
    let shared = if keep_buffers { &mut caches.meshes.frame.shared_groups } else { &mut temporary };
    if let Some(uniforms) = &uniforms {
        shared.bind(uniforms, binding_size, &records);
        for draw in draws.iter().flatten() {
            shared.layouts
                .entry(Arc::as_ptr(&draw.layout) as usize)
                .or_insert_with(|| {
                    stats.bind_groups_made += 2 + u32::from(draw.storage.is_none());
                    (draw.layout.clone(), shared_groups(gpu, &draw.layout, uniforms, binding_size, &records, draw.storage.is_none()))
                });
        }
    }
    stats.bind_groups_made += full_screen.iter().flatten().count() as u32;
    stats.prepare_us = preparing.elapsed().as_micros() as u32;
    let recording = std::time::Instant::now();
    // Keep preparation (including pipeline warm-up and waiting statistics) as
    // before. The empty map makes the apply discard every pixel.
    let skip_distortion = cx.distortion_to_skip();
    let skip_empty = !frame_caches_off("campaign_empty");
    #[cfg(any(test, feature = "test-support"))]
    let mut isolated = Vec::new();

    let join = gpu.info.backend == wgpu::Backend::Metal && !frame_caches_off("campaign_passes");
    #[cfg(any(test, feature = "test-support"))]
    let join = join && profile != 2 && STAGE_TIMER.with_borrow(Option::is_none);
    let mut stages = frame.stages.iter().enumerate().peekable();
    while let Some((mut s, stage)) = stages.next() {
        if skip_distortion.is_some_and(|chain| s == chain.accumulate || s == chain.copy || s == chain.apply) {
            stats.stages_skipped += 1;
            continue;
        }
        if matches!(stage.kind, StageKind::OdstStipplePrepass) {
            continue;
        }
        if let StageKind::Copy { from, to } = stage.kind {
            let (from, to) = (TargetRef::from_index(from), TargetRef::from_index(to));
            if cx.depth_copy(from, to) {
                // Made by render passes; not yet (pipelines pending, counted)
                // or never (the error is reported) without its preparation.
                if let (Some(copy), Some(dest)) = (&depth_copies[s], cx.target(to)) {
                    record_depth_copy(enc, stage.name, dest, copy);
                    stats.stages += 1;
                }
                continue;
            }
            let (from, to) = (cx.target(from), cx.target(to));
            match (from, to) {
                (Some(from), Some(to)) if from.format == to.format && from.size == to.size => {
                    enc.copy_texture_to_texture(
                        from.texture.as_image_copy(),
                        to.texture.as_image_copy(),
                        wgpu::Extent3d { width: from.size[0], height: from.size[1], depth_or_array_layers: 1 },
                    );
                    stats.stages += 1;
                }
                _ => stats.error(format!("stage {} copies between targets that differ or are missing", stage.name)),
            }
            continue;
        }
        // Resolve against this view's final depth immediately before its
        // reflections draw. Never consume visibility left by an older view.
        if let StageKind::H4LevelFlares(flares) = &stage.kind {
            if draws[s].is_empty() {
                continue;
            }
            let Some(result) = cx.target(flares.result()) else {
                stats.error(format!("{} has no occlusion result target", stage.name));
                continue;
            };
            let convention = stage_view(stage, view, vis).0.depth;
            if let Err(why) = flares.encode_occlusion(gpu, enc, &out.depth.texture, &result.texture, convention) {
                stats.error(format!("{}: {why}", stage.name));
                continue;
            }
        }
        // A stage's attachments are one size, and its viewport lies inside.
        let sizes: Vec<[u32; 3]> = stage.targets.color.iter().chain(&stage.targets.depth).filter_map(|t| cx.target(*t)).map(|t| t.size).collect();
        if sizes.windows(2).any(|pair| pair[0] != pair[1]) {
            stats.error(format!("stage {} renders to targets of different sizes", stage.name));
            continue;
        }
        let viewport = stage.view.as_ref().and_then(|own| own.viewport);
        if let (Some([x, y, w, h]), Some(size)) = (viewport, sizes.first()) {
            let inside = w > 0 && h > 0 && u64::from(x) + u64::from(w) <= u64::from(size[0]) && u64::from(y) + u64::from(h) <= u64::from(size[1]);
            if !inside {
                stats.error(format!("stage {}'s viewport {:?} is not inside its {}x{} targets", stage.name, [x, y, w, h], size[0], size[1]));
                continue;
            }
        }
        let mut clear = stage.clear.unwrap_or_default();
        if full_screen[s].is_none() && clears_lost_screen(&frame.stages, s) {
            clear.color.get_or_insert([0.0; 4]);
        }
        let read_only = stage.depth_read_only;
        if read_only && stage.targets.depth.is_some() && (clear.depth.is_some() || clear.stencil.is_some()) {
            stats.error(format!("stage {} clears a read-only depth target; the clear is not made", stage.name));
        }
        // Loading and storing identical attachments costs a render pass on
        // tile GPUs. Keep clears, full-screen work, and the point where Reach
        // issues queries even when no ordinary geometry reached the stage.
        if skip_empty && stage.kind.is_draw() && stage.clear.is_none()
            && draws[s].is_empty() && plan.stages[s].batches.is_empty()
            && queries.as_ref().is_none_or(|(history, _)| !history.records_after(s))
        {
            if !stage.state_override.as_ref().is_some_and(|state| state.polygon == PolygonKey::LINE && !gpu.has(wgpu::Features::POLYGON_MODE_LINE)) {
                stats.stages_skipped += 1;
            }
            continue;
        }
        let color_attachments: Vec<Option<wgpu::RenderPassColorAttachment<'_>>> = stage
            .targets
            .color
            .iter()
            .map(|t| {
                cx.target(*t).map(|texture| wgpu::RenderPassColorAttachment {
                    view: &texture.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: load(clear.color.map(|c| wgpu::Color { r: c[0], g: c[1], b: c[2], a: c[3] })),
                        store: wgpu::StoreOp::Store,
                    },
                })
            })
            .collect();
        // Read-only: no depth or stencil operations, so the stage's passes
        // can sample the target while testing against it.
        let depth_stencil_attachment = stage.targets.depth.and_then(|t| cx.target(t)).map(|texture| wgpu::RenderPassDepthStencilAttachment {
            view: &texture.view,
            depth_ops: (!read_only).then(|| wgpu::Operations { load: load(clear.depth), store: wgpu::StoreOp::Store }),
            stencil_ops: (!read_only && texture.format.has_stencil_aspect())
                .then(|| wgpu::Operations { load: load(clear.stencil), store: wgpu::StoreOp::Store }),
        });
        #[cfg(any(test, feature = "test-support"))]
        let timing = STAGE_TIMER.with_borrow_mut(|timer| timer.as_mut().and_then(|timer| timer.next(stage.name)));
        #[cfg(not(any(test, feature = "test-support")))]
        let timing: Option<(wgpu::QuerySet, u32)> = None;
        let timestamp_writes = timing.as_ref().map(|(set, at)| wgpu::RenderPassTimestampWrites {
            query_set: set,
            beginning_of_pass_write_index: Some(*at),
            end_of_pass_write_index: Some(at + 1),
        });
        #[cfg(any(test, feature = "test-support"))]
        let split = profile == 2 && draws[s].len() >= 32 && isolated.len() < 24;
        #[cfg(any(test, feature = "test-support"))]
        if split {
            let next = gpu.device.create_command_encoder(&Default::default());
            let prior = std::mem::replace(enc, next);
            let cpu = clock.map(|read| read());
            let start = std::time::Instant::now();
            isolated.push(prior.finish());
            stats.stage_costs[s].preceding_us = start.elapsed().as_micros() as u32;
            stats.stage_costs[s].preceding_cpu_us = cpu.zip(clock).map_or(0, |(t, read)| read().saturating_sub(t));
        }
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(stage.name),
            color_attachments: &color_attachments,
            depth_stencil_attachment,
            timestamp_writes,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some([x, y, w, h]) = viewport {
            pass.set_viewport(x as f32, y as f32, w as f32, h as f32, 0.0, 1.0);
        }
        // The viewport scissors to itself; the stage's own scissor, clamped
        // to the targets, cuts it further. Empty, the pass only clears.
        let scissor = sizes.first().and_then(|size| stage_scissor(stage.scissor, viewport, [size[0], size[1]]));
        let empty = scissor.is_some_and(|[_, _, w, h]| w == 0 || h == 0);
        if let (Some([x, y, w, h]), false) = (scissor, empty) {
            pass.set_scissor_rect(x, y, w, h);
        }
        // Preserve the logical sequence, but keep attachments on the tile
        // between adjacent draws. A copy, clear or query is a hard boundary.
        let mut recorder = StageRecorder { shared, frame_indices: frame_indices.as_ref(), shaders: &mut caches.shaders, size: out.size };
        loop {
            let stage_draws: &[Prepared] = if empty { &[] } else { &draws[s] };
            #[cfg(any(test, feature = "test-support"))]
            let switches = stats.pipeline_switches;
            let screen = full_screen[s].as_mut().filter(|_| !empty);
            recorder.record(&mut pass, &frame.stages[s], stage_draws, screen, &mut stats);
            stats.stages += 1;
            #[cfg(any(test, feature = "test-support"))]
            if profile != 0 {
                stats.stage_costs[s].draws = stage_draws.len();
                stats.stage_costs[s].pipelines = stats.pipeline_switches - switches;
            }
            if !join || queries.as_ref().is_some_and(|(history, _)| history.records_after(s)) {
                break;
            }
            let Some(&(next, candidate)) = stages.peek() else { break };
            if !can_share_render_pass(stage, candidate)
                || (draws[next].is_empty() && full_screen[next].is_none())
                || skip_distortion.is_some_and(|chain| next == chain.apply)
            {
                break;
            }
            s = next;
            stages.next();
            #[cfg(any(test, feature = "test-support"))]
            { stats.passes_joined += 1; }
        }
        drop(pass);
        #[cfg(any(test, feature = "test-support"))]
        if split {
            let next = gpu.device.create_command_encoder(&Default::default());
            let stage_encoder = std::mem::replace(enc, next);
            let cpu = clock.map(|read| read());
            let start = std::time::Instant::now();
            isolated.push(stage_encoder.finish());
            stats.stage_costs[s].finish_us = Some(start.elapsed().as_micros() as u32);
            stats.stage_costs[s].finish_cpu_us = cpu.zip(clock).map(|(start, read)| read().saturating_sub(start));
        }
        if let Some((queries, _)) = queries.as_mut() {
            let before = stats.occlusion_issued;
            queries.record(s, gpu, enc, out, &mut stats);
            if stats.occlusion_issued > before && !frame_caches_off("query_latency") {
                // The map can complete while the GPU works through lighting
                // and post, in time for the next frame's second poll.
                #[cfg(any(test, feature = "test-support"))]
                if !isolated.is_empty() {
                    gpu.queue.submit(isolated.drain(..));
                }
                let _submission = crate::render::views::render_object_view::submit_measured(gpu, enc);
                #[cfg(any(test, feature = "test-support"))]
                {
                    stats.submissions[1] = _submission;
                    stats.viewport_finish_us += _submission[0];
                    stats.viewport_submit_us += _submission[1];
                }
            }
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    if !isolated.is_empty() {
        gpu.queue.submit(isolated);
    }
    stats.record_us = recording.elapsed().as_micros() as u32;
    #[cfg(any(test, feature = "test-support"))]
    {
        stats.record_us = stats.record_us.saturating_sub(stats.viewport_finish_us + stats.viewport_submit_us);
    }
    finish_frame_stats(caches, uploads_before, stats)
}

/// Whether full-screen stage `s`, which failed for good and draws nothing,
/// clears its targets instead. The frame targets are shared by every view:
/// one that no earlier stage of this frame wrote still holds another view's
/// picture, which the stages after `s` would read. A target already written
/// this frame (a pass over the scene's own color) keeps what it has.
fn clears_lost_screen(stages: &[StageDesc], s: usize) -> bool {
    let stage = &stages[s];
    let written = |target: &TargetRef| stages[..s].iter().any(|earlier| match earlier.kind {
        StageKind::Copy { to, .. } => to == target.index(),
        _ => earlier.targets.color.contains(target),
    });
    stage.kind.full_screen_shader().is_some()
        && stage.targets.color.iter().all(|target| matches!(target, TargetRef::Frame(_)) && !written(target))
}

/// Keep color passes separate: a tile store/load can round the color
/// before later blends. Only combine stencil writes without texture inputs.
fn can_share_render_pass(first: &StageDesc, next: &StageDesc) -> bool {
    let stencil_only = |stage: &StageDesc| {
        matches!(stage.kind, StageKind::FullScreen(_)) && stage.targets.color.is_empty()
            && stage.targets.depth == Some(TargetRef::Depth) && stage.targets.inputs.is_empty()
            && stage.state_override.as_ref().is_some_and(|state| !state.depth_write && state.stencil.state().write_mask != 0)
    };
    let viewport = |stage: &StageDesc| stage.view.as_ref().and_then(|v| v.viewport);
    stencil_only(first) && stencil_only(next) && next.clear.is_none()
        && first.targets == next.targets && first.depth_read_only == next.depth_read_only
        && first.scissor == next.scissor && viewport(first) == viewport(next)
}

struct StageRecorder<'a> {
    size: [u32; 2],
    shared: &'a crate::cache::geometry_cache::SharedGroups,
    frame_indices: Option<&'a wgpu::Buffer>,
    shaders: &'a mut crate::rasterizer::rasterizer_shader_definitions::ShaderCache,
}

impl StageRecorder<'_> {
    fn record(&mut self, pass: &mut wgpu::RenderPass<'_>, stage: &StageDesc, stage_draws: &[Prepared],
        screen: Option<&mut PreparedFullScreen>, stats: &mut FrameStats) {
        // Reset the dynamic state and bindings at every logical stage.
        pass.set_stencil_reference(stage.stencil_reference);
        let mut reference = stage.stencil_reference;
        let stage_constant = stage.blend_constant.unwrap_or([0.0; 4]);
        let colour = |c: [f64; 4]| wgpu::Color { r: c[0], g: c[1], b: c[2], a: c[3] };
        pass.set_blend_constant(colour(stage_constant));
        let mut constant = stage_constant;
        let mut last_pipeline: Option<&wgpu::RenderPipeline> = None;
        let mut last_bindings: Option<&Prepared> = None;
        let keep_compatible = !frame_caches_off("compatible_layouts");
        let mut scissor = None;
        for draw in stage_draws {
            let Some((_, groups)) = self.shared.layouts.get(&(Arc::as_ptr(&draw.layout) as usize)) else {
                // No uniform buffer was made (no draw pushed a block): the
                // draw cannot bind its groups, so it is reported, not counted
                // as drawn silently.
                stats.error(format!("stage {}: a draw has no uniform group (its block is empty) and is skipped", stage.name));
                continue;
            };
            if draw.scissor != scissor {
                scissor = draw.scissor;
                let [x, y, w, h] = scissor.unwrap_or([0, 0, self.size[0], self.size[1]]);
                pass.set_scissor_rect(x, y, w, h);
            }
            let wanted = draw.blend_constant.unwrap_or(stage_constant);
            if wanted != constant {
                pass.set_blend_constant(colour(wanted));
                constant = wanted;
            }
            let wanted = draw.stencil_reference.unwrap_or(stage.stencil_reference);
            if wanted != reference {
                pass.set_stencil_reference(wanted);
                reference = wanted;
            }
            let Some(storage) = draw.storage.as_ref().or(groups.1.as_ref()) else {
                stats.error(format!("stage {}: a draw has no storage group and is skipped", stage.name));
                continue;
            };
            if last_pipeline.is_none_or(|last| *last != *draw.pipeline) {
                stats.pipeline_switches += 1;
                last_pipeline = Some(&draw.pipeline);
                pass.set_pipeline(&draw.pipeline);
                // Pipeline changes preserve vertex/index bindings. The
                // checks below also require the exact same StandardLayout
                // before keeping any bind group from the previous draw.
                if !keep_compatible {
                    last_bindings = None;
                }
            }
            let same_layout = last_bindings.filter(|last| last.uniform_last == draw.uniform_last && Arc::ptr_eq(&last.layout, &draw.layout));
            let (uniform_slot, instance_slot) = if draw.uniform_last {
                #[cfg(any(test, feature = "test-support"))]
                { stats.uniform_last_draws += 1; }
                (INSTANCE_GROUP, UNIFORM_GROUP)
            } else {
                (UNIFORM_GROUP, INSTANCE_GROUP)
            };
            if same_layout.is_none_or(|last| last.offset != draw.offset) {
                pass.set_bind_group(uniform_slot, &groups.0, &[draw.offset]);
            }
            if same_layout.is_none_or(|last| last.textures != draw.textures) {
                pass.set_bind_group(TEXTURE_GROUP, &draw.textures, &[]);
            }
            if same_layout.is_none_or(|last| last.storage != draw.storage) {
                pass.set_bind_group(STORAGE_GROUP, storage, &[]);
            }
            if same_layout.is_none() {
                pass.set_bind_group(instance_slot, &groups.2, &[]);
            }
            if last_bindings.is_none_or(|last| !Arc::ptr_eq(&last.mesh, &draw.mesh) || last.streams != draw.streams) {
                pass.set_vertex_buffer(0, draw.mesh.vertices.slice(..));
                for (slot, &stream) in draw.streams.iter().enumerate() {
                    if let Some(Some(buffer)) = draw.mesh.streams.get(stream) {
                        pass.set_vertex_buffer(slot as u32 + 1, buffer.slice(..));
                    }
                }
            }
            if last_bindings.is_none_or(|last| last.frame_indices != draw.frame_indices || (!draw.frame_indices && !Arc::ptr_eq(&last.mesh, &draw.mesh))) {
                let indices = if draw.frame_indices { self.frame_indices.expect("frame index run") } else { &draw.mesh.indices };
                pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
            }
            last_bindings = Some(draw);
            #[cfg(any(test, feature = "test-support"))]
            if draw.frame_indices && matches!(stage.kind, StageKind::CeStructure(_) | StageKind::CeReceivers(_)) && frame_caches_off("ce_split_triangles") {
                // Diagnostic only. Splitting a native material run into
                // separate draws can change tile depth interpolation.
                for i in draw.indices.clone().step_by(3) {
                    pass.draw_indexed(i..i + 3, 0, draw.instances.clone());
                }
                stats.draws += (draw.indices.len() / 3).saturating_sub(1) as u32;
                continue;
            }
            pass.draw_indexed(draw.indices.clone(), 0, draw.instances.clone());
        }
        if let Some(screen) = screen {
            stats.pipeline_switches += 1;
            pass.set_pipeline(&screen.pipeline);
            pass.set_bind_group(0, &screen.inputs, &[]);
            pass.draw(0..3, 0..1);
            if let Some((slot, bindings)) = screen.remember.take() {
                self.shaders.drew_full_screen(slot, bindings, Arc::clone(&screen.pipeline));
            }
        }
    }
}

fn finish_frame_stats(caches: &mut ResourceCaches, uploads_before: (u64, u64), mut stats: FrameStats) -> FrameStats {
    let (texture_evictions, mesh_evictions) = caches.end_frame();
    stats.texture_evictions = texture_evictions;
    stats.mesh_evictions = mesh_evictions;
    stats.texture_uploads = caches.textures.uploads - uploads_before.0;
    stats.mesh_uploads = caches.meshes.uploads - uploads_before.1;
    stats.pipelines_pending = caches.pipelines.pending() as u32;
    stats
}

// ---- The frame one paint of an object view draws (from Baboon's model_preview/frame/mod.rs) ----

use blam_sim::camera::orbiting_camera::OrbitProjection as ModelGpuCamera;
use blam_sim::models::models::{LoadedRenderModel, RenderModelLayer};
use blam_sim::objects::objects_halo1::CeFrame;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use crate::render::render_halo2::H2Frame;
use crate::render_methods::render_method_submit::{ObjectPasses, ResolvedMaterial};

/// How an object view draws its model: shaded, wireframe, or both; with
/// the materials' textures or without. The host's render-mode choice
/// converts to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderMode {
    Solid,
    Wireframe,
    SolidWireframe,
    Textured,
    TexturedWireframe,
}

impl RenderMode {
    pub fn draws_shading(self) -> bool {
        !matches!(self, Self::Wireframe)
    }

    pub fn draws_wireframe(self) -> bool {
        matches!(self, Self::Wireframe | Self::SolidWireframe | Self::TexturedWireframe)
    }

    pub fn uses_textures(self) -> bool {
        matches!(self, Self::Textured | Self::TexturedWireframe)
    }

    pub fn without_textures(self) -> Self {
        match self {
            Self::Textured => Self::Solid,
            Self::TexturedWireframe => Self::SolidWireframe,
            other => other,
        }
    }
}

#[derive(Clone)]
pub struct ModelGpuFrame {
    pub preview: Arc<LoadedRenderModel>,
    /// See the host's `ModelPreviewData::passes`.
    pub passes: Arc<ObjectPasses>,
    pub geometry_id: u64,
    /// See the host's `ModelPreviewData::mesh_id`.
    pub mesh_id: u64,
    /// What `textures` belongs to; see `ModelPreviewData::textures_id`.
    pub textures_id: u64,
    pub visible_batches: Vec<usize>,
    /// The visible collision and physics batches, left out of
    /// `visible_batches`: they draw see-through with solid edges, over the
    /// model, whatever the render mode.
    pub overlay_batches: Vec<usize>,
    /// `visible_batches` with the parts only a shield draws.
    pub shield_batches: Vec<usize>,
    /// The parts the Material Editor's hovered material covers, which draw
    /// lit over the finished picture.
    pub highlight: Vec<usize>,
    pub camera: ModelGpuCamera,
    pub render_mode: RenderMode,
    pub show_backfaces: bool,
    /// What the frame clears to.
    pub background: [f32; 3],
    /// Draw the world-unit ground grid on the z = 0 plane.
    pub show_grid: bool,
    /// `None` until the worker has resolved them, or when shading is off.
    pub textures: Option<Arc<Vec<ResolvedMaterial>>>,
    /// Skinning matrices for this frame — three vec4 rows per bone, in
    /// `LoadedRenderModel::nodes` order. `None` draws the bind pose.
    pub bones: Option<Arc<Vec<[f32; 4]>>>,
    /// The selected variant's change colors, for the game's passes.
    pub change_colors: [[f32; 3]; 4],
    /// Halo CE's: each object's state, point lights and the panel's plays.
    pub ce: CeFrame,
    /// Whether those change by themselves.
    pub object_moves: bool,
    /// What the game's shaders can read of the object's functions.
    pub function_values: Option<blam_sim::objects::object_functions::FunctionValues>,
    /// What a held weapon's own functions read, by owner.
    pub attached_values: Vec<(u8, blam_sim::objects::object_functions::FunctionValues)>,
    /// Each attached Halo 2 or Halo 3 object's own change colors, by owner.
    pub attached_colors: Vec<(u8, [[f32; 3]; 4])>,
    /// Which of each feature show under the chosen regions.
    pub shown: blam_sim::models::model_features::FeatureShown,
    /// Draw materials through the game's own passes.
    pub game_shaders: bool,
    pub default_lights: bool,
    pub active_camo: bool,
    pub bloom: bool,
    pub self_shadow: bool,
    pub prt: bool,
    /// ODST's VISR toggle (the host's VISR toggle).
    pub visr: bool,
    pub light_follows_camera: bool,
    /// Seconds, for what the game's shaders animate.
    pub time: f32,
    /// Halo 2's: a PRT model's constants.
    pub h2: H2Frame,
}

impl ModelGpuFrame {
    /// This frame seen and posed as `live` is, at its time: what draws built
    /// for this frame's features show while those for `live`'s are built.
    /// Both are of one model.
    pub fn moved_to(&self, live: &Self) -> Self {
        let mut frame = self.clone();
        frame.camera = live.camera;
        frame.bones.clone_from(&live.bones);
        frame.time = live.time;
        // What the games work out from the camera and the pose.
        crate::render::render_halo2::prepare(&mut frame);
        crate::render::render_halo1::prepare(&mut frame);
        frame
    }

    /// Whether the picture culls the back faces of batch `batch`: not with
    /// Render Backfaces on, not for collision and physics (drawn both sides
    /// over the model), and not where the material's own passes draw both
    /// sides ([`ResolvedMaterial::draws_both_sides`]). Inspect picks by this,
    /// so the back of a two-sided face names that face.
    pub fn batch_culls_back(&self, batch: usize) -> bool {
        if self.show_backfaces {
            return false;
        }
        let Some(batch) = self.preview.batches.get(batch) else {
            return true;
        };
        if matches!(batch.layer, RenderModelLayer::Collision | RenderModelLayer::Physics) {
            return false;
        }
        let material = usize::from(batch.material_index);
        let group = self.preview.materials.get(material).map(|known| known.shader_group);
        let decorators_two_sided = self.preview.decorators.as_ref().is_some_and(|set| set.two_sided);
        !self
            .textures
            .as_ref()
            .and_then(|textures| textures.get(material))
            .is_some_and(|textures| textures.draws_both_sides(self.game_shaders, group, decorators_two_sided))
    }

    /// The outputs of the object that owns `material`.
    pub fn outputs_of(&self, material: usize) -> [f32; 4] {
        let object = self
            .preview
            .materials
            .get(material)
            .map_or(0, |material| material.object);
        self.ce.outputs_of(object).unwrap_or([0.0; 4])
    }

    /// The function values of the object that owns `material`.
    pub fn function_values_of(
        &self,
        material: usize,
    ) -> Option<&blam_sim::objects::object_functions::FunctionValues> {
        let object = self
            .preview
            .materials
            .get(material)
            .map_or(0, |material| material.object);
        self.function_values_of_object(object)
    }

    pub fn function_values_of_object(
        &self,
        object: u8,
    ) -> Option<&blam_sim::objects::object_functions::FunctionValues> {
        if object == 0 {
            return self.function_values.as_ref();
        }
        self.attached_values
            .iter()
            .find(|(owner, _)| *owner == object)
            .map(|(_, values)| values)
    }

    /// The change colors of the object that owns `material`.
    pub fn change_colors_of(&self, material: usize) -> [[f32; 3]; 4] {
        let object = self
            .preview
            .materials
            .get(material)
            .map_or(0, |material| material.object);
        self.change_colors_of_object(object)
    }

    /// The opened object's change colors by the selected variant; each
    /// attached object has its own, as `object_set_initial_change_colors`
    /// gives every object.
    pub fn change_colors_of_object(
        &self,
        object: u8,
    ) -> [[f32; 3]; 4] {
        if object == 0 {
            return self.change_colors;
        }
        if let Some((_, colors)) = self
            .attached_colors
            .iter()
            .find(|(owner, _)| *owner == object)
        {
            return *colors;
        }
        self.ce.change_colors_of(object).unwrap_or([[1.0; 3]; 4])
    }

    /// Whether anything in the frame changes over time, so the view keeps
    /// redrawing: an effect or simulation that runs, or a pass that animates.
    pub fn moves(&self) -> bool {
        // VISR's ping sweeps out while it is on.
        if self.visr && self.preview.h3.vision.is_some() {
            return true;
        }
        // What draws, lights or simulates outside the passes runs whatever
        // the passes do.
        if self.object_moves && self.preview.any_feature(|list| !list.is_empty()) {
            return true;
        }
        let Some(textures) = self.textures.as_ref() else {
            return false;
        };
        // Halo 3 has no layers to ask: what moves it is all in `object_moves`.
        if self.object_moves && textures.iter().any(|texture| texture.gen3.is_some()) {
            return true;
        }
        self.visible_batches.iter().any(|&index| {
            let Some(batch) = self.preview.batches.get(index) else {
                return false;
            };
            textures
                .get(batch.material_index as usize)
                .is_some_and(|material| {
                    Dx9Layer::ALL
                        .iter()
                        .filter(|layer| self.dx9_draws(**layer))
                        .flat_map(|layer| &material.dx9_layers[*layer as usize])
                        .any(|pass| {
                            // The kept answer first; the outputs only when it is no.
                            pass.moves()
                                || pass.moves_with(&self.outputs_of(batch.material_index as usize))
                                || (self.object_moves && pass.reads_outputs())
                        })
                })
        })
    }
}


#[cfg(test)]
pub mod tests {
    use super::*;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use crate::rasterizer::rasterizer_states::BlendKey;
    use crate::rasterizer::rasterizer_states::CullKey;
    use crate::rasterizer::ShaderId;
    use blam_tags::math::real_math::Aabb;
    use blam_tags::math::matrix_math::scale_translation;
    use blam_sim::visibility::visibility_collection::FadeRange;
    use crate::render::render_instance::Instance;
    use crate::render::render_instance::InstanceLighting;
    use crate::render::render_instance::PickId;
    use crate::render_methods::render_method_submit::MaterialEntry;
    use crate::render_methods::render_method_submit::MaterialPasses;
    use crate::render_methods::render_method_submit::SortLayer;
    use crate::render_methods::render_method_submit::VertexKind;
    use crate::render::render_mesh::MeshDesc;
    use crate::render::render_mesh::MeshEntry;
    use crate::render::render_mesh::MeshPart;
    use crate::render::render_mesh::PartKind;
    use crate::render::render_mesh::SortPoint;
    use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
    use crate::render_methods::render_method_submit::EntryName;
    use crate::render::render_stages::ClearValues;
    use crate::render::render_stages::PassFilter;
    use crate::render::render_stages::Select;
    use crate::render::render_stages::StageView;
    use crate::render::render_stages::TargetSet;
    use crate::render::render_plain::PlainColour;
    use crate::render::render_plain::PlainMaterial;
    use crate::render::render_plain::plain_frame;
    use blam_tags::math::RealPoint3d;

    /// A box of `size` about the origin in the plain layout, one part.
    pub fn cube(material: MaterialId, kind: PartKind, size: f32) -> MeshEntry {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let h = size * 0.5;
        let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            ([-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]),
        ];
        for (n, u, v) in faces {
            let base = (vertices.len() / 32) as u32;
            for (a, b) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let p: [f32; 3] = std::array::from_fn(|i| (n[i] + a * u[i] + b * v[i]) * h);
                let uv = [(a + 1.0) * 0.5, (b + 1.0) * 0.5];
                for value in p.iter().chain(&n).chain(&uv) {
                    vertices.extend_from_slice(&value.to_le_bytes());
                }
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        MeshEntry {
            desc: MeshDesc {
                layout: VertexLayout::plain(),
                vertices: Arc::from(vertices),
                indices: Arc::from(indices),
                parts: vec![MeshPart { index_start: 0, index_count: 36, material, kind, sort: None }],
                streams: Vec::new(),
                bounds: Aabb { min: [-h; 3], max: [h; 3] },
            },
        }
    }

    pub fn place(mesh: u32, transform: [f32; 12], index: u32) -> Instance {
        Instance {
            mesh: MeshId(mesh),
            transform,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: Some((0, (index % 7) as u16)),
            tags: DrawableTags::INSTANCE,
            pick: PickId::instance(index),
        }
    }

    pub fn material(color: [f32; 4]) -> MaterialEntry {
        MaterialEntry { passes: Arc::new(PlainMaterial::new(color)) }
    }

    fn view_down_x(x: f32) -> View {
        FlyingCamera { position: RealPoint3d { x, y: 0.0, z: 0.0 }, fov_y: 1.2, speed: 1.0, ..FlyingCamera::default() }.view([256, 144])
    }

    fn all_visible(scene: &Scene) -> VisibleSet {
        VisibleSet { instances: (0..scene.instances.len() as u32).map(|i| (i, 1.0)).collect(), objects: Vec::new() }
    }

    fn formats() -> TargetFormats {
        TargetFormats::scene(&FrameDesc::default())
    }

    /// A material with no pass for one entry and a custom layout.
    struct Picky {
        layout: VertexLayoutId,
    }

    impl MaterialPasses for Picky {
        fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
            let _ = vertex;
            (entry == plain::MATERIAL).then(|| PassRef {
                vertex: ShaderId(1),
                fragment: Some(ShaderId(2)),
                layout: self.layout,
                interface: None,
                state: PassState::opaque(),
            })
        }

        fn sort_layer(&self) -> SortLayer {
            SortLayer::PRE
        }
    }

    #[test]
    fn shadow_policy_queues_keep_submission_order_and_count_missing_passes() {
        use crate::render::views::render_player_view_halo4 as h4;
        use blam_tags::game::GameId;

        struct QueueMaterial(EntryName);
        impl MaterialPasses for QueueMaterial {
            fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
                if entry != self.0 {
                    return None;
                }
                PlainMaterial::new([1.0, 1.0, 1.0, 0.5]).pass(plain::MATERIAL, vertex)
            }
        }

        for (game, shadowed_capacity) in [(GameId::Halo4, 64), (GameId::Halo2Amp, 96)] {
            for (stage_name, entry, kind, capacity) in [
                (h4::SHADOWED_TRANSPARENTS_STAGE, h4::SHADOWED_TRANSPARENT, PartKind::ShadowedTransparent, shadowed_capacity),
                (h4::ALBEDO_AS_DECAL_STAGE, h4::ALBEDO_AS_DECAL, PartKind::TransparentAsDecal, 256),
            ] {
                let mut frame = h4::with_engine_clears(h4::h4_level_frame(0, [0.0; 4], Vec::new()), game);
                frame.stages.retain(|stage| stage.name == stage_name || stage.name == "transparents");
                let formats = TargetFormats::scene(&frame);
                let scene_material = |entry| MaterialEntry { passes: Arc::new(QueueMaterial(entry)) };
                let mut scene = Scene {
                    // Material 2 has a regular technique, but no technique
                    // for its assigned policy. Material 3 is a sorted control.
                    materials: vec![scene_material(entry), scene_material(entry), scene_material(h4::TRANSPARENT), scene_material(h4::TRANSPARENT)],
                    meshes: vec![
                        cube(MaterialId(0), kind, 1.0),
                        cube(MaterialId(1), kind, 1.0),
                        cube(MaterialId(2), kind, 1.0),
                        cube(MaterialId(3), PartKind::Transparent, 1.0),
                    ],
                    ..Scene::default()
                };
                let ordinary = capacity + 2;
                let sky = capacity + 3;
                for index in 0..=sky {
                    // All the geometry overlaps. Structure parts 2, 3 and
                    // 4 use material 0, 1 and 0; state sorting would regroup.
                    let mesh = match index {
                        1 => 2,
                        3 => 1,
                        i if i == ordinary => 3,
                        _ => 0,
                    };
                    let mut instance = place(mesh, scale_translation(1.0, [4.0, 0.0, 0.0]), index);
                    if index == 0 {
                        instance.tags = DrawableTags::OBJECT;
                    } else if index == sky {
                        instance.tags = DrawableTags::SKY;
                    }
                    scene.instances.push(instance);
                }
                let view = view_down_x(0.0);
                let full = plan_frame(&frame, &scene, &all_visible(&scene), &view, &formats);
                let records = |plan: &FramePlan, stage: usize| {
                    plan.stages[stage].batches.iter().flat_map(|batch| {
                        (batch.first..batch.first + batch.count).map(|index| plan.record_instance(index))
                    }).collect::<Vec<_>>()
                };
                let expected: Vec<_> = (2..=capacity).collect();
                assert_eq!(records(&full, 0), expected);
                assert_eq!(full.parts_without_pass, 1);
                assert_eq!(full.stages[0].batches.len(), expected.len(), "one draw per queued element");
                assert_eq!(records(&full, 1), [ordinary], "only the ordinary transparent draws here");
                let mixed = VisibleSet {
                    instances: [(sky, 1.0), (0, 1.0)].into_iter().chain((1..capacity).map(|index| (index, 1.0))).collect(),
                    objects: Vec::new(),
                };
                let shared_cap = plan_frame(&frame, &scene, &mixed, &view, &formats);
                assert_eq!(records(&shared_cap, 0), (2..capacity).chain([0]).collect::<Vec<_>>(), "the object fills the last slot and the sky overflows");
                let short = VisibleSet { instances: vec![(sky, 1.0), (0, 1.0), (3, 1.0), (2, 1.0), (4, 1.0)], objects: Vec::new() };
                let next = plan_frame(&frame, &scene, &short, &view, &formats);
                assert_eq!(records(&next, 0), [3, 2, 4, 0, sky], "next view starts fresh; preserve structure order before objects and sky");
                assert!(records(&next, 1).is_empty());
            }
        }
    }

    /// A lost full-screen pass clears only scratch no earlier stage of the
    /// frame wrote. Controls: a pass over the scene's color, over scratch a
    /// draw or a copy wrote, and a draw stage.
    #[test]
    fn a_lost_screen_pass_clears_only_the_scratch_nobody_wrote() {
        let screen = |color: TargetRef| StageDesc {
            kind: StageKind::FullScreen(ShaderId(1)),
            targets: TargetSet { color: vec![color], ..TargetSet::default() },
            ..StageDesc::default()
        };
        let draw = |color: TargetRef| StageDesc { kind: StageKind::Draw, ..screen(color) };
        let (own, other) = (TargetRef::Frame(0), TargetRef::Frame(1));
        let copy = StageDesc { kind: StageKind::Copy { from: TargetRef::Hdr.index(), to: own.index() }, ..StageDesc::default() };
        for (what, before, lost, clears) in [
            ("untouched scratch", vec![draw(other)], screen(own), true),
            ("the scene's color", vec![draw(other)], screen(TargetRef::Hdr), false),
            ("the picture", vec![draw(other)], screen(TargetRef::Ldr), false),
            ("scratch a stage wrote", vec![draw(own)], screen(own), false),
            ("scratch a copy wrote", vec![copy], screen(own), false),
            ("a draw", vec![draw(other)], draw(own), false),
        ] {
            let mut stages = before;
            stages.push(lost);
            assert_eq!(clears_lost_screen(&stages, stages.len() - 1), clears, "{what}");
        }
    }

    #[test]
    fn pipeline_keys_are_equal_exactly_when_their_inputs_are() {
        let material = PlainMaterial::new([1.0; 4]);
        let a = material.pass(plain::MATERIAL, VertexKind::World).expect("pass");
        let b = PlainMaterial::new([0.0, 1.0, 0.0, 1.0]).pass(plain::MATERIAL, VertexKind::Rigid).expect("pass");
        let targets = TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() }.id(&formats());
        let other_targets = TargetSet { color: vec![TargetRef::Ldr], depth: None, inputs: Vec::new() }.id(&formats());
        // Another colour is a uniform, not a pipeline.
        assert_eq!(pipeline_key(&a, targets, None), pipeline_key(&b, targets, None));
        let mut set = std::collections::HashSet::new();
        set.insert(pipeline_key(&a, targets, None));
        assert!(set.contains(&pipeline_key(&b, targets, None)), "equal keys hash alike");
        assert_ne!(pipeline_key(&a, targets, None), pipeline_key(&a, other_targets, None), "targets are part of the key");
        let wire = plain::wire_state();
        let overridden = pipeline_key(&a, targets, Some(&wire));
        assert_ne!(overridden, pipeline_key(&a, targets, None), "an override is part of the key");
        assert_eq!(overridden.state, wire, "the override replaces the pass's state");
        let cluster = material.pass(plain::CLUSTER, VertexKind::World).expect("pass");
        assert_ne!(pipeline_key(&a, targets, None), pipeline_key(&cluster, targets, None), "another fragment stage");
        let culled = PassState { cull: CullKey::BACK, ..a.state };
        assert_ne!(pipeline_key(&a, targets, Some(&culled)), pipeline_key(&a, targets, None), "one state bit differs");
    }

    /// F16-FAN: per-frame readers take a moving instance where its motion
    /// has it now: `Scene::instance_now` and the culling sphere
    /// (`instance_sphere`) follow it. Control: with no motion both read the
    /// instance's own transform.
    #[test]
    fn per_frame_readers_follow_a_moving_instance() {
        struct Away;
        impl crate::render::render_scene::InstanceMotion for Away {
            fn transform_at(&self, time: f32) -> Option<[f32; 12]> {
                Some(scale_translation(1.0, [10.0 + time, 0.0, 0.0]))
            }
        }
        let mut scene = Scene {
            materials: vec![material([1.0; 4])],
            meshes: vec![cube(MaterialId(0), PartKind::Opaque, 1.0)],
            instances: vec![place(0, scale_translation(1.0, [10.0, 0.0, 0.0]), 0)],
            ..Scene::default()
        };
        let read = |scene: &Scene| {
            let now = scene.instance_now(0).expect("placed").transform[9];
            let sphere = crate::render::render_visibility::instance_sphere(scene, 0).expect("a sphere").center[0];
            (now, sphere)
        };
        let (now, sphere) = read(&scene);
        assert_eq!(now, 10.0, "control: its own transform");
        assert!((sphere - 10.0).abs() < 1.0, "{sphere}");
        scene.moving.insert(0, Arc::new(Away));
        scene.constants.view.time = 5.0;
        let (now, sphere) = read(&scene);
        assert_eq!(now, 15.0, "where its motion has it");
        assert!((sphere - 15.0).abs() < 1.0, "{sphere}");
    }

    /// PROJ: an instance that moves with the clock (`Scene::moving`, a
    /// projectile's lens flare) is recorded where its motion has it at the
    /// scene's view time, and not drawn while its motion has it nowhere.
    /// Control: with no motion the record is the instance's own transform.
    #[test]
    fn a_moving_instance_is_recorded_where_its_motion_puts_it() {
        struct Rising;
        impl crate::render::render_scene::InstanceMotion for Rising {
            fn transform_at(&self, time: f32) -> Option<[f32; 12]> {
                (time < 5.0).then(|| scale_translation(1.0, [10.0, 0.0, time]))
            }
        }
        let mut scene = Scene {
            materials: vec![material([1.0; 4])],
            meshes: vec![cube(MaterialId(0), PartKind::Opaque, 1.0)],
            instances: vec![place(0, scale_translation(1.0, [10.0, 0.0, -1.0]), 0)],
            ..Scene::default()
        };
        let frame = plain_frame(PlainColour::Material, false);
        // Row 2's w, the record's z translation (`push_record`'s rows).
        let recorded_z = |scene: &Scene| {
            let plan = plan_frame(&frame, scene, &all_visible(scene), &view_down_x(0.0), &formats());
            (plan.record_count() > 0).then(|| f32::from_le_bytes(plan.records[44..48].try_into().expect("four bytes")))
        };
        assert_eq!(recorded_z(&scene), Some(-1.0), "control: its own transform");
        scene.moving.insert(0, Arc::new(Rising));
        scene.constants.view.time = 2.0;
        assert_eq!(recorded_z(&scene), Some(2.0), "where its motion has it now");
        scene.constants.view.time = 6.0;
        assert_eq!(recorded_z(&scene), None, "nowhere: not drawn");
    }

    #[test]
    fn ten_thousand_instances_batch_by_mesh_part_and_material() {
        let scene = Scene {
            materials: (0..4).map(|m| material([m as f32 / 4.0, 0.5, 0.5, 1.0])).collect(),
            meshes: (0..3).map(|m| cube(MaterialId(m % 4), PartKind::Opaque, 1.0)).collect(),
            // Interleave meshes so state sorting has work to do.
            instances: (0..10_000u32).map(|i| place(i % 3, scale_translation(1.0, [10.0 + i as f32, 0.0, 0.0]), i)).collect(),
            ..Scene::default()
        };
        let frame = plain_frame(PlainColour::Material, false);
        let vis = all_visible(&scene);
        let plan = plan_frame(&frame, &scene, &vis, &view_down_x(0.0), &formats());
        let prepass = &plan.stages[0].batches;
        let colour = &plan.stages[1].batches;
        assert_eq!(colour.len(), 3, "one instanced draw per mesh");
        assert_eq!(colour.iter().map(|b| b.count).sum::<u32>(), 10_000);
        assert_eq!(prepass.len(), 3, "the prepass keeps batches whole");
        assert!(plan.stages[2].batches.is_empty(), "no transparent part");
        assert!(plan.stages[3].batches.is_empty(), "the encode draws no instance");
        // Each batch's records are its own instances, contiguous.
        for batch in colour {
            for r in batch.first..batch.first + batch.count {
                assert_eq!(scene.instances[plan.record_instance(r) as usize].mesh, batch.mesh);
            }
        }
        // The prepass draws the batch with the nearest instance first, and
        // within it near to far: mesh 0 holds instance 0 at x = 10.
        assert_eq!(prepass[0].mesh, MeshId(0));
        let first = plan.record_instance(prepass[0].first);
        let second = plan.record_instance(prepass[0].first + 1);
        assert!((first, second) == (0, 3), "near to far within the batch: {first}, {second}");
        assert_eq!(plan.record_count(), 20_000);
    }

    #[test]
    fn h4_instance_stipple_preserves_mesh_order_and_other_pass_state() {
        use crate::decorators::decorators_halo4::h4_stencil_mode;

        let scene = Scene {
            materials: vec![material([1.0; 4])],
            meshes: vec![cube(MaterialId(0), PartKind::Opaque, 1.0)],
            instances: (0..4).map(|i| place(0, scale_translation(1.0, [10.0, 0.0, 0.0]), i)).collect(),
            ..Scene::default()
        };
        let vis = all_visible(&scene);
        let mut stage = plain_frame(PlainColour::Material, false).stages.remove(1);
        let plan = |stage: &StageDesc| {
            let frame = FrameDesc { stages: vec![stage.clone()], ..Default::default() };
            plan_frame(&frame, &scene, &vis, &view_down_x(0.0), &formats())
        };
        let baseline = plan(&stage);
        assert_eq!(baseline.record_instances, [0, 1, 2, 3]);
        let bytes = Arc::new(HashMap::from([(0, 0), (1, 15), (2, 16)]));
        stage.kind = StageKind::H4InstanceStipple { bytes: bytes.clone(), inverted: false };
        stage.stencil_reference = 0x0F;
        let faded = plan(&stage);
        assert_eq!(faded.record_instances, [1, 2, 3], "byte zero is omitted; the other submissions keep their order");
        let batches = &faded.stages[0].batches;
        assert_eq!(batches.len(), 3, "different references and unpaired geometry cannot merge");
        let mut expected = baseline.stages[0].batches[0].key.state.clone();
        expected.stencil = h4_stencil_mode(16);
        assert_eq!(batches[0].key.state, expected);
        assert_eq!(batches[1].key.state, expected, "both levels use the same pipeline state");
        assert_eq!(batches[2].key.state, baseline.stages[0].batches[0].key.state);
        assert_eq!(stage.h4_stipple_reference(1, None), Some(0));
        assert_eq!(stage.h4_stipple_reference(2, Some(0xAF)), Some(0xA1));
        assert_eq!(stage.h4_stipple_reference(3, None), None);

        stage.depth_read_only = true;
        let lit = plan(&stage);
        assert_eq!(lit.stages[0].batches[0].key.state, read_only_state(expected));

        stage.kind = StageKind::H4InstanceStipple { bytes, inverted: true };
        assert_eq!(stage.h4_stipple_reference(0, None), Some(0xA0));
        assert_eq!(stage.h4_stipple_reference(2, None), Some(0xA1));
        let mesh = h4_stencil_mode(16).state();
        let card = h4_stencil_mode(20).state();
        assert_eq!(mesh.front.compare, wgpu::CompareFunction::GreaterEqual);
        assert_eq!(card.front.compare, wgpu::CompareFunction::LessEqual);
        assert_eq!((mesh.read_mask, card.read_mask, mesh.write_mask, card.write_mask), (0x0F, 0x0F, 0xF0, 0xF0));
    }

    #[test]
    fn selection_filters_by_tag_part_kind_entry_and_layout() {
        let mut scene = Scene::default();
        let other_layout = {
            let mut layout = VertexLayout::plain();
            layout.stride = 44;
            layout.id()
        };
        scene.materials = vec![
            material([1.0; 4]),
            MaterialEntry { passes: Arc::new(Picky { layout: VertexLayout::plain().id() }) },
            MaterialEntry { passes: Arc::new(Picky { layout: other_layout }) },
        ];
        scene.meshes = vec![
            cube(MaterialId(0), PartKind::Opaque, 1.0),
            cube(MaterialId(0), PartKind::Transparent, 1.0),
            cube(MaterialId(1), PartKind::Opaque, 1.0),
            cube(MaterialId(2), PartKind::Opaque, 1.0),
        ];
        scene.instances = (0..4).map(|m| place(m, scale_translation(1.0, [10.0, m as f32, 0.0]), m)).collect();
        scene.instances[0].tags = DrawableTags::STRUCTURE;
        let stage = |entry, pass, tags| StageDesc {
            name: "test",
            kind: StageKind::Draw,
            targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            clear: Some(ClearValues::default()),
            select: Select { tags, pass },
            entry,
            order: DrawOrder::StateSorted,
            state_override: None,
            stencil_reference: 0,
            depth_read_only: false,
            view: None,
            blend_constant: None,
            scissor: None,
        };
        let vis = all_visible(&scene);
        let run = |s: StageDesc| plan_frame(&FrameDesc { stages: vec![s], ..FrameDesc::default() }, &scene, &vis, &view_down_x(0.0), &formats());
        let plan = run(stage(plain::MATERIAL, PassFilter::Opaque, DrawableTags::ALL));
        let meshes: Vec<u32> = plan.stages[0].batches.iter().map(|b| b.mesh.0).collect();
        assert_eq!(meshes, vec![0, 2], "the transparent part is filtered out, mesh 3's layout does not match");
        assert_eq!(plan.layout_mismatches, 1);
        let plan = run(stage(plain::CLUSTER, PassFilter::All, DrawableTags::INSTANCE));
        let meshes: Vec<u32> = plan.stages[0].batches.iter().map(|b| b.mesh.0).collect();
        assert_eq!(meshes, vec![1], "the structure instance is not selected; Picky has no cluster pass");
        assert_eq!(plan.parts_without_pass, 2);
    }

    /// A mesh with a bound per-instance stream is drawn by passes naming its
    /// layout with the stream ([`MeshDesc::layout_id`]); a pass naming the
    /// bare per-vertex layout is a mismatch (the control), and a cube with
    /// no stream is still matched by its layout's own id.
    #[test]
    fn a_per_instance_stream_is_part_of_the_layout_passes_match() {
        use crate::render::render_mesh::StreamDesc;
        let mut instanced = cube(MaterialId(1), PartKind::Opaque, 1.0);
        instanced.desc.streams = vec![StreamDesc::per_instance(VertexLayout { stride: 16, attributes: Vec::new() }, Arc::from(vec![0u8; 48]))];
        let with_stream = instanced.desc.layout_id();
        assert_eq!(instanced.desc.stream_instances(), Some(3));
        let bare = cube(MaterialId(2), PartKind::Opaque, 1.0);
        let mut scene = Scene {
            materials: vec![
                material([1.0; 4]),
                MaterialEntry { passes: Arc::new(Picky { layout: with_stream }) },
                MaterialEntry { passes: Arc::new(Picky { layout: VertexLayout::plain().id() }) },
            ],
            ..Scene::default()
        };
        let mut mismatched = instanced.clone();
        mismatched.desc.parts[0].material = MaterialId(2);
        scene.meshes = vec![instanced, bare, mismatched];
        scene.instances = (0..3).map(|m| place(m, scale_translation(1.0, [10.0, m as f32, 0.0]), m)).collect();
        let stage = StageDesc {
            kind: StageKind::Draw,
            targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            select: Select { tags: DrawableTags::ALL, pass: PassFilter::All },
            entry: plain::MATERIAL,
            ..StageDesc::default()
        };
        let vis = all_visible(&scene);
        let plan = plan_frame(&FrameDesc { stages: vec![stage], ..FrameDesc::default() }, &scene, &vis, &view_down_x(0.0), &formats());
        let meshes: Vec<u32> = plan.stages[0].batches.iter().map(|b| b.mesh.0).collect();
        assert_eq!(meshes, vec![0, 1], "the instanced mesh and the bare cube draw");
        assert_eq!(plan.layout_mismatches, 1, "the control: the bare layout does not read the stream");
    }

    #[test]
    fn transparents_draw_by_layer_then_far_to_near() {
        let mut scene = Scene {
            materials: vec![material([1.0, 1.0, 1.0, 0.5]), MaterialEntry { passes: Arc::new(Picky { layout: VertexLayout::plain().id() }) }],
            ..Scene::default()
        };
        let mut sorted = cube(MaterialId(0), PartKind::Transparent, 1.0);
        // A sorting record 100 units ahead of the mesh origin.
        sorted.desc.parts[0].sort = Some(SortPoint { position: [100.0, 0.0, 0.0], farther: 0.0, plane: None });
        scene.meshes = vec![cube(MaterialId(0), PartKind::Transparent, 1.0), sorted, cube(MaterialId(1), PartKind::Transparent, 1.0)];
        scene.instances = vec![
            place(0, scale_translation(1.0, [10.0, 0.0, 0.0]), 0),
            place(0, scale_translation(1.0, [30.0, 0.0, 0.0]), 1),
            place(1, scale_translation(1.0, [20.0, 0.0, 0.0]), 2), // sorts at 120
            place(2, scale_translation(1.0, [5.0, 0.0, 0.0]), 3),  // layer PRE: first
            place(0, scale_translation(1.0, [40.0, 0.0, 0.0]), 4),
        ];
        let stage = StageDesc {
            name: "transparents",
            kind: StageKind::Draw,
            targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            clear: None,
            select: Select { tags: DrawableTags::ALL, pass: PassFilter::Transparent },
            entry: plain::MATERIAL,
            order: DrawOrder::BackToFront,
            state_override: Some(plain::transparent_state()),
            stencil_reference: 0,
            depth_read_only: false,
            view: None,
            blend_constant: None,
            scissor: None,
        };
        let frame = FrameDesc { stages: vec![stage], ..FrameDesc::default() };
        let plan = plan_frame(&frame, &scene, &all_visible(&scene), &view_down_x(0.0), &formats());
        let order: Vec<u32> = (0..plan.record_count()).map(|r| plan.record_instance(r)).collect();
        assert_eq!(order, vec![3, 2, 4, 1, 0]);
        // 4, 1 and 0 are adjacent with the same mesh: one draw of three.
        let counts: Vec<u32> = plan.stages[0].batches.iter().map(|b| b.count).collect();
        assert_eq!(counts, vec![1, 1, 3]);
        assert!(plan.stages[0].batches.iter().all(|b| b.key.state.blend[0] == BlendKey::alpha()));
    }

    /// A sky object's part sorts behind every other, however near it is.
    /// The controls: a placed object's, and another drawable of the sky
    /// (patchy fog), sort where they are.
    #[test]
    fn a_sky_objects_parts_sort_behind_the_rest() {
        let drawn = |tags| {
            let mut scene = Scene { materials: vec![material([1.0, 1.0, 1.0, 0.5])], ..Scene::default() };
            scene.meshes = vec![cube(MaterialId(0), PartKind::Transparent, 1.0)];
            scene.instances = Vec::from([10.0, 50.0].map(|x| place(0, scale_translation(1.0, [x, 0.0, 0.0]), 0)));
            scene.instances[0].tags = tags;
            let frame = FrameDesc { stages: vec![transparent_stage()], ..FrameDesc::default() };
            let plan = plan_frame(&frame, &scene, &all_visible(&scene), &view_down_x(0.0), &formats());
            (0..plan.record_count()).map(|r| plan.record_instance(r)).collect::<Vec<u32>>()
        };
        assert_eq!(drawn(SKY_TAGS), [0, 1]);
        for tags in [DrawableTags::OBJECT, PATCHY_FOG.union(DrawableTags::SKY)] {
            assert_eq!(drawn(tags), [1, 0], "{tags:?}");
        }
    }

    /// H3-SPLASH (010_jungle's waterfall pool and its splash): a sheet
    /// below the eye in two structure parts, each with its record's plane,
    /// and an emitter (a point) above the sheet whose distance lies between
    /// the parts'. The engine's plane split draws the emitter after the
    /// whole sheet, as it lies on the eye's side of it; by distance alone
    /// (the control: the same parts without planes) the nearer part drew
    /// over the splash, cutting it along the part's edges. An emitter below
    /// the sheet draws before it. Part B's record is in its mesh's space,
    /// placed 2 down by its instance, so the plane follows the instance.
    #[test]
    fn plane_parts_sort_about_their_planes_with_the_particles() {
        let sheet = |position: [f32; 3], d: f32, plane: bool| {
            let mut mesh = cube(MaterialId(0), PartKind::Transparent, 1.0);
            mesh.desc.parts[0].sort = Some(SortPoint { position, farther: 0.0, plane: plane.then_some(SortPlane { plane: [0.0, 0.0, 1.0, d], radius: 1.0 }) });
            mesh
        };
        let order_with = |planes: bool, emitter_z: f32| {
            let mut emitter = cube(MaterialId(0), PartKind::Transparent, 1.0);
            emitter.desc.parts[0].sort = Some(SortPoint { position: [6.0, 0.0, emitter_z], farther: 0.0, plane: None });
            let mut scene = Scene { materials: vec![material([1.0, 1.0, 1.0, 0.5])], ..Scene::default() };
            scene.meshes = vec![sheet([4.0, 0.0, -2.0], -2.0, planes), sheet([8.0, 0.0, 0.0], 0.0, planes), emitter];
            scene.instances = vec![
                place(0, scale_translation(1.0, [0.0; 3]), 0),         // A, near
                place(1, scale_translation(1.0, [0.0, 0.0, -2.0]), 1), // B, far
                place(2, scale_translation(1.0, [0.0; 3]), 2),         // the emitter
            ];
            let stage = StageDesc {
                name: "transparents",
                kind: StageKind::Draw,
                targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
                select: Select { tags: DrawableTags::ALL, pass: PassFilter::Transparent },
                entry: plain::MATERIAL,
                order: DrawOrder::BackToFront,
                state_override: Some(plain::transparent_state()),
                ..StageDesc::default()
            };
            let plan = plan_frame(&FrameDesc { stages: vec![stage], ..FrameDesc::default() }, &scene, &all_visible(&scene), &view_down_x(0.0), &formats());
            (0..plan.record_count()).map(|r| plan.record_instance(r)).collect::<Vec<u32>>()
        };
        assert_eq!(order_with(true, -1.0), vec![1, 0, 2], "the splash above the sheet draws after all of it");
        assert_eq!(order_with(false, -1.0), vec![1, 2, 0], "the control: by distance the near part covers the splash");
        assert_eq!(order_with(true, -3.0), vec![2, 1, 0], "a splash below the sheet draws before it");
    }

    /// A plain material that keeps every instance its own draw, coloured
    /// by the parity of the instance drawn (red even, green odd): one
    /// material serving many instances.
    pub struct ByInstance {
        pub merges: bool,
    }

    impl MaterialPasses for ByInstance {
        fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
            PlainMaterial::new([1.0; 4]).pass(entry, vertex)
        }

        fn textures(&self, entry: EntryName) -> Vec<crate::render_methods::render_method_submit::MaterialTexture> {
            PlainMaterial::new([1.0; 4]).textures(entry)
        }

        fn merges_instances(&self, entry: EntryName) -> bool {
            let _ = entry;
            self.merges
        }

        fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
            let color = if draw.instance.is_multiple_of(2) { [1.0, 0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0, 1.0] };
            PlainMaterial::new(color).uniforms(entry)
        }
    }

    #[test]
    fn materials_that_keep_instances_apart_draw_each_alone() {
        let mut scene = Scene { materials: vec![MaterialEntry { passes: Arc::new(ByInstance { merges: false }) }], ..Scene::default() };
        scene.meshes = vec![cube(MaterialId(0), PartKind::Opaque, 1.0)];
        scene.instances = (0..3).map(|i| place(0, scale_translation(1.0, [10.0 + i as f32 * 3.0, 0.0, 0.0]), i)).collect();
        let frame = plain_frame(PlainColour::Material, false);
        let plan = plan_frame(&frame, &scene, &all_visible(&scene), &view_down_x(0.0), &formats());
        let colour = &plan.stages[1].batches;
        assert_eq!(colour.len(), 3, "one draw per instance");
        for batch in colour {
            assert_eq!(batch.count, 1);
            assert_eq!(plan.record_instances[batch.first as usize], batch.instance, "the batch names the instance its record places");
        }
        assert_eq!(plan.record_instances.len() as u32, plan.record_count());
        // The control: the same material merging draws them as one.
        scene.materials[0] = MaterialEntry { passes: Arc::new(ByInstance { merges: true }) };
        let plan = plan_frame(&frame, &scene, &all_visible(&scene), &view_down_x(0.0), &formats());
        let counts: Vec<u32> = plan.stages[1].batches.iter().map(|b| b.count).collect();
        assert_eq!(counts, vec![3]);
    }

    fn transparent_stage() -> StageDesc {
        StageDesc {
            name: "transparents",
            kind: StageKind::Draw,
            targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            select: Select { tags: DrawableTags::ALL, pass: PassFilter::Transparent },
            entry: plain::MATERIAL,
            order: DrawOrder::BackToFront,
            state_override: Some(plain::transparent_state()),
            ..StageDesc::default()
        }
    }

    #[test]
    fn rigid_transparent_parts_reorder_after_their_bones_cross() {
        use crate::render::render_scene::ObjectSortPose;

        let mut mesh = cube(MaterialId(0), PartKind::Transparent, 1.0);
        let part = |index_start, depth| MeshPart {
            index_start,
            index_count: 18,
            sort: Some(SortPoint { position: [depth, 0.0, 0.0], farther: 0.0, plane: None }),
            ..mesh.desc.parts[0].clone()
        };
        mesh.desc.parts = vec![part(0, 5.0), part(18, 9.0)];
        let bones = |a, b| Arc::new(vec![
            [1.0, 0.0, 0.0, a], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, b], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0],
        ]);
        let pose = ObjectSortPose::new(vec![Some(0), Some(1)], Some(bones(0.0, 0.0))).unwrap();
        let mut scene = Scene {
            materials: vec![material([1.0, 1.0, 1.0, 0.5])],
            meshes: vec![mesh],
            instances: vec![place(0, scale_translation(1.0, [0.0; 3]), 0)],
            ..Scene::default()
        };
        scene.moving.insert(0, pose.clone());
        let frame = FrameDesc { stages: vec![transparent_stage()], ..FrameDesc::default() };
        let vis = all_visible(&scene);
        let order = || {
            let plan = plan_frame(&frame, &scene, &vis, &view_down_x(0.0), &formats());
            plan.stages[0].batches.iter().map(|batch| batch.part).collect::<Vec<_>>()
        };

        assert_eq!(order(), [1, 0]);
        pose.bake(Some(bones(8.0, -2.0)));
        assert_eq!(order(), [0, 1], "the same mesh sorts by the newly baked pose");
        pose.bake(None);
        assert_eq!(order(), [1, 0], "removing the pose returns both points to rest");
    }

    /// A level object whose nodes run with the clock stays where it is
    /// placed, and its parts sort from their nodes at the scene's time.
    #[test]
    fn a_clock_posed_objects_parts_reorder_as_its_nodes_move() {
        use crate::render::render_scene::ClockSortPose;

        let mut mesh = cube(MaterialId(0), PartKind::Transparent, 1.0);
        let part = |index_start, depth| MeshPart {
            index_start,
            index_count: 18,
            sort: Some(SortPoint { position: [depth, 0.0, 0.0], farther: 0.0, plane: None }),
            ..mesh.desc.parts[0].clone()
        };
        mesh.desc.parts = vec![part(0, 1.0), part(18, 2.0)];
        let place_at = scale_translation(1.0, [5.0, 0.0, 0.0]);
        let mut scene = Scene {
            materials: vec![material([1.0, 1.0, 1.0, 0.5])],
            meshes: vec![mesh],
            instances: vec![place(0, place_at, 0)],
            ..Scene::default()
        };
        // Node 1 slides away from the camera, a unit a second.
        let rows = |time: f32| Arc::new(vec![
            [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, time], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0],
        ]);
        scene.moving.insert(0, Arc::new(ClockSortPose::new(Arc::from([1, 0]), rows)));
        assert_eq!(scene.placed(0), Some(place_at), "a sort pose does not move the instance");
        let frame = FrameDesc { stages: vec![transparent_stage()], ..FrameDesc::default() };
        let mut order = |time: f32| {
            scene.constants.view.time = time;
            let plan = plan_frame(&frame, &scene, &all_visible(&scene), &view_down_x(0.0), &formats());
            plan.stages[0].batches.iter().map(|batch| batch.part).collect::<Vec<_>>()
        };
        assert_eq!(order(0.0), [1, 0]);
        assert_eq!(order(3.0), [0, 1], "part 0 is on the node that slid away");
    }

    /// Halo 2's transparent list: a part's passes stay together, a part with
    /// a plane draws after what lies across it from the camera though its
    /// center is farther, and an effect, which no shader's flags place,
    /// takes the last layer. The control: the common order does none of it.
    #[test]
    fn halo_2s_transparents_sort_a_part_at_a_time_by_its_plane() {
        use blam_sim::render::render_primitive_halo2::TRANSPARENT_NODES;

        /// A level shader with neither sort flag.
        struct LevelPass;
        impl MaterialPasses for LevelPass {
            fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
                PlainMaterial::new([1.0, 1.0, 1.0, 0.5]).pass(entry, vertex)
            }

            fn sort_layer(&self) -> SortLayer {
                SortLayer(LAST_SORT_LAYER)
            }
        }

        let level_pass = || MaterialEntry { passes: Arc::new(LevelPass) };
        let mut paned = cube(MaterialId(0), PartKind::Transparent, 1.0);
        paned.desc.parts[0].sort = Some(SortPoint {
            position: [5.0, 0.0, 0.0],
            farther: 0.0,
            plane: Some(SortPlane { plane: [1.0, 0.0, 0.0, 0.0], radius: 0.0 }),
        });
        paned.desc.parts.push(MeshPart { material: MaterialId(1), ..paned.desc.parts[0].clone() });
        let mut scene = Scene {
            materials: vec![level_pass(), level_pass(), level_pass(), material([1.0, 1.0, 1.0, 0.5])],
            meshes: vec![paned, cube(MaterialId(2), PartKind::Transparent, 1.0), cube(MaterialId(3), PartKind::Transparent, 1.0)],
            // The pane's plane stands at 10, its center at 15.
            instances: [(0, 10.0), (1, 12.0), (2, 1.0)]
                .into_iter()
                .zip(0..)
                .map(|((mesh, x), index)| place(mesh, scale_translation(1.0, [x, 0.0, 0.0]), index))
                .collect(),
            ..Scene::default()
        };
        scene.instances[2].tags = DrawableTags::PARTICLES;
        let plan = |scene: &Scene, order: DrawOrder| {
            let frame = FrameDesc { stages: vec![StageDesc { order, ..transparent_stage() }], ..FrameDesc::default() };
            plan_frame(&frame, scene, &all_visible(scene), &view_down_x(0.0), &formats())
        };
        let drawn = |order: DrawOrder| plan(&scene, order).stages[0].batches.iter().map(|batch| (batch.instance, batch.part)).collect::<Vec<_>>();
        assert_eq!(drawn(DrawOrder::Halo2Transparents), [(1, 0), (0, 0), (0, 1), (2, 0)]);
        assert_eq!(drawn(DrawOrder::BackToFront), [(2, 0), (0, 0), (0, 1), (1, 0)], "control: the common order");

        // The list holds so many nodes: what is queued after them is lost.
        scene.instances = (0..=TRANSPARENT_NODES as u32).map(|i| place(1, scale_translation(1.0, [1.0 + i as f32, 0.0, 0.0]), i)).collect();
        let full = plan(&scene, DrawOrder::Halo2Transparents);
        assert_eq!(full.record_count() as usize, TRANSPARENT_NODES);
        assert_eq!(full.record_instance(0) as usize, TRANSPARENT_NODES - 1, "the farthest of those kept");
    }

    /// Halo CE's waters draw in the order the game's own sort leaves them,
    /// whatever their depths: the glass sorted in the same list changes it,
    /// and so does whether the structure or an object brings that glass. A
    /// surface's passes stay together.
    #[test]
    fn halo_ces_waters_sort_in_one_list_with_what_draws_after_them() {
        use crate::render::render_structure_halo1::CeLevelPart;
        use crate::render::render_structure_halo1::surfaces::{SurfaceGeometry, SurfaceView};
        use crate::render_methods::render_method_submit_halo1::materials::TRANSPARENT;

        /// A pass that draws at one place in the frame.
        struct Slot(EntryName, SortLayer);
        impl MaterialPasses for Slot {
            fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
                if entry != self.0 {
                    return None;
                }
                PlainMaterial::new([1.0, 1.0, 1.0, 0.5]).pass(plain::MATERIAL, vertex)
            }

            fn sort_layer(&self) -> SortLayer {
                self.1
            }
        }

        const WATER: u32 = 0;
        const GLASS: u32 = 1;
        const DECAL: u32 = 2;
        const BEFORE_WATER: u32 = 3;
        // A structure instance outside the BSP's surface runs, which this
        // empty level has none of.
        let structure = DrawableTags::STRUCTURE.union(DrawableTags::WATER);
        let geometry = SurfaceGeometry::build(&CeLevelPart::new(), |_, _, _| None).expect("an empty level");
        let stage = StageDesc {
            kind: StageKind::CeStructure(Arc::new(SurfaceView { geometry: Arc::new(geometry), flags: None })),
            select: Select { tags: DrawableTags::STRUCTURE.union(DrawableTags::OBJECT), pass: PassFilter::Transparent },
            entry: TRANSPARENT_WATER,
            ..transparent_stage()
        };
        let frame = FrameDesc { stages: vec![stage], ..FrameDesc::default() };
        let drawn = |placed: &[(u32, DrawableTags, f32)]| {
            let slot = |entry, layer| MaterialEntry { passes: Arc::new(Slot(entry, layer)) };
            let mut water = cube(MaterialId(0), PartKind::Transparent, 1.0);
            water.desc.parts.push(MeshPart { material: MaterialId(1), ..water.desc.parts[0].clone() });
            let single = |material| cube(MaterialId(material), PartKind::Transparent, 1.0);
            let scene = Scene {
                materials: vec![
                    slot(TRANSPARENT_WATER, WATER_LAYER),
                    slot(TRANSPARENT_WATER, WATER_LAYER),
                    slot(TRANSPARENT, SortLayer::NORMAL),
                    slot(IMMEDIATE, SortLayer::NORMAL),
                    slot(TRANSPARENT_WATER, DRAW_BEFORE_WATER_LAYER),
                ],
                meshes: vec![water, single(2), single(3), single(4)],
                instances: placed
                    .iter()
                    .zip(0..)
                    .map(|(&(mesh, tags, x), index)| Instance { tags, ..place(mesh, scale_translation(1.0, [x, 0.0, 0.0]), index) })
                    .collect(),
                ..Scene::default()
            };
            let plan = plan_frame(&frame, &scene, &all_visible(&scene), &view_down_x(0.0), &formats());
            plan.stages[0].batches.iter().map(|batch| (batch.instance, batch.part)).collect::<Vec<_>>()
        };
        let swapped = [(1, 0), (1, 1), (0, 0), (0, 1)];
        for (first, second) in [(10.0, 20.0), (20.0, 10.0)] {
            let waters = [(WATER, structure, first), (WATER, structure, second)];
            assert_eq!(drawn(&waters), swapped, "two waters alone change places");
            let with = |mesh, tags| drawn(&[waters[0], waters[1], (mesh, tags, 5.0)]);
            assert_eq!(with(GLASS, structure), swapped, "glass the structure brings is last already");
            assert_eq!(with(GLASS, DrawableTags::OBJECT), [(0, 0), (0, 1), (1, 0), (1, 1)], "an object's comes first and changes places too");
            assert_eq!(with(DECAL, DrawableTags::OBJECT), swapped, "a decal is never in the list");
            assert_eq!(with(BEFORE_WATER, structure), [(2, 0), (1, 0), (1, 1), (0, 0), (0, 1)]);
        }
    }

    #[test]
    fn a_stage_with_its_own_view_orders_and_selects_by_it() {
        let mut scene = Scene { materials: vec![material([1.0, 1.0, 1.0, 0.5])], ..Scene::default() };
        scene.meshes = vec![cube(MaterialId(0), PartKind::Transparent, 1.0)];
        scene.instances = (0..3).map(|i| place(0, scale_translation(1.0, [10.0 + i as f32 * 10.0, 0.0, 0.0]), i)).collect();
        let vis = all_visible(&scene);
        let order = |stage: StageDesc| {
            let plan = plan_frame(&FrameDesc { stages: vec![stage], ..FrameDesc::default() }, &scene, &vis, &view_down_x(0.0), &formats());
            (0..plan.record_count()).map(|r| plan.record_instance(r)).collect::<Vec<u32>>()
        };
        assert_eq!(order(transparent_stage()), vec![2, 1, 0], "the frame's view, at 0 looking +x: far to near");
        // From x = 40 looking back (-x) the order turns over.
        let back = FlyingCamera { position: RealPoint3d { x: 40.0, y: 0.0, z: 0.0 }, yaw: std::f32::consts::PI, fov_y: 1.2, speed: 1.0, ..FlyingCamera::default() }.view([256, 144]);
        let own = |visible| StageDesc { view: Some(Arc::new(StageView { view: back, visible, viewport: None })), ..transparent_stage() };
        assert_eq!(order(own(None)), vec![0, 1, 2], "the stage's view: far to near from x = 40");
        let only = VisibleSet { instances: vec![(1, 1.0)], objects: Vec::new() };
        assert_eq!(order(own(Some(only))), vec![1], "the stage's own instances");
    }

    #[test]
    fn read_only_stages_draw_without_depth_or_stencil_writes() {
        let scene = Scene {
            materials: vec![material([1.0; 4])],
            meshes: vec![cube(MaterialId(0), PartKind::Opaque, 1.0)],
            instances: vec![place(0, scale_translation(1.0, [10.0, 0.0, 0.0]), 0)],
            ..Scene::default()
        };
        let stage = |read_only| StageDesc {
            name: "opaque",
            kind: StageKind::Draw,
            targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            select: Select { tags: DrawableTags::ALL, pass: PassFilter::Opaque },
            entry: plain::MATERIAL,
            depth_read_only: read_only,
            ..StageDesc::default()
        };
        let write = |read_only| {
            let plan = plan_frame(&FrameDesc { stages: vec![stage(read_only)], ..FrameDesc::default() }, &scene, &all_visible(&scene), &view_down_x(0.0), &formats());
            plan.stages[0].batches[0].key.state.depth_write
        };
        assert!(write(false), "a plain opaque pass writes depth");
        assert!(!write(true), "not against a read-only depth target");
        let face = wgpu::StencilFaceState { compare: wgpu::CompareFunction::Equal, fail_op: wgpu::StencilOperation::Keep, depth_fail_op: wgpu::StencilOperation::Keep, pass_op: wgpu::StencilOperation::Replace };
        let tested = PassState {
            stencil: StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask: 32, write_mask: 0xff }),
            ..PassState::opaque()
        };
        let read_only = read_only_state(tested.clone()).stencil.state();
        assert_eq!(read_only.write_mask, 0, "no stencil write");
        assert_eq!((read_only.front.compare, read_only.read_mask), (wgpu::CompareFunction::Equal, 32), "the stencil test stays");
        assert_ne!(read_only_state(tested.clone()), tested);
    }

    /// A plain material drawn in `state`, over `flags` in the stencil.
    struct Fading {
        state: PassState,
        flags: Option<u32>,
    }

    impl MaterialPasses for Fading {
        fn pass(&self, _: EntryName, vertex: VertexKind) -> Option<PassRef> {
            Some(PassRef { state: self.state.clone(), ..PlainMaterial::new([1.0; 4]).pass(plain::MATERIAL, vertex)? })
        }

        fn stencil_reference(&self, _: EntryName) -> Option<u32> {
            self.flags
        }
    }

    #[test]
    fn a_draw_that_tests_its_fade_takes_its_level_and_skips_byte_zero() {
        use crate::rasterizer::rasterizer_stipple_halo3::object_rendering_stencil;

        let (below_one, byte_one) = (0.5 / 255.0, 1.5 / 255.0);
        let vis = VisibleSet { instances: vec![(0, 1.0), (1, below_one), (2, 0.5), (3, 0.5), (4, byte_one)], objects: Vec::new() };
        let mut stage = StageDesc {
            name: "fading",
            kind: StageKind::Draw,
            targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            select: Select { tags: DrawableTags::INSTANCE, pass: PassFilter::Opaque },
            entry: plain::MATERIAL,
            stencil_reference: 0x20,
            ..StageDesc::default()
        };
        let mut draws = |stencil, flags, read_only| {
            let passes = Arc::new(Fading { state: PassState { stencil, ..PassState::opaque() }, flags });
            let scene = Scene {
                meshes: vec![cube(MaterialId(0), PartKind::Opaque, 1.0)],
                materials: vec![MaterialEntry { passes: passes.clone() }],
                instances: (0..5).map(|i| place(0, scale_translation(1.0, [4.0, 0.0, 0.0]), i)).collect(),
                ..Scene::default()
            };
            stage.depth_read_only = read_only;
            let plan = plan_frame(&FrameDesc { stages: vec![stage.clone()], ..FrameDesc::default() }, &scene, &vis, &view_down_x(0.0), &formats());
            plan.stages[0].batches.iter().map(|batch| (batch.instance, batch.count, batch.stencil_reference(&stage, &*passes))).collect::<Vec<_>>()
        };
        for read_only in [false, true] {
            assert_eq!(draws(object_rendering_stencil(), None, read_only), [(0, 1, Some(0x3F)), (2, 2, Some(0x2F)), (4, 1, Some(0x20))], "over the stage's flags");
            assert_eq!(draws(object_rendering_stencil(), Some(0xA0), read_only), [(0, 1, Some(0xBF)), (2, 2, Some(0xAF)), (4, 1, Some(0xA0))], "over the material's");
        }
        assert_eq!(draws(StencilKey::NONE, None, false), [(0, 5, None)], "no other draw is split or dropped by its fade");
    }

    /// A Halo 4 or H2AMP object dissolves in every pass that draws it in
    /// mode 16, over the bits the pass gives it; a placed instance beside it
    /// draws whole unless the view lists its byte.
    #[test]
    fn a_halo4_object_draws_under_its_own_fade_byte() {
        use crate::decorators::decorators_halo4::h4_stencil_mode;

        let (below_one, byte_one) = (0.5 / 255.0, 1.5 / 255.0);
        let vis = VisibleSet { instances: vec![(0, 1.0), (1, below_one), (2, 0.5), (3, 0.5), (4, byte_one), (5, 0.5)], objects: Vec::new() };
        let listed = Arc::new(HashMap::from([(5, 0x30)]));
        let draws = |stencil, flags, read_only, kind: StageKind| {
            let stage = StageDesc {
                name: "dissolving",
                kind,
                targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
                select: Select { tags: DrawableTags::INSTANCE.union(DrawableTags::OBJECT), pass: PassFilter::Opaque },
                entry: plain::MATERIAL,
                stencil_reference: 0x0F,
                depth_read_only: read_only,
                ..StageDesc::default()
            };
            let passes = Arc::new(Fading { state: PassState { stencil, ..PassState::opaque() }, flags });
            let tags = |i| if i < 5 { DrawableTags::OBJECT } else { DrawableTags::INSTANCE };
            let scene = Scene {
                meshes: vec![cube(MaterialId(0), PartKind::Opaque, 1.0)],
                materials: vec![MaterialEntry { passes: passes.clone() }],
                instances: (0..6).map(|i| Instance { tags: tags(i), ..place(0, scale_translation(1.0, [4.0, 0.0, 0.0]), i) }).collect(),
                ..Scene::default()
            };
            let plan = plan_frame(&FrameDesc { stages: vec![stage.clone()], ..FrameDesc::default() }, &scene, &vis, &view_down_x(0.0), &formats());
            plan.stages[0].batches.iter().map(|batch| (batch.instance, batch.count, batch.stencil_reference(&stage, &*passes))).collect::<Vec<_>>()
        };
        let mode = h4_stencil_mode(16);
        for read_only in [false, true] {
            assert_eq!(
                draws(mode, None, read_only, StageKind::Draw),
                [(0, 1, Some(0x0F)), (2, 2, Some(0x07)), (4, 1, Some(0x00)), (5, 1, None)],
                "over the stage's bits"
            );
            assert_eq!(
                draws(mode, Some(0x2F), read_only, StageKind::Draw),
                [(0, 1, Some(0x2F)), (2, 2, Some(0x27)), (4, 1, Some(0x20)), (5, 1, Some(0x2F))],
                "a queued part keeps its 0x20"
            );
            let listing = StageKind::H4InstanceStipple { bytes: listed.clone(), inverted: false };
            assert_eq!(
                draws(mode, None, read_only, listing),
                [(0, 1, Some(0x0F)), (2, 2, Some(0x07)), (4, 1, Some(0x00)), (5, 1, Some(0x03))],
                "beside a fading instance"
            );
        }
        assert_eq!(draws(StencilKey::NONE, None, false, StageKind::Draw), [(0, 6, None)], "a pass with no fade byte draws every object whole");
    }

    /// The pre-pass writes depth where its draw does, so a faded part hides
    /// what is behind the pixels it keeps.
    #[test]
    fn an_odst_stipple_pre_pass_turns_only_the_colour_writes_off() {
        use crate::rasterizer::rasterizer_shader_definitions_odst::stipple_state;

        let pass = PlainMaterial::new([1.0; 4]).pass(plain::MATERIAL, VertexKind::World).expect("pass");
        let targets = TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() }.id(&formats());
        let stipple = PlannedStipple { pass: PassRef { state: stipple_state(), ..pass.clone() }, fade: 128 };
        for depth_write in [true, false] {
            let colour = PassState { depth_write, ..PassState::opaque() };
            let batch = PlannedBatch {
                frame_indices: None,
                key: pipeline_key(&pass, targets, Some(&colour)),
                pass: pass.clone(),
                mesh: MeshId(0),
                part: 0,
                material: MaterialId(0),
                instance: 0,
                fade: 0.5,
                object_byte: None,
                first: 0,
                count: 1,
            };
            let state = odst_stipple_batch(&batch, &stipple).key.state;
            assert_eq!((state.depth_write, state.depth_compare, state.cull), (depth_write, colour.depth_compare, colour.cull));
            assert_eq!((state.write_mask, state.stencil), ([0; 4], stipple_state().stencil));
        }
    }

    #[test]
    fn resolved_material_layouts_distinguish_pipeline_keys() {
        let Some(gpu) = crate::harness::device::gpu_for("material pipeline layouts") else { return };
        let pass = PlainMaterial::new([1.0; 4]).pass(plain::MATERIAL, VertexKind::World).expect("pass");
        let key = pipeline_key(&pass, TargetSet { color: vec![TargetRef::Hdr], depth: None, inputs: Vec::new() }.id(&formats()), None);
        let mut shaders = crate::cache::ShaderCache::default();
        let mut resolve = |kinds: &[InterfaceTextureKind], slots: &[u32], unfilterable, storage, uniform_last| {
            let layout = shaders.standard_layout_slotted(gpu, kinds, slots, unfilterable, storage);
            PipelineKey { bind_layout: layout.pipeline_key(uniform_last), ..key.clone() }
        };
        use InterfaceTextureKind::{Cube, D2};
        let original = resolve(&[D2, D2], &[0, 1], 0, 0, false);
        let mut seen = std::collections::HashSet::from([original]);
        assert!(!seen.insert(resolve(&[D2, D2], &[0, 1], 0, 0, false)), "exact layouts reuse the key");
        assert!(seen.insert(resolve(&[D2, Cube], &[0, 1], 0, 0, false)), "texture kind");
        assert!(seen.insert(resolve(&[D2, D2], &[0, 0], 0, 0, false)), "sampler slots");
        assert!(seen.insert(resolve(&[D2, D2], &[0, 1], 1, 0, false)), "filterability");
        assert!(seen.insert(resolve(&[D2, D2], &[0, 1], 0, 1, false)), "storage count");
        assert!(seen.insert(resolve(&[D2, D2], &[0, 1], 0, 0, true)), "uniform group order");
    }

    #[test]
    fn draw_permutations_preserve_state_sort_ties_and_cycles() {
        for mut order in [vec![], vec![0], vec![0, 1, 2], vec![2, 0, 1], vec![1, 0, 4, 2, 3, 5], vec![3, 2, 1, 0]] {
            let expected = order.clone();
            let mut items: Vec<_> = (0..order.len()).collect();
            permute(&mut items, &mut order);
            assert_eq!(items, expected);
            assert!(order.into_iter().eq(0..items.len()));
        }
    }

    #[test]
    fn scissors_clamp_to_the_targets_and_meet_the_viewport() {
        let size = [256, 144];
        assert_eq!(stage_scissor(None, None, size), None, "no scissor, no viewport: the whole target");
        assert_eq!(stage_scissor(Some([10, 20, 30, 40]), None, size), Some([10, 20, 30, 40]));
        assert_eq!(stage_scissor(Some([200, 100, 1000, 1000]), None, size), Some([200, 100, 56, 44]), "clamped, as GL's box past the framebuffer clips");
        assert_eq!(stage_scissor(Some([300, 0, 10, 10]), None, size), Some([256, 0, 0, 10]), "wholly outside: empty");
        assert_eq!(stage_scissor(None, Some([0, 0, 32, 32]), size), Some([0, 0, 32, 32]), "the viewport scissors to itself, as before");
        assert_eq!(stage_scissor(Some([16, 16, 64, 64]), Some([0, 0, 32, 32]), size), Some([16, 16, 16, 16]), "met with the viewport");
        assert_eq!(stage_scissor(Some([40, 40, 8, 8]), Some([0, 0, 32, 32]), size), Some([40, 40, 0, 0]), "apart from the viewport: empty");
        assert_eq!(stage_scissor(Some([u32::MAX, 0, u32::MAX, 5]), None, size), Some([256, 0, 0, 5]), "no overflow");
    }
}

/// The GPU gates: a 10,000-instance scene against its golden, a stage
/// reorder that must change the picture, and a 10% texture budget that
/// still draws with evictions counted. They need a windowless adapter and
/// skip (saying so) without one. Goldens are kept per adapter under
/// the harness goldens (`harness/goldens/<adapter>/`); an adapter with none records it.
#[cfg(test)]
mod gpu_gates {
    use std::path::PathBuf;

    use crate::render::render::tests::ByInstance;
    use crate::render::render::tests::cube;
    use crate::render::render::tests::material;
    use crate::render::render::tests::place;
    use super::*;
    use crate::cache::Budget;
    use crate::cache::texture_cache::OwnedTexture;
    use crate::cache::texture_cache::TextureKey;
    use crate::cache::texture_cache::TextureSource;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use crate::rasterizer::rasterizer_states::BlendKey;
    use crate::rasterizer::rasterizer_states::CompareKey;
    use crate::rasterizer::DEPTH_FORMAT;
    use crate::rasterizer::TextureKind;
    use crate::rasterizer::read_back_rgba8;
    use crate::rasterizer::with_error_scope;
    use blam_tags::math::real_math::Aabb;
    use blam_tags::math::matrix_math::scale_translation;
    use crate::render::render_visibility::cull;
    use crate::render_methods::render_method_submit::MaterialEntry;
    use crate::render_methods::render_method_submit::MaterialPasses;
    use crate::render_methods::render_method_submit::MaterialTexture;
    use crate::render_methods::render_method_submit::EntryName;
    use crate::render_methods::render_method_submit::VertexKind;
    use crate::render::render_stages::ClearValues;
    use crate::render::render_stages::PassFilter;
    use crate::render::render_stages::Select;
    use crate::render::render_stages::StageView;
    use crate::render::render_stages::TargetDesc;
    use crate::render::render_stages::TargetSet;
    use crate::render::render_mesh::MeshDesc;
    use crate::render::render_mesh::MeshEntry;
    use crate::render::render_mesh::MeshPart;
    use crate::render::render_mesh::PartKind;
    use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
    use crate::render::render_plain::PlainColour;
    use crate::render::render_plain::PlainMaterial;
    use crate::render::render_plain::plain_frame;
    use blam_tags::bitmap::SubresourceOrder;
    use blam_tags::math::RealPoint3d;

    const SIZE: [u32; 2] = [256, 144];

    fn gpu() -> Option<Gpu> {
        match Gpu::windowless() {
            Ok(gpu) => {
                println!("adapter: {} ({})", gpu.info.name, gpu.adapter_key());
                Some(gpu)
            }
            Err(error) => {
                println!("SKIPPED: no windowless adapter ({error})");
                None
            }
        }
    }

    fn targets(gpu: &Gpu) -> SceneTargets {
        let make = |label, format, usage| {
            let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: SIZE[0], height: SIZE[1], depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            GpuTexture { texture, view, format, size: [SIZE[0], SIZE[1], 1], mips: 1 }
        };
        let attach = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC;
        let depth_format = if gpu.has(wgpu::Features::DEPTH32FLOAT_STENCIL8) { DEPTH_FORMAT } else { wgpu::TextureFormat::Depth32Float };
        SceneTargets {
            size: SIZE,
            hdr: make("hdr", wgpu::TextureFormat::Rgba16Float, attach),
            depth: make("depth", depth_format, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING),
            ldr: make("ldr", wgpu::TextureFormat::Rgba8Unorm, attach),
        }
    }

    #[test]
    fn an_open_halo4_scene_draws_on_a_fallback_device_without_reloading() {
        use blam_sim::visibility::visibility_collection::CameraClusterState;
        use blam_tags::game::GameId;
        use crate::main::main_game::{LevelRequest, LoadedLevel, load_level};
        use crate::render::render_debug_structure::DebugColour;
        use crate::render::render_visibility::visible_level;
        use crate::sky_atm::light_shafts_halo4::shaft_targets_for;
        use wgpu::TextureFormat::{Rgba8Unorm, Rgba16Unorm};

        let tags_root = super::level_tests::kit_tags(GameId::Halo4);
        let file = tags_root.join("levels/multi/ca_redoubt/ca_redoubt.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H4EK", &file);
            return;
        }
        let Some(first) = gpu() else { return };
        let request = LevelRequest {
            tags_root,
            kit_root: None,
            game: GameId::Halo4,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: "levels\\multi\\ca_redoubt\\ca_redoubt".to_owned(),
            document: None,
            selection: None,
            host: crate::host::test_host(),
        };
        let retained = load_level(request.clone()).expect("ca_redoubt loads");
        let halo4 = retained.scene.halo4.as_ref().expect("Halo 4 frame");
        let shafts = halo4.light_shafts.as_ref().expect("ca_redoubt has light shafts");
        let base = shafts.base as usize;
        let size = [640, 360];
        let start = crate::render::render_structure::starting_camera(&retained.scene.scene);
        let (sun, _) = shafts.source(start.view(size).position, None).expect("a shaft source at the start");
        let [x, y, z] = sun.direction;
        let camera = [(0.0f32, 0.2f32), (0.3, 0.2), (-0.3, 0.2), (0.0, 0.45)]
            .into_iter()
            .map(|(turn, lift)| FlyingCamera {
                yaw: y.atan2(x) + turn,
                pitch: (z.clamp(-1.0, 1.0).asin() - lift).max(-1.2),
                ..start
            })
            .find(|camera| shafts.constants(&camera.view(size), None).is_some())
            .expect("a view that runs the shafts");
        let view = camera.view(size);
        let formats = |frame: &FrameDesc, unorm16| {
            let layout = frame.target_layout(size, unorm16);
            [layout[base].0, layout[base + 1].0, layout[base + 2].0]
        };
        // Both loads describe the full-precision targets, regardless of
        // the device available to the host at load time.
        assert_eq!(formats(&halo4.frame, true), [Rgba16Unorm, Rgba16Unorm, Rgba8Unorm]);

        let shoot = |gpu: &Gpu, loaded: &LoadedLevel, explicit_fallback: bool| {
            let mut walk = CameraClusterState::default();
            let visible = visible_level(&loaded.level, &loaded.scene, &camera, size, true, &mut walk);
            advance_level(&loaded.scene, &camera, size, LevelMoment::still(0.0));
            let scene = scene_at(&loaded.scene.scene, 0.0);
            // Use the same atmosphere entry that chose the camera direction.
            loaded.scene.halo4.as_ref().unwrap().set_frame_cluster(None);
            let mut frame = loaded.scene.frame(DebugColour::Game);
            assert_eq!(frame.stages.iter().filter(|s| s.name.starts_with("light shaft")).count(), 3);
            assert_eq!(formats(&frame, true), [Rgba16Unorm, Rgba16Unorm, Rgba8Unorm]);
            if explicit_fallback {
                // Independent control: concrete UNORM8 descriptors do not
                // need the executor's format resolution.
                frame.targets[base..base + 3].clone_from_slice(&shaft_targets_for(GameId::Halo4, false));
            }
            let temp = if gpu.unorm16_targets() && !explicit_fallback { Rgba16Unorm } else { Rgba8Unorm };
            assert_eq!(formats(&frame, gpu.unorm16_targets()), [temp, temp, Rgba8Unorm]);
            with_error_scope(gpu, || {
                let mut caches = ResourceCaches::new(gpu, Budget::default());
                let targets = SceneTargets::for_frame(gpu, size, &frame);
                let hdr = if gpu.packed_hdr_targets() { wgpu::TextureFormat::Rg11b10Ufloat } else { wgpu::TextureFormat::Rgba16Float };
                assert_eq!(targets.hdr.format, hdr);
                let stats = draw_until_ready(gpu, &frame, &scene, &visible.visible, &mut caches, &view, &targets);
                assert!(stats.draws > 0, "the fixture must draw");
                assert_eq!(stats.draws_waiting, 0, "{:?}", stats.errors);
                assert_eq!(stats.pipelines_failed, 0, "{:?}", stats.errors);
                assert_eq!(stats.bind_groups_refused, 0, "{:?}", stats.errors);
                read_back_rgba8(gpu, &targets.ldr)
            }).expect("the draw validates")
        };
        eprintln!("original HDR {:?}, shaft formats {:?}", halo4.frame.hdr_format(&first), formats(&halo4.frame, first.unorm16_targets()));
        let before = shoot(&first, &retained, false);
        assert!(before.as_chunks::<4>().0.windows(2).any(|pair| pair[0] != pair[1]), "blank baseline");

        // Start a load before recovery, but accept its completion only after
        // the replacement is made. Suppress UNORM16 on this device even on a
        // machine that could render the original frame at full precision.
        let (replacement, pending) = std::thread::scope(|scope| {
            let (started, wait_for_start) = std::sync::mpsc::sync_channel(0);
            let worker = scope.spawn(move || {
                started.send(()).expect("waiting for the load to start");
                load_level(request)
            });
            wait_for_start.recv().expect("the worker starts");
            crate::harness::device::lose_device(&first);
            let allowed = Gpu::WANTED - wgpu::Features::TEXTURE_FORMAT_16BIT_NORM - wgpu::Features::RG11B10UFLOAT_RENDERABLE;
            let replacement = Gpu::windowless_with_features(allowed).expect("a replacement device");
            (replacement, worker.join().expect("the worker completes").expect("ca_redoubt loads again"))
        });
        assert_ne!(replacement.id, first.id);
        assert!(!replacement.unorm16_targets());
        assert!(!replacement.packed_hdr_targets());
        eprintln!("replacement HDR {:?}, shaft formats {:?}", halo4.frame.hdr_format(&replacement), formats(&halo4.frame, replacement.unorm16_targets()));
        let fresh = shoot(&replacement, &pending, true);
        assert_eq!(differing(&shoot(&replacement, &pending, false), &fresh, 0), 0, "a load completing after recovery agrees with explicit UNORM8");
        assert_eq!(differing(&shoot(&replacement, &retained, false), &fresh, 0), 0, "the retained scene agrees with the fresh fallback");
        assert_eq!(formats(&halo4.frame, true), [Rgba16Unorm, Rgba16Unorm, Rgba8Unorm], "drawing did not mutate the loaded scene");
    }

    /// Render until every pipeline is built; the picture and the stats of
    /// the frame that drew everything.
    fn render(gpu: &Gpu, caches: &mut ResourceCaches, scene: &Scene, frame: &FrameDesc, view: &View, out: &SceneTargets) -> (Vec<u8>, FrameStats) {
        let vis = cull(scene, view, None);
        for _ in 0..100 {
            let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let stats = run_frame(gpu, frame, scene, &vis, caches, view, &mut enc, out);
            gpu.queue.submit([enc.finish()]);
            if stats.draws_waiting == 0 {
                gpu.wait_idle();
                assert_eq!(stats.pipelines_failed, 0, "{:?}", stats.errors);
                return (read_back_rgba8(gpu, &out.ldr), stats);
            }
            caches.pipelines.wait_idle();
        }
        panic!("pipelines never finished");
    }

    /// Pixels differing by more than `tol` in some channel.
    fn differing(a: &[u8], b: &[u8], tol: u8) -> usize {
        assert_eq!(a.len(), b.len());
        a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x.iter().zip(*y).any(|(p, q)| p.abs_diff(*q) > tol)).count()
    }

    fn golden_path(gpu: &Gpu, name: &str) -> PathBuf {
        crate::harness::gates::goldens_dir()
            .join(gpu.adapter_key())
            .join(format!("{name}.rgba"))
    }

    /// The 10,000-instance scene: a 100 × 100 grid of boxes of three meshes,
    /// each with its own material, varied in height, with a row of eight
    /// transparent panes across the front.
    fn grid_scene() -> Scene {
        let mut scene = Scene {
            materials: (0..8)
                .map(|m| {
                    let t = m as f32 / 7.0;
                    material([0.2 + 0.8 * t, 0.9 - 0.6 * t, 0.3 + 0.4 * (t * 6.0).sin().abs(), 1.0])
                })
                .collect(),
            ..Scene::default()
        };
        scene.materials.push(material([0.9, 0.2, 0.2, 0.5]));
        scene.meshes = vec![
            cube(MaterialId(0), PartKind::Opaque, 1.0),
            cube(MaterialId(3), PartKind::Opaque, 0.7),
            cube(MaterialId(6), PartKind::Opaque, 1.3),
            cube(MaterialId(8), PartKind::Transparent, 2.0),
        ];
        let mut index = 0;
        for gx in 0..100u32 {
            for gy in 0..100u32 {
                let height = 0.5 + ((gx * 7 + gy * 13) % 5) as f32 * 0.5;
                let placed = place((gx + gy) % 3, scale_translation(height, [gx as f32 * 3.0, gy as f32 * 3.0 - 150.0, 0.0]), index);
                scene.instances.push(placed);
                index += 1;
            }
        }
        for pane in 0..8u32 {
            scene.instances.push(place(3, scale_translation(1.0, [-6.0, pane as f32 * 5.0 - 17.5, 1.5]), index));
            index += 1;
        }
        scene.bounds = Aabb { min: [-10.0, -150.0, -2.0], max: [300.0, 150.0, 4.0] };
        scene
    }

    #[test]
    fn reach_mixed_far_parts_draw_once_each() {
        let mut mesh = cube(MaterialId(0), PartKind::Opaque, 1.0);
        let mut second = mesh.desc.parts[0].clone();
        mesh.desc.parts[0].index_count = 18;
        second.index_start = 18;
        second.index_count = 18;
        mesh.desc.parts.push(second);
        let scene = Scene {
            meshes: vec![mesh],
            materials: vec![material([1.0; 4])],
            instances: vec![place(0, scale_translation(1.0, [0.0; 3]), 0)],
            ..Scene::default()
        };
        let visible = VisibleSet { instances: vec![(0, 1.0)], objects: Vec::new() };
        for (far, expected) in [(true, 0), (false, 1)] {
            let mut stage = colour_stage("mixed", DrawableTags::INSTANCE, false);
            stage.kind = StageKind::ReachMixed { two_pass: Arc::new([(0, Arc::from([1usize]))].into()), far };
            let items = gather(&stage, &scene, &visible, TargetSetId(0), &mut [None], &mut FramePlan::default(), None);
            assert_eq!(items.iter().map(|item| item.part).collect::<Vec<_>>(), [expected]);
        }
    }

    #[test]
    fn halo3_cluster_parts_filter_before_draw_preparation() {
        let mut mesh = cube(MaterialId(0), PartKind::Opaque, 1.0);
        mesh.desc.parts.push(mesh.desc.parts[0].clone());
        let scene = Scene {
            meshes: vec![mesh],
            materials: vec![material([1.0; 4])],
            instances: (0..3).map(|i| place(0, scale_translation(1.0, [0.0; 3]), i)).collect(),
            ..Scene::default()
        };
        let visible = VisibleSet { instances: vec![(0, 1.0), (1, 1.0), (2, 1.0)], objects: Vec::new() };
        let mut stage = colour_stage("masked", DrawableTags::INSTANCE, false);
        stage.kind = StageKind::Halo3ClusterParts(Arc::new([(0, Box::<[usize]>::from([1])), (2, Box::<[usize]>::from([]))].into()));
        let items = gather(&stage, &scene, &visible, TargetSetId(0), &mut [None], &mut FramePlan::default(), None);
        assert_eq!(items.iter().map(|item| (item.instance, item.part)).collect::<Vec<_>>(), [(0, 1), (1, 0), (1, 1)]);
    }

    /// A loading card's plan also asks for what a later frame can draw: a
    /// material's other passes and a moving instance that is nowhere now.
    /// The control is the frame's own plan, which has neither.
    #[test]
    fn a_loading_plan_asks_for_what_later_frames_draw() {
        struct TwoSided;
        impl MaterialPasses for TwoSided {
            fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
                PlainMaterial::new([1.0; 4]).pass(entry, vertex)
            }

            fn other_passes(&self, entry: EntryName, vertex: VertexKind) -> Vec<PassRef> {
                let other = |mut pass: PassRef| {
                    pass.state.cull = CullKey::FRONT;
                    pass
                };
                self.pass(entry, vertex).map(other).into_iter().collect()
            }
        }
        struct Nowhere;
        impl crate::render::render_scene::InstanceMotion for Nowhere {
            fn transform_at(&self, _time: f32) -> Option<[f32; 12]> {
                None
            }
        }
        let mut scene = Scene {
            meshes: vec![cube(MaterialId(0), PartKind::Opaque, 1.0), cube(MaterialId(1), PartKind::Opaque, 1.0)],
            materials: vec![MaterialEntry { passes: Arc::new(TwoSided) }, material([1.0; 4])],
            instances: (0..2).map(|i| place(i, scale_translation(1.0, [0.0; 3]), i)).collect(),
            ..Scene::default()
        };
        scene.moving.insert(1, Arc::new(Nowhere));
        let visible = VisibleSet { instances: vec![(0, 1.0), (1, 1.0)], objects: Vec::new() };
        let mut stage = colour_stage("colour", DrawableTags::INSTANCE, false);
        stage.depth_read_only = true;
        let frame = FrameDesc { stages: vec![stage], ..FrameDesc::default() };
        let asked = |warming: bool| {
            let plan = plan_prepared_frame(&frame, &scene, &visible, &grid_view(), &TargetFormats::scene(&frame), false, warming);
            let asks = |batch: &PlannedBatch| {
                assert!(!batch.key.state.depth_write, "each keeps the stage's read-only depth");
                (batch.material.0, batch.key.state.cull)
            };
            plan.stages[0].batches.iter().map(asks).collect::<Vec<_>>()
        };
        assert_eq!(asked(false), [(0, CullKey::NONE)]);
        assert_eq!(asked(true), [(0, CullKey::NONE), (1, CullKey::NONE), (0, CullKey::FRONT)]);
        // A part faded out draws nothing, and is asked for all the same.
        let mut faded = frame.clone();
        faded.stages[0].state_override =
            Some(PassState { stencil: crate::rasterizer::rasterizer_stipple_halo3::object_rendering_stencil(), ..PassState::opaque() });
        let gone = VisibleSet { instances: vec![(0, 0.0)], objects: Vec::new() };
        let batches = |warming: bool| {
            plan_prepared_frame(&faded, &scene, &gone, &grid_view(), &TargetFormats::scene(&faded), false, warming).stages[0].batches.len()
        };
        assert_eq!((batches(false), batches(true)), (0, 2));
    }

    fn grid_view() -> View {
        FlyingCamera { position: RealPoint3d { x: -30.0, y: 0.0, z: 12.0 }, yaw: 0.0, pitch: -0.3, fov_y: 1.1, speed: 1.0 }.view(SIZE)
    }

    #[test]
    fn ten_thousand_instances_match_the_golden() {
        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let scene = grid_scene();
        assert_eq!(scene.instances.len(), 10_008);
        let frame = plain_frame(PlainColour::Material, false);
        let view = grid_view();
        let (picture, stats) = render(&gpu, &mut caches, &scene, &frame, &view, &out);
        let visible = cull(&scene, &view, None).instances.len();
        println!("visible {visible}, draws {}, instances {}, triangles {}", stats.draws, stats.instances, stats.triangles);
        assert!(visible > 2_000, "the view sees much of the grid ({visible})");
        // The prepass draws the opaque ones, the colour pass the same, the
        // transparent stage the panes.
        assert!(stats.draws <= 3 + 3 + 8, "instanced: {} draws", stats.draws);
        // The clear colour, sRGB-encoded as the encode stage writes it.
        let encode = |l: f64| {
            let e = if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
            (e * 255.0).round() as u8
        };
        let clear = [encode(plain::BACKGROUND[0]), encode(plain::BACKGROUND[1]), encode(plain::BACKGROUND[2]), 255];
        let drawn = differing(&picture, &clear.repeat(picture.len() / 4), 2);
        assert!(drawn > picture.len() / 4 / 5, "the grid covers much of the picture ({drawn} pixels)");
        // A moved camera must disagree with this picture.
        let moved = FlyingCamera { position: RealPoint3d { x: -30.0, y: 20.0, z: 12.0 }, yaw: 0.2, pitch: -0.3, fov_y: 1.1, speed: 1.0 }.view(SIZE);
        let (moved_picture, moved_stats) = render(&gpu, &mut caches, &scene, &frame, &moved, &out);
        assert_eq!(moved_stats.mesh_uploads, 0, "each mesh definition was uploaded once");
        assert!(differing(&picture, &moved_picture, 8) > 1_000, "a moved camera changes the picture");
        let path = golden_path(&gpu, "plain_grid_10k");
        match std::fs::read(&path) {
            Ok(golden) => {
                let diff = differing(&picture, &golden, 8);
                assert!(diff <= picture.len() / 4 / 1000, "{diff} pixels differ from {}", path.display());
                assert!(differing(&moved_picture, &golden, 8) > 1_000, "the moved picture must not match the golden");
            }
            Err(_) => {
                std::fs::create_dir_all(path.parent().expect("a folder")).expect("the goldens folder");
                std::fs::write(&path, &picture).expect("the golden");
                println!("RECORDED {} (no golden for this adapter)", path.display());
            }
        }
    }

    #[test]
    fn reordering_stages_changes_the_picture_as_specified() {
        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let scene = grid_scene();
        let view = grid_view();
        let frame = plain_frame(PlainColour::Material, false);
        let names: Vec<&str> = frame.stages.iter().map(|s| s.name).collect();
        assert_eq!(names[1..3], ["unlit colour", "transparents"]);
        // The transparents before the colour stage, which clears: they
        // vanish, leaving exactly the frame without them.
        let mut swapped = frame.clone();
        swapped.stages.swap(1, 2);
        let mut without = frame.clone();
        without.stages.remove(2);
        let (normal, stats) = render(&gpu, &mut caches, &scene, &frame, &view, &out);
        let (reordered, _) = render(&gpu, &mut caches, &scene, &swapped, &view, &out);
        let (opaque_only, _) = render(&gpu, &mut caches, &scene, &without, &view, &out);
        println!("transparent stage draws: {}", stats.draws);
        assert_eq!(differing(&reordered, &opaque_only, 0), 0, "drawn then cleared is not drawn");
        let changed = differing(&normal, &reordered, 8);
        assert!(changed > 200, "the panes are gone: {changed} pixels changed");
    }

    /// A 64 × 64 texture of one colour.
    struct Solid([u8; 4]);

    impl TextureSource for Solid {
        fn load(&self) -> Result<OwnedTexture, String> {
            Ok(OwnedTexture::Raw {
                format: wgpu::TextureFormat::Rgba8Unorm,
                kind: TextureKind::D2,
                width: 64,
                height: 64,
                mips: 1,
                order: SubresourceOrder::ChainMajor,
                bytes: self.0.repeat(64 * 64),
            })
        }
    }

    /// 32 textured boxes ahead (+x) and 32 behind (-x), each its own
    /// material and texture.
    fn textured_scene() -> Scene {
        let mut scene = Scene::default();
        for i in 0..64u32 {
            let texture = MaterialTexture {
                key: TextureKey::new("test\\solid", i),
                sampler: crate::rasterizer::SamplerState::wrap(),
                source: Arc::new(Solid([(i * 4) as u8, 255 - (i * 4) as u8, 128, 255])),
            };
            scene.materials.push(MaterialEntry { passes: Arc::new(PlainMaterial { color: [1.0; 4], texture: Some(texture) }) });
            scene.meshes.push(cube(MaterialId(i), PartKind::Opaque, 1.0));
            let side = if i < 32 { 1.0 } else { -1.0 };
            let k = (i % 32) as f32;
            scene.instances.push(place(i, scale_translation(1.0, [side * (20.0 + (k % 4.0) * 2.0), (k / 4.0).floor() * 2.0 - 7.0, 0.0]), i));
        }
        scene
    }

    #[test]
    fn a_pending_warm_texture_evicted_during_loading_cannot_block_presentation() {
        use crate::render::views::render_object_view::submit_through;
        use crate::render::views::render_view_present::{PresentGate, WARM_SIZE, gated_level_frame};
        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        let scratch = SceneTargets::new(&gpu, WARM_SIZE);
        let scene = textured_scene();
        let frame = plain_frame(PlainColour::Material, false);
        let view = ahead();
        let visible = cull(&scene, &view, None);
        let mut warm = visible.clone();
        warm.instances.push((32, 1.0)); // one more texture behind the eye
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let ready = frame_once(&gpu, &mut caches, &scene, &frame, &view, &visible, &out);
        assert!(ready.errors.is_empty() && ready.draws > 0);
        let expected = read_back_rgba8(&gpu, &out.ldr);
        let (tx, rx) = std::sync::mpsc::channel();
        let hook: crate::rasterizer::rasterizer_states::DoneHook = Arc::new(move || { let _ = tx.send(()); });
        caches.textures.decode_on_workers(1, Some(&hook));
        let mut gate = PresentGate::default();
        for round in 0..3 {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let stats = gated_level_frame(&gpu, &frame, &scene, &visible, Some(&warm), None, &mut caches,
                &view, &mut encoder, &out, &scratch, 1, &mut gate, submit_through);
            gpu.queue.submit([encoder.finish()]);
            assert!(stats.errors.is_empty(), "{stats:?}");
            if gate.shown() {
                assert!(round > 0 && stats.draws_waiting == 0 && !stats.picture_held);
                break;
            }
            caches.pipelines.wait_idle();
            while caches.textures.pending() != 0 {
                rx.recv_timeout(std::time::Duration::from_secs(30)).expect("the extra texture decoded");
                caches.textures.upload_decoded(&gpu, u64::MAX);
            }
            // Simulate budget pressure between the warm-up and its check.
            assert!(caches.textures.store.evict(&TextureKey::new("test\\solid", 32)));
        }
        assert!(gate.shown(), "the visible textures stayed resident: {:?}", gate.report());
        assert!(expected == read_back_rgba8(&gpu, &out.ldr));
    }

    #[test]
    fn a_tenth_of_the_textures_still_draws_with_evictions_counted() {
        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        let scene = textured_scene();
        let frame = plain_frame(PlainColour::Material, false);
        let ahead = FlyingCamera { fov_y: 1.2, speed: 1.0, ..FlyingCamera::default() }.view(SIZE);
        let behind = FlyingCamera { yaw: std::f32::consts::PI, fov_y: 1.2, speed: 1.0, ..FlyingCamera::default() }.view(SIZE);
        assert_eq!(cull(&scene, &ahead, None).instances.len(), 32);
        assert_eq!(cull(&scene, &behind, None).instances.len(), 32);
        let texture_bytes = 64 * 64 * 4 * 64u64;

        let run = |budget: Budget| {
            let mut caches = ResourceCaches::new(&gpu, budget);
            let mut pictures = Vec::new();
            let mut stats = Vec::new();
            for view in [&ahead, &behind, &ahead, &behind, &ahead] {
                let (picture, frame_stats) = render(&gpu, &mut caches, &scene, &frame, view, &out);
                pictures.push(picture);
                stats.push(frame_stats);
            }
            let held = caches.textures.store.bytes();
            (pictures, stats, caches.textures.uploads, caches.meshes.store.bytes(), held)
        };
        // Unlimited first: what the meshes hold, and the control.
        let (control, control_stats, control_uploads, mesh_bytes, _) = run(Budget::UNLIMITED);
        assert!(control_stats.iter().all(|s| s.texture_evictions == 0), "an unlimited budget evicts nothing");
        assert_eq!(control_uploads, 64, "each texture once");
        let limit = mesh_bytes + texture_bytes / 10;
        let (pictures, stats, uploads, _, held) = run(Budget { limit_bytes: limit });
        for s in &stats {
            assert_eq!(s.missing_textures, 0);
            assert_eq!(s.instances, 64, "every box drawn, in the prepass and the colour pass");
        }
        let evictions: u64 = stats.iter().map(|s| s.texture_evictions).sum();
        println!("budget {limit} bytes: {evictions} evictions, {uploads} uploads, {held} texture bytes held at the end");
        assert!(evictions >= 3 * 32, "each turn evicts the half not in view ({evictions})");
        assert!(uploads > control_uploads, "evicted textures were uploaded again ({uploads})");
        assert!(stats[2].texture_uploads > 0);
        for (i, (picture, control)) in pictures.iter().zip(&control).enumerate() {
            assert_eq!(differing(picture, control, 0), 0, "frame {i} draws as the unlimited budget does");
        }
        assert!(differing(&pictures[0], &pictures[1], 8) > 100, "the two views differ");
    }
    /// A 64 × 64 red texture of shape `kind`.
    struct Shaped(TextureKind);

    impl TextureSource for Shaped {
        fn load(&self) -> Result<OwnedTexture, String> {
            let bytes = [255u8, 0, 0, 255].repeat(64 * 64 * self.0.layers() as usize);
            Ok(OwnedTexture::Raw { format: wgpu::TextureFormat::Rgba8Unorm, kind: self.0, width: 64, height: 64, mips: 1, order: SubresourceOrder::ChainMajor, bytes })
        }
    }

    /// A texture of another shape on the plain pass's 2D binding: a cube (as
    /// a Halo 2 BSP switch handed one) binds its face +X as a 2D view and
    /// draws its red, the mismatch still named; a volume binds the zero
    /// stand-in (`TextureCache::zero_of`: MCC binds the view unchanged, a
    /// mismatched view reads 0) and the box draws black, named; wgpu sees no invalid bind group
    /// either way (the frame runs in an error scope). The control, a 2D
    /// texture, draws red with no error.
    #[test]
    fn a_texture_of_another_shape_than_its_binding_binds_layer_0_or_the_stand_in() {
        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        let frame = plain_frame(PlainColour::Material, false);
        let view = ahead();
        let run = |kind: TextureKind, key: u32| {
            let mut caches = ResourceCaches::new(&gpu, Budget::default());
            let texture = MaterialTexture { key: TextureKey::new("test\\shaped", key), sampler: crate::rasterizer::SamplerState::wrap(), source: Arc::new(Shaped(kind)) };
            let scene = Scene {
                materials: vec![MaterialEntry { passes: Arc::new(PlainMaterial { color: [1.0; 4], texture: Some(texture) }) }],
                meshes: vec![cube(MaterialId(0), PartKind::Opaque, 2.0)],
                instances: vec![place(0, scale_translation(1.0, [5.0, 0.0, 0.0]), 0)],
                ..Scene::default()
            };
            let stats = frame_once(&gpu, &mut caches, &scene, &frame, &view, &cull(&scene, &view, None), &out);
            (pixel(&read_back_rgba8(&gpu, &out.ldr), SIZE[0] / 2, SIZE[1] / 2), stats)
        };
        let (red, control) = run(TextureKind::D2, 0);
        println!("2D texture: {red:?}, errors {:?}", control.errors);
        assert_eq!((control.missing_textures, control.bind_groups_refused), (0, 0), "{:?}", control.errors);
        assert!(red[0] > 150 && red[1] < 60 && red[2] < 60, "control: the box samples its red texture: {red:?}");
        let (face, stats) = run(TextureKind::Cube, 1);
        println!("cube texture: {face:?}, errors {:?}", stats.errors);
        assert_eq!((stats.missing_textures, stats.bind_groups_refused), (0, 0), "{:?}", stats.errors);
        assert!(stats.errors.iter().any(|e| e.contains("test\\shaped #1") && e.contains("Cube") && e.contains("layer 0")), "{:?}", stats.errors);
        assert!(face[0] > 150 && face[1] < 60 && face[2] < 60, "the cube's face 0 red: {face:?}");
        // A texture array binds its layer 0 as the game does (Halo 4 MCC's
        // one TEXTURE2DARRAY view on a `texture2D`): a note naming the
        // binding, no error.
        let (layer, stats) = run(TextureKind::D2Array(4), 3);
        println!("array texture: {layer:?}, errors {:?}, notes {:?}", stats.errors, stats.notes);
        assert_eq!((stats.missing_textures, stats.bind_groups_refused), (0, 0), "{:?}", stats.errors);
        assert!(stats.errors.is_empty(), "the game's binding is no error: {:?}", stats.errors);
        assert!(stats.notes.iter().any(|n| n.contains("test\\shaped #3") && n.contains("D2Array(4)") && n.contains("layer 0")), "{:?}", stats.notes);
        assert!(layer[0] > 150 && layer[1] < 60 && layer[2] < 60, "the array's layer 0 red: {layer:?}");
        assert!(control.notes.is_empty() && control.errors.is_empty(), "control: no note for a 2D texture: {:?} {:?}", control.notes, control.errors);
        let (zero, stats) = run(TextureKind::D3(2), 2);
        println!("volume texture: {zero:?}, errors {:?}", stats.errors);
        assert_eq!((stats.missing_textures, stats.bind_groups_refused), (0, 0), "{:?}", stats.errors);
        assert!(stats.errors.iter().any(|e| e.contains("test\\shaped #2") && e.contains("D3") && e.contains("zero")), "{:?}", stats.errors);
        assert!(zero.iter().take(3).all(|&c| c < 20), "the zero stand-in: {zero:?}");
    }

    /// One frame of `vis` from `view`, run until every pipeline is built,
    /// in a validation error scope (a refused binding or attachment fails
    /// the test rather than aborting).
    fn frame_once(gpu: &Gpu, caches: &mut ResourceCaches, scene: &Scene, frame: &FrameDesc, view: &View, vis: &VisibleSet, out: &SceneTargets) -> FrameStats {
        for _ in 0..100 {
            let stats = with_error_scope(gpu, || {
                let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                let stats = run_frame(gpu, frame, scene, vis, caches, view, &mut enc, out);
                gpu.queue.submit([enc.finish()]);
                stats
            })
            .unwrap_or_else(|error| panic!("wgpu refused the frame: {error}"));
            if stats.draws_waiting == 0 {
                gpu.wait_idle();
                assert_eq!(stats.pipelines_failed, 0, "{:?}", stats.errors);
                return stats;
            }
            caches.pipelines.wait_idle();
        }
        panic!("pipelines never finished");
    }

    fn pixel(picture: &[u8], x: u32, y: u32) -> [u8; 4] {
        let at = ((y * SIZE[0] + x) * 4) as usize;
        picture[at..at + 4].try_into().expect("four bytes")
    }

    /// Pixels where channel `c` exceeds 150 and the other two stay under 100.
    fn dominant(picture: &[u8], c: usize) -> usize {
        picture.chunks(4).filter(|p| p[c] > 150 && (0..3).filter(|&k| k != c).all(|k| p[k] < 100)).count()
    }

    fn encode_stage() -> StageDesc {
        plain_frame(PlainColour::Material, false).stages.pop().expect("the encode")
    }

    fn colour_stage(name: &'static str, tags: DrawableTags, clear: bool) -> StageDesc {
        StageDesc {
            name,
            kind: StageKind::Draw,
            targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            clear: clear.then_some(ClearValues { color: Some(plain::BACKGROUND), depth: Some(0.0), stencil: Some(0) }),
            select: Select { tags, pass: PassFilter::Opaque },
            entry: plain::MATERIAL,
            ..StageDesc::default()
        }
    }

    fn ahead() -> View {
        FlyingCamera { fov_y: 1.2, speed: 1.0, ..FlyingCamera::default() }.view(SIZE)
    }

    #[test]
    fn a_visible_camera_waits_for_the_first_turn_before_opening() {
        use crate::render::views::render_object_view::submit_through;
        use crate::render::views::render_view_present::{PresentGate, WARM_SIZE, gated_level_frame};
        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        let scratch = SceneTargets::new(&gpu, WARM_SIZE);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let scene = Scene {
            materials: vec![material([1.0, 0.0, 0.0, 1.0])],
            meshes: vec![cube(MaterialId(0), PartKind::Opaque, 2.0)],
            instances: vec![place(0, scale_translation(1.0, [5.0, 0.0, 0.0]), 0)],
            ..Scene::default()
        };
        let view = ahead();
        let warm = cull(&scene, &view, None);
        let mut stage = colour_stage("next cluster", DrawableTags::ALL, true);
        stage.targets.color = vec![TargetRef::Ldr];
        stage.clear.as_mut().unwrap().color = Some([0.0, 1.0, 0.0, 1.0]);
        let frame = FrameDesc { stages: vec![stage], ..Default::default() };
        let mut gate = PresentGate::default();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let stats = gated_level_frame(&gpu, &frame, &scene, &VisibleSet::default(), Some(&warm), None, &mut caches,
            &view, &mut encoder, &out, &scratch, 1, &mut gate, submit_through);
        gpu.queue.submit([encoder.finish()]);
        assert!(!gate.shown() && stats.draws_waiting == 0, "a ready camera alone cannot open the gate: {:?}", gate.report());
        assert_eq!(gate.report().shaders.total, 1);
        assert_eq!(caches.pipelines.len(), 1, "the adjacent pipeline was requested");
        assert_eq!(dominant(&read_back_rgba8(&gpu, &out.ldr), 1), (SIZE[0] * SIZE[1]) as usize);
        caches.pipelines.wait_idle();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gated_level_frame(&gpu, &frame, &scene, &VisibleSet::default(), Some(&warm), None, &mut caches,
            &view, &mut encoder, &out, &scratch, 1, &mut gate, submit_through);
        gpu.queue.submit([encoder.finish()]);
        assert!(gate.shown());
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let stats = run_frame(&gpu, &frame, &scene, &warm, &mut caches, &view, &mut encoder, &out);
        gpu.queue.submit([encoder.finish()]);
        assert!(!stats.picture_held && stats.draws_waiting == 0);
        assert_eq!(stats.draws, 1);
        assert_eq!(caches.pipelines.len(), 1, "the turn reused the prefetched pipeline");
        assert!(dominant(&read_back_rgba8(&gpu, &out.ldr), 0) > 100);
    }

    #[test]
    fn a_late_surface_and_a_late_depth_copy_each_preserve_the_complete_picture() {
        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let scene = Scene {
            materials: vec![material([1.0, 0.0, 0.0, 1.0])],
            meshes: vec![cube(MaterialId(0), PartKind::Opaque, 2.0)],
            instances: vec![place(0, scale_translation(1.0, [5.0, 0.0, 0.0]), 0)],
            ..Scene::default()
        };
        let view = ahead();
        let visible = cull(&scene, &view, None);
        let mut frame = FrameDesc {
            stages: vec![colour_stage("world", DrawableTags::ALL, true), encode_stage()],
            ..Default::default()
        };
        frame_once(&gpu, &mut caches, &scene, &frame, &view, &VisibleSet::default(), &out);
        let late = |frame: &FrameDesc, caches: &mut ResourceCaches| {
            let prior = read_back_rgba8(&gpu, &out.ldr);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let waiting = run_frame(&gpu, frame, &scene, &visible, caches, &view, &mut encoder, &out);
            gpu.queue.submit([encoder.finish()]);
            assert!(waiting.picture_held && waiting.waiting_pipelines > 0 && waiting.waiting_screens == 0, "{waiting:?}");
            assert_eq!(waiting.stages, 0);
            assert!(prior == read_back_rgba8(&gpu, &out.ldr));
            let ready = frame_once(&gpu, caches, &scene, frame, &view, &visible, &out);
            assert!(!ready.picture_held && ready.errors.is_empty(), "{ready:?}");
            assert!(prior != read_back_rgba8(&gpu, &out.ldr), "the new clear or surface shows once complete");
        };
        late(&frame, &mut caches);
        frame.stages[0].clear.as_mut().unwrap().color = Some([0.0, 1.0, 0.0, 1.0]);
        frame.targets.push(TargetDesc { name: "depth for water", format: wgpu::TextureFormat::Depth32Float, size: None });
        frame.stages.insert(1, StageDesc {
            kind: StageKind::Copy { from: TargetRef::Depth.index(), to: TargetRef::Frame(0).index() },
            ..Default::default()
        });
        late(&frame, &mut caches);
    }

    fn sampling(target: TargetRef) -> MaterialEntry {
        let texture = MaterialTexture::frame(target, crate::rasterizer::SamplerState::point_clamp());
        MaterialEntry { passes: Arc::new(PlainMaterial { color: [1.0; 4], texture: Some(texture) }) }
    }

    #[test]
    fn render_pass_continuation_keeps_attachment_and_state_boundaries() {
        let pattern = crate::rasterizer::rasterizer_stipple_reach::pattern_stages("pattern");
        let first = &pattern[0];
        let next = &pattern[1];
        assert!(pattern.windows(2).all(|pair| can_share_render_pass(&pair[0], &pair[1])));
        let changes = [
            StageDesc { clear: Some(ClearValues::default()), ..next.clone() },
            StageDesc { depth_read_only: true, ..next.clone() },
            StageDesc { scissor: Some([0, 0, 32, 32]), ..next.clone() },
            StageDesc { targets: TargetSet { color: vec![TargetRef::Ldr], ..next.targets.clone() }, ..next.clone() },
            StageDesc { kind: StageKind::Copy { from: 0, to: 1 }, ..next.clone() },
            StageDesc { kind: StageKind::Clear, ..next.clone() },
        ];
        for change in changes {
            assert!(!can_share_render_pass(first, &change));
        }
        let color = colour_stage("color", DrawableTags::OBJECT, false);
        assert!(!can_share_render_pass(&color, &color));
    }

    #[test]
    fn joined_stencil_pass_keeps_each_pattern_bit_and_depth() {
        use crate::rasterizer::rasterizer_stipple_reach::{pattern_shaders, pattern_stages};
        use crate::rasterizer::rasterizer_readback::read_back;
        let Some(gpu) = gpu() else { return };
        let out = SceneTargets::new(&gpu, SIZE);
        if !out.depth.format.has_stencil_aspect() {
            println!("SKIPPED: the depth target has no stencil ({:?})", out.depth.format);
            return;
        }
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let mut frame = FrameDesc {
            shaders: pattern_shaders(),
            stages: vec![colour_stage("background", DrawableTags::STRUCTURE, true)],
            ..Default::default()
        };
        frame.stages.extend(pattern_stages("pattern"));
        let mut draw = |off| {
            let before = FRAME_PART_OFF.replace(off);
            let stats = frame_once(&gpu, &mut caches, &Scene::default(), &frame, &ahead(), &VisibleSet::default(), &out);
            FRAME_PART_OFF.set(before);
            assert!(stats.errors.is_empty() && !stats.picture_held);
            let read = |aspect| read_back(&gpu, &out.depth.texture, aspect, 0, 0).unwrap();
            (stats.passes_joined, read(wgpu::TextureAspect::StencilOnly), read(wgpu::TextureAspect::DepthOnly))
        };
        let (count, stencil, depth) = draw(None);
        let (baseline, control, reference) = draw(Some("campaign_passes"));
        assert_eq!(baseline, 0);
        if gpu.info.backend == wgpu::Backend::Metal && !frame_caches_off("campaign_passes") {
            assert_eq!(count, 2);
        }
        assert!((0..4).all(|bit| stencil.contains(&bit)));
        assert!(stencil == control && depth == reference);
    }

    #[test]
    fn an_empty_draw_preserves_the_clear_and_skips_only_the_load_store() {
        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let frame = FrameDesc {
            stages: vec![
                colour_stage("background", DrawableTags::STRUCTURE, true),
                colour_stage("empty layer", DrawableTags::OBJECT, false),
            ],
            ..Default::default()
        };
        for (control, expected) in [(true, (2, 0)), (false, (1, 1))] {
            FRAME_PART_OFF.set(control.then_some("campaign_empty"));
            let stats = frame_once(&gpu, &mut caches, &Scene::default(), &frame, &ahead(), &VisibleSet::default(), &out);
            FRAME_PART_OFF.set(None);
            assert!(stats.errors.is_empty(), "{stats:?}");
            assert_eq!((stats.stages, stats.stages_skipped), expected);
        }
    }

    #[test]
    fn frame_readback_keeps_the_rendered_exposure_across_cache_pressure() {
        use crate::cache::geometry_cache::FrameBuffers;
        use crate::render::camera_fx_settings::read_exposure;
        use crate::render::views::render_player_view::EXPOSURE_TARGET_NAME;

        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let mut frame = FrameDesc {
            targets: vec![TargetDesc { name: EXPOSURE_TARGET_NAME, size: Some([1, 1]), ..TargetDesc::default() }],
            stages: vec![StageDesc {
                name: "meter", targets: TargetSet { color: vec![TargetRef::Frame(0)], ..Default::default() },
                clear: Some(ClearValues { color: Some([0.375, 0.0, 0.0, 0.0]), ..Default::default() }),
                ..Default::default()
            }],
            ..Default::default()
        };
        let draw = |frame: &FrameDesc, caches: &mut ResourceCaches| {
            let stats = frame_once(&gpu, caches, &Scene::default(), frame, &ahead(), &VisibleSet::default(), &out);
            assert!(stats.errors.is_empty(), "{stats:?}");
            assert_eq!(read_exposure(&gpu, caches, frame, &out), Some(0.375));
        };
        frame.targets.resize(FrameBuffers::KEPT_TARGETS + 1, TargetDesc { size: Some([8, 8]), ..Default::default() });
        draw(&frame, &mut caches);
        let first = Arc::clone(&caches.meshes.frame.targets[0].3);
        draw(&frame, &mut caches);
        assert!(Arc::ptr_eq(&first, &caches.meshes.frame.targets[0].3));
        frame.targets.truncate(2);
        frame.targets[1].size = Some([16, 16]);
        draw(&frame, &mut caches);
        assert!(caches.meshes.frame.targets.len() <= FrameBuffers::KEPT_TARGETS);
    }

    /// Two frame targets of one format, cleared red and green, and a box
    /// sampling one of them: it shows that one's colour. Keyed by format
    /// (the old executor) both were one texture, the green clear last, so
    /// the red case fails. Sampling the stage's own colour target is refused.
    #[test]
    fn two_frame_targets_of_one_format_sample_apart_as_material_textures() {
        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let clear = |name, target, color| StageDesc {
            name,
            targets: TargetSet { color: vec![target], depth: None, inputs: Vec::new() },
            clear: Some(ClearValues { color: Some(color), depth: None, stencil: None }),
            ..StageDesc::default()
        };
        let frame = FrameDesc {
            targets: vec![
                TargetDesc { name: "a", format: wgpu::TextureFormat::Rgba16Float, size: None },
                TargetDesc { name: "b", format: wgpu::TextureFormat::Rgba16Float, size: None },
            ],
            stages: vec![
                clear("red", TargetRef::Frame(0), [1.0, 0.0, 0.0, 1.0]),
                clear("green", TargetRef::Frame(1), [0.0, 1.0, 0.0, 1.0]),
                colour_stage("box", DrawableTags::ALL, true),
                encode_stage(),
            ],
            shaders: Vec::new(),
        };
        let view = ahead();
        let run = |caches: &mut ResourceCaches, target: TargetRef| {
            let scene = Scene {
                materials: vec![sampling(target)],
                meshes: vec![cube(MaterialId(0), PartKind::Opaque, 2.0)],
                instances: vec![place(0, scale_translation(1.0, [5.0, 0.0, 0.0]), 0)],
                ..Scene::default()
            };
            let stats = frame_once(&gpu, caches, &scene, &frame, &view, &cull(&scene, &view, None), &out);
            (pixel(&read_back_rgba8(&gpu, &out.ldr), SIZE[0] / 2, SIZE[1] / 2), stats)
        };
        assert_eq!(frame.target_named("b"), Some(TargetRef::Frame(1)));
        let (red, stats) = run(&mut caches, TargetRef::Frame(0));
        println!("sampling a: {red:?}");
        assert_eq!((stats.frame_textures, stats.missing_textures), (1, 0), "{:?}", stats.errors);
        assert!(red[0] > 150 && red[1] < 60, "the box samples target a (red): {red:?}");
        let (green, _) = run(&mut caches, TargetRef::Frame(1));
        println!("sampling b: {green:?}");
        assert!(green[1] > 150 && green[0] < 60, "the box samples target b (green): {green:?}");
        let (own, stats) = run(&mut caches, TargetRef::Hdr);
        assert_eq!((stats.frame_textures, stats.missing_textures), (0, 1), "the stage renders to the HDR target");
        assert!(stats.errors.iter().any(|e| e.contains("renders to")), "{:?}", stats.errors);
        assert!(own.iter().take(3).all(|&c| c > 150), "white instead: {own:?}");
    }

    /// A box drawn in a read-only depth stage samples the depth target a
    /// first stage wrote: tiny reversed depths, so dark where white would
    /// be bright. Without `depth_read_only` the binding is refused (white).
    #[test]
    fn a_read_only_depth_stage_samples_the_depth_it_tests_against() {
        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let mut scene = Scene {
            materials: vec![material([0.0, 0.0, 1.0, 1.0]), sampling(TargetRef::Depth)],
            meshes: vec![cube(MaterialId(0), PartKind::Opaque, 2.0), cube(MaterialId(1), PartKind::Opaque, 2.0)],
            instances: vec![place(0, scale_translation(1.0, [5.0, 2.5, 0.0]), 0), place(1, scale_translation(1.0, [5.0, -2.5, 0.0]), 1)],
            ..Scene::default()
        };
        scene.instances[1].tags = DrawableTags::OBJECT;
        let view = ahead();
        let vis = cull(&scene, &view, None);
        assert_eq!(vis.instances.len(), 2);
        let frame = |read_only| FrameDesc {
            stages: vec![
                colour_stage("depth writer", DrawableTags::INSTANCE, true),
                StageDesc { depth_read_only: read_only, ..colour_stage("depth reader", DrawableTags::OBJECT, false) },
                encode_stage(),
            ],
            ..FrameDesc::default()
        };
        let refused = frame_once(&gpu, &mut caches, &scene, &frame(false), &view, &vis, &out);
        let white = read_back_rgba8(&gpu, &out.ldr);
        assert_eq!(refused.missing_textures, 1);
        assert!(refused.errors.iter().any(|e| e.contains("depth_read_only")), "{:?}", refused.errors);
        let bright: Vec<usize> = white.chunks(4).enumerate().filter(|(_, p)| p[0] > 150).map(|(i, _)| i).collect();
        let stats = frame_once(&gpu, &mut caches, &scene, &frame(true), &view, &vis, &out);
        let depth = read_back_rgba8(&gpu, &out.ldr);
        println!("box pixels {}, read-only stats {:?}", bright.len(), (stats.frame_textures, stats.missing_textures, &stats.errors));
        assert!(bright.len() > 100, "the refused box draws white ({})", bright.len());
        assert_eq!((stats.frame_textures, stats.missing_textures), (1, 0), "{:?}", stats.errors);
        let still_bright = bright.iter().filter(|&&i| depth[i * 4] > 60).count();
        assert_eq!(still_bright, 0, "the box shows the depth target's tiny values, not white");
        assert!(dominant(&depth, 2) > 100, "the first box still draws");
    }

    /// A first stage writes the stencil with its reference (replace); a
    /// second draws a big red box only where the stencil equals 32. With
    /// reference 32 the red shows inside the first box's outline; with the
    /// default 0 it never does.
    #[test]
    fn a_stage_stencil_reference_is_what_its_passes_write_and_test() {
        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        if !out.depth.format.has_stencil_aspect() {
            println!("SKIPPED: the depth target has no stencil ({:?})", out.depth.format);
            return;
        }
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let mut scene = Scene {
            materials: vec![material([0.0, 0.0, 1.0, 1.0]), material([1.0, 0.0, 0.0, 1.0])],
            meshes: vec![cube(MaterialId(0), PartKind::Opaque, 2.0), cube(MaterialId(1), PartKind::Opaque, 8.0)],
            instances: vec![place(0, scale_translation(1.0, [5.0, 0.0, 0.0]), 0), place(1, scale_translation(1.0, [12.0, 0.0, 0.0]), 1)],
            ..Scene::default()
        };
        scene.instances[1].tags = DrawableTags::OBJECT;
        let face = |compare, pass_op| wgpu::StencilFaceState { compare, fail_op: wgpu::StencilOperation::Keep, depth_fail_op: wgpu::StencilOperation::Keep, pass_op };
        let stencil = |compare, pass_op, write_mask| {
            StencilKey::new(&wgpu::StencilState { front: face(compare, pass_op), back: face(compare, pass_op), read_mask: 0xff, write_mask })
        };
        let writer = PassState {
            stencil: stencil(wgpu::CompareFunction::Always, wgpu::StencilOperation::Replace, 0xff),
            ..plain::opaque_state()
        };
        let tested = PassState {
            stencil: stencil(wgpu::CompareFunction::Equal, wgpu::StencilOperation::Keep, 0),
            depth_write: false,
            depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
            ..plain::opaque_state()
        };
        let frame = |reference| FrameDesc {
            stages: vec![
                StageDesc { state_override: Some(writer.clone()), stencil_reference: reference, ..colour_stage("stencil writer", DrawableTags::INSTANCE, true) },
                StageDesc { state_override: Some(tested.clone()), stencil_reference: 32, ..colour_stage("stencil tested", DrawableTags::OBJECT, false) },
                encode_stage(),
            ],
            ..FrameDesc::default()
        };
        let view = ahead();
        let vis = cull(&scene, &view, None);
        frame_once(&gpu, &mut caches, &scene, &frame(0), &view, &vis, &out);
        let zero = read_back_rgba8(&gpu, &out.ldr);
        frame_once(&gpu, &mut caches, &scene, &frame(32), &view, &vis, &out);
        let set = read_back_rgba8(&gpu, &out.ldr);
        let (blue, red_zero, red_set) = (dominant(&zero, 2), dominant(&zero, 0), dominant(&set, 0));
        println!("first box {blue} pixels; red with reference 0: {red_zero}, with 32: {red_set}");
        assert!(blue > 100, "the first box draws ({blue})");
        assert_eq!(red_zero, 0, "reference 0 writes 0: the equal-32 test never passes");
        assert!(red_set * 10 >= blue * 9, "reference 32: red fills the first box ({red_set} of {blue})");
        assert!(red_set <= blue + blue / 20, "and only the first box ({red_set} > {blue})");
    }

    #[test]
    fn odst_stipple_pairs_overlapping_parts_in_one_render_pass() {
        use crate::rasterizer::rasterizer_stipple_odst::{ALBEDO_FADED, OdstStencilMode, STIPPLE, StippleSets, insert_stipple_stages, stencil_mode};
        use crate::render::views::render_player_view::ALBEDO;
        use blam_shade::interface::{UniformBlock, UniformMember, ValueType, WgpuInterface};

        struct FadedTriangle {
            colour: [f32; 4],
            vertex: ShaderId,
            stipple: ShaderId,
            fragment: ShaderId,
        }

        impl MaterialPasses for FadedTriangle {
            fn pass(&self, entry: EntryName, _: VertexKind) -> Option<PassRef> {
                let (fragment, stencil, block) = match entry {
                    STIPPLE => (self.stipple, OdstStencilMode::StipplePrePass, "stipple_threshold"),
                    ALBEDO_FADED => (self.fragment, OdstStencilMode::ObjectStipple, "colour"),
                    ALBEDO => (self.fragment, OdstStencilMode::ObjectNoStipple, "colour"),
                    _ => return None,
                };
                let interface = WgpuInterface {
                    block: Some(UniformBlock {
                        size: 16,
                        members: vec![UniformMember { name: block.to_owned(), ty: ValueType::Vec4, offset: 0, stride: 16, count: 1 }],
                    }),
                    textures: Vec::new(),
                    samplers: Vec::new(),
                    buffers: Vec::new(),
                    attributes: Vec::new(),
                    varyings: Vec::new(),
                };
                Some(PassRef {
                    vertex: self.vertex,
                    fragment: Some(fragment),
                    layout: VertexLayout::plain().id(),
                    interface: Some(Arc::new(interface)),
                    state: PassState {
                        cull: CullKey::NONE,
                        stencil: stencil_mode(stencil),
                        depth_write: false,
                        ..PassState::opaque()
                    },
                })
            }

            fn draw_block(&self, entry: EntryName, _: &DrawContext<'_>) -> Option<Vec<u8>> {
                let value = if entry == STIPPLE { [0.0f32; 4] } else { self.colour };
                Some(bytemuck::bytes_of(&value).to_vec())
            }
        }

        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        if !out.depth.format.has_stencil_aspect() {
            println!("SKIPPED: the depth target has no stencil ({:?})", out.depth.format);
            return;
        }
        let source: Arc<str> = Arc::from("
            @group(0) @binding(0) var<uniform> value: vec4<f32>;
            @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
                let points = array(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
                return vec4(points[i], 0.5, 1.0);
            }
            @fragment fn stipple() {
                if (value.x < 0.06) { discard; }
            }
            @fragment fn colour() -> @location(0) vec4<f32> { return value; }
        ");
        let shader = |entry: &str| ShaderStage { label: "ODST stipple test", source: StageSource::Wgsl(source.clone()), entry: entry.into() };
        let (vertex, pre, fragment) = (shader("vs"), shader("stipple"), shader("colour"));
        let material = |colour| MaterialEntry {
            passes: Arc::new(FadedTriangle { colour, vertex: vertex.id(), stipple: pre.id(), fragment: fragment.id() }),
        };
        let triangle = |id| {
            let mut mesh = cube(MaterialId(id), PartKind::Opaque, 1.0);
            mesh.desc.indices = Arc::from([0, 1, 2]);
            mesh.desc.parts[0].index_count = 3;
            mesh
        };
        let scene = Scene {
            meshes: vec![triangle(0), triangle(1)],
            materials: vec![material([1.0, 0.0, 0.0, 1.0]), material([0.0, 1.0, 0.0, 1.0])],
            instances: (0..2).map(|i| place(i, scale_translation(1.0, [4.0, 0.0, 0.0]), i)).collect(),
            ..Scene::default()
        };
        let view = ahead();
        let visible = VisibleSet { instances: vec![(0, 0.25), (1, 0.75)], objects: Vec::new() };
        let mut frame = FrameDesc {
            stages: vec![StageDesc {
                name: "halo3 albedo",
                entry: ALBEDO,
                targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
                ..colour_stage("halo3 albedo", DrawableTags::INSTANCE, true)
            }],
            shaders: vec![vertex, pre, fragment],
            ..FrameDesc::default()
        };
        assert_eq!(insert_stipple_stages(&mut frame, &view, &StippleSets::split(&visible)), 2);
        let plan = plan_frame(&frame, &scene, &visible, &view, &TargetFormats::scene(&frame));
        assert!(plan.stages[0].batches.is_empty(), "the logical prepass has no independent draws");
        let paired = &plan.stages[2];
        assert_eq!(paired.batches.iter().map(|b| b.instance).collect::<Vec<_>>(), [0, 1]);
        assert_eq!(paired.odst_stipple.iter().map(|s| s.fade).collect::<Vec<_>>(), [63, 191]);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let stats = frame_once(&gpu, &mut caches, &scene, &frame, &view, &visible, &out);
        assert!(stats.errors.is_empty(), "{:?}", stats.errors);
        assert_eq!((stats.stages, stats.draws), (2, 4), "whole stage and a single paired render pass");
        // Both parts overlap exactly. The red part's lower threshold marks
        // nothing. With the old shared prepass it steals the green part's
        // stencil bit and draws red instead.
        assert_eq!(pixel(&read_back_rgba8(&gpu, &out.ldr), SIZE[0] / 2, SIZE[1] / 2), [0, 255, 0, 255]);
    }

    /// A draw's stage, view position and instances.
    type Seen = (&'static str, [f32; 3], Vec<u32>);

    /// A blue material that records what each draw's context saw.
    struct Recording {
        seen: std::sync::Mutex<Vec<Seen>>,
    }

    impl MaterialPasses for Recording {
        fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<crate::render_methods::render_method_submit::PassRef> {
            PlainMaterial::new([1.0; 4]).pass(entry, vertex)
        }

        fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
            PlainMaterial::new([1.0; 4]).textures(entry)
        }

        fn draw_uniforms(&self, entry: EntryName, draw: &crate::render_methods::render_method_submit::DrawContext<'_>) -> Vec<u8> {
            self.seen.lock().expect("not poisoned").push((draw.stage, draw.view.position, draw.instances.to_vec()));
            PlainMaterial::new([0.0, 0.0, 1.0, 1.0]).uniforms(entry)
        }
    }

    /// A light's-eye stage: its own camera (looking back, where the frame's
    /// camera does not), its own instance, a 64² colour and depth target
    /// pair and a 32² viewport. The box behind the frame's camera lands in
    /// the viewport's corner, and the material saw the stage's view. Without
    /// the override the stage draws from the frame's camera: nothing.
    #[test]
    fn a_stage_draws_from_its_own_camera_into_its_own_viewport() {
        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let recording = Arc::new(Recording { seen: std::sync::Mutex::new(Vec::new()) });
        let mut scene = Scene {
            materials: vec![material([0.0, 1.0, 0.0, 1.0]), MaterialEntry { passes: recording.clone() }],
            meshes: vec![cube(MaterialId(0), PartKind::Opaque, 2.0), cube(MaterialId(1), PartKind::Opaque, 2.0)],
            instances: vec![place(0, scale_translation(1.0, [5.0, 0.0, 0.0]), 0), place(1, scale_translation(1.0, [-5.0, 0.0, 0.0]), 1)],
            ..Scene::default()
        };
        scene.instances[1].tags = DrawableTags::OBJECT;
        let view = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 3.0 }, fov_y: 1.2, speed: 1.0, ..FlyingCamera::default() }.view(SIZE);
        let vis = cull(&scene, &view, None);
        assert_eq!(vis.instances.iter().map(|v| v.0).collect::<Vec<_>>(), vec![0], "the frame's camera sees only the box ahead");
        let light = FlyingCamera { yaw: std::f32::consts::PI, fov_y: 1.2, speed: 1.0, ..FlyingCamera::default() }.view([32, 32]);
        let only_behind = VisibleSet { instances: vec![(1, 1.0)], objects: Vec::new() };
        let own = Arc::new(StageView { view: light, visible: Some(only_behind), viewport: Some([0, 0, 32, 32]) });
        let frame = |stage_view: Option<Arc<StageView>>| FrameDesc {
            targets: vec![
                TargetDesc { name: "light colour", format: wgpu::TextureFormat::Rgba8Unorm, size: Some([64, 64]) },
                TargetDesc { name: "light depth", format: wgpu::TextureFormat::Depth32Float, size: Some([64, 64]) },
            ],
            stages: vec![StageDesc {
                name: "light",
                kind: StageKind::Draw,
                targets: TargetSet { color: vec![TargetRef::Frame(0)], depth: Some(TargetRef::Frame(1)), inputs: Vec::new() },
                clear: Some(ClearValues { color: Some([0.0, 0.0, 0.0, 1.0]), depth: Some(0.0), stencil: None }),
                select: Select { tags: DrawableTags::ALL, pass: PassFilter::Opaque },
                entry: plain::MATERIAL,
                view: stage_view,
                ..StageDesc::default()
            }],
            shaders: Vec::new(),
        };
        let light_target = |caches: &ResourceCaches| {
            let (_, _, _, texture) = caches
                .meshes
                .frame
                .targets
                .iter()
                .find(|(format, size, _, _)| *format == wgpu::TextureFormat::Rgba8Unorm && *size == [64, 64])
                .expect("the light's colour target");
            read_back_rgba8(&gpu, texture)
        };
        let blue_at = |picture: &[u8]| -> Vec<(u32, u32)> {
            picture
                .chunks(4)
                .enumerate()
                .filter(|(_, p)| p[2] > 100 && p[1] < 60)
                .map(|(i, _)| ((i % 64) as u32, (i / 64) as u32))
                .collect()
        };
        let stats = frame_once(&gpu, &mut caches, &scene, &frame(Some(own)), &view, &vis, &out);
        assert!(stats.errors.is_empty(), "{:?}", stats.errors);
        let blue = blue_at(&light_target(&caches));
        println!("blue pixels from the light: {}", blue.len());
        assert!(blue.len() > 50, "the box behind shows from the light ({})", blue.len());
        assert!(blue.iter().all(|&(x, y)| x < 32 && y < 32), "only inside the viewport");
        let seen = recording.seen.lock().expect("not poisoned").clone();
        assert!(!seen.is_empty() && seen.iter().all(|(stage, position, instances)| *stage == "light" && *position == [0.0; 3] && *instances == [1]), "the material saw the stage's view and instance: {seen:?}");
        // The control: no override, the frame's camera and visible set.
        let stats = frame_once(&gpu, &mut caches, &scene, &frame(None), &view, &vis, &out);
        assert!(stats.errors.is_empty(), "{:?}", stats.errors);
        assert!(blue_at(&light_target(&caches)).is_empty(), "the frame's camera does not see the box behind");
        // A viewport outside the targets is refused, not recorded.
        let outside = Arc::new(StageView { view: light, visible: None, viewport: Some([48, 48, 32, 32]) });
        let stats = frame_once(&gpu, &mut caches, &scene, &frame(Some(outside)), &view, &vis, &out);
        assert!(stats.errors.iter().any(|e| e.contains("viewport")), "{:?}", stats.errors);
    }

    /// Two boxes share one material that colours by the instance drawn: kept
    /// apart, each draw gets its own block (red, green); merged, both take
    /// the first instance's (red, red).
    #[test]
    fn one_material_serves_many_instances_when_draws_stay_apart() {
        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let view = ahead();
        let run = |caches: &mut ResourceCaches, merges: bool| {
            let scene = Scene {
                materials: vec![MaterialEntry { passes: Arc::new(ByInstance { merges }) }],
                meshes: vec![cube(MaterialId(0), PartKind::Opaque, 2.0)],
                instances: vec![place(0, scale_translation(1.0, [5.0, 2.5, 0.0]), 0), place(0, scale_translation(1.0, [5.0, -2.5, 0.0]), 1)],
                ..Scene::default()
            };
            let stats = frame_once(&gpu, caches, &scene, &plain_frame(PlainColour::Material, false), &view, &cull(&scene, &view, None), &out);
            let picture = read_back_rgba8(&gpu, &out.ldr);
            (dominant(&picture, 0), dominant(&picture, 1), stats.draws)
        };
        let (red, green, draws) = run(&mut caches, false);
        println!("apart: red {red}, green {green}, {draws} draws");
        assert!(red > 100 && green > 100, "each box its own colour");
        assert!(green * 2 > red && red * 2 > green, "the boxes are alike in size");
        let (red, green, merged_draws) = run(&mut caches, true);
        println!("merged: red {red}, green {green}, {merged_draws} draws");
        assert_eq!(green, 0, "merged, both take instance 0's red");
        assert!(merged_draws < draws, "merged draws fewer");
    }

    /// A plain white material with its own blend constant.
    struct OwnConstant([f64; 4]);

    impl MaterialPasses for OwnConstant {
        fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<crate::render_methods::render_method_submit::PassRef> {
            PlainMaterial::new([1.0; 4]).pass(entry, vertex)
        }

        fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
            PlainMaterial::new([1.0; 4]).textures(entry)
        }

        fn uniforms(&self, entry: EntryName) -> Vec<u8> {
            PlainMaterial::new([1.0; 4]).uniforms(entry)
        }

        fn blend_constant(&self, entry: EntryName) -> Option<[f64; 4]> {
            let _ = entry;
            Some(self.0)
        }
    }

    /// A white box drawn with colour = source × constant (`Constant`,
    /// `Zero`): green under the stage's constant, black (wgpu's 0) without
    /// one, blue where the material's own constant replaces the stage's.
    /// (The box must be white: a red one times green is black whatever the
    /// constant, which is how this gate once failed with every case black.)
    #[test]
    fn a_stage_blend_constant_is_what_constant_blends_read() {
        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let to_constant = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Constant, dst_factor: wgpu::BlendFactor::Zero, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        let state = PassState { blend: [BlendKey::new(Some(to_constant)); 4], ..plain::opaque_state() };
        let view = ahead();
        let run = |caches: &mut ResourceCaches, material: MaterialEntry, constant: Option<[f64; 4]>| {
            let scene = Scene {
                materials: vec![material],
                meshes: vec![cube(MaterialId(0), PartKind::Opaque, 2.0)],
                instances: vec![place(0, scale_translation(1.0, [5.0, 0.0, 0.0]), 0)],
                ..Scene::default()
            };
            let frame = FrameDesc {
                stages: vec![
                    StageDesc { state_override: Some(state.clone()), blend_constant: constant, ..colour_stage("constant", DrawableTags::ALL, true) },
                    encode_stage(),
                ],
                ..FrameDesc::default()
            };
            frame_once(&gpu, caches, &scene, &frame, &view, &cull(&scene, &view, None), &out);
            pixel(&read_back_rgba8(&gpu, &out.ldr), SIZE[0] / 2, SIZE[1] / 2)
        };
        let green = [0.0, 1.0, 0.0, 1.0];
        let set = run(&mut caches, material([1.0; 4]), Some(green));
        let unset = run(&mut caches, material([1.0; 4]), None);
        let own = run(&mut caches, MaterialEntry { passes: Arc::new(OwnConstant([0.0, 0.0, 1.0, 1.0])) }, Some(green));
        println!("stage constant {set:?}, none {unset:?}, the material's own {own:?}");
        // The plain pass shades the face toward the eye by 0.72 (sRGB 222).
        assert!(set[1] > 150 && set[0] < 30 && set[2] < 30, "the stage's constant (green): {set:?}");
        assert!(unset.iter().take(3).all(|&c| c < 30), "no constant: wgpu's 0 (black): {unset:?}");
        assert!(own[2] > 150 && own[0] < 30 && own[1] < 30, "the material's constant (blue): {own:?}");
    }

    /// A WGSL pass that colours by `colour[0]` of a storage buffer in the
    /// storage group, its interface naming that one buffer.
    struct StorageColour {
        vertex: crate::rasterizer::rasterizer_shader_definitions::ShaderStage,
        fragment: crate::rasterizer::rasterizer_shader_definitions::ShaderStage,
        storage: Option<crate::render_methods::render_method_submit::StorageData>,
    }

    const STORAGE_COLOUR_WGSL: &str = r"
struct Draw { view_proj: mat4x4<f32>, eye: vec4<f32>, params: vec4<f32> };
@group(0) @binding(0) var<uniform> draw: Draw;
@group(2) @binding(0) var<storage, read> colour: array<vec4<f32>>;
struct Record { row0: vec4<f32>, row1: vec4<f32>, row2: vec4<f32>, fade: vec4<f32>, ids: vec4<u32> };
@group(3) @binding(0) var<storage, read> records: array<Record>;
@vertex fn vs(@location(0) p: vec3<f32>, @builtin(instance_index) i: u32) -> @builtin(position) vec4<f32> {
    let r = records[i];
    let q = vec4<f32>(p, 1.0);
    var c = draw.view_proj * vec4<f32>(dot(r.row0, q), dot(r.row1, q), dot(r.row2, q), 1.0);
    if (draw.params.x > 0.5) { c.z = (c.z + c.w) * 0.5; }
    c.y = -c.y;
    return c;
}
@fragment fn fs() -> @location(0) vec4<f32> { return colour[0]; }
";

    impl StorageColour {
        fn new(rgba: Option<[f32; 4]>) -> Self {
            use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
            use crate::rasterizer::rasterizer_shader_definitions::StageSource;
            let source: Arc<str> = Arc::from(STORAGE_COLOUR_WGSL);
            let stage = |entry: &str| ShaderStage { label: "storage colour", source: StageSource::Wgsl(source.clone()), entry: entry.to_owned() };
            let storage = rgba.map(|c| {
                let bytes: Vec<u8> = c.iter().flat_map(|v| v.to_le_bytes()).collect();
                crate::render_methods::render_method_submit::StorageData::new(Arc::from(bytes))
            });
            Self { vertex: stage("vs"), fragment: stage("fs"), storage }
        }
    }

    impl MaterialPasses for StorageColour {
        fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<crate::render_methods::render_method_submit::PassRef> {
            let _ = vertex;
            let interface = blam_shade::interface::WgpuInterface {
                buffers: vec![blam_shade::interface::StorageBinding { name: "colour".into(), binding: 0 }],
                ..Default::default()
            };
            (entry == plain::MATERIAL).then(|| crate::render_methods::render_method_submit::PassRef {
                vertex: self.vertex.id(),
                fragment: Some(self.fragment.id()),
                layout: crate::rasterizer::rasterizer_vertex_definitions::VertexLayout::plain().id(),
                interface: Some(Arc::new(interface)),
                state: plain::opaque_state(),
            })
        }

        fn stage(&self, id: crate::rasterizer::ShaderId) -> Option<crate::rasterizer::rasterizer_shader_definitions::ShaderStage> {
            [&self.vertex, &self.fragment].into_iter().find(|s| s.id() == id).cloned()
        }

        fn draw_storage(&self, entry: EntryName, draw: &crate::render_methods::render_method_submit::DrawContext<'_>) -> Vec<crate::render_methods::render_method_submit::StorageData> {
            let _ = (entry, draw);
            self.storage.iter().cloned().collect()
        }
    }

    /// A material's storage buffer reaches its pass (group 2): the box is
    /// the buffer's green, then its blue from a second material. Control: a
    /// material that gives no buffer to a pass naming one is not drawn (the
    /// background stays) and the frame says why.
    #[test]
    fn a_materials_storage_buffer_is_what_its_pass_reads() {
        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let view = ahead();
        let run = |caches: &mut ResourceCaches, rgba: Option<[f32; 4]>| {
            let scene = Scene {
                materials: vec![MaterialEntry { passes: Arc::new(StorageColour::new(rgba)) }],
                meshes: vec![cube(MaterialId(0), PartKind::Opaque, 2.0)],
                instances: vec![place(0, scale_translation(1.0, [5.0, 0.0, 0.0]), 0)],
                ..Scene::default()
            };
            let frame = FrameDesc { stages: vec![colour_stage("storage", DrawableTags::ALL, true), encode_stage()], ..FrameDesc::default() };
            let stats = frame_once(&gpu, caches, &scene, &frame, &view, &cull(&scene, &view, None), &out);
            (pixel(&read_back_rgba8(&gpu, &out.ldr), SIZE[0] / 2, SIZE[1] / 2), stats)
        };
        let (green, stats) = run(&mut caches, Some([0.0, 1.0, 0.0, 1.0]));
        let (blue, _) = run(&mut caches, Some([0.0, 0.0, 1.0, 1.0]));
        let (none, refused) = run(&mut caches, None);
        println!("storage: green {green:?} ({} draws), blue {blue:?}, none {none:?} errors {:?}", stats.draws, refused.errors);
        assert!(stats.errors.is_empty(), "{:?}", stats.errors);
        assert!(green[1] > 200 && green[0] < 30 && green[2] < 30, "the buffer's green: {green:?}");
        assert!(blue[2] > 200 && blue[0] < 30 && blue[1] < 30, "the second material's blue: {blue:?}");
        assert!(none[1] < 100 && none[2] < 100, "control: not drawn without its buffer: {none:?}");
        assert!(refused.errors.iter().any(|e| e.contains("storage buffers")), "{:?}", refused.errors);
    }

    /// A WGSL pass that places each vertex by the patch's `bc` (location 0)
    /// over its triangle's corners (1-3, `get_vertex`'s blend) and colours it
    /// by location 4: what the water vertex reads, small. The same source
    /// serves a mesh carrying everything per vertex and a patch mesh with a
    /// per-instance stream; `layout` is the one its meshes have.
    struct PatchColour {
        vertex: crate::rasterizer::rasterizer_shader_definitions::ShaderStage,
        fragment: crate::rasterizer::rasterizer_shader_definitions::ShaderStage,
        layout: VertexLayoutId,
    }

    const PATCH_COLOUR_WGSL: &str = r"
struct Draw { view_proj: mat4x4<f32>, eye: vec4<f32>, params: vec4<f32> };
@group(0) @binding(0) var<uniform> draw: Draw;
struct Out { @builtin(position) clip: vec4<f32>, @location(0) colour: vec4<f32> };
@vertex fn vs(@location(0) bc: vec3<f32>, @location(1) a: vec3<f32>, @location(2) b: vec3<f32>, @location(3) c: vec3<f32>, @location(4) colour: vec4<f32>) -> Out {
    let p = a * bc.z + b * bc.y + c * bc.x;
    var clip = draw.view_proj * vec4<f32>(p, 1.0);
    if (draw.params.x > 0.5) { clip.z = (clip.z + clip.w) * 0.5; }
    clip.y = -clip.y;
    var o: Out;
    o.clip = clip;
    o.colour = colour;
    return o;
}
@fragment fn fs(i: Out) -> @location(0) vec4<f32> { return i.colour; }
";

    impl PatchColour {
        fn new(layout: VertexLayoutId) -> Self {
            use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
            use crate::rasterizer::rasterizer_shader_definitions::StageSource;
            let source: Arc<str> = Arc::from(PATCH_COLOUR_WGSL);
            let stage = |entry: &str| ShaderStage { label: "patch colour", source: StageSource::Wgsl(source.clone()), entry: entry.to_owned() };
            Self { vertex: stage("vs"), fragment: stage("fs"), layout }
        }
    }

    impl MaterialPasses for PatchColour {
        fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<crate::render_methods::render_method_submit::PassRef> {
            let _ = vertex;
            (entry == plain::MATERIAL).then(|| crate::render_methods::render_method_submit::PassRef {
                vertex: self.vertex.id(),
                fragment: Some(self.fragment.id()),
                layout: self.layout,
                interface: None,
                state: plain::opaque_state(),
            })
        }

        fn stage(&self, id: crate::rasterizer::ShaderId) -> Option<crate::rasterizer::rasterizer_shader_definitions::ShaderStage> {
            [&self.vertex, &self.fragment].into_iter().find(|s| s.id() == id).cloned()
        }
    }

    /// Two triangles in front of the camera, red and green: each one's three
    /// corners and colour (13 floats).
    fn patch_triangles() -> Vec<[f32; 13]> {
        let triangle = |corners: [[f32; 3]; 3], colour: [f32; 4]| {
            let mut t = [0.0f32; 13];
            for (k, c) in corners.iter().enumerate() {
                t[3 * k..3 * k + 3].copy_from_slice(c);
            }
            t[9..].copy_from_slice(&colour);
            t
        };
        vec![
            triangle([[5.0, -2.0, -1.0], [5.0, -0.2, -1.0], [5.0, -1.1, 1.0]], [1.0, 0.0, 0.0, 1.0]),
            triangle([[5.0, 0.2, -1.0], [5.0, 2.0, -1.0], [5.0, 1.1, 1.0]], [0.0, 1.0, 0.0, 1.0]),
        ]
    }

    /// The corners and colour at locations 1-4, from byte `at`.
    fn triangle_attributes(at: u32) -> Vec<crate::rasterizer::rasterizer_vertex_definitions::VertexAttribute> {
        use crate::rasterizer::rasterizer_vertex_definitions::VertexAttribute;
        use crate::rasterizer::rasterizer_vertex_definitions::VertexFormat;
        let mut attributes: Vec<VertexAttribute> = (0..3).map(|k| VertexAttribute { location: 1 + k, format: VertexFormat::Float32x3, offset: at + 12 * k }).collect();
        attributes.push(VertexAttribute { location: 4, format: VertexFormat::Float32x4, offset: at + 36 });
        attributes
    }

    fn floats(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// One scene of one mesh drawn with a [`PatchColour`] of its layout id.
    fn patch_scene(desc: MeshDesc) -> Scene {
        let layout = desc.layout_id();
        Scene {
            materials: vec![MaterialEntry { passes: Arc::new(PatchColour::new(layout)) }],
            meshes: vec![MeshEntry { desc }],
            instances: vec![place(0, scale_translation(1.0, [0.0; 3]), 0)],
            ..Scene::default()
        }
    }

    /// The engine's water patch per triangle, expanded on the CPU: each patch
    /// vertex carries its triangle's corners and colour, then its `bc`.
    fn expanded_patches(triangles: &[[f32; 13]]) -> MeshDesc {
        use crate::rasterizer::rasterizer_vertex_definitions::VertexAttribute;
        use crate::rasterizer::rasterizer_vertex_definitions::VertexFormat;
        let (patch, patch_indices) = crate::render::render_water::water_patch();
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for (t, triangle) in triangles.iter().enumerate() {
            let first = (t * patch.len()) as u32;
            for bc in &patch {
                vertices.extend(floats(triangle));
                vertices.extend(floats(bc));
            }
            indices.extend(patch_indices.iter().map(|&i| first + u32::from(i)));
        }
        let mut attributes = triangle_attributes(0);
        attributes.push(VertexAttribute { location: 0, format: VertexFormat::Float32x3, offset: 52 });
        let index_count = indices.len() as u32;
        MeshDesc {
            layout: VertexLayout { stride: 64, attributes },
            vertices: Arc::from(vertices),
            indices: Arc::from(indices),
            parts: vec![MeshPart { index_start: 0, index_count, material: MaterialId(0), kind: PartKind::Opaque, sort: None }],
            streams: Vec::new(),
            bounds: Aabb { min: [4.9, -2.1, -1.1], max: [5.1, 2.1, 1.1] },
        }
    }

    /// One shared patch (`bc` per vertex) and the triangles as a
    /// per-instance stream.
    fn instanced_patches(triangles: &[[f32; 13]]) -> MeshDesc {
        use crate::render::render_mesh::StreamDesc;
        let (patch, patch_indices) = crate::render::render_water::water_patch();
        let vertices: Vec<u8> = patch.iter().flat_map(|bc| floats(&bc[..])).collect();
        let indices: Vec<u32> = patch_indices.iter().map(|&i| u32::from(i)).collect();
        let stream: Vec<u8> = triangles.iter().flat_map(|t| floats(&t[..])).collect();
        let index_count = indices.len() as u32;
        MeshDesc {
            layout: crate::rasterizer::rasterizer_vertex_definitions::position_layout(),
            vertices: Arc::from(vertices),
            indices: Arc::from(indices),
            parts: vec![MeshPart { index_start: 0, index_count, material: MaterialId(0), kind: PartKind::Opaque, sort: None }],
            streams: vec![StreamDesc::per_instance(VertexLayout { stride: 52, attributes: triangle_attributes(0) }, Arc::from(stream))],
            bounds: Aabb { min: [4.9, -2.1, -1.1], max: [5.1, 2.1, 1.1] },
        }
    }

    /// The per-instance stream draws what the CPU expansion draws: two
    /// triangles of water patches, as 272 vertices carrying everything, and
    /// as one 136-vertex patch with a two-element per-instance stream, give
    /// the same picture to the bit, and both triangles show. Must-fail
    /// controls: the stream holding only the first triangle (an executor
    /// that drew one GPU instance per record, the scene's one, would draw
    /// that) differs, and so does the expansion with the second triangle
    /// recoloured.
    #[test]
    fn instanced_patches_draw_what_expanded_patches_draw() {
        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let view = ahead();
        let frame = FrameDesc { stages: vec![colour_stage("patches", DrawableTags::ALL, true), encode_stage()], ..FrameDesc::default() };
        let mut run = |desc: MeshDesc| {
            let scene = patch_scene(desc);
            let stats = frame_once(&gpu, &mut caches, &scene, &frame, &view, &cull(&scene, &view, None), &out);
            (read_back_rgba8(&gpu, &out.ldr), stats)
        };
        let triangles = patch_triangles();
        let (expanded, expanded_stats) = run(expanded_patches(&triangles));
        let (instanced, instanced_stats) = run(instanced_patches(&triangles));
        let (one, _) = run(instanced_patches(&triangles[..1]));
        let mut recoloured = triangles;
        recoloured[1][9..].copy_from_slice(&[0.0, 0.0, 1.0, 1.0]);
        let (other, _) = run(expanded_patches(&recoloured));
        let (red, green) = (dominant(&expanded, 0), dominant(&expanded, 1));
        println!(
            "patches: expanded {red} red, {green} green px ({} triangles); instanced {} triangles, {} px differ; one-instance control {} px, recoloured control {} px; errors {:?}",
            expanded_stats.triangles,
            instanced_stats.triangles,
            differing(&expanded, &instanced, 0),
            differing(&expanded, &one, 0),
            differing(&expanded, &other, 0),
            instanced_stats.errors
        );
        assert!(instanced_stats.errors.is_empty(), "{:?}", instanced_stats.errors);
        assert!(red > 200 && green > 200, "both triangles show: {red} red, {green} green");
        assert_eq!(instanced_stats.triangles, expanded_stats.triangles, "675 indices a patch, two patches either way");
        assert_eq!(instanced_stats.triangles, 2 * 225);
        assert_eq!(differing(&expanded, &instanced, 0), 0, "the instanced patches draw the expanded picture");
        assert!(differing(&expanded, &one, 0) > 200, "control: one GPU instance leaves the green triangle out");
        assert!(differing(&expanded, &other, 0) > 200, "control: the comparison sees a recoloured triangle");
    }

    /// H3-ORBS: a full-screen stage whose constant is written into its
    /// source (as Halo 3's bloom threshold holds the metered exposure) asks
    /// for a new pipeline when the constant moves, and in that frame the
    /// pipeline is still pending. The frame is the scene cleared to a
    /// colour, a stage scaling it by the constant into a frame target, and a
    /// copy of that target to the LDR. Drawn red at ×1 until built, then
    /// once green at ×0.5 (the live view's next frame): the scaling stage
    /// draws this frame's green with the pipeline it last drew with (×1),
    /// where it once left the red of the frame before in its target, stuck
    /// under every later view. The control draws the green frame until its
    /// own pipeline is built: half green, so the constant is the source's.
    #[test]
    fn a_full_screen_stage_waiting_on_its_pipeline_draws_this_frame_with_its_last() {
        use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
        use crate::rasterizer::rasterizer_shader_definitions::StageSource;
        use crate::render::render_stages::TargetDesc;
        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let scene = Scene::default();
        let view = ahead();
        let vis = cull(&scene, &view, None);
        let shader = |label: &'static str, scale: f32| ShaderStage {
            label,
            source: StageSource::Wgsl(Arc::from(format!(
                "@group(0) @binding(0) var input0: texture_2d<f32>;\n\
                 @fragment fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{\n\
                     let c = textureLoad(input0, vec2<i32>(frag.xy), 0);\n\
                     return vec4<f32>(c.rgb * {scale:?}, 1.0);\n\
                 }}\n"
            ))),
            entry: "fs_main".to_owned(),
        };
        let frame = |colour: [f64; 4], scale: f32| {
            let (scaled, copy) = (shader("scaled", scale), shader("copy", 1.0));
            FrameDesc {
                targets: vec![TargetDesc { name: "scaled", format: wgpu::TextureFormat::Rgba16Float, size: None }],
                stages: vec![
                    StageDesc {
                        name: "clear",
                        targets: TargetSet { color: vec![TargetRef::Hdr], depth: None, inputs: Vec::new() },
                        clear: Some(ClearValues { color: Some(colour), depth: None, stencil: None }),
                        ..StageDesc::default()
                    },
                    StageDesc {
                        name: "scale",
                        kind: StageKind::FullScreen(scaled.id()),
                        targets: TargetSet { color: vec![TargetRef::Frame(0)], depth: None, inputs: vec![TargetRef::Hdr] },
                        ..StageDesc::default()
                    },
                    StageDesc {
                        name: "copy",
                        kind: StageKind::FullScreen(copy.id()),
                        targets: TargetSet { color: vec![TargetRef::Ldr], depth: None, inputs: vec![TargetRef::Frame(0)] },
                        ..StageDesc::default()
                    },
                ],
                shaders: vec![scaled, copy],
            }
        };
        let centre = || pixel(&read_back_rgba8(&gpu, &out.ldr), SIZE[0] / 2, SIZE[1] / 2);
        frame_once(&gpu, &mut caches, &scene, &frame([1.0, 0.0, 0.0, 1.0], 1.0), &view, &vis, &out);
        let red = centre();
        let green = frame([0.0, 1.0, 0.0, 1.0], 0.5);
        let next = with_error_scope(&gpu, || {
            let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let stats = run_frame(&gpu, &green, &scene, &vis, &mut caches, &view, &mut enc, &out);
            gpu.queue.submit([enc.finish()]);
            stats
        })
        .unwrap_or_else(|error| panic!("wgpu refused the frame: {error}"));
        gpu.wait_idle();
        let waiting = centre();
        frame_once(&gpu, &mut caches, &scene, &green, &view, &vis, &out);
        let built = centre();
        println!("first frame {red:?}; next frame, its pipeline waiting ({} waiting): {waiting:?}; built: {built:?}", next.draws_waiting);
        assert_eq!(red, [255, 0, 0, 255], "the first frame draws red at ×1");
        assert!(next.draws_waiting > 0, "the next frame's scaling pipeline was still being built");
        assert!(!next.picture_held, "the compatible pipeline draws the new inputs");
        assert_eq!(waiting, [0, 255, 0, 255], "the waiting frame shows this frame's green (at the last pipeline's ×1), not the red before");
        assert!(built[0] == 0 && (120..=136).contains(&built[1]), "control: built, the stage scales by its own ×0.5: {built:?}");
    }

    fn fallback_test_frame(kind: StageKind, inputs: Vec<TargetRef>, shaders: Vec<ShaderStage>, color: [f64; 4]) -> FrameDesc {
        let result = TargetRef::Frame(0);
        FrameDesc {
            targets: vec![
                TargetDesc { name: "bloom result", format: wgpu::TextureFormat::Rgba8Unorm, size: None },
                TargetDesc { name: "light shafts", ..TargetDesc::default() },
            ],
            shaders,
            stages: vec![
                StageDesc {
                    kind: StageKind::Clear,
                    targets: TargetSet { color: vec![TargetRef::Hdr, TargetRef::Ldr, TargetRef::Frame(1)], ..Default::default() },
                    clear: Some(ClearValues { color: Some(color), ..Default::default() }),
                    ..Default::default()
                },
                StageDesc {
                    name: "bloom test",
                    kind,
                    targets: TargetSet { color: vec![result], depth: None, inputs },
                    ..Default::default()
                },
                StageDesc { kind: StageKind::Copy { from: result.index(), to: TargetRef::Ldr.index() }, ..Default::default() },
            ],
        }
    }

    fn fallback_test_shader(source: impl Into<Arc<str>>) -> ShaderStage {
        ShaderStage { label: "full-screen fallback test", source: StageSource::Wgsl(source.into()), entry: "fs".to_owned() }
    }

    fn first_fallback_attempt(gpu: &Gpu, caches: &mut ResourceCaches, frame: &FrameDesc, out: &SceneTargets) -> FrameStats {
        with_error_scope(gpu, || {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let stats = run_frame(gpu, frame, &Scene::default(), &VisibleSet::default(), caches, &ahead(), &mut encoder, out);
            gpu.queue.submit([encoder.finish()]);
            stats
        }).expect("the frame attempt validates")
    }

    fn assert_held_picture(gpu: &Gpu, out: &SceneTargets, stats: &FrameStats, old_color: [u8; 4]) {
        assert_eq!(stats.waiting_screens, 1, "the first request always reports pending: {stats:?}");
        assert!(stats.picture_held && stats.errors.is_empty(), "{stats:?}");
        assert_eq!(stats.stages, 0, "even stages before the pending pass must not record");
        assert_eq!(pixel(&read_back_rgba8(gpu, &out.ldr), 0, 0), old_color);
    }

    #[test]
    fn a_pending_full_screen_pass_with_a_shorter_lut_holds_the_picture() {
        let Some(gpu) = gpu() else { return };
        let out = SceneTargets::new(&gpu, SIZE);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let lut_frame = |rows: usize, color: [f32; 4]| {
            let shader = fallback_test_shader(format!(
                "@group(0) @binding(0) var<uniform> lut: array<vec4f, {rows}>;\n\
                 @fragment fn fs() -> @location(0) vec4f {{ return lut[{}]; }}",
                rows - 1,
            ));
            let kind = StageKind::FullScreenWith { fragment: shader.id(), constants: vec![color; rows].into() };
            fallback_test_frame(kind, vec![], vec![shader], [0.0; 4])
        };
        let red = lut_frame(4, [1.0, 0.0, 0.0, 1.0]);
        let green = lut_frame(1, [0.0, 1.0, 0.0, 1.0]);
        frame_once(&gpu, &mut caches, &Scene::default(), &red, &ahead(), &VisibleSet::default(), &out);
        let stats = first_fallback_attempt(&gpu, &mut caches, &green, &out);
        assert_held_picture(&gpu, &out, &stats, [255, 0, 0, 255]);
        frame_once(&gpu, &mut caches, &Scene::default(), &green, &ahead(), &VisibleSet::default(), &out);
        assert_eq!(pixel(&read_back_rgba8(&gpu, &out.ldr), 0, 0), [0, 255, 0, 255]);
    }

    #[test]
    fn a_pending_packed_variant_does_not_use_the_rgba_variant() {
        let Some(gpu) = gpu() else { return };
        if !gpu.packed_hdr_targets() {
            return;
        }
        let rgba_out = SceneTargets::new(&gpu, SIZE);
        let packed_out = SceneTargets::new_with_hdr(&gpu, SIZE, wgpu::TextureFormat::Rg11b10Ufloat);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let rgba = fallback_test_shader("@fragment fn fs() -> @location(0) vec4f { return vec4f(1.0, 0.0, 0.0, 1.0); }");
        let packed = fallback_test_shader("@fragment fn fs() -> @location(0) vec4f { return vec4f(0.0, 1.0, 0.0, 1.0); }");
        let kind = StageKind::FullScreenByHdr { rgba: rgba.id(), packed: packed.id(), binding: Default::default(), constants: None };
        // The curve only reads an intermediate in this probe: the HDR
        // variant changes even though its input and output bindings do not.
        let frame = fallback_test_frame(kind, vec![TargetRef::Frame(1)], vec![rgba, packed], [0.0, 0.0, 1.0, 1.0]);
        let previous = FrameDesc { stages: vec![frame.stages[0].clone()], targets: frame.targets.clone(), ..Default::default() };
        first_fallback_attempt(&gpu, &mut caches, &previous, &packed_out);
        frame_once(&gpu, &mut caches, &Scene::default(), &frame, &ahead(), &VisibleSet::default(), &rgba_out);
        assert_eq!(pixel(&read_back_rgba8(&gpu, &rgba_out.ldr), 0, 0), [255, 0, 0, 255]);
        let stats = first_fallback_attempt(&gpu, &mut caches, &frame, &packed_out);
        assert_held_picture(&gpu, &packed_out, &stats, [0, 0, 255, 255]);
        frame_once(&gpu, &mut caches, &Scene::default(), &frame, &ahead(), &VisibleSet::default(), &packed_out);
        assert_eq!(pixel(&read_back_rgba8(&gpu, &packed_out.ldr), 0, 0), [0, 255, 0, 255]);
    }

    #[test]
    fn a_pending_shafted_add_does_not_present_another_views_bloom() {
        let Some(gpu) = gpu() else { return };
        let out_a = SceneTargets::new(&gpu, SIZE);
        let out_b = SceneTargets::new(&gpu, SIZE);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let plain_add = fallback_test_shader(
            "@group(0) @binding(0) var bloom: texture_2d<f32>;\n\
             @fragment fn fs() -> @location(0) vec4f { return textureLoad(bloom, vec2i(0), 0); }",
        );
        let shafted = |weight, color| {
            let shader = fallback_test_shader(format!(
                "@group(0) @binding(0) var bloom: texture_2d<f32>;\n\
                 @group(0) @binding(1) var shafts: texture_2d<f32>;\n\
                 @fragment fn fs() -> @location(0) vec4f {{ return mix(textureLoad(bloom, vec2i(0), 0), textureLoad(shafts, vec2i(0), 0), {weight}); }}",
            ));
            fallback_test_frame(StageKind::FullScreen(shader.id()), vec![TargetRef::Hdr, TargetRef::Frame(1)], vec![shader], color)
        };
        let fog_off = fallback_test_frame(StageKind::FullScreen(plain_add.id()), vec![TargetRef::Hdr], vec![plain_add], [1.0, 0.0, 0.0, 1.0]);
        caches.set_view(Some(1));
        frame_once(&gpu, &mut caches, &Scene::default(), &fog_off, &ahead(), &VisibleSet::default(), &out_a);
        caches.set_view(Some(2));
        let other_view = shafted(0.25, [0.0, 0.0, 1.0, 1.0]);
        frame_once(&gpu, &mut caches, &Scene::default(), &other_view, &ahead(), &VisibleSet::default(), &out_b);
        let scratch = caches.meshes.frame.target_nth(&gpu, wgpu::TextureFormat::Rgba8Unorm, SIZE, 0);
        assert_eq!(pixel(&read_back_rgba8(&gpu, &scratch), 0, 0), [0, 0, 255, 255], "both views used the same scratch");
        let fog_on = shafted(0.5, [0.0, 1.0, 0.0, 1.0]);
        caches.set_view(Some(1));
        let stats = first_fallback_attempt(&gpu, &mut caches, &fog_on, &out_a);
        assert_held_picture(&gpu, &out_a, &stats, [255, 0, 0, 255]);
        frame_once(&gpu, &mut caches, &Scene::default(), &fog_on, &ahead(), &VisibleSet::default(), &out_a);
        assert_eq!(pixel(&read_back_rgba8(&gpu, &out_a.ldr), 0, 0), [0, 255, 0, 255]);
        assert_eq!(pixel(&read_back_rgba8(&gpu, &out_b.ldr), 0, 0), [0, 0, 255, 255]);
    }

    /// A screen pass that can never draw is reported and left out, and the
    /// rest of the frame shows. Holding for it would keep the old picture,
    /// or the loading card, up for good. Control: while the shader that
    /// will fail is still being built, the picture is held.
    #[test]
    fn a_screen_pass_that_failed_for_good_does_not_hold_the_picture() {
        struct Lost;
        impl MaterialPasses for Lost {
            fn pass(&self, _entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
                let known = PlainMaterial::new([1.0; 4]).pass(plain::MATERIAL, vertex)?;
                Some(PassRef { vertex: crate::rasterizer::ShaderId(u64::MAX), ..known })
            }
        }

        let Some(gpu) = gpu() else { return };
        let unregistered = fallback_test_shader("@fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }");
        let broken = fallback_test_shader("@fragment fn fs() -> @location(0) vec4f { return not_declared; }");
        let mut quad = place(0, scale_translation(1.0, [5.0, 0.0, 0.0]), 0);
        quad.tags = DrawableTags::SCREEN;
        let scene = Scene {
            materials: vec![MaterialEntry { passes: Arc::new(Lost) }],
            meshes: vec![cube(MaterialId(0), PartKind::Opaque, 2.0)],
            instances: vec![quad],
            ..Scene::default()
        };
        let visible = VisibleSet { instances: vec![(0, 1.0)], objects: Vec::new() };
        for (what, kind, shaders, builds) in [
            ("a shader nobody registered", StageKind::FullScreen(unregistered.id()), vec![], false),
            ("a shader that does not compile", StageKind::FullScreen(broken.id()), vec![broken], true),
            ("a screen material", StageKind::DrawWith { constants: Arc::default(), textures: Arc::default() }, vec![], false),
        ] {
            let out = SceneTargets::new(&gpu, SIZE);
            let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
            let mut frame = fallback_test_frame(kind, vec![], shaders, [0.0, 1.0, 0.0, 1.0]);
            // Its result is not copied over the picture here.
            frame.stages.pop();
            let lost = frame.stages.last_mut().expect("the pass under test");
            lost.entry = plain::MATERIAL;
            lost.select = Select { tags: DrawableTags::SCREEN, pass: PassFilter::All };
            if builds {
                let first = first_fallback_attempt(&gpu, &mut caches, &frame, &out);
                assert!(first.picture_held && first.waiting_screens == 1, "{what}: {first:?}");
            }
            let stats = draw_until_ready(&gpu, &frame, &scene, &visible, &mut caches, &ahead(), &out);
            assert!(!stats.picture_held && stats.draws_waiting == 0, "{what}: {stats:?}");
            assert_eq!((stats.pipelines_failed, stats.errors.len()), (1, 1), "{what}: {stats:?}");
            assert_eq!(pixel(&read_back_rgba8(&gpu, &out.ldr), 0, 0), [0, 255, 0, 255], "{what}");
        }
    }

    /// A box filling the view, drawn by a stage with a scissor: red exactly
    /// inside the rectangle and the clear colour outside (the clear is not
    /// scissored). The control, no scissor, is red outside too. A rectangle
    /// running past the targets is clamped to them, not refused.
    #[test]
    fn a_scissored_stage_writes_only_inside_its_rectangle() {
        let Some(gpu) = gpu() else { return };
        let out = targets(&gpu);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let scene = Scene {
            materials: vec![material([1.0, 0.0, 0.0, 1.0])],
            meshes: vec![cube(MaterialId(0), PartKind::Opaque, 20.0)],
            instances: vec![place(0, scale_translation(1.0, [12.0, 0.0, 0.0]), 0)],
            ..Scene::default()
        };
        let view = ahead();
        let vis = cull(&scene, &view, None);
        let frame = |scissor| FrameDesc {
            stages: vec![StageDesc { scissor, ..colour_stage("scissored box", DrawableTags::ALL, true) }, encode_stage()],
            ..FrameDesc::default()
        };
        // Red pixels inside and outside `[x, y, w, h]`.
        let red = |picture: &[u8], [x, y, w, h]: [u32; 4]| {
            let (mut inside, mut outside) = (0usize, 0usize);
            for py in 0..SIZE[1] {
                for px in 0..SIZE[0] {
                    let p = pixel(picture, px, py);
                    if p[0] > 150 && p[1] < 100 && p[2] < 100 {
                        if (x..x + w).contains(&px) && (y..y + h).contains(&py) {
                            inside += 1;
                        } else {
                            outside += 1;
                        }
                    }
                }
            }
            (inside, outside)
        };
        let rect = [64, 32, 96, 48];
        let cut_stats = frame_once(&gpu, &mut caches, &scene, &frame(Some(rect)), &view, &vis, &out);
        let cut = read_back_rgba8(&gpu, &out.ldr);
        frame_once(&gpu, &mut caches, &scene, &frame(None), &view, &vis, &out);
        let whole = read_back_rgba8(&gpu, &out.ldr);
        let clamped_stats = frame_once(&gpu, &mut caches, &scene, &frame(Some([200, 100, 1000, 1000])), &view, &vis, &out);
        let clamped = read_back_rgba8(&gpu, &out.ldr);
        let ((cut_in, cut_out), (whole_in, whole_out)) = (red(&cut, rect), red(&whole, rect));
        let (clamped_in, clamped_out) = red(&clamped, [200, 100, SIZE[0] - 200, SIZE[1] - 100]);
        println!(
            "scissored: {cut_in} red inside, {cut_out} outside; control (no scissor): {whole_in} inside, {whole_out} outside; clamped: {clamped_in} inside, {clamped_out} outside; errors {:?} {:?}",
            cut_stats.errors, clamped_stats.errors
        );
        assert!(cut_stats.errors.is_empty() && clamped_stats.errors.is_empty(), "{:?} {:?}", cut_stats.errors, clamped_stats.errors);
        assert_eq!(cut_in, 96 * 48, "red fills the rectangle");
        assert_eq!(cut_out, 0, "and nothing outside it");
        assert_eq!(whole_in, 96 * 48, "control: the box covers the rectangle");
        assert!(whole_out > 20_000, "control: without the scissor the box fills the view ({whole_out})");
        assert_eq!((clamped_in, clamped_out), (56 * 44, 0), "a rectangle past the targets is cut to them");
    }

    /// A box writes depth and stencil 32 into a `Depth32FloatStencil8` frame
    /// target; copy stages carry it into a `Depth32Float` target and into
    /// another `Depth32FloatStencil8` one, which read back bit for bit equal
    /// to it (the depth, and the stencil where both have one). The control
    /// replaces the copies with clears: the uncopied targets differ. A copy
    /// into a depth target of another size is still refused.
    #[test]
    fn a_depth_copy_round_trips_the_written_depth_and_stencil() {
        use crate::rasterizer::rasterizer_readback::read_back;
        let Some(gpu) = gpu() else { return };
        if !gpu.has(wgpu::Features::DEPTH32FLOAT_STENCIL8) {
            println!("SKIPPED: the adapter has no Depth32FloatStencil8");
            return;
        }
        let out = targets(&gpu);
        let mut caches = ResourceCaches::new(&gpu, Budget::UNLIMITED);
        let scene = Scene {
            materials: vec![material([0.0, 0.0, 1.0, 1.0])],
            meshes: vec![cube(MaterialId(0), PartKind::Opaque, 2.0)],
            instances: vec![place(0, scale_translation(1.0, [5.0, 0.0, 0.0]), 0)],
            ..Scene::default()
        };
        let view = ahead();
        let vis = cull(&scene, &view, None);
        let (source, depth_copy, stencil_copy, small) = (TargetRef::Frame(0), TargetRef::Frame(1), TargetRef::Frame(2), TargetRef::Frame(3));
        let targets = vec![
            TargetDesc { name: "source depth", format: DEPTH_FORMAT, size: None },
            TargetDesc { name: "depth copy", format: wgpu::TextureFormat::Depth32Float, size: None },
            TargetDesc { name: "depth and stencil copy", format: DEPTH_FORMAT, size: None },
            TargetDesc { name: "small depth", format: wgpu::TextureFormat::Depth32Float, size: Some([64, 64]) },
        ];
        let face = wgpu::StencilFaceState {
            compare: wgpu::CompareFunction::Always,
            fail_op: wgpu::StencilOperation::Keep,
            depth_fail_op: wgpu::StencilOperation::Keep,
            pass_op: wgpu::StencilOperation::Replace,
        };
        let writer = StageDesc {
            targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(source), inputs: Vec::new() },
            state_override: Some(PassState {
                stencil: StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask: 0xff, write_mask: 0xff }),
                ..plain::opaque_state()
            }),
            stencil_reference: 32,
            ..colour_stage("depth and stencil writer", DrawableTags::ALL, true)
        };
        let copy = |name: &'static str, to: TargetRef| StageDesc { name, kind: StageKind::Copy { from: source.index(), to: to.index() }, ..StageDesc::default() };
        let clear = |name: &'static str, to: TargetRef| StageDesc {
            name,
            targets: TargetSet { color: Vec::new(), depth: Some(to), inputs: Vec::new() },
            clear: Some(ClearValues { color: None, depth: Some(0.0), stencil: Some(0) }),
            ..StageDesc::default()
        };
        let frame = |stages: Vec<StageDesc>| FrameDesc { targets: targets.clone(), stages, shaders: Vec::new() };
        let ordinals = frame(Vec::new()).target_ordinals(SIZE);
        let read = |caches: &mut ResourceCaches, index: usize, aspect| {
            let t = &targets[index];
            let texture = caches.meshes.frame.target_nth(&gpu, t.format, t.size_at(SIZE), ordinals[index]);
            read_back(&gpu, &texture.texture, aspect, 0, 0).expect("the texture reads back")
        };
        let differ = |a: &[u8], b: &[u8]| {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b).filter(|(x, y)| x != y).count()
        };
        let (depth, stencil) = (wgpu::TextureAspect::DepthOnly, wgpu::TextureAspect::StencilOnly);

        let control = frame_once(&gpu, &mut caches, &scene, &frame(vec![writer.clone(), clear("uncopied", depth_copy), clear("uncopied with stencil", stencil_copy)]), &view, &vis, &out);
        let uncopied = [read(&mut caches, 1, depth), read(&mut caches, 2, depth), read(&mut caches, 2, stencil)];
        let stats = frame_once(&gpu, &mut caches, &scene, &frame(vec![writer.clone(), copy("copy", depth_copy), copy("copy with stencil", stencil_copy)]), &view, &vis, &out);
        let (source_depth, source_stencil) = (read(&mut caches, 0, depth), read(&mut caches, 0, stencil));
        let copied = [read(&mut caches, 1, depth), read(&mut caches, 2, depth), read(&mut caches, 2, stencil)];
        let refused = frame_once(&gpu, &mut caches, &scene, &frame(vec![writer, copy("too small", small)]), &view, &vis, &out);

        let box_depth = source_depth.chunks(4).filter(|d| d.iter().any(|&b| b != 0)).count();
        let box_stencil = source_stencil.iter().filter(|&&s| s == 32).count();
        let diffs = |set: &[Vec<u8>; 3]| [differ(&set[0], &source_depth), differ(&set[1], &source_depth), differ(&set[2], &source_stencil)];
        println!(
            "source: {box_depth} depth texels written, {box_stencil} stencil 32; bytes differing (depth, depth+stencil depth, stencil): copied {:?}, uncopied {:?}; stages {} (errors {:?}), control errors {:?}, refused {:?}",
            diffs(&copied),
            diffs(&uncopied),
            stats.stages,
            stats.errors,
            control.errors,
            refused.errors
        );
        assert!(stats.errors.is_empty() && control.errors.is_empty(), "{:?} {:?}", stats.errors, control.errors);
        assert_eq!(stats.stages, 3, "the writer and both copies ran");
        assert!(box_depth > 100 && box_depth < (SIZE[0] * SIZE[1]) as usize, "the box writes depth over part of the target ({box_depth})");
        assert_eq!(box_stencil, box_depth, "and stencil 32 where it writes depth");
        assert_eq!(diffs(&copied), [0, 0, 0], "Depth32FloatStencil8 into Depth32Float and into itself: depth and stencil bit for bit");
        let [depth_left, both_left, stencil_left] = diffs(&uncopied);
        assert!(depth_left > 100 && both_left > 100, "control: the uncopied targets keep their cleared depth ({depth_left}, {both_left})");
        assert_eq!(stencil_left, box_stencil, "control: and their cleared stencil");
        assert!(refused.errors.iter().any(|e| e.contains("too small") && e.contains("differ")), "a copy between sizes is refused: {:?}", refused.errors);
    }
}


#[cfg(test)]
use crate::render::render_transparents::TRANSPARENT_ENTRY;
#[cfg(test)]
use crate::render::render_transparents::TransparentCount;
#[cfg(test)]
use crate::render::render_transparents::structure_transparents;
#[cfg(test)]
use crate::render::render_transparents::transparents_stage;
#[cfg(test)]
use crate::render::render_patchy_fog::PATCHY_FOG;
#[cfg(test)]
use crate::render::render_patchy_fog::PATCHY_FOG_STRIDE;
#[cfg(test)]
use crate::render::render_patchy_fog::PATCHY_FOG_WINDOW_BOUNDS;
#[cfg(test)]
use crate::render::render_patchy_fog::PatchyFogGlobals;
#[cfg(test)]
use crate::render::render_patchy_fog::PatchyFogSetting;
#[cfg(test)]
use crate::render::render_patchy_fog::PatchyFogState;
#[cfg(test)]
use crate::render::render_patchy_fog::PatchyFogWeighted;
#[cfg(test)]
use crate::render::render_patchy_fog::inverse_z_transform;
#[cfg(test)]
use crate::render::render_patchy_fog::multiply_add_blend;
#[cfg(test)]
use crate::render::render_patchy_fog::patchy_fog_constants;
#[cfg(test)]
use crate::render::render_patchy_fog::patchy_fog_layout;
#[cfg(test)]
use crate::render::render_patchy_fog::patchy_fog_quad;
use std::sync::Mutex;


use crate::cache::texture_cache::TextureKey;
#[cfg(test)]
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_states::ShaderId;
#[cfg(test)]
use blam_tags::math::real_math::Aabb;
#[cfg(test)]
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
#[cfg(test)]
use blam_tags::math::real_math::cross;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::SortLayer;
use crate::render_methods::render_method_submit::EntryName;
#[cfg(test)]
use blam_sim::visibility::visibility_collection::FadeRange;
#[cfg(test)]
use crate::render::render_instance::Instance;
#[cfg(test)]
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialPasses;
#[cfg(test)]
use crate::render::render_mesh::MeshDesc;
#[cfg(test)]
use crate::render::render_mesh::MeshEntry;
#[cfg(test)]
use crate::render::render_mesh::MeshPart;
#[cfg(test)]
use crate::render::render_mesh::PartKind;
#[cfg(test)]
use crate::render::render_instance::PickId;
#[cfg(test)]
use crate::render::render_mesh::SortPoint;
#[cfg(test)]
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
#[cfg(test)]
use crate::render::render_stages::PassFilter;
#[cfg(test)]
use crate::render::render_stages::Select;
use blam_shade::hlsl::emit::Stage;
use crate::render::views::render_player_view::BlockValue;
use crate::render::views::render_player_view::Halo3LevelState;
use crate::render::views::render_player_view::Halo3ViewGlobals;
use crate::render::views::render_player_view::halo3_global;
use crate::render::views::render_player_view::write_block;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Explicit;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Shaders;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Vertex;

/// What picking names for a B-8 drawable: the kind in [`PickId`](crate::render::render_instance::PickId)'s top bits
/// (B-2 uses 1 and 2).
pub mod pick_kind {
    pub const WATER: u8 = 3;
    pub const DECAL: u8 = 4;
    pub const DECORATOR: u8 = 5;
    pub const PATCHY_FOG: u8 = 6;
}

// ---------------------------------------------------------------- slots and targets

/// Where in the Halo 3 frame a B-8 stage goes (the module table). B-6's
/// `Halo3Slot`: `AlbedoFirst` and `AlbedoDecals` are its `Albedo` (in this
/// order: the engine draws decorators first, decals last), `StaticLightingDecals`
/// its `StaticLighting`, `Water` its `Water`, `Transparents` its
/// `Transparents`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FrameSlot {
    /// The albedo stage's first draw: decorators.
    AlbedoFirst,
    /// After object, structure and sky albedo: decals pass 0.
    AlbedoDecals,
    /// After object, structure and sky static lighting: decals pass 1.
    StaticLightingDecals,
    /// After the opaque world: the scene copy, then water.
    Water,
    /// The sorted transparents.
    Transparents,
}

/// One B-8 stage and the slot it belongs in.
#[derive(Debug, Clone)]
pub struct LayerStage {
    pub slot: FrameSlot,
    pub stage: StageDesc,
}

/// The frame's targets as B-8's stages use them; B-6 fills it from its
/// frame. Halo 3's albedo stage writes albedo (RT0) and normal (RT1); the lit
/// stages write the accumulation targets (`accum LDR`, `accum HDR`: 1-h3 C.1).
#[derive(Debug, Clone)]
pub struct LayerTargets {
    /// Albedo then normal.
    pub albedo: Vec<TargetRef>,
    /// The accumulation targets the lit stages write.
    pub lit: Vec<TargetRef>,
    pub depth: TargetRef,
    /// The copy of the lit colour water samples (`post_LDR`, 1-h3 B.2 row 4):
    /// a frame target in the format of `lit[0]`.
    pub scene_copy: TargetRef,
}

impl LayerTargets {
    /// A stage drawing into `color` with the frame's depth.
    pub fn set(&self, color: &[TargetRef]) -> TargetSet {
        TargetSet { color: color.to_vec(), depth: Some(self.depth), inputs: Vec::new() }
    }
}

/// What a layer function added to the scene, and its stages.
#[derive(Debug, Clone, Default)]
pub struct LayerOutput {
    pub stages: Vec<LayerStage>,
    pub meshes: usize,
    pub instances: usize,
    /// Vertex and index bytes added.
    pub bytes: u64,
    /// What could not be drawn, and why.
    pub notes: Vec<String>,
}

/// A B-8 layer as B-6's level frame takes it (its `Halo3Layer`): meshes,
/// materials and instances with layer-local ids (mesh and material 0 are
/// the layer's first), each instance with its own [`PickId`](crate::render::render_instance::PickId), the stages at
/// their slots, and the shader stages its explicit materials name.
#[derive(Default)]
pub struct Layer {
    pub name: &'static str,
    pub scene: Scene,
    pub stages: Vec<LayerStage>,
    pub shaders: Vec<ShaderStage>,
    /// Vertex and index bytes.
    pub bytes: u64,
    pub notes: Vec<String>,
}

impl Layer {
    /// A layer from what a builder added to a fresh `scene`.
    pub fn from_output(name: &'static str, scene: Scene, output: LayerOutput, shaders: Vec<ShaderStage>) -> Self {
        Layer { name, scene, stages: output.stages, shaders, bytes: output.bytes, notes: output.notes }
    }
}

// ---------------------------------------------------------------- materials

/// A render method a layer draws with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MethodRef<'a> {
    /// A render method tag: its group's name (`shader_water`) and path.
    Tag { group: &'a str, path: &'a str },
    /// The render method embedded in `decals[decal]` of the `decal_system`
    /// at `system` (the element's `actual shader?` struct).
    Decal { system: &'a str, decal: u16 },
}

/// What a B-8 layer asks the frame for (B-6 implements it over B-5's
/// Halo 3 materials and its texture sources).
pub trait LayerMaterials {
    /// The material drawing `method`'s render-method entry `entry`
    /// (`static_per_vertex` for water, `default` for a decal) on `vertex`,
    /// with the [`EntryName`] its pass answers to. Its textures, uniforms and
    /// sort layer are used as they are; its pass's layout and state are
    /// replaced by the layer's ([`LayerMaterial`]), so it must read only the
    /// attributes the layer's layout carries. `None` when it cannot be made.
    fn method(&mut self, method: &MethodRef<'_>, vertex: Halo3Vertex, entry: &str) -> Option<(Arc<dyn MaterialPasses>, EntryName)>;

    /// A bitmap tag's image 0, sampled with `sampler`.
    fn bitmap(&mut self, path: &str, sampler: SamplerState) -> Option<MaterialTexture>;

    /// A frame texture an explicit shader samples by name (`tex_scene_depth`:
    /// the depth target; `scene_ldr_texture`: [`LayerTargets::scene_copy`]).
    /// `None` until the renderer can bind frame targets to a pass.
    fn frame_texture(&mut self, name: &str) -> Option<MaterialTexture>;
}

/// A material a layer made from the frame's: the inner material's textures,
/// uniforms, per-draw answers and sort, with every pass reading the layer's
/// mesh layout and drawing in the state of the layer entry asked for (each
/// asks the inner material for `inner_entry`); entries not listed have no
/// pass. Interface textures named in `frame_textures` are bound to frame
/// targets instead of the inner material's (water's scene copy and depth).
pub struct LayerMaterial {
    pub inner: Arc<dyn MaterialPasses>,
    /// The layout of the meshes the layer built for this material.
    pub layout: VertexLayoutId,
    /// The layer's entries and the state each draws in.
    pub entries: Vec<(EntryName, PassState)>,
    pub inner_entry: EntryName,
    pub frame_textures: Vec<(String, MaterialTexture)>,
    /// The blend factor of a specular-modulating decal's albedo draw
    /// (`set_blend_factor(real_alpha_to_pixel32(multiplier))`).
    pub blend_constant: Option<[f64; 4]>,
}

impl LayerMaterial {
    /// One entry, drawn in `state`.
    pub fn new(inner: Arc<dyn MaterialPasses>, layout: VertexLayoutId, entry: EntryName, state: PassState, inner_entry: EntryName) -> Self {
        Self { inner, layout, entries: vec![(entry, state)], inner_entry, frame_textures: Vec::new(), blend_constant: None }
    }

    fn state(&self, entry: EntryName) -> Option<&PassState> {
        self.entries.iter().find(|(known, _)| *known == entry).map(|(_, state)| state)
    }

}

impl MaterialPasses for LayerMaterial {
    fn lod_biases(&self) -> Vec<(String, blam_sim::bitmaps::bitmap_images::LodBias)> {
        self.inner.lod_biases()
    }

    fn animated_images(&self, visit: &mut dyn FnMut(MaterialTexture, blam_shade::interface::TextureKind)) {
        self.inner.animated_images(visit);
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let state = self.state(entry)?.clone();
        let pass = self.inner.pass(self.inner_entry, vertex)?;
        Some(PassRef { layout: self.layout, state, ..pass })
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if self.state(entry).is_some() { self.inner.textures(self.inner_entry) } else { Vec::new() }
    }

    fn uniforms(&self, entry: EntryName) -> Vec<u8> {
        if self.state(entry).is_some() { self.inner.uniforms(self.inner_entry) } else { Vec::new() }
    }

    fn merges_instances(&self, entry: EntryName) -> bool {
        self.inner.merges_instances(self.inner_entry) || self.state(entry).is_none()
    }

    fn blend_constant(&self, entry: EntryName) -> Option<[f64; 4]> {
        if entry == crate::effects::decals::DECAL_ALBEDO_ENTRY { self.blend_constant } else { None }
    }

    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        self.state(entry)?;
        self.inner.draw_block(self.inner_entry, draw)
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.inner.stage(id)
    }

    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        if self.state(entry).is_none() {
            return Vec::new();
        }
        let mut textures = self.inner.draw_textures(self.inner_entry, draw);
        if let Some(interface) = draw.pass.interface.as_deref() {
            for (i, binding) in interface.textures.iter().enumerate() {
                let Some((_, frame)) = self.frame_textures.iter().find(|(name, _)| *name == binding.name) else { continue };
                if textures.len() <= i {
                    textures.resize_with(i + 1, || missing_texture(&binding.name));
                }
                textures[i] = frame.clone();
            }
        }
        textures
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        if self.state(entry).is_some() { self.inner.draw_uniforms(self.inner_entry, draw) } else { Vec::new() }
    }

    fn sort_layer(&self) -> SortLayer {
        self.inner.sort_layer()
    }

    fn sort_offset(&self) -> f32 {
        self.inner.sort_offset()
    }
}

/// A material for an explicit shader (patchy fog, decorators): one pass for
/// one entry, its textures, and its whole uniform block written per draw
/// ([`MaterialPasses::draw_block`]) by member name: the values the layer set
/// ([`Self::set_values`]), then the frame's per-view globals from B-6's
/// [`halo3_global`] for the draw's view (`View_Projection` with y turned,
/// `Camera_Position`, `g_exposure`, `v_atmosphere_constant_*`, which also
/// answer the pixel stages' `atmosphere_constant_*`). Decorators' LOD
/// constants follow the draw's view size; `wind_data2.w` is the scene time.
pub struct ExplicitMaterial {
    pub pass: PassRef,
    pub entry: EntryName,
    pub textures: Vec<MaterialTexture>,
    pub layer: SortLayer,
    /// The pass's stages (the translator's text as B-6's level passes take
    /// it: the block is the shader's own, no header), registered by the
    /// executor through [`MaterialPasses::stage`].
    pub stages: Vec<ShaderStage>,
    /// The level's per-view values; `None`: B-6's defaults.
    pub globals: Option<Arc<Halo3LevelState>>,
    /// A decorator set's `start fade`, `end fade`.
    pub lod: Option<(f32, f32)>,
    /// A decorator's wind (`wind_data`, `wind_data2` and the gust texture,
    /// by the camera's BSP; `decorators::halo3_decorators`).
    pub wind: Option<Arc<crate::decorators::decorators_halo4::H4DecoratorWind>>,
    values: Mutex<Vec<(String, Vec<f32>)>>,
}

impl ExplicitMaterial {
    pub fn new(pass: PassRef, entry: EntryName, textures: Vec<MaterialTexture>, layer: SortLayer) -> Self {
        Self { pass, entry, textures, layer, stages: Vec::new(), globals: None, lod: None, wind: None, values: Mutex::new(Vec::new()) }
    }

    /// `shader`'s pass (S-2's [`Halo3Shaders::explicit`]) for meshes of
    /// `layout`, drawn in `state` for `entry`. Textures are set by the
    /// caller, in the interface's order.
    pub fn explicit(
        shaders: &mut Halo3Shaders,
        shader: Halo3Explicit,
        layout: VertexLayoutId,
        state: PassState,
        entry: EntryName,
        layer: SortLayer,
    ) -> Result<Self, String> {
        let translated = shaders.explicit(shader, &[])?;
        let mut stages = Vec::new();
        let mut stage_of = |id, kind: Stage| -> Result<ShaderId, String> {
            let kept = shaders.stage(id).ok_or_else(|| format!("{shader:?}: a stage S-2 did not keep"))?;
            let stage = ShaderStage {
                label: "halo3 explicit",
                source: StageSource::Glsl { source: kept.source.clone(), fragment: kind == Stage::Pixel },
                entry: "main".to_owned(),
            };
            let id = stage.id();
            stages.push(stage);
            Ok(id)
        };
        let vertex = stage_of(translated.vertex, Stage::Vertex)?;
        let fragment = translated.fragment.map(|id| stage_of(id, Stage::Pixel)).transpose()?;
        let pass = PassRef { vertex, fragment, layout, interface: translated.interface, state };
        Ok(Self { stages, ..Self::new(pass, entry, Vec::new(), layer) })
    }

    /// A material drawing `template`'s pass with its textures, stages and
    /// globals (a decorator group of a set).
    pub fn sharing(template: &ExplicitMaterial) -> Self {
        Self {
            stages: template.stages.clone(),
            globals: template.globals.clone(),
            wind: template.wind.clone(),
            ..Self::new(template.pass.clone(), template.entry, template.textures.clone(), template.layer)
        }
    }

    /// The names of the textures the pass binds, in binding order.
    pub fn texture_names(&self) -> Vec<String> {
        self.pass.interface.as_deref().map(|i| i.textures.iter().map(|t| t.name.clone()).collect()).unwrap_or_default()
    }

    /// Set uniform members by name, replacing earlier values of the same
    /// names.
    pub fn set_values(&self, values: &[(&str, &[f32])]) {
        let mut held = self.values.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for (name, value) in values {
            match held.iter_mut().find(|(known, _)| known.as_str() == *name) {
                Some((_, slot)) => (*value).clone_into(slot),
                None => held.push(((*name).to_owned(), value.to_vec())),
            }
        }
    }

    /// The value held for `name`.
    pub fn value(&self, name: &str) -> Option<Vec<f32>> {
        let held = self.values.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        held.iter().find(|(known, _)| known == name).map(|(_, value)| value.clone())
    }

    /// What one draw seen from `view` at scene time `time` writes for the
    /// member `name` (the type doc's order).
    pub fn member(&self, name: &str, view: &View, time: f32, globals: &Halo3ViewGlobals) -> Option<BlockValue> {
        if name == "LOD_constants"
            && let Some((start, end)) = self.lod
        {
            return Some(BlockValue::vec4(crate::decorators::decorators::lod_constants(start, end, crate::decorators::decorators::decorator_distance_scale(view))));
        }
        if let Some(wind) = &self.wind
            && (name == "wind_data" || name == "wind_data2")
        {
            let [data, data2] = wind.constants_at(globals.cluster.map(|c| c.bsp), time);
            return Some(BlockValue::vec4(if name == "wind_data" { data } else { data2 }));
        }
        if let Some(value) = self.value(name) {
            let rows = value.chunks(4).map(|c| std::array::from_fn(|k| c.get(k).copied().unwrap_or(0.0))).collect();
            return Some(BlockValue::Floats(rows));
        }
        if name == "wind_data2" {
            return Some(BlockValue::vec4([0.0, 0.0, 0.0, time]));
        }
        if let Some(n) = name.strip_prefix("atmosphere_constant_") {
            return halo3_global(&format!("v_atmosphere_constant_{n}"), view, globals);
        }
        halo3_global(name, view, globals)
    }
}

impl MaterialPasses for ExplicitMaterial {
    fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        (entry == self.entry).then(|| self.pass.clone())
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if entry == self.entry { self.textures.clone() } else { Vec::new() }
    }

    /// A decorator's gust noise follows the camera's BSP's wind.
    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        let _ = draw;
        let mut textures = self.textures(entry);
        if let Some(wind) = &self.wind {
            let bsp = self.globals.as_ref().and_then(|state| state.view().cluster).map(|c| c.bsp);
            if let (Some(at), Some(gust)) = (self.texture_names().iter().position(|name| name.contains("wind_texture")), wind.texture_at(bsp))
                && let Some(slot) = textures.get_mut(at)
            {
                *slot = gust;
            }
        }
        textures
    }

    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        if entry != self.entry {
            return None;
        }
        let interface = draw.pass.interface.as_deref()?;
        let globals = self.globals.as_ref().map(|state| state.view()).unwrap_or_default();
        let time = draw.scene.constants.view.time;
        Some(write_block(interface, |name| self.member(name, draw.view, time, &globals)))
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.stages.iter().find(|stage| stage.id() == id).cloned()
    }

    fn sort_layer(&self) -> SortLayer {
        self.layer
    }
}

/// Little-endian `f32`s.
pub fn push_f32s(bytes: &mut Vec<u8>, values: &[f32]) {
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
}

/// An explicit shader's sampler by its source name. The translator names a
/// global sampler `GlobalTexture_<name>`, and a local one (a
/// `LOCAL_SAMPLER_2D*` struct, whose pair collapses to its texture) by its
/// texture, `LocalTexture_<name>` (`global_localsampler.fx`'s DX11
/// `DECLARE_LOCAL_SAMPLER*`). Patchy fog's `tex_noise` and
/// `tex_scene_depth` are local: matched with the global prefix alone, both
/// bound white, and a white depth (1, the near plane in the reversed
/// buffer) put every sheet behind the scene, so the fog drew nothing.
pub fn explicit_sampler_name(name: &str) -> &str {
    name.strip_prefix("GlobalTexture_").or_else(|| name.strip_prefix("LocalTexture_")).unwrap_or(name)
}

/// A texture the frame could not give: a key no source loads, so the cache
/// binds white and counts it missing.
pub fn missing_texture(name: &str) -> MaterialTexture {
    struct Missing;
    impl crate::cache::texture_cache::TextureSource for Missing {
        fn load(&self) -> Result<crate::cache::texture_cache::OwnedTexture, String> {
            Err("a frame texture the renderer cannot bind yet".to_owned())
        }
    }
    MaterialTexture { key: TextureKey::new(&format!("<frame:{name}>"), 0), sampler: SamplerState::point_clamp(), source: Arc::new(Missing) }
}

#[cfg(test)]
mod tests_halo3 {
    use super::*;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_sim::render::render_view::mat_vec;
    use crate::render::render_visibility::VisibleSet;
    use crate::render::render_stages::TargetFormats;
    use crate::render::render::plan_frame;
    use crate::render::render_stages::FrameDesc;
    use crate::render::render_plain::PlainMaterial;
    use blam_shade::interface::{UniformBlock, UniformMember, ValueType, WgpuInterface};
    use blam_tags::math::RealPoint3d;

    fn view() -> View {
        FlyingCamera { position: RealPoint3d { x: 1.0, y: 2.0, z: 3.0 }, yaw: 0.3, pitch: -0.2, fov_y: 1.1, speed: 1.0 }.view([640, 360])
    }

    fn targets() -> LayerTargets {
        LayerTargets { albedo: vec![TargetRef::Frame(0), TargetRef::Frame(1)], lit: vec![TargetRef::Hdr], depth: TargetRef::Depth, scene_copy: TargetRef::Frame(2) }
    }

    /// A one-triangle mesh in the plain layout at `x`, its part `kind`.
    fn triangle(x: f32, kind: PartKind, sort: Option<[f32; 3]>, material: u32) -> MeshEntry {
        let mut bytes = Vec::new();
        for p in [[x, 0.0, 0.0], [x, 1.0, 0.0], [x, 0.0, 1.0]] {
            push_f32s(&mut bytes, &[p[0], p[1], p[2], 0.0, 0.0, 1.0, 0.0, 0.0]);
        }
        MeshEntry {
            desc: MeshDesc {
                layout: VertexLayout::plain(),
                vertices: Arc::from(bytes),
                indices: Arc::from(vec![0u32, 1, 2]),
                parts: vec![MeshPart { index_start: 0, index_count: 3, material: MaterialId(material), kind, sort: sort.map(|position| SortPoint { position, farther: 0.0, plane: None }) }],
                streams: Vec::new(),
                bounds: Aabb { min: [x, 0.0, 0.0], max: [x, 1.0, 1.0] },
            },
        }
    }

    fn placed(mesh: u32, tags: DrawableTags) -> Instance {
        Instance {
            mesh: MeshId(mesh),
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags,
            pick: PickId(mesh),
        }
    }

    /// The transparents stage takes transparent structure, instance and
    /// object parts (not opaque ones, not decals), far to near by their
    /// sorting positions where they have one: the structure part whose
    /// sort point is far draws first though its geometry is near.
    #[test]
    fn transparents_sort_structure_parts_by_their_sorting_position() {
        // The plain material answers every entry; the stage's entry is the
        // transparent one.
        let material = MaterialEntry { passes: Arc::new(PlainMaterial::new([1.0, 1.0, 1.0, 0.5])) };
        let mut scene = Scene { materials: vec![material], ..Scene::default() };
        // Looking down +x from the origin.
        let v = FlyingCamera { fov_y: 1.2, speed: 1.0, ..FlyingCamera::default() }.view([100, 100]);
        scene.meshes.push(triangle(5.0, PartKind::Transparent, Some([50.0, 0.0, 0.0]), 0)); // 0: near, sorts far
        scene.meshes.push(triangle(20.0, PartKind::Transparent, None, 0)); // 1: by its centre, 20
        scene.meshes.push(triangle(10.0, PartKind::Opaque, None, 0)); // 2: opaque
        scene.meshes.push(triangle(30.0, PartKind::Transparent, None, 0)); // 3: a decal
        scene.instances = vec![
            placed(0, DrawableTags::STRUCTURE),
            placed(1, DrawableTags::INSTANCE),
            placed(2, DrawableTags::STRUCTURE),
            placed(3, DrawableTags::DECAL),
        ];
        let vis = VisibleSet { instances: (0..4).map(|i| (i, 1.0)).collect(), objects: Vec::new() };
        let mut stage = transparents_stage(&targets(), crate::render::render_plain::MATERIAL).stage;
        stage.targets = TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() };
        let frame = FrameDesc { stages: vec![stage], ..FrameDesc::default() };
        let plan = plan_frame(&frame, &scene, &vis, &v, &TargetFormats::scene(&frame));
        let order: Vec<u32> = plan.stages[0].batches.iter().map(|b| b.mesh.0).collect();
        // Instance 1 (an instance, no record) sorts from its origin, which is
        // the identity's: 0, nearest; the structure part's record at 50 is
        // farthest.
        assert_eq!(order, vec![0, 1], "opaque parts and decals are not in the stage");
        let count = structure_transparents(&scene);
        assert_eq!(count, TransparentCount { parts: 2, with_sort_point: 1 });
        // Without its record the structure part sorts from its mesh centre
        // (5): the record is what put it first.
        scene.meshes[0].desc.parts[0].sort = None;
        scene.instances[1].transform = blam_tags::math::matrix_math::translation([20.0, 0.0, 0.0]);
        let plan = plan_frame(&frame, &scene, &vis, &v, &TargetFormats::scene(&frame));
        let order: Vec<u32> = plan.stages[0].batches.iter().map(|b| b.mesh.0).collect();
        assert_eq!(order, vec![1, 0]);
    }

    fn block(members: &[(&str, ValueType, u32, u32, u32)]) -> WgpuInterface {
        let members: Vec<UniformMember> = members
            .iter()
            .map(|&(name, ty, offset, stride, count)| UniformMember { name: name.to_owned(), ty, offset, stride, count })
            .collect();
        let size = members.iter().map(|m| m.offset + m.stride.max(16) * m.count.max(1)).max().unwrap_or(0);
        WgpuInterface {
            block: Some(UniformBlock { size, members }),
            textures: Vec::new(),
            samplers: Vec::new(),
            buffers: Vec::new(),
            attributes: Vec::new(),
            varyings: Vec::new(),
        }
    }

    fn f32_at(block: &[u8], at: usize) -> f32 {
        f32::from_le_bytes(block[at..at + 4].try_into().unwrap())
    }

    /// An explicit material's per-draw block: the layer's own values win,
    /// then the decorators' LOD at the draw's view size, the scene time in
    /// `wind_data2`, the pixel stage's `atmosphere_constant_*` answered by
    /// the view's vertex constants, and B-6's globals for the draw's view
    /// (`View_Projection` changes with the view; a value the layer set does
    /// not).
    #[test]
    fn an_explicit_block_is_written_per_draw_from_the_draws_view() {
        let interface = block(&[
            ("View_Projection", ValueType::Mat4, 0, 64, 1),
            ("instance_compression_offset", ValueType::Vec3, 64, 16, 1),
            ("LOD_constants", ValueType::Vec4, 80, 16, 1),
            ("wind_data2", ValueType::Vec4, 96, 16, 1),
            ("atmosphere_constant_1", ValueType::Vec4, 112, 16, 1),
        ]);
        let pass = PassRef {
            vertex: ShaderId(1),
            fragment: None,
            layout: VertexLayoutId(0),
            interface: Some(Arc::new(interface)),
            state: PassState::default(),
        };
        let mut material = ExplicitMaterial::new(pass.clone(), EntryName("explicit"), Vec::new(), SortLayer::NORMAL);
        material.lod = Some((12.0, 14.0));
        material.set_values(&[("instance_compression_offset", &[1.0, 2.0, 3.0])]);
        let mut scene = Scene::default();
        scene.constants.view.time = 7.5;
        let draw = |view: &View| {
            let context = DrawContext { stage: "test", view, scene: &scene, instance: 0, instances: &[0], mesh: MeshId(0), part: 0, pass: &pass };
            material.draw_block(EntryName("explicit"), &context).expect("a block")
        };
        let small = view();
        let large = FlyingCamera { position: RealPoint3d { x: 9.0, y: 2.0, z: 3.0 }, yaw: 0.3, pitch: -0.2, fov_y: 1.1, speed: 1.0 }.view([1920, 1080]);
        let (a, b) = (draw(&small), draw(&large));
        assert_eq!([f32_at(&a, 64), f32_at(&a, 68), f32_at(&a, 72)], [1.0, 2.0, 3.0], "the layer's value");
        assert_eq!(&a[64..76], &b[64..76], "whatever the view");
        assert_ne!(&a[0..64], &b[0..64], "View_Projection follows the draw's view");
        let expected = crate::render::views::render_player_view::halo3_view_projection(&small);
        assert_eq!(f32_at(&a, 4), expected[0][1], "B-6's matrix, y turned");
        assert_eq!(f32_at(&a, 108), 7.5, "the scene time");
        let Some(BlockValue::Floats(fog)) = halo3_global("v_atmosphere_constant_1", &small, &Halo3ViewGlobals::default()) else {
            panic!("B-6 answers the vertex atmosphere constants")
        };
        assert_eq!([f32_at(&a, 112), f32_at(&a, 116), f32_at(&a, 120), f32_at(&a, 124)], fog[0], "the pixel stage's name, the view's value");
        // LOD at each draw's view: MCC's scale (the throttle over the
        // camera's fov scale, × the resolution: `decorator_distance_scale`)
        // of 640x360 against 1920x1080, which differ.
        let lod = |view: &View| crate::decorators::decorators::lod_constants(12.0, 14.0, crate::decorators::decorators::decorator_distance_scale(view));
        assert!((f32_at(&a, 80) - lod(&small)[0]).abs() < 1e-5 && (f32_at(&b, 80) - lod(&large)[0]).abs() < 1e-5);
        assert_ne!(f32_at(&a, 80), f32_at(&b, 80), "control: the views' scales differ");
        assert!(material.draw_block(EntryName("other"), &DrawContext { stage: "test", view: &small, scene: &scene, instance: 0, instances: &[0], mesh: MeshId(0), part: 0, pass: &pass }).is_none());
    }

    #[test]
    fn the_inverse_z_transform_recovers_view_distance_from_depth() {
        let v = view();
        let t = inverse_z_transform(&v);
        for distance in [0.5f32, 3.0, 40.0, 900.0] {
            let p: [f32; 3] = std::array::from_fn(|k| v.position[k] + v.forward[k] * distance);
            let clip = mat_vec(&v.view_projection(), [p[0], p[1], p[2], 1.0]);
            let depth = clip[2] / clip[3];
            let tx = t[0] * depth + t[2];
            let ty = t[1] * depth + t[3];
            let got = tx / -ty;
            assert!((got - distance).abs() < distance * 1e-4, "{distance}: {got}");
        }
        // A transform with z and w swapped would not: the check can fail.
        let wrong = [t[2], t[3], t[0], t[1]];
        let clip = v.clip(std::array::from_fn(|k| v.position[k] + v.forward[k] * 40.0));
        let d = clip[2] / clip[3];
        assert!((((wrong[0] * d + wrong[2]) / -(wrong[1] * d + wrong[3])) - 40.0).abs() > 1.0);
    }

    /// The quad's corners un-project to view depth 1 at the NDC corners, and
    /// its sort point is the sort distance ahead.
    #[test]
    fn the_patchy_fog_quad_covers_the_screen_at_depth_one() {
        let v = view();
        let quad = patchy_fog_quad(&v, 40.0);
        let corners = [[-1.0f32, 1.0], [-1.0, -1.0], [1.0, -1.0], [1.0, 1.0]];
        for (i, corner) in corners.iter().enumerate() {
            let at = i * PATCHY_FOG_STRIDE as usize;
            let read = |k: usize| f32::from_le_bytes(quad.vertices[at + 4 * k..at + 4 * k + 4].try_into().unwrap());
            let world = [read(0), read(1), read(2)];
            let clip = v.clip(world);
            assert!((clip[0] / clip[3] - corner[0]).abs() < 1e-4 && (clip[1] / clip[3] - corner[1]).abs() < 1e-4, "corner {i}");
            assert!((v.depth_of(world) - 1.0).abs() < 1e-4);
            assert_eq!([read(4), read(5)], *corner, "texcoord is the corner");
        }
        let sort = quad.parts[0].sort.unwrap().position;
        assert!((v.depth_of(sort) - 40.0).abs() < 1e-3);
        assert_eq!(quad.parts[0].kind, PartKind::Transparent);
    }

    /// Local and global samplers both answer by their source name; other
    /// names pass through (the control: a name with neither prefix).
    #[test]
    fn explicit_samplers_answer_by_their_source_name() {
        assert_eq!(explicit_sampler_name("LocalTexture_tex_scene_depth"), "tex_scene_depth");
        assert_eq!(explicit_sampler_name("LocalTexture_tex_noise"), "tex_noise");
        assert_eq!(explicit_sampler_name("GlobalTexture_depth_buffer"), "depth_buffer");
        assert_eq!(explicit_sampler_name("tex_noise_LocalTexture_"), "tex_noise_LocalTexture_");
    }

    /// The kit's `patchy_fog` (translated) over a green box 5 units ahead
    /// in the top of the view and a blue wall 200 off: with the sheets 10
    /// units apart every sheet is behind the box and in front of the wall,
    /// so the depth fade leaves the box clear and the wall fogged red (the
    /// noise is bound white). The must-fail control, the engine's D3D
    /// `window_pixel_bounds` (`w` −0.5): the fog reads the depth of the
    /// mirrored row, so the box, whose mirror is wall, is fogged, and the
    /// wall rows mirroring the box are left clear: the hard-edged sheets
    /// seen on guardian.
    #[test]
    fn patchy_fog_fades_into_the_depth_of_its_own_pixel() {
        use super::gpu_test::{ahead, boxed, clear_stage, draw, encode_stage, gpu, placed, setup};
        use blam_sim::tag_files::test_kits::kit_root;
        use blam_sim::tag_files::test_kits::kit_source_at;
        use crate::render::render_plain as plain;
        use crate::render::render_plain::PlainMaterial;
        use blam_tags::game::GameId;
        let Some(root) = kit_root(GameId::Halo3) else { return };
        let Some(gpu) = gpu() else { return };
        let source = kit_source_at(&root, GameId::Halo3);
        let (out, mut caches) = setup(&gpu);
        let targets = LayerTargets { albedo: vec![TargetRef::Frame(0)], lit: vec![TargetRef::Hdr], depth: TargetRef::Depth, scene_copy: TargetRef::Frame(0) };
        let view = ahead();
        let mut run = |fog: Option<[f32; 4]>| {
            let mut shaders = Halo3Shaders::new(&crate::host::test_host(), &source);
            let mut scene = Scene {
                materials: vec![
                    MaterialEntry { passes: Arc::new(PlainMaterial::new([0.0, 1.0, 0.0, 1.0])) },
                    MaterialEntry { passes: Arc::new(PlainMaterial::new([0.0, 0.0, 1.0, 1.0])) },
                ],
                meshes: vec![boxed(MaterialId(0), 1.0), boxed(MaterialId(1), 100.0)],
                ..Scene::default()
            };
            scene.instances.push(placed(0, [6.0, 0.0, 2.0], DrawableTags::STRUCTURE));
            scene.instances.push(placed(1, [300.0, 0.0, 0.0], DrawableTags::STRUCTURE));
            if let Some(bounds) = fog {
                let state = PassState { cull: CullKey::NONE, ..PassState::blended(multiply_add_blend()) };
                let mut material = ExplicitMaterial::explicit(&mut shaders, Halo3Explicit::PatchyFog, patchy_fog_layout().id(), state, TRANSPARENT_ENTRY, SortLayer::NORMAL)
                    .expect("patchy_fog translates");
                material.textures = material
                    .texture_names()
                    .iter()
                    .map(|name| match explicit_sampler_name(name) {
                        "tex_scene_depth" => MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()),
                        other => missing_texture(other),
                    })
                    .collect();
                let globals = PatchyFogGlobals {
                    fog_bitmap: Some("white".into()),
                    texture_repeat_rate: 1.0,
                    distance_between_sheets: 10.0,
                    depth_fade_factor: 0.25,
                    transparent_sort_distance: 30.0,
                    sort_layer: SortLayer::NORMAL,
                };
                let weighted = PatchyFogWeighted { density: 1.0, full_intensity_height: 1000.0, half_intensity_height: 1000.0, ..PatchyFogWeighted::default() };
                let mut fog_state = PatchyFogState::default();
                fog_state.advance(&view, [0.0; 3], globals.distance_between_sheets, 0.0);
                assert!(fog_state.distance_to_first_sheet > 9.0, "every sheet behind the box's face at 5");
                let mut constants = patchy_fog_constants(&view, &globals, &weighted, &fog_state);
                constants.retain(|(name, _)| name != "window_pixel_bounds");
                constants.push(("window_pixel_bounds".into(), bounds.to_vec()));
                // Red in-scatter, extinction saturating where the sheets count.
                for (name, value) in [
                    ("atmosphere_constant_0", [0.0, 0.0, 1.0, 0.0]),
                    ("atmosphere_constant_1", [1.0, 0.0, 0.0, 0.0]),
                    ("atmosphere_constant_2", [0.0, 0.0, 0.0, 1.0]),
                    ("atmosphere_constant_3", [10.0, 10.0, 10.0, 0.0]),
                    ("atmosphere_constant_5", [1.0, 1.0, 1.0, 0.0]),
                    ("atmosphere_constant_extra", [0.0; 4]),
                    ("g_exposure", [1.0; 4]),
                ] {
                    constants.push((name.into(), value.to_vec()));
                }
                let borrowed: Vec<(&str, &[f32])> = constants.iter().map(|(n, v)| (n.as_str(), v.as_slice())).collect();
                material.set_values(&borrowed);
                scene.materials.push(MaterialEntry { passes: Arc::new(material) });
                let mut quad = patchy_fog_quad(&view, 30.0);
                quad.parts[0].material = MaterialId(2);
                scene.meshes.push(MeshEntry { desc: quad });
                scene.instances.push(placed(2, [0.0; 3], PATCHY_FOG.union(DrawableTags::SKY)));
            }
            let lit = StageDesc {
                name: "opaque world",
                kind: StageKind::Draw,
                targets: targets.set(&targets.lit),
                select: Select { tags: DrawableTags::STRUCTURE, pass: PassFilter::All },
                entry: plain::MATERIAL,
                ..StageDesc::default()
            };
            let stages = vec![clear_stage(vec![TargetRef::Hdr]), lit, transparents_stage(&targets, TRANSPARENT_ENTRY).stage, encode_stage()];
            let desc = FrameDesc { stages, ..FrameDesc::default() };
            let (picture, stats) = draw(&gpu, &mut caches, &scene, &desc, &out);
            assert!(stats.errors.is_empty(), "{:?}", stats.errors);
            picture
        };
        let clear = run(None);
        let [w, h] = super::gpu_test::SIZE.map(|n| n as usize);
        let at = |p: &[u8], i: usize| [p[i * 4], p[i * 4 + 1], p[i * 4 + 2]];
        let green = |c: [u8; 3]| c[1] > 150 && c[0] < 100 && c[2] < 100;
        let box_pixels: Vec<usize> = (0..w * h).filter(|&i| green(at(&clear, i))).collect();
        let mirrored: Vec<usize> =
            box_pixels.iter().map(|&i| (h - 1 - i / w) * w + i % w).filter(|&m| !green(at(&clear, m))).collect();
        assert!(box_pixels.len() > 500 && mirrored.len() * 10 >= box_pixels.len() * 9, "the box sits in one half: {} {}", box_pixels.len(), mirrored.len());
        let red = |p: &[u8], set: &[usize]| set.iter().filter(|&&i| at(p, i)[0] > 150).count();
        let ours = run(Some(PATCHY_FOG_WINDOW_BOUNDS));
        let engine = run(Some([0.5, 0.5, 0.5, -0.5]));
        let (ours_box, ours_wall) = (red(&ours, &box_pixels), red(&ours, &mirrored));
        let (engine_box, engine_wall) = (red(&engine, &box_pixels), red(&engine, &mirrored));
        println!(
            "box {} px, its mirror {} px; red over the box / mirror: ours {ours_box} / {ours_wall}, D3D bounds {engine_box} / {engine_wall}",
            box_pixels.len(),
            mirrored.len()
        );
        assert!(ours_box * 100 <= box_pixels.len(), "the box in front of every sheet stays clear");
        assert!(ours_wall * 10 >= mirrored.len() * 9, "the wall behind the sheets is fogged");
        assert!(engine_box * 10 >= box_pixels.len() * 9 && engine_wall * 100 <= mirrored.len(), "the control reads the mirrored row's depth");
    }

    #[test]
    fn patchy_fog_weights_only_flagged_settings_and_its_constants_follow_d5() {
        let setting = |patchy, density, full, half| PatchyFogSetting {
            enabled: true,
            patchy,
            sea_level: 10.0,
            sheet_density: density,
            full_intensity_height: full,
            half_intensity_height: half,
            wind_direction: [1.0, 0.0, 0.0],
        };
        let settings = [setting(true, 2.0, 5.0, 15.0), setting(false, 100.0, 50.0, 50.0), PatchyFogSetting { enabled: false, ..setting(true, 7.0, 0.0, 0.0) }];
        let weighted = PatchyFogWeighted::accumulate(&settings, &[0.5, 0.5, 1.0]);
        assert_eq!(weighted.density, 1.0, "the unflagged and the disabled settings add no density");
        assert_eq!(weighted.reference_datum_plane, 10.0, "sea level from every enabled setting");
        let globals = PatchyFogGlobals {
            fog_bitmap: Some("fog".into()),
            texture_repeat_rate: std::f32::consts::TAU,
            distance_between_sheets: 4.0,
            depth_fade_factor: 0.25,
            transparent_sort_distance: 30.0,
            sort_layer: SortLayer::NORMAL,
        };
        assert!(weighted.draws(&globals));
        assert!(!PatchyFogWeighted { density: 0.0005, ..weighted }.draws(&globals), "the callback's 0.001 threshold");
        let v = view();
        let mut state = PatchyFogState::default();
        state.advance(&v, [0.0; 3], 4.0, 0.0);
        let constants = patchy_fog_constants(&v, &globals, &weighted, &state);
        let get = |name: &str| constants.iter().find(|(n, _)| n == name).map(|(_, v)| v.clone()).unwrap();
        let attenuation = get("attenuation_data");
        assert_eq!(attenuation[0], 2.5 + 10.0, "full height + the datum plane");
        assert!((attenuation[1] - std::f32::consts::LN_2 / 5.0).abs() < 1e-6);
        assert_eq!(get("sheet_depths1")[0], state.distance_to_first_sheet + 16.0);
        // Sheet attribute 0's hash offset is (0, 0); attribute 1's is
        // (77 % 10, 77 / 10) / 10.
        let first = get("tex_coord_transform0");
        let second = get("tex_coord_transform1");
        assert_eq!(state.starting_sheet, 1, "the first sheet was stepped past the near plane");
        assert!((first[0] - 0.7).abs() < 1e-6 && (first[1] - 0.7).abs() < 1e-6, "{first:?}");
        assert!((second[0] - (154 % 100 % 10) as f32 / 10.0).abs() < 1e-6, "{second:?}");
        // The wind moves the noise: after a second of wind across the view
        // the sheets' lateral offsets change.
        let before = state.lateral;
        let right = normalize(cross(v.forward, [0.0, 0.0, 1.0]));
        state.advance(&v, right, 4.0, 1.0);
        assert_ne!(before, state.lateral);
    }

    /// The user's report (the fog "moves wildly when the camera moves"
    /// while it only turns): the noise a sheet shows at a fixed world point
    /// stays put when the camera turns in place. Per sheet, the world
    /// point's noise coordinate after a turn (yaw, pitch, both) is compared
    /// with before; the slip is that change over the change a fog riding on
    /// the screen makes (the shader's `tex_coord_transform` and
    /// `texcoord_basis` at the quad texcoord = the point's NDC). The game
    /// scrolls the whole turn by `half fov` per screen half-width where the
    /// point moves `tan(turn) / tan(half fov)` half-widths: a slip of about
    /// `1 − hf / tan hf` (0.13 at the game's 70°), not 0. The control: a
    /// frame that does not see the turn (the state's last view the new one,
    /// as every frame was before the preview took the turn) rides on the
    /// screen: its slip is 1, and the turn moves the point on the screen.
    #[test]
    fn turning_in_place_keeps_the_patchy_fog_on_the_world() {
        let globals = PatchyFogGlobals {
            fog_bitmap: Some("fog".into()),
            texture_repeat_rate: 3.0,
            distance_between_sheets: 20.0,
            depth_fade_factor: 0.1,
            transparent_sort_distance: 30.0,
            sort_layer: SortLayer::NORMAL,
        };
        let weighted = PatchyFogWeighted { reference_datum_plane: 0.0, density: 1.0, full_intensity_height: 0.0, half_intensity_height: 10.0, wind_direction: [0.0; 3] };
        let camera = |yaw: f32, pitch: f32| FlyingCamera { position: RealPoint3d { x: -8.8, y: 18.2, z: 8.4 }, yaw, pitch, fov_y: 1.0, speed: 1.0 }.view([1476, 946]);
        let uv = |c: &[(String, Vec<f32>)], i: usize, ndc: [f32; 2]| -> [f32; 2] {
            let get = |name: &str| c.iter().find(|(n, _)| n == name).map(|(_, v)| v.clone()).unwrap();
            let (t, b) = (get(&format!("tex_coord_transform{i}")), get("texcoord_basis"));
            [t[0] + ndc[0] * t[2] * b[0] + ndc[1] * t[3] * b[2], t[1] + ndc[0] * t[2] * b[1] + ndc[1] * t[3] * b[3]]
        };
        let ndc = |view: &View, p: [f32; 3]| {
            let c = view.clip(p);
            [c[0] / c[3], c[1] / c[3]]
        };
        let (a, b) = ((0.4f32, -0.1f32), [(0.55f32, -0.1f32), (0.4, 0.05), (0.52, 0.02)]);
        for (yaw, pitch) in b {
            let (va, vb) = (camera(a.0, a.1), camera(yaw, pitch));
            // The world point at the turned view's centre, 60 units out.
            let point: [f32; 3] = std::array::from_fn(|k| vb.position[k] + 60.0 * vb.forward[k]);
            let mut state = PatchyFogState::default();
            state.advance(&va, [0.0; 3], 20.0, 0.0);
            state.advance(&va, [0.0; 3], 20.0, 0.0);
            let before = patchy_fog_constants(&va, &globals, &weighted, &state);
            let mut unseen = state.clone();
            state.advance(&vb, [0.0; 3], 20.0, 0.0);
            let after = patchy_fog_constants(&vb, &globals, &weighted, &state);
            // The control: the turned view's frame with the turn unseen.
            unseen.last = Some((vb.position, vb.forward, cross(normalize(cross(vb.forward, [0.0, 0.0, 1.0])), vb.forward)));
            unseen.advance(&vb, [0.0; 3], 20.0, 0.0);
            let locked = patchy_fog_constants(&vb, &globals, &weighted, &unseen);
            let distance = |p: [f32; 2], q: [f32; 2]| ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt();
            for i in 0..8 {
                let was = uv(&before, i, ndc(&va, point));
                let riding = distance(uv(&locked, i, ndc(&vb, point)), was);
                let slip = distance(uv(&after, i, ndc(&vb, point)), was) / riding;
                println!("turn to ({yaw}, {pitch}) sheet {i}: slip {slip:.3} of the screen-locked change {riding:.4}");
                assert!(riding > 1e-3, "the control: the turn moves the point on the screen");
                assert!(slip < 0.25, "sheet {i}: the noise at the world point slipped {slip:.3} of a screen-locked fog's change");
            }
        }
    }
}

/// What B-8's GPU gates share: a windowless device, the scene targets, a
/// frame run to completion in a validation error scope, plain-layout boxes,
/// and a two-output plain material (a decal's second draw writes target 1).
#[cfg(any(test, feature = "test-support"))]
pub mod gpu_test {
    use std::sync::Arc;

    use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
    use crate::rasterizer::rasterizer_shader_definitions::StageSource;
    use crate::cache::cache_budget::Budget;
    use crate::cache::ResourceCaches;
    use {blam_sim::camera::flying_camera::FlyingCamera, blam_sim::render::render_view::View};
    use crate::rasterizer::rasterizer::Gpu;
    use crate::rasterizer::rasterizer_render_targets::SceneTargets;
    use crate::rasterizer::rasterizer_states::ShaderId;
    use crate::rasterizer::rasterizer_readback::read_back_rgba8;
    use crate::rasterizer::rasterizer_errors::with_error_scope;
    use blam_tags::math::real_math::Aabb;
    use blam_tags::math::matrix_math::translation;
    use crate::render::render_visibility::cull;
    use crate::render_methods::render_method_submit::MaterialTexture;
    use crate::render::render_instance::DrawableTags;
    use crate::render_methods::render_method_submit::EntryName;
    use blam_sim::visibility::visibility_collection::FadeRange;
    use crate::render::render_instance::Instance;
    use crate::render::render_instance::InstanceLighting;
    use crate::render_methods::render_method_submit::MaterialId;
    use crate::render_methods::render_method_submit::MaterialPasses;
    use crate::render::render_mesh::MeshDesc;
    use crate::render::render_mesh::MeshEntry;
    use crate::render::render_mesh::MeshId;
    use crate::render::render_mesh::MeshPart;
    use crate::render::render_mesh::PartKind;
    use crate::render_methods::render_method_submit::PassRef;
    use crate::render::render_instance::PickId;
    use crate::render::render_scene::Scene;
    use crate::render_methods::render_method_submit::VertexKind;
    use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
    use crate::render::render_stages::ClearValues;
    use crate::render::render_stages::FrameDesc;
    use crate::render::render_stages::StageDesc;
    use crate::render::render_stages::TargetRef;
    use crate::render::render_stages::TargetSet;
    use crate::render::render::FrameStats;
    use crate::render::render::run_frame;
    use crate::render::render_plain as plain;
    use crate::render::render_plain::PLAIN_WGSL;
    use crate::render::render_plain::PlainColour;
    use crate::render::render_plain::PlainMaterial;
    use crate::render::render_plain::plain_frame;

    pub const SIZE: [u32; 2] = [256, 144];

    pub fn gpu() -> Option<Gpu> {
        match Gpu::windowless() {
            Ok(gpu) => Some(gpu),
            Err(error) => {
                println!("SKIPPED: no windowless adapter ({error})");
                None
            }
        }
    }

    pub fn setup(gpu: &Gpu) -> (SceneTargets, ResourceCaches) {
        (SceneTargets::new(gpu, SIZE), ResourceCaches::new(gpu, Budget::UNLIMITED))
    }

    /// Looking down +x from the origin.
    pub fn ahead() -> View {
        FlyingCamera { fov_y: 1.2, speed: 1.0, ..FlyingCamera::default() }.view(SIZE)
    }

    /// Run `frame` until every pipeline is built; the LDR picture and the
    /// frame's stats. A frame wgpu refuses fails the test.
    pub fn draw(gpu: &Gpu, caches: &mut ResourceCaches, scene: &Scene, frame: &FrameDesc, out: &SceneTargets) -> (Vec<u8>, FrameStats) {
        let view = ahead();
        let vis = cull(scene, &view, None);
        for _ in 0..100 {
            let stats = with_error_scope(gpu, || {
                let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                let stats = run_frame(gpu, frame, scene, &vis, caches, &view, &mut enc, out);
                gpu.queue.submit([enc.finish()]);
                stats
            })
            .unwrap_or_else(|error| panic!("wgpu refused the frame: {error}"));
            if stats.draws_waiting == 0 {
                gpu.wait_idle();
                assert_eq!(stats.pipelines_failed, 0, "{:?}", stats.errors);
                return (read_back_rgba8(gpu, &out.ldr), stats);
            }
            caches.pipelines.wait_idle();
        }
        panic!("pipelines never finished");
    }

    /// The plain frame's last stage: HDR to LDR, sRGB-encoded.
    pub fn encode_stage() -> StageDesc {
        plain_frame(PlainColour::Material, false).stages.pop().expect("the encode")
    }

    /// Clear `color` to black and the depth and stencil.
    pub fn clear_stage(color: Vec<TargetRef>) -> StageDesc {
        StageDesc {
            name: "clear",
            targets: TargetSet { color, depth: Some(TargetRef::Depth), inputs: Vec::new() },
            clear: Some(ClearValues { color: Some([0.0, 0.0, 0.0, 1.0]), depth: Some(0.0), stencil: Some(0) }),
            ..StageDesc::default()
        }
    }

    /// A box of half-side `size`, in the plain layout
    /// (zero normals: the plain shading is 1), texcoords from its corners.
    pub fn boxed(material: MaterialId, size: f32) -> MeshEntry {
        let mut bytes = Vec::new();
        let mut points = Vec::new();
        for i in 0..8u32 {
            let p = [if i & 1 == 0 { -size } else { size }, if i & 2 == 0 { -size } else { size }, if i & 4 == 0 { -size } else { size }];
            points.push(p);
            super::push_f32s(&mut bytes, &[p[0], p[1], p[2], 0.0, 0.0, 0.0, f32::from(u8::from(i & 2 != 0)), f32::from(u8::from(i & 4 != 0))]);
        }
        let faces: [[u32; 4]; 6] = [[0, 2, 6, 4], [1, 5, 7, 3], [0, 4, 5, 1], [2, 3, 7, 6], [0, 1, 3, 2], [4, 6, 7, 5]];
        // Both windings, so a culling state keeps one face of each pair.
        let indices: Vec<u32> = faces.iter().flat_map(|f| [f[0], f[1], f[2], f[0], f[2], f[3], f[2], f[1], f[0], f[3], f[2], f[0]]).collect();
        MeshEntry {
            desc: MeshDesc {
                layout: VertexLayout::plain(),
                vertices: Arc::from(bytes),
                indices: Arc::from(indices),
                parts: vec![MeshPart { index_start: 0, index_count: 72, material, kind: PartKind::Opaque, sort: None }],
                streams: Vec::new(),
                bounds: Aabb::from_points(points),
            },
        }
    }

    pub fn placed(mesh: u32, at: [f32; 3], tags: DrawableTags) -> Instance {
        Instance {
            mesh: MeshId(mesh),
            transform: translation(at),
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags,
            pick: PickId(mesh + 1),
        }
    }

    /// Pixels where channel `c` exceeds 150 and the other two stay under 100.
    pub fn dominant(picture: &[u8], c: usize) -> usize {
        picture.chunks(4).filter(|p| p[c] > 150 && (0..3).filter(|&k| k != c).all(|k| p[k] < 100)).count()
    }

    /// Pixels of `picture` at the indices `at` that are near white.
    pub fn white_at(picture: &[u8], at: &[usize]) -> usize {
        at.iter().filter(|&&i| picture[i * 4..i * 4 + 3].iter().all(|&c| c > 200)).count()
    }

    /// The plain shaders with a fragment entry writing the colour to two
    /// targets, both at the material's colour.
    const TWO_TARGETS: &str = "
@fragment
fn fs_two(i: VsOut) -> TwoOut {
    var out: TwoOut;
    out.a = vec4<f32>(draw.color.rgb * draw.eye.w, draw.color.a);
    out.b = out.a;
    return out;
}

struct TwoOut {
    @location(0) a: vec4<f32>,
    @location(1) b: vec4<f32>,
};
";

    fn two_stage(entry: &str) -> ShaderStage {
        ShaderStage { label: "b8 two targets", source: StageSource::Wgsl(Arc::from(format!("{PLAIN_WGSL}{TWO_TARGETS}"))), entry: entry.to_owned() }
    }

    /// A plain colour drawn into targets 0 and 1, for entry `answers`
    /// (registered through [`MaterialPasses::stage`]).
    pub struct TwoTargets {
        pub color: [f32; 4],
        pub answers: EntryName,
    }

    impl MaterialPasses for TwoTargets {
        fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
            (entry == self.answers).then(|| PassRef {
                vertex: two_stage("vs_main").id(),
                fragment: Some(two_stage("fs_two").id()),
                layout: VertexLayout::plain().id(),
                interface: None,
                state: plain::opaque_state(),
            })
        }

        fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
            PlainMaterial::new(self.color).textures(if entry == self.answers { plain::MATERIAL } else { entry })
        }

        fn uniforms(&self, _entry: EntryName) -> Vec<u8> {
            self.color.iter().flat_map(|c| c.to_le_bytes()).collect()
        }

        fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
            ["vs_main", "fs_two"].into_iter().map(two_stage).find(|stage| stage.id() == id)
        }
    }
}



use blam_sim::camera::flying_camera::FlyingCamera;
use blam_sim::game::game_time::STILL_TIME;

use crate::render::render_debug_structure::DebugColour;
use crate::render::render_structure::LevelScene;
use crate::render::render_visibility::fov_y;

/// The longest step the live clock takes in one frame, seconds: a frame
/// after a pause (the panel hidden, the app idle) steps this far, not the
/// whole pause, so no stepped layer runs minutes of simulation at once.
pub const LEVEL_CLOCK_MAX_STEP: f32 = 0.25;

/// One moment of the level: its time (seconds since the view opened, on
/// the level's clock) and the step since the last frame drawn (0 in a
/// still).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LevelMoment {
    pub time: f32,
    pub dt: f32,
}

impl LevelMoment {
    /// A still at `time`: nothing steps.
    #[cfg(any(test, feature = "test-support"))]
    pub fn still(time: f32) -> Self {
        Self { time, dt: 0.0 }
    }
}

/// The live view's clock: the level's time, advanced by the host's frame
/// time while running, each step at most [`LEVEL_CLOCK_MAX_STEP`].
///
/// The time is the shared world clock's
/// ([`blam_sim::game::world_clock::WorldClock`], unified sound engine spec
/// §4.1): whole game ticks plus the carried fraction, so the picture and the
/// sound world advance from one tick count. [`LevelClock::step`] is the last
/// tick range accepted, which the sound world consumes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelClock {
    /// Seconds the level has run.
    pub time: f32,
    /// The host's time at the last tick (egui's `input.time`).
    last: Option<f64>,
    world: blam_sim::game::world_clock::WorldClock,
    step: Option<blam_sim::game::world_clock::Step>,
}

impl Default for LevelClock {
    fn default() -> Self {
        LevelClock { time: 0.0, last: None, world: blam_sim::game::world_clock::WorldClock::default(), step: None }
    }
}

impl LevelClock {
    /// A clock ticking at `game`'s rate (Halo CE 30, the MCC games 60).
    pub fn for_game(game: blam_tags::game::GameId) -> Self {
        LevelClock { world: blam_sim::game::world_clock::WorldClock::for_game(game), ..LevelClock::default() }
    }

    /// The moment at the host's time `now`: the step since the last tick
    /// when `running` (0 the first tick, when paused, or when `now` goes
    /// back), clamped to [`LEVEL_CLOCK_MAX_STEP`].
    pub fn tick(&mut self, now: f64, running: bool) -> LevelMoment {
        let raw = self.last.map_or(0.0, |last| now - last);
        let dt = match self.last {
            Some(_) if running => (raw as f32).clamp(0.0, LEVEL_CLOCK_MAX_STEP),
            _ => 0.0,
        };
        self.last = Some(now);
        // A stall past the cap is a hitch to the world clock (dropped, not
        // replayed); the picture's step is the capped one either way.
        let elapsed = if running { raw.max(0.0) } else { 0.0 };
        let step = self.world.accept(elapsed, f64::from(LEVEL_CLOCK_MAX_STEP));
        self.step = Some(step);
        self.time = self.world.seconds() as f32;
        LevelMoment { time: self.time, dt }
    }

    /// The world clock's last accepted step (none before the first tick).
    pub fn step(&self) -> Option<blam_sim::game::world_clock::Step> {
        self.step
    }

    /// The world clock itself (its tick rate and tick count).
    pub fn world(&self) -> &blam_sim::game::world_clock::WorldClock {
        &self.world
    }

    /// Mark the next step discontinuous (a reload, a teleport).
    pub fn discontinuity(&mut self, reason: blam_sim::game::world_clock::Discontinuity) {
        self.world.discontinuity(reason);
    }
}

/// `scene` at `time` seconds: the same meshes, instances, objects and
/// materials (shared, so the caches see the same meshes), with the view's
/// time set. The executor writes it to the view header and every layer
/// reads it per draw (`DrawContext::scene.constants.view.time`).
pub fn scene_at(scene: &Scene, time: f32) -> Scene {
    let mut constants = scene.constants.clone();
    constants.view.time = time;
    Scene {
        meshes: scene.meshes.clone(),
        instances: scene.instances.clone(),
        objects: scene.objects.clone(),
        materials: scene.materials.iter().map(|m| MaterialEntry { passes: Arc::clone(&m.passes) }).collect(),
        constants,
        bounds: scene.bounds,
        moving: scene.moving.clone(),
    }
}

/// Whether the level's picture changes with time in `colour`: the game
/// frame of a level with one (every game's carries some animated layer:
/// water, sky, wind, scrolling textures, particles). The debug colourings
/// are still.
pub fn level_animates(scene: &LevelScene, colour: DebugColour) -> bool {
    colour == DebugColour::Game
        && (scene.halo3.is_some() || scene.reach.is_some() || scene.halo4.is_some() || scene.halo2.is_some() || scene.ce.is_some())
}

/// Run the level's stepped layers to `moment` as seen from `camera` in a
/// `size` pixel view (call after [`crate::render::render_visibility::visible_level`], each frame drawn):
/// Halo 3's light functions take the moment's time and its patchy fog
/// drifts by the moment's step; every game's kept particle sets (effect
/// scenery, Halo 3's weather) run to `STILL_TIME` + time, so time 0 is the
/// still's moment and changes nothing. A still (`LevelMoment::still`)
/// steps nothing that is not a function of its time.
pub fn advance_level(scene: &LevelScene, camera: &FlyingCamera, size: [u32; 2], moment: LevelMoment) {
    let eye = [camera.position.x, camera.position.y, camera.position.z];
    // The placed cloth on the level's clock (`effects::cloth`): a time that
    // stands (Animate off, a still) steps nothing.
    scene.cloth.advance(moment.time);
    if let Some(halo4) = &scene.halo4 {
        halo4.update_grading(eye, moment.time);
    }
    let mut feeds = Vec::new();
    if let Some(halo3) = &scene.halo3 {
        halo3.state.set_frame_time(moment.time);
        if moment.dt > 0.0 {
            halo3.frame.update_at(&halo3.state, &camera.view(size), moment.dt);
        }
        // The effects' water ripples on the same clock, seen from the camera (H3-RIPPLE).
        if let Some(ripples) = &halo3.frame.ripples {
            ripples.advance_to(moment.time, eye);
        }
        if let Some(effects) = &halo3.frame.effects {
            feeds.extend(effects.feeds.iter());
            // The light volumes and beams run on the same clock (FX-AUDIT).
            if let Some(volumes) = &effects.volumes {
                volumes.feed.advance_to(STILL_TIME + moment.time);
            }
        }
    }
    if let Some(halo4) = &scene.halo4
        && let Some(effects) = &halo4.effects
    {
        // REACH-FX-AUDIT: the sets run together with the view's collision heap.
        match &effects.collision_heap {
            Some(heap) => {
                let view = camera.view(size);
                // The observer's field-of-view scale for the LOD distance
                // (Halo 4's reference, `FieldOfViewScale`).
                {
                    use blam_sim::effects::particles::FieldOfViewScale;
                    let field_of_view = FieldOfViewScale(observer_lod_scale(camera, FieldOfViewScale::HALO4_REFERENCE));
                    for feed in &effects.layer.feeds {
                        feed.with_set(|set| set.set_field_of_view(field_of_view));
                    }
                }
                crate::effects::effects::SetFeed::advance_together(&effects.layer.feeds, heap, STILL_TIME + moment.time, &view);
                let planes = view.frustum();
                for feed in &effects.layer.feeds {
                    feed.with_set(|set| set.set_drawn_view(Some(&planes)));
                }
            }
            None => feeds.extend(effects.layer.feeds.iter()),
        }
        // The light volumes and tracers run on the same clock (RH-FX).
        if let Some(strips) = &effects.strips {
            strips.advance_to(STILL_TIME + moment.time);
        }
    }
    // Halo 4's patchy fog: the wind scrolls by the clock's step (H4-PATCHY).
    if let Some(patchy) = scene.halo4.as_ref().and_then(|halo4| halo4.patchy_fog.as_ref()) {
        patchy.advance(moment.dt);
    }
    if let Some(halo2) = &scene.halo2 {
        feeds.extend(halo2.effect_feeds.iter());
        // Objects' light volumes and liquids on the same clock (H2-FX-AUDIT).
        if let Some(sprites) = &halo2.sprites {
            sprites.feed.advance_to(blam_sim::render::render_lens_flares_halo2::OBJECT_FLARE_TIME + moment.time);
        }
        // The lightmap shadows' and the lights' trackers step on the same
        // clock (a still settles).
        halo2.shadows.set_moment(moment.time, moment.dt);
        halo2.light_suppression.set_moment(moment.time, moment.dt);
    }
    if let Some(reach) = &scene.reach {
        // An edit's copy of the lights shares their time.
        if let Some(lighting) = &reach.lighting {
            lighting.lights.set_frame_time(moment.time);
            lighting.inline.set_frame_time(moment.time);
        }
        // Reach's patchy fog drifts with the wind by the live view's step
        // (its turn and movement come with the frame's view).
        if moment.dt > 0.0
            && let Some(patchy) = &reach.patchy
        {
            patchy.state.advance(&camera.view(size), moment.dt);
        }
        // The effects' water ripples on the same clock, seen from the camera (REACH-RIPPLE).
        if let Some(ripples) = &reach.ripples {
            ripples.advance_to(moment.time, eye);
        }
        // REACH-FX-AUDIT: the sets run together with the view's collision
        // heap (`particles::collision_heap`), from this frame's view.
        match &reach.collision_heap {
            Some(heap) => {
                let view = camera.view(size);
                crate::effects::effects::SetFeed::advance_together(&reach.effect_feeds, heap, STILL_TIME + moment.time, &view);
                let planes = view.frustum();
                for feed in &reach.effect_feeds {
                    feed.with_set(|set| set.set_drawn_view(Some(&planes)));
                }
            }
            None => feeds.extend(reach.effect_feeds.iter()),
        }
        // The light volumes and beams run on the same clock (RH-FX).
        if let Some(parts) = &reach.effect_parts {
            parts.feed.advance_to(STILL_TIME + moment.time);
        }
        if let Some(cheap) = &reach.effect_cheap {
            cheap.feed.advance_to(STILL_TIME + moment.time);
        }
        if let Some(screen) = &reach.screen_effects {
            screen.advance_to(STILL_TIME + moment.time);
        }
    }
    let particles = STILL_TIME + moment.time;
    // Halo CE's effect scenery on the same clock (its own simulations), and
    // its weather (from its still at time 0: §D.1.5 motion and wind).
    if let Some(ce) = &scene.ce {
        ce.light_time.store(moment.time.to_bits(), std::sync::atomic::Ordering::Relaxed);
        if let Some(feed) = &ce.effect_scenery_feed {
            feed.advance_to(particles);
        }
        for feed in ce.weather.iter().filter_map(|layer| layer.feed.as_ref()) {
            feed.advance_to(moment.time);
        }
    }
    // The view this frame draws: the next advance's pulses read it as the
    // game reads the visibility flags `c_particle_emitter::submit` set the
    // frame before (`particles::sim`'s off-screen release).
    let planes = camera.view(size).frustum();
    // The observer's field-of-view scale for the LOD distance, against the
    // game's reference (`FieldOfViewScale`): Halo 3 and ODST 70°, Reach
    // and Halo 4 78° (MCC's suggested field of view).
    use blam_sim::effects::particles::FieldOfViewScale;
    let field_of_view = if scene.halo4.is_some() {
        FieldOfViewScale(observer_lod_scale(camera, FieldOfViewScale::HALO4_REFERENCE))
    } else if scene.reach.is_some() {
        FieldOfViewScale(observer_lod_scale(camera, FieldOfViewScale::REACH_REFERENCE))
    } else if scene.halo3.is_some() {
        FieldOfViewScale(observer_lod_scale(camera, FieldOfViewScale::HALO3_REFERENCE))
    } else {
        FieldOfViewScale::default()
    };
    for feed in feeds {
        feed.with_set(|set| set.set_field_of_view(field_of_view));
        feed.advance_to(particles, eye);
        feed.with_set(|set| set.set_drawn_view(Some(&planes)));
    }
}

/// The observer's `field_of_view_scale` behind `camera` against `reference`
/// (radians), which the particle LOD distance is multiplied by: the
/// observer's horizontal field of view over the reference, whatever the
/// view's shape (`camera::game_fov::observer_fov_scale`). It had been taken
/// at the window's aspect, about 1.13 at the app's usual 1.57 for Halo 3's
/// 70°, where the game has 1.
fn observer_lod_scale(camera: &FlyingCamera, reference: f32) -> f32 {
    blam_sim::render::render_cameras::observer_fov_scale(fov_y(camera), reference)
}

/// Draw `frame` until no draw waits on a pipeline (at most 60 times).
#[allow(clippy::too_many_arguments, reason = "run_frame's inputs")]
#[cfg(any(test, feature = "test-support"))]
pub fn draw_until_ready(
    gpu: &crate::rasterizer::rasterizer::Gpu,
    frame: &crate::render::render_stages::FrameDesc,
    scene: &Scene,
    visible: &VisibleSet,
    caches: &mut crate::cache::ResourceCaches,
    view: &blam_sim::render::render_view::View,
    targets: &crate::rasterizer::rasterizer_render_targets::SceneTargets,
) -> crate::render::render::FrameStats {
    let mut stats = Default::default();
    for _ in 0..60 {
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("draw until ready") });
        stats = crate::render::render::run_frame(gpu, frame, scene, visible, caches, view, &mut encoder, targets);
        gpu.queue.submit([encoder.finish()]);
        caches.end_frame();
        if stats.draws_waiting == 0 && caches.pipelines.pending() == 0 {
            break;
        }
        caches.pipelines.wait_idle();
    }
    stats
}

/// An LDR read-back `rgba` as the app shows it: opaque. The host's blit
/// (`host::egui` `fs_blit_gamma` / `fs_blit_linear`) writes alpha 1 whatever
/// the frame's alpha holds, and that alpha is the games' own scratch (Halo
/// 2's post leaves it 0: its bloom reads it as the self-illumination mask).
/// A still saved with it would show white in any viewer that composites over
/// white (H2-WHITE).
#[cfg(any(test, feature = "test-support"))]
pub fn as_shown(mut rgba: Vec<u8>) -> Vec<u8> {
    for pixel in rgba.as_chunks_mut::<4>().0 {
        pixel[3] = 255;
    }
    rgba
}


#[cfg(test)]
mod level_clock_tests {
    use super::*;


    /// The clock runs by the host's steps while running, at most
    /// [`LEVEL_CLOCK_MAX_STEP`] at once, and holds when paused, on its first
    /// tick and when the host's time goes back.
    #[test]
    fn the_level_clock_steps_by_the_host_and_holds_when_paused() {
        let mut clock = LevelClock::default();
        assert_eq!(clock.tick(10.0, true), LevelMoment { time: 0.0, dt: 0.0 }, "the first tick starts the clock");
        let m = clock.tick(10.1, true);
        assert!((m.dt - 0.1).abs() < 1e-6 && (m.time - 0.1).abs() < 1e-6, "{m:?}");
        let held = clock.tick(11.0, false);
        assert_eq!(held.dt, 0.0, "paused: no step");
        assert!((held.time - 0.1).abs() < 1e-6);
        // Resumed: the step is from the paused tick, not the last running one.
        let resumed = clock.tick(11.05, true);
        assert!((resumed.dt - 0.05).abs() < 1e-5, "{resumed:?}");
        let long = clock.tick(100.0, true);
        assert_eq!(long.dt, LEVEL_CLOCK_MAX_STEP, "a long pause steps at most the cap");
        assert_eq!(clock.tick(50.0, true).dt, 0.0, "time going back steps nothing");
        assert_eq!(LevelMoment::still(3.0), LevelMoment { time: 3.0, dt: 0.0 });
    }
}

/// The level kit tests (shots, clocks, exposure, BSP switches), moved from
/// Baboon's `next::level::{debug_frame, frame_perf, object_location}`.
#[cfg(test)]
#[path = "render_level_tests.rs"]
pub(crate) mod level_tests;
