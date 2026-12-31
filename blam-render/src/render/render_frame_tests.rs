//! Frames as they come out of the GPU, drawn from stages, shaders and boxes of
//! the tests' own: what a stage may touch, what shares a pass, when a picture
//! is held, and what a frame writes. No kit is needed; a machine without an
//! adapter leaves out the tests that draw.

use std::ops::Range;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use blam_shade::engine_constants::{ConstantFamily, DRAW_WGSL};
use blam_shade::interface::{BlockLifetime, TextureKind, UniformBlock, UniformMember, ValueType, WgpuInterface};
use blam_shade::stage::ShaderStage;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_view::{View, look_along, reversed_projection};
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::scale_translation;
use blam_tags::math::real_math::Aabb;

use super::render::tests::{cube, place};
use super::render::{DrawCx, FrameState, FrameStats, FrameStore, ViewOutput, draw_target_until_ready, draw_until_ready};
use super::render_frame_graph::{FrameGraph, FrameOutputs, GraphCaps, Node, PlannedReads};
use super::render_frame_ids::{StageId, TargetId};
use super::render_instance::{DrawableTags, Instance, InstanceRow};
use super::render_layer_filter::LevelLayers;
use super::render_mesh::{MeshDesc, MeshEntry, MeshPart, PartKind};
use super::render_prepare::Pending;
use super::render_record::stage_scissor;
use super::render_scene::Scene;
use super::render_scene_patch::{RowEdit, WorldEdit};
use super::render_stages::{
    ClearValues, Content, DrawOrder, DrawStage, FrameDesc, FullScreenShader, FullScreenStage, PassFilter, Read, Select, StageDesc, StippleDraw, StippleMode,
    TargetDesc, TargetRef, TargetSet,
};
use super::render_target_pool::TargetPool;
use super::render_visibility::{VisibleLevel, VisibleSet};
use super::render_world::RenderWorld;
use super::views::game_views::Halo3View;
use super::views::render_view_frame::{ExposureValue, FramePacket, GameView, OwnerId, ViewFrame, ViewId, ViewState};
use crate::cache::{Budget, ResourceCaches};
use crate::harness::device::gpu_for;
use crate::main::load_pool::LoadPool;
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_readback::{read_back, read_back_depth};
use crate::rasterizer::rasterizer_stencil_modes::{OdstStencilMode, pattern_stage, stencil_mode, stipple_state};
use crate::rasterizer::rasterizer_stipple_odst::STIPPLE;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use crate::rasterizer::rasterizer_wgsl::TO_CLIP_WGSL;
use crate::rasterizer::{BlendKey, CullKey, DEPTH_FORMAT, Gpu, GpuTexture, PassState, SamplerState, SceneTargets, read_back_rgba8};
use crate::render_methods::dx9_material::CeCarryState;
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialId, MaterialPasses, MaterialTexture, ObjectRows, Pass, PassRef, PassRows, Sharing, VertexKind,
    ViewVariant, next_revision,
};
use crate::render_methods::shader_pass::{DrawSlots, ShaderPass};

const SIZE: [u32; 2] = [256, 144];
const ENTRY: EntryName = EntryName("frame test");

const BLACK: [f64; 4] = [0.0, 0.0, 0.0, 1.0];
/// Black, with nothing drawn yet in depth and stencil.
const CLEAR: ClearValues = ClearValues { color: Some(BLACK), depth: Some(0.0), stencil: Some(0) };

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

/// `color` as a picture holds it.
fn bytes(color: [f32; 4]) -> [u8; 4] {
    color.map(|channel| (channel * 255.0).round() as u8)
}

fn pixel(picture: &[u8], [x, y]: [u32; 2]) -> [u8; 4] {
    let at = ((y * SIZE[0] + x) * 4) as usize;
    picture[at..at + 4].try_into().expect("four bytes")
}

const CENTER: [u32; 2] = [SIZE[0] / 2, SIZE[1] / 2];

// ---------------------------------------------------------------- what is drawn

/// From the origin along +x. A surface `d` in front of it has the depth
/// `1 / d`, and one unit there is `105 / d` pixels wide and high.
fn ahead() -> View {
    let forward = [1.0, 0.0, 0.0];
    View {
        forward,
        view: look_along([0.0; 3], forward, [0.0, 0.0, 1.0]),
        projection: reversed_projection(1.2, SIZE[0] as f32 / SIZE[1] as f32, 1.0, None),
        size: SIZE,
        ..View::default()
    }
}

fn vertex() -> Arc<ShaderStage> {
    let text = r"
@vertex fn vs(@location(0) p: vec3<f32>, @builtin(instance_index) i: u32) -> @builtin(position) vec4<f32> {
    return to_clip(view.view_projection * vec4<f32>(world_position(instances[i], p), 1.0));
}
";
    ShaderStage::wgsl("frame test", format!("{DRAW_WGSL}{TO_CLIP_WGSL}{text}"), "vs")
}

/// A fragment stage of the tests; its entry point is `fs`.
fn fragment(text: &str) -> Arc<ShaderStage> {
    ShaderStage::wgsl("frame test", text, "fs")
}

/// Opaque, from both sides.
fn solid() -> PassState {
    PassState { cull: CullKey::NONE, ..PassState::opaque() }
}

fn entry(passes: Arc<dyn MaterialPasses>) -> MaterialEntry {
    MaterialEntry { passes, origin: None, wants_scope_camera: false }
}

fn flat(color: [f32; 4], state: PassState) -> MaterialEntry {
    let text = r"
struct Look { color: vec4<f32> };
@group(3) @binding(1) var<uniform> look: Look;
@fragment fn fs() -> @location(0) vec4<f32> { return look.color; }
";
    let pass = ShaderPass::wgsl(vertex(), Some(fragment(text)), &[]).state(state).value("color", UniformValue::Vec4(color));
    entry(pass.build().expect("the text has a color"))
}

fn world(game: GameId, meshes: Vec<MeshEntry>, instances: Vec<Instance>, materials: Vec<MaterialEntry>) -> RenderWorld {
    RenderWorld::of_scene(game, Scene { meshes, instances, materials, ..Scene::default() })
}

/// For frames that draw no meshes.
fn empty_world() -> RenderWorld {
    world(GameId::Halo3, Vec::new(), Vec::new(), Vec::new())
}

/// A box of `size` about a point `x` in front of the camera.
fn box_ahead(material: u32, size: f32, x: f32) -> (MeshEntry, [f32; 12]) {
    (cube(MaterialId(material), PartKind::Opaque, size), scale_translation(1.0, [x, 0.0, 0.0]))
}

/// Every instance of `world` in view and none of them fading.
fn frame(world: &RenderWorld, stages: FrameDesc) -> ViewFrame {
    let instances = (0..world.instances.len() as u32).map(|slot| (slot, 1.0)).collect();
    let set = VisibleSet::new(instances, Vec::new());
    ViewFrame {
        world: world.id,
        revision: world.revision(),
        app_frame: 0,
        view: ahead(),
        clock: 0.0,
        time: 0.0,
        dt: 0.0,
        previous: None,
        exposure: ExposureValue { value: 1.0, stops: 0.0, settled: true },
        visible: Arc::new(VisibleLevel { set, clusters: Vec::new(), start: None, outside: false, overflowed: false, walk: None }),
        layers: LevelLayers::ALL_ON,
        game: GameView::Halo3(Box::default()),
        studio_light: None,
        camouflaged: false,
        only: None,
        hidden: Arc::default(),
        left_out: Arc::default(),
        stages,
    }
}

fn packet(world: &RenderWorld, view: u64, frame: ViewFrame) -> FramePacket {
    world.packet(Arc::new(frame), None, &ViewState::new(ViewId(view), OwnerId(0), world))
}

/// Draws the instances with `tags` into the picture.
fn boxes(tags: DrawableTags, clear: Option<ClearValues>) -> StageDesc {
    let draw = DrawStage { select: Select { tags, pass: PassFilter::All }, entry: ENTRY, ..DrawStage::default() };
    StageDesc {
        targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        clear,
        ..StageDesc::draw(StageId::PlainOpaque, draw)
    }
}

/// Only clears the picture.
fn cleared(color: [f64; 4]) -> StageDesc {
    StageDesc {
        targets: TargetSet { color: vec![TargetRef::Ldr], ..TargetSet::default() },
        clear: Some(ClearValues { color: Some(color), ..ClearValues::default() }),
        ..StageDesc::clear(StageId::Clear)
    }
}

/// `shader` over all of `to`.
fn screen(id: StageId, shader: &Arc<ShaderStage>, constants: Option<Vec<[f32; 4]>>, inputs: Vec<TargetRef>, to: TargetRef) -> StageDesc {
    StageDesc {
        targets: TargetSet { color: vec![to], depth: None, inputs },
        ..StageDesc::full_screen(id, FullScreenStage { shader: FullScreenShader::One(shader.id()), constants: constants.map(Arc::from) })
    }
}

// ---------------------------------------------------------------- who draws it

/// One picture of `world`: the picture's bytes and the numbers of its frame.
fn still(gpu: &Gpu, caches: &mut ResourceCaches, world: &RenderWorld, stages: FrameDesc, out: &SceneTargets) -> (Vec<u8>, FrameStats) {
    let stats = draw_until_ready(gpu, &packet(world, 1, frame(world, stages)), caches, out);
    assert!(stats.errors.is_empty(), "{:?}", stats.errors);
    (read_back_rgba8(gpu, &out.ldr), stats)
}

/// Why `stages` cannot be drawn.
fn refused(gpu: &Gpu, caches: &mut ResourceCaches, world: &RenderWorld, stages: FrameDesc, out: &SceneTargets) -> Vec<String> {
    draw_until_ready(gpu, &packet(world, 1, frame(world, stages)), caches, out).errors
}

#[test]
fn shared_rgba8_scratch_uses_each_logical_sampling_view() {
    let Some(gpu) = gpu_for("shared_rgba8_scratch_uses_each_logical_sampling_view") else { return };
    if !gpu.view_formats() || cfg!(feature = "test-support") && std::env::var_os("BLAM_DISTINCT_TARGETS").is_some() {
        return;
    }
    use wgpu::TextureFormat::{Rgba8Unorm, Rgba8UnormSrgb, Rgba16Float};
    let [albedo, composited, linear_sample] = [TargetId::Albedo, TargetId::Composited, TargetId::Spare0].map(TargetRef::Frame);
    let srgb_clear = StageDesc {
        targets: TargetSet { color: vec![albedo], ..TargetSet::default() },
        ..cleared([0.25, 0.0, 0.0, 1.0])
    };
    let sample = fragment(r"
@group(0) @binding(0) var image: texture_2d<f32>;
@fragment fn fs() -> @location(0) vec4<f32> { return textureLoad(image, vec2<i32>(0), 0); }
");
    let fill = fragment(r"
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.5, 0.0, 0.0, 1.0); }
");
    let combine = fragment(r"
@group(0) @binding(0) var from_srgb: texture_2d<f32>;
@group(0) @binding(1) var from_linear: texture_2d<f32>;
@fragment fn fs() -> @location(0) vec4<f32> {
    return vec4<f32>(textureLoad(from_srgb, vec2<i32>(0), 0).r, textureLoad(from_linear, vec2<i32>(0), 0).r, 0.0, 1.0);
}
");
    let stage = |shader, inputs, to| StageDesc {
        content: Content::Overwrite,
        ..screen(StageId::Composite, shader, None, inputs, to)
    };
    let recipe = FrameDesc {
        targets: vec![
            TargetDesc::full(TargetId::Albedo, Rgba8UnormSrgb),
            TargetDesc::full(TargetId::Composited, Rgba8Unorm),
            TargetDesc::full(TargetId::Spare0, Rgba16Float),
        ],
        stages: vec![
            srgb_clear,
            stage(&sample, vec![albedo], TargetRef::Hdr),
            stage(&fill, vec![], composited),
            stage(&sample, vec![composited], linear_sample),
            stage(&combine, vec![TargetRef::Hdr, linear_sample], TargetRef::Ldr),
        ],
        shaders: vec![sample, fill, combine],
        ..FrameDesc::default()
    };
    let mut caches = ResourceCaches::new(gpu, Budget::of(gpu));
    let out = SceneTargets::new(gpu, SIZE);
    let world = empty_world();
    let (picture, stats) = still(gpu, &mut caches, &world, recipe.clone(), &out);
    let [srgb, linear, blue, alpha] = pixel(&picture, CENTER);
    assert!(srgb.abs_diff(64) <= 1 && linear.abs_diff(128) <= 1, "{srgb}, {linear}");
    assert_eq!([blue, alpha], [0, 255]);

    let packet = packet(&world, 1, frame(&world, recipe));
    let (separate, saved) = draw_target_until_ready(gpu, &packet, &mut caches, &out, TargetId::Albedo);
    assert!(separate.errors.is_empty(), "{:?}", separate.errors);
    assert_eq!(picture, read_back_rgba8(gpu, &out.ldr));
    let saved = saved.expect("the captured albedo has its own texture");
    assert_eq!(saved.texture.format(), Rgba8UnormSrgb);
    let stored = pixel(&read_back_rgba8(gpu, &saved), CENTER);
    assert!(stored[0].abs_diff(137) <= 1, "{stored:?}");
    assert_eq!(separate.targets_bytes - stats.targets_bytes, u64::from(SIZE[0]) * u64::from(SIZE[1]) * 4);
}

/// What the app keeps for all of its views, driven by hand.
struct Host {
    gpu: &'static Gpu,
    caches: ResourceCaches,
    targets: TargetPool,
    pool: LoadPool,
    app_frame: u64,
}

/// One view of the app and its picture.
struct Pane {
    store: FrameStore,
    out: SceneTargets,
}

impl Pane {
    fn new(gpu: &Gpu) -> Self {
        Self { store: FrameStore::new(), out: SceneTargets::new(gpu, SIZE) }
    }

    fn picture(&self, gpu: &Gpu) -> Vec<u8> {
        read_back_rgba8(gpu, &self.out.ldr)
    }
}

impl Host {
    fn new(gpu: &'static Gpu, workers: usize) -> Self {
        let caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
        Self { gpu, caches, targets: TargetPool::new(), pool: LoadPool::with_threads(workers), app_frame: 0 }
    }

    /// One app frame: each pane gets one attempt at its picture.
    fn attempt(&mut self, panes: &mut [(&mut Pane, &FramePacket)]) -> Vec<(FrameState, FrameStats)> {
        self.app_frame += 1;
        self.caches.begin_app_frame(self.app_frame);
        self.caches.textures.upload_finished(self.gpu);
        self.targets.begin_app_frame(self.app_frame);
        for (pane, _) in panes.iter_mut() {
            pane.store.begin_app_frame(self.app_frame);
        }
        panes.iter_mut().map(|(pane, packet)| self.record(pane, packet)).collect()
    }

    fn record(&mut self, pane: &mut Pane, packet: &FramePacket) -> (FrameState, FrameStats) {
        let out = ViewOutput { ldr: pane.out.ldr.clone(), size: pane.out.size };
        let mut cx = DrawCx { gpu: self.gpu, caches: &mut self.caches, targets: &mut self.targets, pool: &self.pool };
        let mut encoders = Vec::new();
        let drawn = pane.store.draw(&mut cx, packet, &packet.frame, &out, &mut encoders).unwrap_or_else(|errors| panic!("{errors:?}"));
        if matches!(drawn.0, FrameState::Whole) {
            pane.store.submit(self.gpu, &self.pool, encoders).expect("frame submission");
        }
        drawn
    }

    /// App frames until every pane has its whole picture: the numbers of the
    /// last one.
    fn draw(&mut self, panes: &mut [(&mut Pane, &FramePacket)]) -> Vec<FrameStats> {
        /// Far more than anything here takes to load.
        const MOST: u32 = 20_000;
        for _ in 0..MOST {
            let drawn = self.attempt(panes);
            if drawn.iter().all(|(state, _)| matches!(state, FrameState::Whole)) {
                return drawn.into_iter().map(|(_, stats)| stats).collect();
            }
            self.caches.pipelines.wait_idle();
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("something of the frame stays pending");
    }

    fn draw_one(&mut self, pane: &mut Pane, packet: &FramePacket) -> FrameStats {
        self.draw(&mut [(pane, packet)]).pop().expect("one pane, one frame")
    }
}

// ---------------------------------------------------------------- passes

#[test]
fn scissors_clamp_to_the_targets_and_meet_the_viewport() {
    let shared = |scissor, viewport| stage_scissor(scissor, viewport, SIZE);
    assert_eq!(shared(None, None), None, "neither: the whole target");
    assert_eq!(shared(Some([10, 20, 30, 40]), None), Some([10, 20, 30, 40]));
    assert_eq!(shared(Some([200, 100, 1000, 1000]), None), Some([200, 100, 56, 44]), "clamped");
    assert_eq!(shared(Some([300, 0, 10, 10]), None), Some([256, 0, 0, 10]), "wholly outside: empty");
    assert_eq!(shared(None, Some([0, 0, 32, 32])), Some([0, 0, 32, 32]), "a viewport scissors to itself");
    assert_eq!(shared(Some([16, 16, 64, 64]), Some([0, 0, 32, 32])), Some([16, 16, 16, 16]), "met with the viewport");
    assert_eq!(shared(Some([40, 40, 8, 8]), Some([0, 0, 32, 32])), Some([32, 32, 0, 0]), "apart from the viewport: empty");
    assert_eq!(shared(Some([u32::MAX, 0, u32::MAX, 5]), None), Some([256, 0, 0, 5]), "no overflow");
}

/// The stages of each pass that `stages` become where every feature is there.
fn passes_of(stages: Vec<StageDesc>) -> Vec<Range<u16>> {
    let caps = GraphCaps {
        backend: wgpu::Backend::Noop,
        hdr: wgpu::TextureFormat::Rgba16Float,
        depth: DEPTH_FORMAT,
        size: SIZE,
        unorm16: true,
        packed_hdr: true,
        transient: false,
        view_formats: false,
        uniform_limit: 1 << 16,
        max_volume: 2048,
    };
    let out = FrameOutputs { depth: true, ..FrameOutputs::default() };
    let frame = FrameDesc { stages, ..FrameDesc::default() };
    let compiled = FrameGraph::compile(&frame, &PlannedReads::default(), &out, &caps).unwrap_or_else(|errors| panic!("{errors:?}"));
    let stages = |node: &Node| match node {
        Node::Pass(pass) => Some(pass.stages.clone()),
        Node::Copy { .. } | Node::Hook { .. } | Node::Cut | Node::Submit => None,
    };
    compiled.nodes.iter().filter_map(stages).collect()
}

/// The write mask and the reference of each stage of [`pattern_stages`].
const PATTERN_WRITES: [(u32, u32); 3] = [(0x07, 0), (0x01, 0x01), (0x02, 0x02)];

/// A stencil pattern in three stages: the low bits cleared, then bit 0 and
/// bit 1 where `y & 2` and `(x ^ y) & 2` have them.
static PATTERN_SHADERS: LazyLock<[Arc<ShaderStage>; 3]> = LazyLock::new(|| {
    ["true", "(q.y & 2u) != 0u", "((q.x ^ q.y) & 2u) != 0u"].map(|kept| {
        let text = format!(
            "@fragment fn fs(@builtin(position) p: vec4<f32>) {{ let q = vec2<u32>(p.xy); if !({kept}) {{ discard; }} }}"
        );
        ShaderStage::wgsl("test stencil pattern", text, "fs")
    })
});

fn pattern_stages() -> Vec<StageDesc> {
    PATTERN_SHADERS.iter().zip(PATTERN_WRITES).map(|(shader, (write_mask, reference))| pattern_stage(shader.id(), write_mask, reference)).collect()
}

/// The stencil that [`pattern_stages`] leave at a pixel over `before`.
fn pattern_after(x: u32, y: u32, before: u32) -> u32 {
    (before & !0x07) | ((y & 2) >> 1) | ((x ^ y) & 2)
}

/// A stencil pattern is laid bit by bit, all of it in one pass. Whatever
/// a pass cannot change on its way ends it.
#[test]
fn render_pass_continuation_keeps_attachment_and_state_boundaries() {
    let start = || StageDesc {
        targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        clear: Some(CLEAR),
        ..StageDesc::clear(StageId::Clear)
    };
    let reach = pattern_stages();
    let whole = 1..reach.len() as u16 + 1;
    let passes = passes_of(std::iter::once(start()).chain(reach.iter().cloned()).collect());
    assert!(passes.contains(&whole), "{whole:?} in {passes:?}");

    let [first, next, ..] = &reach[..] else { panic!("the pattern has a stage for each bit") };
    let stencil = Some(ClearValues { stencil: Some(0), ..ClearValues::default() });
    let depth_alone = TargetSet { depth: Some(TargetRef::Depth), ..TargetSet::default() };
    let changes = [
        ("a clear", vec![StageDesc { clear: stencil, ..next.clone() }]),
        ("a scissor", vec![StageDesc { scissor: Some([0, 0, 32, 32]), ..next.clone() }]),
        ("a color target", vec![StageDesc { targets: TargetSet { color: vec![TargetRef::Ldr], ..next.targets.clone() }, ..next.clone() }]),
        ("a clear between them", vec![StageDesc { targets: depth_alone, clear: stencil, ..StageDesc::clear(StageId::Clear) }, next.clone()]),
        ("a draw between them", vec![boxes(DrawableTags::ALL, None), next.clone()]),
    ];
    for (what, changed) in changes {
        let passes = passes_of([start(), first.clone()].into_iter().chain(changed).collect());
        assert!(passes.iter().all(|pass| pass.len() < 2), "{what}: {passes:?}");
    }
}

/// Each stage of the pattern keeps the bits the one before it wrote, the bits
/// that are not the pattern's, and the depth. Reference: the same stages in
/// passes of their own.
#[test]
fn joined_stencil_pass_keeps_each_pattern_bit_and_depth() {
    const BEFORE: u32 = 0xE5;
    const DEPTH: f32 = 0.25;

    let Some(gpu) = gpu_for("the joined stencil pass") else { return };
    let out = SceneTargets::new(gpu, SIZE);
    if !out.depth.format.has_stencil_aspect() {
        println!("SKIPPED: the depth target has no stencil ({:?})", out.depth.format);
        return;
    }
    let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
    let world = empty_world();
    let mut draw = |apart: bool| {
        let start = StageDesc {
            targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            clear: Some(ClearValues { color: Some(BLACK), depth: Some(DEPTH), stencil: Some(BEFORE) }),
            ..StageDesc::clear(StageId::Clear)
        };
        let mut stages = vec![start];
        stages.extend(pattern_stages());
        if apart {
            // The same pixels, but not the same scissor.
            stages[2].scissor = Some([0, 0, SIZE[0], SIZE[1]]);
        }
        let (_, stats) = still(gpu, &mut caches, &world, FrameDesc { stages, shaders: PATTERN_SHADERS.to_vec(), ..FrameDesc::default() }, &out);
        let stencil = read_back(gpu, &out.depth.texture, wgpu::TextureAspect::StencilOnly, 0, 0).expect("the stencil reads back");
        (stats.passes, stencil, read_back_depth(gpu, &out.depth))
    };
    let (joined, stencil, depth) = draw(false);
    let (apart, reference, reference_depth) = draw(true);
    assert_eq!(joined + 2, apart, "three stages in one pass");
    let expected: Vec<u8> = (0..SIZE[1]).flat_map(|y| (0..SIZE[0]).map(move |x| pattern_after(x, y, BEFORE) as u8)).collect();
    assert!(stencil == expected && reference == expected);
    assert!(depth.iter().chain(&reference_depth).all(|depth| *depth == DEPTH));
}

/// A stage that attaches the depth read-only samples what it tests against. A
/// small box before a middle one shows the middle one's depth; a large one
/// behind it is hidden by it, and finds no depth anywhere else.
#[test]
fn a_read_only_depth_stage_samples_the_depth_it_tests_against() {
    let Some(gpu) = gpu_for("a read-only depth stage") else { return };
    let text = r"
@group(1) @binding(0) var scene_depth: texture_2d<f32>;
@fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(textureLoad(scene_depth, vec2<i32>(at.xy), 0).x * 2.0, 0.0, 0.0, 1.0);
}
";
    let shows_depth = ShaderPass::wgsl(vertex(), Some(fragment(text)), &[TextureKind::D2])
        .state(solid())
        .texture("scene_depth", MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()))
        .build()
        .expect("the text has the texture");
    // Front faces 4, 1.5 and 8 ahead: 26, 14 and 52 pixels from the center to
    // the sides.
    let (meshes, places): (Vec<_>, Vec<_>) = [box_ahead(0, 2.0, 5.0), box_ahead(1, 0.4, 1.7), box_ahead(1, 8.0, 12.0)].into_iter().unzip();
    let mut instances: Vec<Instance> = (0..).zip(places).map(|(slot, transform)| place(slot, transform, slot)).collect();
    instances[1].tags = DrawableTags::OBJECT;
    instances[2].tags = DrawableTags::OBJECT;
    let world = world(GameId::Halo3, meshes, instances, vec![flat(BLUE, solid()), entry(shows_depth)]);
    let stages = |depth_read_only| {
        let green = ClearValues { color: Some([0.0, 1.0, 0.0, 1.0]), ..CLEAR };
        let reads = vec![(TargetRef::Depth, Read::Material)];
        let reader = StageDesc { depth_read_only, reads, ..boxes(DrawableTags::OBJECT, None) };
        FrameDesc { stages: vec![boxes(DrawableTags::INSTANCE, Some(green)), reader], ..FrameDesc::default() }
    };

    let out = SceneTargets::new(gpu, SIZE);
    let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
    let (picture, _) = still(gpu, &mut caches, &world, stages(true), &out);
    let [red, rest @ ..] = pixel(&picture, CENTER);
    assert!((126..=129).contains(&red) && rest == [0, 0, 255], "twice the depth of 4 units: {red}, {rest:?}");
    assert_eq!(pixel(&picture, [CENTER[0] + 20, CENTER[1]]), bytes(BLUE), "the box behind is hidden");
    assert_eq!(pixel(&picture, [CENTER[0] + 40, CENTER[1]]), [0, 0, 0, 255], "nothing is in front of the box behind");
    assert_eq!(pixel(&picture, [0, 0]), bytes(GREEN));

    let errors = refused(gpu, &mut caches, &world, stages(false), &out);
    assert!(errors.iter().any(|why| why.contains("a stage samples what it attaches")), "{errors:?}");
}

/// A triangle over the whole view, and its `stipple` entry, which keeps every
/// pixel or none by the threshold the executor writes.
struct FadedTriangle {
    revision: u64,
    own: PassRef,
    stipple: PassRef,
}

impl FadedTriangle {
    fn new(color: [f32; 4]) -> Self {
        let [r, g, b, a] = color;
        let text: Arc<str> = Arc::from(format!(
            "struct Fade {{ stipple_threshold: f32 }};\n\
             @group(3) @binding(3) var<uniform> fade: Fade;\n\
             @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
                 return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.5, 1.0);\n\
             }}\n\
             @fragment fn stipple() {{ if fade.stipple_threshold < 0.06 {{ discard; }} }}\n\
             @fragment fn fs() -> @location(0) vec4<f32> {{ return vec4<f32>({r:?}, {g:?}, {b:?}, {a:?}); }}\n"
        ));
        let stage = |name| ShaderStage::wgsl("ODST stipple test", Arc::clone(&text), name);
        let threshold = UniformMember { name: "stipple_threshold".to_owned(), ty: ValueType::Float, offset: 0, stride: 0, count: 1 };
        let mut names = WgpuInterface::default();
        names.blocks[BlockLifetime::Draw as usize] = Some(UniformBlock { size: 16, members: vec![threshold] });
        let pass = |fragment, state, interface: WgpuInterface| {
            Arc::new(Pass {
                vertex: stage("vs"),
                fragment: Some(stage(fragment)),
                layout: VertexLayout::plain().id(),
                interface: Some(Arc::new(interface)),
                state,
                rows: PassRows { family: ConstantFamily::Halo3, object: ObjectRows::None },
            })
        };
        Self { revision: next_revision(), own: pass("fs", solid(), WgpuInterface::default()), stipple: pass("stipple", stipple_state(), names) }
    }
}

impl MaterialPasses for FadedTriangle {
    fn revision(&self) -> u64 {
        self.revision
    }

    fn pass(&self, entry: EntryName, _: VertexKind) -> Option<PassRef> {
        [(ENTRY, &self.own), (STIPPLE, &self.stipple)].into_iter().find(|(name, _)| *name == entry).map(|(_, pass)| Arc::clone(pass))
    }

    fn facts(&self, _: EntryName) -> EntryFacts {
        EntryFacts { sharing: Sharing::Stage, animates: false, variant: ViewVariant(0), copies_frame: None, instanced: false }
    }

    fn bind(&self, _: EntryName, _: &DrawContext<'_>, _: &mut BindingWriter<'_>) {}

    fn images(&self, _: &mut dyn FnMut(&MaterialTexture, TextureKind)) {}

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        visit(ENTRY, VertexKind::Rigid, &self.own);
        visit(STIPPLE, VertexKind::Rigid, &self.stipple);
    }
}

/// Two fading parts at one place. The threshold of one is too low to mark a
/// pixel, the other marks them all. Each is drawn right after its own mark, so
/// only the one that marked shows, whichever comes first: with both marks before
/// both parts the first part would take the second one's.
#[test]
fn odst_stipple_pairs_overlapping_parts_in_one_render_pass() {
    let Some(gpu) = gpu_for("ODST's stipple pairs") else { return };
    let out = SceneTargets::new(gpu, SIZE);
    if !out.depth.format.has_stencil_aspect() {
        println!("SKIPPED: the depth target has no stencil ({:?})", out.depth.format);
        return;
    }
    let triangle = |material| {
        let bounds = Aabb { min: [-1.0; 3], max: [1.0; 3] };
        MeshEntry { desc: MeshDesc::new(VertexLayout::plain(), vec![0u8; 3 * 32], vec![0u32, 1, 2], vec![MeshPart::new(0, 3, MaterialId(material))], bounds) }
    };
    let instances = (0..2).map(|slot| place(slot, scale_translation(1.0, [4.0, 0.0, 0.0]), slot)).collect();
    let materials = [RED, GREEN].map(|color| entry(Arc::new(FadedTriangle::new(color)))).into();
    let world = world(GameId::Halo3Odst, vec![triangle(0), triangle(1)], instances, materials);
    let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
    // Byte 63 gives 7 / 255, byte 191 23 / 255.
    for (fades, shown) in [([63, 191], GREEN), ([191, 63], RED)] {
        let stipple = StippleDraw { mode: StippleMode::OdstPairs, bytes: Arc::from([(0, fades[0]), (1, fades[1])]) };
        let select = Select { tags: DrawableTags::INSTANCE, pass: PassFilter::Opaque };
        let draw = DrawStage { select, entry: ENTRY, order: DrawOrder::AsListed, stipple: Some(stipple), ..DrawStage::default() };
        let stage = StageDesc {
            targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            clear: Some(CLEAR),
            ..StageDesc::draw(StageId::Albedo, draw)
        };
        let mut frame = frame(&world, FrameDesc { stages: vec![stage], ..FrameDesc::default() });
        let set = VisibleSet::new((0..).zip(fades.map(|fade: u8| f32::from(fade) / 255.0)).collect(), Vec::new());
        frame.visible = Arc::new(VisibleLevel { set, clusters: Vec::new(), start: None, outside: false, overflowed: false, walk: None });
        let stats = draw_until_ready(gpu, &packet(&world, 1, frame), &mut caches, &out);
        assert!(stats.errors.is_empty(), "{:?}", stats.errors);
        assert_eq!((stats.passes, stats.draws), (1, 4), "two pairs in the stage's one pass");
        let picture = read_back_rgba8(gpu, &out.ldr);
        assert!(picture.as_chunks::<4>().0.iter().all(|&pixel| pixel == bytes(shown)), "{fades:?}: {:?}", pixel(&picture, CENTER));
    }
}

/// A box that fills the view, drawn by a stage with a scissor: red exactly in
/// the rectangle, while the stage's clear reaches all of the target. A rectangle
/// that runs past the target is clamped to it.
#[test]
fn a_scissored_stage_writes_only_inside_its_rectangle() {
    let Some(gpu) = gpu_for("a scissored stage") else { return };
    let (mesh, transform) = box_ahead(0, 20.0, 12.0);
    let world = world(GameId::Halo3, vec![mesh], vec![place(0, transform, 0)], vec![flat(RED, solid())]);
    let out = SceneTargets::new(gpu, SIZE);
    let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
    let blue = ClearValues { color: Some([0.0, 0.0, 1.0, 1.0]), ..CLEAR };
    let [width, height] = SIZE;
    for (scissor, [x, y, w, h]) in [
        (None, [0, 0, width, height]),
        (Some([64, 32, 96, 48]), [64, 32, 96, 48]),
        (Some([200, 100, 1000, 1000]), [200, 100, 56, 44]),
        (Some([300, 0, 10, 10]), [0; 4]),
    ] {
        let stage = StageDesc { scissor, ..boxes(DrawableTags::ALL, Some(blue)) };
        let (picture, _) = still(gpu, &mut caches, &world, FrameDesc { stages: vec![stage], ..FrameDesc::default() }, &out);
        for py in 0..height {
            for px in 0..width {
                let inside = (x..x + w).contains(&px) && (y..y + h).contains(&py);
                assert_eq!(pixel(&picture, [px, py]), bytes(if inside { RED } else { BLUE }), "{scissor:?} at {px}, {py}");
            }
        }
    }
}

/// A box writes depth and a stencil of 32. Copies carry both into other targets
/// bit for bit, the stencil where the other one has any.
#[test]
fn a_depth_copy_round_trips_the_written_depth_and_stencil() {
    use wgpu::TextureAspect::{DepthOnly, StencilOnly};
    let Some(gpu) = gpu_for("a depth copy") else { return };
    if !gpu.has(wgpu::Features::DEPTH32FLOAT_STENCIL8) {
        println!("SKIPPED: the adapter has no Depth32FloatStencil8");
        return;
    }
    let (written, plain, whole, small) = (TargetId::BehindDepth, TargetId::HelpersDepth, TargetId::MirrorDepth, TargetId::ShadowMap);
    let marks = PassState { stencil: stencil_mode(OdstStencilMode::ObjectRendering), ..solid() };
    let (mesh, transform) = box_ahead(0, 2.0, 5.0);
    let world = world(GameId::Halo3, vec![mesh], vec![place(0, transform, 0)], vec![flat(BLUE, marks)]);
    let out = SceneTargets::new(gpu, SIZE);
    let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);

    // The writer, then `stages`; what `target` holds after them.
    let mut draw = |stages: Vec<StageDesc>, target: TargetId| {
        let writer = StageDesc {
            targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Frame(written)), inputs: Vec::new() },
            stencil_reference: 32,
            ..boxes(DrawableTags::ALL, Some(CLEAR))
        };
        let frame_desc = FrameDesc {
            targets: vec![
                TargetDesc::full(written, DEPTH_FORMAT),
                TargetDesc::full(plain, wgpu::TextureFormat::Depth32Float),
                TargetDesc::full(whole, DEPTH_FORMAT),
                TargetDesc::sized(small, wgpu::TextureFormat::Depth32Float, [64, 64]),
            ],
            stages: std::iter::once(writer).chain(stages).collect(),
            ..FrameDesc::default()
        };
        draw_target_until_ready(gpu, &packet(&world, 1, frame(&world, frame_desc)), &mut caches, &out, target)
    };
    let copy = |to| StageDesc::copy(StageId::WaterDepthCopy, TargetRef::Frame(written), TargetRef::Frame(to));
    let clear = |to| StageDesc {
        targets: TargetSet { depth: Some(TargetRef::Frame(to)), ..TargetSet::default() },
        clear: Some(ClearValues { color: None, ..CLEAR }),
        ..StageDesc::clear(StageId::Clear)
    };
    let read = |(stats, texture): (FrameStats, Option<GpuTexture>), aspect| {
        assert!(stats.errors.is_empty(), "{:?}", stats.errors);
        let texture = texture.expect("the frame has the target");
        read_back(gpu, &texture.texture, aspect, 0, 0).expect("the target reads back")
    };

    let (depth, stencil) = (read(draw(vec![], written), DepthOnly), read(draw(vec![], written), StencilOnly));
    let drawn: Vec<bool> = depth.as_chunks::<4>().0.iter().map(|texel| texel.iter().any(|byte| *byte != 0)).collect();
    assert!(drawn.contains(&true) && drawn.contains(&false));
    assert!(drawn.iter().zip(&stencil).all(|(drawn, stencil)| *stencil == if *drawn { 32 } else { 0 }));

    assert!(read(draw(vec![copy(plain)], plain), DepthOnly) == depth);
    assert!(read(draw(vec![copy(whole)], whole), DepthOnly) == depth);
    assert!(read(draw(vec![copy(whole)], whole), StencilOnly) == stencil);
    assert!(read(draw(vec![clear(whole)], whole), DepthOnly) != depth, "without a copy the target has none of it");
    assert!(read(draw(vec![clear(whole)], whole), StencilOnly) != stencil);

    let (stats, _) = draw(vec![copy(small)], small);
    assert!(stats.errors.iter().any(|why| why.contains("differ in size")), "{:?}", stats.errors);
}

// ---------------------------------------------------------------- held pictures

#[test]
fn full_screen_blending_uses_the_current_input_texture() {
    const SOURCE: TargetRef = TargetRef::Frame(TargetId::Behind);
    let Some(gpu) = gpu_for("a resized full-screen input") else { return };
    let world = empty_world();
    let shader = fragment(
        "@group(0) @binding(0) var source: texture_2d<f32>;\n\
         @fragment fn fs() -> @location(0) vec4<f32> {\n\
             return vec4<f32>(textureLoad(source, vec2<i32>(0), 0).rgb, 0.5);\n\
         }",
    );
    let (mut host, mut pane) = (Host::new(gpu, 1), Pane::new(gpu));
    let draw = |size, color| {
        let source = StageDesc {
            targets: TargetSet { color: vec![SOURCE], ..TargetSet::default() },
            ..cleared(color)
        };
        let blend = StageDesc {
            state: Some(PassState { blend: [BlendKey::new(Some(wgpu::BlendState::ALPHA_BLENDING)); 4], ..solid() }),
            ..screen(StageId::Composite, &shader, None, vec![SOURCE], TargetRef::Ldr)
        };
        let stages = FrameDesc {
            targets: vec![TargetDesc::sized(TargetId::Behind, wgpu::TextureFormat::Rgba8Unorm, size)],
            stages: vec![cleared(BLACK), source, blend],
            shaders: vec![Arc::clone(&shader)],
            ..FrameDesc::default()
        };
        packet(&world, 1, frame(&world, stages))
    };
    host.draw_one(&mut pane, &draw([8, 8], [1.0, 0.0, 0.0, 1.0]));
    let [red, green, blue, alpha] = pixel(&pane.picture(gpu), CENTER);
    assert!((127..=128).contains(&red));
    assert_eq!([green, blue, alpha], [0, 0, 255]);

    host.draw_one(&mut pane, &draw([16, 16], [0.0, 1.0, 0.0, 1.0]));
    let [red, green, blue, alpha] = pixel(&pane.picture(gpu), CENTER);
    assert!((127..=128).contains(&green));
    assert_eq!([red, blue, alpha], [0, 0, 255]);
}

/// A frame whose pipeline is not built yet leaves the picture of the frame
/// before it: not even the clear before the stage that waits is drawn, and the
/// last pipeline never runs with constants made for another.
#[test]
fn a_pending_full_screen_pass_with_a_shorter_lut_holds_the_picture() {
    let Some(gpu) = gpu_for("a pending full-screen pass") else { return };
    let world = empty_world();
    let lut_frame = |rows: usize, color: [f32; 4]| {
        let shader = fragment(&format!(
            "@group(0) @binding(0) var<uniform> lut: array<vec4<f32>, {rows}>;\n\
             @fragment fn fs() -> @location(0) vec4<f32> {{ return lut[{}]; }}\n",
            rows - 1
        ));
        let stage = screen(StageId::Composite, &shader, Some(vec![color; rows]), Vec::new(), TargetRef::Ldr);
        let stages = FrameDesc { stages: vec![cleared(BLACK), stage], shaders: vec![shader], ..FrameDesc::default() };
        packet(&world, 1, frame(&world, stages))
    };
    let (red, green) = (lut_frame(4, RED), lut_frame(1, GREEN));
    let (mut host, mut pane) = (Host::new(gpu, 1), Pane::new(gpu));
    host.draw_one(&mut pane, &red);
    assert_eq!(pixel(&pane.picture(gpu), CENTER), bytes(RED));

    let (state, stats) = host.attempt(&mut [(&mut pane, &green)]).pop().expect("one pane, one frame");
    assert!(matches!(state, FrameState::Waiting(Pending { pipelines: 1, textures: 0, meshes: 0 })), "the first request is always pending");
    assert!(stats.picture_held && stats.errors.is_empty(), "{stats:?}");
    assert_eq!((stats.waiting_screens, stats.passes), (1, 0));
    assert_eq!(stats.waiting_stage.map(|(stage, _)| stage), Some(StageId::Composite));
    assert_eq!(pixel(&pane.picture(gpu), CENTER), bytes(RED));

    host.draw_one(&mut pane, &green);
    assert_eq!(pixel(&pane.picture(gpu), CENTER), bytes(GREEN));
}

/// Halo CE's water leaves a limit on the detail levels of the first texture
/// of every draw after it, for good. It belongs to the level: one opened next,
/// or shown beside it, draws as if the other had never been.
#[test]
fn what_halo_ce_leaves_on_its_device_stays_with_the_level() {
    let Some(gpu) = gpu_for("the state Halo CE carries") else { return };
    let level = || world(GameId::HaloCe, Vec::new(), Vec::new(), Vec::new());
    let shown = |world: &RenderWorld| packet(world, 1, frame(world, FrameDesc { stages: vec![cleared(BLACK)], ..FrameDesc::default() }));
    let (water, dry) = (level(), level());
    let left = CeCarryState { stage0_max_lod: Some(3), ..CeCarryState::default() };
    let (mut host, mut pane, mut beside) = (Host::new(gpu, 1), Pane::new(gpu), Pane::new(gpu));
    let (of_water, of_dry) = (shown(&water), shown(&dry));

    pane.store.start_from(&of_water, left);
    host.draw(&mut [(&mut pane, &of_water), (&mut beside, &of_dry)]);
    assert_eq!(pane.store.ce_carry(), left, "the next frame of the level starts from it");
    assert_eq!(beside.store.ce_carry(), CeCarryState::default(), "the level beside it does not");
    host.draw_one(&mut pane, &of_dry);
    assert_eq!(pane.store.ce_carry(), CeCarryState::default(), "nor the next one in the same view");
}

/// A stage that can never draw is reported and left out, and the rest of the
/// frame shows. Holding for it would keep the old picture up for good.
#[test]
fn a_screen_pass_that_failed_for_good_does_not_hold_the_picture() {
    let Some(gpu) = gpu_for("a failed full-screen pass") else { return };
    let world = empty_world();
    let unlisted = fragment("@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }");
    let broken = fragment("@fragment fn fs() -> @location(0) vec4<f32> { return not_declared; }");
    for (what, shader, listed) in [("a shader the frame does not list", unlisted, false), ("a shader that does not compile", broken, true)] {
        let stage = screen(StageId::Composite, &shader, None, Vec::new(), TargetRef::Ldr);
        let shaders = if listed { vec![shader] } else { Vec::new() };
        let stages = FrameDesc { stages: vec![cleared([0.0, 1.0, 0.0, 1.0]), stage], shaders, ..FrameDesc::default() };
        let packet = packet(&world, 1, frame(&world, stages));
        let (mut host, mut pane) = (Host::new(gpu, 1), Pane::new(gpu));
        let (state, _) = host.attempt(&mut [(&mut pane, &packet)]).pop().expect("one pane, one frame");
        assert_eq!(matches!(state, FrameState::Waiting(_)), listed, "{what}: it waits only while its shader may still build");
        let stats = host.draw_one(&mut pane, &packet);
        assert!(!stats.picture_held, "{what}: {stats:?}");
        assert!(matches!(&stats.errors[..], [why] if why.starts_with("Composite: ")), "{what}: {:?}", stats.errors);
        assert_eq!(pixel(&pane.picture(gpu), CENTER), bytes(GREEN), "{what}");
    }
}

// ---------------------------------------------------------------- what a view keeps

/// A shadow map whose key stands is not drawn again, even if its stage would
/// draw something else now: the key is the stage's word. After an edit no key is
/// believed, since none names the material that changed.
#[test]
fn a_kept_map_is_drawn_once_and_again_after_its_key_changes() {
    const MAP: TargetRef = TargetRef::Frame(TargetId::ShadowMap);
    let Some(gpu) = gpu_for("a kept map") else { return };
    let mut world = world(GameId::Halo3, Vec::new(), Vec::new(), vec![flat(RED, solid())]);
    let fill = fragment("@group(0) @binding(0) var<uniform> color: vec4<f32>;\n@fragment fn fs() -> @location(0) vec4<f32> { return color; }\n");
    let show = fragment(
        "@group(0) @binding(0) var shadow_map: texture_2d<f32>;\n\
         @fragment fn fs() -> @location(0) vec4<f32> { return textureLoad(shadow_map, vec2<i32>(0, 0), 0); }\n",
    );
    let (mut host, mut pane) = (Host::new(gpu, 1), Pane::new(gpu));
    let mut draw = |world: &RenderWorld, key: u64, color: [f32; 4]| {
        let map = screen(StageId::ShadowMap, &fill, Some(vec![color]), Vec::new(), MAP);
        let stages = FrameDesc {
            targets: vec![TargetDesc::sized(TargetId::ShadowMap, wgpu::TextureFormat::Rgba8Unorm, [64, 64])],
            stages: vec![
                StageDesc { keep: Some(key), content: Content::Overwrite, ..map },
                StageDesc { content: Content::Overwrite, ..screen(StageId::Composite, &show, None, vec![MAP], TargetRef::Ldr) },
            ],
            shaders: vec![Arc::clone(&fill), Arc::clone(&show)],
            ..FrameDesc::default()
        };
        let stats = host.draw_one(&mut pane, &packet(world, 1, frame(world, stages)));
        assert!(stats.errors.is_empty(), "{:?}", stats.errors);
        (pixel(&pane.picture(gpu), CENTER), stats.passes, stats.stages_skipped)
    };
    assert_eq!(draw(&world, 1, RED), (bytes(RED), 2, 0));
    assert_eq!(draw(&world, 1, GREEN), (bytes(RED), 1, 1), "the key stands");
    assert_eq!(draw(&world, 2, GREEN), (bytes(GREEN), 2, 0), "another key");
    assert_eq!(draw(&world, 2, BLUE), (bytes(GREEN), 1, 1));
    let edit = WorldEdit { materials: vec![(MaterialId(0), flat(GREEN, solid()))], ..WorldEdit::default() };
    world.edit(edit).expect("the world has the material");
    assert_eq!(draw(&world, 2, BLUE), (bytes(BLUE), 2, 0), "an edit");
}

/// Two panes of one level, drawn in the same app frames with the same material:
/// each has the exposure and the fog of its own frame, also when only the other
/// one's change.
#[test]
fn two_views_of_one_world_have_their_own_exposure_and_fog() {
    let Some(gpu) = gpu_for("two views of one world") else { return };
    let text = r"
struct Look { exposure: f32 };
struct Shown { fog: f32 };
@group(3) @binding(1) var<uniform> look: Look;
@group(3) @binding(3) var<uniform> shown: Shown;
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(look.exposure, shown.fog, 0.0, 1.0); }
";
    let material = ShaderPass::wgsl(vertex(), Some(fragment(text)), &[])
        .state(solid())
        .draw_values(
            &["exposure", "fog"],
            Arc::new(|draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>| {
                slots.set(0, UniformValue::Float(draw.frame.exposure.value));
                slots.set(1, UniformValue::Float(draw.frame.game.halo3().map_or(0.0, |view| view.fog[0][0])));
            }),
        )
        .build()
        .expect("the text has both values");
    let (mesh, transform) = box_ahead(0, 20.0, 12.0);
    let world = world(GameId::Halo3, vec![mesh], vec![place(0, transform, 0)], vec![entry(material)]);
    let of_view = |view: u64, [exposure, fog]: [f32; 2]| {
        let mut frame = frame(&world, FrameDesc { stages: vec![boxes(DrawableTags::ALL, Some(CLEAR))], ..FrameDesc::default() });
        frame.exposure.value = exposure;
        frame.game = GameView::Halo3(Box::new(Halo3View { fog: [[fog; 4]; 7], ..Halo3View::default() }));
        packet(&world, view, frame)
    };
    let (mut host, mut one, mut other) = (Host::new(gpu, 1), Pane::new(gpu), Pane::new(gpu));
    for (first, second) in [([0.2, 0.4], [0.6, 0.8]), ([0.8, 0.4], [0.6, 0.8]), ([0.8, 0.4], [0.6, 0.2])] {
        let stats = host.draw(&mut [(&mut one, &of_view(1, first)), (&mut other, &of_view(2, second))]);
        assert!(stats.iter().all(|stats| stats.errors.is_empty()), "{stats:?}");
        for (pane, [exposure, fog]) in [(&one, first), (&other, second)] {
            assert_eq!(pixel(&pane.picture(gpu), CENTER), bytes([exposure, fog, 0.0, 1.0]));
        }
    }
}

// ---------------------------------------------------------------- the work of a frame

/// Workers share the planning, the writing and the recording of a frame. Which
/// one did what shows nowhere: glass over glass has one order, whatever their
/// number.
#[test]
fn a_frame_has_the_same_bytes_on_1_2_and_8_workers() {
    /// Two stages look at each of them: enough to be shared out.
    const COUNT: u32 = 12_000;
    let Some(gpu) = gpu_for("a frame on several workers") else { return };
    let glass = |[r, g, b, _]: [f32; 4]| flat([r, g, b, 0.5], PassState::blended(BlendKey::alpha()));
    let materials = vec![flat([0.5, 0.5, 0.5, 1.0], solid()), flat([0.2, 0.2, 0.2, 1.0], solid()), glass(RED), glass(GREEN), glass(BLUE)];
    let kinds = [PartKind::Opaque, PartKind::Opaque, PartKind::Transparent, PartKind::Transparent, PartKind::Transparent];
    let meshes = (0..).zip(kinds).map(|(material, kind)| cube(MaterialId(material), kind, 0.3)).collect();
    let instances = (0..COUNT)
        .map(|i| {
            let (row, column, depth) = (i / 120, i % 120, i * 7919 % 1000);
            let at = [6.0 + depth as f32 * 0.004, (column as f32 - 59.5) * 0.12, (row as f32 - 49.5) * 0.08];
            place(i % 5, scale_translation(1.0, at), i)
        })
        .collect();
    let world = world(GameId::Halo3, meshes, instances, materials);
    let stage = |pass, order, clear| {
        let draw = DrawStage { select: Select { tags: DrawableTags::ALL, pass }, entry: ENTRY, order, ..DrawStage::default() };
        StageDesc {
            targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            clear,
            ..StageDesc::draw(StageId::PlainOpaque, draw)
        }
    };
    let stages = vec![stage(PassFilter::Opaque, DrawOrder::StateSorted, Some(CLEAR)), stage(PassFilter::Transparent, DrawOrder::BackToFront, None)];
    let packet = packet(&world, 1, frame(&world, FrameDesc { stages, ..FrameDesc::default() }));
    let drawn = [1, 2, 8].map(|workers| {
        let (mut host, mut pane) = (Host::new(gpu, workers), Pane::new(gpu));
        let stats = host.draw_one(&mut pane, &packet);
        assert!(stats.errors.is_empty(), "{:?}", stats.errors);
        assert_eq!(stats.instances, u64::from(COUNT));
        (pane.picture(gpu), stats.draws, stats.triangles)
    });
    let covered = drawn[0].0.as_chunks::<4>().0.iter().filter(|pixel| pixel[..3] != [0; 3]).count();
    assert!(covered > 10_000, "the boxes cover {covered} pixels");
    for (workers, other) in [(2, &drawn[1]), (8, &drawn[2])] {
        assert!(*other == drawn[0], "{workers} workers draw another picture");
    }
}

/// What a frame writes anew is the same for each; an edit that moves one thing
/// adds the row of that one.
#[test]
fn an_edit_of_one_slot_uploads_one_row() {
    const COUNT: u32 = 300;
    const ROW: u64 = size_of::<InstanceRow>() as u64;
    let Some(gpu) = gpu_for("an edit of one slot") else { return };
    let place_at = |slot: u32, z: f32| scale_translation(1.0, [8.0, (slot % 20) as f32 * 0.3 - 3.0, (slot / 20) as f32 * 0.3 - 2.2 + z]);
    let instances = (0..COUNT).map(|slot| place(0, place_at(slot, 0.0), slot)).collect();
    let mut world = world(GameId::Halo3, vec![cube(MaterialId(0), PartKind::Opaque, 0.2)], instances, vec![flat(RED, solid())]);
    let packet_of = |world: &RenderWorld| {
        packet(world, 1, frame(world, FrameDesc { stages: vec![boxes(DrawableTags::ALL, Some(CLEAR))], ..FrameDesc::default() }))
    };
    let (mut host, mut pane) = (Host::new(gpu, 1), Pane::new(gpu));
    let mut uploaded = |world: &RenderWorld| host.draw_one(&mut pane, &packet_of(world)).bytes_uploaded;
    uploaded(&world);
    let still = uploaded(&world);
    assert!(still < u64::from(COUNT) * ROW, "rows that stay are not written again: {still} bytes");
    assert_eq!(uploaded(&world), still);
    let edit = WorldEdit { rows: vec![RowEdit::Move { slot: 150, transform: place_at(150, 0.1) }], ..WorldEdit::default() };
    world.edit(edit).expect("the world has the slot");
    assert_eq!(uploaded(&world), still + ROW);
    assert_eq!(uploaded(&world), still, "it is there now");
}

/// A hook that copies the depth it finds into a texture of its own.
#[derive(Debug, Default)]
struct SeesTheDepth(std::sync::Mutex<Option<wgpu::Texture>>);

impl super::render_stages::FrameHook for SeesTheDepth {
    fn record(&self, cx: &mut super::render_stages::HookContext<'_>) -> Result<(), String> {
        let depth = cx.texture(TargetRef::Depth).texture.clone();
        let seen = cx.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("the depth a hook saw"),
            size: depth.size(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: depth.format(),
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        cx.encoder.copy_texture_to_texture(depth.as_image_copy(), seen.as_image_copy(), depth.size());
        *self.0.lock().unwrap() = Some(seen);
        Ok(())
    }
}

/// A hook runs between the stages it stands between, against the depth the
/// stages before it left: between a clear to 0 and a clear to 0.5 it sees 0;
/// after both, 0.5 (the control that must disagree). No error. The picture is
/// cleared last: every frame leaves its picture written.
#[test]
fn a_pass_runs_between_the_stages_it_names() {
    let Some(gpu) = gpu_for("a pass between stages") else { return };
    let world = empty_world();
    let out = SceneTargets::new(gpu, SIZE);
    let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
    let clear = |depth: f32| StageDesc {
        targets: TargetSet { depth: Some(TargetRef::Depth), ..TargetSet::default() },
        clear: Some(ClearValues { color: None, depth: Some(depth), stencil: Some(0) }),
        ..StageDesc::clear(StageId::Clear)
    };
    for (at, want) in [(1usize, 0.0f32), (2, 0.5)] {
        let hook = Arc::new(SeesTheDepth::default());
        let stage = StageDesc {
            targets: TargetSet { depth: Some(TargetRef::Depth), ..TargetSet::default() },
            depth_read_only: true,
            ..StageDesc::hook(StageId::FlareCount, Arc::clone(&hook) as Arc<dyn super::render_stages::FrameHook>)
        };
        let mut stages = vec![clear(0.0), clear(0.5)];
        stages.insert(at, stage);
        // The frame's picture is its output, and a frame must write it.
        stages.push(cleared([0.0; 4]));
        let stats = draw_until_ready(gpu, &packet(&world, 1, frame(&world, FrameDesc { stages, ..FrameDesc::default() })), &mut caches, &out);
        assert!(stats.errors.is_empty(), "{:?}", stats.errors);
        let seen = hook.0.lock().unwrap().take().expect("the hook ran");
        let depth = read_back(gpu, &seen, wgpu::TextureAspect::DepthOnly, 0, 0).expect("the depth reads back");
        let values: Vec<f32> = depth.as_chunks::<4>().0.iter().map(|v| f32::from_le_bytes(*v)).collect();
        assert!(!values.is_empty() && values.iter().all(|&value| value == want), "the hook at stage {at} saw {:?}, not {want}", &values[..values.len().min(4)]);
    }
}
