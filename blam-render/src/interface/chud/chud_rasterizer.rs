//! Drawing a [`HudScene`] with wgpu, inside a host's own render pass: each
//! widget a quad whose corners the vertex stage moves onto the virtual
//! screen, bends through the curvature and fits to the safe area (Halo 2's
//! and CE's, flat, are placed here as those games place theirs), then shades
//! with the widget's pass ([`HudPass`]).
//!
//! `prepare` writes every quad's uniforms and mesh into the view's buffers
//! and asks the renderer's shared caches ([`ResourceCaches`]) for its
//! pipelines, textures and samplers; `paint` replays the draws. The host
//! keeps one [`HudRenderer`], and each view (a tab's) has its own buffers.
//! A HUD is never drawn with widgets missing because their pipelines are
//! still being built: until they are, its view keeps its last whole frame.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Weak};

use blam_shade::interface::{BlockLifetime, TextureBinding, TextureKind, UniformBlock, ValueType};
use blam_shade::stage::ShaderId;
use blam_sim::interface::chud::chud_globals_definitions::{Curvature, Sphere};
use blam_sim::interface::chud::chud_layout::{curvature_basis, safe_area};
use blam_tags::math::{RealPoint2d, RealVector2d, RealVector3d};
use blam_tags::render_method::AlphaBlendMode;

use super::chud_draw::{Blend, HudQuad, HudScene, Look, quad_mesh};
use super::chud_shader_definitions::{BITMAPS_PASS, HUD_BLOCK_BYTES, HUD_LIFETIME, HudPass, HudVertex};
use super::chud_shaders_halo2::ShaderMap;
use crate::cache::ResourceCaches;
use crate::cache::texture_cache::{Need, TextureKey, TextureLookup};
use crate::cache::texture_table::TextureTable;
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::rasterizer::rasterizer_states::{BlendKey, PassState, PipelineDesc, PipelineKey, PipelineLayoutKey, PipelineState, StandardLayoutId, TargetSetId, VertexBufferDesc, VertexLayoutId};
use crate::rasterizer::GpuTexture;
use crate::render::views::render_view_frame::{OwnerId, ViewId};
use crate::render_methods::render_method_submit::MaterialTexture;

/// The field of view, in radians, of the sphere Halo 3's shaders are given
/// to draw a widget flat.
const FLAT_SPHERE_FOV: f32 = 0.05;

/// The HUD quad's vertex layout in the pipeline cache.
const CHUD_LAYOUT: VertexLayoutId = VertexLayoutId(0x0316);

/// A vertex: its position, its texture coordinate (held to the sprite's
/// edge where an extended border stretches) and a colour, each a 4-vector
/// so a stage reading any width of them reads its first components.
const VERTEX_FLOATS: usize = 12;
const VERTEX_BYTES: u64 = (VERTEX_FLOATS * 4) as u64;

/// One HUD view's frame: what [`HudRenderer::prepare`] draws.
#[derive(Clone, Copy)]
pub struct HudFrame<'a> {
    /// The view, unique across the windows sharing a renderer.
    pub view: ViewId,
    pub scene: &'a HudScene,
    /// The whole screen, in pixels of the target: past its edges when
    /// zoomed in.
    pub whole: Pixels,
    /// The part of it in view, in pixels.
    pub clip: Pixels,
    /// The target's size, in pixels, and its format.
    pub target: [u32; 2],
    pub format: wgpu::TextureFormat,
    /// The host's frame in this view's window, for looking up its report.
    pub frame: u64,
    /// The tab it is drawn for: what it takes from the shared caches is
    /// noted as that tab's, and let go of when the tab closes. `None`: no
    /// tab's (a test), kept.
    pub owner: Option<OwnerId>,
}

/// A pixel rectangle: left, top, width, height.
pub type Pixels = [f32; 4];

/// What was prepared for one view on one frame, even if other views drew later.
#[derive(Debug, Default)]
pub struct HudViewReport {
    /// A quad's pipeline is still being built, so this frame isn't shown:
    /// the view keeps its last whole one.
    pub pending: bool,
    /// Quads left out because their resources could not be made.
    pub errors: Vec<String>,
}

impl HudViewReport {
    /// Whether the prepared frame contains every drawable quad.
    pub fn ready(&self) -> bool {
        !self.pending && self.errors.is_empty()
    }
}

/// Maps the whole screen's clip space onto the viewport's: the scale, then
/// the offset (see `pass::HudVertex::clip`).
fn clip_fit(whole: Pixels, viewport: Pixels) -> [f32; 4] {
    let [left, top, width, height] = whole;
    let [view_left, view_top, view_width, view_height] = viewport;
    [
        width / view_width,
        height / view_height,
        (width + 2.0 * (left - view_left)) / view_width - 1.0,
        1.0 - (height + 2.0 * (top - view_top)) / view_height,
    ]
}

/// A quad's draw, as `paint` replays it.
struct Draw {
    pipeline: Arc<wgpu::RenderPipeline>,
    uniforms: Arc<wgpu::BindGroup>,
    /// Uniform offsets in binding order.
    offsets: Vec<u32>,
    textures: Arc<TextureGroup>,
    vertices: Range<u32>,
    blend_constant: Option<[f64; 4]>,
}

/// Where a frame is drawn. Its draws are laid out for it, so they can only be
/// kept for a later frame drawn in the same place.
#[derive(Clone, Copy, PartialEq)]
struct Placement {
    whole: Pixels,
    /// The part of `whole` in view and inside the target.
    viewport: Pixels,
    target: [u32; 2],
    format: wgpu::TextureFormat,
}

/// One view's buffers and its last whole frame's draws.
struct View {
    uniforms: wgpu::Buffer,
    vertices: wgpu::Buffer,
    /// The uniform bind groups over `uniforms`, by the size of the pass's own
    /// block (0 for a pass with none).
    groups: HashMap<[u32; 4], Arc<wgpu::BindGroup>>,
    draws: Vec<Draw>,
    /// Where they draw; `None` when nothing of the screen is in view.
    placement: Option<Placement>,
    last_frame: u64,
    owner: Option<OwnerId>,
    report: HudViewReport,
    picture: Option<PreparedPicture>,
    /// Passes and bind groups used by the last frame prepared, including
    /// while a pipeline is pending. The shared maps do not extend their
    /// lifetime.
    _resources: FrameResources,
}

/// Identity of an immutable draw list and the state that determines its GPU
/// bytes. The weak reference distinguishes separately built lists even after
/// the last caller lets go of the scene.
struct PreparedPicture {
    quads: Weak<[HudQuad]>,
    curvature: Curvature,
    look: Look,
    crisp: bool,
}

impl PreparedPicture {
    fn of(scene: &HudScene) -> Self {
        Self { quads: Arc::downgrade(&scene.quads), curvature: scene.curvature.clone(), look: scene.look, crisp: scene.crisp_pixels }
    }

    fn matches(&self, scene: &HudScene) -> bool {
        self.quads.ptr_eq(&Arc::downgrade(&scene.quads))
            && self.curvature == scene.curvature && self.look == scene.look && self.crisp == scene.crisp_pixels
    }
}

#[derive(Default)]
struct FrameResources {
    passes: Vec<Arc<PassEntry>>,
    textures: Vec<Arc<TextureGroup>>,
}

/// A pass as the caches know it.
struct PassGpu {
    /// What it was made from, kept so the address it goes by ([`arc_id`])
    /// isn't another pass's while it's here.
    source: Arc<HudPass>,
    ids: [ShaderId; 2],
    blocks: [u32; 4],
    uniforms: Arc<wgpu::BindGroupLayout>,
    textures: Arc<wgpu::BindGroupLayout>,
    attributes: Vec<wgpu::VertexAttribute>,
    members: Vec<Option<MemberWrite>>,
    registers: Vec<Option<MemberWrite>>,
    vertex_registers: Vec<(u32, MemberWrite, [f32; 4])>,
    point_slot: Option<u32>,
}

impl PassGpu {
    /// What a pipeline worker builds its pipeline from.
    fn desc(&self, format: wgpu::TextureFormat) -> PipelineDesc {
        PipelineDesc {
            label: "hud quad".to_owned(),
            vertex: Arc::clone(&self.source.vertex),
            fragment: Some(Arc::clone(&self.source.pixel)),
            buffers: vec![VertexBufferDesc { stride: VERTEX_BYTES, step: wgpu::VertexStepMode::Vertex, attributes: self.attributes.clone() }],
            bind_group_layouts: vec![None, Some(Arc::clone(&self.textures)), None, Some(Arc::clone(&self.uniforms))],
            color_formats: vec![Some(format)],
            ..PipelineDesc::default()
        }
    }

    fn write_members(&self, bytes: &mut [u8], starts: [usize; 4], hud: &HudVertex, quad: &HudQuad, sphere: Option<Sphere>) {
        let [basis_01, basis_23, basis_45, basis_67, mut basis_8] = hud.basis;
        basis_8[2] = 0.0;
        let sphere_rows = sphere.map_or([None; 5], |sphere| {
            // The shaders count the virtual screen up and the layout down.
            let [top_left, top_right, bottom_right, bottom_left] = sphere.basis;
            let [a, b, c, d] = [bottom_left, bottom_right, top_right, top_left]
                .map(|RealVector3d { i, j, k }| Some([i, j, k, 0.0]));
            [a, b, c, d, Some(sphere.project)]
        });
        let [a, b, c, d, e, f] = quad.scalars;
        let values = [
            hud.screen_size, hud.scale_and_offset, [1.0, 1.0, 0.0, 0.0],
            basis_01, basis_23, basis_45, basis_67, basis_8,
        ].map(Some).into_iter()
            .chain(sphere_rows)
            .chain([
                [0.0; 4], [1.0; 4], hud.transform1, hud.transform2,
                [0.0, 0.0, 1.0, 0.0], hud.texture_transform,
            ].map(Some))
            .chain(quad.colors.map(Some))
            .chain([[a, b, c, d], [e, f, 0.0, quad.alpha], [1.0; 4]].map(Some));
        for (member, value) in self.members.iter().zip(values) {
            if let (Some(member), Some(value)) = (member, value) {
                member.write(bytes, starts, value);
            }
        }
        for &(row, member, value) in &self.vertex_registers {
            let own = quad.vertex_constants.iter().find(|(register, _)| *register == row);
            member.write(bytes, starts, own.map_or(value, |(_, value)| *value));
        }
        for (register, value) in &quad.constants {
            if let Some(Some(member)) = self.registers.get(*register as usize) {
                member.write(bytes, starts, *value);
            }
        }
    }
}

/// What a texture bind group is made for: the pass, the widget's bitmap, a
/// shader's own maps, and how they are sampled.
type TextureGroupKey = ([ShaderId; 2], Option<TextureKey>, Option<usize>, Sampling);

/// A texture bind group, and what its key names by address, kept so that
/// isn't another's while it's here.
struct TextureGroup {
    group: Arc<wgpu::BindGroup>,
    _maps: Option<Arc<[ShaderMap]>>,
    pictures: Vec<Arc<GpuTexture>>,
}

/// How a quad samples its bitmaps: repeating across or clamped, and
/// magnified crisp or smooth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Sampling {
    repeats: bool,
    crisp: bool,
}

/// What identifies a pass or an image here: the `Arc` it was made from.
fn arc_id<T: ?Sized>(arc: &Arc<T>) -> usize {
    Arc::as_ptr(arc).cast::<()>() as usize
}

/// A pass made ready (or why it couldn't be). Even a failed entry holds the
/// source that its cache key names by address.
struct PassEntry {
    _source: Arc<HudPass>,
    made: Result<Arc<PassGpu>, String>,
}

/// What every HUD view shares beside the caches, with each view's buffers.
/// Like the resource caches, this belongs to one GPU device.
pub struct HudRenderer {
    /// By the `HudPass` each was made from ([`arc_id`]).
    passes: HashMap<usize, Weak<PassEntry>>,
    texture_groups: HashMap<TextureGroupKey, Weak<TextureGroup>>,
    uniform_layouts: HashMap<[u32; 4], Weak<wgpu::BindGroupLayout>>,
    white: MaterialTexture,
    views: HashMap<ViewId, View>,
    alignment: u64,
    /// What couldn't be made, for the host to say.
    notes: Vec<String>,
}

/// A bitmap drawn larger than its pixels is smoothed between them, as the
/// game draws it, or with `crisp` shows them as squares; drawn smaller, its
/// pixels are averaged through its mip levels, as the game does.
fn sampler_state(sampling: Sampling) -> SamplerState {
    let across = if sampling.repeats { wgpu::AddressMode::Repeat } else { wgpu::AddressMode::ClampToEdge };
    SamplerState {
        address: [across, wgpu::AddressMode::ClampToEdge, wgpu::AddressMode::ClampToEdge],
        filter: if sampling.crisp { Filter::TrilinearCrisp } else { Filter::Trilinear },
        anisotropy: 1,
        border: None,
        lod: [None; 2],
    }
}

/// The layout of group 3: the HUD's own block and the lifetimes its pass uses.
fn uniform_layout(gpu: &Gpu, sizes: [u32; 4]) -> Arc<wgpu::BindGroupLayout> {
    let block = |(binding, size): (u32, wgpu::BufferSize)| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: Some(size) },
        count: None,
    };
    let entries: Vec<_> = used_blocks(sizes).map(block).collect();
    Arc::new(gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("hud uniforms"), entries: &entries }))
}

fn used_blocks(sizes: [u32; 4]) -> impl Iterator<Item = (u32, wgpu::BufferSize)> {
    (0..).zip(sizes).filter_map(|(binding, size)| Some((binding, wgpu::BufferSize::new(u64::from(size))?)))
}

impl HudRenderer {
    pub fn new(gpu: &Gpu) -> Self {
        Self {
            passes: HashMap::new(),
            texture_groups: HashMap::new(),
            uniform_layouts: HashMap::new(),
            white: TextureTable::constant(TextureKind::D2, [255; 4], SamplerState::LINEAR_CLAMP),
            views: HashMap::new(),
            alignment: u64::from(gpu.limits.min_uniform_buffer_offset_alignment).max(16),
            notes: Vec::new(),
        }
    }

    /// Let go of the closed tab's views and their references to shared GPU
    /// resources. A bind group stays alive while any other view uses it.
    pub fn release(&mut self, owner: OwnerId) {
        self.views.retain(|_, view| view.owner != Some(owner));
        self.prune_unused();
    }

    /// Forget one hidden or moved view: its buffers and draws. What its tab
    /// drew with stays in the shared caches as that tab's, so a HUD that is
    /// only hidden is whole on the first frame it comes back; it goes with
    /// the tab ([`Self::release`], `ResourceCaches::release`).
    pub(crate) fn forget_view(&mut self, id: ViewId) {
        self.views.remove(&id);
        self.prune_unused();
    }

    /// Allocated capacity of the vertex and uniform buffers of all held HUD views.
    pub(crate) fn buffer_bytes(&self) -> u64 {
        self.views.values().map(|view| view.uniforms.size() + view.vertices.size()).sum()
    }

    /// Drop the passes and bind groups no view draws with any more.
    fn prune_unused(&mut self) {
        self.passes.retain(|_, entry| entry.strong_count() > 0);
        self.texture_groups.retain(|_, shared| shared.strong_count() > 0);
        self.uniform_layouts.retain(|_, layout| layout.strong_count() > 0);
    }

    /// The pass a quad draws with, shared by the views that use it.
    fn pass(&mut self, gpu: &Gpu, source: &Arc<HudPass>) -> Arc<PassEntry> {
        let entry = self.passes.entry(arc_id(source)).or_default();
        if let Some(found) = entry.upgrade() {
            return found;
        }
        let made = make_pass(gpu, &mut self.uniform_layouts, source).map(Arc::new);
        let pass = Arc::new(PassEntry { _source: Arc::clone(source), made });
        *entry = Arc::downgrade(&pass);
        pass
    }

    /// `pass`'s pipeline for `blend`, requested even if a bitmap can't upload.
    fn pipeline(caches: &ResourceCaches, pass: &Arc<PassGpu>, blend: Blend, format: wgpu::TextureFormat) -> PipelineState {
        let key = PipelineKey {
            vertex: pass.ids[0],
            fragment: Some(pass.ids[1]),
            layout: CHUD_LAYOUT,
            // A HUD's layouts follow directly from its two stages.
            bind_layout: PipelineLayoutKey::Hud { textures: StandardLayoutId(0), with_pass: pass.blocks.iter().filter(|&&size| size != 0).count() > 1 },
            targets: target_id(format),
            // Over a picture that stays opaque: some shaders leave in their
            // alpha what their blend reads, not how solid they are.
            state: PassState {
                blend: [blend_state(blend).0; 4],
                write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4],
                ..PassState::default()
            },
        };
        // The worker only builds a descriptor for a cache miss.
        let built = Arc::clone(pass);
        caches.pipelines.get_or_request_first(&key, move || built.desc(format))
    }

    /// The bind group of `pass`'s textures for `quad` (its bitmap, and a
    /// shader's own in `maps`), made the first time it is asked for.
    fn textures(
        &mut self,
        gpu: &Gpu,
        caches: &mut ResourceCaches,
        pass: &PassGpu,
        image: Option<&MaterialTexture>,
        maps: Option<&Arc<[ShaderMap]>>,
        sampling: Sampling,
    ) -> Result<Option<Arc<TextureGroup>>, String> {
        let key = (pass.ids, image.map(|image| image.key.clone()), maps.map(arc_id), sampling);
        let mut pending = false;
        let mut error = None;
        let mut pictures = Vec::with_capacity(pass.source.interface.textures.len());
        for binding in &pass.source.interface.textures {
            let slot = texture_slot(binding);
            let wanted = maps
                .and_then(|maps| maps.iter().find(|map| map.slot == slot))
                .map(|map| &map.texture)
                .or(image)
                .unwrap_or(&self.white);
            match caches.textures.get(wanted, TextureKind::D2, Need::Visible) {
                TextureLookup::Ready(ready) if ready.filterable => pictures.push(Arc::clone(&ready.texture)),
                TextureLookup::Pending | TextureLookup::Deferred | TextureLookup::OutOfMemory => pending = true,
                TextureLookup::Ready(_) | TextureLookup::Failed => {
                    error.get_or_insert_with(|| format!("texture for {} could not be sampled ({:?})", binding.name, wanted.key));
                }
            }
        }
        if let Some(error) = error {
            return Err(error);
        }
        if pending {
            return Ok(None);
        }
        if let Some(found) = self.texture_groups.get(&key).and_then(Weak::upgrade)
            && found.pictures.iter().zip(&pictures).all(|(a, b)| Arc::ptr_eq(a, b))
        {
            return Ok(Some(found));
        }
        let state = sampler_state(sampling);
        let sampler = caches.samplers.get(gpu, state);
        let point = pass.point_slot.map(|_| caches.samplers.get(gpu, SamplerState { filter: Filter::Point, ..state }));
        // A map with an addressing of its own has a sampler of its own.
        let own: Vec<_> = pass.source.interface.textures.iter().filter_map(|binding| {
            let slot = texture_slot(binding);
            let across = maps?.iter().find(|map| map.slot == slot)?.address?;
            let address = [across, across, wgpu::AddressMode::ClampToEdge];
            Some((binding.sampler_slot, caches.samplers.get(gpu, SamplerState { address, ..state })))
        }).collect();
        let sampler_of = |slot: u32| match own.iter().find(|(known, _)| *known == slot) {
            Some((_, own)) => &**own,
            None if Some(slot) == pass.point_slot => point.as_deref().unwrap_or(&sampler),
            None => &*sampler,
        };
        let group = Arc::new(TextureGroup {
            group: Arc::new(texture_group(gpu, pass, &pictures, sampler_of)),
            _maps: maps.cloned(),
            pictures,
        });
        self.texture_groups.insert(key, Arc::downgrade(&group));
        Ok(Some(group))
    }

    /// Whether all retained views prepared a complete frame. When only some
    /// views are being captured, use [`Self::report`] for those frames.
    pub fn settled(&self) -> bool {
        self.views.values().all(|view| view.report.ready())
    }

    /// The report for a particular view and frame, absent if not prepared.
    pub fn report(&self, view: ViewId, frame: u64) -> Option<&HudViewReport> {
        self.views.get(&view).filter(|view| view.last_frame == frame).map(|view| &view.report)
    }

    /// What couldn't be made since this was last asked: a pass or pipeline
    /// or a texture the device refused, whose widgets are left out.
    pub fn take_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.notes)
    }

    /// Writes `call`'s uniforms and meshes, and takes what its draws bind from
    /// `caches`. While one of its pipelines is still being built the view
    /// keeps its last whole frame, or draws nothing where it has none for the
    /// same place: never a HUD with widgets missing.
    pub fn prepare(&mut self, gpu: &Gpu, caches: &mut ResourceCaches, call: &HudFrame<'_>) {
        let whole = call.whole;
        let target = call.target.map(|side| side as f32);
        // The part of the screen in view, inside the target: a viewport
        // can't reach past it.
        let clip = call.clip;
        let left = clip[0].max(0.0);
        let top = clip[1].max(0.0);
        let right = (clip[0] + clip[2]).min(target[0]);
        let bottom = (clip[1] + clip[3]).min(target[1]);
        let viewport = (right > left && bottom > top && whole[2] > 0.0 && whole[3] > 0.0)
            .then_some([left, top, right - left, bottom - top]);
        let placement = viewport.map(|viewport| Placement { whole, viewport, target: call.target, format: call.format });
        if let Some(view) = self.views.get_mut(&call.view)
            && view.owner == call.owner && view.placement == placement
            && view.picture.as_ref().is_some_and(|picture| picture.matches(call.scene))
        {
            view.last_frame = call.frame;
            return;
        }
        let mut prepared = Prepared::default();
        if let Some(viewport) = viewport {
            self.plan(gpu, caches, call, viewport, &mut prepared);
        }
        let Prepared { uniforms, vertices, draws, report, resources } = prepared;
        let old = self.views.get(&call.view).filter(|view| view.owner == call.owner);
        self.notes.extend(report.errors.iter().filter(|error| old.is_none_or(|old| !old.report.errors.contains(error))).cloned());
        let keeps_last = old.is_some_and(|old| old.placement == placement);
        let pending = report.pending;
        // A pending frame writes neither buffer: the last whole frame's draws
        // read them.
        let sizes = if pending { [0; 2] } else { [uniforms.len() as u64, (vertices.len() * 4) as u64] };
        let view = self.view(gpu, call.view, sizes[0], sizes[1]);
        view.last_frame = call.frame;
        view.owner = call.owner;
        view.placement = placement;
        view.picture = report.ready().then(|| PreparedPicture::of(call.scene));
        view.report = report;
        view._resources = resources;
        if pending {
            if !keeps_last {
                view.draws.clear();
            }
            self.prune_unused();
            return;
        }
        if !uniforms.is_empty() {
            gpu.queue.write_buffer(&view.uniforms, 0, &uniforms);
        }
        if !vertices.is_empty() {
            let bytes: Vec<u8> = vertices.iter().flat_map(|value| value.to_ne_bytes()).collect();
            gpu.queue.write_buffer(&view.vertices, 0, &bytes);
        }
        // The uniform bind groups, over this view's buffer.
        let Some(view) = self.views.get_mut(&call.view) else { return };
        let (groups, buffer) = (&mut view.groups, &view.uniforms);
        view.draws = draws
            .into_iter()
            .map(|plan| Draw {
                pipeline: plan.pipeline,
                uniforms: Arc::clone(
                    groups.entry(plan.blocks).or_insert_with(|| Arc::new(uniform_group(gpu, &plan.uniform_layout, plan.blocks, buffer))),
                ),
                offsets: plan.offsets,
                textures: plan.textures,
                vertices: plan.vertices,
                blend_constant: plan.blend_constant,
            })
            .collect();
        self.prune_unused();
    }

    /// The view's buffers, grown to hold `uniforms` and `vertices` bytes.
    fn view(&mut self, gpu: &Gpu, id: ViewId, uniforms: u64, vertices: u64) -> &mut View {
        let buffer = |label, size: u64, usage| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(256).next_power_of_two(),
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let view = self.views.entry(id).or_insert_with(|| View {
            uniforms: buffer("hud uniforms", uniforms, wgpu::BufferUsages::UNIFORM),
            vertices: buffer("hud vertices", vertices, wgpu::BufferUsages::VERTEX),
            groups: HashMap::new(),
            draws: Vec::new(),
            placement: None,
            last_frame: 0,
            owner: None,
            report: HudViewReport::default(),
            picture: None,
            _resources: FrameResources::default(),
        });
        if view.uniforms.size() < uniforms {
            view.uniforms = buffer("hud uniforms", uniforms, wgpu::BufferUsages::UNIFORM);
            view.groups.clear();
        }
        if view.vertices.size() < vertices {
            view.vertices = buffer("hud vertices", vertices, wgpu::BufferUsages::VERTEX);
        }
        view
    }

    /// Each quad's uniforms and mesh, and what its draw binds.
    fn plan(
        &mut self,
        gpu: &Gpu,
        caches: &mut ResourceCaches,
        call: &HudFrame<'_>,
        viewport: Pixels,
        prepared: &mut Prepared,
    ) {
        let Prepared { uniforms, vertices, draws, report, resources } = prepared;
        let whole = call.whole;
        let scene = call.scene;
        let screen = RealVector2d { i: whole[2], j: whole[3] };
        let area = safe_area(screen, &scene.curvature);
        let (area_width, area_height) = (area.x1 - area.x0, area.y1 - area.y0);
        let virtual_size = scene.curvature.virtual_size;
        let screen_size = [screen.i, screen.j, virtual_size.i, virtual_size.j];
        let bent = curvature_basis(&scene.curvature.points);
        let flat = curvature_basis(&Curvature::flat().points);
        // Halo 3's shaders bend by its sphere; flat, by one narrow enough that
        // it bends under a fifth of a pixel at the screen's edges. Not much
        // narrower: the shaders turn between its corners by `acos` of their dot
        // product about their cross product, and corners a thousandth of a
        // radian apart left both to rounding, turning sprites askew.
        let sphere = scene.curvature.sphere;
        let flat_sphere = Sphere::of(FLAT_SPHERE_FOV, 1.0, 0.0, RealVector2d::ONE);
        let clip = clip_fit(whole, viewport);
        for quad in scene.quads.iter() {
            let [transform1, transform2] = quad.transform.rows().map(|[across, down, at]| [across, down, 0.0, at]);
            let widget = |why: &str| format!("HUD collection {}, widget {}: {why}", quad.collection, quad.widget);
            let (key, source) = match (scene.look, &quad.shader) {
                (Look::Game, Some((file, pass))) => (file.as_str(), pass),
                (Look::Game, None) => continue,
                (Look::Bitmaps, _) => ("<bitmaps>", &*BITMAPS_PASS),
            };
            let is_bitmaps = Arc::ptr_eq(source, &BITMAPS_PASS);
            let entry = self.pass(gpu, source);
            let pass = match &entry.made {
                Ok(pass) => Arc::clone(pass),
                Err(why) => {
                    report.errors.push(widget(&format!("{key} pass: {why}")));
                    resources.passes.push(entry);
                    continue;
                }
            };
            resources.passes.push(entry);
            // Both asked for at once, so one is ready by the other.
            let pipeline = match Self::pipeline(caches, &pass, quad.blend, call.format) {
                PipelineState::Ready(pipeline) => Some(pipeline),
                PipelineState::Pending => {
                    report.pending = true;
                    None
                }
                PipelineState::Failed(why) => {
                    report.errors.push(widget(&format!("{key} pipeline ({:?}): {why}", quad.blend)));
                    None
                }
            };
            let maps = quad.maps.as_ref().filter(|_| !is_bitmaps);
            let sampling = Sampling { repeats: quad.wraps, crisp: scene.crisp_pixels };
            let textures = match self.textures(gpu, caches, &pass, quad.texture.as_ref(), maps, sampling) {
                Ok(Some(textures)) => {
                    resources.textures.push(Arc::clone(&textures));
                    textures
                }
                Ok(None) => {
                    report.pending = true;
                    continue;
                }
                Err(why) => {
                    report.errors.push(widget(&format!("{key} textures: {why}")));
                    continue;
                }
            };
            let Some(pipeline) = pipeline else {
                continue;
            };
            let mesh = quad_mesh(&quad.transform, virtual_size, quad.flat, quad.extend);
            if mesh.is_empty() {
                continue;
            }
            let mut offsets = Vec::with_capacity(4);
            let mut starts = [0; 4];
            for (binding, size) in used_blocks(pass.blocks) {
                let at = align(uniforms, self.alignment);
                starts[binding as usize] = at;
                offsets.push(at as u32);
                uniforms.resize(at + size.get() as usize, 0);
            }
            let basis = if quad.flat { &flat } else { &bent };
            let hud = HudVertex {
                clip,
                screen_size,
                scale_and_offset: [area.x0, area_width * 0.5, area.y0, area_height * 0.5],
                transform1,
                transform2,
                texture_transform: quad.image.as_ref().map_or([1.0, 1.0, 0.0, 0.0], |image| image.uv),
                basis: [
                    [basis[0][0], basis[0][1], basis[1][0], basis[1][1]],
                    [basis[2][0], basis[2][1], basis[3][0], basis[3][1]],
                    [basis[4][0], basis[4][1], basis[5][0], basis[5][1]],
                    [basis[6][0], basis[6][1], basis[7][0], basis[7][1]],
                    [basis[8][0], basis[8][1], quad.alpha, 0.0],
                ],
            };
            if !is_bitmaps {
                pass.write_members(uniforms, starts, &hud, quad, sphere.map(|sphere| if quad.flat { flat_sphere } else { sphere }));
            }
            let hud_at = starts[HUD_LIFETIME as usize];
            uniforms[hud_at..hud_at + HUD_BLOCK_BYTES as usize].copy_from_slice(&hud.bytes());
            let first = (vertices.len() / VERTEX_FLOATS) as u32;
            let held = |point: &RealPoint2d| [point.x.clamp(0.0, 1.0), point.y.clamp(0.0, 1.0)];
            if source.placed {
                let [scale_x, scale_y, left, top] = hud.texture_transform;
                vertices.extend(mesh.iter().flat_map(|point| {
                    let at = quad.transform.apply(*point);
                    let x = (area.x0 + area_width * at.x / virtual_size.i) / screen.i;
                    let y = (area.y0 + area_height * at.y / virtual_size.j) / screen.j;
                    let [u, v] = held(point);
                    let [red, green, blue, opacity] = quad.vertex_color;
                    [2.0 * x - 1.0, 1.0 - 2.0 * y, 0.0, 1.0, u * scale_x + left, v * scale_y + top, 0.0, 1.0, red, green, blue, opacity]
                }));
            } else {
                vertices.extend(mesh.iter().flat_map(|point| {
                    let [u, v] = held(point);
                    [point.x, point.y, 0.0, 1.0, u, v, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
                }));
            }
            let last = (vertices.len() / VERTEX_FLOATS) as u32;
            draws.push(Planned {
                blocks: pass.blocks,
                uniform_layout: Arc::clone(&pass.uniforms),
                pipeline,
                offsets,
                textures,
                vertices: first..last,
                blend_constant: blend_state(quad.blend).1,
            });
        }
    }

    /// Replays `view`'s last whole frame into `render_pass`.
    pub fn paint(&self, view: ViewId, render_pass: &mut wgpu::RenderPass<'_>) {
        let Some(view) = self.views.get(&view) else {
            return;
        };
        let Some(Placement { viewport: [left, top, width, height], .. }) = view.placement else {
            return;
        };
        render_pass.set_viewport(left, top, width, height, 0.0, 1.0);
        render_pass.set_vertex_buffer(0, view.vertices.slice(..));
        for draw in &view.draws {
            render_pass.set_pipeline(&draw.pipeline);
            render_pass.set_bind_group(3, Some(draw.uniforms.as_ref()), &draw.offsets);
            render_pass.set_bind_group(1, Some(draw.textures.group.as_ref()), &[]);
            if let Some([r, g, b, a]) = draw.blend_constant {
                render_pass.set_blend_constant(wgpu::Color { r, g, b, a });
            }
            render_pass.draw(draw.vertices.clone(), 0..1);
        }
    }
}

#[derive(Default)]
struct Prepared {
    uniforms: Vec<u8>,
    vertices: Vec<f32>,
    draws: Vec<Planned>,
    report: HudViewReport,
    resources: FrameResources,
}

/// A draw `plan` worked out, before its uniform bind group.
struct Planned {
    blocks: [u32; 4],
    uniform_layout: Arc<wgpu::BindGroupLayout>,
    pipeline: Arc<wgpu::RenderPipeline>,
    offsets: Vec<u32>,
    textures: Arc<TextureGroup>,
    vertices: Range<u32>,
    blend_constant: Option<[f64; 4]>,
}

/// Pads `bytes` to the next multiple of `alignment`, returning that offset.
fn align(bytes: &mut Vec<u8>, alignment: u64) -> usize {
    let at = (bytes.len() as u64).div_ceil(alignment) * alignment;
    bytes.resize(at as usize, 0);
    at as usize
}

/// Constant slots, in the order the HUD writes them.
const MEMBERS: [&str; 28] = [
    "chud_screen_size",
    "chud_screen_scale_and_offset",
    "chud_screenshot_info",
    "chud_basis_01",
    "chud_basis_23",
    "chud_basis_45",
    "chud_basis_67",
    "chud_basis_8",
    "chud_basis_0",
    "chud_basis_1",
    "chud_basis_2",
    "chud_basis_3",
    "chud_project_scale_and_offset",
    "chud_widget_offset",
    "chud_widget_mirror",
    "chud_widget_transform1",
    "chud_widget_transform2",
    "chud_widget_transform3",
    "chud_texture_transform",
    "chud_color_output_A",
    "chud_color_output_B",
    "chud_color_output_C",
    "chud_color_output_D",
    "chud_color_output_E",
    "chud_color_output_F",
    "chud_scalar_output_ABCD",
    "chud_scalar_output_EF",
    "g_exposure",
];

/// A prepared location in one of the pass's blocks.
#[derive(Clone, Copy)]
struct MemberWrite {
    block: usize,
    offset: usize,
    ty: ValueType,
}

impl MemberWrite {
    fn find(blocks: &[Option<UniformBlock>; 4], name: &str, array: Option<(&str, u32)>) -> Option<Self> {
        blocks.iter().enumerate().find_map(|(block, row)| {
            let members = &row.as_ref()?.members;
            let (member, offset) = members.iter().find(|member| member.name == name).map(|member| (member, member.offset)).or_else(|| {
                let (array, index) = array?;
                let member = members.iter().find(|member| member.name == array && member.count > index)?;
                Some((member, member.offset + index * member.stride))
            })?;
            Some(Self { block, offset: offset as usize, ty: member.ty })
        })
    }

    fn write(self, bytes: &mut [u8], starts: [usize; 4], value: [f32; 4]) {
        let components = match self.ty {
            ValueType::Float | ValueType::Int | ValueType::UInt => 1,
            ValueType::Vec2 | ValueType::IVec2 | ValueType::UVec2 => 2,
            ValueType::Vec3 | ValueType::IVec3 | ValueType::UVec3 => 3,
            ValueType::Vec4 | ValueType::IVec4 | ValueType::UVec4 => 4,
            ValueType::Mat3 | ValueType::Mat4 | ValueType::Mat4x3 => return,
        };
        let mut at = starts[self.block] + self.offset;
        for component in value.into_iter().take(components) {
            let word = match self.ty {
                ValueType::Int | ValueType::IVec2 | ValueType::IVec3 | ValueType::IVec4 => (component as i32).to_le_bytes(),
                ValueType::UInt | ValueType::UVec2 | ValueType::UVec3 | ValueType::UVec4 => (component as u32).to_le_bytes(),
                _ => component.to_le_bytes(),
            };
            if let Some(slot) = bytes.get_mut(at..at + 4) {
                slot.copy_from_slice(&word);
            }
            at += 4;
        }
    }
}

/// A Halo 2 stage names its sampler by register (`s1`).
fn texture_slot(texture: &TextureBinding) -> u32 {
    texture.name.strip_prefix('s').and_then(|slot| slot.parse().ok()).unwrap_or(texture.sampler_slot)
}

/// The widget's bitmap on every texture the pass has, but where a shader's
/// own bitmap (`maps`) sits on the texture's sampler slot, and `sampler_of`
/// each sampler slot.
fn texture_group<'a>(
    gpu: &Gpu,
    pass: &PassGpu,
    pictures: &[Arc<GpuTexture>],
    sampler_of: impl Fn(u32) -> &'a wgpu::Sampler,
) -> wgpu::BindGroup {
    let interface = &pass.source.interface;
    let entries: Vec<wgpu::BindGroupEntry> = interface
        .textures
        .iter()
        .zip(pictures)
        .map(|(texture, shown)| {
            wgpu::BindGroupEntry { binding: texture.binding, resource: wgpu::BindingResource::TextureView(&shown.view) }
        })
        .chain(
            interface.samplers.iter().map(|slot| wgpu::BindGroupEntry {
                binding: slot.binding,
                resource: wgpu::BindingResource::Sampler(sampler_of(slot.slot)),
            }),
        )
        .collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("hud textures"), layout: &pass.textures, entries: &entries })
}

/// The HUD and its pass's blocks over a view's uniform buffer.
fn uniform_group(gpu: &Gpu, layout: &wgpu::BindGroupLayout, sizes: [u32; 4], buffer: &wgpu::Buffer) -> wgpu::BindGroup {
    let entries: Vec<_> = used_blocks(sizes).map(|(binding, size)| wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: 0, size: Some(size) }),
    }).collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("hud uniforms"), layout, entries: &entries })
}

/// A target of `format` alone, as the pipeline cache keys it.
fn target_id(format: wgpu::TextureFormat) -> TargetSetId {
    use std::hash::{Hash as _, Hasher as _};
    let mut hasher = std::hash::DefaultHasher::new();
    format.hash(&mut hasher);
    TargetSetId(hasher.finish() as u32)
}

/// The vertex attribute a stage input of `semantic` and `ty` reads.
fn attribute(semantic: &str, location: u32, ty: ValueType) -> Result<wgpu::VertexAttribute, String> {
    let offset = if semantic.starts_with("POSITION") {
        0
    } else if semantic.starts_with("TEXCOORD") {
        16
    } else {
        32
    };
    let format = match ty {
        ValueType::Float => wgpu::VertexFormat::Float32,
        ValueType::Vec2 => wgpu::VertexFormat::Float32x2,
        ValueType::Vec3 => wgpu::VertexFormat::Float32x3,
        ValueType::Vec4 => wgpu::VertexFormat::Float32x4,
        other => return Err(format!("a vertex input {semantic} of {other:?}")),
    };
    Ok(wgpu::VertexAttribute { format, offset, shader_location: location })
}

fn make_pass(gpu: &Gpu, uniforms: &mut HashMap<[u32; 4], Weak<wgpu::BindGroupLayout>>, source: &Arc<HudPass>) -> Result<PassGpu, String> {
    let interface = &source.interface;
    if !interface.buffers.is_empty() {
        return Err("a HUD pass reading storage buffers".to_owned());
    }
    if let Some(texture) = interface.textures.iter().find(|texture| texture.kind != TextureKind::D2) {
        return Err(format!("a {:?} texture, {}", texture.kind, texture.name));
    }
    let attributes =
        interface.attributes.iter().map(|input| attribute(&input.semantic, input.location, input.ty)).collect::<Result<Vec<_>, _>>()?;
    let bindings: Vec<_> = interface.textures.iter().map(|texture| wgpu::BindGroupLayoutEntry {
        binding: texture.binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
        count: None,
    }).chain(interface.samplers.iter().map(|sampler| wgpu::BindGroupLayoutEntry {
        binding: sampler.binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    })).collect();
    let textures = Arc::new(gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("hud textures"), entries: &bindings }));
    let mut blocks = BlockLifetime::ALL.map(|lifetime| interface.block(lifetime).map_or(0, |block| block.size));
    blocks[HUD_LIFETIME as usize] = HUD_BLOCK_BYTES as u32;
    let known_layout = uniforms.entry(blocks).or_default();
    let uniforms = known_layout.upgrade().unwrap_or_else(|| {
        let layout = uniform_layout(gpu, blocks);
        *known_layout = Arc::downgrade(&layout);
        layout
    });
    let members = MEMBERS.iter().map(|name| MemberWrite::find(&interface.blocks, name, None)).collect();
    let registers = (0..224).map(|i| MemberWrite::find(&interface.blocks, &format!("c{i}"), Some(("c", i)))).collect();
    let point_slot = source.point_sampled.and_then(|register| {
        interface.textures.iter().find(|texture| texture_slot(texture) == register).map(|texture| texture.sampler_slot)
    });
    let vertex_registers = source.vertex_registers.iter().filter_map(|&(i, value)| {
        let name = blam_shade::link_dx9::VERTEX_BANK;
        Some((i, MemberWrite::find(&interface.blocks, &format!("{name}{i}"), Some((name, i)))?, value))
    }).collect();
    Ok(PassGpu {
        source: Arc::clone(source),
        ids: [source.vertex.id(), source.pixel.id()],
        blocks,
        uniforms,
        textures,
        attributes,
        members,
        registers,
        vertex_registers,
        point_slot,
    })
}

/// How `blend` mixes a quad over what is under it.
fn blend_state(blend: Blend) -> (BlendKey, Option<[f64; 4]>) {
    match blend {
        Blend::Opaque => (BlendKey::NONE, None),
        // Halo 2's, as the engine turns a D3D9 blend into wgpu's.
        Blend::Dx9(blend) => crate::render_methods::dx9_material::blend_state(Some(blend)),
        Blend::Gen3(mode) => (BlendKey::new(gen3_blend_state(mode)), None),
    }
}

/// A gen3 `render_blend_mode` as wgpu's state, as the render methods set
/// it, with the two a HUD can name that no render method bakes.
fn gen3_blend_state(mode: AlphaBlendMode) -> Option<wgpu::BlendState> {
    let both = |operation| {
        let one = wgpu::BlendFactor::One;
        let component = wgpu::BlendComponent { src_factor: one, dst_factor: one, operation };
        Some(wgpu::BlendState { color: component, alpha: component })
    };
    match mode {
        AlphaBlendMode::Minimum => both(wgpu::BlendOperation::Min),
        AlphaBlendMode::RevSubtract => both(wgpu::BlendOperation::ReverseSubtract),
        mode => crate::render_methods::gen3_entries::blend_state(mode),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::bitmaps::bitmap_images::{ImageTexels, MadeImage};
    use blam_sim::interface::chud::chud_bitmaps::{WidgetBitmap, WidgetImage};
    use blam_sim::tag_files::test_kits::documents;
    use blam_tags::game::GameId;
    use blam_tags::math::matrix_math::RealAffine2d;
    use crate::cache::Budget;
    use crate::cache::texture_cache::TextureCache;
    use crate::harness::device::own_gpu_for;
    use crate::rasterizer::rasterizer::block_on;

    const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

    fn bitmap(width: u32, color: [u8; 4]) -> WidgetImage {
        WidgetImage {
            bitmap: WidgetBitmap::Text(Arc::new(MadeImage::flat(width, 1, ImageTexels::Linear, color.repeat(width as usize)))),
            uv: [1.0, 1.0, 0.0, 0.0],
            size: RealVector2d::ONE,
            reach: RealVector2d::ONE,
            meter_rounds: None,
        }
    }

    fn scene(images: impl IntoIterator<Item = WidgetImage>) -> HudScene {
        let textures = TextureTable::new(documents(GameId::Halo3, Vec::new()));
        HudScene {
            quads: images.into_iter().enumerate().map(|(widget, image)| {
                let texture = match &image.bitmap {
                    WidgetBitmap::Text(pixels) => Some(textures.made(pixels, SamplerState::LINEAR_CLAMP)),
                    WidgetBitmap::Tag { .. } => None,
                };
                HudQuad {
                collection: 0,
                widget,
                shader: None,
                image: Some(image),
                texture,
                transform: RealAffine2d {
                    across: [100.0, 0.0].into(),
                    down: [0.0, 100.0].into(),
                    position: [10.0, 10.0].into(),
                },
                origin: RealPoint2d::ZERO,
                share: RealVector2d::ONE,
                alpha: 1.0,
                colors: [[1.0; 4]; 6],
                scalars: [0.0; 6],
                blend: Blend::Opaque,
                constants: Vec::new(),
                vertex_constants: Vec::new(),
                vertex_color: [1.0; 4],
                maps: None,
                flat: true,
                wraps: false,
                extend: [[false; 2]; 2],
                }
            }).collect(),
            curvature: Curvature::flat(),
            background: [0.0; 3],
            look: Look::Bitmaps,
            moving: false,
            crisp_pixels: false,
        }
    }

    fn frame(scene: &HudScene, view: u64, owner: u64, frame: u64) -> HudFrame<'_> {
        let whole = [0.0, 0.0, 64.0, 64.0];
        HudFrame { view: ViewId(view), scene, whole, clip: whole, target: [64, 64], format: FORMAT, frame, owner: Some(OwnerId(owner)) }
    }

    fn prepare(renderer: &mut HudRenderer, gpu: &Gpu, caches: &mut ResourceCaches, frame: HudFrame<'_>) {
        caches.set_owner(frame.owner);
        renderer.prepare(gpu, caches, &frame);
        caches.set_owner(None);
    }

    fn caches_for(gpu: &Gpu) -> ResourceCaches {
        let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
        caches.textures = TextureCache::new(gpu, 0);
        caches
    }

    /// The whole screen's clip space lands on the viewport: its corners on
    /// the screen's own pixels, wherever the viewport cuts it.
    #[test]
    fn the_clip_fit_lands_the_whole_screen_on_its_pixels() {
        let whole = [-100.0, 50.0, 800.0, 400.0];
        let viewport = [0.0, 60.0, 500.0, 300.0];
        let [scale_x, scale_y, offset_x, offset_y] = clip_fit(whole, viewport);
        // The screen's left edge (NDC -1) at pixel -100; its top (NDC +1) at 50.
        let to_pixel_x = |x: f32| viewport[0] + (x * scale_x + offset_x + 1.0) * 0.5 * viewport[2];
        let to_pixel_y = |y: f32| viewport[1] + (1.0 - (y * scale_y + offset_y)) * 0.5 * viewport[3];
        assert!((to_pixel_x(-1.0) - -100.0).abs() < 1e-3);
        assert!((to_pixel_x(1.0) - 700.0).abs() < 1e-3);
        assert!((to_pixel_y(1.0) - 50.0).abs() < 1e-3);
        assert!((to_pixel_y(-1.0) - 450.0).abs() < 1e-3);
    }

    #[test]
    fn hud_views_release_their_own_resources_across_window_frames() {
        let Some(gpu) = own_gpu_for("hud_views_release_their_own_resources_across_window_frames") else { return };
        let mut caches = caches_for(&gpu);
        let mut renderer = HudRenderer::new(&gpu);
        let shared = bitmap(2, [255, 0, 0, 255]);
        let root = scene([shared.clone(), bitmap(2, [0, 255, 0, 255])]);
        let child = scene([shared]);

        prepare(&mut renderer, &gpu, &mut caches, frame(&root, 1, 10, 10_000));
        caches.pipelines.wait_idle();
        prepare(&mut renderer, &gpu, &mut caches, frame(&child, 2, 20, 1));
        prepare(&mut renderer, &gpu, &mut caches, frame(&root, 1, 10, 10_001));
        assert!(renderer.report(ViewId(1), 10_001).unwrap().ready());
        assert!(renderer.report(ViewId(2), 1).unwrap().ready(), "the older window cannot expire the new window's view");

        let root_groups = &renderer.views[&ViewId(1)]._resources.textures;
        let shared_group = Arc::downgrade(&root_groups[0]);
        let private_group = Arc::downgrade(&root_groups[1]);
        let shared_picture = Arc::downgrade(&root_groups[0].pictures[0]);
        let private_picture = Arc::downgrade(&root_groups[1].pictures[0]);
        assert!(Arc::ptr_eq(&root_groups[0], &renderer.views[&ViewId(2)]._resources.textures[0]));

        // A move can create another view of the same owner before the old
        // view is retired. The owner is still live in the other window.
        prepare(&mut renderer, &gpu, &mut caches, frame(&root, 3, 10, 1));
        renderer.forget_view(ViewId(1));
        assert!(renderer.report(ViewId(1), 10_001).is_none());
        assert!(renderer.report(ViewId(3), 1).unwrap().ready());

        renderer.release(OwnerId(10));
        caches.release(OwnerId(10));
        assert!(private_group.upgrade().is_none());
        assert!(private_picture.upgrade().is_none());
        assert!(shared_picture.upgrade().is_some());
        assert!(renderer.report(ViewId(2), 1).unwrap().ready());
        prepare(&mut renderer, &gpu, &mut caches, frame(&child, 2, 20, 2));
        assert!(shared_group.ptr_eq(&Arc::downgrade(&renderer.views[&ViewId(2)]._resources.textures[0])));

        // Its last view hidden, the tab still claims what it drew with: it
        // comes back, under a new view, whole on its first frame.
        renderer.forget_view(ViewId(2));
        assert!(shared_group.upgrade().is_none());
        assert!(renderer.views.is_empty());
        assert!(shared_picture.upgrade().is_some(), "a hidden tab keeps its claim on the shared caches");
        prepare(&mut renderer, &gpu, &mut caches, frame(&child, 4, 20, 3));
        assert!(renderer.report(ViewId(4), 3).unwrap().ready(), "a HUD that was only hidden comes back whole");
        assert_eq!(renderer.views[&ViewId(4)].draws.len(), 1);
        assert!(shared_picture.ptr_eq(&Arc::downgrade(&renderer.views[&ViewId(4)]._resources.textures[0].pictures[0])));

        // The tab closed, hidden or not, all it held goes.
        renderer.forget_view(ViewId(4));
        renderer.release(OwnerId(20));
        caches.release(OwnerId(20));
        assert!(shared_picture.upgrade().is_none());
        assert!(caches.pipelines.is_empty());
        assert!(renderer.passes.is_empty());
        assert!(renderer.texture_groups.is_empty());
        assert!(renderer.views.is_empty());
    }

    /// A HUD that needs a pipeline not yet built keeps the last whole frame
    /// it drew in the same place, and draws nothing in another.
    #[test]
    fn an_unfinished_hud_is_never_drawn_in_part() {
        let Some(gpu) = own_gpu_for("an_unfinished_hud_is_never_drawn_in_part") else { return };
        let mut caches = caches_for(&gpu);
        let mut renderer = HudRenderer::new(&gpu);
        let first = scene([bitmap(2, [255; 4])]);
        prepare(&mut renderer, &gpu, &mut caches, frame(&first, 1, 10, 1));
        assert!(renderer.views[&ViewId(1)].draws.is_empty(), "nothing whole to show yet");
        caches.pipelines.wait_idle();
        prepare(&mut renderer, &gpu, &mut caches, frame(&first, 1, 10, 2));
        let whole = Arc::clone(&renderer.views[&ViewId(1)].draws[0].textures);

        // Each new blend is a pipeline of its own, so its first frame waits.
        let with_blend = |mode| {
            let mut scene = scene([bitmap(2, [255, 0, 0, 255]), bitmap(2, [0, 255, 0, 255])]);
            Arc::make_mut(&mut scene.quads)[1].blend = Blend::Gen3(mode);
            scene
        };
        let second = with_blend(AlphaBlendMode::Minimum);
        prepare(&mut renderer, &gpu, &mut caches, frame(&second, 1, 10, 3));
        assert!(renderer.report(ViewId(1), 3).unwrap().pending);
        let [kept] = &renderer.views[&ViewId(1)].draws[..] else { panic!("the last whole frame stays") };
        assert!(Arc::ptr_eq(&kept.textures, &whole));

        let third = with_blend(AlphaBlendMode::RevSubtract);
        let mut moved = frame(&third, 1, 10, 4);
        moved.whole = [8.0, 0.0, 64.0, 64.0];
        prepare(&mut renderer, &gpu, &mut caches, moved);
        assert!(renderer.report(ViewId(1), 4).unwrap().pending);
        assert!(renderer.views[&ViewId(1)].draws.is_empty(), "the kept frame was laid out for another place");

        caches.pipelines.wait_idle();
        prepare(&mut renderer, &gpu, &mut caches, moved);
        assert!(renderer.report(ViewId(1), 4).unwrap().ready());
        assert_eq!(renderer.views[&ViewId(1)].draws.len(), 2);
    }

    /// An edited HUD's old texture bindings go with the last frame that drew
    /// them. The texture cache itself retains the images under its budget.
    #[test]
    fn a_replaced_bind_group_goes_with_the_last_frame_that_drew_it() {
        let Some(gpu) = own_gpu_for("a_replaced_bind_group_goes_with_the_last_frame_that_drew_it") else { return };
        let mut caches = caches_for(&gpu);
        let mut renderer = HudRenderer::new(&gpu);
        let [kept, old, new] = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]].map(|color| bitmap(2, color));
        let before = scene([kept.clone(), old.clone()]);
        let after = scene([kept, new]);
        let beside = scene([old]);

        prepare(&mut renderer, &gpu, &mut caches, frame(&before, 1, 10, 1));
        caches.pipelines.wait_idle();
        prepare(&mut renderer, &gpu, &mut caches, frame(&before, 1, 10, 1));
        prepare(&mut renderer, &gpu, &mut caches, frame(&beside, 2, 20, 1));
        let [kept_group, old_group] = [0, 1].map(|quad| Arc::downgrade(&renderer.views[&ViewId(1)]._resources.textures[quad]));

        prepare(&mut renderer, &gpu, &mut caches, frame(&after, 1, 10, 2));
        let new_group = Arc::downgrade(&renderer.views[&ViewId(1)]._resources.textures[1]);
        assert!(kept_group.upgrade().is_some() && new_group.upgrade().is_some());
        assert!(old_group.upgrade().is_some(), "the other view still draws it");

        prepare(&mut renderer, &gpu, &mut caches, frame(&after, 2, 20, 2));
        assert!(old_group.upgrade().is_none());
        assert!(kept_group.upgrade().is_some() && new_group.upgrade().is_some());
    }

    #[test]
    fn a_later_hud_does_not_settle_an_earlier_pending_frame() {
        let Some(gpu) = own_gpu_for("a_later_hud_does_not_settle_an_earlier_pending_frame") else { return };
        let mut caches = caches_for(&gpu);
        let mut renderer = HudRenderer::new(&gpu);
        let scene = scene([bitmap(2, [255; 4])]);
        prepare(&mut renderer, &gpu, &mut caches, frame(&scene, 1, 10, 8));
        assert!(renderer.report(ViewId(1), 8).unwrap().pending);
        assert!(renderer.views[&ViewId(1)].draws.is_empty());
        caches.pipelines.wait_idle();

        prepare(&mut renderer, &gpu, &mut caches, frame(&scene, 2, 20, 1));
        assert!(renderer.report(ViewId(2), 1).unwrap().ready());
        assert!(renderer.report(ViewId(1), 8).unwrap().pending);
        assert!(!renderer.settled());

        prepare(&mut renderer, &gpu, &mut caches, frame(&scene, 1, 10, 9));
        assert!(renderer.report(ViewId(1), 8).is_none());
        assert!(renderer.report(ViewId(1), 9).unwrap().ready());
        assert_eq!(renderer.views[&ViewId(1)].draws.len(), 1);
        assert!(renderer.settled());
    }

    #[test]
    fn a_hud_upload_failure_is_reported_and_does_not_survive_a_new_device() {
        // It makes its own restricted device, but skips where the others do.
        if own_gpu_for("a_hud_upload_failure_is_reported_and_does_not_survive_a_new_device").is_none() {
            return;
        }
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).expect("the adapter found above");
        let mut restricted = Gpu::device_descriptor(&adapter);
        restricted.required_limits.max_texture_dimension_2d = 64;
        let (device, queue) = block_on(adapter.request_device(&restricted)).expect("restricted device");
        let gpu = Gpu::from_host(device, queue, &adapter);
        let mut caches = caches_for(&gpu);
        let mut renderer = HudRenderer::new(&gpu);
        let scene = scene([bitmap(128, [255, 0, 0, 255]), bitmap(2, [0, 255, 0, 255])]);

        prepare(&mut renderer, &gpu, &mut caches, frame(&scene, 1, 10, 1));
        caches.pipelines.wait_idle();
        let notes = renderer.take_notes();
        let [error] = &notes[..] else { panic!("expected one upload error: {notes:?}") };
        assert!(error.contains("widget 0") && error.contains("could not be sampled"), "{error}");
        prepare(&mut renderer, &gpu, &mut caches, frame(&scene, 1, 10, 2));
        let report = renderer.report(ViewId(1), 2).unwrap();
        assert!(!report.pending && !report.ready());
        assert_eq!(report.errors.as_slice(), notes.as_slice());
        assert!(renderer.take_notes().is_empty(), "do not log the same failed upload every frame");
        assert_eq!(renderer.views[&ViewId(1)].draws.len(), 1, "the fitting bitmap draws and the failed one isn't replaced with white");

        let old_group = Arc::downgrade(&renderer.views[&ViewId(1)]._resources.textures[0]);
        drop(renderer);
        drop(caches);
        gpu.device.destroy();
        assert!(old_group.upgrade().is_none());

        let (device, queue) = block_on(adapter.request_device(&Gpu::device_descriptor(&adapter))).expect("replacement device");
        let replacement = Gpu::from_host(device, queue, &adapter);
        assert_ne!(replacement.id, gpu.id);
        let mut caches = caches_for(&replacement);
        let mut renderer = HudRenderer::new(&replacement);
        assert!(renderer.report(ViewId(1), 2).is_none());
        prepare(&mut renderer, &replacement, &mut caches, frame(&scene, 1, 10, 3));
        caches.pipelines.wait_idle();
        prepare(&mut renderer, &replacement, &mut caches, frame(&scene, 1, 10, 4));
        assert!(renderer.report(ViewId(1), 4).unwrap().ready());
        assert!(renderer.take_notes().is_empty());
        assert_eq!(renderer.views[&ViewId(1)].draws.len(), 2);
    }
}
