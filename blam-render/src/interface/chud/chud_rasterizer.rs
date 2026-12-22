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
use std::sync::{Arc, LazyLock, Weak};

use blam_shade::interface::{TextureBinding, TextureKind, UniformBlock, ValueType};
use blam_sim::bitmaps::bitmap_images::{Gen3Bitmap, Image, ImageTexels};
use blam_sim::interface::chud::chud_globals_definitions::{Curvature, Sphere};
use blam_sim::interface::chud::chud_layout::{curvature_basis, safe_area};
use blam_tags::math::{RealPoint2d, RealVector2d, RealVector3d};
use blam_tags::render_method::AlphaBlendMode;

use super::chud_draw::{Blend, HudQuad, HudScene, Look, quad_mesh};
use super::chud_shader_definitions::{BITMAPS_PASS, HUD_BLOCK_BYTES, HudPass, HudVertex};
use super::chud_shaders_halo2::ShaderMap;
use crate::cache::ResourceCaches;
use crate::cache::texture_cache::{OwnedTexture, Refusal, TextureKey, TextureSource};
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::rasterizer::rasterizer_shader_definitions::{CHUD_LAYOUT, ShaderStage, StageSource};
use crate::rasterizer::rasterizer_states::{BlendKey, PassState, PipelineDesc, PipelineKey, PipelineLayoutKey, PipelineState, TargetSetId, VertexBufferDesc};
use crate::rasterizer::{GpuTexture, TextureKind as TextureShape};
use crate::render_methods::render_method_submit::{self, MaterialTexture};

/// The field of view, in radians, of the sphere Halo 3's shaders are given
/// to draw a widget flat.
const FLAT_SPHERE_FOV: f32 = 0.05;

/// A vertex: its position, its texture coordinate (held to the sprite's
/// edge where an extended border stretches) and a colour, each a 4-vector
/// so a stage reading any width of them reads its first components.
const VERTEX_FLOATS: usize = 12;
const VERTEX_BYTES: u64 = (VERTEX_FLOATS * 4) as u64;

/// One HUD view's frame: what [`HudRenderer::prepare`] draws.
#[derive(Clone, Copy)]
pub struct HudFrame<'a> {
    /// The view, unique across the windows sharing a renderer.
    pub view: u64,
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
    pub owner: Option<u64>,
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
    /// The pass's own block's offset (when it has one), then the HUD's.
    offsets: Vec<u32>,
    textures: Arc<wgpu::BindGroup>,
    vertices: Range<u32>,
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
    groups: HashMap<u32, Arc<wgpu::BindGroup>>,
    draws: Vec<Draw>,
    /// Where they draw; `None` when nothing of the screen is in view.
    placement: Option<Placement>,
    last_frame: u64,
    owner: Option<u64>,
    report: HudViewReport,
    /// Passes and bind groups used by the last frame prepared, including
    /// while a pipeline is pending. The shared maps do not extend their
    /// lifetime.
    _resources: FrameResources,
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
    vertex: ShaderStage,
    pixel: ShaderStage,
    /// Its stages' ids, hashed from their text once.
    ids: [crate::rasterizer::rasterizer_states::ShaderId; 2],
    bind_layout: PipelineLayoutKey,
    uniforms: Arc<wgpu::BindGroupLayout>,
    textures: Arc<wgpu::BindGroupLayout>,
    attributes: Vec<wgpu::VertexAttribute>,
}

impl PassGpu {
    /// What a pipeline worker builds its pipeline from.
    fn desc(&self, format: wgpu::TextureFormat) -> PipelineDesc {
        PipelineDesc {
            label: "hud quad".to_owned(),
            vertex: self.vertex.desc(),
            fragment: Some(self.pixel.desc()),
            buffers: vec![VertexBufferDesc { stride: VERTEX_BYTES, step: wgpu::VertexStepMode::Vertex, attributes: self.attributes.clone() }],
            bind_group_layouts: vec![Some(Arc::clone(&self.uniforms)), Some(Arc::clone(&self.textures))],
            color_formats: vec![Some(format)],
            ..PipelineDesc::default()
        }
    }
}

/// A bitmap's image, colour interpretation and mip chain.
type BitmapKey = (usize, ImageTexels, Option<usize>);
/// What a texture bind group is made for: the pass, the widget's bitmap, a
/// Halo 2 shader's own maps, and how they are sampled.
type TextureGroupKey = (usize, Option<BitmapKey>, Option<usize>, Sampling);

fn bitmap_key((image, texels, mips): &Gen3Bitmap) -> BitmapKey {
    (arc_id(image), *texels, mips.as_ref().map(arc_id))
}

/// A texture bind group, and what its key names by address, kept so that
/// isn't another's while it's here.
struct TextureGroup {
    group: Arc<wgpu::BindGroup>,
    _image: Option<Gen3Bitmap>,
    _maps: Option<Arc<[ShaderMap]>>,
    /// Its textures in the shared cache, marked used as it draws.
    textures: Vec<TextureKey>,
}

/// A [`TextureGroup`] while a view draws with it.
struct SharedGroup {
    group: Weak<TextureGroup>,
    /// Those of its textures made from a decode, which can go once nothing
    /// draws them: an edited HUD's text is made again at every change.
    decoded: Vec<TextureKey>,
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
    texture_groups: HashMap<TextureGroupKey, SharedGroup>,
    /// The decodes a tab's hidden views drew, by tab: its next frame draws
    /// them again or lets them go.
    hidden_decodes: HashMap<u64, Vec<TextureKey>>,
    /// Group 0: the HUD's own block alone, and with a pass's before it.
    uniform_layouts: [Arc<wgpu::BindGroupLayout>; 2],
    views: HashMap<u64, View>,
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

/// The layout of group 0: the HUD's own block at binding 1, after the pass's
/// where `with_pass`.
fn uniform_layout(gpu: &Gpu, with_pass: bool) -> Arc<wgpu::BindGroupLayout> {
    let block = |binding, size| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: size },
        count: None,
    };
    let entries = [block(0, None), block(1, wgpu::BufferSize::new(HUD_BLOCK_BYTES))];
    let entries = if with_pass { &entries[..] } else { &entries[1..] };
    Arc::new(gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("hud uniforms"), entries }))
}

/// A bitmap on the GPU, from the shared cache: its own stored blocks where it
/// has them, else its decode.
fn texture(gpu: &Gpu, caches: &mut ResourceCaches, bitmap: &Gen3Bitmap) -> Result<(TextureKey, Arc<GpuTexture>), String> {
    let (image, texels, mips) = bitmap;
    // The decode the CPU keeps is capped for models, and a HUD draws its
    // bitmaps near their size on a whole screen (Reach's compass strip is
    // 3072 wide). Text the HUD lays out itself, or a recoloured decode, has
    // no stored blocks.
    let stored = render_method_submit::stored_blocks_texture(image, *texels, false);
    let mut get = |(key, source)| {
        let wanted = MaterialTexture { key, sampler: SamplerState::wrap(), source };
        match caches.textures.get_or_upload_now(gpu, &wanted, TextureKind::D2) {
            Ok((_, _, Some(note))) if !note.as_the_game => Err(note.text),
            Ok((made, true, _)) => Ok((wanted.key, made)),
            Ok((made, false, _)) => Err(format!("{:?} is not filterable", made.format)),
            Err(Refusal::Failed) => Err(caches.textures.failed.get(&wanted.key).cloned().unwrap_or_else(|| "upload failed".to_owned())),
            Err(Refusal::Mismatch(why)) => Err(why),
            Err(Refusal::Pending) => Err("a synchronous HUD upload was not available".to_owned()),
        }
    };
    let stored_error = match stored {
        Some(stored) => match get(stored) {
            Ok(texture) => return Ok(texture),
            Err(why) => Some(why),
        },
        None => None,
    };
    let (image_id, texels, mip_id) = bitmap_key(bitmap);
    let key = TextureKey::new(&format!("{DECODED_TAG} {image_id:x}>\\{texels:?}\\{mip_id:?}"), 0);
    let source = DecodedSource { image: Arc::clone(image), texels, mips: mips.clone() };
    get((key, Arc::new(source))).map_err(|why| match stored_error {
        Some(stored) => format!("stored blocks: {stored}; decoded image: {why}"),
        None => why,
    })
}

impl HudRenderer {
    pub fn new(gpu: &Gpu) -> Self {
        Self {
            passes: HashMap::new(),
            texture_groups: HashMap::new(),
            hidden_decodes: HashMap::new(),
            uniform_layouts: [false, true].map(|with_pass| uniform_layout(gpu, with_pass)),
            views: HashMap::new(),
            alignment: u64::from(gpu.limits.min_uniform_buffer_offset_alignment).max(16),
            notes: Vec::new(),
        }
    }

    /// Let go of the closed tab's views and their references to shared GPU
    /// resources. A bind group stays alive while any other view uses it.
    pub fn release(&mut self, owner: u64) {
        self.views.retain(|_, view| view.owner != Some(owner));
        self.hidden_decodes.remove(&owner);
        self.prune_unused();
    }

    /// Forget one hidden or moved view: its buffers and draws. What its tab
    /// drew with stays in the shared caches as that tab's, so a HUD that is
    /// only hidden is whole on the first frame it comes back; it goes with
    /// the tab ([`Self::release`], `ResourceCaches::release`).
    pub(crate) fn forget_view(&mut self, id: u64) {
        let owner = self.views.remove(&id).and_then(|view| view.owner);
        let decoded = self.prune_unused();
        if let Some(owner) = owner.filter(|_| !decoded.is_empty()) {
            self.hidden_decodes.entry(owner).or_default().extend(decoded);
        }
    }

    /// Drop the passes and bind groups no view draws with any more. Returns
    /// the decoded textures those bind groups drew.
    fn prune_unused(&mut self) -> Vec<TextureKey> {
        self.passes.retain(|_, entry| entry.strong_count() > 0);
        let mut unused = Vec::new();
        self.texture_groups.retain(|_, shared| {
            let drawn = shared.group.strong_count() > 0;
            if !drawn {
                unused.append(&mut shared.decoded);
            }
            drawn
        });
        unused
    }

    /// Once one of `owner`'s views has a new frame, let go of the decodes
    /// only its old one drew, before it was hidden or since.
    fn drop_replaced(&mut self, caches: &mut ResourceCaches, owner: Option<u64>) {
        let mut replaced = self.prune_unused();
        replaced.extend(owner.and_then(|owner| self.hidden_decodes.remove(&owner)).into_iter().flatten());
        for key in &replaced {
            if !self.texture_groups.values().any(|shared| shared.decoded.contains(key)) {
                caches.textures.store.evict(key);
            }
        }
    }

    /// The pass a quad draws with, shared by the views that use it.
    fn pass(&mut self, gpu: &Gpu, caches: &mut ResourceCaches, source: &Arc<HudPass>) -> Arc<PassEntry> {
        let entry = self.passes.entry(arc_id(source)).or_default();
        if let Some(found) = entry.upgrade() {
            return found;
        }
        let made = make_pass(gpu, caches, &self.uniform_layouts, source).map(Arc::new);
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
            bind_layout: pass.bind_layout,
            targets: target_id(format),
            // Over a picture that stays opaque: some shaders leave in their
            // alpha what their blend reads, not how solid they are.
            state: PassState {
                blend: [BlendKey::new(blend_state(blend)); 4],
                write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4],
                ..PassState::default()
            },
        };
        // The worker only builds a descriptor for a cache miss.
        let built = Arc::clone(pass);
        caches.pipelines.get_or_request_first(&key, move || built.desc(format))
    }

    /// The bind group of `pass`'s textures for `quad` (its bitmap, and a
    /// Halo 2 shader's own in `maps`), made the first time it is asked for.
    fn textures(
        &mut self,
        gpu: &Gpu,
        caches: &mut ResourceCaches,
        pass: &PassGpu,
        quad: &HudQuad,
        maps: Option<&Arc<[ShaderMap]>>,
        sampling: Sampling,
    ) -> Result<Arc<TextureGroup>, String> {
        let image = quad.image.as_ref().map(|image| &image.bitmap);
        let key = (arc_id(&pass.source), image.map(bitmap_key), maps.map(arc_id), sampling);
        if let Some(found) = self.texture_groups.get(&key).and_then(|shared| shared.group.upgrade())
            && found.textures.iter().all(|key| caches.textures.store.get(key).is_some())
        {
            return Ok(found);
        }
        let bindings = &pass.source.interface.textures;
        let mut own = Vec::new();
        for map in maps.into_iter().flat_map(|maps| maps.iter()) {
            if bindings.iter().any(|binding| texture_slot(binding) == map.slot) {
                let uploaded = texture(gpu, caches, &map.bitmap).map_err(|why| format!("shader sampler s{}: {why}", map.slot))?;
                own.push((map.slot, uploaded));
            }
        }
        let uses_widget = bindings.iter().any(|binding| !own.iter().any(|(slot, _)| *slot == texture_slot(binding)));
        let widget = image
            .filter(|_| uses_widget)
            .map(|bitmap| texture(gpu, caches, bitmap))
            .transpose()
            .map_err(|why| format!("widget bitmap: {why}"))?;
        // White is intentional for a quad with no bitmap. A bitmap that
        // failed to upload never reaches this fallback.
        let blank = caches.textures.white_of(gpu, TextureKind::D2).ok_or_else(|| "could not upload the white HUD texture".to_owned())?;
        let sampler = caches.samplers.get(gpu, sampler_state(sampling));
        let shown = widget.as_ref().map_or(&blank, |(_, texture)| texture);
        let group = Arc::new(texture_group(gpu, pass, shown, &own, &sampler));
        let textures: Vec<TextureKey> = widget.into_iter().chain(own.into_iter().map(|(_, map)| map)).map(|(key, _)| key).collect();
        let decoded = textures.iter().filter(|texture| texture.tag.starts_with(DECODED_TAG)).cloned().collect();
        let group = Arc::new(TextureGroup {
            group,
            _image: image.cloned(),
            _maps: maps.cloned(),
            textures,
        });
        self.texture_groups.insert(key, SharedGroup { group: Arc::downgrade(&group), decoded });
        Ok(group)
    }

    /// Whether all retained views prepared a complete frame. When only some
    /// views are being captured, use [`Self::report`] for those frames.
    pub fn settled(&self) -> bool {
        self.views.values().all(|view| view.report.ready())
    }

    /// The report for a particular view and frame, absent if not prepared.
    pub fn report(&self, view: u64, frame: u64) -> Option<&HudViewReport> {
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
        let mut prepared = Prepared::default();
        if let Some(viewport) = viewport {
            self.plan(gpu, caches, call, viewport, &mut prepared);
        }
        let Prepared { uniforms, vertices, draws, report, resources } = prepared;
        let placement = viewport.map(|viewport| Placement { whole, viewport, target: call.target, format: call.format });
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
        view.report = report;
        view._resources = resources;
        if pending {
            if !keeps_last {
                view.draws.clear();
            }
            self.drop_replaced(caches, call.owner);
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
        let layouts = &self.uniform_layouts;
        let Some(view) = self.views.get_mut(&call.view) else { return };
        let (groups, buffer) = (&mut view.groups, &view.uniforms);
        view.draws = draws
            .into_iter()
            .map(|plan| Draw {
                pipeline: plan.pipeline,
                uniforms: Arc::clone(
                    groups.entry(plan.block).or_insert_with(|| Arc::new(uniform_group(gpu, &layouts[usize::from(plan.block > 0)], plan.block, buffer))),
                ),
                offsets: plan.offsets,
                textures: plan.textures,
                vertices: plan.vertices,
            })
            .collect();
        self.drop_replaced(caches, call.owner);
    }

    /// The view's buffers, grown to hold `uniforms` and `vertices` bytes.
    fn view(&mut self, gpu: &Gpu, id: u64, uniforms: u64, vertices: u64) -> &mut View {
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
        for quad in &scene.quads {
            let mesh = quad_mesh(&quad.transform, virtual_size, quad.flat, quad.extend);
            if mesh.is_empty() {
                continue;
            }
            let [transform1, transform2] = quad.transform.rows().map(|[across, down, at]| [across, down, 0.0, at]);
            let widget = |why: &str| format!("HUD collection {}, widget {}: {why}", quad.collection, quad.widget);
            let (key, source) = match (scene.look, &quad.shader) {
                (Look::Game, Some((file, pass))) => (file.as_str(), pass),
                _ => match BITMAPS_PASS.as_ref() {
                    Ok(bitmaps) => ("<bitmaps>", bitmaps),
                    Err(why) => {
                        report.errors.push(widget(&format!("<bitmaps> pass: {why}")));
                        continue;
                    }
                },
            };
            let is_bitmaps = BITMAPS_PASS.as_ref().is_ok_and(|bitmaps| Arc::ptr_eq(source, bitmaps));
            let entry = self.pass(gpu, caches, source);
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
            let textures = match self.textures(gpu, caches, &pass, quad, maps, sampling) {
                Ok(textures) => {
                    let group = Arc::clone(&textures.group);
                    resources.textures.push(textures);
                    group
                }
                Err(why) => {
                    report.errors.push(widget(&format!("{key} textures: {why}")));
                    continue;
                }
            };
            let Some(pipeline) = pipeline else {
                continue;
            };
            let alignment = self.alignment;
            // The pass's own block, then the HUD's.
            let mut offsets = Vec::with_capacity(2);
            if let Some(block) = &pass.source.interface.block {
                let at = align(uniforms, alignment);
                offsets.push(at as u32);
                uniforms.resize(at + block.size as usize, 0);
                let bytes = &mut uniforms[at..];
                let mut set = |name: &str, value: [f32; 4]| write_member(bytes, block, name, value);
                set("chud_screen_size", screen_size);
                set("chud_screen_scale_and_offset", [area.x0, area_width * 0.5, area.y0, area_height * 0.5]);
                set("chud_screenshot_info", [1.0, 1.0, 0.0, 0.0]);
                let basis = if quad.flat { &flat } else { &bent };
                for (name, pair) in [("chud_basis_01", 0), ("chud_basis_23", 2), ("chud_basis_45", 4), ("chud_basis_67", 6)] {
                    set(name, [basis[pair][0], basis[pair][1], basis[pair + 1][0], basis[pair + 1][1]]);
                }
                set("chud_basis_8", [basis[8][0], basis[8][1], 0.0, 0.0]);
                if let Some(sphere) = sphere {
                    let sphere = if quad.flat { &flat_sphere } else { &sphere };
                    // The shaders count the virtual screen up from the bottom
                    // (`1 - y / height`) and the layout down from the top,
                    // so their top corners are given the bottom ones.
                    let [top_left, top_right, bottom_right, bottom_left] = sphere.basis;
                    let turned_over = [bottom_left, bottom_right, top_right, top_left];
                    for (name, RealVector3d { i, j, k }) in ["chud_basis_0", "chud_basis_1", "chud_basis_2", "chud_basis_3"].iter().zip(turned_over) {
                        set(name, [i, j, k, 0.0]);
                    }
                    set("chud_project_scale_and_offset", sphere.project);
                }
                set("chud_widget_offset", [0.0; 4]);
                set("chud_widget_mirror", [1.0; 4]);
                set("chud_widget_transform1", transform1);
                set("chud_widget_transform2", transform2);
                set("chud_widget_transform3", [0.0, 0.0, 1.0, 0.0]);
                set("chud_texture_transform", quad.image.as_ref().map_or([1.0, 1.0, 0.0, 0.0], |image| image.uv));
                for (name, color) in COLOR_OUTPUTS.into_iter().zip(quad.colors) {
                    set(name, color);
                }
                let scalars = quad.scalars;
                set("chud_scalar_output_ABCD", [scalars[0], scalars[1], scalars[2], scalars[3]]);
                // `w`: the widget's alpha, its animation's fade.
                set("chud_scalar_output_EF", [scalars[4], scalars[5], 0.0, quad.alpha]);
                set("g_exposure", [1.0; 4]);
                if is_bitmaps {
                    set("c0", [0.0, 0.0, 0.0, quad.alpha]);
                } else {
                    for (register, value) in &quad.constants {
                        if let Some(name) = REGISTERS.get(*register as usize) {
                            set(name, *value);
                        }
                    }
                }
            }
            let at = align(uniforms, alignment);
            offsets.push(at as u32);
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
                    [basis[8][0], basis[8][1], 0.0, 0.0],
                ],
            };
            uniforms.truncate(at);
            uniforms.extend(hud.bytes());
            let first = (vertices.len() / VERTEX_FLOATS) as u32;
            let held = |point: &RealPoint2d| [point.x.clamp(0.0, 1.0), point.y.clamp(0.0, 1.0)];
            if source.placed {
                let [scale_x, scale_y, left, top] = hud.texture_transform;
                vertices.extend(mesh.iter().flat_map(|point| {
                    let at = quad.transform.apply(*point);
                    let x = (area.x0 + area_width * at.x / virtual_size.i) / screen.i;
                    let y = (area.y0 + area_height * at.y / virtual_size.j) / screen.j;
                    let [u, v] = held(point);
                    [2.0 * x - 1.0, 1.0 - 2.0 * y, 0.0, 1.0, u * scale_x + left, v * scale_y + top, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
                }));
            } else {
                vertices.extend(mesh.iter().flat_map(|point| {
                    let [u, v] = held(point);
                    [point.x, point.y, 0.0, 1.0, u, v, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
                }));
            }
            let last = (vertices.len() / VERTEX_FLOATS) as u32;
            let block = source.interface.block.as_ref().map_or(0, |block| block.size);
            draws.push(Planned { block, pipeline, offsets, textures, vertices: first..last });
        }
    }

    /// Replays `view`'s last whole frame into `render_pass`.
    pub fn paint(&self, view: u64, render_pass: &mut wgpu::RenderPass<'_>) {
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
            render_pass.set_bind_group(0, Some(draw.uniforms.as_ref()), &draw.offsets);
            render_pass.set_bind_group(1, Some(draw.textures.as_ref()), &[]);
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
    /// The size of its pass's own block, 0 for none.
    block: u32,
    pipeline: Arc<wgpu::RenderPipeline>,
    offsets: Vec<u32>,
    textures: Arc<wgpu::BindGroup>,
    vertices: Range<u32>,
}

/// Pads `bytes` to the next multiple of `alignment`, returning that offset.
fn align(bytes: &mut Vec<u8>, alignment: u64) -> usize {
    let at = (bytes.len() as u64).div_ceil(alignment) * alignment;
    bytes.resize(at as usize, 0);
    at as usize
}

/// The HUD shaders' colour outputs, A to F.
const COLOR_OUTPUTS: [&str; 6] = [
    "chud_color_output_A",
    "chud_color_output_B",
    "chud_color_output_C",
    "chud_color_output_D",
    "chud_color_output_E",
    "chud_color_output_F",
];

/// A pixel shader's constant registers by name, `c0` up: as many as shader
/// model 3 has.
static REGISTERS: LazyLock<[String; 224]> =
    LazyLock::new(|| std::array::from_fn(|register| format!("c{register}")));

/// Writes `value` into `name`'s place in `block`, as its type takes it:
/// nothing when the pass doesn't read it. `cN` falls back to element N of
/// an array `c`.
fn write_member(bytes: &mut [u8], block: &UniformBlock, name: &str, value: [f32; 4]) {
    let found = block.members.iter().find(|member| member.name == name).map(|member| (member, member.offset)).or_else(|| {
        let index: u32 = name.strip_prefix('c')?.parse().ok()?;
        let member = block.members.iter().find(|member| member.name == "c" && member.count > index)?;
        Some((member, member.offset + index * member.stride))
    });
    let Some((member, offset)) = found else {
        return;
    };
    let components = match member.ty {
        ValueType::Float | ValueType::Int | ValueType::UInt => 1,
        ValueType::Vec2 | ValueType::IVec2 | ValueType::UVec2 => 2,
        ValueType::Vec3 | ValueType::IVec3 | ValueType::UVec3 => 3,
        ValueType::Vec4 | ValueType::IVec4 | ValueType::UVec4 => 4,
        ValueType::Mat3 | ValueType::Mat4 | ValueType::Mat4x3 => return,
    };
    let integer = matches!(member.ty, ValueType::Int | ValueType::IVec2 | ValueType::IVec3 | ValueType::IVec4);
    let unsigned = matches!(member.ty, ValueType::UInt | ValueType::UVec2 | ValueType::UVec3 | ValueType::UVec4);
    for (index, component) in value.iter().take(components).enumerate() {
        let word = if integer {
            (*component as i32).to_ne_bytes()
        } else if unsigned {
            (*component as u32).to_ne_bytes()
        } else {
            component.to_ne_bytes()
        };
        let at = offset as usize + index * 4;
        if let Some(slot) = bytes.get_mut(at..at + 4) {
            slot.copy_from_slice(&word);
        }
    }
}

/// A Halo 2 stage names its sampler by register (`s1`).
fn texture_slot(texture: &TextureBinding) -> u32 {
    texture.name.strip_prefix('s').and_then(|slot| slot.parse().ok()).unwrap_or(texture.sampler_slot)
}

/// The widget's bitmap on every texture the pass has, but where a Halo 2
/// shader's own bitmap (`maps`) sits on the texture's sampler slot, and the
/// sampler in every sampler slot.
fn texture_group(
    gpu: &Gpu,
    pass: &PassGpu,
    widget: &GpuTexture,
    maps: &[(u32, (TextureKey, Arc<GpuTexture>))],
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    let interface = &pass.source.interface;
    let entries: Vec<wgpu::BindGroupEntry> = interface
        .textures
        .iter()
        .map(|texture| {
            let slot = texture_slot(texture);
            let shown = maps.iter().find(|(map, _)| *map == slot).map_or(widget, |(_, (_, texture))| texture);
            wgpu::BindGroupEntry { binding: texture.binding, resource: wgpu::BindingResource::TextureView(&shown.view) }
        })
        .chain(
            interface.samplers.iter().map(|slot| wgpu::BindGroupEntry { binding: slot.binding, resource: wgpu::BindingResource::Sampler(sampler) }),
        )
        .collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("hud textures"), layout: &pass.textures, entries: &entries })
}

/// The HUD's block over a view's uniform buffer, after a pass's own of `block`
/// bytes where it has one.
fn uniform_group(gpu: &Gpu, layout: &wgpu::BindGroupLayout, block: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroup {
    let bound = |binding, size| wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: 0, size: wgpu::BufferSize::new(size) }),
    };
    let entries = [bound(0, u64::from(block)), bound(1, HUD_BLOCK_BYTES)];
    let entries = if block > 0 { &entries[..] } else { &entries[1..] };
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("hud uniforms"), layout, entries })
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

fn make_pass(gpu: &Gpu, caches: &mut ResourceCaches, uniforms: &[Arc<wgpu::BindGroupLayout>; 2], source: &Arc<HudPass>) -> Result<PassGpu, String> {
    let interface = &source.interface;
    if !interface.buffers.is_empty() {
        return Err("a HUD pass reading storage buffers".to_owned());
    }
    if let Some(texture) = interface.textures.iter().find(|texture| texture.kind != TextureKind::D2) {
        return Err(format!("a {:?} texture, {}", texture.kind, texture.name));
    }
    let attributes =
        interface.attributes.iter().map(|input| attribute(&input.semantic, input.location, input.ty)).collect::<Result<Vec<_>, _>>()?;
    let kinds: Vec<TextureKind> = interface.textures.iter().map(|texture| texture.kind).collect();
    let slots: Vec<u32> = interface.textures.iter().map(|texture| texture.sampler_slot).collect();
    let stage = |label, text: &str, fragment| ShaderStage {
        label,
        source: StageSource::Glsl { source: Arc::from(text), fragment },
        entry: "main".to_owned(),
    };
    let (vertex, pixel) = (stage("hud vertex", &source.vertex, false), stage("hud pixel", &source.pixel, true));
    let with_pass = interface.block.is_some();
    let layout = caches.shaders.standard_layout_slotted(gpu, &kinds, &slots, 0, 0);
    Ok(PassGpu {
        source: Arc::clone(source),
        ids: [vertex.id(), pixel.id()],
        vertex,
        pixel,
        bind_layout: PipelineLayoutKey::Hud { textures: layout.id, with_pass },
        uniforms: Arc::clone(&uniforms[usize::from(with_pass)]),
        textures: Arc::clone(&layout.groups[1]),
        attributes,
    })
}

/// How `blend` mixes a quad over what is under it.
fn blend_state(blend: Blend) -> Option<wgpu::BlendState> {
    match blend {
        Blend::Opaque => None,
        // Halo 2's, as the engine turns a D3D9 blend into wgpu's.
        Blend::Dx9(blend) => Some(crate::render_methods::render_method_submit_halo1::materials::blend_state(blend)),
        Blend::Gen3(mode) => gen3_blend_state(mode),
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
        mode => render_method_submit::blend_state(mode),
    }
}

/// What a decoded image's [`TextureKey`] starts with.
const DECODED_TAG: &str = "<hud image";

/// A decoded image as a texture: with the mip levels its bitmap stores, up
/// to the first that can't go up, or a chain made here where it stores none
/// at all. A stored chain that's empty stays so: the HUD's double- and
/// triple-sized art draws from its full size, as sharp as in game.
struct DecodedSource {
    image: Arc<Image>,
    texels: ImageTexels,
    mips: Option<Arc<[Image]>>,
}

impl TextureSource for DecodedSource {
    fn load(&self) -> Result<OwnedTexture, String> {
        use crate::rasterizer::rasterizer_textures as textures;
        let Image::Flat(base) = &*self.image else {
            return Err("not a flat image".to_owned());
        };
        if !self.image.whole() || base.width == 0 || base.height == 0 {
            return Err("an empty image".to_owned());
        }
        let mut bytes = base.rgba.to_vec();
        let mut levels = 1;
        match &self.mips {
            Some(mips) => {
                for mip in textures::whole_levels(&self.image, mips) {
                    if let Image::Flat(mip) = mip {
                        bytes.extend_from_slice(&mip.rgba);
                        levels += 1;
                    }
                }
            }
            None => {
                let (mut above, mut width, mut height) = (0, base.width, base.height);
                while width > 1 || height > 1 {
                    let (below, next_width, next_height) = textures::mip_below(&bytes[above..], width, height);
                    above = bytes.len();
                    bytes.extend_from_slice(&below);
                    (width, height) = (next_width, next_height);
                    levels += 1;
                }
            }
        }
        let format = match self.texels {
            ImageTexels::Linear => wgpu::TextureFormat::Rgba8Unorm,
            ImageTexels::Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
            ImageTexels::Signed => {
                bytes.iter_mut().for_each(|byte| *byte = byte.wrapping_sub(128));
                wgpu::TextureFormat::Rgba8Snorm
            }
        };
        let side = |side| u32::try_from(side).map_err(|_| "an image past 32 bits a side".to_owned());
        Ok(OwnedTexture::Raw {
            format,
            kind: TextureShape::D2,
            width: side(base.width)?,
            height: side(base.height)?,
            mips: levels,
            order: blam_tags::bitmap::SubresourceOrder::ChainMajor,
            bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::bitmaps::bitmap_texels::{Texels, TextureImage};
    use blam_sim::interface::chud::chud_bitmaps::WidgetImage;
    use blam_tags::math::matrix_math::RealAffine2d;
    use crate::cache::Budget;
    use crate::harness::device::own_gpu_for;
    use crate::rasterizer::rasterizer::block_on;

    const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

    fn bitmap(width: usize, color: [u8; 4]) -> WidgetImage {
        WidgetImage {
            bitmap: (Arc::new(Image::Flat(TextureImage {
                rgba: Texels::shared(color.repeat(width)),
                width,
                height: 1,
                repeat_x: false,
                repeat_y: false,
                scale: [1.0; 2],
            })), ImageTexels::Linear, None),
            uv: [1.0, 1.0, 0.0, 0.0],
            size: RealVector2d::ONE,
            reach: RealVector2d::ONE,
            meter_rounds: None,
        }
    }

    fn scene(images: impl IntoIterator<Item = WidgetImage>) -> HudScene {
        HudScene {
            quads: images.into_iter().enumerate().map(|(widget, image)| HudQuad {
                collection: 0,
                widget,
                shader: None,
                image: Some(image),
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
                maps: None,
                flat: true,
                wraps: false,
                extend: [[false; 2]; 2],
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
        HudFrame { view, scene, whole, clip: whole, target: [64, 64], format: FORMAT, frame, owner: Some(owner) }
    }

    fn prepare(renderer: &mut HudRenderer, gpu: &Gpu, caches: &mut ResourceCaches, frame: HudFrame<'_>) {
        caches.begin_frame();
        caches.set_owner(frame.owner);
        renderer.prepare(gpu, caches, &frame);
        caches.set_owner(None);
        caches.end_frame();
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
        let mut caches = ResourceCaches::new(&gpu, Budget::default());
        let mut renderer = HudRenderer::new(&gpu);
        let shared = bitmap(2, [255, 0, 0, 255]);
        let root = scene([shared.clone(), bitmap(2, [0, 255, 0, 255])]);
        let child = scene([shared]);

        prepare(&mut renderer, &gpu, &mut caches, frame(&root, 1, 10, 10_000));
        caches.pipelines.wait_idle();
        prepare(&mut renderer, &gpu, &mut caches, frame(&child, 2, 20, 1));
        prepare(&mut renderer, &gpu, &mut caches, frame(&root, 1, 10, 10_001));
        assert!(renderer.report(1, 10_001).unwrap().ready());
        assert!(renderer.report(2, 1).unwrap().ready(), "the older window cannot expire the new window's view");

        let root_groups = &renderer.views[&1]._resources.textures;
        let shared_group = Arc::downgrade(&root_groups[0]);
        let private_group = Arc::downgrade(&root_groups[1]);
        let shared_key = root_groups[0].textures[0].clone();
        let private_key = root_groups[1].textures[0].clone();
        assert!(Arc::ptr_eq(&root_groups[0], &renderer.views[&2]._resources.textures[0]));
        assert_eq!(caches.textures.store.owned_by(10), 2);
        assert_eq!(caches.textures.store.owned_by(20), 1);

        // A move can create another view of the same owner before the old
        // view is retired. The owner is still live in the other window.
        prepare(&mut renderer, &gpu, &mut caches, frame(&root, 3, 10, 1));
        renderer.forget_view(1);
        assert!(renderer.report(1, 10_001).is_none());
        assert!(renderer.report(3, 1).unwrap().ready());

        renderer.release(10);
        caches.release(10);
        assert!(private_group.upgrade().is_none());
        assert!(!caches.textures.store.contains(&private_key));
        assert!(caches.textures.store.contains(&shared_key));
        assert!(renderer.report(2, 1).unwrap().ready());
        prepare(&mut renderer, &gpu, &mut caches, frame(&child, 2, 20, 2));
        assert!(shared_group.ptr_eq(&Arc::downgrade(&renderer.views[&2]._resources.textures[0])));

        // Its last view hidden, the tab still claims what it drew with: it
        // comes back, under a new view, whole on its first frame.
        let uploads = caches.textures.uploads;
        renderer.forget_view(2);
        assert!(shared_group.upgrade().is_none());
        assert!(renderer.views.is_empty());
        assert_eq!(caches.textures.store.owned_by(20), 1, "a hidden tab keeps its claim on the shared caches");
        prepare(&mut renderer, &gpu, &mut caches, frame(&child, 4, 20, 3));
        assert!(renderer.report(4, 3).unwrap().ready(), "a HUD that was only hidden comes back whole");
        assert_eq!(renderer.views[&4].draws.len(), 1);
        assert_eq!(caches.textures.uploads, uploads, "nothing is uploaded again");

        // The tab closed, hidden or not, all it held goes.
        renderer.forget_view(4);
        renderer.release(20);
        caches.release(20);
        assert!(!caches.textures.store.contains(&shared_key));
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
        let mut caches = ResourceCaches::new(&gpu, Budget::default());
        let mut renderer = HudRenderer::new(&gpu);
        let first = scene([bitmap(2, [255; 4])]);
        prepare(&mut renderer, &gpu, &mut caches, frame(&first, 1, 10, 1));
        assert!(renderer.views[&1].draws.is_empty(), "nothing whole to show yet");
        caches.pipelines.wait_idle();
        prepare(&mut renderer, &gpu, &mut caches, frame(&first, 1, 10, 2));
        let whole = Arc::clone(&renderer.views[&1].draws[0].textures);

        // Each new blend is a pipeline of its own, so its first frame waits.
        let with_blend = |mode| {
            let mut scene = scene([bitmap(2, [255, 0, 0, 255]), bitmap(2, [0, 255, 0, 255])]);
            scene.quads[1].blend = Blend::Gen3(mode);
            scene
        };
        let second = with_blend(AlphaBlendMode::Minimum);
        prepare(&mut renderer, &gpu, &mut caches, frame(&second, 1, 10, 3));
        assert!(renderer.report(1, 3).unwrap().pending);
        let [kept] = &renderer.views[&1].draws[..] else { panic!("the last whole frame stays") };
        assert!(Arc::ptr_eq(&kept.textures, &whole));

        let third = with_blend(AlphaBlendMode::RevSubtract);
        let mut moved = frame(&third, 1, 10, 4);
        moved.whole = [8.0, 0.0, 64.0, 64.0];
        prepare(&mut renderer, &gpu, &mut caches, moved);
        assert!(renderer.report(1, 4).unwrap().pending);
        assert!(renderer.views[&1].draws.is_empty(), "the kept frame was laid out for another place");

        caches.pipelines.wait_idle();
        prepare(&mut renderer, &gpu, &mut caches, moved);
        assert!(renderer.report(1, 4).unwrap().ready());
        assert_eq!(renderer.views[&1].draws.len(), 2);
    }

    /// An edited HUD's text is a new image at every change: the old one goes
    /// with the last frame that drew it, unless another view still does.
    #[test]
    fn a_replaced_decode_goes_with_the_last_frame_that_drew_it() {
        let Some(gpu) = own_gpu_for("a_replaced_decode_goes_with_the_last_frame_that_drew_it") else { return };
        let mut caches = ResourceCaches::new(&gpu, Budget::default());
        let mut renderer = HudRenderer::new(&gpu);
        let [kept, old, new] = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]].map(|color| bitmap(2, color));
        let before = scene([kept.clone(), old.clone()]);
        let after = scene([kept.clone(), new]);
        let beside = scene([old]);

        prepare(&mut renderer, &gpu, &mut caches, frame(&before, 1, 10, 1));
        prepare(&mut renderer, &gpu, &mut caches, frame(&beside, 2, 20, 1));
        let [kept_key, old_key] = [0, 1].map(|quad| renderer.views[&1]._resources.textures[quad].textures[0].clone());

        prepare(&mut renderer, &gpu, &mut caches, frame(&after, 1, 10, 2));
        let new_key = renderer.views[&1]._resources.textures[1].textures[0].clone();
        assert!(caches.textures.store.contains(&kept_key) && caches.textures.store.contains(&new_key));
        assert!(caches.textures.store.contains(&old_key), "the other view still draws it");

        prepare(&mut renderer, &gpu, &mut caches, frame(&after, 2, 20, 2));
        assert!(!caches.textures.store.contains(&old_key));
        assert!(caches.textures.store.contains(&kept_key) && caches.textures.store.contains(&new_key));
        assert_eq!(caches.textures.store.len(), 2);

        // Replaced while hidden, a decode stays until its tab draws again.
        renderer.forget_view(2);
        renderer.forget_view(1);
        prepare(&mut renderer, &gpu, &mut caches, frame(&beside, 2, 20, 3));
        assert!(caches.textures.store.contains(&new_key), "the other tab's frame leaves the hidden one's alone");
        let returned = scene([kept]);
        prepare(&mut renderer, &gpu, &mut caches, frame(&returned, 3, 10, 3));
        assert!(caches.textures.store.contains(&kept_key));
        assert!(!caches.textures.store.contains(&new_key));
    }

    #[test]
    fn a_later_hud_does_not_settle_an_earlier_pending_frame() {
        let Some(gpu) = own_gpu_for("a_later_hud_does_not_settle_an_earlier_pending_frame") else { return };
        let mut caches = ResourceCaches::new(&gpu, Budget::default());
        let mut renderer = HudRenderer::new(&gpu);
        let scene = scene([bitmap(2, [255; 4])]);
        prepare(&mut renderer, &gpu, &mut caches, frame(&scene, 1, 10, 8));
        assert!(renderer.report(1, 8).unwrap().pending);
        assert!(renderer.views[&1].draws.is_empty());
        caches.pipelines.wait_idle();

        prepare(&mut renderer, &gpu, &mut caches, frame(&scene, 2, 20, 1));
        assert!(renderer.report(2, 1).unwrap().ready());
        assert!(renderer.report(1, 8).unwrap().pending);
        assert!(!renderer.settled());

        prepare(&mut renderer, &gpu, &mut caches, frame(&scene, 1, 10, 9));
        assert!(renderer.report(1, 8).is_none());
        assert!(renderer.report(1, 9).unwrap().ready());
        assert_eq!(renderer.views[&1].draws.len(), 1);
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
        let mut caches = ResourceCaches::new(&gpu, Budget::default());
        let mut renderer = HudRenderer::new(&gpu);
        let scene = scene([bitmap(128, [255, 0, 0, 255]), bitmap(2, [0, 255, 0, 255])]);

        prepare(&mut renderer, &gpu, &mut caches, frame(&scene, 1, 10, 1));
        caches.pipelines.wait_idle();
        let notes = renderer.take_notes();
        let [error] = &notes[..] else { panic!("expected one upload error: {notes:?}") };
        assert!(error.contains("widget 0") && error.contains("128×1") && error.contains("over the device's 64"), "{error}");
        prepare(&mut renderer, &gpu, &mut caches, frame(&scene, 1, 10, 2));
        let report = renderer.report(1, 2).unwrap();
        assert!(!report.pending && !report.ready());
        assert_eq!(report.errors.as_slice(), notes.as_slice());
        assert!(renderer.take_notes().is_empty(), "do not log the same failed upload every frame");
        assert_eq!(renderer.views[&1].draws.len(), 1, "the fitting bitmap draws and the failed one isn't replaced with white");

        let old_group = Arc::downgrade(&renderer.views[&1]._resources.textures[0]);
        drop(renderer);
        drop(caches);
        gpu.device.destroy();
        assert!(old_group.upgrade().is_none());

        let (device, queue) = block_on(adapter.request_device(&Gpu::device_descriptor(&adapter))).expect("replacement device");
        let replacement = Gpu::from_host(device, queue, &adapter);
        assert_ne!(replacement.id, gpu.id);
        let mut caches = ResourceCaches::new(&replacement, Budget::default());
        let mut renderer = HudRenderer::new(&replacement);
        assert!(renderer.report(1, 2).is_none());
        prepare(&mut renderer, &replacement, &mut caches, frame(&scene, 1, 10, 3));
        caches.pipelines.wait_idle();
        prepare(&mut renderer, &replacement, &mut caches, frame(&scene, 1, 10, 4));
        assert!(renderer.report(1, 4).unwrap().ready());
        assert!(renderer.take_notes().is_empty());
        assert_eq!(renderer.views[&1].draws.len(), 2);
    }
}
