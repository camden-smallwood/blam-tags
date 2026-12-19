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
//! A quad whose pipeline is still being built waits for it, as every draw
//! from those caches does.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::{Arc, LazyLock};

use blam_shade::interface::{TextureKind, UniformBlock, ValueType};
use blam_sim::bitmaps::bitmap_images::{Gen3Bitmap, Image, ImageTexels};
use blam_sim::interface::chud::chud_globals_definitions::{Curvature, Sphere};
use blam_sim::interface::chud::chud_layout::{curvature_basis, safe_area};
use blam_tags::render_method::AlphaBlendMode;

use super::chud_draw::{Blend, HudQuad, HudScene, Look, quad_mesh};
use super::chud_shader_definitions::{BITMAPS_PASS, HUD_BLOCK_BYTES, HudPass, HudVertex};
use super::chud_shaders_halo2::ShaderMap;
use crate::cache::ResourceCaches;
use crate::cache::texture_cache::{OwnedTexture, TextureKey, TextureSource};
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::rasterizer::rasterizer_shader_definitions::{CHUD_LAYOUT, ShaderStage, StageSource};
use crate::rasterizer::rasterizer_states::{BlendKey, PassState, PipelineDesc, PipelineKey, PipelineState, TargetSetId, VertexBufferDesc};
use crate::rasterizer::{GpuTexture, TextureKind as TextureShape};
use crate::render_methods::render_method_submit::{self, MaterialTexture};

/// The field of view, in radians, of the sphere Halo 3's shaders are given
/// to draw a widget flat.
const FLAT_SPHERE_FOV: f32 = 0.05;

/// Frames a view's buffers are kept after it was last drawn.
const VIEW_KEEP_FRAMES: u64 = 120;

/// A vertex: its position, its texture coordinate (held to the sprite's
/// edge where an extended border stretches) and a colour, each a 4-vector
/// so a stage reading any width of them reads its first components.
const VERTEX_FLOATS: usize = 12;
const VERTEX_BYTES: u64 = (VERTEX_FLOATS * 4) as u64;

/// One HUD view's frame: what [`HudRenderer::prepare`] draws.
#[derive(Clone, Copy)]
pub struct HudFrame<'a> {
    /// The view, so its buffers are its own.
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
    /// The host's frame, for letting go of views no longer drawn.
    pub frame: u64,
    /// The tab it is drawn for: what it takes from the shared caches is
    /// noted as that tab's, and let go of when the tab closes. `None`: no
    /// tab's (a test), kept.
    pub owner: Option<u64>,
}

/// A pixel rectangle: left, top, width, height.
pub type Pixels = [f32; 4];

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

/// One view's buffers and its last frame's draws.
struct View {
    uniforms: wgpu::Buffer,
    vertices: wgpu::Buffer,
    /// The uniform bind groups over `uniforms`, by the size of the pass's own
    /// block (0 for a pass with none).
    groups: HashMap<u32, Arc<wgpu::BindGroup>>,
    draws: Vec<Draw>,
    /// Where it draws, in pixels; `None` when nothing of it is in view.
    viewport: Option<Pixels>,
    last_frame: u64,
    owner: Option<u64>,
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

/// What a texture bind group is made for: the pass, the widget's bitmap, a
/// Halo 2 shader's own ([`arc_id`] each), and how they are sampled.
type TextureGroupKey = (usize, Option<usize>, Option<usize>, Sampling);

/// A texture bind group, and what its key names by address, kept so that
/// isn't another's while it's here.
struct TextureGroup {
    group: Arc<wgpu::BindGroup>,
    _image: Option<Arc<Image>>,
    _maps: Option<Arc<[ShaderMap]>>,
    /// Its textures in the shared cache, marked used as it draws.
    textures: Vec<TextureKey>,
    /// The last frame a view drew with it.
    used: u64,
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

/// How many frames a pass or bind group no view drew with is kept.
const GPU_KEEP_FRAMES: u64 = 600;

/// A pass made ready (or why it couldn't be), and the last frame a view drew
/// with it.
struct PassEntry {
    made: Result<Arc<PassGpu>, String>,
    used: u64,
}

/// What every HUD view shares beside the caches, with each view's buffers.
pub struct HudRenderer {
    /// By the `HudPass` each was made from ([`arc_id`]).
    passes: HashMap<usize, PassEntry>,
    texture_groups: HashMap<TextureGroupKey, TextureGroup>,
    /// Group 0: the HUD's own block alone, and with a pass's before it.
    uniform_layouts: [Arc<wgpu::BindGroupLayout>; 2],
    /// The frame being prepared, for what it uses.
    frame: u64,
    views: HashMap<u64, View>,
    alignment: u64,
    /// Pipelines that couldn't be built, each said once.
    refused: HashSet<PipelineKey>,
    /// The last prepared frame left out a quad whose pipeline was still being
    /// built.
    waiting: bool,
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
fn texture(gpu: &Gpu, caches: &mut ResourceCaches, (image, texels, mips): &Gen3Bitmap) -> Option<(TextureKey, Arc<GpuTexture>)> {
    // The decode the CPU keeps is capped for models, and a HUD draws its
    // bitmaps near their size on a whole screen (Reach's compass strip is
    // 3072 wide). Text the HUD lays out itself, or a recoloured decode, has
    // no stored blocks.
    let stored = render_method_submit::stored_blocks_texture(image, *texels, false);
    let mut get = |(key, source)| {
        let wanted = MaterialTexture { key, sampler: SamplerState::wrap(), source };
        match caches.textures.get_or_upload_now(gpu, &wanted, TextureKind::D2) {
            Ok((made, true, _)) => Some((wanted.key, made)),
            _ => None,
        }
    };
    stored.and_then(&mut get).or_else(|| {
        let source = DecodedSource { image: Arc::clone(image), texels: *texels, mips: mips.clone() };
        get((TextureKey::new(&format!("{DECODED_TAG} {:x}>\\{texels:?}", arc_id(image)), 0), Arc::new(source)))
    })
}

impl HudRenderer {
    pub fn new(gpu: &Gpu) -> Self {
        Self {
            passes: HashMap::new(),
            texture_groups: HashMap::new(),
            uniform_layouts: [false, true].map(|with_pass| uniform_layout(gpu, with_pass)),
            frame: 0,
            views: HashMap::new(),
            alignment: u64::from(gpu.limits.min_uniform_buffer_offset_alignment).max(16),
            refused: HashSet::new(),
            waiting: false,
            notes: Vec::new(),
        }
    }

    /// Let go of the closed tab `owner`'s views, and of the bind groups,
    /// which hold their textures: another tab's are made again on its next
    /// frame.
    pub fn release(&mut self, owner: u64) {
        let before = self.views.len();
        self.views.retain(|_, view| view.owner != Some(owner));
        if self.views.len() != before {
            self.texture_groups.clear();
        }
    }

    /// The pass a quad draws with, made ready the first time it is asked for
    /// (`name` for a message if it can't be).
    fn pass(&mut self, gpu: &Gpu, caches: &mut ResourceCaches, name: &str, source: &Arc<HudPass>) -> Option<Arc<PassGpu>> {
        let frame = self.frame;
        let (layouts, notes) = (&self.uniform_layouts, &mut self.notes);
        let entry = self.passes.entry(arc_id(source)).or_insert_with(|| {
            let made = make_pass(gpu, caches, layouts, source);
            if let Err(error) = &made {
                notes.push(format!("HUD pass {name}: {error}"));
            }
            PassEntry { made: made.map(Arc::new), used: frame }
        });
        entry.used = frame;
        entry.made.as_ref().ok().cloned()
    }

    /// `pass`'s pipeline for `blend`, or `None` while a worker builds it (or
    /// where it can't be built, which is noted once).
    fn pipeline(&mut self, caches: &ResourceCaches, pass: &Arc<PassGpu>, blend: Blend, format: wgpu::TextureFormat) -> Option<Arc<wgpu::RenderPipeline>> {
        let key = PipelineKey {
            vertex: pass.ids[0],
            fragment: Some(pass.ids[1]),
            layout: CHUD_LAYOUT,
            targets: target_id(format),
            // Over a picture that stays opaque: some shaders leave in their
            // alpha what their blend reads, not how solid they are.
            state: PassState {
                blend: [BlendKey::new(blend_state(blend)); 4],
                write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4],
                ..PassState::default()
            },
        };
        let built = Arc::clone(pass);
        match caches.pipelines.get_or_request_first(&key, move || built.desc(format)) {
            PipelineState::Ready(pipeline) => Some(pipeline),
            PipelineState::Pending => {
                self.waiting = true;
                None
            }
            PipelineState::Failed(why) => {
                if self.refused.insert(key) {
                    self.notes.push(format!("a HUD pipeline ({blend:?}): {why}"));
                }
                None
            }
        }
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
    ) -> Option<Arc<wgpu::BindGroup>> {
        let image = quad.image.as_ref().map(|image| &image.bitmap);
        let key = (arc_id(&pass.source), image.map(|bitmap| arc_id(&bitmap.0)), maps.map(arc_id), sampling);
        if let Some(found) = self.texture_groups.get_mut(&key) {
            found.used = self.frame;
            for texture in &found.textures {
                caches.textures.store.get(texture);
            }
            return Some(Arc::clone(&found.group));
        }
        let widget = image.and_then(|bitmap| texture(gpu, caches, bitmap));
        let own: Vec<(u32, (TextureKey, Arc<GpuTexture>))> =
            maps.into_iter().flat_map(|maps| maps.iter()).filter_map(|map| Some((map.slot, texture(gpu, caches, &map.bitmap)?))).collect();
        // What a quad with no bitmap samples.
        let blank = caches.textures.white_of(gpu, TextureKind::D2)?;
        let sampler = caches.samplers.get(gpu, sampler_state(sampling));
        let shown = widget.as_ref().map_or(&blank, |(_, texture)| texture);
        let group = Arc::new(texture_group(gpu, pass, shown, &own, &sampler));
        let textures = widget.into_iter().chain(own.into_iter().map(|(_, map)| map)).map(|(key, _)| key).collect();
        self.texture_groups.insert(key, TextureGroup {
            group: Arc::clone(&group),
            _image: image.map(|bitmap| Arc::clone(&bitmap.0)),
            _maps: maps.cloned(),
            textures,
            used: self.frame,
        });
        Some(group)
    }

    /// Whether the last prepared frame left nothing out for a pipeline still
    /// being built.
    pub fn settled(&self) -> bool {
        !self.waiting
    }

    /// What couldn't be made since this was last asked: a pass or pipeline
    /// the device refused, whose widgets are left out.
    pub fn take_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.notes)
    }

    /// Writes `call`'s uniforms and meshes, and takes what its draws bind from
    /// `caches`.
    pub fn prepare(&mut self, gpu: &Gpu, caches: &mut ResourceCaches, call: &HudFrame<'_>) {
        let frame = call.frame;
        self.waiting = false;
        self.frame = frame;
        self.views.retain(|_, view| view.last_frame + VIEW_KEEP_FRAMES >= frame);
        // What no view has drawn with for a while goes, and with it the
        // decodes only it drew: an edited HUD's text is made again at every
        // change.
        self.passes.retain(|_, pass| pass.used + GPU_KEEP_FRAMES >= frame);
        self.texture_groups.retain(|_, group| {
            let keep = group.used + GPU_KEEP_FRAMES >= frame;
            if !keep {
                for key in group.textures.iter().filter(|key| key.tag.starts_with(DECODED_TAG)) {
                    caches.textures.store.evict(key);
                }
            }
            keep
        });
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
        let mut uniforms = Vec::new();
        let mut vertices: Vec<f32> = Vec::new();
        let mut planned = Vec::new();
        if let Some(viewport) = viewport {
            self.plan(gpu, caches, call, viewport, &mut uniforms, &mut vertices, &mut planned);
        }
        let view = self.view(gpu, call.view, uniforms.len() as u64, (vertices.len() * 4) as u64);
        view.last_frame = frame;
        view.owner = call.owner;
        view.viewport = viewport;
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
        view.draws = planned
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
            viewport: None,
            last_frame: 0,
            owner: None,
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
    #[allow(clippy::too_many_arguments)]
    fn plan(
        &mut self,
        gpu: &Gpu,
        caches: &mut ResourceCaches,
        call: &HudFrame<'_>,
        viewport: Pixels,
        uniforms: &mut Vec<u8>,
        vertices: &mut Vec<f32>,
        planned: &mut Vec<Planned>,
    ) {
        let whole = call.whole;
        let scene = call.scene;
        let screen = [whole[2], whole[3]];
        let [area_left, area_top, area_width, area_height] = safe_area(screen, &scene.curvature);
        let bent = curvature_basis(&scene.curvature.points);
        let flat = curvature_basis(&Curvature::flat().points);
        // Halo 3's shaders bend by its sphere; flat, by one narrow enough that
        // it bends under a fifth of a pixel at the screen's edges. Not much
        // narrower: the shaders turn between its corners by `acos` of their dot
        // product about their cross product, and corners a thousandth of a
        // radian apart left both to rounding, turning sprites askew.
        let sphere = scene.curvature.sphere;
        let flat_sphere = Sphere::of(FLAT_SPHERE_FOV, 1.0, 0.0, [1.0, 1.0]);
        let clip = clip_fit(whole, viewport);
        let Ok(bitmaps) = BITMAPS_PASS.as_ref() else {
            return;
        };
        for quad in &scene.quads {
            let mesh = quad_mesh(&quad.transform, scene.curvature.virtual_size, quad.flat, quad.extend);
            if mesh.is_empty() {
                continue;
            }
            let (key, source) = match (scene.look, &quad.shader) {
                (Look::Game, Some((file, pass))) => (file.as_str(), pass),
                // Bitmaps, or Halo 2's widgets with no shader read.
                _ => ("<bitmaps>", bitmaps),
            };
            let is_bitmaps = Arc::ptr_eq(source, bitmaps);
            let Some(pass) = self.pass(gpu, caches, key, source) else {
                continue;
            };
            // Both asked for at once, so one is ready by the other.
            let pipeline = self.pipeline(caches, &pass, quad.blend, call.format);
            let maps = quad.maps.as_ref().filter(|_| !is_bitmaps);
            let sampling = Sampling { repeats: quad.wraps, crisp: scene.crisp_pixels };
            let textures = self.textures(gpu, caches, &pass, quad, maps, sampling);
            let (Some(pipeline), Some(textures)) = (pipeline, textures) else {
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
                set("chud_screen_size", [screen[0], screen[1], scene.curvature.virtual_size[0], scene.curvature.virtual_size[1]]);
                set("chud_screen_scale_and_offset", [area_left, area_width * 0.5, area_top, area_height * 0.5]);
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
                    for (name, [x, y, z]) in ["chud_basis_0", "chud_basis_1", "chud_basis_2", "chud_basis_3"].iter().zip(turned_over) {
                        set(name, [x, y, z, 0.0]);
                    }
                    set("chud_project_scale_and_offset", sphere.project);
                }
                set("chud_widget_offset", [0.0; 4]);
                set("chud_widget_mirror", [1.0; 4]);
                let transform = quad.transform;
                set("chud_widget_transform1", [transform.x[0], transform.x[1], 0.0, transform.x[2]]);
                set("chud_widget_transform2", [transform.y[0], transform.y[1], 0.0, transform.y[2]]);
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
            let transform = quad.transform;
            let hud = HudVertex {
                clip,
                screen_size: [screen[0], screen[1], scene.curvature.virtual_size[0], scene.curvature.virtual_size[1]],
                scale_and_offset: [area_left, area_width * 0.5, area_top, area_height * 0.5],
                transform1: [transform.x[0], transform.x[1], 0.0, transform.x[2]],
                transform2: [transform.y[0], transform.y[1], 0.0, transform.y[2]],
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
            let held = |&[u, v]: &[f32; 2]| [u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)];
            if source.placed {
                let [scale_x, scale_y, left, top] = hud.texture_transform;
                let [virtual_width, virtual_height] = scene.curvature.virtual_size;
                vertices.extend(mesh.iter().flat_map(|point| {
                    let [x, y] = transform.apply(*point);
                    let x = (area_left + area_width * x / virtual_width) / screen[0];
                    let y = (area_top + area_height * y / virtual_height) / screen[1];
                    let [u, v] = held(point);
                    [2.0 * x - 1.0, 1.0 - 2.0 * y, 0.0, 1.0, u * scale_x + left, v * scale_y + top, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
                }));
            } else {
                vertices.extend(mesh.iter().flat_map(|point| {
                    let [u, v] = held(point);
                    [point[0], point[1], 0.0, 1.0, u, v, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
                }));
            }
            let last = (vertices.len() / VERTEX_FLOATS) as u32;
            let block = source.interface.block.as_ref().map_or(0, |block| block.size);
            planned.push(Planned { block, pipeline, offsets, textures, vertices: first..last });
        }
    }

    /// Replays `view`'s draws, last prepared, into `render_pass`.
    pub fn paint(&self, view: u64, render_pass: &mut wgpu::RenderPass<'_>) {
        let Some(view) = self.views.get(&view) else {
            return;
        };
        let Some([left, top, width, height]) = view.viewport else {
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
            // A Halo 2 stage names its sampler by register (`s1`).
            let slot = texture.name.strip_prefix('s').and_then(|slot| slot.parse().ok()).unwrap_or(texture.sampler_slot);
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
    Ok(PassGpu {
        source: Arc::clone(source),
        ids: [vertex.id(), pixel.id()],
        vertex,
        pixel,
        uniforms: Arc::clone(&uniforms[usize::from(interface.block.is_some())]),
        textures: Arc::clone(&caches.shaders.standard_layout_slotted(gpu, &kinds, &slots, 0, 0).groups[1]),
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
}
