//! Drawing a [`HudScene`] with wgpu, inside a host's own render pass: each
//! widget a quad whose corners the vertex stage moves onto the virtual
//! screen, bends through the curvature and fits to the safe area (Halo 2's
//! and CE's, flat, are placed here as those games place theirs), then shades
//! with the widget's pass ([`HudPass`]).
//!
//! `prepare` writes every quad's uniforms and mesh into the view's buffers
//! and makes what a draw binds; `paint` replays the draws. The pipelines,
//! textures and samplers are shared by every HUD view (the host keeps one
//! [`HudRenderer`]); each view (a tab's) has its own buffers.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, LazyLock};

use blam_shade::interface::{TextureKind, UniformBlock, ValueType};
use blam_sim::bitmaps::bitmap_images::{Gen3Bitmap, Image, ImageTexels};
use blam_sim::interface::chud::chud_globals_definitions::{Curvature, Sphere};
use blam_sim::interface::chud::chud_layout::{curvature_basis, safe_area};
use blam_tags::render_method::AlphaBlendMode;

use super::chud_draw::{Blend, HudQuad, HudScene, Look, quad_mesh};
use super::chud_shader_definitions::{BITMAPS_PASS, HUD_BLOCK_BYTES, HudPass, HudVertex};
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_errors::with_error_scope;
use crate::render_methods::render_method_submit;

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
    /// The target's size, in pixels.
    pub target: [u32; 2],
    /// The host's frame, for letting go of views no longer drawn.
    pub frame: u64,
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
    /// Each pass's uniform bind group over `uniforms`, by pass
    /// ([`arc_id`]): a pass made again is a new key, so a group made for
    /// another uniform layout is never bound to it.
    groups: HashMap<usize, Arc<wgpu::BindGroup>>,
    draws: Vec<Draw>,
    /// Where it draws, in pixels; `None` when nothing of it is in view.
    viewport: Option<Pixels>,
    last_frame: u64,
}

/// A pass on the GPU, and its pipelines by blend.
struct PassGpu {
    /// What it was made from: a pass of the same key made again (another
    /// kit's, or reloaded) replaces it.
    source: Arc<HudPass>,
    uniform_layout: wgpu::BindGroupLayout,
    texture_layout: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    vertex: wgpu::ShaderModule,
    pixel: wgpu::ShaderModule,
    buffers: Vec<wgpu::VertexAttribute>,
    pipelines: HashMap<Blend, Option<Arc<wgpu::RenderPipeline>>>,
    /// Texture bind groups.
    texture_groups: HashMap<TextureGroupKey, Arc<wgpu::BindGroup>>,
}

/// A texture bind group's bitmap (`None`: the blank texture), its
/// sampler ([`Sampling`]), and a Halo 2 shader's own bitmaps. Bitmaps go
/// by the image they were made from ([`arc_id`]), so a re-uploaded one,
/// or another kit's at the same path, gets a group of its own.
type TextureGroupKey = (Option<usize>, Sampling, Option<Arc<str>>);

/// How a quad samples its bitmaps: repeating across or clamped, and
/// magnified crisp or smooth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Sampling {
    repeats: bool,
    crisp: bool,
}

/// What identifies a pass or an image on the GPU: the `Arc` it was made
/// from. Every view and kit has its own, so two never share or swap one;
/// the cache keeps the `Arc`, so its address can't be reused while kept.
fn arc_id<T: ?Sized>(arc: &Arc<T>) -> usize {
    Arc::as_ptr(arc).cast::<()>() as usize
}

/// How many frames a pass or bitmap no view drew stays on the GPU.
const GPU_KEEP_FRAMES: u64 = 600;

/// A bitmap on the GPU, and the image it was made from.
struct HudTexture {
    /// What it was made from, kept so the address it's keyed by
    /// ([`arc_id`]) isn't another image's while it's here.
    _image: Arc<Image>,
    view: Option<wgpu::TextureView>,
    /// The last frame a view drew it.
    used: u64,
}

/// A pass made on the GPU (or why it couldn't be), and the last frame a
/// view drew with it.
struct PassEntry {
    made: Result<PassGpu, String>,
    used: u64,
}

/// What every HUD view shares, with each view's buffers.
pub struct HudRenderer {
    gpu: Gpu,
    target: wgpu::TextureFormat,
    /// By the `HudPass` each was made from ([`arc_id`]).
    passes: HashMap<usize, PassEntry>,
    /// By the decoded image each was made from ([`arc_id`]).
    textures: HashMap<usize, HudTexture>,
    /// The frame being prepared, for what it uses.
    frame: u64,
    /// What a quad with no bitmap samples.
    blank: wgpu::TextureView,
    /// By [`Sampling`]: across, clamped to the sprite's edge or repeating
    /// (a sliding window, the compass past north); magnified smooth, as
    /// the game draws, or crisp.
    samplers: HashMap<Sampling, wgpu::Sampler>,
    views: HashMap<u64, View>,
    alignment: u64,
    /// What couldn't be made, for the host to say.
    notes: Vec<String>,
}

/// A bitmap drawn larger than its pixels is smoothed between them, as the
/// game draws it, or with `crisp` shows them as squares; drawn smaller, its pixels are averaged
/// through its mip levels, as the game does.
fn sampler(gpu: &Gpu, sampling: Sampling) -> wgpu::Sampler {
    gpu.device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("hud sampler"),
        address_mode_u: if sampling.repeats { wgpu::AddressMode::Repeat } else { wgpu::AddressMode::ClampToEdge },
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: if sampling.crisp { wgpu::FilterMode::Nearest } else { wgpu::FilterMode::Linear },
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        // (No anisotropic filtering: wgpu allows it only with every filter
        // linear.)
        anisotropy_clamp: 1,
        ..Default::default()
    })
}

impl HudRenderer {
    /// Whether this was made for `gpu`'s device and the target `format`: a
    /// device recovered after one was lost needs another.
    pub fn fits(&self, gpu: &Gpu, format: wgpu::TextureFormat) -> bool {
        Arc::ptr_eq(&self.gpu.device, &gpu.device) && self.target == format
    }

    pub fn new(gpu: &Gpu, format: wgpu::TextureFormat) -> Self {
        let gpu = gpu.clone();
        let blank = blank_texture(&gpu);
        Self {
            target: format,
            notes: Vec::new(),
            passes: HashMap::new(),
            textures: HashMap::new(),
            frame: 0,
            blank,
            samplers: [false, true]
                .into_iter()
                .flat_map(|repeats| [false, true].map(|crisp| Sampling { repeats, crisp }))
                .map(|sampling| (sampling, sampler(&gpu, sampling)))
                .collect(),
            views: HashMap::new(),
            alignment: u64::from(gpu.limits.min_uniform_buffer_offset_alignment).max(16),
            gpu,
        }
    }

    /// The pass a quad draws with, made the first time it is asked for
    /// (`name` for a message if it can't be).
    fn pass(&mut self, name: &str, source: &Arc<HudPass>) -> Option<&mut PassGpu> {
        let frame = self.frame;
        let (gpu, notes) = (&self.gpu, &mut self.notes);
        let entry = self.passes.entry(arc_id(source)).or_insert_with(|| {
            let made = make_pass(gpu, source);
            if let Err(error) = &made {
                notes.push(format!("HUD pass {name}: {error}"));
            }
            PassEntry { made, used: frame }
        });
        entry.used = frame;
        entry.made.as_mut().ok()
    }

    /// A quad's bitmap on the GPU, uploaded the first time it is asked for.
    fn texture(&mut self, quad: &HudQuad) -> Option<wgpu::TextureView> {
        let image = quad.image.as_ref()?;
        self.texture_of(&image.bitmap)
    }

    /// The bitmap on the GPU, uploaded the first time it is asked for.
    fn texture_of(&mut self, bitmap: &Gen3Bitmap) -> Option<wgpu::TextureView> {
        let (decoded, texels, mips) = bitmap;
        let frame = self.frame;
        let gpu = &self.gpu;
        let texture = self.textures.entry(arc_id(decoded)).or_insert_with(|| HudTexture {
            _image: Arc::clone(decoded),
            view: upload_stored(gpu, decoded, *texels).or_else(|| upload_image(gpu, decoded, *texels, mips.as_deref())),
            used: frame,
        });
        texture.used = frame;
        texture.view.clone()
    }

    /// What couldn't be made since this was last asked: a pass or pipeline
    /// the device refused, whose widgets are left out.
    pub fn take_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.notes)
    }

    /// Writes `call`'s uniforms and meshes, and makes what its draws bind.
    pub fn prepare(&mut self, call: &HudFrame<'_>) {
        let frame = call.frame;
        self.frame = frame;
        self.views.retain(|_, view| view.last_frame + VIEW_KEEP_FRAMES >= frame);
        // What no view has drawn with for a while leaves the GPU, and the
        // bind groups made over it go with it.
        let before = (self.passes.len(), self.textures.len());
        self.passes.retain(|_, pass| pass.used + GPU_KEEP_FRAMES >= frame);
        self.textures.retain(|_, texture| texture.used + GPU_KEEP_FRAMES >= frame);
        if before.0 != self.passes.len() {
            let passes = &self.passes;
            for view in self.views.values_mut() {
                view.groups.retain(|id, _| passes.contains_key(id));
            }
        }
        if before.1 != self.textures.len() {
            let textures = &self.textures;
            for pass in self.passes.values_mut().filter_map(|pass| pass.made.as_mut().ok()) {
                pass.texture_groups.retain(|(bitmap, ..), _| bitmap.is_none_or(|id| textures.contains_key(&id)));
            }
            // A Halo 2 shader's own bitmaps aren't in the key by image, so
            // its groups are made again.
            for pass in self.passes.values_mut().filter_map(|pass| pass.made.as_mut().ok()) {
                pass.texture_groups.retain(|(_, _, maps), _| maps.is_none());
            }
        }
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
            self.plan(call, whole, viewport, &mut uniforms, &mut vertices, &mut planned);
        }
        let queue = Arc::clone(&self.gpu.queue);
        let view = self.view(call.view, uniforms.len() as u64, (vertices.len() * 4) as u64);
        view.last_frame = frame;
        view.viewport = viewport;
        if !uniforms.is_empty() {
            queue.write_buffer(&view.uniforms, 0, &uniforms);
        }
        if !vertices.is_empty() {
            let bytes: Vec<u8> = vertices.iter().flat_map(|value| value.to_ne_bytes()).collect();
            queue.write_buffer(&view.vertices, 0, &bytes);
        }
        // The uniform bind groups, over this view's buffer.
        let mut draws = Vec::with_capacity(planned.len());
        for plan in planned {
            let Some(PassEntry { made: Ok(pass), .. }) = self.passes.get(&plan.key) else {
                continue;
            };
            let view = self.views.get_mut(&call.view).expect("made above");
            let group = view
                .groups
                .entry(plan.key)
                .or_insert_with(|| Arc::new(uniform_group(&self.gpu, pass, &view.uniforms)))
                .clone();
            draws.push(Draw {
                pipeline: plan.pipeline,
                uniforms: group,
                offsets: plan.offsets,
                textures: plan.textures,
                vertices: plan.vertices,
            });
        }
        if let Some(view) = self.views.get_mut(&call.view) {
            view.draws = draws;
        }
    }

    /// The view's buffers, grown to hold `uniforms` and `vertices` bytes.
    fn view(&mut self, id: u64, uniforms: u64, vertices: u64) -> &mut View {
        let gpu = &self.gpu;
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
    fn plan(&mut self, call: &HudFrame<'_>, whole: Pixels, viewport: Pixels, uniforms: &mut Vec<u8>, vertices: &mut Vec<f32>, planned: &mut Vec<Planned>) {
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
            let texture = self.texture(quad);
            // A Halo 2 shader's own bitmaps, by sampler slot.
            let maps: Vec<(u32, wgpu::TextureView)> = match (&quad.maps, is_bitmaps) {
                (Some(maps), false) => maps
                    .maps
                    .iter()
                    .filter_map(|map| Some((map.slot, self.texture_of(&map.bitmap)?)))
                    .collect(),
                _ => Vec::new(),
            };
            let maps_key = quad.maps.as_ref().filter(|_| !is_bitmaps).map(|maps| Arc::clone(&maps.key));
            let wraps = quad.wraps;
            let bitmap_key = quad.image.as_ref().filter(|_| texture.is_some()).map(|image| arc_id(&image.bitmap.0));
            let target = self.target;
            let sampling = Sampling { repeats: wraps, crisp: scene.crisp_pixels };
            let sampler = self.samplers[&sampling].clone();
            let blank = self.blank.clone();
            let gpu = self.gpu.clone();
            let alignment = self.alignment;
            let Some(pass) = self.pass(key, source) else {
                continue;
            };
            let pipeline = match pipeline(&gpu, pass, quad.blend, target) {
                Ok(pipeline) => pipeline,
                Err(error) => {
                    if !error.is_empty() {
                        self.notes.push(error);
                    }
                    continue;
                }
            };
            let textures = pass
                .texture_groups
                .entry((bitmap_key, sampling, maps_key))
                .or_insert_with(|| {
                    let widget = texture.as_ref().unwrap_or(&blank);
                    Arc::new(texture_group(&gpu, &pass.source, &pass.texture_layout, widget, &maps, &sampler))
                })
                .clone();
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
            planned.push(Planned { key: arc_id(source), pipeline, offsets, textures, vertices: first..last });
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
    /// The pass's [`arc_id`].
    key: usize,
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
    pass: &HudPass,
    layout: &wgpu::BindGroupLayout,
    widget: &wgpu::TextureView,
    maps: &[(u32, wgpu::TextureView)],
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = pass
        .interface
        .textures
        .iter()
        .map(|texture| {
            // A Halo 2 stage names its sampler by register (`s1`).
            let slot = texture.name.strip_prefix('s').and_then(|slot| slot.parse().ok()).unwrap_or(texture.sampler_slot);
            let view = maps.iter().find(|(map, _)| *map == slot).map_or(widget, |(_, view)| view);
            wgpu::BindGroupEntry { binding: texture.binding, resource: wgpu::BindingResource::TextureView(view) }
        })
        .chain(
            pass.interface
                .samplers
                .iter()
                .map(|slot| wgpu::BindGroupEntry { binding: slot.binding, resource: wgpu::BindingResource::Sampler(sampler) }),
        )
        .collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("hud textures"), layout, entries: &entries })
}

/// The pass's block and the HUD's, over a view's uniform buffer.
fn uniform_group(gpu: &Gpu, pass: &PassGpu, buffer: &wgpu::Buffer) -> wgpu::BindGroup {
    let mut entries = Vec::with_capacity(2);
    if let Some(block) = &pass.source.interface.block {
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: 0, size: wgpu::BufferSize::new(u64::from(block.size)) }),
        });
    }
    entries.push(wgpu::BindGroupEntry {
        binding: 1,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: 0, size: wgpu::BufferSize::new(HUD_BLOCK_BYTES) }),
    });
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("hud uniforms"), layout: &pass.uniform_layout, entries: &entries })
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

fn make_pass(gpu: &Gpu, source: &Arc<HudPass>) -> Result<PassGpu, String> {
    let interface = &source.interface;
    if !interface.buffers.is_empty() {
        return Err("a HUD pass reading storage buffers".to_owned());
    }
    let buffers = interface
        .attributes
        .iter()
        .map(|input| attribute(&input.semantic, input.location, input.ty))
        .collect::<Result<Vec<_>, _>>()?;
    let made = with_error_scope(gpu, || {
        let device = &gpu.device;
        let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let uniform = |binding, size: u64| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: both,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(size),
            },
            count: None,
        };
        let mut uniforms = Vec::with_capacity(2);
        if let Some(block) = &interface.block {
            uniforms.push(uniform(0, u64::from(block.size)));
        }
        uniforms.push(uniform(1, HUD_BLOCK_BYTES));
        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("hud uniforms"), entries: &uniforms });
        let mut textures = Vec::new();
        for texture in &interface.textures {
            if texture.kind != TextureKind::D2 {
                return Err(format!("a {:?} texture, {}", texture.kind, texture.name));
            }
            textures.push(wgpu::BindGroupLayoutEntry {
                binding: texture.binding,
                visibility: both,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            });
        }
        for sampler in &interface.samplers {
            textures.push(wgpu::BindGroupLayoutEntry {
                binding: sampler.binding,
                visibility: both,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            });
        }
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("hud textures"), entries: &textures });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hud pass"),
            bind_group_layouts: &[Some(&uniform_layout), Some(&texture_layout)],
            immediate_size: 0,
        });
        let module = |label, text: &str, stage| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Glsl { shader: text.into(), stage, defines: &[] },
            })
        };
        let vertex = module("hud vertex", &source.vertex, wgpu::naga::ShaderStage::Vertex);
        let pixel = module("hud pixel", &source.pixel, wgpu::naga::ShaderStage::Fragment);
        Ok((uniform_layout, texture_layout, layout, vertex, pixel))
    })
    .map_err(|error| error.to_string())??;
    let (uniform_layout, texture_layout, layout, vertex, pixel) = made;
    Ok(PassGpu {
        source: Arc::clone(source),
        uniform_layout,
        texture_layout,
        layout,
        vertex,
        pixel,
        buffers,
        pipelines: HashMap::new(),
        texture_groups: HashMap::new(),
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

/// The pass's pipeline for `blend` (over a picture that stays opaque: some
/// shaders leave in their alpha what their blend reads, not how solid they
/// are), made the first time it is asked for.
fn pipeline(gpu: &Gpu, pass: &mut PassGpu, blend: Blend, target: wgpu::TextureFormat) -> Result<Arc<wgpu::RenderPipeline>, String> {
    if let Some(made) = pass.pipelines.get(&blend) {
        // It was said when it failed.
        return made.clone().ok_or_else(String::new);
    }
    let made = with_error_scope(gpu, || {
        gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hud quad"),
            layout: Some(&pass.layout),
            vertex: wgpu::VertexState {
                module: &pass.vertex,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: VERTEX_BYTES,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &pass.buffers,
                })],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &pass.pixel,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: target, blend: blend_state(blend), write_mask: wgpu::ColorWrites::COLOR })],
            }),
            multiview_mask: None,
            cache: None,
        })
    });
    let made = made.map(Arc::new).map_err(|error| format!("a HUD pipeline ({blend:?}): {error}"));
    pass.pipelines.insert(blend, made.as_ref().ok().cloned());
    made
}

/// A white pixel, for a quad with no bitmap.
fn blank_texture(gpu: &Gpu) -> wgpu::TextureView {
    let size = wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 };
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("hud blank"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) };
    gpu.queue.write_texture(texture.as_image_copy(), &[255; 4], layout, size);
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

/// A game bitmap's own blocks at their whole size, with the levels it
/// stores, uploaded as stored and read as `texels` say: the decode the CPU
/// keeps is capped for models, and a HUD draws its bitmaps near their size
/// on a whole screen (Reach's compass strip is 3072 wide). `None` for an
/// image with no stored blocks (text the HUD lays out itself, a recoloured
/// decode).
fn upload_stored(gpu: &Gpu, image: &Image, texels: ImageTexels) -> Option<wgpu::TextureView> {
    use crate::cache::texture_cache::OwnedTexture;
    use crate::rasterizer::rasterizer_textures::{TextureUpload, upload_raw, upload_texture};
    let (_, source) = render_method_submit::stored_blocks_texture(image, texels, false)?;
    let made = match source.load().ok()? {
        OwnedTexture::Bitmap { format, kind, width, height, mips, srgb, order, bytes } => {
            upload_texture(gpu, &TextureUpload { format, kind, width, height, mips, srgb, order, bytes: &bytes })
        }
        OwnedTexture::Raw { format, kind, width, height, mips, order, bytes } => {
            upload_raw(gpu, format, kind, width, height, mips, order, &bytes)
        }
    };
    made.ok().map(|texture| texture.view)
}

/// A decoded image as a texture: with the mip levels its bitmap stores, up
/// to the first that can't go up, or a chain made here where it stores none
/// at all. A stored chain that's empty stays so: the HUD's double- and
/// triple-sized art draws from its full size, as sharp as in game.
fn upload_image(gpu: &Gpu, image: &Image, texels: ImageTexels, mips: Option<&[Image]>) -> Option<wgpu::TextureView> {
    use crate::rasterizer::rasterizer_textures as textures;
    let Image::Flat(base) = image else {
        return None;
    };
    if !image.whole() || base.width == 0 || base.height == 0 {
        return None;
    }
    let mut bytes = base.rgba.to_vec();
    let mut levels = 1;
    match mips {
        Some(mips) => {
            for mip in textures::whole_levels(image, mips) {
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
    let format = match texels {
        ImageTexels::Linear => wgpu::TextureFormat::Rgba8Unorm,
        ImageTexels::Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
        ImageTexels::Signed => {
            bytes.iter_mut().for_each(|byte| *byte = byte.wrapping_sub(128));
            wgpu::TextureFormat::Rgba8Snorm
        }
    };
    let (width, height) = (u32::try_from(base.width).ok()?, u32::try_from(base.height).ok()?);
    textures::upload_raw(gpu, format, textures::TextureKind::D2, width, height, levels, blam_tags::bitmap::SubresourceOrder::ChainMajor, &bytes)
        .ok()
        .map(|texture| texture.view)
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
