//! Stages without meshes: a triangle over the whole target, and copies of color
//! and depth.
//!
//! A full-screen stage binds group 0 alone: the targets it reads as textures 0,
//! 1, ... in the order of [`TargetSet::inputs`], read texel by texel without a
//! sampler, then its constants. The constants lie in the frame's upload ring and
//! are bound with a dynamic offset, so a bind group serves frame after frame
//! until a target or the ring's buffer is another one.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use blam_shade::stage::{ShaderId, ShaderStage};

use crate::cache::ResourceCaches;
#[cfg(debug_assertions)]
use crate::rasterizer::rasterizer_constants::screen_texture_names;
use crate::rasterizer::rasterizer_dynamic_buffer::{RingSlice, RingUse, UploadRing};
use crate::rasterizer::rasterizer_errors::{CreateError, create};
use crate::rasterizer::rasterizer_render_targets::{DEPTH_CLEAR, hdr_target_format};
use crate::rasterizer::rasterizer_states::PipelineLayoutKey;
use crate::rasterizer::rasterizer_wgsl::SCREEN_TRIANGLE_WGSL;
use crate::rasterizer::{
    CompareKey, Gpu, GpuTexture, PassState, PipelineDesc, PipelineKey, PipelineState, StencilKey, TargetSetId, VertexLayoutId,
};
use crate::render::render::read_only_state;
use crate::render::render_frame_graph::StageFormats;
use crate::render::render_prepare::{Pending, PrepareCx};
use crate::render::render_stages::{FullScreenBinding, FullScreenShader, FullScreenStage, StageKind, TargetRef, TargetSet};

/// App frames a bind group outlives its last use. It keeps the textures it
/// binds alive, and a full set of targets is hundreds of megabytes: once a view
/// has another size, those of the old one must not stay for long.
const UNUSED: u64 = 4;

/// Stages without meshes: full-screen passes, copies of color and depth. Keeps
/// their bind groups and the depth copy's pipelines.
pub(crate) struct ScreenStages {
    app_frame: u64,
    layouts: HashMap<GroupLayout, Arc<wgpu::BindGroupLayout>>,
    /// Some dozens, found by comparing handles.
    groups: Vec<KeptGroup>,
    /// By the destination's format and whether the stencil is copied too.
    copies: HashMap<(wgpu::TextureFormat, bool), CopyPipelines>,
    /// Copies between targets of two sizes, by format.
    scaled: Mutex<HashMap<wgpu::TextureFormat, Arc<wgpu::util::TextureBlitter>>>,
    #[cfg(debug_assertions)]
    texture_names: HashMap<ShaderId, Vec<(u32, Box<str>)>>,
}

/// One stage, ready to record.
pub(crate) struct PreparedScreen {
    work: Work,
    #[cfg(debug_assertions)]
    pub texel_reads: Option<TexelReads>,
}

/// Real bound textures, by shader name; the shader has already cached the
/// names used by translated pixel-position loads.
#[cfg(debug_assertions)]
pub(crate) struct TexelReads {
    pub fragment: Arc<ShaderStage>,
    pub sizes: Vec<(Box<str>, [u32; 2])>,
}

#[cfg(debug_assertions)]
impl TexelReads {
    pub fn check(&self, stage: &str, size: [u32; 2]) {
        use std::collections::HashSet;

        type Warning = (ShaderId, Box<str>, [u32; 2], [u32; 2]);
        static WARNED: LazyLock<Mutex<HashSet<Warning>>> = LazyLock::new(Mutex::default);
        let bound_size = |name: &str| self.sizes.iter().find(|(bound, _)| &**bound == name).map(|(_, size)| *size);
        for name in self.fragment.texels_read_outside(size, bound_size) {
            let Some(input) = bound_size(name) else { continue };
            let mut warned = WARNED.lock().unwrap_or_else(PoisonError::into_inner);
            if warned.len() < 1024 && warned.insert((self.fragment.id(), name.into(), input, size)) {
                eprintln!("{stage}: {} reads {name} ({input:?}) at the pixel position of a {size:?} target", self.fragment.label());
            }
        }
    }
}

enum Work {
    /// `offset`: of the constants, if the stage has any.
    Draw { pipeline: Arc<wgpu::RenderPipeline>, group: wgpu::BindGroup, offset: Option<u32> },
    Color(Box<[GpuTexture; 2]>),
    Depth(Box<DepthCopy>),
}

struct DepthCopy {
    label: &'static str,
    to: GpuTexture,
    pipelines: CopyPipelines,
    /// The source's depth.
    depth: wgpu::BindGroup,
    /// The source's stencil, where both sides have one.
    stencil: Option<wgpu::BindGroup>,
}

/// The one that copies depth, then where the stencil is copied too the eight
/// that each copy a bit of it, lowest first.
type CopyPipelines = Arc<[Arc<wgpu::RenderPipeline>]>;

/// A bind group and what it binds. The handles keep their objects alive, so
/// equal ones are always the same objects.
struct KeptGroup {
    layout: GroupLayout,
    views: Vec<wgpu::TextureView>,
    /// The ring's buffer and the bytes bound of it.
    constants: Option<(wgpu::Buffer, u64)>,
    group: wgpu::BindGroup,
    used: u64,
}

/// What group 0 of a stage holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum GroupLayout {
    FullScreen { inputs: usize, constants: Option<wgpu::BufferBindingType> },
    CopiedDepth,
    CopiedStencil,
}

impl GroupLayout {
    fn create(self, gpu: &Gpu) -> Result<Arc<wgpu::BindGroupLayout>, CreateError> {
        let entries = self.entries();
        create(gpu, || Arc::new(gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("screen stage"), entries: &entries,
        })))
    }

    fn entries(self) -> Vec<wgpu::BindGroupLayoutEntry> {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty, count: None };
        let texture = |binding, sample_type| {
            entry(binding, wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false })
        };
        // Not every target can be filtered (32-bit floats, depth).
        let unfiltered = wgpu::TextureSampleType::Float { filterable: false };
        match self {
            Self::FullScreen { inputs, constants } => {
                let buffer = |ty| entry(inputs as u32, wgpu::BindingType::Buffer { ty, has_dynamic_offset: true, min_binding_size: None });
                (0..inputs as u32).map(|binding| texture(binding, unfiltered)).chain(constants.map(buffer)).collect()
            }
            Self::CopiedDepth => vec![texture(0, unfiltered)],
            Self::CopiedStencil => vec![texture(0, wgpu::TextureSampleType::Uint)],
        }
    }

    /// The part of a texture of `format` that is bound: a shader reads depth or
    /// stencil, never both through one view.
    fn aspect(self, format: wgpu::TextureFormat) -> wgpu::TextureAspect {
        match self {
            Self::CopiedStencil => wgpu::TextureAspect::StencilOnly,
            Self::FullScreen { .. } | Self::CopiedDepth => {
                if format.has_depth_aspect() && format.has_stencil_aspect() { wgpu::TextureAspect::DepthOnly } else { wgpu::TextureAspect::All }
            }
        }
    }
}

impl ScreenStages {
    pub(crate) fn buffers(&self) -> impl Iterator<Item = &wgpu::Buffer> {
        self.groups.iter().filter_map(|group| group.constants.as_ref().map(|(buffer, _)| buffer))
    }

    pub fn new() -> Self {
        Self {
            app_frame: 0, layouts: HashMap::new(), groups: Vec::new(), copies: HashMap::new(),
            scaled: Mutex::default(),
            #[cfg(debug_assertions)]
            texture_names: HashMap::new(),
        }
    }

    /// For a stage of kind `FullScreen` or `Copy`; `None`: its pipeline is
    /// pending (counted), or the frame has no texture for what it draws into,
    /// and the stage is left out. `Invalid` says what is wrong with the stage,
    /// for good.
    pub fn prepare(
        &mut self,
        cx: &PrepareCx<'_>,
        stage: u16,
        uploads: &mut UploadRing,
        caches: &mut ResourceCaches,
        pending: &mut Pending,
    ) -> Result<Option<PreparedScreen>, CreateError> {
        let Some(desc) = cx.recipe.stages.get(usize::from(stage)) else { return Ok(None) };
        match &desc.kind {
            StageKind::FullScreen(screen) => self.full_screen(cx, stage, screen, uploads, caches, pending),
            StageKind::Copy { from, to } => self.copy_between(cx, stage, [*from, *to], caches, pending),
            StageKind::Draw(_) | StageKind::Clear | StageKind::Hook(_) => Ok(None),
        }
    }

    fn full_screen(
        &mut self,
        cx: &PrepareCx<'_>,
        stage: u16,
        screen: &FullScreenStage,
        uploads: &mut UploadRing,
        caches: &ResourceCaches,
        pending: &mut Pending,
    ) -> Result<Option<PreparedScreen>, CreateError> {
        let gpu = cx.gpu;
        let desc = &cx.recipe.stages[usize::from(stage)];
        let Some((color_formats, depth_format)) = attached(cx, stage, &desc.targets) else { return Ok(None) };
        let hdr = cx.compiled.targets.iter().find(|target| target.id == TargetRef::Hdr);
        let hdr = hdr.map_or_else(|| hdr_target_format(gpu, cx.recipe.hdr), |target| target.format);
        let (fragment, binding) = program(screen, hdr, gpu.limits.max_uniform_buffer_binding_size);
        let fragment = match &screen.shader {
            FullScreenShader::Pass(pass) => pass,
            FullScreenShader::One(_) | FullScreenShader::ByHdr { .. } => cx.recipe.shaders.iter()
                .find(|shader| shader.id() == fragment)
                .ok_or_else(|| invalid("its shader is not among the frame's"))?,
        };
        let inputs: Option<Vec<&GpuTexture>> = desc.targets.inputs.iter().map(|&id| texture_of(cx, stage, id)).collect();
        let Some(inputs) = inputs else { return Err(invalid("it reads a target the frame does not have")) };
        let rows = screen.constants.as_deref().unwrap_or_default();
        let constants = match binding {
            Some(ty) => Some((ty, constant_bytes(rows.len(), ty, &gpu.limits)?)),
            None => None,
        };

        let bound = GroupLayout::FullScreen { inputs: inputs.len(), constants: binding };
        let layout = self.layout(gpu, bound)?;
        let state = desc.state.clone().unwrap_or_else(replacing_state);
        let key = PipelineKey {
            vertex: SCREEN_VERTEX.id(),
            fragment: Some(fragment.id()),
            layout: VertexLayoutId(0),
            bind_layout: PipelineLayoutKey::FullScreen { inputs: inputs.len(), constants: binding },
            targets: cx.sets[usize::from(stage)],
            state: if desc.depth_read_only { read_only_state(state) } else { state },
        };
        let (label, fragment) = (desc.id.name(), Arc::clone(fragment));
        #[cfg(debug_assertions)]
        let texel_reads = if desc.content == crate::render::render_stages::Content::Overwrite {
            let names = self.texture_names.entry(fragment.id()).or_insert_with(|| screen_texture_names(&fragment));
            let sizes: Vec<_> = names.iter().filter_map(|(binding, name)| {
                let [width, height, _] = inputs.get(*binding as usize)?.size;
                Some((name.clone(), [width, height]))
            }).collect();
            (!sizes.is_empty()).then(|| TexelReads { fragment: Arc::clone(&fragment), sizes })
        } else {
            None
        };
        let build = move || PipelineDesc {
            label: label.to_owned(),
            vertex: Arc::clone(&SCREEN_VERTEX),
            fragment: Some(fragment),
            buffers: Vec::new(),
            bind_group_layouts: vec![Some(layout)],
            color_formats,
            depth_format,
            state: PassState::default(),
            sample_count: 1,
        };
        let pipeline = match caches.pipelines.get_or_request_first(&key, build) {
            PipelineState::Ready(pipeline) => pipeline,
            PipelineState::Pending => {
                pending.pipelines += 1;
                return Ok(None);
            }
            PipelineState::Failed(why) => return Err(failed(caches, why)),
        };

        let slice = match constants {
            Some((ty, bytes)) => Some(write_rows(gpu, uploads, ty, rows, bytes)?),
            None => None,
        };
        let bytes = slice.as_ref().map(|slice| (&slice.buffer, slice.range.end - slice.range.start));
        let group = self.group(gpu, bound, &inputs, bytes)?;
        let offset = slice.as_ref().map(|slice| slice.range.start as u32);
        Ok(Some(PreparedScreen {
            work: Work::Draw { pipeline, group, offset },
            #[cfg(debug_assertions)]
            texel_reads,
        }))
    }

    fn copy_between(
        &mut self,
        cx: &PrepareCx<'_>,
        stage: u16,
        [from, to]: [TargetRef; 2],
        caches: &ResourceCaches,
        pending: &mut Pending,
    ) -> Result<Option<PreparedScreen>, CreateError> {
        const DIFFER: &str = "it copies between targets that differ or are missing";
        let (Some(source), Some(dest)) = (texture_of(cx, stage, from), texture_of(cx, stage, to)) else { return Err(invalid(DIFFER)) };
        if from == to || source.size != dest.size {
            return Err(invalid(DIFFER));
        }
        if !source.format.has_depth_aspect() || !dest.format.has_depth_aspect() {
            if source.format != dest.format {
                return Err(invalid(DIFFER));
            }
            return Ok(Some(PreparedScreen {
                work: Work::Color(Box::new([source.clone(), dest.clone()])),
                #[cfg(debug_assertions)]
                texel_reads: None,
            }));
        }
        let with_stencil = source.format.has_stencil_aspect() && dest.format.has_stencil_aspect();
        let Some(pipelines) = self.copy_pipelines(cx.gpu, dest.format, with_stencil, caches, pending)? else { return Ok(None) };
        let depth = self.group(cx.gpu, GroupLayout::CopiedDepth, &[source], None)?;
        let stencil = if with_stencil { Some(self.group(cx.gpu, GroupLayout::CopiedStencil, &[source], None)?) } else { None };
        let label = cx.recipe.stages[usize::from(stage)].id.name();
        let copy = DepthCopy { label, to: dest.clone(), pipelines, depth, stencil };
        Ok(Some(PreparedScreen {
            work: Work::Depth(Box::new(copy)),
            #[cfg(debug_assertions)]
            texel_reads: None,
        }))
    }

    /// The pipelines of a copy into a depth target of format `dest`; `None`:
    /// some are pending (counted).
    fn copy_pipelines(
        &mut self,
        gpu: &Gpu,
        dest: wgpu::TextureFormat,
        with_stencil: bool,
        caches: &ResourceCaches,
        pending: &mut Pending,
    ) -> Result<Option<CopyPipelines>, CreateError> {
        if let Some(made) = self.copies.get(&(dest, with_stencil)) {
            return Ok(Some(Arc::clone(made)));
        }
        let shaders = &*COPY_SHADERS;
        let targets = depth_alone(dest);
        let mut wanted = vec![(&shaders.depth, depth_copy_state(), self.layout(gpu, GroupLayout::CopiedDepth)?)];
        if with_stencil {
            let layout = self.layout(gpu, GroupLayout::CopiedStencil)?;
            wanted.extend((0..8).map(|bit| (&shaders.stencil, stencil_copy_state(bit), Arc::clone(&layout))));
        }
        // All are asked for before any is waited for, so they build together.
        let asked: Vec<PipelineState> = wanted
            .into_iter()
            .map(|(fragment, state, layout)| {
                let key = PipelineKey {
                    vertex: shaders.vertex.id(),
                    fragment: Some(fragment.id()),
                    layout: VertexLayoutId(0),
                    bind_layout: PipelineLayoutKey::DepthCopy,
                    targets,
                    state,
                };
                let fragment = Arc::clone(fragment);
                caches.pipelines.get_or_request_first(&key, move || PipelineDesc {
                    label: fragment.label().to_owned(),
                    vertex: Arc::clone(&COPY_SHADERS.vertex),
                    fragment: Some(fragment),
                    buffers: Vec::new(),
                    bind_group_layouts: vec![Some(layout)],
                    color_formats: Vec::new(),
                    depth_format: Some(dest),
                    state: PassState::default(),
                    sample_count: 1,
                })
            })
            .collect();
        let count = asked.len();
        let mut made = Vec::with_capacity(count);
        for state in asked {
            match state {
                PipelineState::Ready(pipeline) => made.push(pipeline),
                PipelineState::Pending => {}
                PipelineState::Failed(why) => return Err(failed(caches, why)),
            }
        }
        if made.len() < count {
            pending.pipelines += (count - made.len()) as u32;
            return Ok(None);
        }
        let made = CopyPipelines::from(made);
        self.copies.insert((dest, with_stencil), Arc::clone(&made));
        Ok(Some(made))
    }

    fn layout(&mut self, gpu: &Gpu, layout: GroupLayout) -> Result<Arc<wgpu::BindGroupLayout>, CreateError> {
        if let Some(made) = self.layouts.get(&layout) {
            return Ok(Arc::clone(made));
        }
        let made = layout.create(gpu)?;
        self.layouts.insert(layout, Arc::clone(&made));
        Ok(made)
    }

    /// The group of logical texture views and, behind them, `constants`: a
    /// buffer and how much of it is bound.
    fn group(
        &mut self,
        gpu: &Gpu,
        layout: GroupLayout,
        textures: &[&GpuTexture],
        constants: Option<(&wgpu::Buffer, u64)>,
    ) -> Result<wgpu::BindGroup, CreateError> {
        let same = |kept: &&mut KeptGroup| {
            kept.layout == layout
                && kept.views.iter().eq(textures.iter().map(|texture| &texture.view))
                && kept.constants.as_ref().map(|(buffer, size)| (buffer, *size)) == constants
        };
        if let Some(kept) = self.groups.iter_mut().find(same) {
            kept.used = self.app_frame;
            return Ok(kept.group.clone());
        }
        let bound = self.layout(gpu, layout)?;
        let group = create(gpu, || {
            let view = |texture: &GpuTexture| {
                let aspect = layout.aspect(texture.format);
                if aspect == wgpu::TextureAspect::All {
                    texture.view.clone()
                } else {
                    texture.texture.create_view(&wgpu::TextureViewDescriptor { label: Some("screen stage input"), aspect, ..Default::default() })
                }
            };
            let views: Vec<wgpu::TextureView> = textures.iter().copied().map(view).collect();
            let mut resources: Vec<wgpu::BindingResource<'_>> = views.iter().map(wgpu::BindingResource::TextureView).collect();
            if let Some((buffer, size)) = constants {
                resources.push(wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: 0, size: wgpu::BufferSize::new(size) }));
            }
            let entries: Vec<wgpu::BindGroupEntry<'_>> =
                (0..).zip(resources).map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource }).collect();
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("screen stage"), layout: &bound, entries: &entries })
        })?;
        self.groups.push(KeptGroup {
            layout,
            views: textures.iter().map(|texture| texture.view.clone()).collect(),
            constants: constants.map(|(buffer, size)| (buffer.clone(), size)),
            group: group.clone(),
            used: self.app_frame,
        });
        Ok(group)
    }

    /// A full-screen draw, inside the pass that `PassPlan` opened. Viewport,
    /// scissor, stencil reference and blend constant are the caller's.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, screen: &PreparedScreen) {
        match &screen.work {
            Work::Draw { pipeline, group, offset } => {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, group, offset.as_slice());
                pass.draw(0..3, 0..1);
            }
            Work::Color(_) | Work::Depth(_) => {}
        }
    }

    /// `Node::Copy`, outside a pass. Color by a texture copy, depth with
    /// stencil by a pass of its own.
    pub fn copy(&self, encoder: &mut wgpu::CommandEncoder, screen: &PreparedScreen) {
        match &screen.work {
            Work::Color(sides) => {
                let [from, to] = &**sides;
                self.copy_color(encoder, from, to);
            }
            Work::Depth(copy) => copy.record(encoder),
            Work::Draw { .. } => {}
        }
    }

    /// `CopyBefore`: color, whole target. Both are of one format and size.
    pub fn copy_color(&self, encoder: &mut wgpu::CommandEncoder, from: &GpuTexture, to: &GpuTexture) {
        let [width, height, _] = to.size;
        let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
        encoder.copy_texture_to_texture(from.texture.as_image_copy(), to.texture.as_image_copy(), size);
    }

    /// `CopyBefore` between targets of one format and two sizes: a filtered
    /// quad over the whole of `to`, as Halo 2 copies its picture for the water
    /// (Sapien `0xA69F10`).
    pub fn copy_color_scaled(&self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, from: &GpuTexture, to: &GpuTexture) {
        let blitter = {
            let mut scaled = self.scaled.lock().unwrap_or_else(PoisonError::into_inner);
            Arc::clone(scaled.entry(to.format).or_insert_with(|| {
                Arc::new(wgpu::util::TextureBlitterBuilder::new(&gpu.device, to.format).sample_type(wgpu::FilterMode::Linear).build())
            }))
        };
        blitter.copy(&gpu.device, encoder, &from.view, &to.view);
    }

    /// Once an app frame, before the first view: lets go of the bind groups
    /// that nothing used for a while.
    pub fn trim(&mut self, app_frame: u64) {
        self.app_frame = app_frame;
        self.groups.retain(|kept| app_frame.saturating_sub(kept.used) <= UNUSED);
    }
}

impl DepthCopy {
    /// The depth is cleared, then written everywhere. The stencil is cleared
    /// and copied bit by bit where both sides have one, else kept.
    fn record(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some((depth, by_bit)) = self.pipelines.split_first() else { return };
        let stencil_ops = self.to.format.has_stencil_aspect().then_some(wgpu::Operations {
            load: if self.stencil.is_some() { wgpu::LoadOp::Clear(0) } else { wgpu::LoadOp::Load },
            store: wgpu::StoreOp::Store,
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(self.label),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.to.view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(DEPTH_CLEAR), store: wgpu::StoreOp::Store }),
                stencil_ops,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(depth);
        pass.set_bind_group(0, &self.depth, &[]);
        pass.draw(0..3, 0..1);
        if let Some(stencil) = &self.stencil {
            // The write mask of each pipeline lets one bit of it through.
            pass.set_stencil_reference(0xff);
            for (bit, pipeline) in (0u32..).zip(by_bit) {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, stencil, &[]);
                pass.draw(0..3, bit..bit + 1);
            }
        }
    }
}

fn invalid(why: &str) -> CreateError {
    CreateError::Invalid(why.to_owned())
}

/// Why a stage has no pipeline. One that found no memory gets another try when
/// some was given back, so that is not the stage's fault.
fn failed(caches: &ResourceCaches, why: String) -> CreateError {
    if caches.pipelines.lacked_memory() { CreateError::OutOfMemory } else { CreateError::Invalid(why) }
}

/// The texture `id` means in stage `stage`.
fn texture_of<'a>(cx: &PrepareCx<'a>, stage: u16, id: TargetRef) -> Option<&'a GpuTexture> {
    cx.targets.get(cx.compiled.target_at(stage, id)?)
}

/// The formats `stage` draws into. `None`: the frame has no texture for one of
/// its targets, so nobody reads what it draws.
fn attached(cx: &PrepareCx<'_>, stage: u16, targets: &TargetSet) -> Option<StageFormats> {
    let format = |id: TargetRef| Some(cx.compiled.targets.get(cx.compiled.target_at(stage, id)?)?.format);
    let color = targets.color.iter().map(|&id| format(id).map(Some)).collect::<Option<Vec<_>>>()?;
    let depth = match targets.depth {
        Some(id) => Some(format(id)?),
        None => None,
    };
    Some((color, depth))
}

/// The name [`target_sets`](crate::render::render_frame_graph::target_sets)
/// gives to a depth target of `format` with no color beside it. A copy's stage
/// attaches nothing itself, so the frame's own list has none for it.
fn depth_alone(format: wgpu::TextureFormat) -> TargetSetId {
    let formats: StageFormats = (Vec::new(), Some(format));
    let mut hasher = DefaultHasher::new();
    formats.hash(&mut hasher);
    TargetSetId(hasher.finish() as u32)
}

/// The fragment shader of `stage` where the light has format `hdr`, and how its
/// constants are bound on a device that binds at most `uniform_limit` bytes as
/// uniforms.
fn program(stage: &FullScreenStage, hdr: wgpu::TextureFormat, uniform_limit: u64) -> (ShaderId, Option<wgpu::BufferBindingType>) {
    const UNIFORM: wgpu::BufferBindingType = wgpu::BufferBindingType::Uniform;
    const STORAGE: wgpu::BufferBindingType = wgpu::BufferBindingType::Storage { read_only: true };
    let of = |rgba: ShaderId, packed: ShaderId| if hdr == wgpu::TextureFormat::Rg11b10Ufloat { packed } else { rgba };
    let bytes = stage.constants.as_deref().map(|rows| size_of_val(rows) as u64);
    match stage.shader {
        FullScreenShader::Pass(ref shader) => (shader.id(), bytes.map(|_| UNIFORM)),
        FullScreenShader::One(shader) => (shader, bytes.map(|_| UNIFORM)),
        FullScreenShader::ByHdr { rgba, packed, binding } => {
            let Some(bytes) = bytes else { return (of(rgba, packed), None) };
            match binding {
                FullScreenBinding::Storage => (of(rgba, packed), Some(STORAGE)),
                FullScreenBinding::UniformOrStorage { rgba, packed } if bytes > uniform_limit => (of(rgba, packed), Some(STORAGE)),
                FullScreenBinding::Uniform | FullScreenBinding::UniformOrStorage { .. } => (of(rgba, packed), Some(UNIFORM)),
            }
        }
    }
}

/// The note of a pass whose constants are a storage buffer on a device that
/// has none in the fragment stage.
const NO_FRAGMENT_STORAGE: &str = "its constants are a storage buffer read by the fragment stage, and this device has no storage buffers there";

/// Bytes that `rows` rows of constants take, at least one row's, or why this
/// device cannot bind them.
fn constant_bytes(rows: usize, ty: wgpu::BufferBindingType, limits: &wgpu::Limits) -> Result<u64, CreateError> {
    let bytes = (rows.max(1) as u64).saturating_mul(16);
    let (what, most) = match ty {
        wgpu::BufferBindingType::Uniform => ("uniform", limits.max_uniform_buffer_binding_size),
        // Every full-screen pass binds its constants to the fragment stage only.
        // Without storage buffers there it is refused, the reason noted: no
        // other pass stands in (Halo 4's curve with two 32-cubed tables).
        wgpu::BufferBindingType::Storage { .. } if limits.max_storage_buffers_per_shader_stage == 0 => {
            return Err(invalid(NO_FRAGMENT_STORAGE));
        }
        wgpu::BufferBindingType::Storage { .. } => ("storage", limits.max_storage_buffer_binding_size),
    };
    let most = most.min(limits.max_buffer_size);
    if bytes > most {
        return Err(CreateError::Invalid(format!("it needs {bytes} bytes of {what} constants and the device allows {most}")));
    }
    Ok(bytes)
}

/// `rows` in the frame's ring, `bytes` long.
fn write_rows(gpu: &Gpu, uploads: &mut UploadRing, ty: wgpu::BufferBindingType, rows: &[[f32; 4]], bytes: u64) -> Result<RingSlice, CreateError> {
    let what = match ty {
        wgpu::BufferBindingType::Uniform => RingUse::Uniform,
        wgpu::BufferBindingType::Storage { .. } => RingUse::Storage,
    };
    let mut room = uploads.reserve(gpu, what, bytes)?;
    let (words, _) = room.bytes_mut().as_chunks_mut::<4>();
    for (to, value) in words.iter_mut().zip(rows.as_flattened()) {
        *to = value.to_le_bytes();
    }
    Ok(uploads.write_reserved(room))
}

/// Every channel replaced, nothing tested: a stage without a state of its own.
fn replacing_state() -> PassState {
    PassState {
        depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4],
        ..PassState::default()
    }
}

/// Depth written, always passing.
fn depth_copy_state() -> PassState {
    PassState { depth_write: true, depth_compare: CompareKey::new(wgpu::CompareFunction::Always), ..PassState::default() }
}

/// Stencil bit `bit` replaced with the reference's, always passing; depth
/// neither tested nor written.
fn stencil_copy_state(bit: u32) -> PassState {
    let face = wgpu::StencilFaceState {
        compare: wgpu::CompareFunction::Always,
        fail_op: wgpu::StencilOperation::Keep,
        depth_fail_op: wgpu::StencilOperation::Replace,
        pass_op: wgpu::StencilOperation::Replace,
    };
    let stencil = wgpu::StencilState { front: face, back: face, read_mask: 0xff, write_mask: 1 << bit };
    PassState { depth_compare: CompareKey::new(wgpu::CompareFunction::Always), stencil: StencilKey::new(&stencil), ..PassState::default() }
}

/// The triangle every full-screen stage draws.
static SCREEN_VERTEX: LazyLock<Arc<ShaderStage>> = LazyLock::new(|| ShaderStage::wgsl("full screen", SCREEN_TRIANGLE_WGSL, "vs_screen"));

/// Supply the stages shared across pictures to the previous run's pipeline list.
pub(crate) fn request_screen_stages(sink: &crate::main::load_pool::RequestSink, level: bool) {
    sink.stage(&SCREEN_VERTEX);
    if level {
        sink.stage(&COPY_SHADERS.vertex);
        sink.stage(&COPY_SHADERS.depth);
        sink.stage(&COPY_SHADERS.stencil);
    }
}

/// Reconstruct only layouts produced by the live screen and copy paths.
pub(crate) fn replay_layout(gpu: &Gpu, key: &PipelineKey) -> Option<Arc<wgpu::BindGroupLayout>> {
    let fragment = key.fragment?;
    let layout = match key.bind_layout {
        PipelineLayoutKey::FullScreen { inputs, constants } if key.vertex == SCREEN_VERTEX.id()
            && inputs <= gpu.limits.max_sampled_textures_per_shader_stage as usize => GroupLayout::FullScreen { inputs, constants },
        PipelineLayoutKey::DepthCopy if key.vertex == COPY_SHADERS.vertex.id() => {
            if fragment == COPY_SHADERS.depth.id() {
                GroupLayout::CopiedDepth
            } else if fragment == COPY_SHADERS.stencil.id() {
                GroupLayout::CopiedStencil
            } else {
                return None;
            }
        }
        _ => return None,
    };
    layout.create(gpu).ok()
}

/// The triangle of a depth copy; its instance index is the stencil bit that a
/// draw copies.
const COPY_VERTEX_WGSL: &str = r"
struct CopyOut {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) bit: u32,
};

@vertex
fn vs_copy(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> CopyOut {
    let corner = vec2<f32>(f32((v << 1u) & 2u), f32(v & 2u));
    var out: CopyOut;
    out.position = vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
    out.bit = i;
    return out;
}
";

/// The source's depth, texel for texel, as fragment depth.
const COPY_DEPTH_WGSL: &str = r"
@group(0) @binding(0) var source_depth: texture_2d<f32>;

@fragment
fn fs_copy_depth(i: CopyOut) -> @builtin(frag_depth) f32 {
    return textureLoad(source_depth, vec2<i32>(i.position.xy), 0).x;
}
";

/// Drawn, and with it the reference written under the pipeline's one-bit write
/// mask, only where the source's stencil has the instance's bit.
const COPY_STENCIL_WGSL: &str = r"
@group(0) @binding(0) var source_stencil: texture_2d<u32>;

@fragment
fn fs_copy_stencil(i: CopyOut) {
    let stencil = textureLoad(source_stencil, vec2<i32>(i.position.xy), 0).x;
    if ((stencil >> i.bit) & 1u) == 0u {
        discard;
    }
}
";

struct CopyShaders {
    vertex: Arc<ShaderStage>,
    depth: Arc<ShaderStage>,
    stencil: Arc<ShaderStage>,
}

static COPY_SHADERS: LazyLock<CopyShaders> = LazyLock::new(|| CopyShaders {
    vertex: ShaderStage::wgsl("copy", COPY_VERTEX_WGSL, "vs_copy"),
    depth: ShaderStage::wgsl("depth copy", format!("{COPY_VERTEX_WGSL}{COPY_DEPTH_WGSL}"), "fs_copy_depth"),
    stencil: ShaderStage::wgsl("stencil copy", format!("{COPY_VERTEX_WGSL}{COPY_STENCIL_WGSL}"), "fs_copy_stencil"),
});

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_frame_graph::{GraphCaps, target_sets};
    use crate::render::render_frame_ids::{StageId, TargetId};
    use crate::render::render_stages::{FrameDesc, StageDesc, TargetDesc};

    const WIDE: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
    const PACKED: wgpu::TextureFormat = wgpu::TextureFormat::Rg11b10Ufloat;
    const UNIFORM: wgpu::BufferBindingType = wgpu::BufferBindingType::Uniform;
    const STORAGE: wgpu::BufferBindingType = wgpu::BufferBindingType::Storage { read_only: true };

    fn by_hdr(binding: FullScreenBinding, rows: Option<usize>) -> FullScreenStage {
        FullScreenStage {
            shader: FullScreenShader::ByHdr { rgba: ShaderId(1), packed: ShaderId(2), binding },
            constants: rows.map(|rows| vec![[0.0; 4]; rows].into()),
        }
    }

    /// The variant goes by the format the light has on this device, and a block
    /// too large for a uniform goes to the pair that reads it from storage.
    #[test]
    fn the_light_and_the_devices_limit_choose_the_variant() {
        let other = FullScreenBinding::UniformOrStorage { rgba: ShaderId(3), packed: ShaderId(4) };
        for (binding, rows, wide, packed, bound) in [
            (FullScreenBinding::Uniform, None, 1, 2, None),
            (FullScreenBinding::Storage, None, 1, 2, None),
            (FullScreenBinding::Uniform, Some(1), 1, 2, Some(UNIFORM)),
            (FullScreenBinding::Storage, Some(1), 1, 2, Some(STORAGE)),
            (other, Some(4), 1, 2, Some(UNIFORM)),
            (other, Some(5), 3, 4, Some(STORAGE)),
        ] {
            let stage = by_hdr(binding, rows);
            assert_eq!(program(&stage, WIDE, 64), (ShaderId(wide), bound), "{binding:?}, {rows:?}");
            assert_eq!(program(&stage, PACKED, 64), (ShaderId(packed), bound), "{binding:?}, {rows:?}");
        }
        let one = FullScreenStage { shader: FullScreenShader::One(ShaderId(7)), constants: Some(Arc::from([[0.0; 4]; 9])) };
        assert_eq!(program(&one, PACKED, 64), (ShaderId(7), Some(UNIFORM)), "a stage with one shader has no other form");
    }

    #[test]
    fn constants_past_a_limit_of_the_device_are_refused() {
        let limits = wgpu::Limits {
            max_uniform_buffer_binding_size: 64,
            max_storage_buffer_binding_size: 1024,
            max_buffer_size: 512,
            max_storage_buffers_per_shader_stage: 1,
            ..wgpu::Limits::default()
        };
        assert_eq!(constant_bytes(0, UNIFORM, &limits), Ok(16), "an empty block is still bound");
        assert_eq!(constant_bytes(4, UNIFORM, &limits), Ok(64));
        assert!(matches!(constant_bytes(5, UNIFORM, &limits), Err(CreateError::Invalid(_))));
        assert_eq!(constant_bytes(32, STORAGE, &limits), Ok(512));
        assert!(matches!(constant_bytes(33, STORAGE, &limits), Err(CreateError::Invalid(_))), "no buffer is that large");
        let without = wgpu::Limits { max_storage_buffers_per_shader_stage: 0, ..limits };
        assert_eq!(constant_bytes(1, STORAGE, &without), Err(CreateError::Invalid(NO_FRAGMENT_STORAGE.to_owned())), "said plainly");
        assert_eq!(constant_bytes(1, UNIFORM, &without), Ok(16), "control: a uniform block is bound there");
    }

    /// Two names for one set of formats would build a pipeline twice, one name
    /// for two sets would draw with a pipeline of other formats.
    #[test]
    fn a_depth_copy_names_its_target_as_the_graph_does() {
        let caps = GraphCaps {
            backend: wgpu::Backend::Vulkan,
            hdr: WIDE,
            depth: wgpu::TextureFormat::Depth32FloatStencil8,
            size: [64, 32],
            unorm16: true,
            packed_hdr: true,
            transient: false,
            view_formats: false,
            uniform_limit: 65536,
            max_volume: 2048,
        };
        let plain = wgpu::TextureFormat::Depth32Float;
        let into = |depth| StageDesc { targets: TargetSet { color: Vec::new(), depth: Some(depth), inputs: Vec::new() }, ..StageDesc::clear(StageId::Clear) };
        let frame = FrameDesc {
            targets: vec![TargetDesc::full(TargetId::Composited, plain)],
            stages: vec![into(TargetRef::Depth), into(TargetRef::Frame(TargetId::Composited))],
            ..FrameDesc::default()
        };
        assert_eq!(target_sets(&frame, &caps), [depth_alone(caps.depth), depth_alone(plain)]);
        assert_ne!(depth_alone(caps.depth), depth_alone(plain));
    }

    /// The texts only meet a compiler when a picture first needs them.
    #[test]
    fn the_shaders_of_the_copies_are_valid() {
        for stage in [&COPY_SHADERS.vertex, &COPY_SHADERS.depth, &COPY_SHADERS.stencil, &*SCREEN_VERTEX] {
            let source = stage.source().text();
            let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|error| panic!("{}: {error:?}", stage.label()));
            assert!(module.entry_points.iter().any(|entry| entry.name == stage.entry()), "{} has no {}", stage.label(), stage.entry());
        }
    }
}
