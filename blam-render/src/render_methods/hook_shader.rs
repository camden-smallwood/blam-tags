//! A kit's shader that a [`FrameHook`] draws with or runs: for what the stages
//! of a frame cannot express, a compute stage or a buffer that a pixel stage
//! writes. Values, textures and buffers go in by the shader's own names; one
//! that the shader lacks is ignored, so a caller can hand every shader of a
//! system the same list.
//!
//! [`FrameHook`]: crate::render::render_stages::FrameHook

use std::sync::{Arc, Mutex, PoisonError};

use blam_shade::interface::{
    BlockLifetime, STORAGE_GROUP, TEXTURE_GROUP, TextureBinding, UNIFORM_GROUP, WgpuInterface, texture_binding_name,
};
use blam_shade::shader_library::{ComputeProgram, ComputeShader, EngineShaderId, PassRequest};
use blam_shade::stage::ShaderStage;
use blam_shade::uniform_writer::{UniformValue, UniformWriter};

use crate::cache::texture_cache::TextureShape;
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_errors::{CreateError, create};
use crate::rasterizer::rasterizer_shader_modules::{ModuleKey, compile};
use crate::rasterizer::rasterizer_textures::view_dimension;
use crate::render_methods::material_build::{MaterialBuild, fault_text};

const LABEL: Option<&str> = Some("kit shader of a hook");

/// One bind group layout, or one bind group, for each group a shader uses.
type ByGroup<T> = [Option<T>; 4];

/// What a draw or a dispatch gives its shader.
#[derive(Clone, Copy, Default)]
pub(crate) struct HookValues<'a> {
    pub uniforms: &'a [(&'static str, UniformValue<'a>)],
    pub textures: &'a [(&'static str, &'a wgpu::TextureView, &'a wgpu::Sampler)],
    pub buffers: &'a [(&'static str, &'a wgpu::Buffer)],
}

/// How a [`HookShader`] meets its targets.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HookState {
    /// `None`: depth alone, without the pixel stage.
    pub color: Option<wgpu::ColorTargetState>,
    pub depth: Option<wgpu::DepthStencilState>,
    pub topology: wgpu::PrimitiveTopology,
}

/// What a shader binds, and how.
#[derive(Debug)]
struct Bindings {
    interface: Arc<WgpuInterface>,
    /// Textures that cannot be filtered: depth.
    unfiltered: &'static [&'static str],
    visible: wgpu::ShaderStages,
    /// The stages that see the buffers it writes.
    writing: wgpu::ShaderStages,
}

/// Whether a texture has the `name` its source gives it. Halo 4's and Halo 2
/// Anniversary's `_TEXTURE_AND_SAMPLER` declares the pair of `name` as
/// `name_sampler` and `name_texture`.
pub(crate) fn is_named(texture: &TextureBinding, name: &str) -> bool {
    let bare = texture_binding_name(&texture.name).1;
    texture.name == name || bare == name || bare.strip_suffix("_texture") == Some(name)
}

impl Bindings {
    fn is_unfiltered(&self, texture: &TextureBinding) -> bool {
        self.unfiltered.iter().any(|name| is_named(texture, name))
    }

    fn layouts(&self, gpu: &Gpu) -> ByGroup<wgpu::BindGroupLayout> {
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let buffer = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let interface = &self.interface;
        let textures = interface.textures.iter().map(|texture| {
            let ty = wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: !self.is_unfiltered(texture) },
                view_dimension: view_dimension(TextureShape::of(texture.kind)),
                multisampled: false,
            };
            entry(texture.binding, self.visible, ty)
        });
        let samplers = interface.samplers.iter().map(|sampler| {
            let unfiltered = interface.textures.iter().any(|texture| texture.sampler_slot == sampler.slot && self.is_unfiltered(texture));
            let ty = if unfiltered { wgpu::SamplerBindingType::NonFiltering } else { wgpu::SamplerBindingType::Filtering };
            entry(sampler.binding, self.visible, wgpu::BindingType::Sampler(ty))
        });
        let buffers = interface.buffers.iter().map(|storage| {
            let written = interface.written.contains(&storage.binding);
            let visible = if written { self.writing } else { self.visible };
            entry(storage.binding, visible, buffer(wgpu::BufferBindingType::Storage { read_only: !written }))
        });
        let blocks = BlockLifetime::ALL
            .into_iter()
            .filter(|&lifetime| interface.block(lifetime).is_some())
            .map(|lifetime| entry(lifetime.binding(), self.visible, buffer(wgpu::BufferBindingType::Uniform)));
        let layout = |entries: Vec<wgpu::BindGroupLayoutEntry>| {
            (!entries.is_empty())
                .then(|| gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: LABEL, entries: &entries }))
        };
        let mut groups = [const { None }; 4];
        groups[TEXTURE_GROUP as usize] = layout(textures.chain(samplers).collect());
        groups[STORAGE_GROUP as usize] = layout(buffers.collect());
        groups[UNIFORM_GROUP as usize] = layout(blocks.collect());
        groups
    }

    fn groups(&self, gpu: &Gpu, layouts: &ByGroup<wgpu::BindGroupLayout>, values: HookValues<'_>) -> Result<ByGroup<wgpu::BindGroup>, String> {
        let interface = &self.interface;
        let picture = |texture: &TextureBinding| {
            let given = values.textures.iter().find(|(name, ..)| is_named(texture, name));
            given.map(|&(_, view, sampler)| (view, sampler)).ok_or_else(|| format!("nothing to bind as {}", texture.name))
        };
        let mut textures = Vec::with_capacity(interface.textures.len() + interface.samplers.len());
        for texture in &interface.textures {
            let (view, _) = picture(texture)?;
            textures.push(wgpu::BindGroupEntry { binding: texture.binding, resource: wgpu::BindingResource::TextureView(view) });
        }
        for sampler in &interface.samplers {
            let of = interface.textures.iter().find(|texture| texture.sampler_slot == sampler.slot);
            let (_, state) = picture(of.ok_or_else(|| format!("no texture has the sampler {}", sampler.slot))?)?;
            textures.push(wgpu::BindGroupEntry { binding: sampler.binding, resource: wgpu::BindingResource::Sampler(state) });
        }
        let mut buffers = Vec::with_capacity(interface.buffers.len());
        for storage in &interface.buffers {
            let given = values.buffers.iter().find(|(name, _)| *name == storage.name);
            let (_, buffer) = given.ok_or_else(|| format!("nothing to bind as {}", storage.name))?;
            buffers.push(wgpu::BindGroupEntry { binding: storage.binding, resource: buffer.as_entire_binding() });
        }
        let blocks: Vec<(u32, wgpu::Buffer)> = BlockLifetime::ALL
            .into_iter()
            .filter_map(|lifetime| {
                let block = interface.block(lifetime)?;
                let mut bytes = vec![0_u8; block.size as usize];
                let mut writer = UniformWriter::new(block, &mut bytes);
                for &(name, value) in values.uniforms {
                    writer.write_named(name, value);
                }
                Some((lifetime.binding(), gpu.buffer_with_contents("kit shader values", &bytes, wgpu::BufferUsages::UNIFORM)))
            })
            .collect();
        let blocks: Vec<_> =
            blocks.iter().map(|(binding, buffer)| wgpu::BindGroupEntry { binding: *binding, resource: buffer.as_entire_binding() }).collect();
        let group = |group: u32, entries: &[wgpu::BindGroupEntry<'_>]| {
            layouts[group as usize]
                .as_ref()
                .map(|layout| gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: LABEL, layout, entries }))
        };
        let mut groups = [const { None }; 4];
        groups[TEXTURE_GROUP as usize] = group(TEXTURE_GROUP, &textures);
        groups[STORAGE_GROUP as usize] = group(STORAGE_GROUP, &buffers);
        groups[UNIFORM_GROUP as usize] = group(UNIFORM_GROUP, &blocks);
        Ok(groups)
    }
}

/// A pipeline with the layouts its bind groups are made by.
#[derive(Debug)]
struct Laid<P> {
    pipeline: P,
    layouts: ByGroup<wgpu::BindGroupLayout>,
}

impl<P> Laid<P> {
    fn new(gpu: &Gpu, bindings: &Bindings, make: impl FnOnce(&wgpu::PipelineLayout) -> P) -> Result<Self, CreateError> {
        create(gpu, || {
            let layouts = bindings.layouts(gpu);
            let layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: LABEL,
                bind_group_layouts: &layouts.each_ref().map(Option::as_ref),
                immediate_size: 0,
            });
            Self { pipeline: make(&layout), layouts }
        })
    }
}

#[derive(Debug)]
struct Kept<S, P> {
    device: u64,
    state: S,
    made: Result<Arc<Laid<P>>, String>,
}

/// The pipelines of one shader by their state. What wgpu refused stays refused.
#[derive(Debug)]
struct Pipelines<S, P>(Mutex<Vec<Kept<S, P>>>);

impl<S, P> Default for Pipelines<S, P> {
    fn default() -> Self {
        Self(Mutex::new(Vec::new()))
    }
}

impl<S: Clone + PartialEq, P> Pipelines<S, P> {
    fn get(&self, gpu: &Gpu, state: &S, make: impl FnOnce() -> Result<Laid<P>, CreateError>) -> Result<Arc<Laid<P>>, String> {
        let mut kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        // A lost device's go with it.
        kept.retain(|kept| kept.device == gpu.id);
        if let Some(known) = kept.iter().find(|kept| kept.state == *state) {
            return known.made.clone();
        }
        let made = match make() {
            Err(CreateError::OutOfMemory) => return Err(CreateError::OutOfMemory.to_string()),
            made => made.map(Arc::new).map_err(|why| why.to_string()),
        };
        kept.push(Kept { device: gpu.id, state: state.clone(), made: made.clone() });
        made
    }
}

/// A shader of the engine's table that a hook draws with.
#[derive(Debug)]
pub(crate) struct HookShader {
    vertex: Arc<ShaderStage>,
    fragment: Option<Arc<ShaderStage>>,
    /// Where the vertex stage takes a position, if it takes one.
    position: Option<u32>,
    bindings: Bindings,
    pipelines: Pipelines<HookState, wgpu::RenderPipeline>,
}

/// A draw with its pipeline and what it binds.
pub(crate) struct HookDraw {
    pipeline: Arc<Laid<wgpu::RenderPipeline>>,
    groups: ByGroup<wgpu::BindGroup>,
}

impl HookDraw {
    pub(crate) fn set(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline.pipeline);
        for (index, group) in (0..).zip(&self.groups) {
            if let Some(group) = group {
                pass.set_bind_group(index, group, &[]);
            }
        }
    }
}

impl HookShader {
    /// `unfiltered`: the textures that are given a depth. The error names a
    /// file the kit lacks.
    pub(crate) fn engine(cx: &MaterialBuild<'_>, shader: EngineShaderId, unfiltered: &'static [&'static str]) -> Result<Self, String> {
        let pass = cx.shaders.pass(&PassRequest::Engine { shader, case: 0 }).map_err(|fault| fault_text(&fault))?;
        let position = match &pass.interface.attributes[..] {
            [] => None,
            [position] if position.semantic == "POSITION0" => Some(position.location),
            others => return Err(format!("{}: takes {} vertex inputs", shader.row().file, others.len())),
        };
        Ok(Self {
            vertex: pass.vertex.clone(),
            fragment: pass.fragment.clone(),
            position,
            bindings: Bindings {
                interface: pass.interface.clone(),
                unfiltered,
                visible: wgpu::ShaderStages::VERTEX_FRAGMENT,
                writing: wgpu::ShaderStages::FRAGMENT,
            },
            pipelines: Pipelines::default(),
        })
    }

    fn pipeline(&self, gpu: &Gpu, state: &HookState) -> Result<Arc<Laid<wgpu::RenderPipeline>>, String> {
        self.pipelines.get(gpu, state, || {
            let vertex = compile(gpu, &self.vertex, ModuleKey::new(&self.vertex, false))?;
            let fragment = match self.fragment.as_ref().filter(|_| state.color.is_some()) {
                Some(stage) => Some((compile(gpu, stage, ModuleKey::new(stage, false))?, stage.entry())),
                None => None,
            };
            let attributes = self.position.map(|location| {
                [wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: location }]
            });
            let buffers = attributes.as_ref().map(|attributes| {
                Some(wgpu::VertexBufferLayout { array_stride: 12, step_mode: wgpu::VertexStepMode::Vertex, attributes })
            });
            let targets = [state.color.clone()];
            Laid::new(gpu, &self.bindings, |layout| {
                gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(self.vertex.label()),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: &vertex,
                        entry_point: Some(self.vertex.entry()),
                        buffers: buffers.as_slice(),
                        compilation_options: Default::default(),
                    },
                    fragment: fragment.as_ref().map(|(module, entry)| wgpu::FragmentState {
                        module,
                        entry_point: Some(entry),
                        targets: &targets,
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState { topology: state.topology, ..Default::default() },
                    depth_stencil: state.depth.clone(),
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                })
            })
        })
    }

    /// Makes the pipeline ahead. A draw reports what is wrong with it.
    pub(crate) fn warm(&self, gpu: &Gpu, state: &HookState) {
        self.pipeline(gpu, state).ok();
    }

    pub(crate) fn draw(&self, gpu: &Gpu, state: &HookState, values: HookValues<'_>) -> Result<HookDraw, String> {
        let named = |why: String| format!("{}: {why}", self.vertex.label());
        let pipeline = self.pipeline(gpu, state).map_err(named)?;
        let groups = self.bindings.groups(gpu, &pipeline.layouts, values).map_err(named)?;
        Ok(HookDraw { pipeline, groups })
    }
}

/// A compute shader of the engine.
#[derive(Debug)]
pub(crate) struct HookCompute {
    stage: Arc<ShaderStage>,
    bindings: Bindings,
    pipelines: Pipelines<(), wgpu::ComputePipeline>,
}

impl HookCompute {
    /// As [`HookShader::engine`].
    pub(crate) fn engine(cx: &MaterialBuild<'_>, shader: &ComputeShader, unfiltered: &'static [&'static str]) -> Result<Self, String> {
        let program = cx.shaders.compute(shader).map_err(|fault| fault_text(&fault))?;
        Ok(Self::new(&program, unfiltered))
    }

    pub(crate) fn new(program: &ComputeProgram, unfiltered: &'static [&'static str]) -> Self {
        Self {
            stage: program.stage.clone(),
            bindings: Bindings {
                interface: program.interface.clone(),
                unfiltered,
                visible: wgpu::ShaderStages::COMPUTE,
                writing: wgpu::ShaderStages::COMPUTE,
            },
            pipelines: Pipelines::default(),
        }
    }

    fn pipeline(&self, gpu: &Gpu) -> Result<Arc<Laid<wgpu::ComputePipeline>>, String> {
        self.pipelines.get(gpu, &(), || {
            let module = compile(gpu, &self.stage, ModuleKey::new(&self.stage, false))?;
            Laid::new(gpu, &self.bindings, |layout| {
                gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(self.stage.label()),
                    layout: Some(layout),
                    module: &module,
                    entry_point: Some(self.stage.entry()),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
        })
    }

    /// Makes the pipeline ahead. A dispatch reports what is wrong with it.
    pub(crate) fn warm(&self, gpu: &Gpu) {
        self.pipeline(gpu).ok();
    }

    /// Runs `groups` thread groups in a pass of their own.
    pub(crate) fn dispatch(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        groups: [u32; 3],
        values: HookValues<'_>,
    ) -> Result<(), String> {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(self.stage.label()), timestamp_writes: None });
        self.dispatch_in(gpu, &mut pass, groups, values)
    }

    /// Runs `groups` thread groups after the others of `pass`, whose writes
    /// they see. For many of them: a command buffer with thousands of passes
    /// loses the device on Metal.
    pub(crate) fn dispatch_in(
        &self,
        gpu: &Gpu,
        pass: &mut wgpu::ComputePass<'_>,
        groups: [u32; 3],
        values: HookValues<'_>,
    ) -> Result<(), String> {
        let named = |why: String| format!("{}: {why}", self.stage.label());
        let pipeline = self.pipeline(gpu).map_err(named)?;
        let bound = self.bindings.groups(gpu, &pipeline.layouts, values).map_err(named)?;
        pass.set_pipeline(&pipeline.pipeline);
        for (index, group) in (0..).zip(&bound) {
            if let Some(group) = group {
                pass.set_bind_group(index, group, &[]);
            }
        }
        let [x, y, z] = groups;
        pass.dispatch_workgroups(x, y, z);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use blam_shade::shader_library::{ComputeShader, ShaderLibrary, ShaderLibraryConfig, VertexType};
    use blam_sim::render_methods::shader_files::TagShaderFiles;
    use blam_sim::tag_files::test_kits;
    use blam_tags::game::GameId;
    use blam_tags::render_method::Gen3Dialect;

    /// Halo 4's and Halo 2 Anniversary's compute stages are techniques of their
    /// material shaders, without a name.
    #[test]
    fn a_compute_technique_translates_from_the_kits() {
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let Some(kit) = test_kits::kit(game) else { continue };
            let tags = kit.tags();
            let session = ShaderLibrary::new(ShaderLibraryConfig::default()).session(TagShaderFiles::new(&tags));
            for file in [r"explicit_shaders\fx\cheap_particles_initialize", r"explicit_shaders\fx\cheap_particles_update"] {
                let shader = ComputeShader { dialect: Gen3Dialect::Halo4, file, entry: "0", vertex: VertexType::TinyPosition, explicit: None };
                let program = session.compute(&shader).unwrap_or_else(|fault| panic!("{game:?} {file}: {fault:?}"));
                assert_eq!(program.interface.written.len(), 1, "{game:?} {file}: the particles");
            }
        }
    }
}
