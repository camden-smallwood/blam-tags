//! The cheap particles of Reach, Halo 4 and Halo 2 Anniversary, by the kits' own
//! shaders. Once the picture has its depth and normals, compute shaders move the
//! world's pool and spawn into it (`pool`). One draw shows it whole, after the
//! sorted transparents and before the splashes and the distortion (Reach
//! `0x1405BAD10`, Halo 4 `0x1406A7350`): explicit shader 139, a strip of four
//! corners for each of the 8192 slots, premultiplied over the light, tested
//! against the depth.

use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::engine_shaders::{EngineShaderId, HALO4_CHEAP_PARTICLES, REACH_CHEAP_PARTICLES};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::effects::cheap_particles_reach::{CheapLibrary, CheapStep};
use blam_sim::render::render_view::{Mat4, View, view_frame_of};
use blam_sim::sky_atm::atmosphere::AtmosphereConstants;
use blam_tags::game::GameId;

use super::rain_reach::{RainImage, read_image};
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::DEPTH_COMPARE;
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::render::render_frame_graph::GraphCaps;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::{Halo4Slot, ReachSlot};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_lights_reach::carrier_shown;
use crate::render::render_stages::{FrameHook, HookContext, StageDesc, TargetRef, TargetSet};
use crate::render::render_view_features::view_exposures;
use crate::render::views::game_views::{Halo4Game, ReachGame};
use crate::render::views::render_view_frame::ViewFrame;
use crate::render_methods::hook_shader::{HookShader, HookState, HookValues};

#[path = "cheap_particle_pool.rs"]
mod pool;

use pool::{CheapGpu, CheapPool, CheapUpdate};

/// The type texture of the shaders: a type a column, `TYPE_DATA_*` a row.
const TYPE_TEXTURE: [u32; 2] = [256, 8];
/// Filter mode 0, clamped.
const RENDER_SAMPLER: SamplerState = SamplerState { filter: Filter::Trilinear, ..SamplerState::point_clamp() };
const FOG_TABLE: TargetRef = TargetRef::Frame(TargetId::FogTable);

/// The buffer of the particles in the shaders' own layout
/// (`s_cheap_particle_data`, 28 bytes): place and age, velocity and the age's
/// rate in four halves, four signed bytes.
const PARTICLE_STATE: &str = "vs_particle_state_buffer";

#[derive(Clone)]
pub struct CheapParticles {
    program: Arc<CheapProgram>,
}

/// The kit's shaders with what they read that no frame changes, and the pool
/// that all views of the world share.
#[derive(Debug)]
struct CheapProgram {
    shader: HookShader,
    /// `render_texture`, an array with a layer for each texture of the library.
    image: RainImage,
    /// The rows of [`TYPE_TEXTURE`].
    types: Box<[[f32; 4]]>,
    pool: CheapPool,
    gpu: Mutex<Option<CheapGpu>>,
}

impl CheapParticles {
    pub(crate) fn new(cx: &LoadCx<'_>) -> Result<Option<Self>, LoadError> {
        let Some(library) = cx.effects.cheap.library() else { return Ok(None) };
        let row = match cx.known_game()? {
            GameId::HaloReach => REACH_CHEAP_PARTICLES,
            GameId::Halo4 | GameId::Halo2Amp => HALO4_CHEAP_PARTICLES,
            GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => return Ok(None),
        };
        let Some(shader) = Self::shader(cx, row)? else { return Ok(None) };
        let Some(image) = read_image(cx, library.render.as_ref().map(|image| &image.bitmap), TextureKind::D2Array)? else { return Ok(None) };
        let Some(pool) = CheapPool::load(cx, library)? else { return Ok(None) };
        let program = CheapProgram { shader, image, types: type_rows(library), pool, gpu: Mutex::default() };
        Ok(Some(Self { program: Arc::new(program) }))
    }

    fn shader(cx: &LoadCx<'_>, row: EngineShaderId) -> Result<Option<HookShader>, LoadError> {
        // The types are fetched texel by texel, as whole floats.
        let shader = HookShader::engine(cx.materials()?, row, &["vs_type_texture", "vs_typeSampler"]);
        Ok(shader.map_err(|why| cx.note(format!("cheap particles: {why}"))).ok())
    }

    /// `slots`: those a view draws.
    fn stage(&self, slots: Vec<Range<u32>>) -> StageDesc {
        StageDesc {
            targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            depth_read_only: true,
            ..StageDesc::hook(StageId::CheapParticles, Arc::new(CheapDraw { program: self.program.clone(), slots }))
        }
    }

    /// The world's step on the card. Every view asks for it, and the first that
    /// is drawn runs it with its own depth and normals, as the first of the
    /// game's player views does.
    fn update(&self, steps: Vec<Arc<CheapStep>>) -> StageDesc {
        StageDesc {
            reads: pool::reads(),
            ..StageDesc::hook(StageId::CheapParticlesUpdate, Arc::new(CheapUpdate { program: self.program.clone(), steps }))
        }
    }

    fn live(&self, cx: &FrameContext<'_>) -> Option<StageDesc> {
        let objects = cx.world.objects.objects();
        let slots = cx.sim.effects.cheap.slots_shown(&|object| carrier_shown(cx.input, objects, object));
        (!slots.is_empty()).then(|| self.stage(slots))
    }
}

/// The library's types as the shaders fetch them. A packed type is a signed
/// byte: Halo 4 keeps it less 128 and adds that back, so the columns are the
/// types' own numbers in every game.
fn type_rows(library: &CheapLibrary) -> Box<[[f32; 4]]> {
    let [width, height] = TYPE_TEXTURE.map(|side| side as usize);
    let mut texels = vec![[0.0; 4]; width * height];
    for (column, kind) in library.types.iter().take(width).enumerate() {
        for (row, value) in kind.rows.iter().enumerate() {
            texels[row * width + column] = *value;
        }
    }
    texels.into()
}

impl LayerOutput for CheapParticles {
    fn rebase(&mut self, _: SceneBase) {}
}

impl FrameFeature<ReachGame> for CheapParticles {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        let steps = cx.sim.effects.cheap.steps();
        if !steps.is_empty() {
            out.push(ReachSlot::StaticLighting, self.update(steps));
        }
        if let Some(stage) = self.live(cx) {
            out.push(ReachSlot::CheapParticles, stage);
        }
    }

    fn warm_stages(&self, _: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        out.push(ReachSlot::StaticLighting, self.update(Vec::new()));
        out.push(ReachSlot::CheapParticles, self.stage(Vec::new()));
    }
}

impl FrameFeature<Halo4Game> for CheapParticles {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        let steps = cx.sim.effects.cheap.steps();
        if !steps.is_empty() {
            out.push(Halo4Slot::StaticLighting, self.update(steps));
        }
        if let Some(stage) = self.live(cx) {
            out.push(Halo4Slot::CheapParticles, stage);
        }
    }

    fn warm_stages(&self, _: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        out.push(Halo4Slot::StaticLighting, self.update(Vec::new()));
        out.push(Halo4Slot::CheapParticles, self.stage(Vec::new()));
    }
}

fn float_texture(gpu: &Gpu, label: &str, [width, height]: [u32; 2], format: wgpu::TextureFormat, texels: &[u8]) -> wgpu::TextureView {
    let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(texels.len() as u32 / height), rows_per_image: Some(height) };
    gpu.queue.write_texture(texture.as_image_copy(), texels, layout, size);
    texture.create_view(&Default::default())
}

#[derive(Debug)]
struct CheapDraw {
    program: Arc<CheapProgram>,
    slots: Vec<Range<u32>>,
}

/// The constants of both shaders, by their names.
struct CheapConstants {
    /// `(layers, -0.5)`: a type's `RENDER.x` is the middle of its layer
    /// (Reach `0x1405BB210`, Halo 4 `0x1406A74A0`).
    layers: [f32; 4],
    clip: [f32; 16],
    /// For Reach's `mul(place, transpose(view_projection))`.
    clip_turned: [f32; 16],
    camera: [f32; 16],
    exposure: [f32; 4],
    alt_exposure: [f32; 4],
    /// Reach's: four rows for the table, three for the fog's light.
    fog: Option<AtmosphereConstants>,
}

fn flat(m: &Mat4) -> [f32; 16] {
    std::array::from_fn(|at| m[at / 4][at % 4])
}

fn turned(m: &Mat4) -> [f32; 16] {
    std::array::from_fn(|at| m[at % 4][at / 4])
}

/// The camera's right, up and back, and where it is, by rows.
fn camera_to_world(view: &View) -> [f32; 16] {
    let axes = view_frame_of(view);
    let ([rx, ry, rz], [ux, uy, uz], [fx, fy, fz], [x, y, z]) = (axes.right, axes.up, axes.forward, view.position);
    [rx, ux, -fx, x, ry, uy, -fy, y, rz, uz, -fz, z, 0.0, 0.0, 0.0, 1.0]
}

impl CheapConstants {
    /// `has_table`: whether the frame draws the fog's table.
    fn new(view: &View, frame: &ViewFrame, layers: u32, has_table: bool) -> Self {
        let clip = view.view_projection();
        let exposures = view_exposures(frame);
        let fog = frame.game.reach().map(|view| &view.fog.fog).filter(|fog| has_table && fog.enabled);
        Self {
            layers: [layers as f32, -0.5, 0.0, 0.0],
            clip: flat(&clip),
            clip_turned: turned(&clip),
            camera: camera_to_world(view),
            exposure: exposures.exposure,
            alt_exposure: exposures.alt_exposure,
            fog: fog.map(|fog| fog.constants),
        }
    }

    fn values(&self) -> Vec<(&'static str, UniformValue<'_>)> {
        use UniformValue::{Bool, Matrix, Rows, Vec4};
        // The game moves a corner that is not drawn to NaN. wgpu may take a NaN
        // for anything: here all four meet in one point far outside the picture.
        const NOWHERE: [f32; 4] = [1.0e30; 4];
        let mut values = vec![
            ("NaN", Vec4(NOWHERE)),
            ("vs_hiddenFromCompilerNaN", Vec4(NOWHERE)),
            ("vs_array_texture_parameters", Vec4(self.layers)),
            ("vs_arrayTextureParameters", Vec4(self.layers)),
            ("view_projection", Matrix(&self.clip_turned)),
            ("vs_view_view_projection_matrix", Matrix(&self.clip)),
            ("Camera_To_World", Matrix(&self.camera)),
            ("vs_view_camera_to_world_matrix", Matrix(&self.camera)),
            ("g_exposure", Vec4(self.exposure)),
            ("ps_view_exposure", Vec4(self.exposure)),
            ("ps_view_self_illum_exposure", Vec4(self.alt_exposure)),
            ("k_vs_boolean_enable_atm_fog", Bool(self.fog.is_some())),
        ];
        if let Some(fog) = &self.fog {
            let [table @ .., direction, color, falloff] = fog;
            // Whole in the block that all shaders of a view share, member by
            // member in a pass's own.
            values.extend([
                ("k_vs_LUT_constants", Rows(table)),
                ("k_vs_fog_constants", Rows(&fog[4..])),
                ("k_vs_LUT_constants.lut_data", Rows(table)),
                ("k_vs_fog_constants.fog_data0", Vec4(*direction)),
                ("k_vs_fog_constants.fog_data1", Vec4(*color)),
                ("k_vs_fog_constants.fog_data2", Vec4(*falloff)),
            ]);
        }
        values
    }
}

/// Blend 5 with the color's channels alone, tested against the depth, which
/// stays. Reach's shader divides the alpha by 32 and nothing of MCC multiplies
/// it back (`0x1405BAD10` sets no factor, `0x140B82960` no scale of the target):
/// its particles add their light and hide little of what is behind them.
fn draw_state(color: wgpu::TextureFormat, depth: wgpu::TextureFormat) -> HookState {
    HookState {
        color: Some(wgpu::ColorTargetState {
            format: color,
            blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::COLOR,
        }),
        depth: Some(wgpu::DepthStencilState {
            format: depth,
            depth_write_enabled: Some(false),
            depth_compare: Some(DEPTH_COMPARE),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        topology: wgpu::PrimitiveTopology::TriangleStrip,
    }
}

impl FrameHook for CheapDraw {
    fn warm(&self, gpu: &Gpu, caps: &GraphCaps) {
        self.program.shader.warm(gpu, &draw_state(caps.hdr, caps.depth));
    }

    fn record(&self, cx: &mut HookContext<'_>) -> Result<(), String> {
        let color = cx.texture(TargetRef::Hdr).clone();
        let depth = cx.texture(TargetRef::Depth).clone();
        // The frame has the table only where its fog is drawn.
        let table = cx.frame.stages.targets.iter().any(|target| target.id == TargetId::FogTable && cx.frame.game.reach().is_some());
        let table = table.then(|| cx.texture(FOG_TABLE).view.clone());
        let constants = CheapConstants::new(&cx.frame.view, cx.frame, self.program.image.layers(), table.is_some());
        let gpu = cx.gpu;
        let mut held = self.program.gpu.lock().unwrap_or_else(PoisonError::into_inner);
        let cache = CheapGpu::of(&mut held, gpu);
        let Some(state) = cache.state.clone() else { return Ok(()) };
        let types = cache.types(gpu, &self.program.types);
        let table = table.unwrap_or_else(|| cache.no_fog(gpu));
        let image = self.program.image.uploaded(gpu, &mut cache.images)?;
        let render = cache.samplers.get(gpu, RENDER_SAMPLER);
        let point = cache.samplers.get(gpu, SamplerState::point_clamp());
        let smooth = cache.samplers.get(gpu, SamplerState::bilinear_clamp());
        let values = HookValues {
            uniforms: &constants.values(),
            textures: &[
                ("render_texture", &image.view, &*render),
                ("ps_renderTexture", &image.view, &*render),
                ("vs_type_texture", &types, &*point),
                ("vs_typeSampler", &types, &*point),
                ("fog_table", &table, &*smooth),
            ],
            buffers: &[(PARTICLE_STATE, &state)],
        };
        let draw = self.program.shader.draw(gpu, &draw_state(color.format, depth.format), values)?;
        let mut pass = cx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("cheap particles"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &depth.view, depth_ops: None, stencil_ops: None }),
            ..Default::default()
        });
        draw.set(&mut pass);
        for slots in &self.slots {
            pass.draw(0..4, slots.clone());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render_methods::hook_shader::is_named;
    use blam_shade::shader_library::{PassRequest, ShaderLibrary, ShaderLibraryConfig};
    use blam_sim::render_methods::shader_files::TagShaderFiles;
    use blam_sim::tag_files::test_kits;

    /// Every texture and buffer the kits' shaders bind has a value here.
    #[test]
    fn the_kits_shaders_bind_what_the_draw_gives() {
        let games = [(GameId::HaloReach, REACH_CHEAP_PARTICLES), (GameId::Halo4, HALO4_CHEAP_PARTICLES), (GameId::Halo2Amp, HALO4_CHEAP_PARTICLES)];
        for (game, shader) in games {
            let Some(kit) = test_kits::kit(game) else { continue };
            let tags = kit.tags();
            let session = ShaderLibrary::new(ShaderLibraryConfig::default()).session(TagShaderFiles::new(&tags));
            let pass = session.pass(&PassRequest::Engine { shader, case: 0 }).unwrap_or_else(|fault| panic!("{game:?}: {fault:?}"));
            let interface = &pass.interface;
            assert!(interface.attributes.is_empty(), "{game:?}: the corners come from the vertex number");
            assert_eq!(interface.buffers.iter().map(|buffer| buffer.name.as_str()).collect::<Vec<_>>(), [PARTICLE_STATE], "{game:?}");
            for texture in &interface.textures {
                let given = ["render_texture", "ps_renderTexture", "vs_type_texture", "vs_typeSampler", "fog_table"];
                assert!(given.iter().any(|name| is_named(texture, name)), "{game:?}: {}", texture.name);
            }
        }
    }

    /// The rows of the draw's own names are the members the shaders declare.
    #[test]
    fn the_constants_are_named_as_the_kits_name_them() {
        let reach = ["k_vs_LUT_constants", "k_vs_boolean_enable_atm_fog", "view_projection", "vs_array_texture_parameters", "NaN", "g_exposure"];
        let later = ["vs_view_view_projection_matrix", "vs_arrayTextureParameters", "vs_hiddenFromCompilerNaN", "ps_view_exposure"];
        for (game, shader, names) in [
            (GameId::HaloReach, REACH_CHEAP_PARTICLES, &reach[..]),
            (GameId::Halo4, HALO4_CHEAP_PARTICLES, &later[..]),
            (GameId::Halo2Amp, HALO4_CHEAP_PARTICLES, &later[..]),
        ] {
            let Some(kit) = test_kits::kit(game) else { continue };
            let tags = kit.tags();
            let session = ShaderLibrary::new(ShaderLibraryConfig::default()).session(TagShaderFiles::new(&tags));
            let pass = session.pass(&PassRequest::Engine { shader, case: 0 }).unwrap_or_else(|fault| panic!("{game:?}: {fault:?}"));
            let blocks = blam_shade::interface::BlockLifetime::ALL.into_iter().filter_map(|lifetime| pass.interface.block(lifetime));
            let members: Vec<&str> = blocks.flat_map(|block| &block.members).map(|member| member.name.as_str()).collect();
            for name in names {
                assert!(members.iter().any(|member| member.split('.').next() == Some(*name)), "{game:?}: {name} is not in {members:?}");
            }
        }
    }
}
