//! The pool of the cheap particles on the card, which the kits' compute shaders
//! empty, move and spawn into (explicit shaders 137, 138 and 140; Reach
//! `0x1405BBF90`, Halo 4 `0x1406A7C30`). The simulation says what each step
//! spawns and from where. One pool serves all views of a world.

use std::collections::HashMap;
use std::sync::{Arc, PoisonError};

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::ComputeShader;
use blam_shade::shader_library::engine_shaders::{
    HALO4_CHEAP_PARTICLES_INITIALIZE, HALO4_CHEAP_PARTICLES_SPAWN, HALO4_CHEAP_PARTICLES_UPDATE, REACH_CHEAP_PARTICLES_INITIALIZE,
    REACH_CHEAP_PARTICLES_SPAWN, REACH_CHEAP_PARTICLES_UPDATE,
};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::effects::cheap_particles_reach::{CheapLibrary, CheapSpawn, CheapStep, CheapTexels, CheapTurbulenceMap, MOST_PARTICLES};
use blam_sim::render::render_view::View;
use blam_tags::math::floating_point_tools::f32_to_half;

use super::{CheapProgram, TYPE_TEXTURE, camera_to_world, flat, float_texture};
use crate::cache::texture_cache::{CachedTexture, TextureKey};
use crate::effects::rain_reach::{RainImage, depth_view, read_image};
use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerCache, SamplerState};
use crate::render::render_frame_graph::GraphCaps;
use crate::render::render_frame_ids::TargetId;
use crate::render::render_stages::{FrameHook, HookContext, Read, TargetRef};
use crate::render_methods::hook_shader::{HookCompute, HookValues};

const NORMAL: TargetRef = TargetRef::Frame(TargetId::Normal);
/// The buffer of the particles in the shaders that write it, `s_cheap_particle_data`.
const PARTICLE_STATE: &str = "cs_particle_state_buffer";
const PARTICLE_BYTES: u64 = 28;
/// `CS_CHEAP_PARTICLE_*_THREADS`.
const THREADS: u32 = 64;
/// The most particles of a row of Reach's spawns (`k_cheap_particle_row_shift`).
const ROW: usize = 16;
/// A row of `spawn_params_buffer`, in words.
const PARAM_WORDS: usize = 47;
/// The types, fetched as whole floats, and the depth.
const UNFILTERED: &[&str] = &["cs_type_texture", "cs_typeSampler", "collision_depth_buffer", "cs_collisionDepthBuffer"];
/// Filter mode 1, wrapped: the random, position and velocity textures (Reach
/// `0x1405BB5B0`, Halo 4 `0x1406A6320`).
const SPAWN_SAMPLER: SamplerState = SamplerState { filter: Filter::Point, ..SamplerState::wrap() };
/// Filter mode 2, wrapped.
const TURBULENCE_SAMPLER: SamplerState = SamplerState { filter: Filter::Bilinear, ..SamplerState::wrap() };

/// What the update looks at to see what a particle meets.
pub(super) fn reads() -> Vec<(TargetRef, Read)> {
    vec![(TargetRef::Depth, Read::Sample), (NORMAL, Read::Sample)]
}

/// The kit's compute shaders with the textures of the library.
#[derive(Debug)]
pub(super) struct CheapPool {
    initialize: HookCompute,
    update: HookCompute,
    spawn: HookCompute,
    /// Reach spawns for all emitters of the same two textures at once, by rows
    /// of a buffer; Halo 4 for one emitter at a time.
    by_rows: bool,
    random: Arc<CheapTexels>,
    turbulence: Turbulence,
}

#[derive(Debug)]
enum Turbulence {
    One(Arc<CheapTexels>),
    Layers(RainImage),
}

/// What is on the card. It goes with the device that made it.
pub(super) struct CheapGpu {
    device: u64,
    /// The particles; none before the first step.
    pub(super) state: Option<wgpu::Buffer>,
    /// The last step that [`Self::state`] has seen.
    applied: u64,
    pub(super) images: HashMap<TextureKey, Arc<CachedTexture>>,
    pub(super) samplers: SamplerCache,
    types: Option<wgpu::TextureView>,
    /// Bound as the fog's table while there is no fog, which no shader then
    /// reads.
    no_fog: Option<wgpu::TextureView>,
    maps: Vec<(Arc<CheapTexels>, wgpu::TextureView)>,
}

impl std::fmt::Debug for CheapGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CheapGpu").field("device", &self.device).field("applied", &self.applied).finish_non_exhaustive()
    }
}

impl CheapGpu {
    /// The one of `gpu`, new where `held` has none or a lost device's.
    pub(super) fn of<'a>(held: &'a mut Option<Self>, gpu: &Gpu) -> &'a mut Self {
        if held.as_ref().is_some_and(|known| known.device != gpu.id) {
            *held = None;
        }
        held.get_or_insert_with(|| Self {
            device: gpu.id,
            state: None,
            applied: 0,
            images: HashMap::new(),
            samplers: SamplerCache::default(),
            types: None,
            no_fog: None,
            maps: Vec::new(),
        })
    }

    pub(super) fn types(&mut self, gpu: &Gpu, rows: &[[f32; 4]]) -> wgpu::TextureView {
        let make = || float_texture(gpu, "cheap particle types", TYPE_TEXTURE, wgpu::TextureFormat::Rgba32Float, bytemuck::cast_slice(rows));
        self.types.get_or_insert_with(make).clone()
    }

    pub(super) fn no_fog(&mut self, gpu: &Gpu) -> wgpu::TextureView {
        let make = || float_texture(gpu, "no fog", [1, 1], wgpu::TextureFormat::Rgba16Float, &[0; 8]);
        self.no_fog.get_or_insert_with(make).clone()
    }

    /// A map as halves, which can be filtered on every card.
    fn map(&mut self, gpu: &Gpu, map: &Arc<CheapTexels>) -> wgpu::TextureView {
        if let Some((_, view)) = self.maps.iter().find(|(known, _)| Arc::ptr_eq(known, map)) {
            return view.clone();
        }
        let halves: Vec<u16> = map.texels.iter().flatten().map(|&value| f32_to_half(value)).collect();
        let size = [map.width as u32, map.height as u32];
        let view = float_texture(gpu, "cheap particle map", size, wgpu::TextureFormat::Rgba16Float, bytemuck::cast_slice(&halves));
        self.maps.push((Arc::clone(map), view.clone()));
        view
    }
}

/// What the update takes from the view that runs it.
struct Sight {
    /// For `mul(place, View_Projection)`, its y turned: our targets hold the
    /// picture's bottom row first.
    clip: [f32; 16],
    camera: [f32; 16],
    /// `x` and `y` of `1 / (x + (1 - depth) * y)`.
    depth: [f32; 4],
}

impl Sight {
    fn new(view: &View) -> Self {
        let camera = camera_to_world(view);
        // The shader follows a ray from the eye, which a view without
        // perspective does not have: every particle is off its picture.
        let Some([constant, slope]) = view.inverse_distance() else {
            let mut clip = [0.0; 16];
            clip[12..].copy_from_slice(&[3.0, 3.0, 0.0, 1.0]);
            return Self { clip, camera, depth: [1.0, 0.0, 0.0, 0.0] };
        };
        let mut clip = flat(&view.view_projection());
        for column in clip.as_chunks_mut::<4>().0 {
            column[1] = -column[1];
        }
        Self { clip, camera, depth: [constant + slope, -slope, 0.0, 0.0] }
    }
}

/// A frame's update and spawns.
#[derive(Debug)]
pub(super) struct CheapUpdate {
    pub(super) program: Arc<CheapProgram>,
    /// Every step whose particles may live, the oldest first.
    pub(super) steps: Vec<Arc<CheapStep>>,
}

impl FrameHook for CheapUpdate {
    fn warm(&self, gpu: &Gpu, _: &GraphCaps) {
        let pool = &self.program.pool;
        for shader in [&pool.initialize, &pool.update, &pool.spawn] {
            shader.warm(gpu);
        }
    }

    fn record(&self, cx: &mut HookContext<'_>) -> Result<(), String> {
        let (Some(first), Some(last)) = (self.steps.first(), self.steps.last()) else { return Ok(()) };
        let depth = depth_view(cx.texture(TargetRef::Depth));
        let normal = cx.texture(NORMAL).view.clone();
        let sight = Sight::new(&cx.frame.view);
        let gpu = cx.gpu;
        let mut guard = self.program.gpu.lock().unwrap_or_else(PoisonError::into_inner);
        let held = CheapGpu::of(&mut guard, gpu);
        let types = held.types(gpu, &self.program.types);
        let pool = &self.program.pool;
        // One pass for all: a new view of a level full of emitters runs
        // thousands of dispatches (m020: 5542).
        let mut pass = cx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cheap particles"), timestamp_writes: None });
        let state = match held.state.take().filter(|_| (first.serial - 1..=last.serial).contains(&held.applied)) {
            Some(state) => state,
            // Steps are missing, or the simulation began anew: what lives comes
            // of the steps at hand.
            None => {
                let state = pool.empty(gpu, &mut pass)?;
                held.applied = first.serial - 1;
                state
            }
        };
        held.state = Some(state.clone());
        for step in &self.steps {
            if step.serial <= held.applied {
                continue;
            }
            let run = Run { gpu, step, state: &state, types: &types, layers: pool.layers(self.program.image.layers()) };
            if let Some(turbulence) = &step.update {
                pool.update(&mut pass, held, &run, &sight, turbulence, [&depth, &normal])?;
            }
            if pool.by_rows {
                pool.spawn_rows(&mut pass, held, &run)?;
            } else {
                pool.spawn_each(&mut pass, held, &run)?;
            }
            held.applied = step.serial;
        }
        Ok(())
    }
}

/// What every dispatch of a step takes.
struct Run<'a> {
    gpu: &'a Gpu,
    step: &'a CheapStep,
    state: &'a wgpu::Buffer,
    types: &'a wgpu::TextureView,
    layers: [f32; 4],
}

/// What the two games' spawns differ in.
struct Spawned<'a> {
    count: u32,
    uniforms: &'a [(&'static str, UniformValue<'a>)],
    buffers: &'a [(&'static str, &'a wgpu::Buffer)],
}

impl CheapPool {
    pub(super) fn load(cx: &LoadCx<'_>, library: &CheapLibrary) -> Result<Option<Self>, LoadError> {
        let by_rows = !library.turbulence_per_type;
        let [initialize, update, spawn] = shaders(by_rows);
        let materials = cx.materials()?;
        let shader = |shader: &ComputeShader| {
            HookCompute::engine(materials, shader, UNFILTERED).map_err(|why| cx.note(format!("cheap particles: {why}"))).ok()
        };
        let (Some(initialize), Some(update), Some(spawn)) = (shader(initialize), shader(update), shader(spawn)) else { return Ok(None) };
        let turbulence = match &library.turbulence_map {
            CheapTurbulenceMap::One(map) => Turbulence::One(Arc::clone(map)),
            CheapTurbulenceMap::Layers(image) => match read_image(cx, Some(&image.bitmap), TextureKind::D2Array)? {
                Some(image) => Turbulence::Layers(image),
                None => return Ok(None),
            },
        };
        Ok(Some(Self { initialize, update, spawn, by_rows, random: Arc::clone(&library.random), turbulence }))
    }

    /// `vs_array_texture_parameters`: a place from 0 to 1 to the layer of the
    /// render texture, then of the turbulence (Reach `0x1405BB210`, Halo 4
    /// `0x1406A74A0`).
    fn layers(&self, render: u32) -> [f32; 4] {
        let turbulence = match &self.turbulence {
            Turbulence::One(_) => 1,
            Turbulence::Layers(image) => image.layers(),
        };
        [render as f32, -0.5, turbulence as f32, -0.5]
    }

    /// A pool in which nothing lives.
    fn empty(&self, gpu: &Gpu, pass: &mut wgpu::ComputePass<'_>) -> Result<wgpu::Buffer, String> {
        let state = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cheap particles"),
            size: MOST_PARTICLES as u64 * PARTICLE_BYTES,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let uniforms = [index_range(MOST_PARTICLES as u32)];
        let values = HookValues { uniforms: &uniforms, textures: &[], buffers: &[(PARTICLE_STATE, &state)] };
        self.initialize.dispatch_in(gpu, pass, groups(MOST_PARTICLES as u32), values)?;
        Ok(state)
    }

    /// Reach `0x1405BC150`, Halo 4 `0x1406A7E60`: the depth and the normals are
    /// read point by point, clamped.
    fn update(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        held: &mut CheapGpu,
        run: &Run<'_>,
        sight: &Sight,
        turbulence: &[[f32; 4]],
        [depth, normal]: [&wgpu::TextureView; 2],
    ) -> Result<(), String> {
        use UniformValue::{Matrix, Rows, Vec4};
        let gpu = run.gpu;
        let push = match &self.turbulence {
            Turbulence::One(map) => held.map(gpu, map),
            Turbulence::Layers(image) => image.uploaded(gpu, &mut held.images)?.view.clone(),
        };
        let point = held.samplers.get(gpu, SamplerState::point_clamp());
        let wrapped = held.samplers.get(gpu, TURBULENCE_SAMPLER);
        let delta = [run.step.dt, 0.0, 0.0, 0.0];
        let uniforms = [
            ("delta_time", Vec4(delta)),
            ("vs_deltaTime", Vec4(delta)),
            ("collision_depth_constants", Vec4(sight.depth)),
            ("vs_collisionDepthConstants", Vec4(sight.depth)),
            ("turbulence_transform", Rows(turbulence)),
            ("vs_turbulenceTransform", Rows(turbulence)),
            ("vs_array_texture_parameters", Vec4(run.layers)),
            ("vs_arrayTextureParameters", Vec4(run.layers)),
            ("View_Projection", Matrix(&sight.clip)),
            ("vs_view_view_projection_matrix", Matrix(&sight.clip)),
            ("Camera_To_World", Matrix(&sight.camera)),
            ("vs_view_camera_to_world_matrix", Matrix(&sight.camera)),
            // Halo 4 keeps the two channels of a normal on the camera's axes.
            ("vs_worldspace_normal_axis", Matrix(&sight.camera)),
            index_range(MOST_PARTICLES as u32),
        ];
        let textures = [
            ("collision_depth_buffer", depth, &*point),
            ("cs_collisionDepthBuffer", depth, &*point),
            ("collision_normal_buffer", normal, &*point),
            ("cs_collisionNormalBuffer", normal, &*point),
            ("velocity_texture", &push, &*wrapped),
            ("cs_turbulenceSampler", &push, &*wrapped),
            ("cs_type_texture", run.types, &*point),
            ("cs_typeSampler", run.types, &*point),
        ];
        let values = HookValues { uniforms: &uniforms, textures: &textures, buffers: &[(PARTICLE_STATE, run.state)] };
        self.update.dispatch_in(gpu, pass, groups(MOST_PARTICLES as u32), values)
    }

    /// Reach `0x1405BBD40`: what is gathered is spawned when the next emitter
    /// has another position or velocity texture (`0x1405BB5B0`).
    fn spawn_rows(&self, pass: &mut wgpu::ComputePass<'_>, held: &mut CheapGpu, run: &Run<'_>) -> Result<(), String> {
        let gpu = run.gpu;
        let alike = |a: &CheapSpawn, b: &CheapSpawn| Arc::ptr_eq(&a.position, &b.position) && Arc::ptr_eq(&a.velocity, &b.velocity);
        for batch in run.step.spawns.chunk_by(alike) {
            let rows = rows(batch);
            if rows.is_empty() {
                continue;
            }
            let emitters: Vec<[u32; PARAM_WORDS]> = batch.iter().map(params).collect();
            let row_buffer = gpu.buffer_with_contents("cheap particle rows", bytemuck::cast_slice(&rows), wgpu::BufferUsages::STORAGE);
            let emitter_words = bytemuck::cast_slice(emitters.as_flattened());
            let emitter_buffer = gpu.buffer_with_contents("cheap particle emitters", emitter_words, wgpu::BufferUsages::STORAGE);
            let count = (rows.len() * ROW) as u32;
            let spawned = Spawned {
                count,
                uniforms: &[("delta_time", UniformValue::Vec4([run.step.dt, 0.0, 0.0, 0.0])), index_range(count)],
                buffers: &[("cheap_particle_row_buffer", &row_buffer), ("spawn_params_buffer", &emitter_buffer)],
            };
            self.spawn(pass, held, run, &batch[0], &spawned)?;
        }
        Ok(())
    }

    /// Halo 4 `0x1406A77E0`, and `0x1406A7AF0` for each run of the ring.
    fn spawn_each(&self, pass: &mut wgpu::ComputePass<'_>, held: &mut CheapGpu, run: &Run<'_>) -> Result<(), String> {
        use UniformValue::{Bool, Vec4};
        for spawn in &run.step.spawns {
            let [placement, speeds, times, thresholds, constants] = spawn.parameters;
            let [random, position, velocity] = spawn.transforms;
            for slots in &spawn.slots {
                let count = slots.len() as u32;
                let uniforms = [
                    ("vs_deltaTime", Vec4([run.step.dt, 0.0, 0.0, 0.0])),
                    ("vs_spawnPosition", Vec4(spawn.place)),
                    ("vs_spawnForward", Vec4(padded(spawn.forward))),
                    ("vs_spawnUp", Vec4(padded(spawn.up))),
                    ("vs_spawnPositionParameters", Vec4(placement)),
                    ("vs_spawnVelocityParameters", Vec4(speeds)),
                    ("vs_spawnTimeParameters", Vec4(times)),
                    ("vs_spawnTypeThresholds", Vec4(thresholds)),
                    ("vs_spawnTypeConstants", Vec4(constants)),
                    ("vs_randomSamplerTransform", Vec4(random)),
                    ("vs_positionSamplerTransform", Vec4(position)),
                    ("vs_velocitySamplerTransform", Vec4(velocity)),
                    ("vs_spawnVelocityNormalize", Bool(spawn.normalize)),
                    ("vs_positionInLocalSpace", Bool(spawn.position_local)),
                    ("vs_velocityInLocalSpace", Bool(spawn.velocity_local)),
                    ("vs_spawnOffset", Vec4([slots.start as f32, 0.0, 0.0, 0.0])),
                    index_range(count),
                ];
                self.spawn(pass, held, run, spawn, &Spawned { count, uniforms: &uniforms, buffers: &[] })?;
            }
        }
        Ok(())
    }

    /// `maps`: whose position and velocity textures are bound.
    fn spawn(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        held: &mut CheapGpu,
        run: &Run<'_>,
        maps: &CheapSpawn,
        spawned: &Spawned<'_>,
    ) -> Result<(), String> {
        let gpu = run.gpu;
        let [random, position, velocity] = [&self.random, &maps.position, &maps.velocity].map(|map| held.map(gpu, map));
        let wrapped = held.samplers.get(gpu, SPAWN_SAMPLER);
        let point = held.samplers.get(gpu, SamplerState::point_clamp());
        let textures = [
            ("random_texture", &random, &*wrapped),
            ("cs_randomSampler", &random, &*wrapped),
            ("position_texture", &position, &*wrapped),
            ("cs_positionSampler", &position, &*wrapped),
            ("velocity_texture", &velocity, &*wrapped),
            ("cs_velocitySampler", &velocity, &*wrapped),
            ("cs_type_texture", run.types, &*point),
            ("cs_typeSampler", run.types, &*point),
        ];
        let mut buffers = vec![(PARTICLE_STATE, run.state)];
        buffers.extend_from_slice(spawned.buffers);
        let values = HookValues { uniforms: spawned.uniforms, textures: &textures, buffers: &buffers };
        self.spawn.dispatch_in(gpu, pass, groups(spawned.count), values)
    }
}

/// Those that empty the pool, move it and spawn into it.
fn shaders(reach: bool) -> [&'static ComputeShader; 3] {
    if reach {
        [&REACH_CHEAP_PARTICLES_INITIALIZE, &REACH_CHEAP_PARTICLES_UPDATE, &REACH_CHEAP_PARTICLES_SPAWN]
    } else {
        [&HALO4_CHEAP_PARTICLES_INITIALIZE, &HALO4_CHEAP_PARTICLES_UPDATE, &HALO4_CHEAP_PARTICLES_SPAWN]
    }
}

fn groups(count: u32) -> [u32; 3] {
    [count.div_ceil(THREADS), 1, 1]
}

/// The first number and the count.
fn index_range(count: u32) -> (&'static str, UniformValue<'static>) {
    ("particle_index_range", UniformValue::Vec4([0.0, count as f32, 0.0, 0.0]))
}

fn padded([x, y, z]: [f32; 3]) -> [f32; 4] {
    [x, y, z, 0.0]
}

/// `cheap_particle_row_buffer` (`0x1405BBAD0`): the first slot, then the
/// emitter over the count of at most [`ROW`].
fn rows(batch: &[CheapSpawn]) -> Vec<[u32; 2]> {
    let mut rows = Vec::new();
    for (emitter, spawn) in (0_u32..).zip(batch) {
        for slots in &spawn.slots {
            for start in slots.clone().step_by(ROW) {
                rows.push([start, (emitter << 16) | (slots.end - start).min(ROW as u32)]);
            }
        }
    }
    rows
}

/// A row of `spawn_params_buffer` (`0x1405BB5B0`).
fn params(spawn: &CheapSpawn) -> [u32; PARAM_WORDS] {
    let floats = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    let words = [
        floats(spawn.parameters.as_flattened()),
        floats(spawn.transforms.as_flattened()),
        [spawn.normalize, spawn.position_local, spawn.velocity_local].map(u32::from).to_vec(),
        floats(&spawn.place),
        floats(&padded(spawn.forward)),
        floats(&padded(spawn.up)),
    ]
    .concat();
    let mut row = [0; PARAM_WORDS];
    row.copy_from_slice(&words);
    row
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render_methods::hook_shader::is_named;
    use blam_shade::interface::BlockLifetime;
    use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
    use blam_sim::render_methods::shader_files::TagShaderFiles;
    use blam_sim::tag_files::test_kits;
    use blam_tags::game::GameId;

    fn spawn(slots: Vec<std::ops::Range<u32>>) -> CheapSpawn {
        let map = Arc::new(CheapTexels { width: 1, height: 1, texels: vec![[0.0; 4]] });
        CheapSpawn {
            parameters: std::array::from_fn(|row| std::array::from_fn(|at| (row * 4 + at) as f32)),
            transforms: std::array::from_fn(|row| std::array::from_fn(|at| (20 + row * 4 + at) as f32)),
            normalize: true,
            position_local: false,
            velocity_local: true,
            place: [35.0, 36.0, 37.0, 38.0],
            forward: [39.0, 40.0, 41.0],
            up: [43.0, 44.0, 45.0],
            position: Arc::clone(&map),
            velocity: map,
            slots,
            lifetime: 1.0,
        }
    }

    /// By the reflection data of Reach's compiled spawn shader: 188 bytes, the
    /// flags at 128, the place at 140, forward at 156 and up at 172.
    #[test]
    fn an_emitters_row_is_laid_out_as_the_spawn_reads_it() {
        let row = params(&spawn(Vec::new()));
        assert_eq!(size_of_val(&row), 188);
        assert_eq!(row[32..35], [1, 0, 1]);
        for at in (0..32).chain(35..42).chain(43..46) {
            assert_eq!(f32::from_bits(row[at]), at as f32);
        }
        assert_eq!([row[42], row[46]], [0, 0]);
    }

    #[test]
    fn a_spawn_is_cut_into_rows_of_sixteen() {
        let batch = [spawn(vec![8180..8192, 0..20]), spawn(std::iter::once(20..21).collect())];
        assert_eq!(rows(&batch), [[8180, 12], [0, 16], [16, 4], [20, (1 << 16) | 1]]);
    }

    /// `mul(place, clip)`.
    fn through(clip: &[f32; 16], [x, y, z]: [f32; 3]) -> [f32; 4] {
        let place = [x, y, z, 1.0];
        std::array::from_fn(|row| (0..4).map(|column| clip[column * 4 + row] * place[column]).sum())
    }

    /// The eye looks along x from `(1, 2, 3)`, with the near plane at a tenth and
    /// no far one. What is 4 units ahead and one up has the depth 0.025, which
    /// the shader turns back into 4, and is in the rows above the middle, which
    /// our targets hold last: the shader's `y * -0.5 + 0.5` has to be past a
    /// half. A view without perspective sees no particle.
    #[test]
    fn the_update_finds_a_particle_in_the_picture_of_the_view() {
        let view = View {
            position: [1.0, 2.0, 3.0],
            forward: [1.0, 0.0, 0.0],
            view: [[0.0, 0.0, -1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [2.0, -3.0, 1.0, 1.0]],
            projection: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 0.1, 0.0]],
            ..View::default()
        };
        let place = [5.0, 2.0, 4.0];
        let sight = Sight::new(&view);
        let [x, y, z, w] = through(&sight.clip, place);
        assert!(x.abs() < 1e-6 && (w - 4.0).abs() < 1e-5);
        assert!((y / w * -0.5 + 0.5 - 0.625).abs() < 1e-5, "{y}");
        let distance = 1.0 / (sight.depth[0] + (1.0 - z / w) * sight.depth[1]);
        assert!((distance - 4.0).abs() < 1e-3, "{distance}");

        let parallel = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.01, 0.0], [0.0, 0.0, 0.0, 1.0]];
        let [x, y, _, w] = through(&Sight::new(&View { projection: parallel, ..view }).clip, place);
        assert!(x / w > 1.0 && y / w > 1.0, "off the picture");
    }

    /// Every texture and buffer that the kits' three shaders bind has a value
    /// here, each writes the particles alone, and the constants have the names
    /// that the dispatches give.
    #[test]
    fn the_kits_compute_shaders_bind_what_the_steps_give() {
        const TEXTURES: [&str; 13] = [
            "collision_depth_buffer",
            "cs_collisionDepthBuffer",
            "collision_normal_buffer",
            "cs_collisionNormalBuffer",
            "velocity_texture",
            "cs_turbulenceSampler",
            "cs_type_texture",
            "cs_typeSampler",
            "random_texture",
            "cs_randomSampler",
            "position_texture",
            "cs_positionSampler",
            "cs_velocitySampler",
        ];
        const REACH: [&[&str]; 3] = [
            &["particle_index_range"],
            &["particle_index_range", "delta_time", "collision_depth_constants", "turbulence_transform", "View_Projection", "Camera_To_World"],
            &["particle_index_range", "delta_time"],
        ];
        const LATER: [&[&str]; 3] = [
            &["particle_index_range"],
            &[
                "particle_index_range",
                "vs_deltaTime",
                "vs_collisionDepthConstants",
                "vs_turbulenceTransform",
                "vs_arrayTextureParameters",
                "vs_view_view_projection_matrix",
                "vs_view_camera_to_world_matrix",
                "vs_worldspace_normal_axis",
            ],
            &["particle_index_range", "vs_deltaTime", "vs_spawnPosition", "vs_spawnUp", "vs_spawnTypeConstants", "vs_spawnOffset", "vs_velocityInLocalSpace"],
        ];
        for game in [GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            let Some(kit) = test_kits::kit(game) else { continue };
            let tags = kit.tags();
            let session = ShaderLibrary::new(ShaderLibraryConfig::default()).session(TagShaderFiles::new(&tags));
            let reach = game == GameId::HaloReach;
            for (shader, wanted) in shaders(reach).into_iter().zip(if reach { REACH } else { LATER }) {
                let program = session.compute(shader).unwrap_or_else(|fault| panic!("{game:?} {}: {fault:?}", shader.file));
                let interface = &program.interface;
                for texture in &interface.textures {
                    assert!(TEXTURES.iter().any(|name| is_named(texture, name)), "{game:?} {}: {}", shader.file, texture.name);
                }
                for buffer in &interface.buffers {
                    let state = buffer.name == PARTICLE_STATE;
                    assert_eq!(interface.written.contains(&buffer.binding), state, "{game:?} {}: {}", shader.file, buffer.name);
                    let known = state || ["cheap_particle_row_buffer", "spawn_params_buffer"].contains(&buffer.name.as_str());
                    assert!(known, "{game:?} {}: {}", shader.file, buffer.name);
                }
                let blocks = BlockLifetime::ALL.into_iter().filter_map(|lifetime| interface.block(lifetime));
                let members: Vec<&str> = blocks.flat_map(|block| &block.members).map(|member| member.name.as_str()).collect();
                for name in wanted {
                    assert!(members.contains(name), "{game:?} {}: {name} is not in {members:?}", shader.file);
                }
            }
        }
    }
}
