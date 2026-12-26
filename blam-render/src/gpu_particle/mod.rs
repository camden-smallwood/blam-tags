//! Ares `gpu_particle/`: particle blocks, beams, contrails and light volumes on the GPU.

pub mod common_gpu;
pub mod contrail_gpu;
pub mod light_volume_gpu;
pub mod light_volume_gpu_halo4;
pub mod particle_block_halo4;
pub mod particle_emitter_gpu_halo4;
pub(crate) mod quads_halo2;
pub(crate) mod stage_inputs;
pub mod tracer_gpu_halo4;
pub mod trail_material;
