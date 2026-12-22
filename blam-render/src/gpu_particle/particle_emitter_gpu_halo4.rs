//! Halo 4's particles that draw through a material of their own, on the wgpu
//! renderer: the GL preview's Halo 4 particle path (`h4::effects::particle_pass`,
//! `c_particle_emitter_gpu::render`, X360 0x82A88A30, MCC 0x1408E5560) with the
//! particle's material translated by the emitter's wgpu back end.
//!
//! - **Pass.** The material shader's `_default` technique: its `particle`
//!   vertex pass (`particle_model` for a particle model) and its `_default`
//!   pixel pass (`particle_techniques.fxh`), as `resolve_h4_effect_material`
//!   picks them, translated with `Backend::Wgpu450` and linked. The
//!   renderer's own fix-ups follow (`patch_stage`: the header, the y turn,
//!   the depth form).
//! - **States.** Each emitter's live particles packed as the GL preview packs
//!   them (`H4EmitterDraw::packed`, `pack_particle_state`: twenty words of
//!   `s_raw_particle_state`) in the storage buffer the pass reads as
//!   `vs_particle_state_buffer`; a particle model's strip as `mesh_vertices`.
//! - **Drawing.** The GL preview draws `states.len()` instances of a four
//!   vertex strip (or the model's longest variant) with
//!   `draw_arrays_instanced`. Here a placeholder mesh holds the same strips as
//!   a triangle list, one particle after another, so `SV_VertexID` runs over
//!   every particle's corners: the vertex shader's own split
//!   (`instance_index = round((index + 0.5) / vertexCount - 0.5)`,
//!   `particle.fxh` 474) finds the particle. `SV_InstanceID` is the
//!   executor's record (it does not start at 0), so the vertex text reads 0
//!   for it ([`INSTANCE_INDEX`]). The states are padded to the mesh's
//!   capacity with zero words: a state of alpha 0 is killed by the shader
//!   itself (`STATE.m_color.w == 0.0f` → `KillParticle`, `particle.fxh` 481).
//! - **One draw per emitter.** `vs_emitter_to_world_matrix`, the near fade and
//!   `psBlackOrWhitePointEnabled` are an emitter's, so each live emitter slot
//!   of a system is its own instance and material, in the order the GL
//!   preview draws them (the executor's back-to-front sort is stable).
//! - **Constants** (`draw_h4_particles`'s loop): `vsRenderState` member by
//!   member (`SetMaterialRenderState`, X360 0x83AD5618), the particle's
//!   sprite and model constants, the default probe's lighting, the pixel
//!   bools, then what every Halo 4 effect shares (`h4::effects::gl::
//!   shared_value`: the view's matrices, the blend constant, the exposures,
//!   the engine's globals, the draw's functions, the bake).
//! - **Soft fade.** `ComputeDepthFade` decodes the game's depth through
//!   `psDepthConstants` (`depth_fade.fxh`). The GL preview rewires the decode
//!   to its window depth (`rewire_depth_fade`); here it is rewired to the
//!   frame's depth target as the view wrote it ([`DEPTH_DECODE`]): the
//!   distance along the view from the clip z and w of the view's own matrix
//!   ([`fade_constants`]), in `psDepthConstants.xyw` (`.z` stays 1, the
//!   GL preview's whole pixels).
//! - **State** (`H4EffectGl::begin`): the material's blend
//!   (`set_alpha_blend_mode_custom_device_no_cache`, [`effect_blend`]),
//!   depth tested and not written, no culling, colour written without alpha.
//!
//! - **In a level** ([`H4ParticleParts::set_level`]): the engine's globals
//!   (the exposures above all) are the level's ([`H4LevelGlobals`], asked
//!   with no instance) before the preview's; `games::halo4::effects` attaches
//!   the level's sets.
//!
//! Not carried here: a level's probe lighting (the GL preview's default probe
//! is used, as in the object view: Halo 4's
//! `effect_lightprobe_setup_lighting_constants` is not traced); outside a
//! level, atmosphere fog (`s_atmosphere_fog_enable` stays 0; in a level the
//! view's, [`particle_atmosphere`]); a slot's emitter is the slot-th live one
//! of the view (an emitter with no live particle drops out of the list as in
//! `live_emitters`, so a later one moves up a slot); particles past a slot's
//! capacity (twice the most seen when attached) are not drawn, and counted.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, PoisonError};

use blam_tags::bitmap::SubresourceOrder;
use blam_tags::render_method::AlphaBlendMode;

use crate::effects::effects::EffectsLayer;
use crate::effects::effects::SetFeed;
use crate::effects::effects::add_effect_part;
use crate::effects::particle_emitter::PARTICLE_ENTRY;
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::effects::particle_system::ParticleSet;
use blam_sim::render::render_view::view_frame_of;
use blam_sim::bitmaps::bitmap_images::Image;
use blam_sim::bitmaps::bitmap_images::ImageTexels;
use blam_sim::objects::object_functions::FunctionValues;
use blam_sim::render::render_quads::GlobalSortLayer;
use blam_sim::render::render_view::ViewFrame;
use blam_sim::render_methods::render_method_types::{Gen3Texture, Gen3Value, Gen3Values};
use crate::gpu_particle::particle_block_halo4::H4EmitterDraw;
use crate::gpu_particle::particle_block_halo4::H4ParticleRender;
use crate::gpu_particle::particle_block_halo4::custom_vert_registers;
use crate::render::lighting_interface_halo4::h4_frame_value;
use blam_sim::render_methods::material_submit_halo4::DrawnObject;
use blam_sim::render_methods::material_submit_halo4::H4Draw;
use blam_sim::render_methods::material_submit_halo4::blend_constant;
use blam_sim::render_methods::material_submit_halo4::blend_constant_in_view;
use crate::rasterizer::rasterizer_shader_definitions::ShaderCache;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::cache::texture_cache::OwnedTexture;
use crate::cache::texture_cache::TextureKey;
use crate::cache::texture_cache::TextureSource;
use blam_sim::render::render_view::View;
use blam_sim::render::render_view::DepthConvention;
use crate::rasterizer::rasterizer_textures::mip_below;
use crate::render_methods::render_method_submit::MemberValue;
use crate::render_methods::render_method_submit::camera_matrices;
use crate::render_methods::render_method_submit::patch_stage;
use crate::render_methods::render_method_submit::sampler_state;
use crate::render_methods::render_method_submit::write_member;
use crate::render_methods::render_method_submit_halo4::H4LevelGlobals;
use crate::render_methods::render_method_submit_halo4::H4ObjectValues;
use crate::render_methods::render_method_submit_halo4::normal_axis;
use crate::render_methods::render_method_submit_halo4::write_mat3;
use crate::rasterizer::rasterizer_shader_definitions_halo4::H4Shaders;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_textures::TextureKind;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::unit_or_unchanged;
use blam_tags::math::matrix_math::transform_point;
use blam_tags::math::matrix_math::transform_vector;
use blam_tags::math::matrix_math::translation;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::SortLayer;
use crate::render_methods::render_method_submit::StorageData;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render::render_mesh::SortPoint;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_stages::TargetRef;
use crate::render::views::render_player_view::{MISMATCH_RGBA, constant_texture};
use blam_shade::hlsl::emit::{Backend, Stage, TranslateOptions, Translated, link, translate};
use blam_shade::hlsl::parse::Program;
use blam_shade::interface::{TextureKind as InterfaceTextureKind, UniformBlock, UniformMember, ValueType, WgpuInterface};

/// What the wgpu back end writes for `SV_InstanceID` (`core::hlsl::emit`),
/// and what the particle's vertex stage reads in its place: the one strip of
/// every particle is drawn as one instance.
pub const INSTANCE_INDEX: &str = "int(gl_InstanceIndex)";

/// `ComputeDepthFade`'s decode as the emitter writes it (the GL preview's
/// `rewire_depth_fade` anchor; the wgpu back end writes the same line).
pub const DEPTH_DECODE: &str = "float l_sceneDepth = (1.0 / ((psDepthConstants.x + psDepthConstants.y) - (psDepthConstants.y * l_depthValue.x)));";

/// The states' storage buffer and the model strip's, as the pass names them
/// (`particle_parameters.fxh` 182–183).
const STATE_BUFFER: &str = "vs_particle_state_buffer";
const MESH_BUFFER: &str = "mesh_vertices";

/// Words of one packed state (`s_raw_particle_state`).
pub const STATE_WORDS: usize = 20;

/// `effect_lightprobe_setup_lighting_constants` with the default probe (the
/// GL preview's `DEFAULT_LIGHTING`): bright direction, bright and dark
/// colours, ambient. In a level each set's own (`games::halo4::effects::
/// effect_lighting_constants`, [`H4ParticleParts::set_lighting`]) replaces it;
/// that rule gives these four from `s_lightmap_sample::SetDefaultLighting`.
pub const DEFAULT_LIGHTING: [[f32; 4]; 4] =
    [[0.0, 0.0, 1.0, 0.0], [0.413_803, 0.381_972, 0.381_972, 0.0], [1.177_747, 1.145_916, 1.145_916, 0.0], [0.5, 0.48, 0.48, 0.0]];

/// The system postprocess's far fade when the tag has none (the GL
/// preview's `NO_FAR_FADE`, which it draws every system with).
#[cfg(test)]
const NO_FAR_FADE: [f32; 2] = [1e-4, 10_000.0];

// ---------------------------------------------------------------- the mesh

/// A billboard's strip (`TRIANGLE_STRIP` of four) as a list, particle after
/// particle: the strip's triangles (0, 1, 2) and (2, 1, 3), at `4p`.
pub fn billboard_indices(particles: u32) -> Vec<u32> {
    (0..particles).flat_map(|p| [0, 1, 2, 2, 1, 3].map(|k| 4 * p + k)).collect()
}

/// A model's strip of `vertices` (the longest variant) as a list, particle
/// after particle: the strip's triangles (i, i+1, i+2), at `p · vertices`.
/// No culling, so the strip's alternate winding needs no swap.
pub fn model_indices(particles: u32, vertices: u32) -> Vec<u32> {
    let triangles = vertices.saturating_sub(2);
    (0..particles).flat_map(|p| (0..triangles).flat_map(move |i| [i, i + 1, i + 2].map(|k| p * vertices + k))).collect()
}

/// The particle and its strip vertex the vertex shader finds for `index`
/// (`default_particle_vs` then `do_some_bungie_stuff_*`, `particle.fxh`
/// 626–663 and 474–475), with `SV_InstanceID` read as 0 and
/// `particle_index_range.x` 0: the billboard's corner swap (`vertex_id ^
/// ((vertex_id & 2) >> 1)`) first, then the split by `vertex_count`.
#[cfg(any(test, feature = "test-support"))]
pub fn shader_particle(index: u32, vertex_count: u32, billboard: bool) -> (i32, i32) {
    let input = if billboard { index ^ ((index & 2) >> 1) } else { index };
    let count = vertex_count as f32;
    let instance = ((input as f32 + 0.5) / count - 0.5).round() as i32;
    (instance, input as i32 - instance * vertex_count as i32)
}

// ---------------------------------------------------------------- the pass

/// `set_alpha_blend_mode_custom_device_no_cache` (X360 0x82BCCEC8) as
/// `h4::effects::gl::effect_blend` sets it: the colour's source and
/// destination factors and equation, `None` with blending off. `MAX`/`MIN`
/// ignore their factors in GL; wgpu asks for `One` with them.
pub fn effect_blend(mode: AlphaBlendMode) -> Option<wgpu::BlendState> {
    use AlphaBlendMode as Mode;
    use wgpu::{BlendFactor as F, BlendOperation as O};
    let (src_factor, dst_factor, operation) = match mode {
        Mode::Opaque | Mode::OpaqueAlphaBlend => return None,
        Mode::Additive | Mode::AlphaBlendAdditiveTransparent => (F::One, F::One, O::Add),
        Mode::Multiply => (F::Dst, F::Zero, O::Add),
        Mode::DoubleMultiply => (F::Dst, F::Src, O::Add),
        Mode::PreMultipliedAlpha | Mode::MultiplyAdd => (F::One, F::OneMinusSrcAlpha, O::Add),
        Mode::Maximum => (F::One, F::One, O::Max),
        Mode::AddSrcTimesDstAlpha => (F::DstAlpha, F::One, O::Add),
        // Halo 3's table's last entry is no Halo 4 option; it draws as the
        // entry it extends, as Halo 3's does.
        Mode::AddSrcTimesSrcAlpha | Mode::AddSrcTimesSrcAlphaAccumAlpha => (F::SrcAlpha, F::One, O::Add),
        Mode::InvAlphaBlend => (F::OneMinusSrcAlpha, F::SrcAlpha, O::Add),
        Mode::Minimum => (F::One, F::One, O::Min),
        Mode::RevSubtract => (F::One, F::One, O::ReverseSubtract),
        Mode::AlphaBlend
        | Mode::MotionBlurStatic
        | Mode::MotionBlurInhibit
        | Mode::ApplyShadowIntoShadowMask
        | Mode::AlphaBlendConstant
        | Mode::OverdrawApply
        | Mode::WetScreenEffect
        | Mode::ForgeLightmap
        | Mode::ForgeLightmapInv
        | Mode::ReplaceAllChannels
        | Mode::AlphaBlendMax => (F::SrcAlpha, F::OneMinusSrcAlpha, O::Add),
    };
    // `glBlendFunc` sets the alpha's factors with the colour's.
    let component = wgpu::BlendComponent { src_factor, dst_factor, operation };
    Some(wgpu::BlendState { color: component, alpha: component })
}

/// `H4EffectGl::begin`'s state for `mode`: its blend, depth tested and not
/// written, both faces, colour without alpha (`color_mask(true, true, true,
/// false)`).
pub fn particle_state(mode: AlphaBlendMode) -> PassState {
    let mut state = PassState::blended(BlendKey::new(effect_blend(mode)));
    state.depth_write = false;
    state.cull = CullKey::NONE;
    state.write_mask = [wgpu::ColorWrites::COLOR.bits() as u8; 4];
    state
}

/// `ComputeDepthFade`'s decode rewired to the frame's depth as `depth` has
/// the view write it: `q`, the view matrix's clip z / w at the pixel
/// (`GlFixup` stores `(w − z) / 2w`, `patch_stage`'s fix-up; `Direct` stores
/// z / w), then the distance along the view from [`fade_constants`].
///
/// `GlFixup` is the GL oracle's form, and it reads the depth as the GL
/// preview's buffer holds it: GL's window depth `d = 1 − stored`, rounded to
/// a float's step at `d` ([`GL_WINDOW_DEPTH`]), then `q = 2d − 1` as
/// `rewire_depth_decode` takes it. The reversed buffer here keeps far finer
/// steps near the far plane than GL's `d` near 1 (2⁻²⁴ in `[0.5, 1)`), and a
/// fade over a short range (the shield's extrusion, a few hundredths of a
/// unit) turns that step into visible differences `[S2-H4: the shield gate's
/// 97.2/95.1% round; the rounding is explicit (`round`) so a fast-math
/// compiler cannot fold `2(1 − x) − 1` back into `1 − 2x`]`.
pub fn depth_decode(depth: DepthConvention) -> String {
    let q = match depth {
        DepthConvention::Direct => "float l_window_q = l_depthValue.x;".to_owned(),
        DepthConvention::GlFixup => format!("{GL_WINDOW_DEPTH}\nfloat l_window_q = l_window_d * 2.0 - 1.0;"),
    };
    format!("{q}\nfloat l_sceneDepth = (psDepthConstants.x + l_window_q * psDepthConstants.y) / (l_window_q * psDepthConstants.w + (1.0 - psDepthConstants.w));")
}

/// GL's window depth from this renderer's `GlFixup` depth, on the float grid
/// GL's buffer stores it on (Apple's GL keeps `DEPTH24_STENCIL8` as a 32-bit
/// float depth `[inferred: Apple GPUs have no 24-bit depth format]`): the
/// step at `d` is `2^(⌊log₂ d⌋ − 23)`.
pub const GL_WINDOW_DEPTH: &str = "float l_window_d = 1.0 - l_depthValue.x;\nfloat l_window_step = exp2(floor(log2(max(l_window_d, 1.0e-30))) - 23.0);\nl_window_d = round(l_window_d / l_window_step) * l_window_step;";

/// [`GL_WINDOW_DEPTH`]'s rounding on the CPU: `1 − stored` in `f32` lands on
/// the same grid.
#[cfg(any(test, feature = "test-support"))]
pub fn gl_window_depth(stored: f32) -> f32 {
    1.0 - stored
}

/// `psDepthConstants` for [`depth_decode`]: along the view from the eye
/// (`camera_to_world`'s fourth column, `vs_view_camera_position`) the clip z
/// and w are affine, `z = a·t + b`, `w = c·t + e`, so `q = z / w` gives
/// `t = (b − q·e) / (q·c − a)`. Scaled by `k = 1 / (c − a)` the
/// denominator is `q·C + (1 − C)` with `C = c·k`, so three lanes hold it:
/// `B = b·k`, `E = −e·k`, `C`. `c − a` is not 0 for a reversed projection
/// (finite or infinite: `a ≤ 0 < c`), a standard one (`a > c`) or an
/// orthographic one (`c = 0`). B and E carry the backward axis's length, as
/// the particle's own depth (`dot(vs_view_camera_backward, −viewDir)`)
/// does. `.z` stays 1 (`ComputeDepthFade(fragment_position ·
/// psDepthConstants.z)`: whole pixels). A degenerate view gives the GL
/// preview's `[0, 0, 1, 0]`.
pub fn fade_constants(view_projection: &[f32; 16], camera_to_world: &[f32; 16]) -> [f32; 4] {
    let c = camera_to_world;
    let eye = [c[3], c[7], c[11]];
    let backward = [c[2], c[6], c[10]];
    let scale = (backward[0] * backward[0] + backward[1] * backward[1] + backward[2] * backward[2]).sqrt();
    if scale <= 0.0 {
        return [0.0, 0.0, 1.0, 0.0];
    }
    let forward = backward.map(|x| -x / scale);
    let m = view_projection;
    let clip = |p: [f32; 3]| -> [f32; 4] { std::array::from_fn(|j| (0..3).map(|i| m[i * 4 + j] * p[i]).sum::<f32>() + m[12 + j]) };
    let at = clip(eye);
    let ahead = clip(std::array::from_fn(|k| eye[k] + forward[k]));
    let (a, b, cw, e) = (ahead[2] - at[2], at[2], ahead[3] - at[3], at[3]);
    if (cw - a).abs() < 1e-12 {
        return [0.0, 0.0, 1.0, 0.0];
    }
    let k = 1.0 / (cw - a);
    [b * k * scale, -e * k * scale, 1.0, cw * k]
}

/// The distance [`depth_decode`] gives for a stored `depth` value (the
/// shader's arithmetic, for tests).
#[cfg(any(test, feature = "test-support"))]
pub fn decoded_depth(constants: [f32; 4], convention: DepthConvention, depth: f32) -> f32 {
    let q = match convention {
        DepthConvention::Direct => depth,
        DepthConvention::GlFixup => gl_window_depth(depth) * 2.0 - 1.0,
    };
    (constants[0] + q * constants[1]) / (q * constants[3] + (1.0 - constants[3]))
}

/// The vertex stage's text as this renderer draws it: `SV_InstanceID` read
/// as 0 (module doc), then the renderer's fix-ups.
pub fn patch_vertex(text: &str, depth: DepthConvention) -> Result<String, String> {
    if !text.contains(INSTANCE_INDEX) {
        return Err("the particle's vertex stage no longer reads SV_InstanceID where it did".to_owned());
    }
    patch_stage(&text.replace(INSTANCE_INDEX, "0"), Stage::Vertex, depth)
}

/// The pixel stage's text: the soft fade's decode rewired where the stage
/// has one (as `resolve_with_shader` rewires it only then), then the
/// renderer's fix-ups.
pub fn patch_pixel(text: &str, depth: DepthConvention) -> Result<String, String> {
    let text = if text.contains("psDepthConstants") {
        if !text.contains(DEPTH_DECODE) {
            return Err("the depth fade's decode is not where it was".to_owned());
        }
        text.replace(DEPTH_DECODE, &depth_decode(depth))
    } else {
        text.to_owned()
    };
    patch_stage(&text, Stage::Pixel, depth)
}

/// One stage of the `_default` technique's `pass` (the pixel stage from
/// `_default`), with the wgpu back end: `translate_pass_feeding`'s pick.
fn default_stage(program: &Program, pass: &str, stage: Stage, states: &[(&str, u32)]) -> Result<Translated, String> {
    let stage_name = if stage == Stage::Vertex { "vs" } else { "ps" };
    let pass = if stage == Stage::Pixel { "_default" } else { pass };
    let shader = program.pass_function("_default", pass, stage_name).ok_or_else(|| format!("no {stage_name} in _default/{pass}"))?;
    translate(
        program,
        &shader.function,
        stage,
        // The material's sampler LOD bias: particles, tracers and light
        // volumes submit through `material_submit` (H2AMP sapien 0x140C64850,
        // 0x140C684E0, 0x140C6BAA0 → 0x140C26F20 → 0x140C269C0); the values
        // are the effect material's (`insert_lod_biases`).
        &TranslateOptions { arguments: &shader.arguments, backend: Backend::Wgpu450, sampler_states: states, lod_bias: true, ..TranslateOptions::default() },
    )
}

/// A particle's translated pass: both stages as the renderer draws them and
/// what they bind.
#[derive(Clone)]
pub struct ParticlePass {
    pub vertex: ShaderStage,
    pub fragment: ShaderStage,
    pub interface: Arc<WgpuInterface>,
}

/// The `material_shader` at `shader`'s particle pass (`particle_model` for a
/// model), its textures sharing sampler slots by `states`, patched for
/// `depth` (module doc).
pub fn translate_particle_pass(shaders: &mut H4Shaders, shader: &str, model: bool, states: &[(&str, u32)], depth: DepthConvention) -> Result<ParticlePass, String> {
    let program = shaders.program(shader)?;
    let pass = if model { "particle_model" } else { "particle" };
    let vertex = default_stage(&program, pass, Stage::Vertex, states)?;
    let pixel = default_stage(&program, pass, Stage::Pixel, states)?;
    let linked = link(&vertex, &pixel, states).map_err(|why| format!("{shader} {pass}: {why}"))?;
    let vertex = patch_vertex(&linked.vertex, depth).map_err(|why| format!("{shader} {pass}: {why}"))?;
    let pixel = patch_pixel(&linked.pixel, depth).map_err(|why| format!("{shader} {pass}: {why}"))?;
    let stage = |text: String, fragment: bool| ShaderStage { label: "halo4 particle", source: StageSource::Glsl { source: Arc::from(text), fragment }, entry: "main".to_owned() };
    Ok(ParticlePass { vertex: stage(vertex, false), fragment: stage(pixel, true), interface: Arc::new(linked.interface) })
}

/// The `material_shader` at `shader`'s `_default` technique with `pass` as
/// its vertex pass and `_default`'s pixel pass (a light volume's
/// `light_volume`, a tracer's `tracer`: `resolve_h4_effect_material`'s pick
/// for the other state-strip effects), its textures sharing sampler slots by
/// `states`, patched for `depth` as a particle's is (the instance read as 0,
/// the soft fade rewired).
pub fn translate_effect_pass(shaders: &mut H4Shaders, shader: &str, pass: &str, states: &[(&str, u32)], depth: DepthConvention) -> Result<ParticlePass, String> {
    let program = shaders.program(shader)?;
    let vertex = default_stage(&program, pass, Stage::Vertex, states)?;
    let pixel = default_stage(&program, pass, Stage::Pixel, states)?;
    let linked = link(&vertex, &pixel, states).map_err(|why| format!("{shader} {pass}: {why}"))?;
    let vertex = patch_vertex(&linked.vertex, depth).map_err(|why| format!("{shader} {pass}: {why}"))?;
    let pixel = patch_pixel(&linked.pixel, depth).map_err(|why| format!("{shader} {pass}: {why}"))?;
    let stage = |text: String, fragment: bool| ShaderStage { label: "halo4 effect strip", source: StageSource::Glsl { source: Arc::from(text), fragment }, entry: "main".to_owned() };
    Ok(ParticlePass { vertex: stage(vertex, false), fragment: stage(pixel, true), interface: Arc::new(linked.interface) })
}

// ---------------------------------------------------------------- maps

/// The wgpu format a decoded image's texels upload as (`gl_format`).
fn texel_format(texels: ImageTexels) -> wgpu::TextureFormat {
    match texels {
        ImageTexels::Linear => wgpu::TextureFormat::Rgba8Unorm,
        ImageTexels::Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
        ImageTexels::Signed => wgpu::TextureFormat::Rgba8Snorm,
    }
}

/// The decode's signed texels, biased by 128, back as two's complement
/// (`signed_bytes`).
fn texel_bytes(rgba: &[u8], texels: ImageTexels) -> Vec<u8> {
    match texels {
        ImageTexels::Signed => rgba.iter().map(|byte| byte.wrapping_sub(128)).collect(),
        _ => rgba.to_vec(),
    }
}

/// `rgba` and its chain down to 1×1 by `mip_below` (`(sum + 2) / 4` of the
/// decode's bytes: the one CPU rule both renderers build a chain by for an
/// image no bitmap stores, never the driver's `glGenerateMipmap`), each level
/// converted as its texels upload, appended to `out`; the levels made.
fn generated_chain(rgba: &[u8], width: usize, height: usize, texels: ImageTexels, out: &mut Vec<u8>) -> u32 {
    out.extend(texel_bytes(rgba, texels));
    let (mut level, mut w, mut h, mut mips) = (rgba.to_vec(), width, height, 1);
    while w > 1 || h > 1 {
        let (next, nw, nh) = mip_below(&level, w, h);
        out.extend(texel_bytes(&next, texels));
        (level, w, h) = (next, nw, nh);
        mips += 1;
    }
    mips
}

/// `top` and the first `count` of its stored `levels` (whole flats, cut by
/// `materials::whole_levels`) appended to `out` as its texels upload.
fn stored_chain(top: &[u8], levels: &[Image], count: usize, texels: ImageTexels, out: &mut Vec<u8>) {
    out.extend(texel_bytes(top, texels));
    for level in levels.iter().take(count) {
        if let Image::Flat(flat) = level {
            out.extend(texel_bytes(&flat.rgba[..flat.width * flat.height * 4], texels));
        }
    }
}

/// A sampler's map as the GL preview's effect upload makes it
/// (`H4EffectGl::texture`): one flat image, or every image of the bitmap as
/// the layers of an array (`upload_array`: all of the first's size). Its
/// levels are the bitmap's stored ones (MIP-RULE: image 0's `mips`, each
/// layer's registered decode levels, as many as all layers have), and
/// `mip_below`'s chain (`generated_chain`) only for images no bitmap
/// stores. The GL side must take the same levels (the FX-4
/// lead line for `H4EffectGl::texture` / `upload_array`): its
/// `glGenerateMipmap` chain made the gate's smoke 1.5 steps darker.
struct EffectMap {
    layers: Vec<Arc<Image>>,
    texels: ImageTexels,
    mips: Option<Arc<[Image]>>,
    array: bool,
    /// The image the key names by address, held so the address stays its
    /// own (an array's layers are its frames, not this image).
    _keyed: Arc<Image>,
}

impl EffectMap {
    /// Whether the GL upload takes it: every layer a whole flat image of the
    /// first's size.
    fn uploads(&self) -> bool {
        let flats: Option<Vec<_>> = self.layers.iter().map(|image| if let Image::Flat(flat) = &**image { Some(flat) } else { None }).collect();
        let Some(flats) = flats else { return false };
        let Some(first) = flats.first() else { return false };
        first.width > 0 && first.height > 0 && flats.iter().all(|flat| flat.width == first.width && flat.height == first.height && flat.rgba.len() == first.width * first.height * 4)
    }
}

impl TextureSource for EffectMap {
    fn load(&self) -> Result<OwnedTexture, String> {
        let flats: Vec<_> = self.layers.iter().map(|image| if let Image::Flat(flat) = &**image { Some(flat) } else { None }).collect::<Option<_>>().ok_or("an effect map that is not flat")?;
        let first = flats.first().ok_or("an effect map with no image")?;
        let (width, height) = (first.width, first.height);
        if width == 0 || height == 0 || flats.iter().any(|flat| flat.width != width || flat.height != height || flat.rgba.len() != width * height * 4) {
            return Err("an effect map's images are not whole and of one size".to_owned());
        }
        let mut bytes = Vec::new();
        // MIP-RULE: each layer's stored levels (a lone layer's `mips`, else what
        // each decode registered, `materials::stored_levels`), as many as
        // every layer has whole: an array has one level count. A chain only
        // where a layer is an image no bitmap stores.
        let levels: Option<Vec<_>> = self
            .layers
            .iter()
            .enumerate()
            .map(|(at, image)| {
                // `mips` are `image`'s, which is a layer only alone.
                let given = if at == 0 && self.layers.len() == 1 { self.mips.as_deref() } else { None };
                crate::rasterizer::rasterizer_textures::upload_levels(image, given)
            })
            .collect();
        let mips = match levels {
            Some(levels) => {
                let count = levels.iter().map(|levels| levels.len()).min().unwrap_or(0);
                for (flat, levels) in flats.iter().zip(&levels) {
                    stored_chain(&flat.rgba, levels, count, self.texels, &mut bytes);
                }
                1 + count as u32
            }
            None => flats.iter().fold(1, |_, flat| generated_chain(&flat.rgba, width, height, self.texels, &mut bytes)),
        };
        let kind = if self.array { TextureKind::D2Array(flats.len() as u32) } else { TextureKind::D2 };
        Ok(OwnedTexture::Raw { format: texel_format(self.texels), kind, width: width as u32, height: height as u32, mips, order: SubresourceOrder::ChainMajor, bytes })
    }
}

/// What a sampler with no map reads (`SamplerFallbacks`): the white
/// placeholder for a 2D map, a white one-layer array, a black cube and
/// volume.
struct Fallback(InterfaceTextureKind);

impl TextureSource for Fallback {
    fn load(&self) -> Result<OwnedTexture, String> {
        let (kind, rgba) = match self.0 {
            InterfaceTextureKind::D2 => (TextureKind::D2, [255; 4]),
            InterfaceTextureKind::D2Array => (TextureKind::D2Array(1), [255; 4]),
            InterfaceTextureKind::Cube => (TextureKind::Cube, [0, 0, 0, 255]),
            InterfaceTextureKind::D3 => (TextureKind::D3(1), [0, 0, 0, 255]),
        };
        let bytes = rgba.repeat(kind.layers() as usize);
        Ok(OwnedTexture::Raw { format: wgpu::TextureFormat::Rgba8Unorm, kind, width: 1, height: 1, mips: 1, order: SubresourceOrder::ChainMajor, bytes })
    }
}

fn fallback(kind: InterfaceTextureKind) -> MaterialTexture {
    let sampler = SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Point, anisotropy: 1, border: None, lod: [None; 2] };
    MaterialTexture { key: TextureKey::new(&format!("<halo4 fx fallback {kind:?}>"), 0), sampler, source: Arc::new(Fallback(kind)) }
}

/// A map's sampler: the baked one as the GL preview applies it
/// (`sampler_state`); an array with none wraps (GL's default) trilinear.
fn map_sampler(texture: &Gen3Texture, array: bool) -> SamplerState {
    if array && texture.sampler.is_none() {
        return SamplerState { address: [wgpu::AddressMode::Repeat; 3], filter: Filter::Trilinear, anisotropy: 1, border: None, lod: [None; 2] };
    }
    sampler_state(texture)
}

/// The sampler states the material's maps share slots by: each map named
/// with the id of its (flat) sampler state.
pub fn sampler_groups(textures: &[Gen3Texture]) -> Vec<(String, u32)> {
    let mut states: Vec<SamplerState> = Vec::new();
    textures
        .iter()
        .map(|texture| {
            let state = map_sampler(texture, false);
            let id = states.iter().position(|known| *known == state).unwrap_or_else(|| {
                states.push(state);
                states.len() - 1
            });
            (texture.uniform.clone(), id as u32)
        })
        .collect()
}

/// The texture binding `name` of `kind` reads (`H4EffectGl::bind_textures`):
/// the frame's depth for the soft fade (the placeholder without one), the
/// material's map, or the fallback.
pub fn bound_texture(textures: &[Gen3Texture], name: &str, kind: InterfaceTextureKind, depth: Option<TargetRef>) -> MaterialTexture {
    if name.starts_with("psDepthSampler") {
        return match depth {
            Some(target) => MaterialTexture::frame(target, SamplerState::point_clamp()),
            None => fallback(InterfaceTextureKind::D2),
        };
    }
    let Some(texture) = textures.iter().find(|texture| texture.uniform == name) else {
        return fallback(kind);
    };
    let array = kind == InterfaceTextureKind::D2Array;
    if !array && kind != InterfaceTextureKind::D2 {
        return fallback(kind);
    }
    // The games bind the volume itself, with no look at its shape (Halo 4
    // Sapien 0x140C762B0, H2AMP 0x140C74930), and the sampler reads zero.
    if matches!(*texture.image, Image::Volume { .. }) {
        return constant_texture(kind, MISMATCH_RGBA);
    }
    // A lone map from a game bitmap goes up as its stored blocks
    // (H4-WARTHOG); an array's frames keep their decodes.
    if !array
        && let Some((key, source)) = crate::render_methods::render_method_submit::stored_blocks_texture(&texture.image, texture.texels, false)
    {
        return MaterialTexture { key, sampler: map_sampler(texture, array), source };
    }
    let layers = if array && !texture.frames.is_empty() { texture.frames.clone() } else { vec![Arc::clone(&texture.image)] };
    let made = EffectMap { layers, texels: texture.texels, mips: texture.mips.clone(), array, _keyed: Arc::clone(&texture.image) };
    if !made.uploads() {
        return fallback(kind);
    }
    let stored = if made.mips.is_some() { " stored" } else { "" };
    let key = TextureKey::new(&format!("<halo4 fx {} {:x}>\\{:?}{stored}", if array { "array" } else { "image" }, Arc::as_ptr(&texture.image) as usize, texture.texels), 0);
    MaterialTexture { key, sampler: map_sampler(texture, array), source: Arc::new(made) }
}

// ---------------------------------------------------------------- the block

/// `put` four bytes at `at`, where the block has room.
fn put(bytes: &mut [u8], at: usize, word: [u8; 4]) {
    if let Some(slot) = bytes.get_mut(at..at + 4) {
        slot.copy_from_slice(&word);
    }
}

/// `values` into a float member as `set_floats` sets one: as many lanes as
/// the member has; a member of another kind is left as it is.
pub fn write_floats(bytes: &mut [u8], member: &UniformMember, values: &[f32]) {
    let width = match member.ty {
        ValueType::Float => 1,
        ValueType::Vec2 => 2,
        ValueType::Vec3 => 3,
        ValueType::Vec4 => 4,
        _ => return,
    };
    for (lane, value) in values.iter().take(width).enumerate() {
        put(bytes, member.offset as usize + lane * 4, value.to_le_bytes());
    }
}

/// A particle model's constants (`H4ParticleModel`): its strip's length,
/// `vsMeshVariantList`'s rows and the compression.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConstants {
    pub vertex_count: u32,
    /// `m_meshVariantList_count_maxSize`, then each variant's `(start, end)`.
    pub variants: Vec<[f32; 4]>,
    pub position: [[f32; 4]; 2],
    pub texcoord: [f32; 4],
}

/// What `draw_h4_particles` reads of a particle's draw
/// (`H4ParticleRender`, `c_particle_definition::postprocess`).
#[derive(Debug, Clone, PartialEq)]
pub struct ParticleConstants {
    pub flags: [u32; 3],
    pub billboard: u32,
    pub curvature: f32,
    pub edge_fade: [f32; 2],
    pub sprite: [f32; 4],
    pub sprite_count: f32,
    pub sprites: Vec<[f32; 4]>,
    pub custom_verts: [[[f32; 2]; 4]; 5],
    pub tint_factor: f32,
    /// `psDepthFadeEnabled` (before the depth's presence),
    /// `psSphereWarpEnabled`, `psNewSchoolFrameIndex`.
    pub bools: [bool; 3],
    pub model: Option<ModelConstants>,
}

impl ParticleConstants {
    pub fn of(render: &H4ParticleRender) -> Self {
        Self {
            flags: render.flags,
            billboard: render.billboard,
            curvature: render.curvature,
            edge_fade: render.edge_fade,
            sprite: render.sprite,
            sprite_count: render.sprite_count,
            sprites: render.sprites.clone(),
            custom_verts: render.custom_verts,
            tint_factor: render.tint_factor,
            bools: render.pixel_bools(),
            model: render.model.as_ref().map(|model| ModelConstants {
                vertex_count: model.vertex_count,
                variants: model.variants.to_vec(),
                position: model.position,
                texcoord: model.texcoord,
            }),
        }
    }

    /// Each particle's strip: a billboard's four, or the model's longest
    /// variant.
    pub fn vertex_count(&self) -> u32 {
        self.model.as_ref().map_or(4, |model| model.vertex_count)
    }
}

/// `vsRenderState`'s members in `SetMaterialRenderState`'s order, by full
/// name (the GL preview's `each_render_state_member`), and a model's
/// `vsMeshVariantList`.
pub fn render_state_members(render: &ParticleConstants, draw: &H4EmitterDraw, far_fade: [f32; 2], time: f32, vertex_count: u32) -> Vec<(String, Vec<f32>)> {
    let [main, appearance, animation] = render.flags.map(|flags| flags as f32);
    let [near_range, near_cutoff] = draw.near;
    let [edge_range, edge_cutoff] = render.edge_fade;
    let mut members = vec![
        ("vsRenderState.flags_main_appearance_animation".to_owned(), vec![main, appearance, animation]),
        // Third person, at the unzoomed field of view.
        ("vsRenderState.firstPerson_fadeDepthMultiplier".to_owned(), vec![0.0, 1.0]),
        // `camera offset` is not in the kit's system layout.
        ("vsRenderState.curvature_cameraOffset".to_owned(), vec![render.curvature, 0.0]),
        ("vsRenderState.uvScrollRate".to_owned(), vec![0.0, 0.0]),
        // Render seconds, coming round at four hours.
        ("vsRenderState.gameTime".to_owned(), vec![time.rem_euclid(14_400.0)]),
        ("vsRenderState.billboardType".to_owned(), vec![render.billboard as f32]),
        ("vsRenderState.vertexCount".to_owned(), vec![vertex_count as f32]),
        ("vsRenderState.fade.nearRange_nearCutoff_edgeRange_edgeCutoff".to_owned(), vec![near_range.max(1e-4), near_cutoff, edge_range, edge_cutoff]),
        // The system's own (`far_fade`), as `SetMaterialRenderState` (X
        // 0x83AD5618) sets it from the postprocessed system.
        ("vsRenderState.fade.farRange_farCutoff".to_owned(), far_fade.to_vec()),
    ];
    for (register, value) in custom_vert_registers(&render.custom_verts).iter().enumerate() {
        members.push((format!("vsRenderState.customVerts[{}].customVertex{}", register / 2, register % 2), value.to_vec()));
    }
    if let Some(model) = &render.model
        && let [count_and_max, variants @ ..] = &model.variants[..]
    {
        members.push(("vsMeshVariantList.m_meshVariantList_count_maxSize".to_owned(), count_and_max[..2].to_vec()));
        for (at, variant) in variants.iter().enumerate() {
            members.push((format!("vsMeshVariantList.m_meshVariants[{at}].m_data"), variant.to_vec()));
        }
    }
    members
}

/// What one draw's block reads besides the particle: the view's matrices and
/// globals, the draw's functions and the material's bake.
struct DrawValues<'a> {
    values: &'a H4ObjectValues,
    functions: &'a Gen3Values,
    baked: &'a Gen3Values,
    mode: AlphaBlendMode,
    depth_fade: bool,
    /// The level's globals and the draw's view, in a level.
    level: Option<(&'a dyn H4LevelGlobals, &'a View)>,
}

impl DrawValues<'_> {
    /// An engine global: the level's answer in a level (asked with no
    /// instance: an effect is no level instance), else the preview's
    /// (`h4_frame_value`).
    fn engine(&self, name: &str) -> Option<Gen3Value> {
        match self.level {
            Some((level, view)) => level.global(name, view, None).or_else(|| h4_frame_value(name)),
            None => h4_frame_value(name),
        }
    }
}

/// `draw_h4_particles`' value for a uniform the particle itself sets, before
/// the shared ones, or `None` to fall through to them.
fn particle_value(name: &str, render: &ParticleConstants, draw: &H4EmitterDraw, depth: bool, lighting: &[[f32; 4]; 4]) -> Option<Gen3Value> {
    let floats = |value: [f32; 4]| Some(Gen3Value::Floats(value));
    let lit = |index: usize| floats(lighting[index]);
    let bools = render.bools;
    let model = render.model.as_ref();
    match name {
        "vs_sprite_offset_and_scale" => floats(render.sprite),
        "vs_mesh_position_compression_scale" => model.map(|model| Gen3Value::Floats(model.position[0])),
        "vs_mesh_position_compression_offset" => model.map(|model| Gen3Value::Floats(model.position[1])),
        "vs_mesh_uv_compression_scale_offset" => model.map(|model| Gen3Value::Floats(model.texcoord)),
        "vs_cameraVelocity" => floats([0.0; 4]),
        "vs_sprite_list_count_and_max" => floats([render.sprite_count, 0.0, 0.0, 0.0]),
        "vs_sprite_list_sprites" => {
            let mut sprites = vec![[0.0f32; 4]; 15];
            for (slot, sprite) in sprites.iter_mut().zip(&render.sprites) {
                *slot = *sprite;
            }
            Some(Gen3Value::FloatArray(sprites))
        }
        "vs_emitter_to_world_matrix" => {
            // `float3x4`: row r is (forward, left, up, position)'s r-th lanes.
            let [forward, left, up, position] = draw.to_world;
            Some(Gen3Value::FloatArray((0..3).map(|r| [forward[r], left[r], up[r], position[r]]).collect()))
        }
        "vsLightingBrightDirection" | "psLightingBrightDirection" => lit(0),
        "vsLightingBrightColor" | "psLightingBrightColor" => lit(1),
        "vsLightingDarkColor" | "psLightingDarkColor" => lit(2),
        "vsLightingAmbient" | "psLightingAmbient" => lit(3),
        "psDepthFadeEnabled" => Some(Gen3Value::Integer(i32::from(bools[0] && depth))),
        "psSphereWarpEnabled" => Some(Gen3Value::Integer(i32::from(bools[1]))),
        "psNewSchoolFrameIndex" => Some(Gen3Value::Integer(i32::from(bools[2]))),
        "psBlackOrWhitePointEnabled" => Some(Gen3Value::Integer(i32::from(draw.black_or_white))),
        "psTintFactor" => floats([render.tint_factor, 0.0, 0.0, 0.0]),
        _ => None,
    }
}

/// What every Halo 4 effect gives `name` (`h4::effects::gl::shared_value`),
/// the fade's decode constants rewired ([`fade_constants`]).
fn shared_value(name: &str, values: &DrawValues<'_>) -> Option<Gen3Value> {
    let floats = |value: [f32; 4]| Some(Gen3Value::Floats(value));
    let mode = values.mode;
    match name {
        "vs_hiddenFromCompilerNaN" => floats([f32::NAN, 0.0, 0.0, f32::NAN]),
        // No level: no atmosphere, no fog.
        "s_atmosphere_fog_enable" | "s_atmosphere_fog_light_enable" => Some(Gen3Value::Integer(0)),
        name if name.starts_with("s_atmosphere_constant_") => floats([0.0; 4]),
        "vs_material_blend_constant" => floats(blend_constant(mode)),
        "vs_bungie_exposure" => values.engine("ps_view_exposure"),
        "vs_bungie_additive_scale_and_exposure" => values.engine("ps_view_self_illum_exposure"),
        "vs_alpha_blend_mode" | "ps_alpha_blend_mode" => floats([f32::from(mode as u8), 0.0, 0.0, 0.0]),
        "ps_tiling_vpos_offset" => floats([0.0; 4]),
        "psDepthConstants" => floats(fade_constants(&values.values.view_projection, &values.values.camera_to_world)),
        other => values
            .values
            .globals
            .get(other)
            .cloned()
            .or_else(|| values.engine(other))
            .or_else(|| values.functions.get(other).cloned())
            .or_else(|| values.baked.get(other).cloned()),
    }
}

/// What every Halo 4 effect gives `name` in the object view (no level):
/// [`shared_value`]'s rule for the other state-strip effects
/// (`games::halo4::object_strips`), `values` the view's, `functions` the
/// material's per-draw values, `baked` its bake, `mode` its blend.
pub fn object_effect_value(name: &str, values: &H4ObjectValues, functions: &Gen3Values, baked: &Gen3Values, mode: AlphaBlendMode) -> Option<Gen3Value> {
    shared_value(name, &DrawValues { values, functions, baked, mode, depth_fade: true, level: None })
}

/// [`object_effect_value`] in a level: the level's engine globals (the
/// exposures first) for `view` before the preview's (RH-FX's level light
/// volumes and tracers, `games::halo4::level_strips`).
pub fn level_effect_value(
    name: &str,
    values: &H4ObjectValues,
    functions: &Gen3Values,
    baked: &Gen3Values,
    mode: AlphaBlendMode,
    level: (&dyn H4LevelGlobals, &View),
) -> Option<Gen3Value> {
    shared_value(name, &DrawValues { values, functions, baked, mode, depth_fade: true, level: Some(level) })
}

/// `block` as `draw_h4_particles` fills it for one emitter's draw.
fn block_bytes(block: &UniformBlock, render: &ParticleConstants, draw: &H4EmitterDraw, far_fade: [f32; 2], values: &DrawValues<'_>, lighting: &[[f32; 4]; 4]) -> Vec<u8> {
    let mut bytes = vec![0u8; block.size as usize];
    let vertex_count = render.vertex_count();
    let own: HashMap<String, Vec<f32>> = render_state_members(render, draw, far_fade, values.values.time, vertex_count).into_iter().collect();
    for member in &block.members {
        let name = member.name.as_str();
        if let Some(value) = own.get(name) {
            write_floats(&mut bytes, member, value);
            continue;
        }
        match name {
            // A model's vertex finds its particle as `index / vertexCount`.
            "particle_index_range" => {
                let stride = if render.model.is_some() { vertex_count } else { 0 };
                if member.ty == ValueType::UVec2 {
                    put(&mut bytes, member.offset as usize, 0u32.to_le_bytes());
                    put(&mut bytes, member.offset as usize + 4, stride.to_le_bytes());
                }
                continue;
            }
            "vs_view_view_projection_matrix" => {
                write_member(&mut bytes, member, &MemberValue::Matrix(values.values.view_projection));
                continue;
            }
            "vs_view_camera_to_world_matrix" | "ps_camera_to_world_matrix" => {
                write_member(&mut bytes, member, &MemberValue::Matrix(values.values.camera_to_world));
                continue;
            }
            "ps_worldspace_normal_axis" => {
                write_mat3(&mut bytes, member, &normal_axis(&values.values.camera_to_world));
                continue;
            }
            _ => {}
        }
        let value = particle_value(name, render, draw, values.depth_fade, lighting).or_else(|| particle_atmosphere(name, values)).or_else(|| shared_value(name, values));
        if let Some(value) = value {
            write_member(&mut bytes, member, &MemberValue::Value(value));
        }
    }
    bytes
}

static REST_EMITTER: H4EmitterDraw = H4EmitterDraw {
    to_world: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0; 3]],
    states: Vec::new(),
    near: [1e4, 0.0],
    black_or_white: false,
};

/// A block baked for a pass and owner leaves just these members to each
/// slot. The interface gives each member its own range in the block.
struct ObjectBlockPlan {
    near_fade: Vec<usize>,
    far_fade: Vec<usize>,
    particle: Vec<usize>,
}

impl ObjectBlockPlan {
    fn new(block: &UniformBlock) -> Self {
        let mut plan = Self { near_fade: Vec::new(), far_fade: Vec::new(), particle: Vec::new() };
        for (index, member) in block.members.iter().enumerate() {
            match member.name.as_str() {
                "vsRenderState.fade.nearRange_nearCutoff_edgeRange_edgeCutoff" => plan.near_fade.push(index),
                "vsRenderState.fade.farRange_farCutoff" => plan.far_fade.push(index),
                "vs_emitter_to_world_matrix" | "psBlackOrWhitePointEnabled"
                | "vsLightingBrightDirection" | "psLightingBrightDirection"
                | "vsLightingBrightColor" | "psLightingBrightColor"
                | "vsLightingDarkColor" | "psLightingDarkColor"
                | "vsLightingAmbient" | "psLightingAmbient" => plan.particle.push(index),
                _ => {}
            }
        }
        plan
    }

    fn patch(&self, bytes: &mut [u8], block: &UniformBlock, render: &ParticleConstants, emitter: &H4EmitterDraw, far_fade: [f32; 2], lighting: &[[f32; 4]; 4]) {
        let [near_range, near_cutoff] = emitter.near;
        let [edge_range, edge_cutoff] = render.edge_fade;
        for &index in &self.near_fade {
            write_floats(bytes, &block.members[index], &[near_range.max(1e-4), near_cutoff, edge_range, edge_cutoff]);
        }
        for &index in &self.far_fade {
            write_floats(bytes, &block.members[index], &far_fade);
        }
        for &index in &self.particle {
            let member = &block.members[index];
            // None of the slot-dependent particle values uses depth enable.
            if let Some(value) = particle_value(&member.name, render, emitter, false, lighting) {
                write_member(bytes, member, &MemberValue::Value(value));
            }
        }
    }
}

/// A particle's atmosphere in a level: `particle.fxh` fogs every particle in
/// its VS (`ComputeAtmosphericScattering`, the inscatter × the blend
/// constant's `y` × the exposure, the colour × the extinction) with what
/// `render_transparents` submitted (`submit_default_atmosphere(…, 0)`,
/// [`H4ViewAtmosphere`](crate::render::views::render_player_view_halo4::H4ViewAtmosphere)),
/// which the level's globals answer, and with the fog on the blend constant
/// `set_alpha_blend_mode` sets then (`blend_constant_in_view`: an additive
/// particle adds no inscatter); `None` outside a level or for any other name
/// (then [`shared_value`]'s: no fog).
fn particle_atmosphere(name: &str, values: &DrawValues<'_>) -> Option<Gen3Value> {
    let (level, view) = values.level?;
    if name == "vs_material_blend_constant" {
        let fogged = matches!(level.global("s_atmosphere_fog_enable", view, None), Some(Gen3Value::Integer(1)));
        return Some(Gen3Value::Floats(blend_constant_in_view(values.mode, fogged)));
    }
    if !name.starts_with("s_atmosphere_") {
        return None;
    }
    level.global(name, view, None)
}

/// The fog table the particle VS samples (`vs_atmosphere_fog_table`, s2):
/// the level's, in a level.
const PARTICLE_FOG_TABLE: &str = "vs_atmosphere_fog_table";

// ---------------------------------------------------------------- the feed

/// An emitter's draw carried from its set's space into the world by
/// `transform` (axes turned, position placed); the identity leaves it.
pub fn placed(mut draw: H4EmitterDraw, transform: &[f32; 12]) -> H4EmitterDraw {
    if *transform == IDENTITY_TRANSFORM {
        return draw;
    }
    let [forward, left, up, position] = draw.to_world;
    draw.to_world = [transform_vector(transform, forward), transform_vector(transform, left), transform_vector(transform, up), transform_point(transform, position)];
    draw
}

/// `draw`'s states as the storage buffer holds them, padded with zero
/// states (alpha 0: killed by the shader) to `capacity`; states past it are
/// dropped. The particles kept.
pub fn state_bytes(draw: Option<&H4EmitterDraw>, capacity: u32) -> (Vec<u8>, usize) {
    let capacity = capacity as usize;
    let states = draw.map_or(&[][..], |draw| &draw.states[..]);
    let kept = states.len().min(capacity);
    let mut bytes = Vec::with_capacity(capacity * STATE_WORDS * 4);
    for state in &states[..kept] {
        for word in state {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
    }
    bytes.resize(capacity * STATE_WORDS * 4, 0);
    (bytes, kept)
}

/// Every system's live emitters of `set` for `frame` (world space), each
/// placed in the world; systems drawn by the particle stage's quads have
/// none.
fn emitter_draws(set: &mut ParticleSet, frame: &ViewFrame) -> Vec<Vec<Arc<H4EmitterDraw>>> {
    if set.follows_camera {
        set.transform = translation(frame.eye);
    }
    let transform = set.transform;
    (0..set.len())
        .map(|index| {
            if !set.own_material(index) {
                return Vec::new();
            }
            set.live_emitters(index, frame).iter().map(|live| Arc::new(placed(H4EmitterDraw::packed(live), &transform))).collect()
        })
        .collect()
}

struct FeedState {
    view: Option<View>,
    /// The set's time the draws were built at: the live level clock runs
    /// the set (`SetFeed::advance_to`) without a new view, and a draw kept
    /// across that would move only when the camera does.
    time: f32,
    /// Per system, per live slot.
    draws: Vec<Vec<FeedSlot>>,
    /// Immutable padded states shared by empty slots, across view and time
    /// changes. `StorageData` uploads them once for the current device.
    zero_states: HashMap<u32, StorageData>,
    /// Particles past their slot's capacity at the last view.
    dropped: usize,
}

struct FeedSlot {
    draw: Arc<H4EmitterDraw>,
    /// Padded live states, built only when a pass binds them.
    storage: Option<StorageData>,
}

fn state_storage(draw: Option<&H4EmitterDraw>, capacity: u32) -> StorageData {
    StorageData::new(Arc::from(state_bytes(draw, capacity).0))
}

/// A set's Halo 4 emitters for the views it is drawn from: built once per
/// view for every system, kept while the view holds.
pub struct H4Feed {
    set: Arc<SetFeed>,
    /// Per system, per slot: how many particles its mesh draws.
    capacity: Vec<Vec<u32>>,
    state: Mutex<FeedState>,
}

impl H4Feed {
    fn new(set: Arc<SetFeed>, capacity: Vec<Vec<u32>>) -> Self {
        Self { set, capacity, state: Mutex::new(FeedState { view: None, time: f32::NAN, draws: Vec::new(), zero_states: HashMap::new(), dropped: 0 }) }
    }

    fn slot_capacity(&self, system: usize, slot: usize) -> u32 {
        self.capacity.get(system).and_then(|slots| slots.get(slot)).copied().unwrap_or(0)
    }

    fn refresh(&self, state: &mut FeedState, view: &View, caches_off: bool) {
        let time = self.set.with_set(|set| set.time());
        if state.view.as_ref() == Some(view) && state.time == time {
            return;
        }
        let frame = view_frame_of(view);
        let draws = self.set.with_set(|set| emitter_draws(set, &frame));
        let mut dropped = 0;
        state.draws = draws
            .into_iter()
            .enumerate()
            .map(|(system, slots)| {
                slots
                    .into_iter()
                    .enumerate()
                    .map(|(slot, draw)| {
                        let capacity = self.slot_capacity(system, slot);
                        dropped += draw.states.len().saturating_sub(capacity as usize);
                        let storage = caches_off.then(|| state_storage(Some(&draw), capacity));
                        FeedSlot { draw, storage }
                    })
                    .collect()
            })
            .collect();
        state.dropped = dropped;
        state.view = Some(*view);
        state.time = time;
    }

    /// The emitter at this slot, if present. A uniform block needs only its
    /// draw, even when the pass has a state buffer.
    fn emitter(&self, system: usize, slot: usize, view: &View) -> Option<Arc<H4EmitterDraw>> {
        let caches_off = crate::render::render::frame_caches_off("campaign_h4_slots");
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        self.refresh(&mut state, view, caches_off);
        if caches_off {
            // The profiling control also restores the former uniform lookup's
            // unused storage construction.
            let _ = self.slot_storage(&mut state, system, slot, caches_off);
        }
        state.draws.get(system).and_then(|slots| slots.get(slot)).map(|slot| Arc::clone(&slot.draw))
    }

    fn storage(&self, system: usize, slot: usize, view: &View, caches_off: bool) -> StorageData {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        self.refresh(&mut state, view, caches_off);
        self.slot_storage(&mut state, system, slot, caches_off)
    }

    fn slot_storage(&self, state: &mut FeedState, system: usize, slot: usize, caches_off: bool) -> StorageData {
        let capacity = self.slot_capacity(system, slot);
        if let Some(slot) = state.draws.get_mut(system).and_then(|slots| slots.get_mut(slot))
            && (caches_off || (capacity != 0 && !slot.draw.states.is_empty()))
        {
            return slot.storage.get_or_insert_with(|| state_storage(Some(&slot.draw), capacity)).clone();
        }
        if caches_off {
            return state_storage(None, capacity);
        }
        state.zero_states.entry(capacity).or_insert_with(|| state_storage(None, capacity)).clone()
    }

    /// Forget the draws kept for the last view, so the next ask builds them
    /// again from the set (after the set is run to a later time: the object
    /// view's bake, SW-H4b).
    pub fn invalidate(&self) {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).view = None;
    }

    /// Particles past their slots' capacity at the last view drawn.
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
    pub fn dropped(&self) -> usize {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).dropped
    }
}

// ---------------------------------------------------------------- the material

/// What every slot of one particle tag's systems shares: the render (the GL
/// preview's resolve of the particle), the pass and its textures.
pub struct SharedPass {
    render: Arc<dyn blam_sim::effects::particles::ParticleMaterial>,
    constants: ParticleConstants,
    pass: ParticlePass,
    state: PassState,
    textures: Vec<MaterialTexture>,
    /// A particle model's strip as `mesh_vertices`.
    mesh: Option<StorageData>,
    depth_fade: bool,
    /// The pass's vertex and fragment ids, hashed once (FRAME-PERF: each
    /// `pass` call hashed both GLSL sources, every draw every frame).
    ids: (ShaderId, ShaderId),
    object_block: Option<ObjectBlockPlan>,
}

impl SharedPass {
    fn render(&self) -> Option<&H4ParticleRender> {
        self.render.as_any().downcast_ref::<H4ParticleRender>()
    }

    fn draw_block_values(&self, values: &H4ObjectValues, drawn: &DrawnObject<'_>, emitter: &H4EmitterDraw, far_fade: [f32; 2], lighting: &[[f32; 4]; 4], level: Option<(&dyn H4LevelGlobals, &View)>) -> Vec<u8> {
        let (Some(block), Some(render)) = (self.pass.interface.block.as_ref(), self.render()) else { return Vec::new() };
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let functions = render.material.submit.draw_values(H4Draw::Lit, drawn, identity);
        let values = DrawValues { values, functions: &functions, baked: &render.material.values, mode: render.material.blend_mode, depth_fade: self.depth_fade, level };
        block_bytes(block, &self.constants, emitter, far_fade, &values, lighting)
    }
}

type ObjectBlocks = Arc<Mutex<Option<Vec<Vec<u8>>>>>;

/// One emitter slot of one Halo 4 particle system (module doc).
pub struct H4ParticleMaterial {
    pub shared: Arc<SharedPass>,
    pub feed: Arc<H4Feed>,
    pub system: usize,
    pub slot: usize,
    /// The system's owner (`ParticleSystem::object`), whose functions its
    /// material reads.
    pub object: u8,
    pub sort_layer: SortLayer,
    pub sort_offset: f32,
    /// The system's far fade (`ParticleSystem::far_fade`).
    pub far_fade: [f32; 2],
    /// The object view's values; `None` in a level, which reads the draw's
    /// view.
    pub values: Mutex<Option<Arc<H4ObjectValues>>>,
    /// The shared frame's template and the index for this pass and owner.
    object_block: Option<(ObjectBlocks, usize)>,
    /// The level's globals ([`Self::set_level`]); `None` outside a level.
    pub level: Mutex<Option<Arc<dyn H4LevelGlobals>>>,
    /// `effect_lightprobe_setup_lighting_constants`' four vectors for its
    /// set ([`H4ParticleParts::set_lighting`]); [`DEFAULT_LIGHTING`] until set.
    pub lighting: Mutex<[[f32; 4]; 4]>,
}

impl H4ParticleMaterial {
    /// Diagnostic copy with the same slot and shader data at another sort offset.
    #[cfg(any(test, feature = "test-support"))]
    pub fn with_sort_offset(&self, sort_offset: f32) -> Self {
        Self {
            shared: Arc::clone(&self.shared),
            feed: Arc::clone(&self.feed),
            system: self.system,
            slot: self.slot,
            object: self.object,
            sort_layer: self.sort_layer,
            sort_offset,
            far_fade: self.far_fade,
            values: Mutex::new(self.values.lock().unwrap_or_else(PoisonError::into_inner).clone()),
            object_block: self.object_block.clone(),
            level: Mutex::new(self.level.lock().unwrap_or_else(PoisonError::into_inner).clone()),
            lighting: Mutex::new(*self.lighting.lock().unwrap_or_else(PoisonError::into_inner)),
        }
    }

    /// The object view's values for this frame: every draw takes them.
    pub fn set_object(&self, values: H4ObjectValues) {
        *self.values.lock().unwrap_or_else(PoisonError::into_inner) = Some(Arc::new(values));
    }

    /// The level whose globals (exposure first) every draw reads before the
    /// preview's.
    pub fn set_level(&self, globals: Arc<dyn H4LevelGlobals>) {
        *self.level.lock().unwrap_or_else(PoisonError::into_inner) = Some(globals);
    }

    /// The owner whose functions the material reads.
    pub fn object(&self) -> u8 {
        self.object
    }

    /// Every uniform its pass reads, by name.
    pub fn uniform_names(&self) -> Vec<&str> {
        self.shared.pass.interface.block.as_ref().map(|block| block.members.iter().map(|member| member.name.as_str()).collect()).unwrap_or_default()
    }

    fn object_template(&self) -> Option<Vec<u8>> {
        let (templates, index) = self.object_block.as_ref()?;
        let templates = templates.lock().unwrap_or_else(PoisonError::into_inner);
        templates.as_ref().map(|blocks| blocks[*index].clone())
    }

    /// What a draw reads: the object view's values if set, else the draw's
    /// view (`H4Material::draw_values`'s level form, without a level's
    /// globals: the preview's).
    fn draw_values(&self, draw: &DrawContext<'_>) -> Arc<H4ObjectValues> {
        if let Some(values) = self.values.lock().unwrap_or_else(PoisonError::into_inner).clone() {
            return values;
        }
        let view = draw.view;
        let vp = view.view_projection();
        let row = |r: usize| [view.view[0][r], view.view[1][r], view.view[2][r]];
        let (_, camera_to_world) = camera_matrices(view.forward, row(1), view.position);
        Arc::new(H4ObjectValues {
            view_projection: std::array::from_fn(|i| vp[i / 4][i % 4]),
            camera_to_world,
            time: draw.scene.constants.view.time,
            owner: self.object,
            ..H4ObjectValues::default()
        })
    }
}

impl MaterialPasses for H4ParticleMaterial {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == PARTICLE_ENTRY).then(|| PassRef {
            vertex: self.shared.ids.0,
            fragment: Some(self.shared.ids.1),
            layout: placeholder_layout().id(),
            interface: Some(Arc::clone(&self.shared.pass.interface)),
            state: self.shared.state.clone(),
        })
    }

    /// Never: each draw's block holds its own emitter.
    fn merges_instances(&self, entry: EntryName) -> bool {
        let _ = entry;
        false
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if entry != PARTICLE_ENTRY {
            return Vec::new();
        }
        let mut textures = self.shared.textures.clone();
        // In a level, the fog table its VS samples (`particle_atmosphere`).
        if let Some(level) = self.level.lock().unwrap_or_else(PoisonError::into_inner).clone() {
            let mut bindings: Vec<_> = self.shared.pass.interface.textures.iter().collect();
            bindings.sort_by_key(|binding| binding.binding);
            for (slot, binding) in textures.iter_mut().zip(bindings) {
                if binding.name.strip_suffix("_texture").unwrap_or(&binding.name) == PARTICLE_FOG_TABLE
                    && let Some(table) = level.texture(PARTICLE_FOG_TABLE, None)
                {
                    *slot = table;
                }
            }
        }
        textures
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let Some(block) = self.shared.pass.interface.block.as_ref() else { return Vec::new() };
        if entry != PARTICLE_ENTRY {
            return Vec::new();
        }
        let emitter = self.feed.emitter(self.system, self.slot, draw.view);
        let emitter = emitter.as_deref().unwrap_or(&REST_EMITTER);
        let level = self.level.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let lighting = *self.lighting.lock().unwrap_or_else(PoisonError::into_inner);
        if level.is_none()
            && let Some(plan) = &self.shared.object_block
            && let Some(mut bytes) = self.object_template()
        {
            plan.patch(&mut bytes, block, &self.shared.constants, emitter, self.far_fade, &lighting);
            return bytes;
        }
        let values = self.draw_values(draw);
        let drawn = DrawnObject { values: values.functions.as_ref(), time: values.time, owner: values.owner };
        self.shared.draw_block_values(&values, &drawn, emitter, self.far_fade, &lighting, level.as_deref().map(|globals| (globals, draw.view)))
    }

    /// The pass's storage buffers in its interface's order: the states, the
    /// model's strip; an empty buffer for anything else.
    fn draw_storage(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<StorageData> {
        if entry != PARTICLE_ENTRY {
            return Vec::new();
        }
        let caches_off = crate::render::render::frame_caches_off("campaign_h4_slots");
        let mut states = caches_off.then(|| self.feed.storage(self.system, self.slot, draw.view, caches_off));
        let mut buffers: Vec<_> = self.shared.pass.interface.buffers.iter().collect();
        buffers.sort_by_key(|buffer| buffer.binding);
        buffers
            .iter()
            .map(|buffer| match buffer.name.as_str() {
                STATE_BUFFER => states.get_or_insert_with(|| self.feed.storage(self.system, self.slot, draw.view, caches_off)).clone(),
                MESH_BUFFER => self.shared.mesh.clone().unwrap_or_else(|| StorageData::new(Arc::from(Vec::new()))),
                _ => StorageData::new(Arc::from(Vec::new())),
            })
            .collect()
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.shared.pass.vertex, &self.shared.pass.fragment].into_iter().find(|stage| stage.id() == id).cloned()
    }

    fn sort_layer(&self) -> SortLayer {
        self.sort_layer
    }

    fn sort_offset(&self) -> f32 {
        self.sort_offset
    }
}

/// `interface`'s textures in binding order, each with its own sampler (the
/// executor binds a slot with its first member's state).
pub fn pass_textures(interface: &WgpuInterface, textures: &[Gen3Texture], depth: Option<TargetRef>) -> Vec<MaterialTexture> {
    let mut bindings: Vec<_> = interface.textures.iter().collect();
    bindings.sort_by_key(|binding| binding.binding);
    bindings.iter().map(|binding| bound_texture(textures, &binding.name, binding.kind, depth)).collect()
}

/// `gen3_sort_layer`'s layer as the renderer's.
fn sort_layer_of(layer: GlobalSortLayer) -> SortLayer {
    match layer {
        GlobalSortLayer::PrePass => SortLayer::PRE,
        GlobalSortLayer::PostPass => SortLayer::POST,
        _ => SortLayer::NORMAL,
    }
}

/// Six views of `origin`, each from six units off along one axis, looking
/// at it (the particle layer's probes).
fn probe_frames(origin: [f32; 3]) -> Vec<ViewFrame> {
    let axes = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
    axes.iter()
        .map(|&forward: &[f32; 3]| {
            let lift = if forward[2].abs() > 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
            let right = unit_or_unchanged(cross(forward, lift));
            let up = cross(right, forward);
            ViewFrame { eye: std::array::from_fn(|k| origin[k] - forward[k] * 6.0), forward, right, up }
        })
        .collect()
}

/// A slot's placeholder mesh: `capacity` particles of `vertex_count`
/// vertices (one unread float each), as one transparent part.
fn slot_mesh(capacity: u32, vertex_count: u32, model: bool, material: MaterialId, sort: [f32; 3], bounds: Aabb) -> MeshDesc {
    let indices = if model { model_indices(capacity, vertex_count) } else { billboard_indices(capacity) };
    MeshDesc {
        layout: placeholder_layout(),
        vertices: Arc::from(vec![0u8; (capacity * vertex_count) as usize * 4]),
        parts: vec![MeshPart { index_start: 0, index_count: indices.len() as u32, material, kind: PartKind::Transparent, sort: Some(SortPoint { position: sort, farther: 0.0, plane: None }) }],
        indices: Arc::from(indices),
        streams: Vec::new(),
        bounds,
    }
}

/// Where a slot's particles can reach: their places grown by their largest
/// size times the largest aspect and the model's extent [inferred bound:
/// the quad is `size · aspect` across, a model `size` times its extent], or
/// `rest` with none.
fn reach_of(draws: &[Arc<H4EmitterDraw>], model_extent: f32, rest: [f32; 3]) -> Aabb {
    let mut points: Vec<[f32; 3]> = Vec::new();
    let mut grow = 0.0f32;
    for draw in draws {
        let [forward, left, up, position] = draw.to_world;
        for state in &draw.states {
            let local = [f32::from_bits(state[0]), f32::from_bits(state[1]), f32::from_bits(state[2])];
            points.push(std::array::from_fn(|k| position[k] + forward[k] * local[0] + left[k] * local[1] + up[k] * local[2]));
            let size = f32::from_bits(state[3]).abs();
            let aspect = blam_tags::math::floating_point_tools::half_to_f32((state[5] >> 16) as u16).abs().max(1.0);
            grow = grow.max(size * aspect * model_extent.max(2.0));
        }
    }
    if points.is_empty() {
        return Aabb { min: rest, max: rest };
    }
    let boxed = Aabb::from_points(points);
    Aabb { min: boxed.min.map(|v| v - grow), max: boxed.max.map(|v| v + grow) }
}

/// What [`H4ParticleParts`] attached.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H4Counts {
    /// Systems drawing through a material of their own.
    pub systems: usize,
    /// Emitter slots drawn (each an instance).
    pub slots: usize,
    /// Live particles when attached.
    pub particles: usize,
}

/// The Halo 4 particles of a particle layer's sets, in a scene (module doc).
pub struct H4ParticleParts {
    pub feeds: Vec<Arc<H4Feed>>,
    materials: Vec<Arc<H4ParticleMaterial>>,
    object_blocks: ObjectBlocks,
    /// Each distinct (pass, owner) and the union of their uniform names.
    object_passes: Vec<(Arc<SharedPass>, u8)>,
    object_uniforms: BTreeSet<String>,
    /// Per material, its set (the layer's order).
    material_sets: Vec<usize>,
    instances: Vec<u32>,
    /// Per set of the layer (its order), the scene instances of its slots.
    set_instances: Vec<Vec<u32>>,
    pub notes: Vec<String>,
    pub counts: H4Counts,
}

impl H4ParticleParts {
    /// The systems of `layer`'s sets that draw through a material of their
    /// own, into `scene`: each emitter slot its own instance (tagged
    /// `PARTICLES`, drawn by `particle_stage`), its pass translated through
    /// `shaders` for `convention`, its soft fade reading `depth`; sized from
    /// `view` and six probe views of each set.
    pub fn attach(layer: &EffectsLayer, scene: &mut Scene, shaders: &mut H4Shaders, view: &View, depth: Option<TargetRef>, convention: DepthConvention) -> Self {
        Self::attach_parts(layer, scene, shaders, view, depth, convention, false)
    }

    pub(crate) fn attach_object(layer: &EffectsLayer, scene: &mut Scene, shaders: &mut H4Shaders, view: &View, depth: Option<TargetRef>, convention: DepthConvention) -> Self {
        Self::attach_parts(layer, scene, shaders, view, depth, convention, true)
    }

    fn attach_parts(layer: &EffectsLayer, scene: &mut Scene, shaders: &mut H4Shaders, view: &View, depth: Option<TargetRef>, convention: DepthConvention, object: bool) -> Self {
        let mut parts = Self {
            feeds: Vec::new(), materials: Vec::new(), material_sets: Vec::new(), instances: Vec::new(), set_instances: Vec::new(), notes: Vec::new(),
            counts: H4Counts::default(), object_blocks: Arc::default(), object_passes: Vec::new(), object_uniforms: BTreeSet::new(),
        };
        let mut passes: HashMap<usize, Result<Arc<SharedPass>, String>> = HashMap::new();
        let mut object_passes = HashMap::new();
        let frame = view_frame_of(view);
        for set_feed in &layer.feeds {
            // Each own-material system's slots and the most particles each
            // slot shows from the view or a probe.
            let (systems, looks, most, load_draws, places, origin) = set_feed.with_set(|set| {
                let load = emitter_draws(set, &frame);
                // Where the load's view leaves a set that follows the camera.
                let (origin, transform) = (set.origin(), set.transform);
                let places: Vec<([f32; 3], f32)> = (0..set.len()).map(|index| set.sort_place(index)).collect();
                let mut most: Vec<Vec<usize>> = load.iter().map(|slots| slots.iter().map(|draw| draw.states.len()).collect()).collect();
                for probe in probe_frames(origin) {
                    for (system, slots) in emitter_draws(set, &probe).into_iter().enumerate() {
                        let counts = &mut most[system];
                        if counts.len() < slots.len() {
                            counts.resize(slots.len(), 0);
                        }
                        for (slot, draw) in slots.iter().enumerate() {
                            counts[slot] = counts[slot].max(draw.states.len());
                        }
                    }
                }
                // A system that has not run when the layer is built (an
                // event's effect before its play, a permutation not shown)
                // shows nothing from any view: room for what each of its
                // emitters can hold (`ParticleField::emitter_bound`), as the
                // gen3 quads take `corner_bound`, or a play draws nothing.
                for (index, counts) in most.iter_mut().enumerate() {
                    let Some(system) = set.systems().get(index).filter(|_| set.own_material(index)) else { continue };
                    let (emitters, bound) = blam_sim::effects::particles::ParticleField::emitter_bound(system);
                    if counts.len() < emitters {
                        counts.resize(emitters, 0);
                    }
                    for count in counts.iter_mut() {
                        *count = (*count).max(bound);
                    }
                }
                set.transform = transform;
                (set.systems().to_vec(), set.looks(), most, load, places, origin)
            });
            let capacity: Vec<Vec<u32>> = most.iter().map(|slots| slots.iter().map(|&count| if count == 0 { 0 } else { (count * 2) as u32 }).collect()).collect();
            let feed = Arc::new(H4Feed::new(Arc::clone(set_feed), capacity.clone()));
            let owner = set_feed.with_set(|set| set.object);
            let mut own_instances = Vec::new();
            for (index, system) in systems.iter().enumerate() {
                let Some(material) = system.look.material.as_ref() else { continue };
                parts.counts.systems += 1;
                let Some(render) = material.as_any().downcast_ref::<H4ParticleRender>() else {
                    parts.notes.push("a particle's own material is not Halo 4's".to_owned());
                    continue;
                };
                let key = Arc::as_ptr(material) as *const () as usize;
                let shared = passes
                    .entry(key)
                    .or_insert_with(|| {
                        let groups = sampler_groups(&render.material.textures);
                        let states: Vec<(&str, u32)> = groups.iter().map(|(name, id)| (name.as_str(), *id)).collect();
                        translate_particle_pass(shaders, &render.material.shader, render.model.is_some(), &states, convention).map(|pass| {
                            let textures = pass_textures(&pass.interface, &render.material.textures, depth);
                            let mesh = render.model.as_ref().map(|model| {
                                let words: Vec<u8> = model.vertices.iter().flatten().flat_map(|word| word.to_le_bytes()).collect();
                                StorageData::new(Arc::from(words))
                            });
                            let object_block = if object {
                                pass.interface.block.as_ref().map(ObjectBlockPlan::new)
                            } else {
                                None
                            };
                            Arc::new(SharedPass { render: Arc::clone(material), constants: ParticleConstants::of(render), state: particle_state(render.material.blend_mode), ids: (pass.vertex.id(), pass.fragment.id()), pass, textures, mesh, depth_fade: depth.is_some(), object_block })
                        })
                    })
                    .clone();
                let shared = match shared {
                    Ok(shared) => shared,
                    Err(why) => {
                        if !parts.notes.contains(&why) {
                            parts.notes.push(why);
                        }
                        continue;
                    }
                };
                let vertex_count = shared.constants.vertex_count();
                let model_extent = render.model.as_ref().map_or(1.0, |model| model.position[0][..3].iter().fold(0.0f32, |most, &side| most.max(side.abs())));
                let (place, offset) = places.get(index).copied().unwrap_or((origin, 0.0));
                let sort_layer = sort_layer_of(looks.get(index).map_or(GlobalSortLayer::Normal, |look| look.sort_layer));
                let load = load_draws.get(index).cloned().unwrap_or_default();
                for (slot, &capacity) in capacity.get(index).into_iter().flatten().enumerate() {
                    if capacity == 0 {
                        continue;
                    }
                    let object_block = shared.object_block.as_ref().map(|_| {
                        let index = *object_passes.entry((key, system.object)).or_insert_with(|| {
                            let index = parts.object_passes.len();
                            parts.object_passes.push((Arc::clone(&shared), system.object));
                            if let Some(block) = &shared.pass.interface.block {
                                parts.object_uniforms.extend(block.members.iter().map(|member| member.name.clone()));
                            }
                            index
                        });
                        (Arc::clone(&parts.object_blocks), index)
                    });
                    let material = Arc::new(H4ParticleMaterial {
                        shared: Arc::clone(&shared),
                        feed: Arc::clone(&feed),
                        system: index,
                        slot,
                        object: system.object,
                        sort_layer,
                        sort_offset: offset,
                        far_fade: system.far_fade,
                        values: Mutex::new(None),
                        object_block,
                        level: Mutex::new(None),
                        lighting: Mutex::new(DEFAULT_LIGHTING),
                    });
                    scene.materials.push(MaterialEntry { passes: material.clone() });
                    let id = MaterialId(scene.materials.len() as u32 - 1);
                    let bounds = reach_of(load.get(slot).map(std::slice::from_ref).unwrap_or_default(), model_extent, place);
                    let instance = add_effect_part(scene, slot_mesh(capacity, vertex_count, render.model.is_some(), id, place, bounds), None, owner);
                    parts.instances.push(instance);
                    own_instances.push(instance);
                    parts.materials.push(material);
                    parts.material_sets.push(parts.set_instances.len());
                    parts.counts.slots += 1;
                    parts.counts.particles += load.get(slot).map_or(0, |draw| draw.states.len());
                }
            }
            parts.feeds.push(feed);
            parts.set_instances.push(own_instances);
        }
        parts
    }

    pub(crate) fn object_uniform_names(&self) -> impl Iterator<Item = &str> {
        self.object_uniforms.iter().map(String::as_str)
    }

    /// Bake the common bytes once per pass and owner, then publish the whole
    /// frame so subsequent draws take the same matrices, globals and clock.
    pub(crate) fn bake_object_blocks<'a>(&self, values: &H4ObjectValues, functions: impl Fn(u8) -> Option<&'a FunctionValues>) {
        let blocks = self.object_passes.iter().map(|(pass, owner)| {
            let drawn = DrawnObject { values: functions(*owner), time: values.time, owner: *owner };
            pass.draw_block_values(values, &drawn, &REST_EMITTER, [0.0; 2], &DEFAULT_LIGHTING, None)
        }).collect();
        *self.object_blocks.lock().unwrap_or_else(PoisonError::into_inner) = Some(blocks);
    }

    pub(crate) fn clear_object_blocks(&self) {
        *self.object_blocks.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }

    /// Set `set`'s scene instances (the layer's set order).
    pub fn instances_of(&self, set: usize) -> &[u32] {
        self.set_instances.get(set).map(Vec::as_slice).unwrap_or_default()
    }

    /// Set `set`'s draws (the layer's set order) read `lighting`, the four
    /// lighting vectors `effect_lightprobe_setup_lighting_constants` gives
    /// its effect's lightprobe, in place of [`DEFAULT_LIGHTING`].
    pub fn set_lighting(&self, set: usize, lighting: [[f32; 4]; 4]) {
        for (material, _) in self.materials.iter().zip(&self.material_sets).filter(|(_, at)| **at == set) {
            *material.lighting.lock().unwrap_or_else(PoisonError::into_inner) = lighting;
        }
    }

    /// Every slot's draws read `globals` (a level's) before the preview's.
    pub fn set_level(&self, globals: &Arc<dyn H4LevelGlobals>) {
        for material in &self.materials {
            material.set_level(Arc::clone(globals));
        }
    }

    /// The parts' instances, whole (fade 1), for a frame's visible set.
    pub fn instances(&self) -> Vec<(u32, f32)> {
        self.instances.iter().map(|&instance| (instance, 1.0)).collect()
    }

    pub fn materials(&self) -> &[Arc<H4ParticleMaterial>] {
        &self.materials
    }

    pub fn register(&self, cache: &mut ShaderCache) {
        for material in &self.materials {
            cache.register(material.shared.pass.vertex.clone());
            cache.register(material.shared.pass.fragment.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_tags::math::RealPoint3d;

    /// With the Halo 4 kit: z11_valhalla's waterfall (`main_falls` at its
    /// `structure_meta` marker) drawn from one unmoving view follows the
    /// level clock. Run the set on (`SetFeed::advance_to`, as
    /// `debug_frame::advance_level` does each live frame) and the same view
    /// gets newly built states (the reported waterfall moved only with the
    /// camera: the draws were kept per view). The control: asked again
    /// without running, the view keeps the very same draw.
    #[test]
    fn a_still_view_follows_the_level_clock() {
        use blam_sim::game::game_time::STILL_TIME;
        use crate::gpu_particle::particle_block_halo4::level::FlagEffectReader;
        use blam_sim::scenario::scenario_level_assembly_halo4::Halo4AttachedAtFlag;
        use blam_tags::math::matrix_math::quaternion_to_euler_angles;
        use blam_tags_definitions::runtime::TagReference;
        use blam_tags::math::RealQuaternion;
        use blam_tags::game::GameId;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo4).unwrap_or_default();
        let file = tags.join("levels/firefight/ff92_valhalla/fx/waterfall/main_falls.effect");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H4EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let source = blam_tags::tag_file_backends::TagSource::LooseFolder { root: tags, game: Some(GameId::Halo4), definitions_root: definitions.clone() };
        let facing = quaternion_to_euler_angles(RealQuaternion { i: -0.61626303, j: 0.35773712, k: 0.6910157, w: 0.12141341 });
        let flag = Halo4AttachedAtFlag {
            bsp: 0,
            position: [170.44547, 114.713806, 23.97546],
            facing: [facing.yaw, facing.pitch, facing.roll],
            tag: TagReference { group: Some(u32::from_be_bytes(*b"effe")), path: "levels\\firefight\\ff92_valhalla\\fx\\waterfall\\main_falls".to_owned() },
        };
        let set = FlagEffectReader::new(&crate::host::test_host(), &source, &definitions, GameId::Halo4).set(&flag, 0).expect("main_falls reads");
        let system = (0..set.len()).find(|&k| set.own_material(k)).expect("an own-material system");
        let systems = set.len();
        let set_feed = Arc::new(SetFeed::new(set));
        let feed = H4Feed::new(Arc::clone(&set_feed), vec![vec![1 << 16; 8]; systems]);
        let eye = [165.93, 103.55, 15.37];
        let camera = FlyingCamera { position: RealPoint3d { x: eye[0], y: eye[1], z: eye[2] }, yaw: 1.19, pitch: 0.05, fov_y: 1.2, speed: 1.0 };
        let view = camera.view([640, 360]);
        let first = feed.emitter(system, 0, &view).expect("a live emitter at the still");
        assert!(!first.states.is_empty(), "particles in flight");
        let again = feed.emitter(system, 0, &view).expect("still live");
        assert!(Arc::ptr_eq(&first, &again), "the control: an unmoved clock keeps the view's draw");
        set_feed.advance_to(STILL_TIME + 0.5, eye);
        let later = feed.emitter(system, 0, &view).expect("still live half a second on");
        assert!(!Arc::ptr_eq(&first, &later), "the same view kept the draw across the clock");
        assert_ne!(first.states, later.states, "the particles moved with the clock");
    }

    /// A volume reads zero where an effect samples a flat map or an array,
    /// not its first slice. The control: a flat map reads its own texels.
    #[test]
    fn a_volume_on_an_effects_flat_map_reads_zero() {
        use blam_sim::bitmaps::bitmap_texels::{Texels, TextureImage};
        let read = |image: Image, kind| {
            let textures = [Gen3Texture::plain("basemap", Arc::new(image))];
            match bound_texture(&textures, "basemap", kind, None).source.load().expect("the map loads") {
                OwnedTexture::Raw { kind, bytes, .. } | OwnedTexture::Bitmap { kind, bytes, .. } => (kind, bytes),
            }
        };
        for (kind, made) in [(InterfaceTextureKind::D2, TextureKind::D2), (InterfaceTextureKind::D2Array, TextureKind::D2Array(1))] {
            assert_eq!(read(Image::volume_of(1, 1, 2, vec![9; 8]), kind), (made, vec![0; 4]));
            let flat = TextureImage { rgba: Arc::new(Texels::from(vec![9; 4])), width: 1, height: 1, repeat_x: true, repeat_y: true, scale: [1.0, 1.0] };
            assert_eq!(read(Image::Flat(flat), kind), (made, vec![9; 4]));
        }
    }

    /// Every index of a billboard list finds its own particle, and the
    /// strip's corners in the strip's order (0, 1, 3, 2 after the corner
    /// swap); the control: a list built three to a particle mixes particles.
    #[test]
    fn billboard_lists_find_their_particle_and_corners() {
        let indices = billboard_indices(5);
        assert_eq!(indices.len(), 30);
        for (at, &index) in indices.iter().enumerate() {
            let (particle, _) = shader_particle(index, 4, true);
            assert_eq!(particle, (at / 6) as i32, "index {index} at {at}");
        }
        let corners: Vec<i32> = indices[..6].iter().map(|&index| shader_particle(index, 4, true).1).collect();
        assert_eq!(corners, [0, 1, 3, 3, 1, 2], "the strip's triangles (0,1,2), (2,1,3) through the swap");
        let mixed: Vec<u32> = (0..15u32).collect();
        assert!(mixed.chunks(6).any(|chunk| chunk.iter().map(|&i| shader_particle(i, 4, true).0).collect::<std::collections::HashSet<_>>().len() > 1));
    }

    /// A model's list finds each particle's own strip vertices; the control:
    /// read with another vertex count, some index lands on a neighbour.
    #[test]
    fn model_lists_find_their_particle_and_vertex() {
        let indices = model_indices(3, 5);
        assert_eq!(indices.len(), 3 * 3 * 3);
        for (at, &index) in indices.iter().enumerate() {
            let (particle, vertex) = shader_particle(index, 5, false);
            assert_eq!(particle, (at / 9) as i32);
            assert!((0..5).contains(&vertex));
        }
        assert_eq!(&indices[..6], &[0, 1, 2, 1, 2, 3]);
        assert!(indices.iter().enumerate().any(|(at, &index)| shader_particle(index, 6, false).0 != (at / 9) as i32));
        assert!(model_indices(4, 2).is_empty(), "a strip under three vertices has no triangle");
    }

    fn free_view(depth: DepthConvention) -> View {
        let mut view = FlyingCamera { position: RealPoint3d { x: 3.0, y: -2.0, z: 1.5 }, yaw: 0.7, pitch: -0.2, fov_y: 1.0, speed: 1.0 }.view([640, 480]);
        view.depth = depth;
        view
    }

    /// The fade's decode gives back the distance along the view for depth
    /// written either way (`Direct`: z / w; `GlFixup`: `(w − z) / 2w`); the
    /// control: decoding one form's depth as the other's misses.
    #[test]
    fn the_fade_decode_inverts_both_depth_forms() {
        let view = free_view(DepthConvention::Direct);
        let vp = view.view_projection();
        let m: [f32; 16] = std::array::from_fn(|i| vp[i / 4][i % 4]);
        let row = |r: usize| [view.view[0][r], view.view[1][r], view.view[2][r]];
        let (_, camera_to_world) = camera_matrices(view.forward, row(1), view.position);
        let constants = fade_constants(&m, &camera_to_world);
        assert_eq!(constants[2], 1.0, "whole pixels");
        let forward = unit_or_unchanged(view.forward);
        for distance in [0.5f32, 3.0, 40.0, 300.0] {
            let p: [f32; 3] = std::array::from_fn(|k| view.position[k] + forward[k] * distance + 0.3 * row(0)[k]);
            let clip: [f32; 4] = std::array::from_fn(|j| (0..3).map(|i| m[i * 4 + j] * p[i]).sum::<f32>() + m[12 + j]);
            let direct = clip[2] / clip[3];
            let fixup = (clip[3] - clip[2]) / (2.0 * clip[3]);
            let tolerance = 1e-3 * distance * distance.max(1.0);
            let a = decoded_depth(constants, DepthConvention::Direct, direct);
            let b = decoded_depth(constants, DepthConvention::GlFixup, fixup);
            assert!((a - distance).abs() < tolerance, "direct {distance}: {a}");
            assert!((b - distance).abs() < tolerance, "fixup {distance}: {b}");
            let wrong = decoded_depth(constants, DepthConvention::GlFixup, direct);
            assert!((wrong - distance).abs() > 0.1, "the other form's decode must miss: {wrong} for {distance}");
        }
        let fixup = depth_decode(DepthConvention::GlFixup);
        assert!(fixup.contains("1.0 - l_depthValue.x") && fixup.contains("round(l_window_d / l_window_step)") && fixup.contains("l_window_d * 2.0 - 1.0"), "{fixup}");
        // GL's window depth near the far plane keeps a float's step there:
        // two stored depths a reversed step apart near 0 read as one GL depth
        // (the control: a step GL keeps stays apart).
        assert_eq!(gl_window_depth(1.0e-8), gl_window_depth(2.0e-8));
        assert_ne!(gl_window_depth(0.25), gl_window_depth(0.25 + 1.0e-6), "a step GL keeps stays apart");
        assert_ne!(depth_decode(DepthConvention::Direct), depth_decode(DepthConvention::GlFixup));
    }

    /// The vertex text reads 0 for the instance, and the pixel text's decode
    /// is rewired; a text without them is refused (the controls).
    #[test]
    fn stage_patches_find_what_they_replace() {
        let vertex = "layout(std140, set = 0, binding = 0) uniform hlsl_Params {\n    vec4 a;\n};\nvoid main() {\n    int id = int(gl_InstanceIndex);\n    gl_Position = vec4(id);\n}\n";
        let patched = patch_vertex(vertex, DepthConvention::Direct).unwrap();
        assert!(!patched.contains(INSTANCE_INDEX) && patched.contains("int id = 0;"));
        assert!(patch_vertex(&vertex.replace(INSTANCE_INDEX, "7"), DepthConvention::Direct).is_err());
        let pixel = format!("layout(std140, set = 0, binding = 0) uniform hlsl_Params {{\n    vec4 psDepthConstants;\n}};\nvoid main() {{\n    vec4 l_depthValue = vec4(0.5);\n    {DEPTH_DECODE}\n}}\n");
        let patched = patch_pixel(&pixel, DepthConvention::GlFixup).unwrap();
        assert!(!patched.contains(DEPTH_DECODE) && patched.contains("l_window_q"));
        assert!(patch_pixel(&pixel.replace(DEPTH_DECODE, "float l_sceneDepth = 1.0;"), DepthConvention::GlFixup).is_err());
        assert!(patch_pixel("void main() {\n}\n", DepthConvention::GlFixup).is_ok(), "no fade, nothing to rewire");
    }

    /// The state `begin` leaves: no depth write, both faces, colour without
    /// alpha, the blend by mode; opaque blends nothing; `minimum`/`maximum`
    /// take the GL equation with `One` factors.
    #[test]
    fn particle_states_follow_begin() {
        use AlphaBlendMode as Mode;
        let alpha = particle_state(Mode::AlphaBlend);
        assert!(!alpha.depth_write);
        assert_eq!(alpha.cull, CullKey::NONE);
        assert_eq!(alpha.write_mask[0], wgpu::ColorWrites::COLOR.bits() as u8, "alpha is never written");
        let over = effect_blend(Mode::AlphaBlend).unwrap();
        assert_eq!((over.color.src_factor, over.color.dst_factor), (wgpu::BlendFactor::SrcAlpha, wgpu::BlendFactor::OneMinusSrcAlpha));
        assert_eq!(over.alpha, over.color, "glBlendFunc sets alpha's factors with colour's");
        assert_eq!(alpha.blend[0], BlendKey::new(Some(over)));
        assert_eq!(particle_state(Mode::Additive).blend[0], BlendKey::additive());
        assert_eq!(particle_state(Mode::Opaque).blend[0], BlendKey::NONE);
        assert_eq!(particle_state(Mode::OpaqueAlphaBlend).blend[0], BlendKey::NONE);
        let max = effect_blend(Mode::Maximum).unwrap();
        assert_eq!((max.color.operation, max.color.src_factor), (wgpu::BlendOperation::Max, wgpu::BlendFactor::One));
        assert_eq!(effect_blend(Mode::MultiplyAdd), effect_blend(Mode::PreMultipliedAlpha));
        assert_ne!(particle_state(Mode::AddSrcTimesSrcAlpha).blend[0], alpha.blend[0], "the blend follows the mode");
    }

    /// States pack as words, padded with zero states to the capacity and cut
    /// past it; a padded state's colour word is 0 (alpha 0: killed).
    #[test]
    fn states_pad_with_killed_particles() {
        let draw = H4EmitterDraw { to_world: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0; 3]], states: vec![[7; 20], [9; 20], [11; 20]], near: [1.0, 0.0], black_or_white: false };
        let (bytes, kept) = state_bytes(Some(&draw), 5);
        assert_eq!((bytes.len(), kept), (5 * 80, 3));
        assert_eq!(u32::from_le_bytes(bytes[80..84].try_into().unwrap()), 9);
        assert_eq!(u32::from_le_bytes(bytes[3 * 80 + 18 * 4..3 * 80 + 19 * 4].try_into().unwrap()), 0, "a padded state's colour");
        let (cut, kept) = state_bytes(Some(&draw), 2);
        assert_eq!((cut.len(), kept), (160, 2));
        assert_eq!(state_bytes(None, 4).0, vec![0u8; 320]);
    }

    #[test]
    fn zero_state_storage_is_shared_only_at_the_same_capacity() {
        let set = ParticleSet::new("empty slots".to_owned(), Vec::new(), IDENTITY_TRANSFORM);
        let feed = H4Feed::new(Arc::new(SetFeed::new(set)), vec![vec![3, 7], vec![3]]);
        let view = free_view(DepthConvention::Direct);
        let first = feed.storage(0, 0, &view, false);
        let same_capacity = feed.storage(1, 0, &view, false);
        assert_eq!(first.allocation_id(), same_capacity.allocation_id());
        for (system, slot, capacity) in [(0, 0, 3), (0, 1, 7), (2, 0, 0)] {
            let cached = feed.storage(system, slot, &view, false);
            let uncached = feed.storage(system, slot, &view, true);
            assert_eq!(cached.bytes.len(), capacity as usize * STATE_WORDS * 4);
            assert_eq!(&*cached.bytes, &state_bytes(None, capacity).0[..]);
            assert_eq!(cached.bytes, uncached.bytes);
            assert_ne!(cached.allocation_id(), uncached.allocation_id());
            if capacity != 3 {
                assert_ne!(first.allocation_id(), cached.allocation_id());
            }
        }
    }

    #[test]
    fn refreshing_slots_drops_live_storage_and_keeps_zero_storage() {
        let set = ParticleSet::new("slot refresh".to_owned(), Vec::new(), IDENTITY_TRANSFORM);
        let feed = H4Feed::new(Arc::new(SetFeed::new(set)), vec![vec![2, 2, 2]]);
        let view = free_view(DepthConvention::Direct);
        let zero = feed.storage(0, 2, &view, false);
        let mut draw = H4EmitterDraw { to_world: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0; 3]], states: Vec::new(), near: [1.0, 0.0], black_or_white: false };
        let empty = Arc::new(draw.clone());
        draw.states.push([0x1234_5678; STATE_WORDS]);
        let live = Arc::new(draw);
        // Seed a view snapshot with a present emitter of each kind. Any
        // refresh must take the actual draws, of which the test set has none.
        feed.state.lock().unwrap().draws = vec![vec![
            FeedSlot { draw: Arc::clone(&live), storage: None },
            FeedSlot { draw: Arc::clone(&empty), storage: None },
        ]];

        assert!(Arc::ptr_eq(&live, &feed.emitter(0, 0, &view).unwrap()));
        assert!(Arc::ptr_eq(&empty, &feed.emitter(0, 1, &view).unwrap()));
        if !crate::render::render::frame_caches_off("campaign_h4_slots") {
            assert!(feed.state.lock().unwrap().draws[0].iter().all(|slot| slot.storage.is_none()));
        }
        let live_storage = feed.storage(0, 0, &view, false);
        assert_eq!(&*live_storage.bytes, &state_bytes(Some(&live), 2).0[..]);
        assert_eq!(live_storage.allocation_id(), feed.storage(0, 0, &view, false).allocation_id());
        assert_eq!(zero.allocation_id(), feed.storage(0, 1, &view, false).allocation_id());

        let moved = View { position: [view.position[0] + 1.0, view.position[1], view.position[2]], ..view };
        assert!(feed.emitter(0, 0, &moved).is_none());
        assert_eq!(zero.allocation_id(), feed.storage(0, 0, &moved, false).allocation_id());
        assert_eq!(&*live_storage.bytes, &state_bytes(Some(&live), 2).0[..], "refresh cannot change storage already handed to a draw");

        feed.state.lock().unwrap().draws = vec![vec![FeedSlot { draw: live, storage: Some(live_storage) }]];
        feed.invalidate();
        assert!(feed.emitter(0, 0, &moved).is_none(), "invalidation rebuilds even for the same view");
        assert_eq!(zero.allocation_id(), feed.storage(0, 0, &moved, false).allocation_id());
    }

    /// The identity leaves an emitter as it is; a placement turns its axes
    /// and places its position.
    #[test]
    fn emitters_are_placed_by_their_set() {
        let draw = H4EmitterDraw { to_world: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 2.0, 3.0]], states: Vec::new(), near: [1.0, 0.0], black_or_white: true };
        assert_eq!(placed(draw.clone(), &IDENTITY_TRANSFORM).to_world, draw.to_world);
        // A quarter turn about z, then 10 along x.
        let turn = [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 10.0, 0.0, 0.0];
        let moved = placed(draw, &turn).to_world;
        assert_eq!(moved[0], [0.0, 1.0, 0.0]);
        assert_eq!(moved[1], [-1.0, 0.0, 0.0]);
        assert_eq!(moved[3], [8.0, 1.0, 3.0]);
    }

    fn member(name: &str, ty: ValueType, offset: u32, count: u32) -> UniformMember {
        UniformMember { name: name.to_owned(), ty, offset, stride: if count > 1 { 16 } else { 0 }, count }
    }

    fn float(bytes: &[u8], at: usize) -> f32 {
        f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    }

    /// The emitter matrix's rows, the render state's members, the index
    /// range, the depth constants, the shared constants and the NaN kill land
    /// where the block says; a uniform no one knows stays zero (the control).
    #[test]
    fn the_block_holds_what_draw_h4_particles_sets() {
        let block = UniformBlock {
            size: 512,
            members: vec![
                member("vs_emitter_to_world_matrix", ValueType::Vec4, 0, 3),
                member("vsRenderState.vertexCount", ValueType::Float, 48, 1),
                member("vsRenderState.fade.farRange_farCutoff", ValueType::Vec2, 56, 1),
                member("particle_index_range", ValueType::UVec2, 64, 1),
                member("psDepthConstants", ValueType::Vec4, 80, 1),
                member("vs_hiddenFromCompilerNaN", ValueType::Vec4, 96, 1),
                member("vs_material_blend_constant", ValueType::Vec4, 112, 1),
                member("psBlackOrWhitePointEnabled", ValueType::UInt, 128, 1),
                member("vsRenderState.customVerts[0].customVertex1", ValueType::Vec4, 144, 1),
                member("no_one_knows_this", ValueType::Vec4, 160, 1),
                member("vs_bungie_exposure", ValueType::Vec4, 176, 1),
            ],
        };
        let draw = H4EmitterDraw { to_world: [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]], states: Vec::new(), near: [2.0, 0.5], black_or_white: true };
        let view = free_view(DepthConvention::Direct);
        let vp = view.view_projection();
        let row = |r: usize| [view.view[0][r], view.view[1][r], view.view[2][r]];
        let (_, camera_to_world) = camera_matrices(view.forward, row(1), view.position);
        let values = H4ObjectValues { view_projection: std::array::from_fn(|i| vp[i / 4][i % 4]), camera_to_world, time: 2.0, ..H4ObjectValues::default() };
        let functions = Gen3Values::new();
        let baked = Gen3Values::new();
        let shared = DrawValues { values: &values, functions: &functions, baked: &baked, mode: AlphaBlendMode::AlphaBlend, depth_fade: true, level: None };
        let bytes = block_bytes(&block, &test_constants(), &draw, NO_FAR_FADE, &shared, &DEFAULT_LIGHTING);
        assert_eq!([float(&bytes, 0), float(&bytes, 4), float(&bytes, 8), float(&bytes, 12)], [1.0, 4.0, 7.0, 10.0], "row 0: each axis's x and the position's");
        assert_eq!(float(&bytes, 32 + 12), 12.0);
        assert_eq!(float(&bytes, 48), 4.0, "a billboard's four vertices");
        assert_eq!([float(&bytes, 56), float(&bytes, 60)], NO_FAR_FADE);
        assert_eq!(&bytes[64..72], &[0u8; 8], "a billboard's range: no stride");
        let constants = fade_constants(&values.view_projection, &values.camera_to_world);
        assert_eq!(float(&bytes, 80), constants[0]);
        assert_eq!(float(&bytes, 88), 1.0);
        assert!(float(&bytes, 96).is_nan() && float(&bytes, 108).is_nan());
        assert_eq!(float(&bytes, 124), blend_constant(AlphaBlendMode::AlphaBlend)[3]);
        assert_eq!(u32::from_le_bytes(bytes[128..132].try_into().unwrap()), 1);
        assert_eq!([float(&bytes, 144), float(&bytes, 148), float(&bytes, 152), float(&bytes, 156)], [1.0, 1.0, 0.0, 1.0], "the unit quad's last two corners");
        assert_eq!(&bytes[160..176], &[0u8; 16], "a uniform no one sets stays zero");
        assert!(float(&bytes, 176) > 0.0, "the preview's exposure");
    }

    #[test]
    fn the_object_block_template_matches_full_uniforms_for_each_slot() {
        let block = UniformBlock {
            size: 192,
            members: vec![
                member("vs_emitter_to_world_matrix", ValueType::Vec4, 0, 3),
                member("vsRenderState.fade.nearRange_nearCutoff_edgeRange_edgeCutoff", ValueType::Vec4, 48, 1),
                member("vsRenderState.fade.farRange_farCutoff", ValueType::Vec2, 64, 1),
                member("psBlackOrWhitePointEnabled", ValueType::UInt, 72, 1),
                member("vsLightingDarkColor", ValueType::Vec4, 80, 1),
                member("psLightingAmbient", ValueType::Vec4, 96, 1),
                member("vsRenderState.gameTime", ValueType::Float, 112, 1),
                member("psDepthFadeEnabled", ValueType::UInt, 116, 1),
                member("user_parameter_0", ValueType::Vec4, 128, 1),
                member("vs_hiddenFromCompilerNaN", ValueType::Vec4, 144, 1),
            ],
        };
        let plan = ObjectBlockPlan::new(&block);
        let render = test_constants();
        let functions = Gen3Values::from([("user_parameter_0".to_owned(), Gen3Value::Floats([0.1; 4]))]);
        let emitter = H4EmitterDraw {
            to_world: [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
            states: vec![[7; STATE_WORDS]],
            near: [0.0, 0.5],
            black_or_white: true,
        };
        for time in [1.0, 14_413.0] {
            let values = H4ObjectValues { time, ..H4ObjectValues::default() };
            let shared = level_values(&values, &functions, None);
            let template = block_bytes(&block, &render, &REST_EMITTER, [0.0; 2], &shared, &DEFAULT_LIGHTING);
            for (emitter, far_fade, lighting) in [
                (&REST_EMITTER, NO_FAR_FADE, DEFAULT_LIGHTING),
                (&emitter, [25.0, 40.0], [[0.3; 4]; 4]),
            ] {
                let mut cached = template.clone();
                plan.patch(&mut cached, &block, &render, emitter, far_fade, &lighting);
                assert_eq!(cached, block_bytes(&block, &render, emitter, far_fade, &shared, &lighting));
                assert_ne!(cached, template, "each slot writes its own far fade");
                assert_eq!(float(&cached, 112), time.rem_euclid(14_400.0));
            }
        }
    }

    /// A level answering two engine globals (the exposure, a made-up one).
    struct FakeLevel;

    impl H4LevelGlobals for FakeLevel {
        fn global(&self, name: &str, view: &View, instance: Option<&crate::render::render_instance::Instance>) -> Option<Gen3Value> {
            let _ = view;
            assert!(instance.is_none(), "an effect is asked as no level instance");
            match name {
                "ps_view_exposure" => Some(Gen3Value::Floats([7.0, 8.0, 9.0, 1.0])),
                "ps_level_only" => Some(Gen3Value::Floats([3.0; 4])),
                _ => None,
            }
        }
    }

    fn level_values<'a>(values: &'a H4ObjectValues, maps: &'a Gen3Values, level: Option<(&'a dyn H4LevelGlobals, &'a View)>) -> DrawValues<'a> {
        DrawValues { values, functions: maps, baked: maps, mode: AlphaBlendMode::Additive, depth_fade: false, level }
    }

    /// In a level the engine's globals are the level's: the exposure the
    /// particle's `vs_bungie_exposure` reads, and any other engine name; the
    /// object view's own values still win over the level's, and a name the
    /// level does not answer falls to the preview's. The control: with no
    /// level the same uniform holds the preview's exposure, not the level's.
    #[test]
    fn a_level_answers_the_engine_globals() {
        let own = H4ObjectValues { globals: HashMap::from([("ps_level_only".to_owned(), Gen3Value::Floats([5.0; 4]))]), ..H4ObjectValues::default() };
        let bare = H4ObjectValues::default();
        let maps = Gen3Values::new();
        let view = free_view(DepthConvention::Direct);
        let level = FakeLevel;
        let in_level = level_values(&own, &maps, Some((&level, &view)));
        assert_eq!(shared_value("vs_bungie_exposure", &in_level), Some(Gen3Value::Floats([7.0, 8.0, 9.0, 1.0])));
        assert_eq!(shared_value("ps_level_only", &in_level), Some(Gen3Value::Floats([5.0; 4])), "the object view's own values first");
        assert_eq!(shared_value("vs_bungie_additive_scale_and_exposure", &in_level), h4_frame_value("ps_view_self_illum_exposure"), "unanswered: the preview's");
        let bare_level = level_values(&bare, &maps, Some((&level, &view)));
        assert_eq!(shared_value("ps_level_only", &bare_level), Some(Gen3Value::Floats([3.0; 4])), "an engine name only the level answers");
        let plain = level_values(&bare, &maps, None);
        assert_eq!(shared_value("vs_bungie_exposure", &plain), h4_frame_value("ps_view_exposure"));
        assert_ne!(shared_value("vs_bungie_exposure", &plain), shared_value("vs_bungie_exposure", &in_level), "the control: the preview's exposure is not the level's");
    }

    /// The equipment icon's draw (`particles.md` section 5: no attachments,
    /// depth fade, a static frame, the whole sprite, the unit quad).
    fn test_constants() -> ParticleConstants {
        let unit = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        ParticleConstants {
            flags: [0x40, 0x10000, 4],
            billboard: 0,
            curvature: 0.0,
            edge_fade: [2.291_831, 0.0],
            sprite: [-1.0, -1.0, 2.0, 2.0],
            sprite_count: 1.0,
            sprites: vec![[0.0, 0.0, 1.0, 1.0]],
            custom_verts: [unit; 5],
            tint_factor: 0.0,
            bools: [true, false, false],
            model: None,
        }
    }

    /// A model's variant list and strip length reach the block's members;
    /// a billboard has none (the control).
    #[test]
    fn a_models_variants_are_render_state_members() {
        let draw = H4EmitterDraw { to_world: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0; 3]], states: Vec::new(), near: [1.0, 0.0], black_or_white: false };
        let mut model = test_constants();
        let mut variants = vec![[0.0; 4]; 16];
        variants[0] = [1.0, 78.0, 0.0, 0.0];
        variants[1] = [0.0, 77.0, 0.0, 0.0];
        model.model = Some(ModelConstants { vertex_count: 78, variants, position: [[1.0; 4], [0.0; 4]], texcoord: [1.0, 1.0, 0.0, 0.0] });
        assert_eq!(model.vertex_count(), 78);
        let members: HashMap<String, Vec<f32>> = render_state_members(&model, &draw, NO_FAR_FADE, 2.0, 78).into_iter().collect();
        assert_eq!(members["vsMeshVariantList.m_meshVariantList_count_maxSize"], vec![1.0, 78.0]);
        assert_eq!(members["vsMeshVariantList.m_meshVariants[0].m_data"], vec![0.0, 77.0, 0.0, 0.0]);
        assert!(members.contains_key("vsMeshVariantList.m_meshVariants[14].m_data"));
        assert_eq!(members["vsRenderState.vertexCount"], vec![78.0]);
        assert_eq!(members["vsRenderState.gameTime"], vec![2.0]);
        let billboard: HashMap<String, Vec<f32>> = render_state_members(&test_constants(), &draw, NO_FAR_FADE, 2.0, 4).into_iter().collect();
        assert!(!billboard.keys().any(|name| name.starts_with("vsMeshVariantList")));
        assert_eq!(billboard.len(), 9 + 10, "nine members and ten custom-vertex registers");
    }

    /// A system's far fade reaches the block as the postprocess leaves it
    /// (`postprocess_block_proc`, X 0x83825B20, then `SetMaterialRenderState`):
    /// the launch pad beams' 25/40 stand; a cutoff of 0 is 10000 (no fade)
    /// and a range of 0 rises to 1e-4. The control: the GL preview's fixed
    /// `NO_FAR_FADE` is what an unset system gets, not what a set one gets.
    #[test]
    fn a_systems_far_fade_reaches_its_block() {
        use blam_sim::effects::particles::far_fade;
        let draw = H4EmitterDraw { to_world: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0; 3]], states: Vec::new(), near: [1.0, 0.0], black_or_white: false };
        let beams = far_fade(25.0, 40.0);
        assert_eq!(beams, [25.0, 40.0]);
        let members: HashMap<String, Vec<f32>> = render_state_members(&test_constants(), &draw, beams, 0.0, 4).into_iter().collect();
        assert_eq!(members["vsRenderState.fade.farRange_farCutoff"], vec![25.0, 40.0]);
        assert_eq!(far_fade(0.0, 0.0), [0.000_1, 10_000.0]);
        assert_eq!(far_fade(0.0, 0.0), NO_FAR_FADE, "the control: an unset system is the GL preview's constant");
        assert_ne!(beams, NO_FAR_FADE, "the control: a set system is not");
        // `saturate((cutoff − depth) / range)` at 20 and 50 units.
        let alpha = |[range, cutoff]: [f32; 2], depth: f32| ((cutoff - depth) / range).clamp(0.0, 1.0);
        assert!((alpha(beams, 20.0) - 0.8).abs() < 1e-6 && alpha(beams, 50.0) == 0.0);
        assert_eq!(alpha(NO_FAR_FADE, 50.0), 1.0);
    }

    /// Two systems at one place sort by their biases as the engine sorts
    /// (`transparent_layer_and_z_sort_proc`: layer, then `z_sort = −depth −
    /// offset`): bias 5 (offset −0.25) is nearer, so it draws after bias 4
    /// (offset −0.2); the control, the offsets reversed, reverses the order.
    /// The GL preview folds the layer into the distance (`layered_distance`:
    /// `d − 2·10⁶`); in f32, whose step there is 0.125, the 0.05 difference
    /// was lost and the two tied in tag order, so the key is f64.
    #[test]
    fn sort_biases_order_systems_as_the_engine_does() {
        use blam_sim::render::render_quads::layered_distance;
        use crate::render::render_sort::SortKey;
        use crate::render::render_sort::back_to_front;
        let view = free_view(DepthConvention::Direct);
        let place: [f32; 3] = std::array::from_fn(|k| view.position[k] + 8.0 * view.forward[k]);
        let order = |offsets: [f32; 2]| back_to_front(&offsets.map(|offset| SortKey::new(&view, SortLayer::NORMAL, place, offset)));
        assert_eq!(order([-0.25, -0.2]), vec![1, 0], "bias 4 first, bias 5 over it");
        assert_eq!(order([-0.2, -0.25]), vec![0, 1], "the control: reversed offsets, reversed order");
        let (near, far) = (layered_distance(GlobalSortLayer::Normal, 8.0 - 0.25), layered_distance(GlobalSortLayer::Normal, 8.0 - 0.2));
        assert!(near < far, "the GL preview's folded key keeps the biases apart");
        // The control: folded in f32, the same two keys tie.
        assert_eq!(near as f32, far as f32, "f32 loses the 0.05 gap at the layer offset");
    }

    /// Halves read as the shader's `f16tof32` reads them (the reach bound's
    /// aspect); the control: a sign bit flips the value.
    #[test]
    fn halves_read_as_the_shader_reads_them() {
        assert_eq!(blam_tags::math::floating_point_tools::half_to_f32(0x3C00), 1.0);
        assert_eq!(blam_tags::math::floating_point_tools::half_to_f32(0x3800), 0.5);
        assert_eq!(blam_tags::math::floating_point_tools::half_to_f32(1), 2f32.powi(-24), "the smallest subnormal");
        assert_eq!(blam_tags::math::floating_point_tools::half_to_f32(0xC000), -2.0);
    }

    /// With `BLAM_TEST_H4EK`: the kit's particle material shaders' `particle`
    /// and `particle_model` passes translate, link, take this renderer's
    /// patches and validate in naga, their blocks where the interface says
    /// (past the renderer's header); every member the GL preview sets by name
    /// is in the block, the emitter matrix as three rows, the index range a
    /// `uvec2`; the states arrive as storage. The control: a material shader
    /// with no particle technique is refused.
    #[test]
    fn halo4_particle_passes_translate_and_validate() {
        use blam_sim::tag_files::test_kits::kit_source;
        use crate::render::render::HEADER_BYTES;
        use blam_tags::game::GameId;
        use blam_shade::hlsl::naga_check::{naga_block_offsets, naga_check};
        let Some(source) = kit_source(GameId::Halo4) else {
            eprintln!("halo4_particle_passes_translate_and_validate: kit skipped (no Halo 4 kit)");
            return;
        };
        let mut shaders = H4Shaders::new(&crate::host::test_host(), &source);
        let mut failures = Vec::new();
        let mut passes = 0;
        for name in ["particle_base", "particle_base_alpha_map", "particle_palettized", "particle_palettized_alpha_map", "particle_multiply_mask"] {
            let path = format!("shaders\\material_shaders\\fx\\{name}");
            for model in [false, true] {
                let pass = match translate_particle_pass(&mut shaders, &path, model, &[], DepthConvention::GlFixup) {
                    Ok(pass) => pass,
                    Err(why) => {
                        failures.push(format!("{name} model {model}: {}", why.lines().take(3).collect::<Vec<_>>().join(" ")));
                        continue;
                    }
                };
                let interface = &pass.interface;
                for (stage, kind) in [(&pass.vertex, Stage::Vertex), (&pass.fragment, Stage::Pixel)] {
                    let StageSource::Glsl { source, .. } = &stage.source else { unreachable!("a GLSL stage") };
                    match naga_check(source, kind) {
                        Ok(module) => {
                            for (member, offset) in naga_block_offsets(&module) {
                                if member.starts_with("baboon_draw_") {
                                    continue;
                                }
                                let uniform = member.strip_prefix("hlsl_u_").unwrap_or(&member);
                                let first = interface.block.iter().flat_map(|block| &block.members).find(|known| {
                                    known.name == uniform || known.name.strip_prefix(uniform).is_some_and(|rest| rest.starts_with('.') || rest.starts_with('['))
                                });
                                if first.map(|known| known.offset + HEADER_BYTES as u32) != Some(offset) {
                                    failures.push(format!("{name} model {model}: {member} at {offset}, the interface {:?}", first.map(|known| known.offset)));
                                }
                            }
                        }
                        Err(why) => failures.push(format!("{name} model {model} {kind:?}: {}", why.lines().take(3).collect::<Vec<_>>().join(" "))),
                    }
                }
                let block = interface.block.clone().unwrap_or_default();
                let find = |wanted: &str| block.members.iter().find(|member| member.name == wanted);
                let draw = H4EmitterDraw { to_world: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0; 3]], states: Vec::new(), near: [1.0, 0.0], black_or_white: false };
                let mut constants = test_constants();
                if model {
                    constants.model = Some(ModelConstants { vertex_count: 4, variants: vec![[0.0; 4]; 16], position: [[1.0; 4], [0.0; 4]], texcoord: [1.0, 1.0, 0.0, 0.0] });
                }
                for (member, _) in render_state_members(&constants, &draw, NO_FAR_FADE, 0.0, 4) {
                    if find(&member).is_none() {
                        failures.push(format!("{name} model {model}: the GL preview sets {member}, which the block has not"));
                    }
                }
                match find("vs_emitter_to_world_matrix") {
                    Some(member) if member.ty == ValueType::Vec4 && member.count == 3 => {}
                    other => failures.push(format!("{name} model {model}: the emitter matrix is {other:?}")),
                }
                if find("particle_index_range").map(|member| member.ty) != Some(ValueType::UVec2) {
                    failures.push(format!("{name} model {model}: the index range is not a uvec2"));
                }
                let buffers: Vec<&str> = interface.buffers.iter().map(|buffer| buffer.name.as_str()).collect();
                if !buffers.contains(&STATE_BUFFER) || (model && !buffers.contains(&MESH_BUFFER)) {
                    failures.push(format!("{name} model {model}: storage {buffers:?}"));
                }
                passes += 1;
            }
        }
        for failure in &failures {
            eprintln!("NOTE FAIL {failure}");
        }
        eprintln!("NOTE halo4 particle passes: {passes} translated, {} failures", failures.len());
        assert!(passes > 0 && failures.is_empty(), "{} failures", failures.len());
        assert!(translate_particle_pass(&mut shaders, "shaders\\material_shaders\\materials\\srf_blinn", false, &[], DepthConvention::GlFixup).is_err());
    }
}
