//! The headers that the games' shaders include and no kit ships, or ships
//! without what the shaders take from them. Every other
//! text is compiled as the kit has it: where HLSL means something that our
//! back ends do not, the translator has a rule for it ([`crate::hlsl`]), and
//! what a pass is given (constants, vertices, textures) belongs to the pass.

use super::Gen3Dialect;

/// A header no kit has, or one that its `includer` finds emptied.
struct MissingHeader {
    dialect: Gen3Dialect,
    /// As the game's source names it in an `#include`.
    file: &'static str,
    /// How the path of the tag that includes it begins; empty for any.
    includer: &'static str,
    text: &'static str,
}

/// Reach's `RainPS` and `RainVS`: names, types and order from the reflection
/// data of the kit's compiled `weather` shaders (Sapien draws with those, so it
/// never needs this header). `compiled_tests` compares every member with them.
/// The last argument of `CBUFFER_CONST`, a name for the engine's C++, is ours:
/// the kit's macro drops it.
///
/// The reflection does not have the macros. Their names are in the kit's text,
/// and what each stands for is read off the compiled code, where the text uses
/// it in an expression that no other number takes part in:
/// - `render_rain_particles.vertex_shader`, `default`: `DROP_SIZE` divides the
///   speed and scales the corner, `DROP_OFFSET` is added to the corner,
///   `DROP_MAX_ASPECT` is in the `min`, `DROP_MIN_ASPECT` in the `max`,
///   `DROP_NEAR_FADE_SCALE` and `_OFFSET` are the saturated `mad` of the
///   distance, and `DROP_ALPHA_SCALE` the last factor of the alpha.
/// - The same tag's `light_volume`: `LIGHT_CUBE_SIZE_IN_TXEL` divides the drop's
///   index, `LIGHT_CUBE_TO_VIRTUAL_CUBE_OFFSET` is added to its place,
///   `LIGHT_CUBE_SIZE_LENGTH` scales x and y, and `LIGHT_CUBE_Z_WRAP` is halved
///   and wraps z.
/// - `render_splash_particles.vertex_shader`: `SPLASH_SIZE` and `SPLASH_OFFSET`
///   are the corner's `mad`, `SPLASH_NEAR_FADE_SCALE` and `_OFFSET` the
///   distance's.
/// - `update_rain_particles.pixel_shader`: `SPLASH_COLLISION_HALF_RANGE` is
///   taken off the depth and compared with it, `SPLASH_HEIGHT` is added to z,
///   and `camera_forward` is `camera_z` negated in the dot product.
/// - `update_splash_particles.compute_shader`: `SPLASH_AGE_DELTA` is added to
///   the age.
const RAIN_REGISTERS: &str = r"
CBUFFER_BEGIN(RainPS)
    CBUFFER_CONST(RainPS, float4, center, k_ps_rain_center)
    CBUFFER_CONST(RainPS, float4, virtual_offset, k_ps_rain_virtual_offset)
    CBUFFER_CONST(RainPS, float4, shadow_proj, k_ps_rain_shadow_proj)
    CBUFFER_CONST(RainPS, float4, shadow_depth, k_ps_rain_shadow_depth)
    CBUFFER_CONST(RainPS, float4, export_stream_constant, k_ps_rain_export_stream_constant)
    CBUFFER_CONST(RainPS, float4, rain_depth_constants, k_ps_rain_depth_constants)
    CBUFFER_CONST(RainPS, float4, splash_collision, k_ps_rain_splash_collision)
    CBUFFER_CONST(RainPS, float3, camera_x, k_ps_rain_camera_x)
    CBUFFER_CONST(RainPS, float, camera_x_pad, k_ps_rain_camera_x_pad)
    CBUFFER_CONST(RainPS, float3, camera_y, k_ps_rain_camera_y)
    CBUFFER_CONST(RainPS, float, camera_y_pad, k_ps_rain_camera_y_pad)
    CBUFFER_CONST(RainPS, float3, camera_z, k_ps_rain_camera_z)
    CBUFFER_CONST(RainPS, float, camera_z_pad, k_ps_rain_camera_z_pad)
    CBUFFER_CONST(RainPS, float3, camera_position, k_ps_rain_camera_position)
    CBUFFER_CONST(RainPS, float, camera_position_pad, k_ps_rain_camera_position_pad)
    CBUFFER_CONST(RainPS, float4, particle_tint, k_ps_rain_particle_tint)
    CBUFFER_CONST(RainPS, float4, splash_tint, k_ps_rain_splash_tint)
    CBUFFER_CONST(RainPS, float4, ripple_constants, k_ps_rain_ripple_constants)
    CBUFFER_CONST(RainPS, float4x4, view_projection, k_ps_rain_view_projection)
    CBUFFER_CONST(RainPS, bool, particle_alpha_blend, k_ps_rain_particle_alpha_blend)
CBUFFER_END
CBUFFER_BEGIN(RainVS)
    CBUFFER_CONST(RainVS, float4, vs_center, k_vs_rain_center)
    CBUFFER_CONST(RainVS, float4, vs_virtual_offset, k_vs_rain_virtual_offset)
    CBUFFER_CONST(RainVS, float4, vs_shadow_proj, k_vs_rain_shadow_proj)
    CBUFFER_CONST(RainVS, float4, vs_shadow_depth, k_vs_rain_shadow_depth)
    CBUFFER_CONST(RainVS, float4, drop_constants, k_vs_rain_drop_constants)
    CBUFFER_CONST(RainVS, float4, splash_constants, k_vs_rain_splash_constants)
    CBUFFER_CONST(RainVS, float4, NaN, k_vs_rain_nan)
    CBUFFER_CONST(RainVS, float4x4, vs_view_projection, k_vs_rain_view_projection)
    CBUFFER_CONST(RainVS, float4, lighting_position_and_cutoff, k_vs_rain_lighting_position_and_cutoff)
    CBUFFER_CONST(RainVS, float4, lighting_color_and_falloff_ratio, k_vs_rain_lighting_color_and_falloff_ratio)
    CBUFFER_CONST(RainVS, float4, lighting_direction_and_attenuation, k_vs_rain_lighting_direction_and_attenuation)
    CBUFFER_CONST(RainVS, float4, lighting_falloff_speed_view_direction, k_vs_rain_lighting_falloff_speed_view_direction)
    CBUFFER_CONST(RainVS, float4, light_cube1, k_vs_rain_light_cube1)
    CBUFFER_CONST(RainVS, float4, light_cube2, k_vs_rain_light_cube2)
    CBUFFER_CONST(RainVS, float4, vs_ripple_constants, k_vs_rain_ripple_constants)
    CBUFFER_CONST(RainVS, float4x4, position_to_previous_position, k_vs_rain_position_to_previous_position)
    CBUFFER_CONST(RainVS, float4, drop_constants2, k_vs_rain_drop_constants2)
CBUFFER_END
#define DROP_SIZE (drop_constants.x)
#define DROP_OFFSET (drop_constants.y)
#define DROP_MIN_ASPECT (drop_constants.z)
#define DROP_MAX_ASPECT (drop_constants.w)
#define DROP_NEAR_FADE_SCALE (drop_constants2.x)
#define DROP_NEAR_FADE_OFFSET (drop_constants2.y)
#define DROP_ALPHA_SCALE (drop_constants2.z)
#define SPLASH_SIZE (splash_constants.x)
#define SPLASH_OFFSET (splash_constants.y)
#define SPLASH_NEAR_FADE_SCALE (splash_constants.z)
#define SPLASH_NEAR_FADE_OFFSET (splash_constants.w)
#define SPLASH_COLLISION_HALF_RANGE (splash_collision.x)
#define SPLASH_HEIGHT (splash_collision.y)
#define SPLASH_AGE_DELTA (splash_collision.z)
#define LIGHT_CUBE_SIZE_IN_TXEL (light_cube1.x)
#define LIGHT_CUBE_SIZE_LENGTH (light_cube1.y)
#define LIGHT_CUBE_TO_VIRTUAL_CUBE_OFFSET (light_cube1.zw)
#define LIGHT_CUBE_Z_WRAP (light_cube2.x)
#define camera_forward (-camera_z)
";

/// Reach's cheap particles: names, types, order and registers from the
/// reflection data of the kit's compiled `cheap_particles` shaders, as in
/// [`RAIN_REGISTERS`]. Two things of it are in no compiled shader, for nothing
/// uses them: the samplers of the two type textures, which the text only loads
/// from. They come with the macro, whose `GlobalTexture_` name is there.
///
/// The macros, whose names are in the kit's text:
/// - `CS_CHEAP_PARTICLE_*_THREADS` is the thread group that each compiled
///   compute shader declares.
/// - `k_cheap_particle_row_shift` and `_mask` are the shift by 4 and the `and`
///   with 15 of the thread's number in `cheap_particles_spawn.compute_shader`.
/// - `spawn_*`, `*_texture_transform` and `*_in_local_space` read the emitter's
///   row (`g_system_index`), whose members the reflection names. Which member
///   each reads is the byte offset in the same shader's code: the transform at
///   80 goes to the sample of `t0`, 96 to `t1` and 112 to `t2`; the flags at
///   128, 132 and 136 pick the normalized velocity, the turned position and the
///   turned velocity; the up at 172 and the forward at 156 make the axes.
const CHEAP_PARTICLE_REGISTERS: &str = r"
#define CS_CHEAP_PARTICLE_INIT_THREADS 64
#define CS_CHEAP_PARTICLE_SPAWN_THREADS 64
#define CS_CHEAP_PARTICLE_UPDATE_THREADS 64
#define k_cheap_particle_row_shift 4
#define k_cheap_particle_row_mask 15
struct s_cheap_particle_data
{
    float4 position_age;
    uint2 velocity_delta_age;
    uint parameters;
};
struct s_particle_row
{
    uint start;
    uint system_count;
};
struct s_cheap_particle_spawn_params
{
    float4 position_parameters_;
    float4 velocity_parameters_;
    float4 time_parameters_;
    float4 type_thresholds_;
    float4 type_constants_;
    float4 random_sampler_transform_;
    float4 position_sampler_transform_;
    float4 velocity_sampler_transform_;
    bool spawn_velocity_normalize_;
    bool position_in_local_space_;
    bool velocity_in_local_space_;
    float4 position_;
    float4 forward_;
    float4 up_;
};
CBUFFER_BEGIN(CheapParticleGlobalVS)
    CBUFFER_CONST(CheapParticleGlobalVS, float4, delta_time, k_vs_cheap_particle_delta_time)
    CBUFFER_CONST(CheapParticleGlobalVS, float4, collision_depth_constants, k_vs_cheap_particle_collision_depth_constants)
    CBUFFER_CONST(CheapParticleGlobalVS, float4, turbulence_transform, k_vs_cheap_particle_turbulence_transform)
    CBUFFER_CONST(CheapParticleGlobalVS, float4, NaN, k_vs_cheap_particle_nan)
    CBUFFER_CONST(CheapParticleGlobalVS, float4x4, view_projection, k_vs_cheap_particle_view_projection)
    CBUFFER_CONST(CheapParticleGlobalVS, float4, vs_array_texture_parameters, k_vs_cheap_particle_array_texture_parameters)
    CBUFFER_CONST(CheapParticleGlobalVS, float3x3, vs_worldspace_normal_axis, k_vs_cheap_particle_worldspace_normal_axis)
    CBUFFER_CONST(CheapParticleGlobalVS, float, vs_worldspace_normal_axis_pad, k_vs_cheap_particle_worldspace_normal_axis_pad)
CBUFFER_END
CBUFFER_BEGIN(CheapParticleIndexRange)
    CBUFFER_CONST(CheapParticleIndexRange, uint4, particle_index_range, k_cheap_particle_index_range)
CBUFFER_END
COMPUTE_TEXTURE_AND_SAMPLER(_2D, random_texture, k_cs_cheap_particle_random_texture, 0)
COMPUTE_TEXTURE_AND_SAMPLER(_2D, position_texture, k_cs_cheap_particle_position_texture, 1)
COMPUTE_TEXTURE_AND_SAMPLER(_2D, velocity_texture, k_cs_cheap_particle_velocity_texture, 2)
COMPUTE_TEXTURE_AND_SAMPLER(_2D, cs_type_texture, k_cs_cheap_particle_type_texture, 3)
COMPUTE_TEXTURE_AND_SAMPLER(_2D, collision_depth_buffer, k_cs_cheap_particle_collision_depth_buffer, 0)
COMPUTE_TEXTURE_AND_SAMPLER(_2D, collision_normal_buffer, k_cs_cheap_particle_collision_normal_buffer, 1)
VERTEX_TEXTURE_AND_SAMPLER(_2D, vs_type_texture, k_vs_cheap_particle_type_texture, 0)
VERTEX_TEXTURE_AND_SAMPLER(_2D, fog_table, k_vs_cheap_particle_fog_table, 1)
PIXEL_TEXTURE_AND_SAMPLER(_2D_ARRAY, render_texture, k_ps_cheap_particle_render_texture, 0)
STRUCTURED_BUFFER(cheap_particle_row_buffer, k_cs_cheap_particle_row_buffer, s_particle_row, 4)
STRUCTURED_BUFFER(spawn_params_buffer, k_cs_cheap_particle_spawn_params_buffer, s_cheap_particle_spawn_params, 5)
STRUCTURED_BUFFER(vs_particle_state_buffer, k_vs_particle_state_buffer, s_cheap_particle_data, 16)
RW_STRUCTURED_BUFFER(cs_particle_state_buffer, k_cs_particle_state_buffer, s_cheap_particle_data, 0)
static uint g_system_index;
#define spawn_position_parameters (spawn_params_buffer[g_system_index].position_parameters_)
#define spawn_velocity_parameters (spawn_params_buffer[g_system_index].velocity_parameters_)
#define spawn_time_parameters (spawn_params_buffer[g_system_index].time_parameters_)
#define spawn_type_thresholds (spawn_params_buffer[g_system_index].type_thresholds_)
#define spawn_type_constants (spawn_params_buffer[g_system_index].type_constants_)
#define random_texture_transform (spawn_params_buffer[g_system_index].random_sampler_transform_)
#define position_texture_transform (spawn_params_buffer[g_system_index].position_sampler_transform_)
#define velocity_texture_transform (spawn_params_buffer[g_system_index].velocity_sampler_transform_)
#define spawn_velocity_normalize (spawn_params_buffer[g_system_index].spawn_velocity_normalize_)
#define position_in_local_space (spawn_params_buffer[g_system_index].position_in_local_space_)
#define velocity_in_local_space (spawn_params_buffer[g_system_index].velocity_in_local_space_)
#define spawn_position (spawn_params_buffer[g_system_index].position_)
#define spawn_forward (spawn_params_buffer[g_system_index].forward_)
#define spawn_up (spawn_params_buffer[g_system_index].up_)
";

/// Reach's five shaders for Cortana on the HUD, left over from Halo 3. They take
/// their constants from `hlsl_constant_mapping`, all of which Reach put in a
/// comment, so they compile neither here nor with the game's own compiler.
/// - `g_exposure` is in Reach's `hlsl_constant_globals`, which its other HUD
///   shaders include in that place.
/// - `CHUDCortanaPS` is the block of Halo 3's and ODST's `chud_registers`
///   (equal in both), which Reach's `chud_registers` has dropped.
///
/// Nothing proves this one: Reach ships no compiled version of the five, and no
/// tag names them.
const CORTANA_CONSTANTS: &str = r#"
#include "hlsl_constant_globals.fx"
CBUFFER_BEGIN(CHUDCortanaPS)
    CBUFFER_CONST(CHUDCortanaPS, float4, cortana_back_colormix_result, k_ps_cortana_back_colormix_result)
    CBUFFER_CONST(CHUDCortanaPS, float4, cortana_back_hsv_result, k_ps_cortana_back_hsv_result)
    CBUFFER_CONST(CHUDCortanaPS, float4, cortana_texcam_colormix_result, k_ps_cortana_texcam_colormix_result)
    CBUFFER_CONST(CHUDCortanaPS, float4, cortana_comp_solarize_inmix, k_ps_cortana_comp_solarize_inmix)
    CBUFFER_CONST(CHUDCortanaPS, float4, cortana_comp_solarize_outmix, k_ps_cortana_comp_solarize_outmix)
    CBUFFER_CONST(CHUDCortanaPS, float4, cortana_comp_solarize_result, k_ps_cortana_comp_solarize_result)
    CBUFFER_CONST(CHUDCortanaPS, float4, cortana_comp_doubling_inmix, k_ps_cortana_comp_doubling_inmix)
    CBUFFER_CONST(CHUDCortanaPS, float4, cortana_comp_doubling_outmix, k_ps_cortana_comp_doubling_outmix)
    CBUFFER_CONST(CHUDCortanaPS, float4, cortana_comp_doubling_result, k_ps_cortana_comp_doubling_result)
    CBUFFER_CONST(CHUDCortanaPS, float4, cortana_comp_colorize_inmix, k_ps_cortana_comp_colorize_inmix)
    CBUFFER_CONST(CHUDCortanaPS, float4, cortana_comp_colorize_outmix, k_ps_cortana_comp_colorize_outmix)
    CBUFFER_CONST(CHUDCortanaPS, float4, cortana_comp_colorize_result, k_ps_cortana_comp_colorize_result)
    CBUFFER_CONST(CHUDCortanaPS, float4, cortana_texcam_bloom_inmix, k_ps_cortana_texcam_bloom_inmix)
    CBUFFER_CONST(CHUDCortanaPS, float4, cortana_texcam_bloom_outmix, k_ps_cortana_texcam_bloom_outmix)
    CBUFFER_CONST(CHUDCortanaPS, float4, cortana_texcam_bloom_result, k_ps_cortana_texcam_bloom_result)
    CBUFFER_CONST(CHUDCortanaPS, float4, cortana_vignette_data, k_ps_cortana_vignette_data)
CBUFFER_END
"#;

static MISSING_HEADERS: &[MissingHeader] = &[
    // Reach's `decorators.hlsl` includes this header, which the include rule
    // cuts to `decorators\decorators`: the decorator source itself. No kit has
    // it. It only sets the alpha test, and Reach's compiled decorator shaders
    // clip at 0.5.
    MissingHeader {
        dialect: Gen3Dialect::Reach,
        file: "decorators\\decorators.h",
        includer: "",
        text: "#define k_decorator_alpha_test_threshold 0.5f\n",
    },
    // The kit's rain shaders include a header it does not ship.
    MissingHeader {
        dialect: Gen3Dialect::Reach,
        file: "weather\\rain_registers.h",
        includer: "",
        text: RAIN_REGISTERS,
    },
    MissingHeader {
        dialect: Gen3Dialect::Reach,
        file: "effects\\cheap_particle_system_registers.h",
        includer: "",
        text: CHEAP_PARTICLE_REGISTERS,
    },
    MissingHeader {
        dialect: Gen3Dialect::Reach,
        file: "hlsl_constant_mapping.fx",
        includer: "shaders\\chud\\chud_cortana_",
        text: CORTANA_CONSTANTS,
    },
];

/// The text for an `#include` in the tag `includer` that no kit has a file for,
/// or only an emptied one.
pub(super) fn whole_file(dialect: Gen3Dialect, name: &str, includer: &str) -> Option<&'static str> {
    let name = name.replace('/', "\\");
    let is_it = |header: &&MissingHeader| {
        let begins = includer.get(..header.includer.len()).is_some_and(|start| start.eq_ignore_ascii_case(header.includer));
        header.dialect == dialect && header.file.eq_ignore_ascii_case(&name) && begins
    };
    MISSING_HEADERS.iter().find(is_it).map(|header| header.text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_header_no_kit_has_goes_by_the_name_in_the_include() {
        assert!(whole_file(Gen3Dialect::Reach, "decorators/decorators.h", "").is_some());
        assert!(whole_file(Gen3Dialect::Reach, "decorators\\decorators.hlsl", "").is_none());
        assert!(whole_file(Gen3Dialect::Halo3, "decorators\\decorators.h", "").is_none());
        assert!(whole_file(Gen3Dialect::Reach, "weather\\rain_registers.h", "").is_some());
        assert!(whole_file(Gen3Dialect::Reach, "weather\\rain_registers.hlsl", "").is_none());
        assert!(whole_file(Gen3Dialect::Reach, "effects\\cheap_particle_system_registers.h", "").is_some());
    }

    /// Reach's skin includes the same emptied header, and lacks nothing.
    #[test]
    fn the_emptied_header_is_filled_for_cortana_alone() {
        let of = |includer: &str| whole_file(Gen3Dialect::Reach, "hlsl_constant_mapping.fx", includer);
        assert!(of("shaders\\chud\\chud_cortana_composite").is_some_and(|text| text.contains("cortana_back_colormix_result")));
        assert!(of("shaders\\templated\\materials\\skin").is_none());
        assert!(whole_file(Gen3Dialect::Halo3, "hlsl_constant_mapping.fx", "shaders\\chud_cortana_composite_hlsl").is_none());
    }
}

#[cfg(test)]
#[path = "source_patches_compiled_tests.rs"]
mod compiled_tests;
