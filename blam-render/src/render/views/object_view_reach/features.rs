//! Reach's object features on the wgpu renderer (SW-RE, SW-REb): the GL
//! preview's self shadow, the object's lights (inline and screen space), its
//! particle systems and the bloom,
//! as stages added to [`reach_object_frame`] and what they hand the
//! materials. The GL preview's Reach object path (`reach::render::ReachGame`
//! over `gen3::render`) stays the pixel oracle; each feature has its own gate
//! against it (the `gate` module below).
//!
//! In the GL order (`Gen3State::draw`):
//!
//! - **Self shadow** (`ReachGame::self_shadow` → `draw_shadow`,
//!   `render_fullscreen_shadow_buffer`), between the albedo decals and the
//!   static lighting: the casters' depth from the light (`shadow_casters`:
//!   opaque, non-decal materials with a `shadow_generate` pass, drawn with
//!   the model's biases, back faces culled unless the preview shows them),
//!   the mask cleared to (1, 0.5, 0.5, 1) (`setup_targets_shadow_mask`), then
//!   `shadow_apply` (`reach/shaders/shadow_apply.frag`, ported to WGSL here)
//!   over the screen with the min blend into red and alpha. The camera is
//!   `ReachShadowCamera` over the preview's bounds, its size on screen the
//!   GL preview's `shadow_camera`. The static and transparent passes then
//!   read the mask (`lit_values`: `shadow_mask_enabled` 1 and the mask at
//!   `shadow_mask_texture`; [`ReachObjectScene::bake_with`]). The map is one
//!   target of the largest side the GL preview makes (1024: 512 doubled by
//!   MCC's high quality); a smaller map is drawn into its corner square by
//!   [`sub_square`] (the same texels at the same places) and read clamped to
//!   that square, as the GL preview's own map of that side is.
//! - **Inline lights** (`ReachGame::inline_lights`,
//!   `build_simple_light_draw_list`): the frame's `Inline` lights' rows
//!   (`reach::lights::inline_rows`) as `simple_light_count` and
//!   `simple_lights` (`ReachPassHooks`).
//! - **Screen-space lights** (`ReachGame::screen_lights`,
//!   `draw_screen_lights`), after the static lighting: each `Screenspace`
//!   light (the object's cheap lights first, then its `light`s, as
//!   `frame_lights_of` orders them) whose combo pass the kit has, added into
//!   the accumulation through the level's port of `light_apply_base.hlsl`
//!   ([`crate::render::render_lights_reach::light_apply_source`]); its colour exposed as the GL
//!   preview's `screen_light_exposure` (a tag light `g_exposure.r`, a cheap
//!   light the exposure whole), faded by its `near fading distance`. A
//!   frustum's axes and its tangent and aspect are recovered from the
//!   `light_rotation` rows the GL preview hands its pass
//!   ([`object_screen_light`]).
//! - **Particles** (`Gen3State::draw_sprites(Rest)`, after the transparents
//!   and the shield, before the bloom): the object's particle systems as one
//!   set through the effects layer ([`ObjectParticles`], the stage
//!   `next::effects::layer::particle_stage`).
//! - **Bloom** (`ReachGame::bloom`, `reach::bloom::ReachBloom`), after the
//!   transparents: the level's bloom without the level exposure meter
//!   (the GL preview's defaults): above 720 lines
//!   (landscape) or 1152 columns (portrait) the fixed levels (288×180,
//!   72×45, 18×11); below, the GL preview's low path (the frame halved into
//!   `accum_LDR_temp`, the curve straight into `aux_small`, the levels the
//!   frame divided by 4, 16 and 64). The composite adds its last level
//!   ([`reach_bloomed_composite_stage`]).
//!
//! What differs from the GL preview, or is not ported:
//!
//! - The low resolution bloom is checked against the GL chain's sizes and
//!   order (`level_frame`'s `a_small_frame_takes_the_low_resolution_bloom`)
//!   but not by pixels: the GL shot harness draws at one size (1000×760, the
//!   high path) (`[not matched: no gate below 720 lines]`).
//! - The shadow's casters draw the vertex stage of their albedo pass (the
//!   same skinned transform), with no fragment stage: a `shadow_generate`
//!   pass that clips by an alpha test would cut holes the map here does not.
//! - The model's `shadow slope scale bias` is the engine's: `model_postprocess`
//!   (X `0x831E9CF8`, MCC reach_tag_test `0x140283E60`) turns it from degrees
//!   to radians (81° → 1.414), and a slope of 0 takes (0.002, 1.414). The GL
//!   preview's `reach_shadow_caster` handed the raw 81 over until SW-REb fixed
//!   it there (both paths read that one function).
//! - **Shield impact** (S2-RE, [`crate::render::render_objects_reach::shield_impact`]): its stage after
//!   the camo, before the particles.
//! - **Area screen effects** (S2-RE, [`crate::render::screen_postprocess_reach`]): their
//!   settings sampled each frame expose every pass, and the composite that
//!   reads them (with its noise) takes the fixed composite's place.
//! - **PRT** (S2-RE) is the scene's: `object_frame::reach_object_scene`.
//! - Not ported (`notes-s2-re.md` gives each one's plan): the camo's bloom
//!   source, the object's sprites other than its particle systems
//!   (antennas, cheap emitters, flares, light volumes, strips), frame-end
//!   screen shaders and the screen blur (`finish_picture`), and re-render
//!   lights (no kit object light uses them; the GL preview draws none
//!   either).

use std::sync::{Arc, Mutex, PoisonError};

use crate::render::screen_postprocess_reach::BLOOM_RESULT;
use crate::render::screen_postprocess_reach::ReachBloomChain;
use crate::render::screen_postprocess_reach::ReachBloomSettings;
use crate::render::screen_postprocess_reach::bloom_targets_at;
use crate::render::screen_postprocess_reach::object_bloom_chain_at;
use crate::render::render_lights_reach::LIGHT;
use crate::render::render_lights_reach::REACH_LIGHT;
use crate::render::render_lights_reach::ReachScreenLight;
use crate::render::render_lights_reach::light_apply_source;
use crate::render::render_lights_reach::light_state;
use crate::render::render_lights_reach::screen_triangle;
use crate::render_methods::render_method_submit_reach::CAMO;
use crate::render_methods::render_method_submit_reach::OBJECT_SHADOW_GENERATE;
use crate::render::render_lens_flares_reach::ReachObjectFlares;
use crate::render::views::object_view_reach::ObjectFrameGlobals;
use crate::render::views::object_view_reach::ReachCompositeSettings;
use crate::render::views::object_view_reach::ReachObjectScene;
use crate::render::views::object_view_reach::reach_bloomed_composite_stage;
use crate::render::views::object_view_reach::reach_composite_stage;
use crate::render::views::object_view_reach::reach_object_frame;
use crate::render::screen_postprocess_reach::ReachObjectPost;
use crate::render::screen_postprocess_reach::ObjectScreen;
use crate::render::screen_postprocess_reach::screen_composite_stage;
use crate::render::render_objects_reach::shield_impact::shield_stage;
use crate::render::render_objects_reach::shield_impact::shows_reach_shield;
use crate::gpu_particle::light_volume_gpu_reach::ReachObjectSprites;
use crate::gpu_particle::light_volume_gpu_reach::SpriteKinds;
use crate::gpu_particle::light_volume_gpu_reach::has_object_sprites;
use crate::render::render_lightmap_shadows_reach::DRAW_HEADER_WGSL;
use crate::render::render_lightmap_shadows_reach::MAP_FORMAT;
use crate::render::render_lightmap_shadows_reach::MAP_SIDE;
use crate::render::render_lightmap_shadows_reach::RECORDS_WGSL;
use crate::render::render_lightmap_shadows_reach::block;
use crate::render::render_lightmap_shadows_reach::mat4_floats;
use crate::render::render_lightmap_shadows_reach::wgsl_stage;
use blam_sim::render::render_view::DEPTH_UNITS;
use blam_sim::camera::orbiting_camera::eye_position;
use blam_sim::camera::orbiting_camera::unrotate_view_vector;
use blam_sim::models::model_features::paths::{PARTICLES, REACH_CHEAP_LIGHTS, REACH_LIGHTS};
use blam_sim::effects::effects::EffectOnsets;
use crate::render::render::ModelGpuFrame;
use blam_sim::effects::screen_effect::Gen3ScreenSettings;
use blam_sim::render::render_exposure::stops_exposure;
use crate::rasterizer::hlsl_constant_mapping_gen3::view_projection;
use crate::render::render_lights_reach::screen_to_relative_world;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use blam_sim::render::render_view::View;
use blam_sim::render::render_view::{DepthConvention, Mat4};
use crate::effects::effects::EffectsLayer;
use crate::effects::effects::particle_stage;
use crate::render::views::object_view::features::halo3_object_particles;
use crate::render::render_lightmap_shadows::invert4;
use crate::render::views::render_object_view::FramePass;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_render_targets::DEPTH_CLEAR;
use crate::rasterizer::rasterizer_states::DepthBiasKey;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_states::VertexLayoutId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_instance::PickId;
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::ClearValues;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::FrameDesc;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::StageView;
use crate::render::render_stages::TargetDesc;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::TargetSet;
use blam_sim::objects::object_lights_reach::ReachLightMethod;
use blam_sim::objects::object_lights_reach::ReachLitLight;
use blam_sim::objects::object_lights_reach::inline_rows;
use blam_sim::render::render_lightmap_shadows_reach::ReachShadowCamera;
use blam_sim::render::render_lightmap_shadows_reach::ReachShadowFilter;
use blam_sim::render::render_lightmap_shadows_reach::hull_planes;
use blam_tags::math::real_math::length;

/// The object's own instance in a [`ReachObjectScene`].
const OBJECT_INSTANCE: u32 = 0;

/// The self shadow's mask (`RGBA8`, the GL preview's `extra` surface).
pub const SHADOW_MASK: TargetRef = TargetRef::Frame(2);
/// The self shadow's map (`Depth32Float`, [`OBJECT_MAP_SIDE`] square).
pub const SHADOW_MAP: TargetRef = TargetRef::Frame(3);
/// The largest map the GL preview makes: `compute_shadow_resolution_pixels`'
/// 512 doubled by MCC's high quality (`reach::shadow::ReachShadowCamera`).
pub const OBJECT_MAP_SIDE: u32 = MAP_SIDE;
/// `setup_targets_shadow_mask`'s clear, as `draw_shadow` hands it.
pub const MASK_CLEAR: [f64; 4] = [1.0, 0.5, 0.5, 1.0];
/// The shadow apply's entry (its full-screen triangle's only pass).
pub const SHADOW_APPLY: EntryName = EntryName("reach_object_shadow_apply");
/// The tag of the shadow apply's triangle.
pub const SHADOW_APPLY_TAG: DrawableTags = DrawableTags::SHADOW_VOLUME;

/// The casters' depth pass (`generate_shadow_depth`): depth tested and
/// written, no colour, back faces culled unless the preview shows both, the
/// GL preview's `polygon_offset(slope, depth × 2^24)` negated for the
/// reversed depth (as the level's `shadow_generate_state`).
pub fn object_shadow_generate_state(depth_bias: f32, slope_bias: f32, show_backfaces: bool) -> PassState {
    let cull = if show_backfaces { CullKey::NONE } else { CullKey::BACK };
    PassState { depth_write: true, cull, bias: DepthBiasKey::new(-(depth_bias * DEPTH_UNITS) as i32, -slope_bias), ..PassState::default() }
}

/// The apply's state (`draw_shadow_apply`): min blend, red and alpha only, no
/// depth, nothing culled.
pub fn object_shadow_apply_state() -> PassState {
    let min = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Min };
    let mut state = PassState { depth_write: false, cull: CullKey::NONE, ..PassState::blended(BlendKey::new(Some(wgpu::BlendState { color: min, alpha: min }))) };
    state.write_mask = [(wgpu::ColorWrites::RED | wgpu::ColorWrites::ALPHA).bits() as u8, 0, 0, 0];
    state
}

/// The GL preview's `ReachGame::shadow_camera`: the light's camera over the
/// preview's bounding sphere, its size on screen (`render_projection_sphere_
/// diameter_in_pixels`) across `viewport`'s height at the sphere's depth.
pub fn object_shadow_camera(frame: &ModelGpuFrame, viewport: [i32; 2]) -> ReachShadowCamera {
    let (low, high) = (frame.preview.bounds_min, frame.preview.bounds_max);
    let center: [f32; 3] = std::array::from_fn(|axis| (low[axis] + high[axis]) * 0.5);
    let radius = (0..3).map(|axis| (high[axis] - center[axis]).powi(2)).sum::<f32>().sqrt();
    let camera = &frame.camera;
    let forward = unrotate_view_vector(camera.yaw, camera.pitch, [0.0, 1.0, 0.0]);
    let ahead = (0..3).map(|axis| (center[axis] - camera.center[axis]) * forward[axis]).sum::<f32>() * camera.scale;
    let w = (1.0 + ahead * camera.perspective).max(0.1);
    let diameter = 2.0 * radius * camera.scale * camera.clip_scale[1] * viewport[1] as f32 * 0.5 / w;
    let direction = crate::render::lighting_interface_reach::reach_shadow_direction(frame);
    ReachShadowCamera::new(direction, center, radius, diameter)
}

/// `view_projection` (column major, as `ReachShadowCamera` rows it) drawn
/// into the corner square of `side` texels of an [`OBJECT_MAP_SIDE`] target:
/// clip x and y scaled by `a = side / OBJECT_MAP_SIDE` toward −1, so texel
/// `i` of the square takes what texel `i` of a map of `side` would.
pub fn sub_square(view_projection: &[f32; 16], side: u32) -> [f32; 16] {
    let a = side.clamp(1, OBJECT_MAP_SIDE) as f32 / OBJECT_MAP_SIDE as f32;
    let mut out = *view_projection;
    for column in 0..4 {
        let w = view_projection[column * 4 + 3];
        for row in 0..2 {
            out[column * 4 + row] = a * view_projection[column * 4 + row] + (a - 1.0) * w;
        }
    }
    out
}

/// What the apply reads for one frame.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct ApplyValues {
    /// `screen_to_world` (`Gen3State::shadow_screen_to_world`), rows.
    screen_to_world: [[f32; 4]; 4],
    /// The map's `View_Projection` as the GL preview reads it (its own side).
    shadow_view_projection: [f32; 16],
    center: [f32; 3],
    left: [f32; 3],
    up: [f32; 3],
    direction: [f32; 3],
    half_depth: f32,
    radius: f32,
    filter: f32,
    side: f32,
    alpha: f32,
}

impl ApplyValues {
    /// The block after the header, in the WGSL `Draw`'s order.
    fn floats(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(32 + 24 + 56);
        // WGSL matrices are column major; the GL preview uploads these rows
        // transposed.
        out.extend((0..16).map(|i| self.screen_to_world[i % 4][i / 4]));
        out.extend_from_slice(&self.shadow_view_projection);
        for v in [self.center, self.left, self.up, self.direction] {
            out.extend([v[0], v[1], v[2], 0.0]);
        }
        out.extend([self.half_depth, self.radius, self.filter, self.side]);
        let texel = 1.0 / self.side.max(1.0);
        out.extend([-texel, texel, self.alpha, 0.0]);
        out.extend_from_slice(hull_planes().as_flattened());
        out
    }
}

/// The apply's members after the header.
const APPLY_MEMBERS: &str = r"    screen_to_world: mat4x4<f32>,
    shadow_view_proj: mat4x4<f32>,
    hull_center: vec4<f32>,
    hull_left: vec4<f32>,
    hull_up: vec4<f32>,
    shadow_direction: vec4<f32>,
    // x: half the box's depth, y: its half width, z: the filter (0 point,
    // 1 bilinear, 2 fancy), w: the map's side in texels.
    scale: vec4<f32>,
    // xy: texel_offset, z: shadow_alpha.
    extra: vec4<f32>,
    hull_planes: array<vec4<f32>, 14>,
};
@group(0) @binding(0) var<uniform> draw: Draw;
@group(1) @binding(0) var zbuffer: texture_2d<f32>;
@group(1) @binding(2) var normal_buffer: texture_2d<f32>;
@group(1) @binding(4) var shadow_map: texture_2d<f32>;
";

/// `shadow_apply.frag` in WGSL. A wgpu pixel is the GL preview's
/// `gl_FragCoord` at the same place (both pictures keep row 0 where the
/// translated passes' flipped y puts it); the scene depth and the map hold
/// reversed depth, `1 − ` the GL preview's.
const APPLY_BODY: &str = r"
struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) fade: f32,
};

@vertex
fn vs_apply(@location(0) position: vec3<f32>, @builtin(instance_index) i: u32) -> VsOut {
    var out: VsOut;
    out.clip = vec4<f32>(position.xy, 0.0, 1.0);
    out.fade = records[i].fade.x;
    return out;
}

// The map clamped and point sampled (`sub_140847650`), within its square.
fn map_at(uv: vec2<f32>, offset: vec2<f32>) -> f32 {
    let side = draw.scale.w;
    let t = clamp(floor(uv * side + offset), vec2<f32>(0.0), vec2<f32>(side - 1.0));
    return 1.0 - textureLoad(shadow_map, vec2<i32>(t), 0).r;
}

// GLSL's `step(z, stored)`.
fn lit(z: f32, stored: f32) -> f32 {
    return select(0.0, 1.0, stored >= z);
}

// `sample_percentage_closer_PCF_3x3_block` with `BILINEAR_SHADOWS`.
fn bilinear(uv: vec2<f32>, z: f32) -> f32 {
    let b = fract(uv * draw.scale.w);
    let c = vec2<f32>(1.0) - b;
    let sum = c.x * c.y * lit(z, map_at(uv, vec2<f32>(-1.0, -1.0)))
        + c.y * lit(z, map_at(uv, vec2<f32>(0.0, -1.0)))
        + b.x * c.y * lit(z, map_at(uv, vec2<f32>(1.0, -1.0)))
        + c.x * lit(z, map_at(uv, vec2<f32>(-1.0, 0.0)))
        + lit(z, map_at(uv, vec2<f32>(0.0, 0.0)))
        + b.x * lit(z, map_at(uv, vec2<f32>(1.0, 0.0)))
        + c.x * b.y * lit(z, map_at(uv, vec2<f32>(-1.0, 1.0)))
        + b.y * lit(z, map_at(uv, vec2<f32>(0.0, 1.0)))
        + b.x * b.y * lit(z, map_at(uv, vec2<f32>(1.0, 1.0)));
    return sum / 4.0;
}

// `sample_percentage_closer_PCF_5x5_block_predicated`: 4×4 points, a 3×3
// bilinear.
fn fancy(uv: vec2<f32>, z: f32) -> f32 {
    let b = fract(uv * draw.scale.w + vec2<f32>(0.5));
    let c = vec2<f32>(1.0) - b;
    var offsets = array<f32, 4>(-1.5, -0.5, 0.5, 1.5);
    var columns = array<f32, 4>(c.x, 1.0, 1.0, b.x);
    var rows = array<f32, 4>(c.y, 1.0, 1.0, b.y);
    var sum = 0.0;
    for (var row = 0; row < 4; row = row + 1) {
        for (var column = 0; column < 4; column = column + 1) {
            sum = sum + columns[column] * rows[row] * lit(z, map_at(uv, vec2<f32>(offsets[column], offsets[row])));
        }
    }
    return sum / 9.0;
}

@fragment
fn fs_apply(i: VsOut) -> @location(0) vec4<f32> {
    let pix = vec2<i32>(i.clip.xy);
    let stored = textureLoad(zbuffer, pix, 0).r;
    if (stored <= 0.0) {
        discard;
    }
    var world = draw.screen_to_world * vec4<f32>(i.clip.xy, 1.0 - stored, 1.0);
    world = world / world.w;
    let offset = world.xyz - draw.hull_center.xyz;
    let hull = vec3<f32>(
        dot(offset, draw.shadow_direction.xyz) / draw.scale.x,
        dot(offset, draw.hull_left.xyz) / draw.scale.y,
        dot(offset, draw.hull_up.xyz) / draw.scale.y
    );
    for (var face = 0; face < 14; face = face + 1) {
        let plane = draw.hull_planes[face];
        if (dot(plane.xyz, hull) > plane.w) {
            discard;
        }
    }
    let clip = draw.shadow_view_proj * vec4<f32>(world.xyz, 1.0);
    // The map was drawn half a texel over; the apply reads it without.
    let uv = (clip.xy - draw.extra.xy) * 0.5 + vec2<f32>(0.5);
    let z = clip.z * 0.5 + 0.5;
    let normal = textureLoad(normal_buffer, pix, 0).xyz * 2.0 - vec3<f32>(1.0);
    let cosine = dot(normal, -draw.shadow_direction.xyz);
    var falloff = clamp(z * 2.0 - 1.0, 0.0, 1.0);
    falloff = falloff * falloff;
    let darkness = draw.extra.z * i.fade * (1.0 - falloff * falloff) * clamp(0.65 + cosine * 5.0, 0.0, 1.0);
    var darken = 1.0;
    if (darkness > 0.001) {
        var closer = 0.0;
        if (draw.scale.z > 1.5) {
            closer = fancy(uv, z);
        } else if (draw.scale.z > 0.5) {
            closer = bilinear(uv, z);
        } else {
            closer = lit(z, map_at(uv, vec2<f32>(0.0)));
        }
        darken = clamp(1.01 - darkness + closer * darkness, 0.0, 1.0);
        darken = darken * darken;
    }
    // `CHANNEL_TRANSFORM` with no level: (1, 1, 0.2, 1).
    return vec4<f32>(darken, 0.0, 0.0, darken) + vec4<f32>(0.2, 0.2, 0.2, 1.0);
}
";

/// The apply's whole WGSL source.
pub fn object_shadow_apply_source() -> String {
    format!("struct Draw {{\n{DRAW_HEADER_WGSL}{APPLY_MEMBERS}{RECORDS_WGSL}{APPLY_BODY}")
}

/// The apply's pass over the screen.
pub struct ObjectShadowApply {
    values: Mutex<Option<ApplyValues>>,
    layout: VertexLayoutId,
    vertex: ShaderStage,
    fragment: ShaderStage,
}

impl MaterialPasses for ObjectShadowApply {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == SHADOW_APPLY).then(|| PassRef { vertex: self.vertex.id(), fragment: Some(self.fragment.id()), layout: self.layout, interface: None, state: object_shadow_apply_state() })
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.vertex, &self.fragment].into_iter().find(|stage| stage.id() == id).cloned()
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        let _ = entry;
        let point = SamplerState::point_clamp();
        vec![MaterialTexture::frame(TargetRef::Depth, point), MaterialTexture::frame(TargetRef::Frame(1), point), MaterialTexture::frame(SHADOW_MAP, point)]
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let _ = (entry, draw);
        let values = self.values.lock().unwrap_or_else(PoisonError::into_inner).unwrap_or_default();
        block(&values.floats())
    }
}

/// A full-screen triangle drawn by one material in `scene`, tagged `tags`:
/// its instance.
fn push_triangle(scene: &mut Scene, passes: Arc<dyn MaterialPasses>, tags: DrawableTags) -> u32 {
    let material = MaterialId(scene.materials.len() as u32);
    scene.materials.push(MaterialEntry { passes });
    scene.meshes.push(MeshEntry { desc: screen_triangle(material) });
    scene.instances.push(Instance {
        mesh: MeshId((scene.meshes.len() - 1) as u32),
        transform: IDENTITY_TRANSFORM,
        lighting: InstanceLighting::None,
        cubemap: None,
        fade: FadeRange::default(),
        cluster: None,
        tags,
        pick: PickId::NONE,
    });
    (scene.instances.len() - 1) as u32
}

/// The object's self shadow in its scene.
pub struct ObjectShadow {
    apply: Arc<ObjectShadowApply>,
    /// The apply's triangle.
    pub instance: u32,
}

impl ObjectShadow {
    /// The apply's triangle in `built`'s scene and every material reading
    /// the mask, if any material casts.
    pub fn build(built: &mut ReachObjectScene) -> Option<Self> {
        if !built.materials.iter().any(|(_, material)| material.casts_object_shadow()) {
            return None;
        }
        let source: Arc<str> = Arc::from(object_shadow_apply_source());
        let layout = screen_triangle(MaterialId(0)).layout.id();
        let apply = Arc::new(ObjectShadowApply {
            values: Mutex::new(None),
            layout,
            vertex: wgsl_stage("reach object shadow apply", &source, "vs_apply"),
            fragment: wgsl_stage("reach object shadow apply", &source, "fs_apply"),
        });
        let instance = push_triangle(&mut built.scene, apply.clone(), SHADOW_APPLY_TAG);
        for (_, material) in &built.materials {
            material.set_shadow_mask(Some(SHADOW_MASK));
        }
        Some(Self { apply, instance })
    }

    /// This frame's camera, for a frame of `size`: the casters' map
    /// projection ([`sub_square`]d), or none when the frame draws no shadow
    /// (`frame.self_shadow` off, the object no caster, or a view the apply
    /// cannot undo).
    pub fn update(&self, frame: &ModelGpuFrame, size: [u32; 2]) -> Option<[f32; 16]> {
        let made = Self::values(frame, size);
        *self.apply.values.lock().unwrap_or_else(PoisonError::into_inner) = made.map(|(values, _)| values);
        made.map(|(_, map)| map)
    }

    fn values(frame: &ModelGpuFrame, size: [u32; 2]) -> Option<(ApplyValues, [f32; 16])> {
        if !frame.self_shadow {
            return None;
        }
        frame.preview.reach.shadow_caster?;
        let viewport = size.map(|side| side as i32);
        let camera = object_shadow_camera(frame, viewport);
        let screen_to_world = screen_to_relative_world(&view_projection(&frame.camera), viewport, [0.0; 3])?;
        let filter = match camera.filter() {
            ReachShadowFilter::Point => 0.0,
            ReachShadowFilter::Bilinear => 1.0,
            ReachShadowFilter::Fancy => 2.0,
        };
        let side = (camera.pixels.max(1) as u32).min(OBJECT_MAP_SIDE);
        let values = ApplyValues {
            screen_to_world,
            shadow_view_projection: camera.view_projection,
            center: camera.center,
            left: camera.left,
            up: camera.up,
            direction: camera.direction,
            half_depth: camera.half_depth,
            radius: camera.radius,
            filter,
            side: side as f32,
            // `compute_lod_and_alpha`'s fade: full inside the preview's framing.
            alpha: 1.0,
        };
        Some((values, sub_square(&camera.view_projection, side)))
    }
}

/// One screen-space light's pass: the level's `light_apply_base.hlsl`
/// port, reading the light this frame set.
pub struct ObjectScreenLight {
    light: Mutex<Option<ReachScreenLight>>,
    camera: Arc<Mutex<LightCamera>>,
    layout: VertexLayoutId,
    vertex: ShaderStage,
    fragment: ShaderStage,
}

/// What every light's pass reads of the camera: the inverse `world_at`
/// takes (the GL preview's view projection, its depth negated as the
/// header's `GlFixup` reads it back) and the eye.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct LightCamera {
    inverse: Mat4,
    eye: [f32; 3],
}

/// The block `light_apply_source` reads after the header (the level's
/// `ReachLightMaterial::values`, the exposure folded into the colour).
fn light_values(light: &ReachScreenLight, camera: &LightCamera) -> Vec<f32> {
    let mut values: Vec<f32> = mat4_floats(&camera.inverse).collect();
    let v4 = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w];
    let (tan, aspect, frustum) = light.frustum.map_or((1.0, 1.0, 0.0), |[tan, aspect]| (tan, aspect, 1.0));
    for row in [
        v4(light.position, light.attenuation[0]),
        v4(light.forward, light.attenuation[1]),
        v4(light.left, light.attenuation[2]),
        v4(light.up, light.attenuation[3]),
        v4(light.color, light.power),
        [tan, aspect, frustum, if light.specular { 1.0 } else { 0.0 }],
        v4(camera.eye, 1.0),
        // `light_rect` projects a world-space box forward. `world_at` can round
        // a pixel outside that projection back into the light, even with the
        // helper's one-pixel pad and the oversized triangle's extra coverage.
        crate::render::render_lights_reach::FULL_SCREEN_RECT,
    ] {
        values.extend(row);
    }
    values
}

impl MaterialPasses for ObjectScreenLight {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == LIGHT).then(|| PassRef { vertex: self.vertex.id(), fragment: Some(self.fragment.id()), layout: self.layout, interface: None, state: light_state() })
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.vertex, &self.fragment].into_iter().find(|stage| stage.id() == id).cloned()
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        let _ = entry;
        let point = SamplerState::point_clamp();
        vec![MaterialTexture::frame(TargetRef::Depth, point), MaterialTexture::frame(TargetRef::Frame(0), point), MaterialTexture::frame(TargetRef::Frame(1), point)]
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let _ = (entry, draw);
        let camera = *self.camera.lock().unwrap_or_else(PoisonError::into_inner);
        let light = self.light.lock().unwrap_or_else(PoisonError::into_inner).clone();
        light.map_or_else(Vec::new, |light| block(&light_values(&light, &camera)))
    }
}

/// `light` as the level's screen light pass takes it, its colour times
/// `exposure`: placed at its volume's origin (a frustum's apex) with the
/// GL preview's `light_attenuation`. A frustum's `light_rotation` rows are
/// `½(f − up·cot/h)` and `½(f − left·cot)` (`ReachLight::lit`), so `f − 2·row`
/// gives each axis scaled: `left·cot` and `up·cot/h`, whence the half angle's
/// tangent `1/cot` and the aspect on up `h`. A degenerate frustum draws as a
/// sphere.
pub fn object_screen_light(light: &ReachLitLight, exposure: f32) -> ReachScreenLight {
    let forward = light.forward;
    let [first, second, _] = light.rotation;
    let mut axes = (second, first, None);
    if light.frustum {
        let up: [f32; 3] = std::array::from_fn(|axis| forward[axis] - 2.0 * first[axis]);
        let left: [f32; 3] = std::array::from_fn(|axis| forward[axis] - 2.0 * second[axis]);
        let (cot, up_length) = (length(left), length(up));
        if cot > 1e-6 && up_length > 1e-6 {
            axes = (left.map(|v| v / cot), up.map(|v| v / up_length), Some([1.0 / cot, cot / up_length]));
        }
    }
    let (left, up, frustum) = axes;
    ReachScreenLight {
        bsp: 0,
        instance: 0,
        position: light.origin,
        forward,
        left,
        up,
        color: light.color.map(|channel| channel * exposure),
        specular: light.specular,
        fade_out: 0.0,
        fade_start: 0.0,
        attenuation: light.attenuation,
        power: light.falloff_power,
        frustum,
        near_fading: 0.0,
        owner: None,
        // The preview has no clusters.
        place: None,
        live: None,
    }
}

/// The GL preview's `near_fade`: 0 at the light, full past twice its `near
/// fading distance`.
fn near_fade(light: &ReachLitLight, eye: [f32; 3]) -> f32 {
    if light.near_fading <= 0.0 {
        return 1.0;
    }
    let distance = (0..3).map(|axis| (light.position[axis] - eye[axis]).powi(2)).sum::<f32>().sqrt();
    (distance / light.near_fading - 1.0).clamp(0.0, 1.0)
}

/// The GL preview's `screen_light_exposure`: a tag light takes
/// `g_exposure.r`, a cheap light the exposure whole.
pub fn screen_light_exposure(cheap: bool, stops: f32) -> f32 {
    let [scaled, _, whole, _] = stops_exposure(stops);
    if cheap { whole } else { scaled }
}

/// One frame's lights: the inline rows and each drawn screen light.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ObjectLightFrame {
    pub inline: Vec<[[f32; 4]; 5]>,
    /// Each drawn screen light's slot (cheap lights, then `light`s) and its
    /// near fade.
    pub screen: Vec<(usize, f32)>,
}

/// The object's lights in its scene: a screen light pass for each of its
/// cheap lights and `light`s (whichever of them light the screen this frame
/// draw), and the onsets the lights' ages count from.
pub struct ObjectLights {
    /// Per light slot (cheap lights, then `light`s), its pass and triangle.
    slots: Vec<(Arc<ObjectScreenLight>, u32)>,
    camera: Arc<Mutex<LightCamera>>,
    onsets: Mutex<EffectOnsets>,
}

impl ObjectLights {
    /// A pass and triangle per light of `frame`'s object in `built`'s
    /// scene, if it has any.
    pub fn build(built: &mut ReachObjectScene, frame: &ModelGpuFrame) -> Option<Self> {
        let count = frame.preview.reach.cheap_lights.len() + frame.preview.reach.lights.len();
        if count == 0 {
            return None;
        }
        let source: Arc<str> = Arc::from(light_apply_source());
        let layout = screen_triangle(MaterialId(0)).layout.id();
        let camera = Arc::new(Mutex::new(LightCamera::default()));
        let slots = (0..count)
            .map(|_| {
                let material = Arc::new(ObjectScreenLight {
                    light: Mutex::new(None),
                    camera: Arc::clone(&camera),
                    layout,
                    vertex: wgsl_stage("reach object screen light", &source, "vs_light"),
                    fragment: wgsl_stage("reach object screen light", &source, "fs_light"),
                });
                let instance = push_triangle(&mut built.scene, material.clone(), REACH_LIGHT);
                (material, instance)
            })
            .collect();
        Some(Self { slots, camera, onsets: Mutex::new(EffectOnsets::default()) })
    }

    /// Every light of the frame, lit (`frame_lights_of`): its cheap lights by
    /// render time, its `light`s by their age since their scale came on;
    /// each with its slot.
    fn lit(&self, frame: &ModelGpuFrame) -> (Vec<usize>, Vec<ReachLitLight>) {
        let bones = frame.bones.as_ref().map(|bones| bones.as_slice());
        let (mut slots, mut lit) = (Vec::new(), Vec::new());
        let cheap = &frame.preview.reach.cheap_lights;
        for (index, light) in cheap.iter().enumerate() {
            if !frame.shown.is(REACH_CHEAP_LIGHTS, index) {
                continue;
            }
            let values = frame.function_values_of_object(light.object);
            let colors = frame.change_colors_of_object(light.object);
            if let Some(made) = light.lit(values, &colors, bones, frame.time) {
                slots.push(index);
                lit.push(made);
            }
        }
        let mut onsets = self.onsets.lock().unwrap_or_else(PoisonError::into_inner);
        for (index, light) in frame.preview.reach.lights.iter().enumerate() {
            if !frame.shown.is(REACH_LIGHTS, index) {
                continue;
            }
            let values = frame.function_values_of_object(light.object);
            let colors = frame.change_colors_of_object(light.object);
            let onset = onsets.of(light.object, light.scale_name(), values, frame.time);
            if let Some(made) = light.lit(values, &colors, bones, frame.time - onset) {
                slots.push(cheap.len() + index);
                lit.push(made);
            }
        }
        (slots, lit)
    }

    /// This frame's lights, each screen light's pass set (exposed at
    /// `screen`'s stops) and the rest cleared.
    pub fn update(&self, frame: &ModelGpuFrame, screen: &Gen3ScreenSettings) -> ObjectLightFrame {
        let (slots, lit) = self.lit(frame);
        let mut out = ObjectLightFrame { inline: inline_rows(&lit), screen: Vec::new() };
        let eye = eye_position(&frame.camera);
        let camera = light_camera(&view_projection(&frame.camera), eye);
        *self.camera.lock().unwrap_or_else(PoisonError::into_inner) = camera.unwrap_or_default();
        let stops = screen.stops();
        let mut set: Vec<Option<ReachScreenLight>> = vec![None; self.slots.len()];
        for (slot, light) in slots.into_iter().zip(&lit) {
            if light.method != ReachLightMethod::Screenspace || camera.is_none() || slot >= set.len() {
                continue;
            }
            // `draw_screen_lights` skips a light whose combo pass the kit lacks.
            let combo = usize::from(light.frustum) + 2 * usize::from(light.specular);
            if frame.passes.reach_light_passes.get(combo).is_none_or(Option::is_none) {
                continue;
            }
            let fade = near_fade(light, eye);
            if fade <= 1e-4 {
                continue;
            }
            set[slot] = Some(object_screen_light(light, screen_light_exposure(light.cheap, stops)));
            out.screen.push((slot, fade));
        }
        for ((material, _), light) in self.slots.iter().zip(set) {
            *material.light.lock().unwrap_or_else(PoisonError::into_inner) = light;
        }
        out
    }

    /// The scene instances `frame`'s screen lights draw, with their fades.
    pub fn instances(&self, frame: &ObjectLightFrame) -> Vec<(u32, f32)> {
        frame.screen.iter().filter_map(|&(slot, fade)| self.slots.get(slot).map(|(_, instance)| (*instance, fade))).collect()
    }
}

/// The light passes' camera: the inverse of the GL preview's
/// `view_projection` (column major) with its depth row negated (`world_at`
/// reads `GlFixup` depth back as `2d − 1`, the GL preview's `−z`), and the
/// eye; none for a view that does not invert.
fn light_camera(view_projection: &[f32; 16], eye: [f32; 3]) -> Option<LightCamera> {
    let mut m: Mat4 = std::array::from_fn(|column| std::array::from_fn(|row| view_projection[column * 4 + row]));
    for column in &mut m {
        column[2] = -column[2];
    }
    invert4(&m).map(|inverse| LightCamera { inverse, eye })
}

/// `accum_LDR_temp` in the object frame (after the bloom levels): the low
/// resolution bloom's halved frame.
pub const BLOOM_TEMP: TargetRef = TargetRef::Frame(11);

/// A frame size on the bloom's high resolution path, for a frame built
/// without its size ([`ReachObjectFeatures::frame`]).
#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
pub const HIGH_RESOLUTION_FRAME: [u32; 2] = [1920, 1080];

/// The bloom of an object frame of one size: its chain (the level frame's,
/// on the GL preview's high or low resolution path by that size) and its
/// levels' targets.
#[derive(Debug, Clone)]
pub struct ObjectBloom {
    pub chain: ReachBloomChain,
    /// `Frame(5)` to `Frame(11)`: the six levels, then `accum_LDR_temp`.
    pub targets: Vec<TargetDesc>,
}

impl ObjectBloom {
    /// The bloom of an object frame of `size`.
    pub fn at(settings: &ReachBloomSettings, size: [u32; 2]) -> Self {
        Self { chain: object_bloom_chain_at(settings, size, BLOOM_TEMP), targets: bloom_targets_at(size) }
    }
}

/// What the object's camo hides (the GL preview's `behind`: the scene
/// framebuffer, cleared to the background, copied into an sRGB texture
/// before the object draws), cleared here to the background decoded:
/// `RGBA8` sRGB, so it holds the same bytes and reads back the same light.
pub const CAMO_BEHIND: TargetRef = TargetRef::Frame(12);

/// A frame target's place in [`FrameDesc::targets`]: `Frame(i)` is the
/// `i`th (where [`TargetRef::index`] counts the HDR, LDR and depth first).
fn frame_slot(target: TargetRef) -> usize {
    match target {
        TargetRef::Frame(index) => index as usize,
        other => panic!("{other:?} is not one of the frame's own targets"),
    }
}

/// sRGB's decode of one channel.
fn srgb_to_linear(channel: f32) -> f32 {
    if channel <= 0.040_45 { channel / 12.92 } else { ((channel + 0.055) / 1.055).powf(2.4) }
}

/// Which feature stages a Reach object frame carries.
#[derive(Debug, Clone, Default)]
pub struct ObjectFrameLayout {
    pub shadow: bool,
    pub lights: bool,
    /// The camo's stages ([`CAMO_BEHIND`]'s clear, the [`CAMO`] draw).
    pub camo: bool,
    /// The object's particle systems' stage (`EffectsLayer`).
    pub particles: bool,
    pub bloom: Option<ObjectBloom>,
    /// The shield impact's stage ([`shield_stage`]), after the camo.
    pub shield: bool,
    /// The area screen effects' composite ([`screen_composite_stage`]) in
    /// place of the fixed one.
    pub screen: bool,
}

/// The frame's targets: Halo 3's albedo and normal, the shadow's mask and
/// map (1×1 stand-ins without the shadow), a stand-in at `Frame(4)`, and the
/// bloom levels at the level frame's indices (`Frame(5)` to `Frame(10)`,
/// which the bloom stages name) and the low path's temp
/// ([`BLOOM_TEMP`]) with the bloom.
pub fn object_frame_targets(base: &[TargetDesc], layout: &ObjectFrameLayout) -> Vec<TargetDesc> {
    let stand_in = |name| TargetDesc { name, format: wgpu::TextureFormat::Rgba8Unorm, size: Some([1, 1]) };
    let mut targets: Vec<TargetDesc> = base.iter().take(2).cloned().collect();
    if layout.shadow {
        targets.push(TargetDesc { name: "reach object shadow mask", format: wgpu::TextureFormat::Rgba8Unorm, size: None });
        targets.push(TargetDesc { name: "reach object shadow map", format: MAP_FORMAT, size: Some([OBJECT_MAP_SIDE; 2]) });
    } else {
        targets.push(stand_in("unused shadow mask"));
        targets.push(stand_in("unused shadow map"));
    }
    targets.push(stand_in("unused"));
    if let Some(bloom) = &layout.bloom {
        targets.extend(bloom.targets.iter().cloned());
    }
    if layout.camo {
        while targets.len() < frame_slot(CAMO_BEHIND) {
            targets.push(stand_in("unused"));
        }
        targets.push(TargetDesc { name: "reach object camo behind", format: wgpu::TextureFormat::Rgba8UnormSrgb, size: None });
    }
    targets
}

/// What the camo hides, laid before anything of the object: the
/// background, decoded (see [`CAMO_BEHIND`]).
fn camo_behind_stage(background: [f32; 3]) -> StageDesc {
    let [r, g, b] = background.map(|channel| f64::from(srgb_to_linear(channel)));
    StageDesc {
        name: "reach object camo behind",
        kind: StageKind::Clear,
        targets: TargetSet { color: vec![CAMO_BEHIND], depth: None, inputs: Vec::new() },
        clear: Some(ClearValues { color: Some([r, g, b, 1.0]), depth: None, stencil: None }),
        ..StageDesc::default()
    }
}

/// The camo (`blended_transparents`' camo element, `draw_camo`): every part's
/// [`CAMO`] pass into the accumulation, depth tested (and written, by an
/// opaque camo's state), after the transparents. The GL preview sorts it
/// among them at the object's origin; an object whose transparents lie
/// behind its origin draws them before the camo here too, one nearer after
/// it there (`[not matched: transparents nearer than the object's origin
/// under camo]`).
fn camo_stage() -> StageDesc {
    StageDesc {
        name: "reach object camo",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: DrawableTags::OBJECT, pass: PassFilter::All },
        entry: CAMO,
        order: DrawOrder::StateSorted,
        ..StageDesc::default()
    }
}

/// The self shadow's stages, before the static lighting: the casters' map
/// (from no camera of the frame's: the casters read their map projection
/// from their values), the mask's clear, the apply.
fn shadow_stages() -> Vec<StageDesc> {
    let side = OBJECT_MAP_SIDE;
    let view = View { size: [side, side], depth: DepthConvention::GlFixup, ..View::default() };
    let visible = VisibleSet { instances: vec![(OBJECT_INSTANCE, 1.0)], objects: Vec::new() };
    let mask = || TargetSet { color: vec![SHADOW_MASK], depth: None, inputs: Vec::new() };
    vec![
        StageDesc {
            name: "reach object shadow generate",
            kind: StageKind::Draw,
            targets: TargetSet { color: Vec::new(), depth: Some(SHADOW_MAP), inputs: Vec::new() },
            clear: Some(ClearValues { color: None, depth: Some(DEPTH_CLEAR), stencil: None }),
            select: Select { tags: DrawableTags::OBJECT, pass: PassFilter::Opaque },
            entry: OBJECT_SHADOW_GENERATE,
            order: DrawOrder::StateSorted,
            view: Some(Arc::new(StageView { view, visible: Some(visible), viewport: Some([0, 0, side, side]) })),
            ..StageDesc::default()
        },
        StageDesc { name: "reach object shadow mask", kind: StageKind::Clear, targets: mask(), clear: Some(ClearValues { color: Some(MASK_CLEAR), depth: None, stencil: None }), ..StageDesc::default() },
        StageDesc {
            name: "reach object shadow apply",
            kind: StageKind::Draw,
            targets: mask(),
            select: Select { tags: SHADOW_APPLY_TAG, pass: PassFilter::All },
            entry: SHADOW_APPLY,
            order: DrawOrder::StateSorted,
            ..StageDesc::default()
        },
    ]
}

/// The screen lights' stage, after the static lighting: added into the
/// accumulation, reading the depth, albedo and normal.
fn lights_stage() -> StageDesc {
    StageDesc {
        name: "reach object screen lights",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Hdr], depth: None, inputs: Vec::new() },
        select: Select { tags: REACH_LIGHT, pass: PassFilter::All },
        entry: LIGHT,
        order: DrawOrder::StateSorted,
        ..StageDesc::default()
    }
}

/// [`reach_object_frame`] with `layout`'s feature stages in the GL order
/// (module doc), compositing with `composite` (with the bloom, a
/// [`reach_bloomed_composite_stage`] id, reading the bloom's last level).
pub fn reach_object_frame_with(composite: ShaderId, background: [f32; 3], layout: &ObjectFrameLayout) -> FrameDesc {
    let mut frame = reach_object_frame(composite, background);
    frame.targets = object_frame_targets(&frame.targets, layout);
    let position = |frame: &FrameDesc, name: &str| frame.stages.iter().position(|stage| stage.name == name);
    if layout.shadow
        && let Some(at) = position(&frame, "static lighting")
    {
        frame.stages.splice(at..at, shadow_stages());
    }
    if layout.lights
        && let Some(at) = position(&frame, "static lighting")
    {
        frame.stages.insert(at + 1, lights_stage());
    }
    if layout.camo
        && let Some(at) = position(&frame, "transparents")
    {
        frame.stages.insert(at + 1, camo_stage());
        frame.stages.insert(0, camo_behind_stage(background));
    }
    // `Gen3State::draw`: `shield_impact` then the game's shield, after the
    // transparents and the camo among them.
    if layout.shield
        && let Some(at) = position(&frame, "reach object camo").or_else(|| position(&frame, "transparents"))
    {
        frame.stages.insert(at + 1, shield_stage());
    }
    // `c_player_view::render`: the sprites after the transparents and the
    // camo among them (the GL preview's `draw_sprites(Rest)`), and after the
    // shield, before the bloom takes the scene.
    if layout.particles
        && let Some(at) = position(&frame, "reach object shield").or_else(|| position(&frame, "reach object camo")).or_else(|| position(&frame, "transparents"))
    {
        frame.stages.insert(at + 1, particle_stage(TargetRef::Hdr, TargetRef::Depth));
    }
    if let Some(bloom) = &layout.bloom
        && let Some(at) = position(&frame, "composite")
    {
        frame.stages.splice(at..at, bloom.chain.stages.iter().cloned());
        if let Some(stage) = frame.stages.iter_mut().find(|stage| stage.name == "composite") {
            stage.targets.inputs.push(BLOOM_RESULT);
        }
        frame.shaders.extend(bloom.chain.shaders.iter().cloned());
    }
    // The area screen effects' composite: its triangle reads the
    // accumulation, the depth and the bloom's last level itself.
    if layout.screen
        && let Some(at) = position(&frame, "composite")
    {
        frame.stages[at] = screen_composite_stage(background);
    }
    frame
}

/// Which features to build.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ObjectFeatureSwitches {
    pub shadow: bool,
    pub lights: bool,
    pub bloom: bool,
    /// The object's particle systems.
    pub particles: bool,
    /// The camo's stage, for a scene built with camo passes (the preview's
    /// camo on: `reach_object_scene` adds them).
    pub camo: bool,
    /// The shield impact's stage, for a scene built with the shield (it
    /// shows: `reach_object_scene` builds it then).
    pub shield: bool,
    /// The area screen effects' composite, for an object with any.
    pub screen: bool,
    /// The object's antennas, light volumes, strips and cheap particles
    /// (OF-RE's [`ReachObjectSprites`]), for an object with any.
    pub sprites: bool,
    /// The object's lens flares (OF-RE's [`ReachObjectFlares`]).
    pub flares: bool,
}

impl ObjectFeatureSwitches {
    /// What the frame asks for: its self shadow and bloom toggles; the
    /// object's lights always (each frame decides which draw); its particles
    /// when the panel shows any of its systems (`draw_system`'s
    /// `PARTICLES` gate, all or nothing here: see [`ObjectParticles`]).
    pub fn of_frame(frame: &ModelGpuFrame) -> Self {
        Self {
            shadow: frame.self_shadow,
            lights: true,
            bloom: frame.bloom,
            particles: shows_particles(frame),
            camo: frame.active_camo,
            shield: shows_reach_shield(frame),
            screen: !frame.preview.gen3.screen_effects.is_empty(),
            sprites: has_object_sprites(frame),
            flares: !frame.preview.gen3.flares.is_empty(),
        }
    }
}

/// Whether the panel shows any of the frame's particle systems.
fn shows_particles(frame: &ModelGpuFrame) -> bool {
    (0..frame.preview.particles.len()).any(|index| frame.shown.is(PARTICLES, index))
}

/// The view size the particle sets are attached at (a set's quads follow
/// the view's frame, not its size; SW-1's host attaches Halo 3's at it).
const PARTICLE_VIEW_SIZE: [u32; 2] = [1024, 768];

/// The object's particle systems in its scene (the GL preview's
/// `Gen3State::draw_sprites` of `frame.preview.particles`): one set at the
/// identity run as the GL preview runs it (SW-H3's
/// [`halo3_object_particles`]: the owners' function values, the pose, the
/// ground, `gen3_lighting_constants`, the load, from the eye), through the
/// effects layer's WGSL port of `particle.frag`. Reach's sprites read the
/// frame's exposure stops (`SpritePass::stops`), 0 at the default screen
/// settings, as the set's.
///
/// The GL preview's `draw_system` skips a system on a permutation the
/// object does not show; the set does the same each bake
/// (`ParticleSet::set_shown`), and draws while any system shows.
pub struct ObjectParticles {
    pub layer: EffectsLayer,
}

impl ObjectParticles {
    /// The set attached to `built`'s scene, if the object has systems.
    pub fn build(built: &mut ReachObjectScene, frame: &ModelGpuFrame) -> Option<Self> {
        let mut set = halo3_object_particles(frame)?;
        set.set_shown(frame.shown.list(PARTICLES));
        let view = View::of_orbit(&frame.camera, PARTICLE_VIEW_SIZE);
        let layer = EffectsLayer::attach(vec![set], &mut built.scene, &view, Some(TargetRef::Depth));
        built.notes.extend(layer.notes.iter().cloned());
        Some(Self { layer })
    }

    /// The set advanced to `frame`'s time from its eye, on its pose.
    pub fn update(&self, frame: &ModelGpuFrame) {
        let eye = eye_position(&frame.camera);
        for feed in &self.layer.feeds {
            feed.with_set(|set| {
                // The frame's values (a play's pulse, a slider) and the shown
                // permutations, as the GL slot read them each frame.
                set.take_values(frame);
                set.set_shown(frame.shown.list(PARTICLES));
                set.bones.clone_from(&frame.bones);
            });
            // Through the feed, which drops the quads it kept for the last
            // view: a still camera would otherwise keep the first frame's.
            feed.advance_to(frame.time, eye);
        }
    }
}

/// A Reach object's features in its scene, and what each frame draws of them.
pub struct ReachObjectFeatures {
    pub shadow: Option<ObjectShadow>,
    pub lights: Option<ObjectLights>,
    pub particles: Option<ObjectParticles>,
    /// Whether the camo draws: switched on and some material has its pass.
    pub camo: bool,
    /// Whether the shield's stage draws: switched on and the scene built it
    /// (`ReachObjectScene::shield`).
    pub shield: bool,
    /// The area screen effects ([`ObjectScreen`]).
    pub screen: Option<ObjectScreen>,
    /// The bloom's settings; its chain is laid out by the frame's size
    /// ([`Self::frame_at`]).
    pub bloom: Option<ReachBloomSettings>,
    /// The antennas, light volumes, strips and cheap particles (OF-RE).
    pub sprites: Option<ReachObjectSprites>,
    /// The lens flares, resolved against the frame's depth (OF-RE).
    pub flares: Option<ReachObjectFlares>,
    /// The screen blur and the camo's bloom source (OF-RE).
    pub post: Option<ReachObjectPost>,
    visible: Mutex<Vec<(u32, f32)>>,
}

impl ReachObjectFeatures {
    /// `switches`' features for `frame`'s object, their passes added to
    /// `built`'s scene. A feature the object does not have is none (a
    /// shadow with no caster, lights with no light).
    pub fn build(built: &mut ReachObjectScene, frame: &ModelGpuFrame, switches: ObjectFeatureSwitches) -> Self {
        let shadow = if switches.shadow { ObjectShadow::build(built) } else { None };
        let lights = if switches.lights { ObjectLights::build(built, frame) } else { None };
        let particles = if switches.particles { ObjectParticles::build(built, frame) } else { None };
        let camo = switches.camo && built.materials.iter().any(|(_, material)| material.has_camo());
        if camo {
            for (_, material) in &built.materials {
                material.set_scene_behind(Some(CAMO_BEHIND));
            }
        }
        let bloom = switches.bloom.then(ReachBloomSettings::default);
        let shield = switches.shield && built.shield.is_some();
        let screen = if switches.screen { ObjectScreen::build(&mut built.scene, frame, bloom.is_some()) } else { None };
        let mut notes = Vec::new();
        let sprites = if switches.sprites { ReachObjectSprites::build(&mut built.scene, frame, SpriteKinds::ALL, &mut notes) } else { None };
        let flares = if switches.flares { ReachObjectFlares::build(&mut built.scene, frame, &mut notes) } else { None };
        let post = ReachObjectPost::build(built, frame, camo && bloom.is_some(), &mut notes);
        built.notes.extend(notes);
        Self { shadow, lights, particles, camo, shield, screen, bloom, sprites, flares, post, visible: Mutex::new(vec![(OBJECT_INSTANCE, 1.0)]) }
    }

    /// Which stages a frame of `size` carries (the bloom's path and levels
    /// follow the size).
    pub fn layout_at(&self, size: [u32; 2]) -> ObjectFrameLayout {
        ObjectFrameLayout {
            shadow: self.shadow.is_some(),
            lights: self.lights.is_some(),
            camo: self.camo,
            particles: self.particles.is_some(),
            bloom: self.bloom.as_ref().map(|settings| ObjectBloom::at(settings, size)),
            shield: self.shield,
            screen: self.screen.is_some(),
        }
    }

    /// The frame of `size` ([`reach_object_frame_with`]): rebuild it when
    /// the size changes (the bloom's levels are sized by it, and below 720
    /// lines take the low resolution path).
    pub fn frame_at(&self, composite: ShaderId, background: [f32; 3], size: [u32; 2]) -> FrameDesc {
        let mut frame = reach_object_frame_with(composite, background, &self.layout_at(size));
        // In this order: the sprites, the flares after them, then the post.
        if let Some(sprites) = &self.sprites {
            sprites.insert_stages(&mut frame);
        }
        if let Some(flares) = &self.flares {
            flares.insert_stages(&mut frame);
        }
        if let Some(post) = &self.post {
            post.insert_stages(&mut frame);
        }
        frame
    }

    /// The flare resolve before the flares' stage of `frame` (FL-CORE).
    pub fn frame_passes(&self, frame: &FrameDesc) -> Vec<(usize, Arc<dyn FramePass>)> {
        self.flares.as_ref().and_then(|flares| flares.frame_pass(frame)).into_iter().collect()
    }

    /// The frame at a high resolution size ([`Self::frame_at`] with
    /// [`HIGH_RESOLUTION_FRAME`]): right for any frame above 720 lines.
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
    pub fn frame(&self, composite: ShaderId, background: [f32; 3]) -> FrameDesc {
        self.frame_at(composite, background, HIGH_RESOLUTION_FRAME)
    }

    /// The composite the frame takes: bloomed with the bloom.
    pub fn composite_stage(&self, settings: &ReachCompositeSettings) -> ShaderStage {
        if self.bloom.is_some() { reach_bloomed_composite_stage(settings) } else { reach_composite_stage(settings) }
    }

    /// One frame of `size`: the shadow's camera and the lights set, then
    /// every material's values ([`ReachObjectScene::bake_with`]), and the
    /// instances [`Self::visible`] draws.
    pub fn bake(&self, built: &ReachObjectScene, frame: &ModelGpuFrame, size: [u32; 2], screen: &Gen3ScreenSettings) {
        // The area screen effects' settings, ahead of everything they
        // expose (`c_player_view::render`); else the caller's.
        let sampled = self.screen.as_ref().map(|effects| effects.update(frame));
        let screen = sampled.as_ref().unwrap_or(screen);
        let shadow = self.shadow.as_ref().and_then(|shadow| shadow.update(frame, size));
        let lights = self.lights.as_ref().map(|lights| (lights, lights.update(frame, screen)));
        let mut visible = vec![(OBJECT_INSTANCE, 1.0)];
        if let (Some(shadow_feature), Some(_)) = (&self.shadow, shadow) {
            visible.push((shadow_feature.instance, 1.0));
        }
        let mut inline = Vec::new();
        if let Some((lights, lit)) = lights {
            visible.extend(lights.instances(&lit));
            inline = lit.inline;
        }
        if let Some(particles) = &self.particles
            && shows_particles(frame)
        {
            particles.update(frame);
            visible.extend(particles.layer.instances());
        }
        if self.shield
            && shows_reach_shield(frame)
            && let Some(shield) = &built.shield
        {
            shield.material.bake(frame, size, screen);
            visible.push((shield.instance, 1.0));
        }
        if let Some(effects) = &self.screen {
            visible.push((effects.instance, 1.0));
        }
        // `ReachGame::camo`: full camo through `globals`' curves.
        let camo_factor = frame.preview.reach.camo.as_ref().filter(|_| self.camo && frame.active_camo).map(|camo| camo.draw(1.0).factor);
        built.bake_with(frame, size, screen, &ObjectFrameGlobals { inline_lights: inline, shadow_mask: shadow.is_some(), shadow_view_projection: shadow, camo_factor });
        if let Some(sprites) = &self.sprites {
            sprites.bake(frame, screen.stops());
            visible.extend(sprites.instances());
        }
        if let Some(flares) = &self.flares {
            flares.bake(frame, size);
            visible.extend(flares.instances());
        }
        if let Some(post) = &self.post {
            post.bake_at(frame, size);
            visible.extend(post.instances());
        }
        *self.visible.lock().unwrap_or_else(PoisonError::into_inner) = visible;
    }

    /// What the last [`Self::bake`] draws: the object, the shadow's apply
    /// when it drew, each screen light with its fade, the particles.
    pub fn visible(&self) -> VisibleSet {
        VisibleSet { instances: self.visible.lock().unwrap_or_else(PoisonError::into_inner).clone(), objects: Vec::new() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(frame: &FrameDesc) -> Vec<&'static str> {
        frame.stages.iter().map(|stage| stage.name).collect()
    }

    #[test]
    fn object_bloom_preserves_every_bloom_tap_without_the_level_meter() {
        use crate::render::views::render_player_view_reach::EXPOSURE_TARGET;
        use crate::render::screen_postprocess_reach::reach_bloom_chain_at;
        let settings = ReachBloomSettings::default();
        for size in [[1000, 700], [2460, 1568]] {
            let level = reach_bloom_chain_at(&settings, size, BLOOM_TEMP);
            let object = ObjectBloom::at(&settings, size);
            let operations = |chain: &ReachBloomChain| chain.stages.iter()
                .filter(|stage| stage.name != "reach exposure")
                .map(|stage| (stage.name, stage.targets.clone(), stage.kind.full_screen_shader()))
                .collect::<Vec<_>>();
            assert_eq!(operations(&object.chain), operations(&level));
            assert!(object.chain.stages.iter().all(|stage| !stage.targets.color.contains(&EXPOSURE_TARGET)));
            assert_eq!(level.stages.iter().any(|stage| stage.targets.color.contains(&EXPOSURE_TARGET)), size[1] > 720);
        }
    }

    /// With every feature the stages sit in the GL order: the shadow's map,
    /// clear and apply between the albedo decals and the static lighting,
    /// the screen lights after it, the particles right after the
    /// transparents, the bloom chain before the composite, which reads its
    /// last level; the targets put the bloom levels where the chain names
    /// them, the low path's temp after them. The control: with none, the
    /// plain frame.
    #[test]
    fn the_features_stages_sit_in_the_gl_order() {
        let layout = ObjectFrameLayout {
            shadow: true,
            lights: true,
            camo: true,
            particles: true,
            bloom: Some(ObjectBloom::at(&ReachBloomSettings::default(), [1000, 760])),
            shield: true,
            screen: false,
        };
        let frame = reach_object_frame_with(ShaderId(9), [0.1, 0.2, 0.3], &layout);
        let order = names(&frame);
        let at = |name: &str| order.iter().position(|known| *known == name).unwrap_or_else(|| panic!("no {name} in {order:?}"));
        assert!(at("albedo decals") < at("reach object shadow generate"));
        assert!(at("reach object shadow generate") < at("reach object shadow mask"));
        assert!(at("reach object shadow mask") < at("reach object shadow apply"));
        assert!(at("reach object shadow apply") < at("static lighting"));
        assert_eq!(at("reach object screen lights"), at("static lighting") + 1);
        assert_eq!(at("reach object camo"), at("transparents") + 1);
        assert_eq!(at("reach object shield"), at("reach object camo") + 1, "the shield after the camo");
        assert_eq!(at("particles"), at("reach object shield") + 1, "the sprites after the shield");
        assert_eq!(at("reach object camo behind"), 0, "what the camo hides is laid before the object");
        assert_eq!(frame.stages[at("reach object camo")].entry, CAMO);
        assert!(at("particles") < at("reach bloom curve") && at("reach bloom small down") < at("composite"));
        let composite = &frame.stages[at("composite")];
        assert_eq!(composite.targets.inputs, [TargetRef::Hdr, TargetRef::Depth, BLOOM_RESULT]);
        assert_eq!(frame.targets.len(), 13);
        assert_eq!(frame.targets[frame_slot(CAMO_BEHIND)].format, wgpu::TextureFormat::Rgba8UnormSrgb);
        assert_eq!(frame.targets[frame_slot(SHADOW_MAP)].format, MAP_FORMAT);
        let level = crate::render::views::render_player_view_reach::frame_targets();
        for index in 5..=10 {
            assert_eq!(frame.targets[index].name, level[index].name, "bloom level {index}");
            assert_eq!(frame.targets[index].size, level[index].size, "a high resolution frame's fixed levels");
        }
        assert_eq!(frame.targets[frame_slot(BLOOM_TEMP)].name, "accum_LDR_temp");
        // Below 720 lines: the low path's levels, the frame divided, and its
        // downsample into the temp first.
        let small = reach_object_frame_with(ShaderId(9), [0.1, 0.2, 0.3], &ObjectFrameLayout { bloom: Some(ObjectBloom::at(&ReachBloomSettings::default(), [1000, 700])), ..ObjectFrameLayout::default() });
        assert_eq!(small.targets[5].size, Some([250, 175]));
        assert_eq!(small.targets[frame_slot(BLOOM_TEMP)].size, Some([500, 350]));
        let downsample = small.stages.iter().find(|stage| stage.name == "reach bloom downsample").expect("the low path halves the frame");
        assert_eq!(downsample.targets.color, [BLOOM_TEMP]);
        // Camo alone: stand-ins up to its target, the clear to the
        // background decoded (sRGB 0.5 is 0.214 light).
        let camo = reach_object_frame_with(ShaderId(9), [0.5, 0.0, 1.0], &ObjectFrameLayout { camo: true, ..ObjectFrameLayout::default() });
        assert_eq!(camo.targets.len(), frame_slot(CAMO_BEHIND) + 1);
        let clear = camo.stages[0].clear.as_ref().and_then(|clear| clear.color).expect("a colour clear");
        assert!((clear[0] - 0.214_041).abs() < 1e-5 && clear[1] == 0.0 && (clear[2] - 1.0).abs() < 1e-6, "{clear:?}");
        assert!(!frame.shaders.is_empty(), "the chain's shaders go with the frame");
        // The screen effects' composite takes the full-screen one's place,
        // after the bloom chain (the control: without, the full-screen one).
        let screened = reach_object_frame_with(ShaderId(9), [0.1, 0.2, 0.3], &ObjectFrameLayout { screen: true, ..layout });
        let last = screened.stages.last().expect("a composite");
        assert_eq!((last.name, last.entry), ("composite", crate::render::screen_postprocess_reach::SCREEN_COMPOSITE));
        assert!(matches!(last.kind, StageKind::Draw));
        assert!(matches!(frame.stages.last().map(|stage| &stage.kind), Some(StageKind::FullScreen(_))));
        let plain = reach_object_frame_with(ShaderId(9), [0.1, 0.2, 0.3], &ObjectFrameLayout::default());
        assert_eq!(names(&plain), names(&reach_object_frame(ShaderId(9), [0.1, 0.2, 0.3])));
        assert_eq!(plain.targets.len(), 5, "stand-ins up to Frame(4), no bloom levels");
    }

    /// A full map is unchanged; a quarter map takes clip −1 to −1 and +1 to
    /// −0.5 (the control: the full map's +1 stays +1), depth and w untouched.
    #[test]
    fn a_smaller_map_draws_into_its_corner_square() {
        let mut ortho = [0.0f32; 16];
        ortho[0] = 0.5;
        ortho[5] = 0.25;
        ortho[10] = 0.1;
        ortho[12] = 0.2;
        ortho[13] = -0.3;
        ortho[14] = 0.4;
        ortho[15] = 1.0;
        let apply = |m: &[f32; 16], p: [f32; 3]| -> [f32; 4] { std::array::from_fn(|r| (0..3).map(|c| m[c * 4 + r] * p[c]).sum::<f32>() + m[12 + r]) };
        assert_eq!(sub_square(&ortho, OBJECT_MAP_SIDE), ortho);
        let quarter = sub_square(&ortho, OBJECT_MAP_SIDE / 4);
        let low = [(-1.0 - 0.2) / 0.5, (-1.0 + 0.3) / 0.25, 1.0];
        let high = [(1.0 - 0.2) / 0.5, (1.0 + 0.3) / 0.25, 1.0];
        let (l, h) = (apply(&quarter, low), apply(&quarter, high));
        assert!((l[0] + 1.0).abs() < 1e-5 && (l[1] + 1.0).abs() < 1e-5, "{l:?}");
        assert!((h[0] + 0.5).abs() < 1e-5 && (h[1] + 0.5).abs() < 1e-5, "{h:?}");
        assert_eq!((h[2], h[3]), (apply(&ortho, high)[2], 1.0));
        assert!((apply(&ortho, high)[0] - 1.0).abs() < 1e-5);
    }

    fn lit(frustum: bool) -> ReachLitLight {
        let (forward, up, left) = ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]);
        let (cot, height) = (2.0f32, 0.5f32);
        let row = |side: [f32; 3], by: f32| -> [f32; 3] { std::array::from_fn(|axis| 0.5 * (forward[axis] - side[axis] * by)) };
        ReachLitLight {
            method: ReachLightMethod::Screenspace,
            specular: true,
            frustum,
            origin: [1.0, 2.0, 3.0],
            position: [1.5, 2.0, 3.0],
            forward,
            color: [2.0, 4.0, 8.0],
            falloff_power: 3.0,
            attenuation: [5.0, 0.25, 0.8, 4.0],
            rotation: if frustum { [row(up, cot / height), row(left, cot), forward] } else { [up, left, forward] },
            range: [5.0, 1.0],
            cheap: false,
            near_fading: 0.0,
            priority: None,
        }
    }

    /// A frustum's axes, tangent (1/cot) and aspect (h) come back from its
    /// rotation rows; its origin, attenuation and exposed colour pass
    /// through. The control: a sphere has no frustum and keeps its rows.
    #[test]
    fn a_frustums_shape_comes_back_from_its_rotation_rows() {
        let light = object_screen_light(&lit(true), 0.5);
        let [tan, aspect] = light.frustum.expect("a frustum");
        assert!((tan - 0.5).abs() < 1e-6 && (aspect - 0.5).abs() < 1e-6, "{tan} {aspect}");
        assert!((light.left[1] - 1.0).abs() < 1e-6 && (light.up[2] - 1.0).abs() < 1e-6);
        assert_eq!((light.position, light.attenuation, light.color), ([1.0, 2.0, 3.0], [5.0, 0.25, 0.8, 4.0], [1.0, 2.0, 4.0]));
        let sphere = object_screen_light(&lit(false), 1.0);
        assert_eq!((sphere.frustum, sphere.up, sphere.left), (None, [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]));
    }

    /// A tag light is an eighth of a cheap one at rest (the GL preview's
    /// `screen_light_exposure`); the near fade is 0 at the light and full at
    /// twice its distance.
    #[test]
    fn screen_lights_take_the_gl_previews_exposure_and_fade() {
        assert_eq!(screen_light_exposure(true, 0.0), 1.0);
        assert_eq!(screen_light_exposure(false, 0.0), 1.0 / 8.0);
        let mut light = lit(false);
        light.near_fading = 2.0;
        assert_eq!(near_fade(&light, light.position), 0.0);
        assert_eq!(near_fade(&light, [light.position[0] + 4.0, light.position[1], light.position[2]]), 1.0);
        light.near_fading = 0.0;
        assert_eq!(near_fade(&light, light.position), 1.0, "no fading distance: full");
    }

    /// The light camera undoes the view projection with its depth negated: a
    /// world point through the projection, its depth turned, comes back.
    #[test]
    fn the_light_camera_reads_reversed_depth_back() {
        let vp: [f32; 16] = [1.2, 0.1, 0.3, 0.3, 0.0, 1.5, 0.2, 0.2, 0.1, 0.0, -1.1, -1.0, 0.5, -0.4, 2.0, 3.0];
        let camera = light_camera(&vp, [0.0; 3]).expect("inverts");
        let world = [0.3f32, -0.2, 0.7];
        let clip: [f32; 4] = std::array::from_fn(|r| (0..3).map(|c| vp[c * 4 + r] * world[c]).sum::<f32>() + vp[12 + r]);
        let ndc = [clip[0] / clip[3], clip[1] / clip[3], -clip[2] / clip[3], 1.0];
        let back: [f32; 4] = std::array::from_fn(|r| (0..4).map(|c| camera.inverse[c][r] * ndc[c]).sum::<f32>());
        for axis in 0..3 {
            assert!((back[axis] / back[3] - world[axis]).abs() < 1e-4, "{back:?}");
        }
    }

    #[test]
    fn a_projected_box_can_miss_a_reconstructed_lit_pixel() {
        use blam_sim::camera::orbiting_camera::{OrbitProjection, depth_map_coefficients};
        use blam_sim::render::render_view::mat_vec;
        use crate::render::render_lights_reach::light_rect;

        let orbit = OrbitProjection {
            center: [16_777_216.0, 0.0, 0.0],
            scale: 1.0,
            yaw: 0.0,
            pitch: 0.0,
            clip_scale: [1.0; 2],
            clip_offset: [0.0; 2],
            depth_scale: 1.0,
            depth_map: depth_map_coefficients(None),
            perspective: 0.0,
        };
        let size = [63, 63];
        let camera = light_camera(&view_projection(&orbit), eye_position(&orbit)).expect("inverts");
        let mut light = lit(false);
        light.origin = orbit.center;
        light.forward = [0.0, 1.0, 0.0];
        light.attenuation[0] = 0.125;
        let light = object_screen_light(&light, 1.0);

        let frag = [47.5, 31.5];
        let ndc: [f32; 2] = std::array::from_fn(|axis| frag[axis] / size[axis] as f32 * 2.0 - 1.0);
        let [x0, _, x1, _] = light_rect(&View::of_orbit(&orbit, size), light.position, light.attenuation[0]);
        // The furthest vertex is at t = 2, beyond even the padded rectangle.
        assert!(ndc[0] > 2.0 * x1 - x0);

        let depth = 0.49609375;
        let back = mat_vec(&camera.inverse, [ndc[0], ndc[1], depth * 2.0 - 1.0, 1.0]);
        let world: [f32; 3] = std::array::from_fn(|axis| back[axis] / back[3]);
        // world_at rounds X back to the eye's and light's X; both the ray and
        // the direction to the light are on the Y axis.
        assert_eq!(world, [light.position[0], 0.0625, 0.0]);
        assert_eq!(camera.eye, [light.position[0], -100_000.0, 0.0]);
        let distance = world[1] - light.position[1];
        assert!(distance > 0.0 && distance < light.attenuation[0]);
        assert!(1.0 > light.attenuation[2], "the forward ray is within the angular cutoff");
    }

    #[test]
    fn object_screen_lights_keep_full_coverage() {
        use crate::render::render_lights_reach::FULL_SCREEN_RECT;

        let light = object_screen_light(&lit(true), 1.0);
        let camera = LightCamera::default();
        let normal = light_values(&light, &camera);
        assert!(normal.ends_with(&FULL_SCREEN_RECT));
    }

    /// The apply validates in naga; its block is the header's 96 bytes
    /// short of what the WGSL lays out after it (two matrices, six vectors,
    /// fourteen planes).
    #[test]
    fn the_shadow_apply_validates() {
        let source = object_shadow_apply_source();
        let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty()).validate(&module).unwrap_or_else(|e| panic!("{e:?}"));
        let floats = ApplyValues { side: 64.0, ..ApplyValues::default() }.floats();
        assert_eq!(floats.len(), 32 + 24 + 56);
        assert_eq!(floats[32 + 16 + 3], 64.0, "the side in scale.w");
        assert_eq!(floats[32 + 20], -1.0 / 64.0, "texel_offset.x");
    }

    /// The generate state is depth only with the GL preview's biases
    /// negated (the spartans' engine pair: 0.002 and 81° as 1.414 rad);
    /// showing back faces culls nothing.
    #[test]
    fn the_generate_state_negates_the_gl_biases() {
        let state = object_shadow_generate_state(0.002, 1.414, false);
        assert!(state.depth_write && state.cull == CullKey::BACK);
        assert_eq!(state.write_mask, [0; 4], "no colour");
        assert_eq!(state.bias, DepthBiasKey::new(-33554, -1.414));
        assert_eq!(object_shadow_generate_state(0.002, 1.414, true).cull, CullKey::NONE);
    }
}
