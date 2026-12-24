//! Shared vertex and fragment programs for live particles.

use std::sync::{Arc, LazyLock};

use blam_shade::stage::ShaderStage;
use blam_sim::effects::particles::{ParticleAlbedo, SpriteShader};
use blam_sim::render::render_exposure::probe_of_lighting;
use blam_sim::render::render_view::View;
use blam_tags::render_method::AlphaBlendMode;

use crate::render_methods::render_method_submit::EntryName;
use blam_sim::render::camera_fx_settings::DARK_COLOR_MULTIPLIER;
use blam_shade::engine_constants::DRAW_WGSL;
use blam_sim::effects::particles::look::{Billboard, ParticleLook, ParticleLighting};
use blam_tags::game::GameId;

use super::effect_feed::{EffectViewTerms, ParticleDrawProperties, ParticleFog};
use super::particle_emitter_material::ParticleReads;

/// The entry point particle materials answer.
pub const PARTICLE_ENTRY: EntryName = EntryName("fx_particles");
pub const SOLID_PARTICLE_ENTRY: EntryName = EntryName("fx_solid_particles");

#[derive(Debug)]
pub(crate) struct ParticleViewConstants {
    depth: [f32; 4],
    axes: [[f32; 4]; 3],
    height: u32,
}

impl ParticleViewConstants {
    pub(crate) fn new(view: &View) -> Self {
        let camera = blam_sim::render::render_view::view_frame_of(view);
        let [inverse_width, inverse_height, pixels_per_unit] = screen_constants(view);
        let with = |[x, y, z]: [f32; 3], w| [x, y, z, w];
        Self {
            depth: view.depth_to_distance(),
            axes: [with(camera.right, pixels_per_unit), with(camera.up, inverse_width), with(camera.forward, inverse_height)],
            height: view.size[1],
        }
    }
}

pub(crate) type ParticleRows = [[f32; 4]; 58];

/// Baked once when the material is made; the reflected uniforms need no
/// lookup by name.
pub(crate) fn particle_look_rows(
    shader: &SpriteShader,
    look: Option<&ParticleLook>,
    game: GameId,
    reads: ParticleReads,
) -> ParticleRows {
    let mut rows = [[0.0; 4]; 58];
    let flag = |set: bool| u8::from(set) as f32;
    let constants = shader.constants;
    let contrast = shader.smooth_contrast();
    let [red, green, blue] = constants.tint;
    // Reach 0x140BA45F0 refuses the lit smoke target when low-resolution
    // transparency is off. SmokeLighting decodes to None on this path; its
    // packed normal/alpha has no lighting composite (0x140BA4160).
    let lit_pixels = shader.lit_pixels && (game != GameId::HaloReach || shader.lighting == ParticleLighting::Directional);
    rows[0] = [shader.albedo as i32 as f32, flag(shader.black_point), flag(shader.blend == AlphaBlendMode::Multiply), flag(lit_pixels)];
    rows[1] = [flag(shader.blend == AlphaBlendMode::PreMultipliedAlpha), flag(shader.alpha_test), dark_scale(shader.blend), flag(contrast.is_some())];
    rows[2] = [red, green, blue, shader.distortion.unwrap_or(0.0)];
    rows[3] = [constants.modulation, constants.alpha_modulation, if reads.depth { shader.depth_fade.unwrap_or(0.0) } else { 0.0 }, shader.sphere_warp.unwrap_or(0.0)];
    rows[4][3] = shader.palette_shift.unwrap_or(0.0);
    rows[5] = constants.base_xform;
    rows[6] = constants.second_xform;
    let [scale, offset] = contrast.unwrap_or([0.0; 2]);
    rows[7] = [flag(shader.plasma_second_sprite), flag(shader.unit_particle_alpha), scale, offset];
    static LIGHTING: LazyLock<[[f32; 4]; 10]> = LazyLock::new(super::particle_system::default_probe_lighting);
    let probe = probe_of_lighting(&LIGHTING);
    let with = |[x, y, z]: [f32; 3], w| [x, y, z, w];
    rows[9] = with(probe.direction, 0.0);
    rows[10] = with(probe.bright, 0.0);
    rows[11] = with(probe.dark, 0.0);
    rows[15] = [
        flag(shader.distortion.is_some() && shader.albedo != ParticleAlbedo::FrameDistortion),
        DISTORTION_PC_RANGE,
        0.0,
        0.0,
    ];
    rows[25..35].copy_from_slice(&*LIGHTING);
    if shader.lighting == ParticleLighting::PerVertexAmbient {
        rows[25] = with(probe.ambient, 0.0);
    }
    h2_plasma_rows(&mut rows, shader, 0.0);
    if let Some(look) = look {
        let cheap = matches!(game, GameId::HaloReach | GameId::Halo3Odst) && look.cheap;
        let style = if cheap { blam_sim::effects::particles::vertices::cheap_billboard(look.billboard) } else { look.billboard };
        let style = match style {
            Billboard::ScreenFacing => 0.0,
            Billboard::CameraFacing => 1.0,
            Billboard::ScreenParallel => 2.0,
            Billboard::ScreenPerpendicular => 3.0,
            Billboard::ScreenVertical | Billboard::LocalVertical => 4.0,
            Billboard::ScreenHorizontal | Billboard::LocalHorizontal | Billboard::World => 5.0,
            Billboard::VelocityHorizontal => 6.0,
        };
        let [_, _, width, height] = look.corner;
        rows[35] = [width, height, style, look.curvature];
        let [range, cutoff] = look.edge_fade.unwrap_or([0.0; 2]);
        let ambient = match shader.lighting {
            ParticleLighting::Ambient => 1.0,
            ParticleLighting::PerVertexAmbient => 2.0,
            ParticleLighting::None | ParticleLighting::Directional | ParticleLighting::PerPixelSmooth => 0.0,
        };
        rows[36] = [range, cutoff, flag(cheap), ambient];
        rows[37] = [shader.uv_scale[0], shader.uv_scale[1], flag(shader.frame_blend), 0.0];
        for (row, frame) in rows[42..].iter_mut().zip(&look.frames) {
            *row = *frame;
        }
    }
    rows
}

/// Halo 2's `particle_plasma` at `time` (seconds, as the material clock
/// reads them): the noise maps' rows (its vertex stage's c18 and c19) in the
/// two transforms, its three colors (pixel c2 to c4), and whether it is a
/// model's. Its animations read no object, as an effect's draw has none.
pub(crate) fn h2_plasma_rows(rows: &mut ParticleRows, shader: &SpriteShader, time: f64) {
    use blam_sim::objects::object_functions::names::FunctionsAt;
    use blam_sim::render::parameter_animation::AnimationOwner;
    let Some(plasma) = &shader.h2_plasma else { return };
    let (colors, [noise_a, noise_b]) = plasma.at(time, AnimationOwner::Level { number: 0.0, interpolators: FunctionsAt::EMPTY });
    rows[5] = noise_a;
    rows[6] = noise_b;
    for (row, [red, green, blue]) in rows[39..42].iter_mut().zip(colors) {
        *row = [red, green, blue, 0.0];
    }
    rows[39][3] = u8::from(plasma.model) as f32;
}

/// Overlay the view's values on the look's rows. The transform, eye and
/// viewport are already in the shared View block.
pub(crate) fn particle_rows(
    mut rows: ParticleRows,
    shader: &SpriteShader,
    reads: ParticleReads,
    terms: &EffectViewTerms,
    view: &ParticleViewConstants,
    distortion_depth_test: bool,
    particle: Option<&ParticleDrawProperties>,
) -> ParticleRows {
    rows[4][..3].copy_from_slice(&shader.add(terms.exposure));
    rows[8] = view.depth;
    rows[12..15].copy_from_slice(&view.axes);
    rows[15][2] = u8::from(distortion_depth_test) as f32;
    match &terms.fog {
        ParticleFog::Halo2(fog) => {
            rows[16..20].copy_from_slice(fog);
            rows[23][2] = 1.0;
        }
        ParticleFog::Reach(fog) if reads.fog && shader.reach_fog => {
            rows[16..20].copy_from_slice(&fog.lut);
            rows[20..23].copy_from_slice(&fog.light);
            rows[23] = [1.0, fog.exposure, 0.0, 0.0];
        }
        ParticleFog::Halo3(fog) if reads.fog && fog[1][3] >= 0.0 => {
            rows[16..23].copy_from_slice(fog);
            // `v_exposure.x`: Halo 3's light target stands at its white point.
            rows[23] = [0.0, terms.exposure.stops.exp2() / 1.493_801_6, 0.0, 1.0];
        }
        ParticleFog::None | ParticleFog::Halo3(_) | ParticleFog::Reach(_) | ParticleFog::Halo4(_) => {}
    }
    rows[24] = std::array::from_fn(|slot| shader.maps[slot].as_ref().map_or(0.0, |map| map.lod_bias.at(view.height)));
    if let Some(particle) = particle {
        rows[38][..2].copy_from_slice(&particle.scroll);
        if let Some([word, corner]) = particle.details {
            rows[38][2] = f32::from_bits(word);
            rows[38][3] = f32::from_bits(corner);
        }
    }
    // A sample of its own first; on an object page, else, the studio light.
    let lighting = particle.and_then(|particle| particle.lighting.as_ref()).or(terms.studio_lighting.as_ref());
    if let Some(lighting) = lighting {
        let light = probe_of_lighting(lighting);
        let row = |[x, y, z]: [f32; 3]| [x, y, z, 0.0];
        rows[9..12].copy_from_slice(&[row(light.direction), row(light.bright), row(light.dark)]);
        rows[25..35].copy_from_slice(lighting);
        if shader.lighting == ParticleLighting::PerVertexAmbient {
            rows[25] = row(light.ambient);
        }
    }
    rows
}

/// What a lit particle on an object page takes from the studio light, as the
/// object does (`engine_rows` `lit_by`): the default probe turned about the
/// vertical to come from `toward`, and nothing with the light off. `None`
/// (the Default light) keeps the default probe.
pub(crate) fn studio_particle_lighting(toward: Option<[f32; 3]>) -> Option<[[f32; 4]; 10]> {
    use blam_sim::geometry::geometry_sampling::Sh9Light;
    use blam_sim::geometry::lightprobe_definitions::Sh9Rgb;
    use blam_sim::render::render_objects_static_lighting::{probe_heading, ravi_constants, turned_probe};
    let [x, y, z] = toward?;
    if [x, y, z] == [0.0; 3] {
        return Some([[0.0; 4]; 10]);
    }
    let probe = Sh9Light { sh: Sh9Rgb(turned_probe(y.atan2(x) - probe_heading())), ..Sh9Light::default() };
    Some(ravi_constants(&probe, 1.0))
}

/// Pass source is shared by all looks; selecting an entry specializes what
/// the fragment program samples without building WGSL from each tag.
pub(crate) fn effect_stages(sprites: bool, blend: bool, depth: bool, dark: bool) -> (Arc<ShaderStage>, Arc<ShaderStage>) {
    type EffectPasses = [[[Arc<ShaderStage>; 2]; 2]; 2];
    static PASSES: LazyLock<(Arc<ShaderStage>, Arc<ShaderStage>, EffectPasses)> = LazyLock::new(|| {
        let source = particle_source();
        let program = |depth: bool, blend: bool| {
            let source = source
                .replace("$DEPTH_FADE", if depth { DEPTH_FADE_WGSL } else { "" })
                .replace("$BLEND_FRAMES", if blend { BLEND_FRAMES_WGSL } else { "" });
            format!("{DRAW_WGSL}\n{source}\n{EFFECT_VERTEX}")
        };
        let common = program(true, true);
        let sprite = ShaderStage::wgsl("particle billboards", common.clone(), "vs_billboard");
        let corner = ShaderStage::wgsl("particle corners", common, "vs_explicit");
        let fragments = std::array::from_fn(|blend| std::array::from_fn(|depth| std::array::from_fn(|dark| {
            // The depth-free entry never statically binds a depth texture.
            let mut source = program(depth != 0, blend != 0);
            let (result, field) = if dark != 0 { ("FsOut", "") } else { ("@location(0) vec4<f32>", ".color") };
            use std::fmt::Write;
            let _ = write!(source, "\n@fragment\nfn fs_effect(i: VsOut) -> {result} {{ return shade_particle(i){field}; }}");
            ShaderStage::wgsl("particle color", source, "fs_effect")
        })));
        (sprite, corner, fragments)
    });
    let vertex = if sprites { &PASSES.0 } else { &PASSES.1 };
    (vertex.clone(), PASSES.2[usize::from(blend)][usize::from(depth)][usize::from(dark)].clone())
}

const EFFECT_VERTEX: &str = r"
fn unit(v: vec3<f32>) -> vec3<f32> {
    return v / max(length(v), 1e-6);
}

fn rotate_axis(v: vec3<f32>, axis: vec3<f32>, angle: f32) -> vec3<f32> {
    let c = cos(angle);
    return v * c + cross(axis, v) * sin(angle) + axis * dot(axis, v) * (1.0 - c);
}

fn basis(at: vec3<f32>, axis: vec3<f32>) -> mat2x3<f32> {
    let toward = unit(at - view.eye.xyz);
    let z = vec3<f32>(0.0, 0.0, 1.0);
    let x = vec3<f32>(1.0, 0.0, 0.0);
    let direction = unit(axis);
    switch u32(draw.geometry.z) {
        case 1u: {
            let across = unit(cross(toward, select(z, x, abs(toward.z) >= 0.99)));
            return mat2x3<f32>(across, unit(cross(across, toward)));
        }
        case 2u, 4u: {
            return mat2x3<f32>(direction, unit(cross(direction, toward)));
        }
        case 3u: {
            let across = unit(cross(direction, select(z, x, abs(direction.z) >= 0.99)));
            return mat2x3<f32>(across, cross(direction, across));
        }
        case 5u: {
            return mat2x3<f32>(direction, unit(cross(z, direction)));
        }
        case 6u: {
            return mat2x3<f32>(direction, unit(cross(select(x, z, abs(direction.x) >= 0.99), direction)));
        }
        default: {
            return mat2x3<f32>(draw.distortion[0].xyz, draw.distortion[1].xyz);
        }
    }
}

fn halo3_particle_fog(out: ptr<function, VsOut>, at: vec3<f32>) {
    let eye = view.eye.xyz;
    let offset = at - eye;
    let distance = max(length(offset), 1e-6);
    let angle = dot(offset, draw.fog[0].xyz) / distance;
    let span = clamp(distance + draw.fog[0].w, 0.0, draw.fog[1].w);
    let datum = draw.fog[3].w;
    let heights = vec2<f32>(draw.fog[4].w, draw.fog[5].w);
    let eye_height = max(eye.z - datum, 0.0);
    let at_height = max(at.z - datum, 0.0);
    let delta = eye_height - at_height;
    var integral = exp(-eye_height / heights) * span;
    if (delta * delta > 0.001) {
        integral = (exp(-at_height / heights) - exp(-eye_height / heights)) * span * heights / delta;
    }
    let extinction = exp2(-draw.fog[2].xyz * integral.y - draw.fog[3].xyz * integral.x);
    let phase = draw.fog[4].xyz * (1.0 + angle * angle)
        + draw.fog[5].xyz * pow(max(draw.fog[2].w - draw.fog[6].x * angle, 1e-6), -1.5);
    (*out).color = vec4<f32>((*out).color.rgb * extinction, (*out).color.a);
    (*out).add = draw.fog[1].xyz * phase * (1.0 - extinction) * draw.fog[7].y;
}

fn effect_vertex(at: vec3<f32>, sides: mat2x3<f32>, uv: vec2<f32>, sprite: vec2<f32>, next: vec2<f32>, color: vec4<f32>, extra: vec3<f32>) -> VsOut {
    let clip = view.view_projection * vec4<f32>(at, 1.0);
    let right = draw.distortion[0].xyz;
    let up = draw.distortion[1].xyz;
    var out: VsOut;
    out.clip = vec4<f32>(clip.x, -clip.y, clip.z, clip.w);
    out.depth = dot(draw.distortion[2].xyz, at - view.eye.xyz);
    out.lean = vec4<f32>(dot(right, sides[0]), dot(up, sides[0]), dot(right, sides[1]), dot(up, sides[1]));
    out.normal = unit(cross(sides[0], sides[1]));
    out.billboard = uv;
    out.sprite = sprite;
    out.next_sprite = next;
    out.color = color;
    out.extra = extra;
    if (draw.fog[7].x > 0.5) {
        let fog = reach_particle_fog(at);
        out.color = vec4<f32>(out.color.rgb * fog.a, out.color.a);
        out.add = fog.rgb * draw.fog[7].y;
    }
    if (draw.fog[7].z > 0.5) {
        out.color.a *= h2_particle_fog(at);
    }
    if (draw.fog[7].w > 0.5) {
        halo3_particle_fog(&out, at);
    }
    return out;
}

@vertex
fn vs_billboard(@builtin(vertex_index) index: u32) -> VsOut {
    let row = index / 4u * 20u;
    let center = corner3(row);
    let axes = basis(center, corner3(row + 4u));
    let angle = corners[row + 3u];
    let c = cos(angle);
    let s = sin(angle);
    let rotated = mat2x3<f32>(axes[0] * c + axes[1] * s, axes[1] * c - axes[0] * s);
    let uv = vec2<f32>(f32(index & 1u), 1.0 - f32((index >> 1u) & 1u));
    let registration = corner2(row + 16u);
    let size = corners[row + 7u];
    let planar = (uv * draw.geometry.xy + registration) * vec2<f32>(corners[row + 8u], 1.0);
    let at = center + (rotated * planar) * size;
    let frames = bitcast<u32>(corners[row + 9u]);
    let mirrored = vec2<bool>((frames & 256u) != 0u, (frames & 512u) != 0u);
    let sample_uv = select(uv, vec2<f32>(1.0) - uv, mirrored);
    let first = draw.frames[frames & 15u];
    let second = draw.frames[(frames >> 4u) & 15u];
    let blend = f32(frames >> 16u) / 65535.0;
    let factors = vec2<f32>(1.0) / mix(vec2<f32>(draw.uv_scale.x), vec2<f32>(draw.uv_scale.y), vec2<f32>(1.0 + blend, blend) * 0.5);
    let uv_scale = select(vec2<f32>(1.0), factors, draw.uv_scale.z > 0.5);
    let centered = sample_uv - vec2<f32>(0.5);
    let sprite = select(first.xy + first.zw * (centered * uv_scale.x + vec2<f32>(0.5)) + abs(first.zw) * draw.scroll, sample_uv, draw.fade.z > 0.5);
    let next = select(second.xy + second.zw * (centered * uv_scale.y + vec2<f32>(0.5)) + abs(second.zw) * draw.scroll, sample_uv, draw.fade.z > 0.5);
    var lean = mat2x3<f32>(rotated[0] * size * draw.geometry.x, rotated[1] * size * draw.geometry.y);
    if (draw.distortion[3].x > 0.5 && draw.geometry.w != 0.0) {
        let axis = rotated * vec2<f32>(-planar.y, planar.x) / (length(planar) + 0.0001);
        lean = mat2x3<f32>(rotate_axis(lean[0], axis, draw.geometry.w * 1.57079632679), rotate_axis(lean[1], axis, draw.geometry.w * 1.57079632679));
    }
    var out = effect_vertex(at, lean, sample_uv, sprite, next, corner4(row + 12u), vec3<f32>(blend, corners[row + 19u], corners[row + 18u]));
    let normal = unit(cross(rotated[0], rotated[1]));
    out.normal = select(normal, unit(normal + unit(rotated * planar)), draw.geometry.w > 0.0);
    if (draw.fade.w > 0.5) {
        let ambient = select(draw.lighting[0].xyz / 3.5449077018, draw.lighting[0].xyz, draw.fade.w > 1.5);
        out.color = vec4<f32>(out.color.rgb * ambient, out.color.a);
    }
    let near = corner2(row + 10u);
    var fade = 0.0;
    if (out.depth > near.y) {
        fade = clamp((out.depth - near.y) * near.x, 0.0, 1.0);
    }
    out.color.a *= fade;
    if (draw.fade.x > 0.0) {
        let incidence = asin(clamp(abs(dot(unit(at - view.eye.xyz), out.normal)), 0.0, 1.0));
        out.color.a *= clamp((incidence - draw.fade.y) * draw.fade.x, 0.0, 1.0);
    }
    return out;
}

@vertex
fn vs_explicit(@builtin(vertex_index) index: u32) -> VsOut {
    let row = index * 12u;
    let at = corner3(row);
    let uv = corner2(row + 3u);
    var color = corner4(row + 5u);
    color.a *= corners[row + 10u];
    let extra = vec3<f32>(0.0, corners[row + 11u], corners[row + 9u]);
    if (draw.corner_details.x != 0u) {
        let detail = draw.corner_details.x + (index - draw.corner_details.y) * 17u;
        let sides = mat2x3<f32>(corner3(detail + 4u), corner3(detail + 7u));
        var out = effect_vertex(at, sides, corner2(detail + 2u), uv, corner2(detail), color, vec3<f32>(corners[detail + 16u], extra.yz));
        out.normal = corner3(detail + 10u);
        out.add += corner3(detail + 13u);
        return out;
    }
    let axes = mat2x3<f32>(draw.distortion[0].xyz, draw.distortion[1].xyz);
    return effect_vertex(at, axes, uv, uv, uv, color, extra);
}
";

/// Reach's particle fog as one draw reads it (`compute_scattering` in
/// `shared\atmosphere.fx`, the vertex shader's): the fog table's
/// `s_atmosphere_precomputed_LUT_constants` (`lut_data[0..4]`), the fog light
/// (`s_fog_light_constants`, `fog_data0..2`), and `v_exposure.x`, which the
/// in-scatter is added at. The table is the level's fog table target, which
/// the particle material binds where it is given one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachParticleFog {
    pub lut: [[f32; 4]; 4],
    pub light: [[f32; 4]; 3],
    pub exposure: f32,
}

/// MCC's PC distortion range (`compute_normalized_distortion`: "on PC use
/// [0, 1] range instead", `distortion × 1024 / 32767`).
pub const DISTORTION_PC_RANGE: f32 = 1024.0 / 32767.0;

/// `_render_method_extern_screen_constants` for `view` (Ares
/// `render_method_submit.cpp`, the extern's case): `1 / width`,
/// `1 / height`, and `height / (2 tan(fov_y / 2))`, the pixels one unit
/// spans one unit ahead.
///
/// Measuring the span through the camera rather than a single matrix
/// coefficient also works for an orbit or orthographic camera.
pub fn screen_constants(view: &View) -> [f32; 3] {
    let [width, height] = view.size.map(|n| n.max(1) as f32);
    [1.0 / width, 1.0 / height, height * unit_span(view) * 0.5]
}

/// How much of the frame's height, in normalised device units, one world
/// unit across the view spans one unit ahead of the eye (0 where either
/// point has no place on the screen).
fn unit_span(view: &View) -> f32 {
    unit_spans(view)[1]
}

/// `unit_span` across and up: the frame's width and height, in normalised
/// device units, one world unit spans one unit ahead of the eye; at `d`
/// ahead it spans this over `d` (the view distance, not the clip w). The
/// standard projection's `P₀₀` and `P₁₁`, measured through the view's own
/// matrix, so it holds for the object view too (whose depth sits in eye y,
/// where `P₁₁` is 0 for a centred shot).
pub fn unit_spans(view: &View) -> [f32; 2] {
    let frame = blam_sim::render::render_view::view_frame_of(view);
    let ahead: [f32; 3] = std::array::from_fn(|k| frame.eye[k] + frame.forward[k]);
    let low = view.clip(ahead);
    if low[3].abs() <= f32::EPSILON {
        return [0.0; 2];
    }
    let span = |axis: [f32; 3], at: usize| {
        let high = view.clip(std::array::from_fn(|k| ahead[k] + axis[k]));
        if high[3].abs() <= f32::EPSILON {
            return 0.0;
        }
        (high[at] / high[3] - low[at] / low[3]).abs()
    };
    [span(frame.right, 0), span(frame.up, 1)]
}

/// What a particle's color is multiplied by for the dark target
/// (`CONVERT_TO_RENDER_TARGET_FOR_BLEND`, Halo 3's and ODST's `blend.fx`):
/// light is divided by `DARK_COLOR_MULTIPLIER`, but a multiply's factor goes
/// to both targets as it is (`convert_to_render_target_multiplicative`).
fn dark_scale(blend: AlphaBlendMode) -> f32 {
    match blend {
        AlphaBlendMode::Multiply | AlphaBlendMode::DoubleMultiply => 1.0,
        _ => DARK_COLOR_MULTIPLIER.recip(),
    }
}

/// The program, with each albedo option's number written in.
const PARTICLE_WGSL: &str = r#"
struct Draw {
    // albedo, black point, multiply, lit
    mode0: vec4<f32>,
    // premultiplied, alpha test, the dark output's scale, per-pixel smooth
    mode1: vec4<f32>,
    // tint, distortion scale
    tint: vec4<f32>,
    // modulation, alpha modulation, depth fade range, sphere warp
    shape: vec4<f32>,
    // the added light, palette shift
    add: vec4<f32>,
    base_xform: vec4<f32>,
    second_xform: vec4<f32>,
    // plasma reads its second noise at the second sprite, unit particle alpha, contrast scale, offset
    mode2: vec4<f32>,
    // the view's clip z and w along its forward axis: a, b, c, e
    depth: vec4<f32>,
    reach_light: array<vec4<f32>, 3>,
    // The camera's right (w: screen_constants.z, pixels a unit spans a
    // unit ahead), up (w: 1 / width) and forward (w: 1 / height) axes;
    // then x: a distortion particle, y: MCC's PC range.
    distortion: array<vec4<f32>, 4>,
    // Reach's particle fog: the LUT constants (lut_data[0..4]), the fog
    // light (fog_data0..2), then x: on, y: v_exposure.x. z: Halo 2's
    // particle fog on, its c12..c15 in the first four.
    fog: array<vec4<f32>, 8>,
    // The sampler LOD bias of the base, alpha, palette and second maps
    // (Reach's `MipLODBias`; 0 for Halo 3 and ODST).
    lod_bias: vec4<f32>,
    lighting: array<vec4<f32>, 10>,
    geometry: vec4<f32>,
    fade: vec4<f32>,
    uv_scale: vec4<f32>,
    scroll: vec2<f32>,
    corner_details: vec2<u32>,
    // Halo 2's `particle_plasma`: color_medium (w: a model's), color_wide,
    // color_sharp.
    h2_plasma: array<vec4<f32>, 3>,
    frames: array<vec4<f32>, 16>,
};
@group(3) @binding(1) var<uniform> draw: Draw;
@group(1) @binding(0) var base_map: texture_2d<f32>;
@group(1) @binding(1) var base_sampler: sampler;
@group(1) @binding(2) var alpha_map: texture_2d<f32>;
@group(1) @binding(3) var alpha_sampler: sampler;
@group(1) @binding(4) var palette_map: texture_2d<f32>;
@group(1) @binding(5) var palette_sampler: sampler;
@group(1) @binding(6) var second_map: texture_2d<f32>;
@group(1) @binding(7) var second_sampler: sampler;
@group(1) @binding(8) var scene_depth: texture_depth_2d;
@group(1) @binding(10) var fog_table: texture_2d<f32>;
@group(1) @binding(11) var fog_sampler: sampler;

// Halo 2's particle fog (`particle.vertex_shader`'s `r8` block, c12..c15
// in `fog[0..4]`): what the atmospheric and planar fogs let through at
// `world`, which the particle's alpha is multiplied by.
fn h2_particle_fog(world: vec3<f32>) -> f32 {
    let p = vec4<f32>(world, 1.0);
    let depth = h2_fog_ramp(dot(p, draw.fog[1]));
    let distance = h2_fog_ramp(dot(p, draw.fog[2]));
    let atmospheric = h2_fog_ramp(dot(p, draw.fog[0]));
    let above = 1.0 - min(depth + distance, 1.0);
    let inside = 1.0 - distance;
    let c15 = draw.fog[3];
    let planar = (c15.x * (inside * inside - above * above) + above * above) * c15.w;
    return (1.0 - (1.0 - atmospheric) * (1.0 - atmospheric) * c15.z) * (1.0 - planar);
}

// `min(max(1 - t, 0)², 1)`.
fn h2_fog_ramp(t: f32) -> f32 {
    let r = max(1.0 - t, 0.0);
    return min(r * r, 1.0);
}

// Reach's `get_atmosphere_fog_optimized_LUT` with its fog light
// (`shared\atmosphere_core.fx`, `atmosphere_lut.fx`): (inscatter, extinction).
fn reach_particle_fog(world: vec3<f32>) -> vec4<f32> {
    let eye = view.eye.xyz;
    var direction = world - eye;
    let distance = length(direction);
    direction = direction / max(distance, 1e-6);
    let lut0 = draw.fog[0];
    let lut1 = draw.fog[1];
    let lut2 = draw.fog[2];
    let z_geom = abs(world.z - eye.z) + 0.0001;
    let z_table = abs(clamp(world.z, lut0.z, lut0.w) - lut1.z) + 0.0001;
    let x = clamp(sqrt(distance * lut0.y * z_table / z_geom), 0.0, 1.0);
    let relative = max(world.z - lut0.z, 0.0001);
    let y = clamp(exp2(log2(relative) * lut2.x - lut2.y), 0.0, 1.0);
    var fog = textureSampleLevel(fog_table, fog_sampler, vec2<f32>(x, y), 0.0);
    fog = vec4<f32>(fog.rgb * fog.rgb, fog.a);
    let light0 = draw.fog[4];
    let light1 = draw.fog[5];
    let light2 = draw.fog[6];
    var scale = 1.0 - fog.a;
    scale = clamp((scale - light2.z) / (1.0 - light2.z), 0.0, 1.0);
    scale = pow(max(scale, 0.0000001), light2.y);
    let ratio = clamp(dot(direction, light0.xyz) * light0.w + light1.w, 0.0, 1.0);
    let light = light1.xyz * pow(ratio, light2.x);
    return vec4<f32>(fog.rgb + scale * light, fog.a);
}

const ALBEDO_DIFFUSE_BILLBOARD_ALPHA: i32 = $DIFFUSE_BILLBOARD_ALPHA;
const ALBEDO_DIFFUSE_SPRITE_ALPHA: i32 = $DIFFUSE_SPRITE_ALPHA;
const ALBEDO_PALETTE: i32 = $PALETTE;
const ALBEDO_PALETTE_BILLBOARD_ALPHA: i32 = $PALETTE_BILLBOARD_ALPHA;
const ALBEDO_PALETTE_SPRITE_ALPHA: i32 = $PALETTE_SPRITE_ALPHA;
const ALBEDO_DIFFUSE_MODULATED: i32 = $DIFFUSE_MODULATED;
const ALBEDO_PALETTE_GLOW: i32 = $PALETTE_GLOW;
const ALBEDO_PALETTE_PLASMA: i32 = $PALETTE_PLASMA;
const ALBEDO_H2_TINT: i32 = $H2_TINT;
const ALBEDO_H2_MULTIPLY_ADD: i32 = $H2_MULTIPLY_ADD;
const ALBEDO_H2_DISTORTION: i32 = $H2_DISTORTION;
const ALBEDO_PALETTE_2D_PLASMA: i32 = $PALETTE_2D_PLASMA;
const ALBEDO_H2_PLASMA: i32 = $H2_PLASMA;

@group(2) @binding(0) var<storage, read> corners: array<f32>;

fn corner2(at: u32) -> vec2<f32> {
    return vec2<f32>(corners[at], corners[at + 1u]);
}

fn corner3(at: u32) -> vec3<f32> {
    return vec3<f32>(corners[at], corners[at + 1u], corners[at + 2u]);
}

fn corner4(at: u32) -> vec4<f32> {
    return vec4<f32>(corners[at], corners[at + 1u], corners[at + 2u], corners[at + 3u]);
}

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) sprite: vec2<f32>,
    @location(1) next_sprite: vec2<f32>,
    @location(2) billboard: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) extra: vec3<f32>,
    // A distortion's tangent and binormal in view space (right, up).
    @location(5) lean: vec4<f32>,
    @location(6) normal: vec3<f32>,
    // `m_depth`: the corner's distance along the view.
    @location(7) depth: f32,
    // `m_color_add` past the constant self-illumination: the fog's in-scatter.
    @location(8) add: vec3<f32>,
};

// The distance along the view a depth-buffer value stands for.
fn view_depth(window: f32) -> f32 {
    let t = draw.depth;
    return (t.x + window * t.y) / (t.z + window * t.w);
}

// `sample_diffuse`; `other` is the second sprite, which only the plasmas read.
fn albedo_at(sprite: vec2<f32>, other: vec2<f32>, billboard: vec2<f32>, row: f32, particle_alpha: f32, depth_fade: f32) -> vec4<f32> {
    let albedo = i32(draw.mode0.x + 0.5);
    let external_alpha = particle_alpha * depth_fade;
    if (albedo == ALBEDO_DIFFUSE_MODULATED) {
        let diffuse = textureSampleBias(base_map, base_sampler, sprite, draw.lod_bias.x);
        let brightness = dot(diffuse.rgb, diffuse.rgb) / sqrt(3.0);
        return vec4<f32>(diffuse.rgb * mix(draw.tint.xyz, vec3<f32>(1.0), vec3<f32>(draw.shape.x * brightness)), diffuse.a);
    }
    if (albedo == ALBEDO_PALETTE_GLOW) {
        let ramp = textureSampleBias(base_map, base_sampler, sprite, draw.lod_bias.x).g;
        let glow = row * ramp;
        return vec4<f32>(clamp(draw.tint.xyz * glow * pow(2.0, glow * 6.0), vec3<f32>(0.0), vec3<f32>(1.0)), ramp);
    }
    if (albedo == ALBEDO_PALETTE_PLASMA || albedo == ALBEDO_PALETTE_2D_PLASMA) {
        var second = sprite;
        if (draw.mode2.x > 0.5) {
            second = other;
        }
        let noise_a = textureSampleBias(base_map, base_sampler, sprite * draw.base_xform.xy + draw.base_xform.zw, draw.lod_bias.x).r;
        let noise_b = textureSampleBias(second_map, second_sampler, second * draw.second_xform.xy + draw.second_xform.zw, draw.lod_bias.w).r;
        let alpha = textureSampleBias(alpha_map, alpha_sampler, billboard, draw.lod_bias.y).a;
        if (albedo == ALBEDO_PALETTE_2D_PLASMA) {
            var index = clamp(abs(noise_a - noise_b), 0.0, 1.0);
            index = clamp(index + (1.0 - alpha * particle_alpha) * draw.add.w, 0.0, 1.0);
            return vec4<f32>(textureSampleBias(palette_map, palette_sampler, vec2<f32>(index, depth_fade), draw.lod_bias.z).rgb, alpha);
        }
        let index = clamp(abs(noise_a - noise_b) + (1.0 - alpha * external_alpha) * draw.shape.y, 0.0, 1.0);
        return vec4<f32>(textureSampleBias(palette_map, palette_sampler, vec2<f32>(index, row), draw.lod_bias.z).rgb, alpha);
    }
    let base = textureSampleBias(base_map, base_sampler, sprite, draw.lod_bias.x);
    var tone = base;
    if (albedo >= ALBEDO_PALETTE && albedo <= ALBEDO_PALETTE_SPRITE_ALPHA) {
        var index = clamp(base.r + (1.0 - depth_fade * particle_alpha) * draw.add.w, 0.0, 1.0);
        if (draw.add.w == 0.0) {
            index = base.r;
        }
        tone = textureSampleBias(palette_map, palette_sampler, vec2<f32>(index, row), draw.lod_bias.z);
    }
    if (albedo == ALBEDO_DIFFUSE_BILLBOARD_ALPHA || albedo == ALBEDO_PALETTE_BILLBOARD_ALPHA) {
        tone.a = textureSampleBias(alpha_map, alpha_sampler, billboard, draw.lod_bias.y).a;
    } else if (albedo == ALBEDO_DIFFUSE_SPRITE_ALPHA || albedo == ALBEDO_PALETTE_SPRITE_ALPHA) {
        tone.a = textureSampleBias(alpha_map, alpha_sampler, sprite, draw.lod_bias.y).a;
    }
    return tone;
}

// `accum_pixel` (Halo 3's and ODST's `render_target.fx`): the main lit
// target's color and the dark target's. A stage with one target takes
// `color` alone.
struct FsOut {
    @location(0) color: vec4<f32>,
    @location(1) dark_color: vec4<f32>,
};

// `0 mux EXPAND(R0a)*EXPAND(R0a)`: the plasma sharpened, chosen by `a`'s
// rounding as the kit's HLSL `lerp(0, e * e, round(a))` does.
fn h2_plasma_sharpen(a: f32) -> f32 {
    let expanded = 2.0 * clamp(a, 0.0, 1.0) - 1.0;
    return mix(0.0, expanded * expanded, round(a));
}

// `shaders_shader_passes_transparent_particle_plasma_0.psh` (a sprite) and
// `_1.psh` (a model), line by line: `noise_a` and `noise_b` are T0 and T1,
// `particle` is D1 (a sprite's) or D0 (a model's).
fn h2_plasma(noise_a: vec4<f32>, noise_b: vec4<f32>, particle: vec4<f32>) -> vec4<f32> {
    let model = draw.h2_plasma[0].w > 0.5;
    // R0= T0 - HALF_BIAS(T1); R0a= T1b - HALF_BIAS(T0b).
    let r0 = clamp(noise_a.rgb, vec3<f32>(0.0), vec3<f32>(1.0)) - clamp(noise_b.rgb, vec3<f32>(0.0), vec3<f32>(1.0)) + vec3<f32>(0.501961);
    var a = clamp(noise_b.b, 0.0, 1.0) - clamp(noise_a.b, 0.0, 1.0) + 0.501961;
    // R0a= OUT_SCALE_BY_4(SIGNED(R0a)*SIGNED(R0a) mux SIGNED(R0b)*SIGNED(R0b)): the plain plasma.
    a = 4.0 * mix(a * a, r0.b * r0.b, round(a));
    // T1= R0a.
    let plain = clamp(a, 0.0, 1.0);
    a = h2_plasma_sharpen(a);
    // R1= R0a*C0 + INVERT(R0a)*C1, with color_medium and color_wide.
    let tint = clamp(a, 0.0, 1.0) * draw.h2_plasma[0].rgb + (1.0 - clamp(a, 0.0, 1.0)) * draw.h2_plasma[1].rgb;
    a = h2_plasma_sharpen(h2_plasma_sharpen(a));
    // R0= R1*T1 + R0a*C0, with color_sharp.
    let colored = clamp(tint, vec3<f32>(0.0), vec3<f32>(1.0)) * plain + clamp(a, 0.0, 1.0) * draw.h2_plasma[2].rgb;
    // T1a= T1b (a model's: T1b*D0a); SRCCOLOR= T1a*EF, E the particle's color, F R0.
    var mask = plain;
    if (model) {
        mask = clamp(plain * clamp(particle.a, 0.0, 1.0), 0.0, 1.0);
    }
    let color = mask * clamp(particle.rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * clamp(colored, vec3<f32>(0.0), vec3<f32>(1.0));
    // SRCALPHA= D1a (a model's: 0).
    return vec4<f32>(color, select(clamp(particle.a, 0.0, 1.0), 0.0, model));
}

fn shade_particle(i: VsOut) -> FsOut {
    let albedo = i32(draw.mode0.x + 0.5);
    let distorts = draw.distortion[3].x > 0.5;
    if (albedo == ALBEDO_H2_PLASMA) {
        // Both noise maps are read at the quad's corner (a model's texture
        // coordinate) through their own rows.
        let noise_a = textureSample(base_map, base_sampler, i.billboard * draw.base_xform.xy + draw.base_xform.zw);
        let noise_b = textureSample(second_map, second_sampler, i.billboard * draw.second_xform.xy + draw.second_xform.zw);
        let color = h2_plasma(noise_a, noise_b, i.color);
        return FsOut(color, vec4<f32>(color.rgb * draw.mode1.z, color.a));
    }
    if (albedo == ALBEDO_H2_DISTORTION) {
        // `effect_shader_alphablend_distortion_0.psh` (U is the decode's
        // green, V its red): MCC makes `v8u8` an `R8G8_SNORM` texture,
        // so the shader's unsigned-to-signed
        // `bump - round(bump)` runs on bytes already signed.
        let signed_byte = round(textureSample(base_map, base_sampler, i.sprite).gr * 127.0);
        let signed_unit = max(signed_byte / 127.0, vec2<f32>(-1.0));
        let bump = signed_unit - round(signed_unit);
        // The targets keep OpenGL's rows (finding 7): the game's v runs down
        // the frame, these up.
        let screen = i.clip.xy / max(view.params.yz, vec2<f32>(1.0));
        let moved = screen + draw.shape.x / 64.0 * vec2<f32>(bump.x, -bump.y);
        let behind = textureSample(palette_map, palette_sampler, moved).rgb;
        if (i.color.a <= 0.0) {
            discard;
        }
        return FsOut(vec4<f32>(behind * i.color.rgb, i.color.a), vec4<f32>(0.0));
    }
    var depth_fade = 1.0;
    $DEPTH_FADE
    // Reach's `calc_warp` `sphere`: both sprites pushed out toward the rim.
    let rim = i.billboard * 2.0 - 1.0;
    var warp = vec2<f32>(0.0);
    if (draw.shape.w != 0.0) {
        warp = rim * dot(rim, rim) * dot(rim, rim) * draw.shape.w;
    }
    let sprite = i.sprite + warp;
    let next_sprite = i.next_sprite + warp;
    // Reach's beams sample with a `particle_alpha` of 1.
    var particle_alpha = i.color.a;
    if (draw.mode2.y > 0.5) {
        particle_alpha = 1.0;
    }
    var color = albedo_at(sprite, next_sprite, i.billboard, i.extra.y, particle_alpha, depth_fade);
    $BLEND_FRAMES
    if (distorts) {
        // `compute_normalized_distortion`: the map's push along the
        // particle's view-space sides, over its depth, in pixels
        // (`screen_constants.z`), times `distortion_scale` and MCC's PC range,
        // then in frame widths and heights (`screen_constants.xy`). The
        // map is read as sampled: MCC's DX11 build has no unsigned unpack
        // (`× 255/127 − 128/127` is `pc && DX_VERSION == 9` only), so an
        // unsigned map pushes 0..1 and a `dxn` (BC5_SNORM) −1..1.
        let map = color.xy;
        let displacement = vec2<f32>(map.x, -map.y) * draw.distortion[0].w * i.color.a * depth_fade;
        let frame = mat2x2<f32>(i.lean.xy, i.lean.zw) * displacement / max(i.depth, 1e-6);
        // "We now require pixel kill for correctness, because we don't use
        // depth test."
        if (dot(frame, frame) == 0.0) {
            discard;
        }
        let distortion = draw.tint.w * frame * draw.distortion[3].y;
        return FsOut(vec4<f32>(distortion * vec2<f32>(draw.distortion[1].w, draw.distortion[2].w), 0.0, 1.0), vec4<f32>(0.0));
    }
    color.a = color.a * depth_fade;
    if (draw.mode0.y > 0.5) {
        let black = i.extra.z;
        let middle = (black + 1.0) * 0.5;
        color.a = middle * clamp((color.a - black) / (middle - black), 0.0, 1.0) + clamp(color.a - middle, 0.0, 1.0);
    }
    if (draw.mode1.y > 0.5) {
        if (color.a < 0.5) {
            discard;
        }
        color.a = 1.0;
    }
    if (albedo == ALBEDO_H2_TINT) {
        var fourth = color.rgb * color.rgb;
        fourth = fourth * fourth;
        let toward = mix(fourth, color.rgb, i.color.rgb);
        color = vec4<f32>(mix(toward, color.rgb * i.color.rgb, vec3<f32>(draw.shape.x)), color.a * i.color.a);
    } else if (albedo == ALBEDO_H2_MULTIPLY_ADD) {
        color = vec4<f32>(color.rgb * i.color.rgb * i.color.a, color.a * i.color.a);
    } else {
        color = color * i.color;
    }
    if (draw.mode0.w > 0.5) {
        let ambient = 0.886227 * draw.lighting[0].xyz;
        let n = normalize(i.normal);
        let a = n * n.yzx;
        let b = vec4<f32>(n * n, 1.0 / 3.0);
        let first_order = vec3<f32>(dot(n, draw.lighting[1].xyz), dot(n, draw.lighting[2].xyz), dot(n, draw.lighting[3].xyz));
        let second_order = vec3<f32>(dot(a, draw.lighting[4].xyz), dot(a, draw.lighting[5].xyz), dot(a, draw.lighting[6].xyz));
        let third_order = vec3<f32>(dot(b, draw.lighting[7]), dot(b, draw.lighting[8]), dot(b, draw.lighting[9]));
        let full = ambient - 2.0 * 0.511664 * first_order - 2.0 * 0.429043 * second_order - 0.429043 * third_order;
        color = vec4<f32>(color.rgb * mix(ambient, full, vec3<f32>(color.a)) / 3.1415926535, color.a);
    }
    if (draw.mode1.w > 0.5) {
        // Reach's `per_pixel_smooth`: from the probe's dark to its bright.
        let cosine = dot(normalize(i.normal), draw.reach_light[0].xyz);
        let toward = pow(clamp(cosine * draw.mode2.z + draw.mode2.w, 0.0, 1.0), 3.0);
        color = vec4<f32>(color.rgb * mix(draw.reach_light[2].xyz, draw.reach_light[1].xyz, vec3<f32>(toward)), color.a);
    }
    if (draw.mode0.z > 0.5) {
        color = vec4<f32>(mix(vec3<f32>(1.0), color.rgb, vec3<f32>(color.a)), color.a);
    } else {
        color = vec4<f32>(color.rgb + draw.add.xyz + i.add, color.a);
    }
    // `convert_to_render_target_premultiplied_alpha`.
    if (draw.mode1.x > 0.5 && albedo != ALBEDO_H2_MULTIPLY_ADD) {
        color = vec4<f32>(color.rgb * color.a, color.a);
    }
    return FsOut(color, vec4<f32>(color.rgb * draw.mode1.z, color.a));
}
"#;

const DEPTH_FADE_WGSL: &str = r"
    if (draw.shape.z > 0.0 || draw.distortion[3].z > 0.5) {
        let size = vec2<i32>(textureDimensions(scene_depth));
        let scale = vec2<f32>(size) / max(view.params.yz, vec2<f32>(1.0));
        let texel = clamp(vec2<i32>(i.clip.xy * scale), vec2<i32>(0), size - vec2<i32>(1));
        let scene = textureLoad(scene_depth, texel, 0);
        if (draw.distortion[3].z > 0.5 && i.clip.z < scene) {
            discard;
        }
        if (draw.shape.z > 0.0) {
            let behind = view_depth(scene) - view_depth(i.clip.z);
            depth_fade = clamp(behind / draw.shape.z, 0.0, 1.0);
        }
    }
";

const BLEND_FRAMES_WGSL: &str = r"
    let second = albedo_at(next_sprite, sprite, i.billboard, i.extra.y, particle_alpha, depth_fade);
    color = mix(color, second, vec4<f32>(i.extra.x));
";

/// The program's source, each albedo option's number written in from the
/// option it stands for.
fn particle_source() -> String {
    let numbers = [
        ("$DIFFUSE_BILLBOARD_ALPHA", ParticleAlbedo::DiffuseBillboardAlpha),
        ("$DIFFUSE_SPRITE_ALPHA", ParticleAlbedo::DiffuseSpriteAlpha),
        // Before `$PALETTE`, which is a prefix of these.
        ("$PALETTE_BILLBOARD_ALPHA", ParticleAlbedo::PaletteBillboardAlpha),
        ("$PALETTE_SPRITE_ALPHA", ParticleAlbedo::PaletteSpriteAlpha),
        ("$PALETTE_GLOW", ParticleAlbedo::PaletteGlow),
        ("$PALETTE_PLASMA", ParticleAlbedo::PalettePlasma),
        ("$PALETTE_2D_PLASMA", ParticleAlbedo::Palette2dPlasma),
        ("$PALETTE", ParticleAlbedo::Palette),
        ("$DIFFUSE_MODULATED", ParticleAlbedo::DiffuseModulated),
        ("$H2_TINT", ParticleAlbedo::BrightTint),
        ("$H2_MULTIPLY_ADD", ParticleAlbedo::MultiplyAdd),
        ("$H2_DISTORTION", ParticleAlbedo::FrameDistortion),
        ("$H2_PLASMA", ParticleAlbedo::H2Plasma),
    ];
    numbers.iter().fold(PARTICLE_WGSL.to_owned(), |text, (name, albedo)| text.replace(name, &(*albedo as i32).to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Halo 2's `particle_plasma` gives the program its noise maps' rows in
    /// the two transforms and its three colors after the lighting, with the
    /// model's flag; the frames move past them. A look without it leaves
    /// those rows empty.
    #[test]
    fn a_halo_2_plasma_writes_its_rows() {
        use blam_sim::effects::particles_halo2::H2PlasmaLook;
        let mut rows = [[1.0, 1.0, 0.0, 0.0]; blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS];
        rows[0] = [2.0, 3.0, 0.25, 0.5];
        rows[1] = [4.0, 5.0, 0.0, 0.75];
        let plasma = H2PlasmaLook {
            colors: [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]],
            color_animations: Default::default(),
            rows,
            animated_rows: Vec::new(),
            model: true,
        };
        let mut shader = SpriteShader::plain(AlphaBlendMode::Additive);
        shader.albedo = ParticleAlbedo::H2Plasma;
        shader.h2_plasma = Some(Arc::new(plasma));
        let rows = particle_look_rows(&shader, None, GameId::Halo2, ParticleReads::default());
        assert_eq!(rows[0][0], ParticleAlbedo::H2Plasma as i32 as f32);
        assert_eq!(rows[5], [2.0, 3.0, 0.25, 0.5]);
        assert_eq!(rows[6], [4.0, 5.0, 0.0, 0.75]);
        assert_eq!(rows[39], [0.1, 0.2, 0.3, 1.0]);
        assert_eq!(rows[40], [0.4, 0.5, 0.6, 0.0]);
        assert_eq!(rows[41], [0.7, 0.8, 0.9, 0.0]);
        let plain = particle_look_rows(&SpriteShader::plain(AlphaBlendMode::Additive), None, GameId::Halo2, ParticleReads::default());
        assert_eq!(plain[39..42], [[0.0; 4]; 3]);
    }

    #[test]
    fn reach_full_resolution_does_not_light_smoke() {
        let mut shader = SpriteShader::plain(AlphaBlendMode::AlphaBlend);
        shader.lit_pixels = true;
        let rows = |shader: &SpriteShader| particle_look_rows(shader, None, GameId::HaloReach, ParticleReads::default());
        assert_eq!(rows(&shader)[0][3], 0.0, "SmokeLighting decodes to None");
        shader.lighting = ParticleLighting::Directional;
        assert_eq!(rows(&shader)[0][3], 1.0, "ordinary per-pixel lighting survives");
    }

    #[test]
    fn lit_particles_on_an_object_page_turn_with_the_studio_light() {
        use blam_sim::render::render_objects_static_lighting::probe_heading;
        assert_eq!(studio_particle_lighting(None), None, "the Default light keeps the default probe");
        assert_eq!(studio_particle_lighting(Some([0.0; 3])), Some([[0.0; 4]; 10]), "no light, as the object");
        let from = |angle: f32| studio_particle_lighting(Some([angle.cos(), angle.sin(), 0.5])).expect("a light");
        let default = crate::effects::particle_system::default_probe_lighting();
        let heading = probe_heading();
        for (row, want) in from(heading).iter().zip(&default) {
            for (got, want) in row.iter().zip(want) {
                assert!((got - want).abs() < 1e-4, "toward the probe's own heading it is the default probe");
            }
        }
        let side = from(heading + std::f32::consts::FRAC_PI_2);
        assert_ne!(side, default);

        // A particle with no sample of its own reads it.
        let shader = SpriteShader::plain(AlphaBlendMode::AlphaBlend);
        let terms = EffectViewTerms { studio_lighting: Some(side), ..EffectViewTerms::default() };
        let view = ParticleViewConstants { depth: [0.0; 4], axes: [[0.0; 4]; 3], height: 1 };
        let reads = ParticleReads::default();
        let baked = particle_look_rows(&shader, None, GameId::Halo3, reads);
        let rows = particle_rows(baked, &shader, reads, &terms, &view, false, None);
        assert_eq!(rows[25..35], side[..]);
        let rows = particle_rows(baked, &shader, reads, &EffectViewTerms::default(), &view, false, None);
        assert_eq!(rows[25..35], default[..]);
    }
}
