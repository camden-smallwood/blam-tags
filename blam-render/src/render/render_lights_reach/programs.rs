//! The shader of a Reach light over the finished picture: the kit's
//! `lights\light_apply*.hlsl` in WGSL, one text for every kind. The game's
//! eight pixel shaders (`99 + combination`, table `0x1423C7E00`: frustum,
//! highlight, gel) and the one with a shadow (`0x140B98A90`) differ by what the
//! light has, which stands in the block of the draw.
//!
//! Point lights use the shared sphere mesh. For a frustum the vertex shader
//! shapes a cube into the pyramid that holds its rectangular projection
//! (`0x140B98A90`). Nothing outside the analytic light receives color.

use std::sync::Arc;

use blam_shade::engine_constants::DRAW_WGSL;
use blam_shade::interface::TextureKind;
use blam_shade::stage::ShaderStage;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_view::{MAT4_IDENTITY, View, invert, look_along, reversed_projection};
use blam_tags::math::real_math::BoundingSphere;

use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
use crate::rasterizer::rasterizer_wgsl::{TO_CLIP_WGSL, WORLD_AT_WGSL};
use crate::render::render_frame_ids::TargetId;
use crate::render::render_light_patterns::LightImage;
use crate::render::render_lights_screen::{InlineLights, screen_light_state};
use crate::render::render_stages::TargetRef;
use crate::render::render_view_features::view_exposures;
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialPasses, MaterialTexture, PassRef, VertexKind, next_revision,
};
use crate::render_methods::shader_pass::{DrawSlots, ShaderPass};

/// The entry of a light's volume.
pub(super) const LIGHT: EntryName = EntryName("reach_screen_light");

/// The pictures of all gels a world's lights can throw. A light names one by
/// its place here.
pub(super) type Gels = Arc<[LightImage]>;

// ---------------------------------------------------------------------------
// One light's numbers

/// The shadow of one light this frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct LampShadow {
    /// 0..=1.
    pub strength: f32,
    /// Texels of the map's used square.
    pub side: u32,
    /// How far the light itself stands before the tip of its frustum: nothing
    /// nearer casts.
    pub tip: f32,
}

/// What a light's volume is drawn with. It travels in the view's
/// [`InlineLights`] under the volume's instance.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct LightRecord {
    /// `ReachScreenLight::rows`.
    pub rows: [[f32; 4]; 8],
    /// Its place in [`Gels`].
    pub gel: Option<u32>,
    pub shadow: Option<LampShadow>,
    /// It belongs to an object or an effect, not to the level.
    pub moves: bool,
    pub scissor: [u32; 4],
}

/// Rows of [`InlineLights`] a [`LightRecord`] takes.
const RECORD_ROWS: u8 = 3;

impl LightRecord {
    /// Adds the record of the volume at `instance`. `by_slot` is in order only
    /// once the caller has sorted it.
    pub fn put(&self, instance: u32, into: &mut InlineLights) {
        let first = into.rows.len() as u32;
        let [a, b, c, d, e, f, g, h] = self.rows;
        // -1 where there is no gel or no map: both count from 0.
        let gel = [self.gel.map_or(-1.0, |gel| gel as f32), if self.moves { 1.0 } else { 0.0 }, 0.0, 0.0];
        let shadow = self.shadow.map_or([-1.0, 0.0, 0.0, 0.0], |shadow| [shadow.strength, shadow.side as f32, shadow.tip, 0.0]);
        into.rows.push([a, b, c, d, e]);
        into.rows.push([f, g, h, gel, shadow]);
        into.rows.push([self.scissor.map(|pixel| pixel as f32), [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]]);
        into.by_slot.push((instance, first, RECORD_ROWS));
    }

    /// The record of the volume at `instance`.
    pub fn of(lights: &InlineLights, instance: u32) -> Option<Self> {
        let at = lights.by_slot.binary_search_by_key(&instance, |(slot, ..)| *slot).ok()?;
        let (_, first, count) = *lights.by_slot.get(at)?;
        if count != RECORD_ROWS {
            return None;
        }
        let first = first as usize;
        let [a, b, c, d, e] = *lights.rows.get(first)?;
        let [f, g, h, gel, shadow] = *lights.rows.get(first + 1)?;
        Some(Self {
            rows: [a, b, c, d, e, f, g, h],
            gel: (gel[0] >= 0.0).then_some(gel[0] as u32),
            shadow: (shadow[0] >= 0.0).then_some(LampShadow { strength: shadow[0], side: shadow[1] as u32, tip: shadow[2] }),
            moves: gel[1] > 0.5,
            scissor: lights.rows.get(first + 2)?[0].map(|pixel| pixel as u32),
        })
    }

    /// All it can light lies in this.
    pub fn ball(&self) -> BoundingSphere {
        let [x, y, z, end] = self.rows[0];
        BoundingSphere { center: [x, y, z], radius: end }
    }

    /// The camera a shadow map of this light is drawn from (`0x140B99580`): at
    /// the tip of the frustum, out to the light's end, and no nearer than the
    /// light itself. `None`: it has no map.
    pub fn camera(&self) -> Option<View> {
        let LampShadow { side, tip, .. } = self.shadow?;
        let xyz = |row: [f32; 4]| [row[0], row[1], row[2]];
        let [position, forward, _, up, _, frustum, ..] = self.rows;
        let end = position[3];
        let [tangent, aspect, is_frustum, _] = frustum;
        if !(is_frustum > 0.5 && end > 0.0 && tangent > 0.0 && aspect > 0.0) {
            return None;
        }
        let half_angle = (tangent * (1.0 + aspect * aspect).sqrt()).atan();
        if half_angle * 2.0 >= 3.1414928 {
            return None;
        }
        let near = tip.max(end / 100.0).min(end * 0.99);
        Some(View {
            position: xyz(position),
            view: look_along(xyz(position), xyz(forward), xyz(up)),
            projection: reversed_projection(2.0 * (tangent * aspect).atan(), 1.0 / aspect, near, Some(end)),
            size: [side; 2],
            forward: xyz(forward),
            ..View::default()
        })
    }
}

// ---------------------------------------------------------------------------
// The shader

/// The block of a draw, `light` in the shader; offsets in bytes.
const LIGHT_WGSL: &str = r"
struct Light {
    inverse_view_projection: mat4x4<f32>, // 0
    position: vec4<f32>,                  // 64: w the end
    forward: vec4<f32>,                   // 80: w 1 / (end - start)
    left: vec4<f32>,                      // 96: w cosine of the cutoff
    up: vec4<f32>,                        // 112: w ratio of the cone's falloff
    color: vec4<f32>,                     // 128: exposed; w power of the cone's falloff
    frustum: vec4<f32>,                   // 144: tangent to the left, times that upward, is a frustum, has a highlight
    clip_half: vec4<f32>,                 // 160: w has a clip box
    clip_center: vec4<f32>,               // 176
    gel: vec4<f32>,                       // 192: x 0 none, 1 flat, 2 cube
    shadow: vec4<f32>,                    // 208: x strength, y side in texels, 0 without a map
    shadow_matrix: mat4x4<f32>,           // 224: world to clip space of the map
};                                        // 288
@group(3) @binding(3) var<uniform> light: Light;
@group(1) @binding(0) var depth_buffer: texture_2d<f32>;
@group(1) @binding(2) var albedo_buffer: texture_2d<f32>;
@group(1) @binding(4) var normal_buffer: texture_2d<f32>;
@group(1) @binding(6) var gel_flat: texture_2d<f32>;
@group(1) @binding(7) var gel_flat_sampler: sampler;
@group(1) @binding(8) var gel_cube: texture_cube<f32>;
@group(1) @binding(9) var gel_cube_sampler: sampler;
@group(1) @binding(10) var shadow_map: texture_2d<f32>;

struct Volume {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) fade: f32,
};

@vertex
fn vs_light(@location(0) p: vec3<f32>, @builtin(instance_index) i: u32) -> Volume {
    let end = light.position.w;
    var world = light.position.xyz + p * end;
    if (light.frustum.z > 0.5) {
        let along = (p.x + 1.0) * 0.5 * end;
        let across = along * light.frustum.x;
        world = light.position.xyz
            + light.forward.xyz * along
            + light.left.xyz * (p.y * across)
            + light.up.xyz * (p.z * across * light.frustum.y);
    }
    var out: Volume;
    out.position = to_clip(view.view_projection * vec4<f32>(world, 1.0));
    // What of the volume lies past the far plane is still behind the picture.
    out.position.z = max(out.position.z, 0.0);
    out.fade = instances[i].fade;
    return out;
}

// `sample_percentage_closer_hq_PCF`: 8 x 8 texels, 7 x 7 of them between. The
// sixth offset repeats the fourth, in the kit's text as here.
fn unshadowed(world: vec3<f32>) -> f32 {
    let s = light.shadow_matrix * vec4<f32>(world, 1.0);
    let depth = s.z / s.w;
    if (s.w <= 0.0 || depth > 1.0 || depth < 0.0) {
        return 1.0;
    }
    let side = light.shadow.y;
    let p = (s.xy / s.w * 0.5 + vec2<f32>(0.5)) * side;
    let blend = fract(p + vec2<f32>(0.5));
    let last = side - 1.0;
    var offsets = array<f32, 8>(-3.5, -2.5, -1.5, -0.5, 0.5, -0.5, 2.5, 3.5);
    // Taken from the far corner of a texel: farther out, more.
    var bias = array<f32, 3>(0.001, 0.0011180340, 0.002);
    var sum = 0.0;
    for (var row = 0; row < 8; row++) {
        let row_weight = select(select(1.0, blend.y, row == 7), 1.0 - blend.y, row == 0);
        let row_edge = select(0, 1, row == 0 || row == 7);
        let y = i32(clamp(floor(p.y + offsets[row]), 0.0, last));
        for (var column = 0; column < 8; column++) {
            let weight = row_weight * select(select(1.0, blend.x, column == 7), 1.0 - blend.x, column == 0);
            let edge = row_edge + select(0, 1, column == 0 || column == 7);
            let x = i32(clamp(floor(p.x + offsets[column]), 0.0, last));
            let stored = textureLoad(shadow_map, vec2<i32>(x, y), 0).x;
            sum += weight * select(0.0, 1.0, depth + bias[edge] >= stored);
        }
    }
    return sum / 49.0;
}

@fragment
fn fs_light(in: Volume) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(in.position.xy);
    let depth = textureLoad(depth_buffer, pixel, 0).x;
    let world = world_at(light.inverse_view_projection, in.position.xy, depth);
    let from_light = world - light.position.xyz;
    let along = dot(from_light, light.forward.xyz);
    let across = dot(from_light, light.left.xyz);
    let high = dot(from_light, light.up.xyz);
    // The gel picks its level by the neighbors, so it is read before any pixel
    // is left out.
    var color = light.color.rgb;
    if (light.gel.x > 1.5) {
        color *= textureSample(gel_cube, gel_cube_sampler, vec3<f32>(high, across, along)).rgb;
    } else if (light.gel.x > 0.5) {
        let reach = max(along, 1e-6) * light.frustum.x;
        let uv = vec2<f32>(across / reach, high / (reach * light.frustum.y));
        color *= textureSample(gel_flat, gel_flat_sampler, vec2<f32>(0.5) - 0.5 * uv).rgb;
    }

    // What the light cannot reach goes by the depth alone.
    let away = length(from_light);
    if (depth <= 0.0 || away <= 0.0 || away >= light.position.w) {
        discard;
    }
    if (light.frustum.z > 0.5) {
        let reach = along * light.frustum.x;
        if (along <= 0.0 || abs(across) > reach || abs(high) > reach * light.frustum.y) {
            discard;
        }
    }
    if (light.clip_half.w > 0.5 && any(abs(vec3<f32>(along, across, high) - light.clip_center.xyz) > light.clip_half.xyz)) {
        discard;
    }
    var falloff = clamp((light.position.w - away) * light.forward.w, 0.0, 1.0);
    falloff *= falloff;
    let cone = clamp((along / away - light.left.w) * light.up.w, 0.0, 1.0);
    if (cone <= 0.0) {
        discard;
    }
    falloff *= pow(cone, light.color.w) * in.fade;

    let l = from_light / away;
    let normal = textureLoad(normal_buffer, pixel, 0) * 2.0 - 1.0;
    let n = normal.xyz;
    var albedo = textureLoad(albedo_buffer, pixel, 0);
    albedo.w = albedo.w * albedo.w;
    let cosine_lobe = clamp(dot(-l, n) + 0.06, 0.0, 1.0);
    var specular_lobe = vec3<f32>(0.0);
    if (light.frustum.w > 0.5 && normal.w < 1.0) {
        let power = 50.0 - (50.0 - 8.0) * normal.w / 0.66;
        let view_dir = -normalize(world - view.eye.xyz);
        let reflected = dot(view_dir, n) * n * 2.0 - view_dir;
        let s = max(clamp(dot(-l, reflected), 0.0, 1.0), 1e-8);
        specular_lobe = pow(s, power) * (1.0 + power) * albedo.rgb;
    }
    if (normal.w > 0.9) {
        albedo = vec4<f32>(0.09, 0.09, 0.09, 0.0);
    }
    let lobes = cosine_lobe / 3.14159265 * albedo.rgb + specular_lobe * albedo.w;
    if (light.shadow.y > 0.5) {
        falloff *= mix(1.0, unshadowed(world), light.shadow.x);
    }
    return vec4<f32>(color * falloff * lobes, 0.0);
}
";

/// The textures of [`LIGHT_WGSL`] in binding order.
const TEXTURES: &[TextureKind] = &[TextureKind::D2, TextureKind::D2, TextureKind::D2, TextureKind::D2, TextureKind::Cube, TextureKind::D2];

/// What a draw gives, in the order [`write_light`] sets them.
const DRAWN: &[&str] = &["light", "gel_flat", "gel_cube"];

/// The block's rows ([`LIGHT_WGSL`]).
type LightRows = [[f32; 4]; 18];

fn light_rows(record: &LightRecord, exposure: [f32; 4], view: &View, gel: Option<&LightImage>) -> LightRows {
    let mut rows = [[0.0; 4]; 18];
    rows[..4].copy_from_slice(&invert(&view.view_projection()).unwrap_or(MAT4_IDENTITY));
    rows[4..12].copy_from_slice(&record.rows);
    // `render_cheap_screenspace_lights` takes the exposure whole, all other
    // lights `g_exposure.r`.
    let exposed = if record.rows[7][3] > 0.5 { exposure[2] } else { exposure[0] };
    for channel in &mut rows[8][..3] {
        *channel *= exposed;
    }
    rows[12][0] = match gel {
        None => 0.0,
        Some(LightImage::Flat(_)) => 1.0,
        Some(LightImage::Cube(_)) => 2.0,
    };
    if let (Some(shadow), Some(camera)) = (record.shadow, record.camera()) {
        rows[13] = [shadow.strength, shadow.side as f32, 0.0, 0.0];
        rows[14..].copy_from_slice(&camera.view_projection());
    }
    rows
}

fn write_light(gels: &[LightImage], draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>) {
    let Some(record) = draw.frame.game.reach().and_then(|view| LightRecord::of(&view.lights.inline, draw.instance)) else { return };
    let gel = record.gel.and_then(|gel| gels.get(gel as usize));
    slots.set(0, UniformValue::Rows(&light_rows(&record, view_exposures(draw.frame).exposure, draw.view, gel)));
    match gel {
        Some(LightImage::Flat(texture)) => slots.texture(1, texture.clone()),
        Some(LightImage::Cube(texture)) => slots.texture(2, texture.clone()),
        None => {}
    }
}

fn light_source() -> String {
    format!("{DRAW_WGSL}{TO_CLIP_WGSL}{WORLD_AT_WGSL}{LIGHT_WGSL}")
}

/// The material of the lights' volumes. One that reads the shadow map is
/// another material than one that does not: a stage may only read a target it
/// names, and most lights have no map.
pub(super) fn light_material(gels: &Gels, shadowed: bool) -> Result<MaterialEntry, String> {
    let point = SamplerState::point_clamp();
    let source: Arc<str> = light_source().into();
    let stage = |entry: &str| ShaderStage::wgsl("reach screen light", source.clone(), entry);
    let mut pass = ShaderPass::wgsl(stage("vs_light"), Some(stage("fs_light")), TEXTURES)
        .entry(LIGHT)
        .layout(position_layout().id())
        .state(screen_light_state(false))
        .texture("depth_buffer", MaterialTexture::frame(TargetRef::Depth, point))
        .texture("albedo_buffer", MaterialTexture::frame(TargetRef::Frame(TargetId::Albedo), point))
        .texture("normal_buffer", MaterialTexture::frame(TargetRef::Frame(TargetId::Normal), point));
    if shadowed {
        pass = pass.texture("shadow_map", MaterialTexture::frame(TargetRef::Frame(TargetId::LightShadowMap), point));
    }
    let gels = gels.clone();
    let pass = pass.draw_values(DRAWN, Arc::new(move |draw, slots| write_light(&gels, draw, slots))).build()?;
    Ok(MaterialEntry { passes: Arc::new(LightPasses { revision: next_revision(), pass }), origin: None, wants_scope_camera: false })
}

/// A light's pass, held to the pixels the light can cover: another rectangle
/// for every draw.
struct LightPasses {
    revision: u64,
    pass: Arc<ShaderPass>,
}

impl MaterialPasses for LightPasses {
    fn revision(&self) -> u64 {
        self.revision
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        self.pass.pass(entry, vertex)
    }

    fn facts(&self, entry: EntryName) -> EntryFacts {
        self.pass.facts(entry)
    }

    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        self.pass.bind(entry, draw, out);
    }

    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        if let Some(record) = draw.frame.game.reach().and_then(|view| LightRecord::of(&view.lights.inline, draw.instance)) {
            out.scissor(record.scissor);
        }
        self.pass.bind_draw(entry, draw, out);
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        self.pass.images(visit);
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        self.pass.passes(visit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(frustum: [f32; 4], shadow: Option<LampShadow>) -> LightRecord {
        LightRecord {
            rows: [
                [1.0, 2.0, 3.0, 10.0],
                [1.0, 0.0, 0.0, 0.1],
                [0.0, 1.0, 0.0, 0.5],
                [0.0, 0.0, 1.0, 2.0],
                [4.0, 5.0, 6.0, 1.0],
                frustum,
                [10.0, 10.0, 10.0, 0.0],
                [0.0; 4],
            ],
            gel: None,
            shadow,
            moves: false,
            scissor: [10, 20, 30, 40],
        }
    }

    /// The text only meets a compiler when a level is loaded, and nothing else
    /// compares the block with the rows.
    #[test]
    fn the_shader_is_valid_and_its_block_is_as_long_as_its_rows() {
        let gels: Gels = Arc::from(Vec::new());
        for shadowed in [false, true] {
            if let Err(why) = light_material(&gels, shadowed) {
                panic!("{why}");
            }
        }
        let source = light_source();
        let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|error| panic!("{error:?}"));
        let block = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("Light")).map(|(_, ty)| &ty.inner);
        let Some(naga::TypeInner::Struct { span, .. }) = block else { panic!("the block is a struct") };
        assert_eq!(*span as usize, size_of::<LightRows>());
    }

    #[test]
    fn a_record_comes_back_from_the_table() {
        let mut lights = InlineLights::default();
        lights.rows.push([[7.0; 4]; 5]);
        let shadow = LampShadow { strength: 0.0, side: 512, tip: 0.25 };
        let first = LightRecord { gel: Some(0), moves: true, ..record([1.0, 1.0, 1.0, 0.0], Some(shadow)) };
        let second = record([1.0, 1.0, 0.0, 1.0], None);
        first.put(9, &mut lights);
        second.put(4, &mut lights);
        lights.by_slot.sort_unstable();
        assert_eq!(LightRecord::of(&lights, 9), Some(first));
        assert_eq!(LightRecord::of(&lights, 4), Some(second));
        assert_eq!(LightRecord::of(&lights, 5), None);
    }

    /// The map's camera covers the frustum the shader keeps the light to, from
    /// the light itself to its end, with the left half on the left.
    #[test]
    fn the_shadow_camera_sees_the_frustum() {
        let shadow = LampShadow { strength: 1.0, side: 256, tip: 0.5 };
        let camera = record([0.5, 2.0, 1.0, 0.0], Some(shadow)).camera().expect("a frustum with a map");
        let ndc = |along: f32, across: f32, high: f32| {
            let c = camera.clip([1.0 + along, 2.0 + across, 3.0 + high]);
            [c[0] / c[3], c[1] / c[3], c[2] / c[3]]
        };
        let corner = ndc(8.0, 4.0, 8.0);
        assert!((corner[0] + 1.0).abs() < 1e-4 && (corner[1] - 1.0).abs() < 1e-4, "{corner:?}");
        assert!((ndc(0.5, 0.0, 0.0)[2] - 1.0).abs() < 1e-4, "nearest at the light");
        assert!(ndc(10.0, 0.0, 0.0)[2].abs() < 1e-4, "farthest at its end");
        assert!(record([0.5, 2.0, 0.0, 0.0], Some(shadow)).camera().is_none(), "a sphere has no map");
    }

    /// A cheap light's color takes the view's exposure whole, a light of a tag
    /// or of the structure the scene's share (Sapien 0x140B96D36..0x140B96D50
    /// hands `render_cheap_light` its own exposure). Nothing else of the
    /// record is exposed.
    #[test]
    fn screen_lights_take_the_gl_previews_exposure_and_fade() {
        let exposure = [0.25, 0.0, 2.0, 0.0];
        let color = |cheap: bool| {
            let mut light = record([1.0, 1.0, 0.0, 0.0], None);
            light.rows[7][3] = if cheap { 1.0 } else { 0.0 };
            let rows = light_rows(&light, exposure, &View::default(), None);
            assert_eq!(rows[4..8], light.rows[..4], "only the color is exposed");
            assert_eq!(rows[8][3], light.rows[4][3]);
            [rows[8][0], rows[8][1], rows[8][2]]
        };
        assert_eq!(color(true), [8.0, 10.0, 12.0], "the cheap light's exposure");
        assert_eq!(color(false), [1.0, 1.25, 1.5], "the scene's share");
    }
}
