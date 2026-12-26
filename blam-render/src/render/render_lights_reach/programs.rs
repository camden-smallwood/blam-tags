//! The shaders of a Reach light over the finished picture: the kit's eight
//! `lights\light_apply*.hlsl` (`99 + combination`, table `0x1423C7E00`: 1
//! frustum, 2 highlight, 4 gel), a frustum with a map through their
//! `active_camo` entry (`0x140B98A90`). A light of the structure can name a
//! shader (8), whose surface `lights\light_expensive_apply*.hlsl` take in place
//! of the usual one. No light of the kit does.
//!
//! The shaders light whatever lies behind the back of the volume, so a volume
//! that is cut (a frustum, a clip box) is first marked in the stencil by
//! explicit 52 or 115, `shadows\shadow_geometry[_projective].hlsl`: its far
//! faces with mode 2, its near ones with mode 3. The light then draws where the
//! marks are and takes them away (mode 6). The game marks a whole ball, too;
//! the shader gives nothing outside of one, so ours are drawn without.

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::engine_shaders::{
    EngineShaderId, REACH_LIGHT_APPLY, REACH_LIGHT_APPLY_FRUSTUM, REACH_LIGHT_APPLY_FRUSTUM_ACTIVE_CAMO, REACH_LIGHT_APPLY_FRUSTUM_GEL,
    REACH_LIGHT_APPLY_FRUSTUM_GEL_ACTIVE_CAMO, REACH_LIGHT_APPLY_FRUSTUM_SPECULAR, REACH_LIGHT_APPLY_FRUSTUM_SPECULAR_ACTIVE_CAMO,
    REACH_LIGHT_APPLY_FRUSTUM_SPECULAR_GEL, REACH_LIGHT_APPLY_FRUSTUM_SPECULAR_GEL_ACTIVE_CAMO, REACH_LIGHT_APPLY_GEL, REACH_LIGHT_APPLY_SPECULAR,
    REACH_LIGHT_APPLY_SPECULAR_GEL, REACH_LIGHT_EXPENSIVE_APPLY, REACH_LIGHT_EXPENSIVE_APPLY_FRUSTUM, REACH_LIGHT_EXPENSIVE_APPLY_FRUSTUM_GEL,
    REACH_LIGHT_EXPENSIVE_APPLY_FRUSTUM_SPECULAR, REACH_LIGHT_EXPENSIVE_APPLY_FRUSTUM_SPECULAR_GEL, REACH_LIGHT_EXPENSIVE_APPLY_GEL,
    REACH_LIGHT_EXPENSIVE_APPLY_SPECULAR, REACH_LIGHT_EXPENSIVE_APPLY_SPECULAR_GEL, REACH_SHADOW_GEOMETRY, REACH_SHADOW_GEOMETRY_PROJECTIVE,
};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_lights_reach::ReachScreenLight;
use blam_sim::render::render_view::{Mat4, View, look_along, mat_mul, reversed_projection};
use blam_sim::structures::structure_lighting_info_reach::ScreenSpaceLightShaderOverride;
use blam_tags::math::real_math::{BoundingSphere, minus};

use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{CullKey, PassState};
use crate::rasterizer::rasterizer_stencil_modes::reach_stencil_mode;
use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
use crate::render::render_frame_ids::TargetId;
use crate::render::render_light_patterns::LightImage;
use crate::render::render_lights_screen::{InlineLights, screen_light_state};
use crate::render::render_shadow_pass::turn_depth;
use crate::render::render_stages::TargetRef;
use crate::render::render_view_features::view_exposures;
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialPasses, MaterialTexture, PassRef, VertexKind, next_revision,
};
use crate::render_methods::shader_pass::{DrawSlots, ShaderPass};
use crate::sky_atm::atmosphere_fog_reach::shader_matrix;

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
    /// How far the light itself stands before the tip of its frustum: nothing
    /// nearer is lit, nor casts.
    pub tip: f32,
    /// It belongs to an object or an effect, not to the level.
    pub moves: bool,
    pub scissor: [u32; 4],
    /// [`shader_rows`] of the shader it names.
    pub shader: Option<[[f32; 4]; 3]>,
}

/// `specular_color_normal`, `specular_color_gazing` and `material_coeff` of the
/// kit's shaders.
pub(super) fn shader_rows(shader: &ScreenSpaceLightShaderOverride) -> [[f32; 4]; 3] {
    let (normal, gazing) = (shader.specular_color_normal, shader.specular_color_gazing);
    [
        [normal.red, normal.green, normal.blue, shader.specular_steepness],
        [gazing.red, gazing.green, gazing.blue, shader.specular_coeff],
        [shader.diffuse_coeff, shader.roughness_offset, shader.albedo_blend, 0.0],
    ]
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
        let gel = [self.gel.map_or(-1.0, |gel| gel as f32), if self.moves { 1.0 } else { 0.0 }, self.tip, 0.0];
        let shadow = self.shadow.map_or([-1.0, 0.0, 0.0, 0.0], |shadow| [shadow.strength, shadow.side as f32, 0.0, 0.0]);
        into.rows.push([a, b, c, d, e]);
        into.rows.push([f, g, h, gel, shadow]);
        let named = if self.shader.is_some() { 1.0 } else { 0.0 };
        let [normal, gazing, coefficients] = self.shader.unwrap_or_default();
        into.rows.push([self.scissor.map(|pixel| pixel as f32), normal, gazing, coefficients, [named, 0.0, 0.0, 0.0]]);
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
        let [scissor, normal, gazing, coefficients, [named, ..]] = *lights.rows.get(first + 2)?;
        Some(Self {
            rows: [a, b, c, d, e, f, g, h],
            gel: (gel[0] >= 0.0).then_some(gel[0] as u32),
            shadow: (shadow[0] >= 0.0).then_some(LampShadow { strength: shadow[0], side: shadow[1] as u32 }),
            tip: gel[2],
            moves: gel[1] > 0.5,
            scissor: scissor.map(|pixel| pixel as u32),
            shader: (named > 0.5).then_some([normal, gazing, coefficients]),
        })
    }

    /// All it can light lies in this.
    pub fn ball(&self) -> BoundingSphere {
        let [x, y, z, end] = self.rows[0];
        BoundingSphere { center: [x, y, z], radius: end }
    }

    pub fn volume(&self) -> VolumeKind {
        if self.rows[5][2] > 0.5 {
            VolumeKind::Frustum
        } else if self.rows[6][3] > 0.5 {
            VolumeKind::Clipped
        } else {
            VolumeKind::Ball
        }
    }

    /// The parts of its mesh ([`volume_ways`]) that draw it.
    pub fn ways(&self) -> Arc<[u16]> {
        let combination = u16::from(self.rows[5][3] > 0.5) | if self.gel.is_some() { 2 } else { 0 } | if self.shader.is_some() { 4 } else { 0 };
        match self.volume() {
            VolumeKind::Ball => Arc::new([combination]),
            VolumeKind::Clipped | VolumeKind::Frustum => Arc::new([0, 1, 2 + combination]),
        }
    }

    /// The camera a shadow map of this light is drawn from (`0x140B99580`): at
    /// the tip of the frustum, out to the light's end, and no nearer than the
    /// light itself. `None`: it has no map.
    pub fn camera(&self) -> Option<View> {
        let side = self.shadow?.side;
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
        let near = self.tip.max(end / 100.0).min(end * 0.99);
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
// The shaders

/// The scene's depth while its stencil is written.
pub(in crate::render) const DEPTH_COPY: TargetRef = TargetRef::Frame(TargetId::ShadowDepth);

/// The stencil bit of what lies in a light's volume or a shadow's box (modes 2,
/// 3 and 6).
pub(in crate::render) const INSIDE: u32 = 0x80;

/// What a light's volume is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum VolumeKind {
    /// Shines all round.
    Ball,
    /// Shines all round, and only in its clip box.
    Clipped,
    Frustum,
}

impl VolumeKind {
    pub fn of(light: &ReachScreenLight) -> Self {
        match (light.frustum, light.clip) {
            (Some(_), _) => Self::Frustum,
            (None, Some(_)) => Self::Clipped,
            (None, None) => Self::Ball,
        }
    }
}

/// Where a light's shader takes the surface and the shadow from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shading {
    Usual,
    /// [`Self::Usual`] under the light's map.
    Shadowed,
    /// The shader the light names. The kit's have no entry with a map.
    OfShader,
}

/// The combinations in the order of [`LightRecord::ways`]: plain, highlight,
/// gel, both; then the same of lights that name a shader.
const ROUND: [EngineShaderId; 4] = [REACH_LIGHT_APPLY, REACH_LIGHT_APPLY_SPECULAR, REACH_LIGHT_APPLY_GEL, REACH_LIGHT_APPLY_SPECULAR_GEL];
const FRUSTUM: [EngineShaderId; 4] =
    [REACH_LIGHT_APPLY_FRUSTUM, REACH_LIGHT_APPLY_FRUSTUM_SPECULAR, REACH_LIGHT_APPLY_FRUSTUM_GEL, REACH_LIGHT_APPLY_FRUSTUM_SPECULAR_GEL];
const SHADOWED: [EngineShaderId; 4] = [
    REACH_LIGHT_APPLY_FRUSTUM_ACTIVE_CAMO,
    REACH_LIGHT_APPLY_FRUSTUM_SPECULAR_ACTIVE_CAMO,
    REACH_LIGHT_APPLY_FRUSTUM_GEL_ACTIVE_CAMO,
    REACH_LIGHT_APPLY_FRUSTUM_SPECULAR_GEL_ACTIVE_CAMO,
];

const ROUND_OF_SHADER: [EngineShaderId; 4] =
    [REACH_LIGHT_EXPENSIVE_APPLY, REACH_LIGHT_EXPENSIVE_APPLY_SPECULAR, REACH_LIGHT_EXPENSIVE_APPLY_GEL, REACH_LIGHT_EXPENSIVE_APPLY_SPECULAR_GEL];
const FRUSTUM_OF_SHADER: [EngineShaderId; 4] = [
    REACH_LIGHT_EXPENSIVE_APPLY_FRUSTUM,
    REACH_LIGHT_EXPENSIVE_APPLY_FRUSTUM_SPECULAR,
    REACH_LIGHT_EXPENSIVE_APPLY_FRUSTUM_GEL,
    REACH_LIGHT_EXPENSIVE_APPLY_FRUSTUM_SPECULAR_GEL,
];

const DEPTH: &str = "depth_sampler";
const ALBEDO: &str = "albedo_sampler";
const NORMAL: &str = "normal_sampler";
const SHADOW_MAP: &str = "shadow_depth_map_1";

/// What a draw gives, by the names of the kit's shaders and in the order
/// [`write_volume`] and [`write_light`] set them: the volume's place, the
/// light, then what only some of the shaders have.
macro_rules! light_values {
    ($($own:literal),*) => {
        &[
            "Nodes", "Position_Compression_Scale", "Position_Compression_Offset",
            "screen_to_relative_world", "light_colour_falloff_power", "light_attenuation", "camera_to_light", "light_rotation", "material_coeff",
            $($own),*
        ]
    };
}
const VOLUME_VALUES: &[&str] = &["Nodes", "Position_Compression_Scale", "Position_Compression_Offset"];
const OWN: usize = 9;

fn light_values(volume: VolumeKind, gel: bool, shading: Shading) -> &'static [&'static str] {
    let flat = volume == VolumeKind::Frustum;
    match (shading, gel, flat) {
        (Shading::Usual, false, _) => light_values!(),
        (Shading::Usual, true, false) => light_values!("gel_sampler_cube"),
        (Shading::Usual, true, true) => light_values!("gel_sampler"),
        (Shading::Shadowed, false, _) => light_values!("screen_light_shadow_matrix", "screen_light_shadow_aux_constant_1"),
        (Shading::Shadowed, true, false) => light_values!("screen_light_shadow_matrix", "screen_light_shadow_aux_constant_1", "gel_sampler_cube"),
        (Shading::Shadowed, true, true) => light_values!("screen_light_shadow_matrix", "screen_light_shadow_aux_constant_1", "gel_sampler"),
        (Shading::OfShader, false, _) => light_values!("specular_color_normal", "specular_color_gazing"),
        (Shading::OfShader, true, false) => light_values!("specular_color_normal", "specular_color_gazing", "gel_sampler_cube"),
        (Shading::OfShader, true, true) => light_values!("specular_color_normal", "specular_color_gazing", "gel_sampler"),
    }
}

/// What a world's lights share.
#[derive(Clone)]
pub(super) struct LightLook {
    pub gels: Gels,
    /// `cheap albedo blend` of `rasterizer_globals`: how far the surface colors
    /// the highlight.
    pub albedo_blend: f32,
    /// Texels each way of the target that holds a lamp's map.
    pub map_side: u32,
    /// Whether any of them names a shader.
    pub names_shaders: bool,
}

/// The volume in the world. A frustum's mesh runs from the light to its end,
/// and the vertex shader widens it by how far it lies from the tip
/// (`0x140B97EA0`).
fn volume_rows(record: &LightRecord) -> ([[f32; 4]; 3], [f32; 4], [f32; 4]) {
    let [position, forward, left, up, _, frustum, half, center] = record.rows;
    let nodes = std::array::from_fn(|axis| [forward[axis], left[axis], up[axis], position[axis]]);
    if record.volume() == VolumeKind::Frustum {
        let [tangent, aspect, ..] = frustum;
        let along = 0.5 * (position[3] - record.tip).max(0.0);
        (nodes, [along, tangent, aspect * tangent, 1.0], [along + record.tip, 0.0, 0.0, 0.0])
    } else {
        (nodes, [half[0], half[1], half[2], 1.0], [center[0], center[1], center[2], 0.0])
    }
}

fn write_volume(record: &LightRecord, slots: &mut DrawSlots<'_>) {
    let (nodes, scale, offset) = volume_rows(record);
    slots.set(0, UniformValue::Rows(&nodes));
    slots.set(1, UniformValue::Vec4(scale));
    slots.set(2, UniformValue::Vec4(offset));
}

/// `render_cheap_screenspace_lights` takes the exposure whole, all other lights
/// `g_exposure.r`.
fn exposed_color(record: &LightRecord, exposure: [f32; 4]) -> [f32; 4] {
    let [r, g, b, power] = record.rows[4];
    let exposed = if record.rows[7][3] > 0.5 { exposure[2] } else { exposure[0] };
    [r * exposed, g * exposed, b * exposed, power]
}

/// Columns to the axes a gel is looked up by: up, left and along the light. For
/// a frustum the first two are the place in its picture, once divided by the
/// third.
fn light_rotation(record: &LightRecord) -> [[f32; 4]; 3] {
    let [_, forward, left, up, _, [tangent, aspect, ..], ..] = record.rows;
    std::array::from_fn(|axis| {
        let along = forward[axis];
        if record.volume() == VolumeKind::Frustum {
            let part = |across: f32, reach: f32| 0.5 * (along - across / reach.max(1e-6));
            [part(up[axis], tangent * aspect), part(left[axis], tangent), along, 0.0]
        } else {
            [up[axis], left[axis], along, 0.0]
        }
    })
}

/// The world to the place in the map: across it 0 to 1 over the whole target,
/// of which the light has the first `side` texels, and its depth, which rises
/// away from the light ([`map_view`]).
fn shadow_matrix(camera: &View, map_side: u32) -> Mat4 {
    let used = 0.5 * camera.size[0] as f32 / map_side.max(1) as f32;
    map_view(*camera).view_projection().map(|[x, y, z, w]| [used * (x + w), used * (y + w), z, w])
}

/// `camera` with its depth the game's way round: 0 near the light, 1 at its end.
fn map_view(mut camera: View) -> View {
    turn_depth(&mut camera.projection);
    camera
}

fn write_light(look: &LightLook, volume: VolumeKind, shading: Shading, draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>) {
    let Some(record) = record_of(draw) else { return };
    write_volume(&record, slots);
    let view = draw.view;
    let [x, y, z, end] = record.rows[0];
    // By way of the eye, so that it keeps its precision far out.
    let [dx, dy, dz] = minus(view.position, [x, y, z]);
    let from_eye = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [dx, dy, dz, 1.0]];
    slots.set(3, UniformValue::Matrix(&shader_matrix(&mat_mul(&from_eye, &view.relative_world()))));
    slots.set(4, UniformValue::Vec4(exposed_color(&record, view_exposures(draw.frame).exposure)));
    slots.set(5, UniformValue::Vec4([end, record.rows[1][3], record.rows[2][3], record.rows[3][3]]));
    slots.set(6, UniformValue::Vec4([-dx, -dy, -dz, 0.0]));
    slots.set(7, UniformValue::Rows(&light_rotation(&record)));
    let [normal, gazing, coefficients] = record.shader.unwrap_or_default();
    slots.set(8, UniformValue::Vec4(if shading == Shading::OfShader { coefficients } else { [look.albedo_blend, 0.0, 0.0, 0.0] }));
    let own = match shading {
        Shading::Usual => OWN,
        Shading::Shadowed => {
            if let Some((shadow, camera)) = record.shadow.zip(record.camera()) {
                let texel = 1.0 / look.map_side.max(1) as f32;
                slots.set(OWN, UniformValue::Matrix(shadow_matrix(&camera, look.map_side).as_flattened().first_chunk().unwrap_or(&[0.0; 16])));
                slots.set(OWN + 1, UniformValue::Vec4([texel, texel, 0.0, shadow.strength]));
            }
            OWN + 2
        }
        Shading::OfShader => {
            slots.set(OWN, UniformValue::Vec4(normal));
            slots.set(OWN + 1, UniformValue::Vec4(gazing));
            OWN + 2
        }
    };
    match (record.gel.and_then(|gel| look.gels.get(gel as usize)), volume) {
        (Some(LightImage::Flat(texture)), VolumeKind::Frustum) | (Some(LightImage::Cube(texture)), VolumeKind::Ball | VolumeKind::Clipped) => {
            slots.texture(own, texture.clone());
        }
        (Some(LightImage::Flat(_)), VolumeKind::Ball | VolumeKind::Clipped) | (Some(LightImage::Cube(_)), VolumeKind::Frustum) | (None, _) => {}
    }
}

fn record_of(draw: &DrawContext<'_>) -> Option<LightRecord> {
    LightRecord::of(&draw.frame.game.reach()?.lights.inline, draw.instance)
}

/// The stencil alone, the faces that `cull` leaves tested against the scene
/// without a write (S `0x140BA8230`: depth mode 1, color writes 0).
pub(in crate::render) fn mark_state(cull: CullKey, mode: u8) -> PassState {
    PassState { cull, stencil: reach_stencil_mode(mode), depth_write: false, write_mask: [0; 4], ..PassState::default() }
}

/// The parts of a volume's mesh: the two marks, which a [`VolumeKind::Ball`]
/// has not, then the light by its combination. `shadowed`: they read the map. It
/// is a material of its own, as a stage may only read a target it names and most
/// lights have no map.
pub(super) fn volume_ways(cx: &MaterialBuild<'_>, volume: VolumeKind, shadowed: bool, look: &LightLook) -> Result<Vec<MaterialEntry>, String> {
    let point = SamplerState::point_clamp();
    let entry = |pass: Arc<ShaderPass>| MaterialEntry {
        passes: Arc::new(LightPasses { revision: next_revision(), pass }),
        origin: None,
        wants_scope_camera: false,
    };
    let on_volume = |shader: EngineShaderId| Ok::<_, String>(ShaderPass::engine(cx, shader, 0)?.entry(LIGHT).layout(position_layout().id()));
    let mut ways = Vec::with_capacity(10);
    let (mark, lights, of_shader) = match volume {
        VolumeKind::Ball => (None, ROUND, ROUND_OF_SHADER),
        VolumeKind::Clipped => (Some(REACH_SHADOW_GEOMETRY), ROUND, ROUND_OF_SHADER),
        VolumeKind::Frustum => (Some(REACH_SHADOW_GEOMETRY_PROJECTIVE), if shadowed { SHADOWED } else { FRUSTUM }, FRUSTUM_OF_SHADER),
    };
    // Few worlds need the shaders for the surface of a named one.
    let of_shader = of_shader.into_iter().enumerate().filter(|_| look.names_shaders && !shadowed).map(|(at, shader)| (Shading::OfShader, at, shader));
    let usual = if shadowed { Shading::Shadowed } else { Shading::Usual };
    let lights = lights.into_iter().enumerate().map(|(at, shader)| (usual, at, shader)).chain(of_shader);
    if let Some(mark) = mark {
        for (cull, mode) in [(CullKey::FRONT, 2), (CullKey::BACK, 3)] {
            let write = Arc::new(|draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>| {
                if let Some(record) = record_of(draw) {
                    write_volume(&record, slots);
                }
            });
            ways.push(entry(on_volume(mark)?.state(mark_state(cull, mode)).draw_values(VOLUME_VALUES, write).build()?));
        }
    }
    let (state, depth) = match volume {
        VolumeKind::Ball => (screen_light_state(false), TargetRef::Depth),
        VolumeKind::Clipped | VolumeKind::Frustum => (PassState { stencil: reach_stencil_mode(6), ..screen_light_state(false) }, DEPTH_COPY),
    };
    for (shading, combination, shader) in lights {
        let mut pass = on_volume(shader)?
            .state(state.clone())
            .texture(DEPTH, MaterialTexture::frame(depth, point))
            .texture(ALBEDO, MaterialTexture::frame(TargetRef::Frame(TargetId::Albedo), point))
            .texture(NORMAL, MaterialTexture::frame(TargetRef::Frame(TargetId::Normal), point));
        if shadowed {
            pass = pass.texture(SHADOW_MAP, MaterialTexture::frame(TargetRef::Frame(TargetId::LightShadowMap), point));
        }
        let look = look.clone();
        let write = Arc::new(move |draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>| write_light(&look, volume, shading, draw, slots));
        ways.push(entry(pass.draw_values(light_values(volume, combination & 2 != 0, shading), write).build()?));
    }
    Ok(ways)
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
        if let Some(record) = record_of(draw) {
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
    use blam_shade::shader_library::{PassRequest, ShaderLibrary, ShaderLibraryConfig};
    use blam_sim::render::render_view::mat_vec;
    use blam_sim::render_methods::shader_files::TagShaderFiles;
    use blam_sim::tag_files::test_kits;
    use blam_tags::game::GameId;

    use super::*;
    use crate::render_methods::shader_pass::named_texture;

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
            tip: 0.0,
            moves: false,
            scissor: [10, 20, 30, 40],
            shader: None,
        }
    }

    /// The kit's shaders hold every name that a light sets.
    #[test]
    fn the_kits_light_shaders_name_what_a_light_sets() {
        let shaders = ShaderLibrary::new(ShaderLibraryConfig::default());
        let Some(kit) = test_kits::kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let session = shaders.session(TagShaderFiles::new(&tags));
        let check = |shader: EngineShaderId, names: &[&str], textures: &[&str]| {
            let file = shader.row().file;
            let pass = session.pass(&PassRequest::Engine { shader, case: 0 }).unwrap_or_else(|fault| panic!("{file}: {fault:?}"));
            for name in names.iter().filter(|name| !name.starts_with("gel_sampler")) {
                assert!(pass.interface.members().any(|(_, member)| member.name == *name), "{file}: {name}");
            }
            for name in names.iter().filter(|name| name.starts_with("gel_sampler")).chain(textures) {
                assert!(named_texture(&pass.interface, name).is_some(), "{file}: {name}");
            }
        };
        for shader in [REACH_SHADOW_GEOMETRY, REACH_SHADOW_GEOMETRY_PROJECTIVE] {
            check(shader, VOLUME_VALUES, &[]);
        }
        for (volume, shading, lights) in [
            (VolumeKind::Ball, Shading::Usual, ROUND),
            (VolumeKind::Frustum, Shading::Usual, FRUSTUM),
            (VolumeKind::Frustum, Shading::Shadowed, SHADOWED),
            (VolumeKind::Ball, Shading::OfShader, ROUND_OF_SHADER),
            (VolumeKind::Frustum, Shading::OfShader, FRUSTUM_OF_SHADER),
        ] {
            for (combination, shader) in lights.into_iter().enumerate() {
                let textures: &[&str] = if shading == Shading::Shadowed { &[DEPTH, ALBEDO, NORMAL, SHADOW_MAP] } else { &[DEPTH, ALBEDO, NORMAL] };
                check(shader, light_values(volume, combination & 2 != 0, shading), textures);
            }
        }
    }

    /// A frustum's mesh runs from the light, not from the tip behind it, to its
    /// end; a clip box is where the tag says.
    #[test]
    fn a_volume_holds_what_its_light_reaches() {
        let corner = |record: &LightRecord, p: [f32; 3]| -> [f32; 3] {
            let (nodes, scale, offset) = volume_rows(record);
            let mut p: [f32; 3] = std::array::from_fn(|axis| p[axis] * scale[axis] + offset[axis]);
            if record.volume() == VolumeKind::Frustum {
                (p[1], p[2]) = (p[1] * p[0], p[2] * p[0]);
            }
            nodes.map(|row| row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + row[3])
        };
        let frustum = LightRecord { tip: 2.0, ..record([0.5, 2.0, 1.0, 0.0], None) };
        assert_eq!(corner(&frustum, [-1.0, 1.0, 1.0]), [3.0, 3.0, 5.0]);
        assert_eq!(corner(&frustum, [1.0, -1.0, 1.0]), [11.0, -3.0, 13.0]);
        assert_eq!(&*frustum.ways(), [0, 1, 2]);
        let mut clipped = record([1.0, 1.0, 0.0, 1.0], None);
        clipped.rows[6] = [1.0, 2.0, 3.0, 1.0];
        clipped.rows[7] = [0.5, 0.0, 0.0, 0.0];
        assert_eq!(corner(&clipped, [1.0, 1.0, -1.0]), [2.5, 4.0, 0.0]);
        assert_eq!(&*clipped.ways(), [0, 1, 3]);
        assert_eq!(&*record([1.0, 1.0, 0.0, 1.0], None).ways(), [1]);
        // One that names a shader takes the second four.
        let named = LightRecord { shader: Some([[1.0; 4]; 3]), ..clipped };
        assert_eq!(&*named.ways(), [0, 1, 7]);
    }

    /// The light's own share of the target, and depth that rises.
    #[test]
    fn a_place_in_the_map_is_a_share_of_the_target() {
        let shadow = LampShadow { strength: 1.0, side: 256 };
        let camera = LightRecord { tip: 0.5, ..record([0.5, 2.0, 1.0, 0.0], Some(shadow)) }.camera().expect("a frustum with a map");
        let matrix = shadow_matrix(&camera, 1024);
        let place = |p: [f32; 3]| {
            let [x, y, z, w] = mat_vec(&matrix, [p[0], p[1], p[2], 1.0]);
            [x / w, y / w, z / w]
        };
        let near = place([1.5, 2.0, 3.0]);
        assert!((near[0] - 0.125).abs() < 1e-4 && (near[1] - 0.125).abs() < 1e-4 && near[2].abs() < 1e-4, "{near:?}");
        // The left and upper edge at the light's end.
        let far = place([11.0, 7.0, 13.0]);
        assert!(far[0].abs() < 1e-4 && (far[1] - 0.25).abs() < 1e-4 && (far[2] - 1.0).abs() < 1e-4, "{far:?}");
    }

    #[test]
    fn a_record_comes_back_from_the_table() {
        let mut lights = InlineLights::default();
        lights.rows.push([[7.0; 4]; 5]);
        let shadow = LampShadow { strength: 0.0, side: 512 };
        let first = LightRecord { gel: Some(0), tip: 0.25, moves: true, ..record([1.0, 1.0, 1.0, 0.0], Some(shadow)) };
        let second = LightRecord { shader: Some([[0.5; 4], [0.25; 4], [1.0, -5.0, 0.0, 0.0]]), ..record([1.0, 1.0, 0.0, 1.0], None) };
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
        let shadow = LampShadow { strength: 1.0, side: 256 };
        let camera = LightRecord { tip: 0.5, ..record([0.5, 2.0, 1.0, 0.0], Some(shadow)) }.camera().expect("a frustum with a map");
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
    /// hands `render_cheap_light` its own exposure). The cone's power, beside
    /// the color, is not exposed.
    #[test]
    fn a_cheap_light_takes_the_exposure_whole() {
        let exposure = [0.25, 0.0, 2.0, 0.0];
        let color = |cheap: bool| {
            let mut light = record([1.0, 1.0, 0.0, 0.0], None);
            light.rows[7][3] = if cheap { 1.0 } else { 0.0 };
            exposed_color(&light, exposure)
        };
        assert_eq!(color(true), [8.0, 10.0, 12.0, 1.0], "the cheap light's exposure");
        assert_eq!(color(false), [1.0, 1.25, 1.5, 1.0], "the scene's share");
    }
}
