//! Halo 4's object self shadow with no level (`render_third_person_shadows`,
//! X360 0x83A98D18, MCC 0x140896E40): who casts, the camera the shadow is
//! drawn from, and the constants of the variance map and its apply. See
//! `docs/h4-preview-research/shadow-camo-shields.md` §1.

use blam_tags::TagFile;

use crate::tag_files::tag_fields::has_flag;
use crate::tag_files::tag_fields::object_block;
use crate::math::real_math::cross;
use crate::math::real_math::dot;
use crate::math::real_math::unit_or_unchanged;

/// `set_depth_biases(DynamicLightShadowBias, DynamicLightShadowSlopeScaledBias)`
/// (X .data 0x86E98CA4/A8): the generate's biases, whatever the model sets.
pub const DEPTH_BIAS: f32 = 1e-4;
pub const SLOPE_BIAS: f32 = 1.414;
/// `submit_visibility_and_render`'s largest map.
pub const MOST_PIXELS: i32 = 512;
/// `ps_shadow_parameters[9]`: `VSMEpsilon`, `VSMDPow`, `VSMAttenuationPow`
/// (X 0x86E3EAD4, M 0x142498294).
pub const VSM: [f32; 3] = [0.002, 1.51, 4.0];
/// `FADE_RESCALE`, `FADE_REOFFSET` (c182): the falloff over the box's lower
/// three quarters [inferred: `2·this[+120]/this[+56]` is 2 for a box whose
/// depth runs 0 to 1].
pub const FADE: [f32; 2] = [2.0, -0.5];
/// `ps_bsp_lightmap_scale_constants.y`, the floor under the shadowed direct
/// light: `setup_object_lighting_for_pass` writes it only with a level, and
/// 0.3 is its in-level default and the shader's own fallback \[inferred\].
pub const DIRECT_FLOOR: f32 = 0.3;

/// `RenderObjectGetShadowTypeFromObjectDefinition` (X360 0x83ABF928, MCC
/// 0x1408A64A0) for the third-person path: a lightmap shadow (types 2, 3, 4).
/// `blob` is type 4, the game's blob shadow (`render_object_has_blob_shadow`):
/// its own resolution-throttled pass (`render_third_person_shadows`
/// 0x83A98D18, `compute_object_shadow_resolution`) and the apply without its
/// normal test (explicit 87).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H4ShadowCaster {
    pub blob: bool,
}

pub fn h4_shadow_caster(object: &TagFile) -> Option<H4ShadowCaster> {
    let holder = object_block(object, "lightmap shadow mode")?;
    if has_flag(holder, "flags", "does not cast shadow") {
        return None;
    }
    let mode = holder
        .read_enum_option("lightmap shadow mode")
        .unwrap_or_default();
    let kind = shadow_type(&mode, object.group().tag.to_be_bytes());
    kind.has_lightmap().then_some(H4ShadowCaster {
        blob: kind == ShadowType::LightmapBlob,
    })
}

/// `RenderObjectGetShadowTypeFromObjectDefinition`'s result, the game's
/// `ObjectShadowType` (H4 X360 debug 0x83ABF928): which of the dynamic and
/// lightmap shadows an object casts — `render_object_has_dynamic_shadow` is
/// types 1 and 2, `render_object_has_lightmap_shadow` types 2, 3 and 4.
/// [`Self::LightmapBlob`] (type 4) is the blob shadow
/// (`render_object_has_blob_shadow`), drawn in its own resolution-throttled
/// pass; a BSP flagged "make all shadows blob" treats every object so.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowType {
    None = 0,
    Dynamic = 1,
    DynamicAndLightmap = 2,
    /// No `lightmap shadow mode` gives it with no cinematic or object flags.
    Lightmap = 3,
    LightmapBlob = 4,
}

impl ShadowType {
    /// Types 2, 3 and 4: the third-person (lightmap) shadow.
    pub fn has_lightmap(self) -> bool {
        matches!(self, Self::DynamicAndLightmap | Self::Lightmap | Self::LightmapBlob)
    }

    /// Types 1 and 2: the dynamic shadow.
    pub fn has_dynamic(self) -> bool {
        matches!(self, Self::Dynamic | Self::DynamicAndLightmap)
    }
}

/// The shadow type by `lightmap shadow mode` and object group, with no
/// cinematic and no object flags (the mapping 0x83ABF928 makes, by object type index: weapon 2 and crate 11 give 4, machine 7 gives 1; equipment 3, projectile 5 and sound_scenery 10 never cast). No mode
/// gives type 3.
pub fn shadow_type(mode: &str, group: [u8; 4]) -> ShadowType {
    match mode {
        "default" => match &group {
            b"bipd" | b"vehi" => ShadowType::DynamicAndLightmap,
            b"weap" | b"bloc" => ShadowType::LightmapBlob,
            b"mach" => ShadowType::Dynamic,
            _ => ShadowType::None,
        },
        "always" | "blur" if !matches!(&group, b"eqip" | b"proj" | b"ssce") => ShadowType::DynamicAndLightmap,
        _ => ShadowType::None,
    }
}

pub type Vector = [f32; 3];

/// `object_shadow_visible`'s camera (X360 0x83A98470) over one object's
/// bounding sphere, and the map it draws into.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H4ShadowCamera {
    /// From the light toward the object.
    pub direction: Vector,
    /// The map's side, in texels.
    pub pixels: i32,
    /// `View_Projection` for the map, rowed for HLSL: x and y across it,
    /// depth along the light into OpenGL's [-1, 1].
    pub view_projection: [f32; 16],
}

impl H4ShadowCamera {
    /// With no level the default lighting sample's shadow direction is
    /// straight down (`calculate_shadow_direction`).
    pub const DOWN: Vector = [0.0, 0.0, -1.0];

    /// `direction` from the light; the sphere at `center` of `radius`. The box
    /// is the sphere's width across, and reaches from the light plane at the
    /// sphere's near side 1.2 diameters along the light [inferred: the depth
    /// formula's operands are partly lost in the decompile].
    pub fn new(direction: Vector, center: Vector, radius: f32) -> Self {
        let d = unit_or_unchanged(direction);
        let radius = radius.max(2e-4);
        // `up` across the light, off `global_left`, or `global_backward`
        // when the light runs near it.
        let side = if dot(d, [0.0, 1.0, 0.0]).abs() >= 0.9 {
            [-1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let up = unit_or_unchanged(cross(d, side));
        let left = cross(up, d);
        let plane: Vector = std::array::from_fn(|axis| center[axis] - radius * d[axis]);
        let depth = 1.2 * 2.0 * radius;
        // `CalculateShadowMode` at a resolution of one or more: mode 8,
        // `res = 0.5`, so `n = ceil((0.5·512 + 1) / 8)·8` [inferred: an object
        // the preview frames takes the whole surface].
        let pixels = ((((0.5 * MOST_PIXELS as f32) as i32 + 1) as f32 / 8.0).ceil() as i32 * 8)
            .clamp(16, MOST_PIXELS);
        let rows = [
            (left.map(|value| value / radius), -dot(plane, left) / radius),
            (up.map(|value| value / radius), -dot(plane, up) / radius),
            (
                d.map(|value| 2.0 * value / depth),
                -2.0 * dot(plane, d) / depth - 1.0,
            ),
        ];
        let mut view_projection = [0.0; 16];
        for (column, (axis, offset)) in rows.iter().enumerate() {
            for row in 0..3 {
                view_projection[row * 4 + column] = axis[row];
            }
            view_projection[12 + column] = *offset;
        }
        view_projection[15] = 1.0;
        Self {
            direction: d,
            pixels,
            view_projection,
        }
    }

    /// `ps_shadow_direction`: the light's way back, in the space the normal
    /// buffer holds (`mul(normal, ps_worldspace_normal_axis)`).
    pub fn direction_in(&self, axis: &[f32; 9]) -> Vector {
        let back = self.direction.map(|value| -value);
        std::array::from_fn(|column| (0..3).map(|row| back[row] * axis[row * 3 + column]).sum())
    }
}

