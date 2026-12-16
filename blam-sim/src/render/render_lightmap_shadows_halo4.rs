//! Halo 4's object self shadow with no level (`render_third_person_shadows`,
//! X360 0x83A98D18, MCC 0x140896E40): who casts, the camera the shadow is
//! drawn from, and the constants of the variance map and its apply. See
//! `docs/h4-preview-research/shadow-camo-shields.md` §1.

use blam_tags::TagFile;

use crate::render::render_objects_static_lighting::LightmapShadowMode;
use crate::render::render_objects_static_lighting_halo4::{ShadowType, halo4_shadow_type};
use crate::tag_files::tag_fields::has_flag;
use crate::tag_files::tag_fields::object_block;
use crate::math::real_math::cross;
use crate::math::real_math::dot;
use crate::math::real_math::unit_or_unchanged;
use crate::render::render_lightmap_shadows::ShadowBox;
use crate::render::render_objects_static_lighting_halo4::Halo4ObjectLight;
use crate::render::render_view::{DepthConvention, Mat4, View, look_along};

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
/// sapien 0x140BD48B0; [`halo4_shadow_type`]) for the third-person path: a lightmap shadow (types 2, 3, 4).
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
    let kind = crate::objects::object_types::object_type_from_group_tag(blam_tags::game::GameId::Halo4, object.group().tag.to_be_bytes()).map_or(ShadowType::None, |kind| {
        halo4_shadow_type(kind, LightmapShadowMode::read(&holder), has_flag(holder, "flags", "does not cast shadow"))
    });
    kind.has_lightmap().then_some(H4ShadowCaster {
        blob: kind == ShadowType::LightmapBlob,
    })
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

// ---------------------------------------------------------------------------
// A level's object shadows (`c_lightmap_shadows_view::render_third_person_shadows`
// X `0x83A98D18`; the host draws them): a caster's light direction, knockout,
// reach and its map's view and apply box

/// The map's side (`CalculateShadowMode` mode 8 at resolution 1:
/// `ceil((0.5 · 512 + 1) / 8) · 8`).
pub const SHADOW_SIDE: u32 = 264;

/// `object_shadow_visible`'s 1.2 on a biped's reach ([`shadow_reach`]).
pub const BOX_DIAMETERS: f32 = 1.2;

pub fn normalize(v: [f32; 3]) -> Option<[f32; 3]> {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (l > 1e-6).then(|| v.map(|c| c / l))
}

/// `s_dual_vmf_basis::GetLobeDirection` (X `0x8299BF20`): each lobe's
/// direction (coefficients 0 and 2) weighted by its colour's brightness
/// (coefficients 1 and 3), summed, not normalized.
pub fn lobe_direction(vmf: &[[f32; 4]; 4]) -> [f32; 3] {
    let brightness = |c: [f32; 4]| 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
    let (first, second) = (brightness(vmf[1]), brightness(vmf[3]));
    std::array::from_fn(|k| vmf[0][k] * first + vmf[2][k] * second)
}

/// `calculate_shadow_direction` (module doc) for one object's light.
pub fn shadow_direction(light: &Halo4ObjectLight) -> [f32; 3] {
    let vmf = light.sample.as_ref().map_or(light.vmf, |s| s.vmf);
    let lobe = lobe_direction(&vmf);
    let visibility = vmf[1][3];
    let towards = light.sample.as_ref().and_then(|sample| {
        let analytic = sample.analytic?;
        let to = if analytic.is_sun {
            normalize(analytic.vector)?
        } else {
            let p = [sample.position.x, sample.position.y, sample.position.z];
            normalize(std::array::from_fn(|k| analytic.vector[k] - p[k]))?
        };
        let to = if to[2] < 0.0 { [0.0, 0.0, 1.0] } else { to };
        let [r, g, b] = analytic.colour;
        let brightness = 0.299 * r + 0.587 * g + 0.114 * b;
        Some(to.map(|c| c * brightness))
    });
    let towards = towards.unwrap_or([0.0; 3]);
    let mixed: [f32; 3] = std::array::from_fn(|k| lobe[k] + (towards[k] - lobe[k]) * visibility);
    normalize(mixed).map_or([0.0, 0.0, -1.0], |d| d.map(|c| -c))
}

/// The knockout (module doc): the sun visibility / 0.95 in a BSP with a sun,
/// the vMF's analytic visibility where the occlusion query did not run
/// `[inferred]`; 0 without a sun.
pub fn knockout(light: &Halo4ObjectLight) -> f32 {
    if light.sun.is_none() {
        return 0.0;
    }
    let sample = light.sample.as_ref();
    let visibility = sample.and_then(|s| s.sun_visibility).unwrap_or_else(|| sample.map_or(light.vmf, |s| s.vmf)[1][3]);
    (visibility / 0.95).clamp(0.0, 1.0)
}

/// The light frame `object_shadow_visible` (X `0x83A98470`) builds about
/// `d` (from the light): `up = normalize(d × left3d)`, `d × backward3d`
/// when `|left3d · d| ≥ 0.9`; and `up × d`.
fn light_axes(d: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let side = if dot(d, [0.0, 1.0, 0.0]).abs() >= 0.9 { [-1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let up = normalize(cross(d, side)).unwrap_or([0.0, 0.0, 1.0]);
    (up, cross(up, d))
}

/// How far past its centre, along the light, a caster's box reaches
/// (`object_shadow_visible` X `0x83A98470`, the light geometry's far
/// distance): 3 radii, or for a biped 1.2 times the way along the light
/// from its highest point across the light frame (`c.z + |(up × d).z|·r`)
/// down to the plane of its lowest (`c.z − r`). The game takes the biped's
/// rule also when the call's last flag is clear `[inferred: the
/// third-person call sets it]`; a light that does not fall takes 3 radii
/// `[guard: the game divides by −d.z]`.
pub fn shadow_reach(biped: bool, direction: [f32; 3], radius: f32) -> f32 {
    let r = radius.max(2e-4);
    let d = normalize(direction).unwrap_or([0.0, 0.0, -1.0]);
    let fall = -d[2];
    if !biped || fall <= 1e-4 {
        return 3.0 * r;
    }
    let (_, across) = light_axes(d);
    BOX_DIAMETERS * (across[2].abs() * r + r) / fall
}

/// The generate's orthographic view (direct reversed depth: 1 at the light
/// plane, 0 at the far end) and the apply's box: `direction` from the
/// light, the sphere at `center`. The map runs from the light plane at the
/// sphere's near side to `reach` past the centre; the box, as the game's
/// (`object_shadow_visible`: centred `reach / 2` along the light, half
/// lengths `reach / 2`, `r`, `r`), from the centre to `reach` past it.
pub fn caster_view(direction: [f32; 3], center: [f32; 3], radius: f32, reach: f32) -> (View, ShadowBox) {
    let d = normalize(direction).unwrap_or([0.0, 0.0, -1.0]);
    let r = radius.max(2e-4);
    let (up, left) = light_axes(d);
    let reach = reach.max(r);
    let depth = r + reach;
    // The eye 1 wu behind the light plane; near = 1, far = 1 + depth.
    let eye: [f32; 3] = std::array::from_fn(|k| center[k] - d[k] * (r + 1.0));
    let (near, far) = (1.0, 1.0 + depth);
    let projection: Mat4 = [[1.0 / r, 0.0, 0.0, 0.0], [0.0, 1.0 / r, 0.0, 0.0], [0.0, 0.0, 1.0 / (far - near), 0.0], [0.0, 0.0, far / (far - near), 1.0]];
    let view = View { position: eye, view: look_along(eye, d, up), projection, size: [SHADOW_SIDE; 2], forward: d, depth: DepthConvention::Direct };
    let half = reach * 0.5;
    let bounds = ShadowBox { forward: d, left, up, center: std::array::from_fn(|k| center[k] + d[k] * half), extents: [half, r, r] };
    (view, bounds)
}

#[cfg(test)]
mod level_tests {
    use super::*;
    use crate::scenario::scenario_lightmap_halo4::DEFAULT_LIGHTING;
    use crate::structures::structure_lighting_info_halo4::Halo4AnalyticLight;

    fn light(analytic: Option<Halo4AnalyticLight>, visibility: f32) -> Halo4ObjectLight {
        let mut vmf = DEFAULT_LIGHTING;
        vmf[0] = [1.0, 0.0, 0.0, 0.1];
        vmf[1][3] = visibility;
        let mut sample = crate::geometry::geometry_sampling_halo4::Halo4Sample::cleared(blam_tags::math::RealPoint3d { x: 0.0, y: 0.0, z: 0.0 });
        sample.vmf = vmf;
        sample.analytic = analytic;
        Halo4ObjectLight {
            source: crate::render::render_objects_static_lighting_halo4::Halo4LightingSource::DefaultLighting,
            sample: Some(sample),
            vmf,
            sh: [[0.0; 9]; 3],
            sh_normal: [0.0, 0.0, -1.0],
            sh_gate: false,
            confidence: 1.0,
            sun: analytic.filter(|a| a.is_sun).map(|a| ([-a.vector[0], -a.vector[1], -a.vector[2]], a.colour)),
            analytic: None,
            minimum_direct: 0.3,
        }
    }

    /// Full visibility of a sun overhead casts straight down; none casts
    /// along the lobe (the control); default lighting casts down.
    #[test]
    fn the_direction_follows_calculate_shadow_direction() {
        let sun = Halo4AnalyticLight { vector: [0.0, 0.0, 1.0], colour: [1.0; 3], is_sun: true, index: 0xFFFF };
        let down = shadow_direction(&light(Some(sun), 1.0));
        assert!((down[2] + 1.0).abs() < 1e-5, "{down:?}");
        // No visibility: the lobes' way, the first (1, 0, 0) times its
        // brightness 3 plus the second (0, 0, −0.8) times 0.92991.
        let lobe = shadow_direction(&light(Some(sun), 0.0));
        let summed = [3.0f32, 0.0, -0.8 * (0.299 + 0.587 * 0.9 + 0.114 * 0.9)];
        let length = (summed[0] * summed[0] + summed[2] * summed[2]).sqrt();
        assert!((lobe[0] + summed[0] / length).abs() < 1e-5 && (lobe[2] + summed[2] / length).abs() < 1e-5, "the control: no visibility, the lobes' way: {lobe:?}");
        let default_lobe = lobe_direction(&DEFAULT_LIGHTING);
        assert!((default_lobe[2] - (3.0 - 0.8 * (0.299 + 0.587 * 0.9 + 0.114 * 0.9))).abs() < 1e-4, "both lobes, each by its brightness: {default_lobe:?}");
        let below = Halo4AnalyticLight { vector: [0.0, 0.0, -1.0], ..sun };
        assert!((shadow_direction(&light(Some(below), 1.0))[2] + 1.0).abs() < 1e-5, "a light from below is taken from above");
        let default = Halo4ObjectLight { sample: None, vmf: DEFAULT_LIGHTING, ..light(None, 0.0) };
        assert_eq!(shadow_direction(&default), [0.0, 0.0, -1.0]);
        assert_eq!(knockout(&light(Some(sun), 0.5)), 0.5 / 0.95);
        assert_eq!(knockout(&light(None, 1.0)), 0.0, "no sun, no knockout");
    }

    /// The game's reach: 3 radii for anything but a biped; a biped's from
    /// its height along the light, 1.2 r straight down and longer as the
    /// light slants. The control: a crate and a biped under a slanting
    /// light differ.
    #[test]
    fn the_reach_is_object_shadow_visibles() {
        let down = [0.0, 0.0, -1.0];
        assert!((shadow_reach(false, down, 0.5) - 1.5).abs() < 1e-6);
        assert!((shadow_reach(true, down, 0.5) - 0.6).abs() < 1e-6, "{}", shadow_reach(true, down, 0.5));
        let slant = [0.0, 0.6, -0.8];
        let biped = shadow_reach(true, slant, 0.5);
        // |left3d · d| = 0.6 < 0.9: up = normalize(d × left3d) = (1, 0, 0), up × d = (0, 0.8, 0.6).
        assert!((biped - 1.2 * (0.6 * 0.5 + 0.5) / 0.8).abs() < 1e-4, "{biped}");
        assert!(biped > shadow_reach(true, down, 0.5), "a slanting light reaches further");
        assert_ne!(biped, shadow_reach(false, slant, 0.5), "the control: the biped's rule is its own");
        assert_eq!(shadow_reach(true, [1.0, 0.0, 0.0], 0.5), 1.5, "a level light: 3 radii");
    }

    /// The map holds the sphere from the light plane down: its top at t =
    /// 0, its middle at the map's centre, its bottom inside; the box runs
    /// from the centre to the reach (a crate's 3 radii).
    #[test]
    fn the_box_holds_the_sphere_from_the_light_plane_down() {
        let center = [1.0, 2.0, 3.0];
        let (view, bounds) = caster_view([0.0, 0.0, -1.0], center, 0.5, shadow_reach(false, [0.0, 0.0, -1.0], 0.5));
        let vp = view.view_projection();
        let clip = |p: [f32; 3]| -> [f32; 3] {
            let h: [f32; 4] = std::array::from_fn(|r| vp[0][r] * p[0] + vp[1][r] * p[1] + vp[2][r] * p[2] + vp[3][r]);
            [h[0] / h[3], h[1] / h[3], h[2] / h[3]]
        };
        let top = clip([1.0, 2.0, 3.5]);
        assert!((top[2] - 1.0).abs() < 1e-5, "the light plane is t = 0: {top:?}");
        let middle = clip(center);
        assert!(middle[0].abs() < 1e-5 && middle[1].abs() < 1e-5, "{middle:?}");
        let bottom = clip([1.0, 2.0, 2.5]);
        assert!(bottom[2] > 0.0 && bottom[2] < 1.0, "{bottom:?}");
        let side = clip([1.5, 2.0, 3.0]);
        assert!((side[0].abs().max(side[1].abs()) - 1.0).abs() < 1e-4, "the sphere's width spans the map: {side:?}");
        assert!((bounds.center[2] - (3.0 - 0.75)).abs() < 1e-5 && (bounds.extents[0] - 0.75).abs() < 1e-5, "{bounds:?}");
        let ground = clip([1.0, 2.0, 1.6]);
        assert!(ground[2] > 0.0 && ground[2] < 1.0, "1.4 below the centre is inside the reach: {ground:?}");
        let past = clip([1.0, 2.0, 1.4]);
        assert!(past[2] < 0.0, "the control: past the reach is outside the map: {past:?}");
    }
}

#[cfg(test)]
mod camera_tests {
    use super::*;

    /// The sphere sits in the box: its top on the light plane at clip depth
    /// -1, its bottom inside, its middle at the map's centre.
    #[test]
    fn the_box_holds_the_sphere_from_the_light_plane_down() {
        let center = [1.0, 2.0, 3.0];
        let camera = H4ShadowCamera::new(H4ShadowCamera::DOWN, center, 0.5);
        let clip = |point: Vector| {
            let m = &camera.view_projection;
            std::array::from_fn::<f32, 3, _>(|column| {
                (0..3)
                    .map(|row| point[row] * m[row * 4 + column])
                    .sum::<f32>()
                    + m[12 + column]
            })
        };
        let top = clip([1.0, 2.0, 3.5]);
        let bottom = clip([1.0, 2.0, 2.5]);
        assert!((top[2] + 1.0).abs() < 1e-5, "{top:?}");
        assert!(bottom[2] > -1.0 && bottom[2] < 1.0, "{bottom:?}");
        let middle = clip(center);
        assert!(
            middle[0].abs() < 1e-5 && middle[1].abs() < 1e-5,
            "{middle:?}"
        );
        let side = clip([1.5, 2.0, 3.0]);
        assert!(
            (side[0].abs().max(side[1].abs()) - 1.0).abs() < 1e-5,
            "the sphere's edge at the map's: {side:?}"
        );
        assert_eq!(camera.pixels, 264);
    }

    #[test]
    fn the_shadow_direction_turns_into_the_normal_buffers_space() {
        let camera = H4ShadowCamera::new(H4ShadowCamera::DOWN, [0.0; 3], 1.0);
        let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        assert_eq!(camera.direction_in(&identity), [-0.0, -0.0, 1.0]);
        // A camera whose rows swap y and z.
        let swapped = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        assert_eq!(camera.direction_in(&swapped), [-0.0, 1.0, -0.0]);
    }
}
