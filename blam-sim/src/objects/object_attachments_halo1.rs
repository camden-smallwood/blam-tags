//! Halo CE object attachments, device inputs at rest, and the geometry of
//! the passes that draw object shadows (7) and dynamic lights (8, 12) on the
//! structure. Package W10b (no Ares counterpart: Halo CE's `objects.c`,
//! `lights.c` and `rasterizer_dx9_shadows.c`, read in MCC
//! `haloce_mcc_tag_test.exe`).
//!
//! - **Attachments** (`attachments_new` from `object_new`, 2-ce §7): every
//!   created object carries its definition's `attachments` (lights, looping
//!   sounds, contrails, particle systems, effects), each at a marker, scaled
//!   and tinted by the object's function outputs (`primary scale`,
//!   `secondary scale`: `A out`…`D out`; `change color`: A…D).
//! - **Device inputs at rest** (`device_add_scenario_information` MCC
//!   `0x51C6E0`, 2-ce §10): power from the power group's `initial value`,
//!   else 0 when `initially off`, else 1; position as the level load gives it
//!   ([`CreatedObject::device_position`]).
//! - **Dynamic lights**: the sphere `lights_render_diffuse` (MCC `0x7FC690`)
//!   and `lights_render_specular` (MCC `0x7FC880`) gather structure surfaces
//!   in ([`halo1_light_bounding_sphere`]); the gel frame and the vertex
//!   constants c13–c17 of `environment_diffuse_light.vsh` (MCC `0x847FA0`,
//!   [`halo1_diffuse_light_constants`]) and of the non-spot
//!   `environment_specular_light.vsh` (MCC `0x84D320`,
//!   [`halo1_specular_light_constants`]).
//! - **Object shadows**: the shadow matrix `render_object` builds (MCC
//!   `0x82FDE0`: origin the bounding-sphere centre, up the lighting's
//!   `shadow vector`, forward `perpendicular3d` of it), the shadow map's
//!   constants (`rasterizer_environment_shadow_begin` MCC `0x85C8A0`), the
//!   colour sent (`lerp(white, shadow colour, fade)`), the projection onto the
//!   structure (`rasterizer_environment_shadow_draw` MCC `0x85CC60`) and the
//!   blur's four taps (`rasterizer_shadow_convolve` MCC `0x85D740`).
//!
//! [`CreatedObject::device_position`]: crate::objects::object_placement::CreatedObject::device_position

use std::collections::HashMap;

use blam_tags::TagStruct;

use crate::geometry::geometry_sampling::{object_struct, read_tag};
use crate::render::render_fog_halo1::halo1_tag_ref_field;
use crate::scenario::scenario::{Placement, ScenarioModel};
use crate::scenario::scenario_level_assembly_halo1::Halo1LightDefinition;
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::{TagProvider, TagRef};

/// One element of an object definition's `attachments`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Halo1Attachment {
    /// `type`: a `light`, `sound_looping`, `contrail`, `particle_system` or
    /// `effect`.
    pub tag: TagRef,
    pub marker: String,
    /// `primary scale`: the output (0 = `A out` … 3 = `D out`) it reads; `None`
    /// reads 1.
    pub primary_scale: Option<u8>,
    pub secondary_scale: Option<u8>,
    /// `change color`: the change colour (0 = A … 3 = D) it is tinted by.
    pub change_color: Option<u8>,
}

/// The slot an attachment's function or change-colour enum names: `none`
/// is none; `A out`/`A` is 0 … `D out`/`D` is 3.
pub fn halo1_attachment_slot(option: Option<&str>) -> Option<u8> {
    let name = option?.trim();
    let first = name.chars().next()?.to_ascii_uppercase();
    if name.eq_ignore_ascii_case("none") || !('A'..='D').contains(&first) {
        return None;
    }
    // `A out` or `A`, nothing longer that starts with the letter.
    let rest = name[1..].trim();
    (rest.is_empty() || rest.eq_ignore_ascii_case("out")).then_some(first as u8 - b'A')
}

/// An object struct's `attachments`.
pub fn halo1_attachments_read(object: &TagStruct<'_>) -> Vec<Halo1Attachment> {
    let Some(block) = object.field("attachments").and_then(|f| f.as_block()) else { return Vec::new() };
    block
        .iter()
        .filter_map(|a| {
            let tag = halo1_tag_ref_field(&a, "type").filter(|r| !r.path.is_empty())?;
            Some(Halo1Attachment {
                tag,
                marker: a.read_string("marker").unwrap_or_default(),
                primary_scale: halo1_attachment_slot(a.read_enum_name("primary scale").as_deref()),
                secondary_scale: halo1_attachment_slot(a.read_enum_name("secondary scale").as_deref()),
                change_color: halo1_attachment_slot(a.read_enum_name("change color").as_deref()),
            })
        })
        .collect()
}

/// Per [`Level::objects`] index, its definition's attachments, each
/// definition read once.
pub fn halo1_object_attachments(level: &Level, p: &mut dyn TagProvider, warnings: &mut Vec<String>) -> Vec<Vec<Halo1Attachment>> {
    let mut by_definition: HashMap<String, Vec<Halo1Attachment>> = HashMap::new();
    level
        .objects
        .iter()
        .map(|o| {
            let Some(def) = level.scenario.placements.get(o.placement as usize).and_then(|p| p.definition.as_ref()) else { return Vec::new() };
            let key = format!("{}|{}", def.group, def.path.to_ascii_lowercase());
            if let Some(known) = by_definition.get(&key) {
                return known.clone();
            }
            let read = read_tag(p, def, warnings).map(|t| object_struct(t.root(), 0).map(|s| halo1_attachments_read(&s)).unwrap_or_default()).unwrap_or_default();
            by_definition.insert(key, read.clone());
            read
        })
        .collect()
}

/// A device's `power` at rest (`device_add_scenario_information` MCC
/// `0x51C6E0`): its power group's `initial value`, else 0 when `initially
/// off`, else 1. `None` for an object that is not a device.
pub fn halo1_device_power(model: &ScenarioModel, placement: &Placement) -> Option<f32> {
    if !placement.kind.is_device() {
        return None;
    }
    let d = placement.device.as_ref()?;
    Some(match d.power_group.and_then(|g| model.device_groups.get(usize::from(g))) {
        Some(g) => g.initial_value,
        None if d.initially_off => 0.0,
        None => 1.0,
    })
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn add_scaled(a: [f32; 3], b: [f32; 3], k: f32) -> [f32; 3] {
    [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k]
}

/// `v` normalised when longer than 0.0001 (`normalize3d`), else as it is.
fn normalized(v: [f32; 3]) -> [f32; 3] {
    let l = dot(v, v).sqrt();
    if l < 0.0001 { v } else { v.map(|c| c / l) }
}

/// The sphere a dynamic light gathers structure surfaces in (MCC
/// `0x7FC690`): its whole radius round it with a cutoff of 90° or more; a
/// sphere of radius `r·sin c` round `p + f·r·cos c` from 45°; `r / cos c` long
/// along the axis and as wide under 45°. `radius` is the light's this frame
/// (× 2 for the specular pass, MCC `0x7FC880`).
pub fn halo1_light_bounding_sphere(position: [f32; 3], forward: [f32; 3], radius: f32, light: &Halo1LightDefinition) -> ([f32; 3], f32) {
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};
    let cutoff = light.cutoff_angle;
    if cutoff >= FRAC_PI_2 {
        return (position, radius);
    }
    // The run-time +32 and +40: cos and sin of the cutoff (the block proc at
    // MCC `0x7F83C0`).
    let (sin, cos) = cutoff.sin_cos();
    if cutoff >= FRAC_PI_4 {
        (add_scaled(position, forward, cos * radius), sin * radius)
    } else {
        let r = radius / cos;
        (add_scaled(position, forward, r), r)
    }
}

/// `matrix4x3_rotation_from_angles(a, b, c)` (MCC `0x7B25F0`): its forward,
/// left and up columns.
pub fn halo1_rotation_from_angles(a: f32, b: f32, c: f32) -> [[f32; 3]; 3] {
    let (sa, ca) = a.sin_cos();
    let (sb, cb) = b.sin_cos();
    let (sc, cc) = c.sin_cos();
    [
        [ca * cb, sa * cc - sb * sc * ca, sb * cc * ca + sa * sc],
        [-sa * cb, sb * sc * sa + ca * cc, ca * sc - sb * cc * sa],
        [-sb, -cb * sc, cb * cc],
    ]
}

/// `matrix4x3_transform_normal`: `v` in the columns' frame.
fn transform_normal(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|k| m[0][k] * v[0] + m[1][k] * v[1] + m[2][k] * v[2])
}

/// The gel's frame (MCC `0x847FA0`): the light's forward and up turned by
/// the gel rotation of the three periodic values (`yaw`, `pitch`, `roll`
/// functions at time ÷ period, used as radians as they are), and their cross
/// product `forward × up` normalised: `[forward, side, up]`.
pub fn halo1_gel_basis(forward: [f32; 3], up: [f32; 3], yaw: f32, pitch: f32, roll: f32) -> [[f32; 3]; 3] {
    let m = halo1_rotation_from_angles(yaw, pitch, roll);
    let f = transform_normal(&m, forward);
    let u = transform_normal(&m, up);
    [f, normalized(cross(f, u)), u]
}

/// `environment_diffuse_light.vsh`'s c13–c17 (MCC `0x847FA0`): the light's
/// position with `0.5 / radius`, the gel frame's three axes negated (w 1),
/// then (1, 0, 0, 0).
pub fn halo1_diffuse_light_constants(position: [f32; 3], radius: f32, gel: &[[f32; 3]; 3]) -> [[f32; 4]; 5] {
    let neg = |v: [f32; 3]| [-v[0], -v[1], -v[2], 1.0];
    [[position[0], position[1], position[2], 0.5 / radius], neg(gel[0]), neg(gel[1]), neg(gel[2]), [1.0, 0.0, 0.0, 0.0]]
}

/// The non-spot `environment_specular_light.vsh`'s c13–c17 (MCC `0x84D320`,
/// a light with no cone or no cube map): the position with `0.5 / (2 ×
/// radius)` (the light's run-time +36 is 2), then four (0, 0, 0, 1).
pub fn halo1_specular_light_constants(position: [f32; 3], radius: f32) -> [[f32; 4]; 5] {
    let z = [0.0, 0.0, 0.0, 1.0];
    [[position[0], position[1], position[2], 0.5 / (2.0 * radius)], z, z, z, z]
}

/// The specular light's run-time radius scale (light +36, 2): the pass reaches
/// twice the light's radius (MCC `0x7FC880`, `0x84D320`, `0x84DB20`).
pub const HALO1_SPECULAR_RADIUS_SCALE: f32 = 2.0;

/// The spot `environment_specular_spot_light.vsh`'s c13–c17 (MCC `0x84DB20`,
/// a light with a cone and a cube map), `R` the radius times
/// [`HALO1_SPECULAR_RADIUS_SCALE`]: the position with `0.5 / R`; the gel frame
/// negated (w 1): forward, `forward × up` normalised (as it is under 0.0001
/// long), up; then the distance row `(forward × 2/R, −1)`, whose
/// `saturate(dot(V − p, row.xyz) + row.w)` the stage writes as `D1.w` (0 to
/// R/2 down the axis, 1 at R). Unlike the diffuse pass (`0x847FA0`) the gel
/// is not turned by the light's yaw, pitch and roll functions.
pub fn halo1_specular_spot_light_constants(position: [f32; 3], forward: [f32; 3], up: [f32; 3], radius: f32) -> [[f32; 4]; 5] {
    let r = HALO1_SPECULAR_RADIUS_SCALE * radius;
    let half = r - r * 0.5;
    let side = normalized(cross(forward, up));
    let neg = |v: [f32; 3]| [-v[0], -v[1], -v[2], 1.0];
    [
        [position[0], position[1], position[2], 0.5 / r],
        neg(forward),
        neg(side),
        neg(up),
        [forward[0] / half, forward[1] / half, forward[2] / half, -(r * 0.5) / half],
    ]
}

/// Whether the specular pass takes its non-spot form (MCC `0x84D320`): no
/// cone (`cos falloff` −1), or neither cube map.
pub fn halo1_specular_is_point(light: &Halo1LightDefinition) -> bool {
    light.cos_falloff == -1.0 || (light.primary_cube_map.is_none() && light.secondary_cube_map.is_none())
}

/// `perpendicular3d` (MCC): a vector at right angles to `v`, dropping its
/// smallest component.
pub fn halo1_perpendicular(v: [f32; 3]) -> [f32; 3] {
    let [ax, ay, az] = v.map(f32::abs);
    if ay < ax || az < ax {
        if az < ay { [v[1], -v[0], 0.0] } else { [-v[2], 0.0, v[0]] }
    } else {
        [0.0, v[2], -v[1]]
    }
}

/// An object's shadow matrix (MCC `0x82FDE0`): origin the bounding-sphere
/// centre, up the `shadow vector`, forward its perpendicular normalised,
/// left `up × forward` (`matrix4x3_from_point_and_vectors`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo1ShadowMatrix {
    pub forward: [f32; 3],
    pub left: [f32; 3],
    pub up: [f32; 3],
    pub position: [f32; 3],
    pub radius: f32,
}

impl Halo1ShadowMatrix {
    pub fn new(center: [f32; 3], radius: f32, shadow_vector: [f32; 3]) -> Self {
        let forward = normalized(halo1_perpendicular(shadow_vector));
        Self { forward, left: cross(shadow_vector, forward), up: shadow_vector, position: center, radius }
    }

    /// `model_shadow.vsh`'s c13–c16 (MCC `0x85C8A0`): the forward and left
    /// axes over the radius, the centre taken off; then (0, 0, 0, 0.5) and
    /// (0, 0, 0, 1): an orthographic view down the shadow vector, ±radius
    /// across.
    pub fn map_constants(&self) -> [[f32; 4]; 4] {
        let k = 1.0 / self.radius;
        let row = |a: [f32; 3]| [a[0] * k, a[1] * k, a[2] * k, -dot(a, self.position) * k];
        [row(self.forward), row(self.left), [0.0, 0.0, 0.0, 0.5], [0.0, 0.0, 0.0, 1.0]]
    }

    /// `environment_shadow.vsh`'s c13–c17 (MCC `0x85CC60`): the shadow map's
    /// `u = 0.5 + 0.5·forward·(P − c)/r`, `v = 0.5 − 0.5·left·(P − c)/r`; the
    /// fade forward `up·(P − c)/(4r)` and reverse `−up·(P − c)/(0.5r)`; the
    /// axis (w 0).
    pub fn receiver_constants(&self) -> [[f32; 4]; 5] {
        let r = self.radius;
        let (f, l, u, p) = (self.forward, self.left, self.up, self.position);
        let h = 0.5 / r;
        let q = 1.0 / (4.0 * r);
        let e = 1.0 / (0.5 * r);
        [
            [h * f[0], h * f[1], h * f[2], (1.0 - dot(p, f) / r) * 0.5],
            [-h * l[0], -h * l[1], -h * l[2], (dot(p, l) / r + 1.0) * 0.5],
            [u[0] * q, u[1] * q, u[2] * q, -dot(p, u) * q],
            [-u[0] * e, -u[1] * e, -u[2] * e, dot(p, u) * e],
            [u[0], u[1], u[2], 0.0],
        ]
    }

    /// Whether `point` lies in the box the receivers are gathered from
    /// (2-ce §3.2): ±r across the two axes, −0.5r to +4r along the shadow
    /// vector.
    pub fn box_contains(&self, point: [f32; 3]) -> bool {
        let d = [point[0] - self.position[0], point[1] - self.position[1], point[2] - self.position[2]];
        let r = self.radius;
        let along = dot(d, self.up);
        dot(d, self.forward).abs() <= r && dot(d, self.left).abs() <= r && (-0.5 * r..=4.0 * r).contains(&along)
    }
}

/// The colour `render_object` sends (MCC `0x82FDE0`): `shadow colour × fade +
/// (1 − fade)`; the env pass's pixel c0 is one minus it.
pub fn halo1_shadow_color_sent(shadow_color: [f32; 3], fade: f32) -> [f32; 3] {
    shadow_color.map(|c| c * fade + (1.0 - fade))
}

/// `rasterizer_shadow_convolve`'s four tap offsets (MCC `0x85D740`, c13–c20
/// of `convolution.vsh` from `0xB39C50`…`0xB39C80`): ±1/256 (half a texel
/// of the 128² map) on both axes, `(−,−), (+,+), (−,+), (+,−)`.
pub const HALO1_SHADOW_CONVOLVE_TAPS: [[f32; 2]; 4] = [[-1.0 / 256.0, -1.0 / 256.0], [1.0 / 256.0, 1.0 / 256.0], [-1.0 / 256.0, 1.0 / 256.0], [1.0 / 256.0, -1.0 / 256.0]];

/// The side of the shadow targets 3 and 4.
pub const HALO1_SHADOW_MAP_SIZE: u32 = 128;

/// `object_get_level_of_detail_pixels` (MCC `0x82F700`, 2-ce §9) at model
/// quality 2: `2 r × projection_yy × height / 2 / max(|depth|, 0.1)`.
pub fn halo1_level_of_detail_pixels(radius: f32, view_depth: f32, projection_yy: f32, height: f32) -> f32 {
    2.0 * radius * projection_yy * height * 0.5 / view_depth.abs().max(0.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_read_letters_and_outputs() {
        assert_eq!(halo1_attachment_slot(Some("none")), None);
        assert_eq!(halo1_attachment_slot(Some("A out")), Some(0));
        assert_eq!(halo1_attachment_slot(Some("D out")), Some(3));
        assert_eq!(halo1_attachment_slot(Some("C")), Some(2));
        assert_eq!(halo1_attachment_slot(None), None);
        // The control: a name that only starts with a letter is not a slot.
        assert_eq!(halo1_attachment_slot(Some("Bogus")), None);
    }

    #[test]
    fn the_rotation_of_no_angles_is_the_identity_and_yaw_turns_forward_left() {
        let m = halo1_rotation_from_angles(0.0, 0.0, 0.0);
        assert_eq!(m, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let y = halo1_rotation_from_angles(std::f32::consts::FRAC_PI_2, 0.0, 0.0);
        assert!((y[0][1] - 1.0).abs() < 1e-6 && y[0][0].abs() < 1e-6, "{y:?}");
    }

    #[test]
    fn a_wide_light_gathers_its_whole_sphere_and_a_narrow_one_reaches_down_its_axis() {
        let wide = Halo1LightDefinition { cutoff_angle: std::f32::consts::PI, ..Halo1LightDefinition::default() };
        assert_eq!(halo1_light_bounding_sphere([1.0, 2.0, 3.0], [1.0, 0.0, 0.0], 5.0, &wide), ([1.0, 2.0, 3.0], 5.0));
        let cone = Halo1LightDefinition { cutoff_angle: 60f32.to_radians(), ..Halo1LightDefinition::default() };
        let (c, r) = halo1_light_bounding_sphere([0.0; 3], [1.0, 0.0, 0.0], 10.0, &cone);
        assert!((c[0] - 5.0).abs() < 1e-4 && (r - 8.660_254).abs() < 1e-4, "{c:?} {r}");
        let narrow = Halo1LightDefinition { cutoff_angle: 30f32.to_radians(), ..Halo1LightDefinition::default() };
        let (c, r) = halo1_light_bounding_sphere([0.0; 3], [1.0, 0.0, 0.0], 10.0, &narrow);
        assert!((c[0] - 11.547).abs() < 1e-3 && (r - 11.547).abs() < 1e-3);
    }

    #[test]
    fn the_shadow_projection_maps_the_box_to_the_map() {
        let m = Halo1ShadowMatrix::new([10.0, 0.0, 2.0], 0.5, [0.0, 0.0, -1.0]);
        // Axes at right angles, unit length.
        assert!(dot(m.forward, m.up).abs() < 1e-6 && dot(m.left, m.up).abs() < 1e-6 && dot(m.forward, m.left).abs() < 1e-6);
        let c = m.receiver_constants();
        let at = |row: [f32; 4], p: [f32; 3]| row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + row[3];
        // The centre lands at the map's middle; the forward edge at u = 1.
        assert!((at(c[0], m.position) - 0.5).abs() < 1e-6 && (at(c[1], m.position) - 0.5).abs() < 1e-6);
        let edge = add_scaled(m.position, m.forward, 0.5);
        assert!((at(c[0], edge) - 1.0).abs() < 1e-5);
        // Fade forward is 1 at 4r down the shadow vector; reverse 1 at 0.5r up.
        assert!((at(c[2], add_scaled(m.position, m.up, 2.0)) - 1.0).abs() < 1e-5);
        assert!((at(c[3], add_scaled(m.position, m.up, -0.25)) - 1.0).abs() < 1e-5);
        assert!(m.box_contains([10.0, 0.0, 0.5]));
        // The control: above the reverse limit is outside.
        assert!(!m.box_contains([10.0, 0.0, 2.3]));
        // The map's own projection: the centre at clip 0, the left edge at 1.
        let map = m.map_constants();
        assert!(at(map[0], m.position).abs() < 1e-6 && (at(map[1], add_scaled(m.position, m.left, 0.5)) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn the_colour_sent_fades_to_white() {
        assert_eq!(halo1_shadow_color_sent([0.2, 0.4, 0.0], 1.0), [0.2, 0.4, 0.0]);
        assert_eq!(halo1_shadow_color_sent([0.2, 0.4, 0.0], 0.0), [1.0; 3]);
    }

    /// The spot constants (MCC `0x84DB20`): the distance row reads 0 at
    /// half the doubled radius down the axis and 1 at its end; the gel frame
    /// is the light's own, negated. The control: the point form's c17 is
    /// (0, 0, 0, 1), so a point light has no distance row.
    #[test]
    fn the_spot_specular_rows_fall_off_over_the_far_half_of_twice_the_radius() {
        let c = halo1_specular_spot_light_constants([1.0, 2.0, 3.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 5.0);
        assert_eq!(c[0], [1.0, 2.0, 3.0, 0.05]);
        assert_eq!(c[1], [-1.0, 0.0, 0.0, 1.0]);
        assert_eq!(c[2], [0.0, 1.0, 0.0, 1.0], "forward × up is −y, negated +y");
        assert_eq!(c[3], [0.0, 0.0, -1.0, 1.0]);
        let d1 = |distance: f32| (c[4][0] * distance + c[4][3]).clamp(0.0, 1.0);
        assert!(d1(5.0).abs() < 1e-6 && (d1(10.0) - 1.0).abs() < 1e-6 && (d1(7.5) - 0.5).abs() < 1e-6);
        assert_eq!(d1(1.0), 0.0, "nearer than R/2: no attenuation");
        assert_eq!(halo1_specular_light_constants([1.0, 2.0, 3.0], 5.0)[4], [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn perpendiculars_are_at_right_angles() {
        for v in [[0.0, 0.0, -1.0], [0.6, 0.0, -0.8], [0.1, 0.9, 0.3], [1.0, 0.0, 0.0]] {
            let p = halo1_perpendicular(v);
            assert!(dot(p, v).abs() < 1e-6 && dot(p, p) > 0.0, "{v:?} {p:?}");
        }
    }
}
