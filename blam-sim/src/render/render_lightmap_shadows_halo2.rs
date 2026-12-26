//! The projection and falloff of Halo 2's shadows: the lightmap object shadows
//! and those of a light that throws a gel.

use blam_tags::math::real_math::{BoundingSphere, cross, distance, dot, length, plus, scaled, unit_above};

use crate::objects::lights_halo2::H2GelRows;

/// Target 10's side at the top quality (`Q/4`, Q = 1024; the apply's own
/// comment: "a largest shadow map buffer (which is 256px)").
pub const HALO2_SHADOW_TARGET_SIDE: u32 = 256;
/// At or below this alpha a caster casts nothing (`0x6BA7F0`).
pub const HALO2_SHADOW_ALPHA_CUT: f32 = 0.09;
/// `GLOBAL lightmap shadow darkening` (`M 0xEB9CAC`).
pub const HALO2_SHADOW_DARKENING: f32 = 1.0;
/// The fake light's stored field of view (`M 0xE9C908`).
pub const FAKE_LIGHT_FIELD_OF_VIEW: f32 = 0.005_555_555_7;
/// The extent factors `M 0xEB9F30` and `M 0xEB9F34`.
const EXTENT_LEAD: f32 = 2.0;
const EXTENT_TAIL: f32 = 1.0;
/// The bounding radius floor (`0x6BA7F0`).
const MIN_RADIUS: f32 = 0.000_2;
/// `rasterizer_blur_target`'s arguments for target 10: two passes, a step
/// of 1 grown by `1 + box` (box 0.5) a pass, and the alpha weight `clamp01(
/// 0·0.5 + 0.5)`.
pub const HALO2_SHADOW_BLUR_STEPS: [f32; 2] = [1.0, 1.5];
pub const HALO2_SHADOW_BLUR_ALPHA: f32 = 0.5;

/// Fade after the model's load step has resolved its shadow cutoff.
pub fn object_shadow_fade(cutoff: f32, radius: f32, distance: f32) -> f32 {
    let span = radius * 7.0;
    let fade = if distance >= cutoff + span {
        0.0
    } else if distance > cutoff {
        let f = 1.0 - (distance - cutoff) / span;
        if f < 0.0 || f.min(1.0) <= 0.095 { 0.0 } else { f.min(1.0) }
    } else {
        1.0
    };
    ((fade * 255.0) as u8) as f32 / 255.0
}

/// A caster's alpha: its fade × its record's shadow opacity, `None` at or
/// below [`HALO2_SHADOW_ALPHA_CUT`].
pub fn halo2_lightmap_shadow_alpha(fade: f32, opacity: f32) -> Option<f32> {
    let alpha = fade * opacity;
    (opacity > 0.0 && alpha > HALO2_SHADOW_ALPHA_CUT).then_some(alpha)
}

/// The vertex constants the two shadow vertex shaders read.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo2ShadowConstants {
    /// The apex, w 1.
    pub c31: [f32; 4],
    /// The map's u and v rows (w 0).
    pub c33: [f32; 4],
    pub c34: [f32; 4],
    /// The forward row (its w unread by the vertex shaders).
    pub c35: [f32; 4],
    /// The generation's depth: `(d/cutoff, −apex back/cutoff)`.
    pub c40: [f32; 4],
    /// `(−d, 0)`: the facing term.
    pub c41: [f32; 4],
    /// The near-fade mask's u and v rows.
    pub c44: [f32; 4],
    pub c45: [f32; 4],
}

/// The vertex registers the `shadow_buffer_*` shaders read, from c0 up to c48.
pub type Halo2ShadowRegisters = [[f32; 4]; 49];

fn registers(given: &[(usize, [f32; 4])]) -> Halo2ShadowRegisters {
    let mut bank = [[0.0; 4]; 49];
    for &(register, row) in given {
        bank[register] = row;
    }
    bank
}

impl Halo2ShadowConstants {
    /// What `shadow_buffer_application_lightmap` reads.
    pub fn registers(&self) -> Halo2ShadowRegisters {
        registers(&[
            (31, self.c31),
            (33, self.c33),
            (34, self.c34),
            (35, self.c35),
            (40, self.c40),
            (41, self.c41),
            (44, self.c44),
            (45, self.c45),
        ])
    }

    /// What `shadow_buffer_generation_lightmap` reads. The shader puts v = 0 on
    /// the top row; our rows run from the bottom up and the receivers read
    /// row 0 at v = 0, so v goes in as `1 - v` (`c35 - c34` over `c35`).
    pub fn generation_registers(&self) -> Halo2ShadowRegisters {
        let mut bank = self.registers();
        bank[34] = std::array::from_fn(|axis| if axis == 3 { 0.0 } else { self.c35[axis] - self.c34[axis] });
        bank
    }
}

/// A `light` tag's `shadow tap bias`: how its shadow is read by an eye that is
/// near it. Far off, all read one place and are dark outside the map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Halo2ShadowTaps {
    /// `3 tap`.
    #[default]
    Three,
    /// `UNUSED`: as near as `3 tap`, but the taps read one place.
    Unused,
    /// `1 tap`: never near.
    One,
}

impl Halo2ShadowTaps {
    pub fn from_option(option: &str) -> Self {
        match option {
            "3 tap" => Self::Three,
            "UNUSED" => Self::Unused,
            _ => Self::One,
        }
    }

    /// Whether the receivers of a light in `sphere` take implementation 1 of
    /// `shadow_apply_combined` for an eye at `eye` (Sapien `0x813FA0`, where
    /// `0x9F94D0` leaves more than 0 up to half a radius past the sphere).
    pub fn is_near(self, sphere: &BoundingSphere, eye: [f32; 3]) -> bool {
        self != Self::One && distance(eye, sphere.center) - sphere.radius < (sphere.radius * 0.5).max(0.1)
    }

    /// How far the taps stand from their middle, in texels (Sapien `0xAA6AC0`).
    pub fn spread(self, near: bool) -> f32 {
        if near && self == Self::Three { 0.325 } else { 0.0 }
    }
}

/// c43, for a map of `side` texels.
fn tap_offsets(spread: f32, side: u32) -> [f32; 4] {
    let texel = 1.0 / side.max(1) as f32;
    [(0.5 + spread) * texel, (0.5 - spread) * texel, 0.0, 0.0]
}

/// What `sub_946960` leaves between a frustum's apex and its near edge.
const GEL_NEAR_BIAS: f32 = 0.0078125;

/// The registers of a light that throws a gel (Sapien `0xAA6AC0`), for its
/// casters (`shadow_buffer_generation`) and its receivers
/// (`shadow_buffer_application_1tap`, `_3tap`). `near`: how far behind its place
/// the apex stands at least; at none the map would hold one depth only.
/// `spread`: [`Halo2ShadowTaps::spread`].
///
/// The casters' place in the map goes through c48 (scale, then offset), which
/// is `(1, 1, 0, 0)` in the game. Here it turns v over, as in
/// [`Halo2ShadowConstants::generation_registers`]. The receivers' use of c48 is
/// a coordinate that none of their pixel shaders reads.
pub fn halo2_lamp_registers(gel: &H2GelRows, near: f32, spread: f32, side: u32) -> Option<Halo2ShadowRegisters> {
    let [u, v, along, edge] = gel.rows;
    let xyz = |[x, y, z, _]: [f32; 4]| [x, y, z];
    let scale = length(xyz(along));
    let forward = unit_above(scaled(xyz(along), -1.0), 1e-6)?;
    let behind = (0.5 - edge[3]) / length(xyz(edge)) - GEL_NEAR_BIAS;
    let cutoff = (1.0 - along[3]) / scale - behind;
    if !behind.is_finite() || !cutoff.is_finite() || cutoff <= 0.0 {
        return None;
    }
    let [x, y, z] = gel.apex;
    let [fx, fy, fz] = scaled(forward, 1.0 / cutoff);
    let flat = |[x, y, z, _]: [f32; 4]| [x, y, z, 0.0];
    Some(registers(&[
        (31, [x, y, z, 1.0]),
        (32, [x, y, z, 0.0]),
        (33, flat(u)),
        (34, flat(v)),
        (35, along),
        (36, edge),
        (40, [fx, fy, fz, -behind.max(near) / cutoff]),
        (43, tap_offsets(spread, side)),
        (46, flat(u)),
        (47, flat(v)),
        (48, [1.0, -1.0, 0.0, 1.0]),
    ]))
}

/// One caster's fake light (module doc, step 2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo2LightmapShadow {
    /// The object's bounding-sphere centre (the light state's position).
    pub center: [f32; 3],
    /// Forward (the shadow direction, normalised), up and left
    /// (`cross(forward, up)`, the geometry's +28).
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub left: [f32; 3],
    /// r and R (`0x6BB2F0`).
    pub radius: f32,
    pub lateral_radius: f32,
    /// The definition's +32, +44 and +48 for this caster.
    pub near_width: f32,
    pub falloff: f32,
    pub cutoff: f32,
    /// `tan(fov/2)` (the geometry's +76; × height scale 1 its +80).
    pub tan_half: f32,
    /// How far the apex sits behind the centre (the geometry's +40), and
    /// the apex (+44).
    pub apex_back: f32,
    pub apex: [f32; 3],
}

impl Halo2LightmapShadow {
    /// The object's own perspective map, with no grid snapping (MCC Sapien
    /// `0x814F50`). `look_along` and the apply rows use the same axes.
    pub fn camera(&self, side: u32) -> crate::render::render_view::View {
        use crate::render::render_view::{View, look_along, reversed_projection};
        let mut projection = reversed_projection(
            FAKE_LIGHT_FIELD_OF_VIEW, 1.0, (self.apex_back - self.radius).max(MIN_RADIUS),
            Some(self.apex_back + self.cutoff),
        );
        // The generate shader's D·c33 maps a point on `left` to the low U
        // edge. `look_along`'s first row gives that same point positive X.
        projection[0][0] = -projection[0][0];
        View {
            position: self.apex,
            forward: self.forward,
            view: look_along(self.apex, self.forward, self.up),
            projection,
            size: [side; 2],
            ..View::default()
        }
    }

    /// The light of a caster at `center` with radii `radius` (r) and
    /// `lateral` (R), down `direction`; `None` for no direction.
    pub fn new(center: [f32; 3], radius: f32, lateral: f32, direction: [f32; 3]) -> Option<Self> {
        let forward = unit_above(direction, 1e-6)?;
        let (r, lateral) = (radius.max(MIN_RADIUS), lateral.max(MIN_RADIUS));
        let m = forward[0].abs().max(forward[1].abs()) + EXTENT_LEAD * r;
        let falloff = m - r;
        let cutoff = EXTENT_TAIL * r + m - r;
        let near_width = lateral * 2.0;
        let k = if forward[1].abs() >= 0.9 { [-1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let up = unit_above(cross(forward, k), 1e-6)?;
        let left = cross(forward, up);
        let tan_half = (FAKE_LIGHT_FIELD_OF_VIEW * 0.5).tan();
        let apex_back = (near_width / tan_half) * 0.5;
        let apex = plus(center, scaled(forward, -apex_back));
        Some(Self { center, forward, up, left, radius: r, lateral_radius: lateral, near_width, falloff, cutoff, tan_half, apex_back, apex })
    }

    /// The constants (module doc, step 3), falloff geometry 1: `v128 =
    /// −1/(cutoff − falloff)`.
    pub fn constants(&self) -> Halo2ShadowConstants {
        let (f, l) = (self.forward, self.left);
        let v128 = -1.0 / (self.cutoff - self.falloff);
        let half = v128 * 0.5;
        let row = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w];
        // c33 = (L·(−1/tan) + f)·v128/2; c34 = ((f × L)·(−1/(tan·hs)) + f)·v128/2.
        let along_u = plus(scaled(l, -1.0 / self.tan_half), f);
        let fl = cross(f, l);
        let along_v = plus(scaled(fl, -1.0 / self.tan_half), f);
        let c35 = row(scaled(f, v128), (self.apex_back + self.falloff) * v128);
        let inverse_cutoff = 1.0 / self.cutoff;
        let s = if self.cutoff > self.falloff { 1.0 / (self.cutoff - self.falloff) } else { 1000.0 };
        let near = plus(self.center, scaled(f, 0.01));
        let start = plus(self.center, scaled(f, self.falloff));
        Halo2ShadowConstants {
            c31: row(self.apex, 1.0),
            c33: row(scaled(along_u, half), 0.0),
            c34: row(scaled(along_v, half), 0.0),
            c35,
            c40: row(scaled(f, inverse_cutoff), -self.apex_back * inverse_cutoff),
            c41: row(scaled(f, -1.0), 0.0),
            c44: row(scaled(f, -100.0), -100.0 * dot(near, scaled(f, -1.0))),
            c45: row(scaled(f, s), -s * dot(start, f)),
        }
    }

    /// Where world point `p` falls in the map, as both shaders compute it
    /// (`(dot(D, c33), dot(D, c34)) / dot(D, c35)`, D = apex − p).
    pub fn map_coordinates(&self, p: [f32; 3]) -> [f32; 2] {
        let c = self.constants();
        let d: [f32; 3] = std::array::from_fn(|k| self.apex[k] - p[k]);
        let w = dot(d, [c.c35[0], c.c35[1], c.c35[2]]);
        [dot(d, [c.c33[0], c.c33[1], c.c33[2]]) / w, dot(d, [c.c34[0], c.c34[1], c.c34[2]]) / w]
    }

    /// The near-fade mask's coordinates at `p` (`oT1`): `1 − 100·t` and
    /// `(t − falloff)/(cutoff − falloff)`, t the distance past the centre.
    pub fn fade_coordinates(&self, p: [f32; 3]) -> [f32; 2] {
        let c = self.constants();
        let q = [p[0], p[1], p[2], 1.0];
        let dot4 = |a: [f32; 4]| a[0] * q[0] + a[1] * q[1] + a[2] * q[2] + a[3] * q[3];
        [dot4(c.c44), dot4(c.c45)]
    }

    /// The shadow's visibility box (`0x6BA7F0`, `sub_4214D0` over the light's
    /// frame): from the centre along forward to `cutoff`, ±`near width`/2
    /// across and up. Origin, axes (forward, left, up), lower and upper.
    pub fn volume(&self) -> ([f32; 3], [[f32; 3]; 3], [f32; 3], [f32; 3]) {
        let h = self.near_width * 0.5;
        (self.center, [self.forward, self.left, self.up], [0.0, -h, -h], [self.cutoff, h, h])
    }

    /// The box's eight corners.
    pub fn volume_corners(&self) -> [[f32; 3]; 8] {
        let (origin, axes, lower, upper) = self.volume();
        std::array::from_fn(|i| {
            let pick = |k: usize| if (i >> k) & 1 == 0 { lower[k] } else { upper[k] };
            let mut p = origin;
            for (k, axis) in axes.iter().enumerate() {
                p = plus(p, scaled(*axis, pick(k)));
            }
            p
        })
    }
}

/// The 4-tap blur's kernel for pass `pass` (0 or 1) over a `side`² target
/// (`rasterizer_blur_target` M `0x938F30`, mode 1): taps at `(∓½, ∓½)·s/side`
/// in the game's order, colour weight 0.25, alpha weight
/// [`HALO2_SHADOW_BLUR_ALPHA`].
pub fn halo2_shadow_blur_kernel(pass: usize, side: u32) -> [[f32; 4]; 4] {
    let step = HALO2_SHADOW_BLUR_STEPS[pass.min(1)];
    let h = 0.5 * step / side.max(1) as f32;
    let a = HALO2_SHADOW_BLUR_ALPHA;
    [[-h, -h, 0.25, a], [h, -h, 0.25, a], [h, h, 0.25, a], [-h, h, 0.25, a]]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f32, b: f32, tolerance: f32) -> bool {
        (a - b).abs() <= tolerance
    }

    /// Straight down: the centre maps to the middle of the map, a point R
    /// across to an edge, and the map is near-orthographic (a point a radius
    /// lower lands where the centre's column does). The control: a point
    /// past the edge falls outside 0..1.
    #[test]
    fn the_centre_maps_to_the_middle_and_r_to_an_edge() {
        let s = Halo2LightmapShadow::new([10.0, 5.0, 2.0], 0.5, 0.5, [0.0, 0.0, -2.0]).expect("a light");
        assert_eq!(s.forward, [0.0, 0.0, -1.0]);
        let [u, v] = s.map_coordinates(s.center);
        assert!(near(u, 0.5, 1e-4) && near(v, 0.5, 1e-4), "{u} {v}");
        let across = plus(s.center, scaled(s.left, 0.5));
        let edge = s.map_coordinates(across);
        assert!(near(edge[0], 0.0, 1e-3) && near(edge[1], 0.5, 1e-3), "{edge:?}");
        let up_edge = s.map_coordinates(plus(s.center, scaled(s.up, 0.5)));
        assert!(near(up_edge[1], 1.0, 1e-3) || near(up_edge[1], 0.0, 1e-3), "{up_edge:?}");
        let below = s.map_coordinates([10.0, 5.0, 1.5]);
        assert!(near(below[0], 0.5, 1e-4) && near(below[1], 0.5, 1e-4));
        let past = s.map_coordinates(plus(s.center, scaled(s.left, 0.75)));
        assert!(past[0] < 0.0, "the control: past R is off the map ({past:?})");
    }

    #[test]
    fn the_map_camera_agrees_with_the_receiver_coordinates() {
        use crate::render::render_view::mat_row;
        let shadow = Halo2LightmapShadow::new([1.0, 2.0, 3.0], 0.5, 0.75, [0.2, 0.1, -1.0]).expect("valid shadow direction");
        let point = plus(plus(shadow.center, scaled(shadow.left, 0.3)), scaled(shadow.up, 0.2));
        let matrix = shadow.camera(256).view_projection();
        let coord = |row| mat_row(&matrix, row).iter().zip([point[0], point[1], point[2], 1.0]).map(|(a, b)| a * b).sum::<f32>();
        let clip_w = coord(3);
        let generated = [coord(0), coord(1)].map(|axis| axis / clip_w * 0.5 + 0.5);
        let received = shadow.map_coordinates(point);
        assert!(near(generated[0], received[0], 1e-4) && near(generated[1], received[1], 1e-4));
    }

    /// The extents: falloff m + r, cutoff m + 2r, near width 2R; the apex
    /// sits `near width / (2 tan(fov/2))` back.
    #[test]
    fn the_light_takes_the_casters_extents() {
        let s = Halo2LightmapShadow::new([0.0; 3], 0.4, 0.6, [0.6, 0.0, -0.8]).unwrap();
        assert!(near(s.falloff, 0.6 + 0.4, 1e-6) && near(s.cutoff, 0.6 + 0.8, 1e-6) && near(s.near_width, 1.2, 1e-6));
        assert!(near(s.apex_back * s.tan_half * 2.0, 1.2, 1e-4));
        assert!(near(dot(s.forward, s.up), 0.0, 1e-6) && near(dot(s.up, s.up), 1.0, 1e-5));
        // Facing up the y axis picks the other reference.
        let y = Halo2LightmapShadow::new([0.0; 3], 0.4, 0.4, [0.0, 1.0, 0.0]).unwrap();
        assert!(near(dot(y.up, y.up), 1.0, 1e-5));
        assert!(Halo2LightmapShadow::new([0.0; 3], 0.4, 0.4, [0.0; 3]).is_none(), "the control: no direction, no light");
    }

    /// The near-fade mask: above the centre u is past 1, from 0.01 below it
    /// 0; v runs 0..1 from falloff to cutoff.
    #[test]
    fn the_fade_coordinates_mask_above_and_past_the_cutoff() {
        let s = Halo2LightmapShadow::new([0.0; 3], 0.5, 0.5, [0.0, 0.0, -1.0]).unwrap();
        assert!(s.fade_coordinates([0.0, 0.0, 0.1])[0] > 1.0);
        assert!(near(s.fade_coordinates([0.0, 0.0, -0.01])[0], 0.0, 1e-4));
        assert!(near(s.fade_coordinates([0.0, 0.0, -s.falloff])[1], 0.0, 1e-4));
        assert!(near(s.fade_coordinates([0.0, 0.0, -s.cutoff])[1], 1.0, 1e-4));
    }

    #[test]
    fn object_shadow_tracks_the_loaded_model_cutoff() {
        assert_eq!(object_shadow_fade(2.0, 1.0, 1.5), 1.0);
        assert!(near(object_shadow_fade(2.0, 1.0, 5.5), 0.5, 1.0 / 255.0));
        assert_eq!(object_shadow_fade(2.0, 1.0, 8.5), 0.0);
        assert_eq!(object_shadow_fade(f32::INFINITY, 1.0, 500.0), 1.0);
        assert_eq!(halo2_lightmap_shadow_alpha(1.0, 0.05), None);
        assert_eq!(halo2_lightmap_shadow_alpha(0.5, 0.5), Some(0.25));
    }

    /// `shadow_buffer_generation_lightmap` with c34 turned: `1 - v`.
    #[test]
    fn the_casters_v_is_turned_over() {
        let shadow = Halo2LightmapShadow::new([1.0, 2.0, 3.0], 0.5, 0.75, [0.2, 0.1, -1.0]).expect("a light");
        let bank = shadow.constants().generation_registers();
        let point = plus(plus(shadow.center, scaled(shadow.left, 0.3)), scaled(shadow.up, 0.2));
        let d: [f32; 3] = std::array::from_fn(|axis| shadow.apex[axis] - point[axis]);
        let of = |register: usize| dot(d, [bank[register][0], bank[register][1], bank[register][2]]);
        let [u, v] = shadow.map_coordinates(point);
        assert!(near(of(33) / of(35), u, 1e-4) && near(of(34) / of(35), 1.0 - v, 1e-4));
        assert!((v - 0.5).abs() > 0.05, "the control: the point is off the middle, {v}");
        assert_eq!(shadow.constants().registers()[34], shadow.constants().c34);
    }

    /// Depth in a lamp's map is 0 where the light stands, grows with the
    /// distance and stays below the 1 the map is cleared to; the middle of the
    /// cone is the middle of the map. The taps: 0.325 texels to either side of
    /// the half texel, and none for a light of one tap.
    #[test]
    fn a_lamps_registers_measure_from_its_place() {
        use crate::objects::lights_halo2::H2Frustum;

        let form = H2Frustum { near_width: 0.6, stretch: 1.0, half_view: 0.5, falloff: 3.0, cutoff: 6.0, gel: None };
        let gel = form.rows([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0).expect("a frustum");
        let bank = halo2_lamp_registers(&gel, 1e-3, Halo2ShadowTaps::Three.spread(true), 1024).expect("registers");
        let of = |register: usize, x: f32| {
            let d: [f32; 3] = std::array::from_fn(|axis| bank[31][axis] - [x, 0.0, 0.0][axis]);
            dot(d, [bank[register][0], bank[register][1], bank[register][2]])
        };
        let depth = |x: f32| (bank[40][3] - of(40, x)) / of(35, x);
        assert!(near(depth(1.0), 0.0, 1e-4), "{}", depth(1.0));
        assert!(depth(2.0) < depth(4.0) && depth(4.0) < depth(7.0) && depth(7.0) < 1.0);
        assert!(near(of(33, 4.0) / of(35, 4.0), 0.5, 1e-5) && near(of(34, 4.0) / of(35, 4.0), 0.5, 1e-5));
        assert!(near(bank[43][0] * 1024.0, 0.825, 1e-5) && near(bank[43][1] * 1024.0, 0.175, 1e-5));
        let one = halo2_lamp_registers(&gel, 1e-3, Halo2ShadowTaps::One.spread(true), 1024).expect("registers");
        assert_eq!(one[43][0], one[43][1]);
    }

    /// Sapien `0x9F94D0`, `0x813FA0` and `0xAA6AC0`: near is within a radius
    /// and a half of the middle, and at least a tenth past the sphere.
    #[test]
    fn only_a_near_eye_gets_the_three_taps() {
        let sphere = BoundingSphere { center: [1.0, 0.0, 0.0], radius: 4.0 };
        let near = |taps: Halo2ShadowTaps, x: f32| taps.is_near(&sphere, [1.0 + x, 0.0, 0.0]);
        let options = ["3 tap", "UNUSED", "1 tap"].map(Halo2ShadowTaps::from_option);
        assert_eq!(options, [Halo2ShadowTaps::Three, Halo2ShadowTaps::Unused, Halo2ShadowTaps::One]);
        assert_eq!(options.map(|taps| near(taps, 5.9)), [true, true, false]);
        assert_eq!(options.map(|taps| near(taps, 6.1)), [false; 3]);
        assert_eq!(options.map(|taps| taps.spread(true)), [0.325, 0.0, 0.0]);
        assert_eq!(options.map(|taps| taps.spread(false)), [0.0; 3]);
        let small = BoundingSphere { center: [0.0; 3], radius: 0.1 };
        assert!(Halo2ShadowTaps::Three.is_near(&small, [0.19, 0.0, 0.0]) && !Halo2ShadowTaps::Three.is_near(&small, [0.21, 0.0, 0.0]));
    }

    #[test]
    fn blur_passes_have_distinct_tap_reaches() {
        let a = halo2_shadow_blur_kernel(0, 256);
        let b = halo2_shadow_blur_kernel(1, 256);
        assert!(near(a[2][0], 0.5 / 256.0, 1e-9));
        assert!(near(b[2][0], 0.75 / 256.0, 1e-9));
        assert_eq!(b[0][2..], [0.25, 0.5]);
    }
}
