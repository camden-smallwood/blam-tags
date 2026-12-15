//! Reach's object self shadow: who casts, and the orthographic camera and
//! hull `c_lightmap_shadows_view` renders and applies a shadow through.

use blam_tags::TagFile;

use crate::tag_files::tag_fields::has_flag;
use crate::tag_files::tag_fields::object_block;
use crate::math::real_math::cross;
use crate::math::real_math::dot;
use crate::math::real_math::unit_or_unchanged;

/// `model_postprocess`' biases for a model whose `shadow slope scale bias` is
/// 0 (X 0x831E9CF8, MCC reach_tag_test 0x140283E60): 0.002 and 1.414. The
/// slope is never 0 after it, so `render_third_person_shadows` (X
/// 0x82735130) always takes the model's pair over `c_rasterizer_states`'
/// own defaults (MCC .data 0x1420305C0/C4, 0.003).
pub const DEFAULT_DEPTH_BIAS: f32 = 0.002;
pub const DEFAULT_SLOPE_BIAS: f32 = 1.414;
/// `model_postprocess` turns a set slope from the field's degrees into the
/// radians the device's slope-scaled bias takes (81° → 1.414).
pub const DEGREES_TO_RADIANS: f32 = std::f32::consts::PI / 180.0;
/// MCC's high quality shadows: twice the resolution.
pub const HIGH_QUALITY: i32 = 2;
/// The shadow surface MCC's resolutions are a share of.
pub const SURFACE: f32 = 1600.0;

/// An object that casts its own shadow, and the biases its map is drawn with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachShadowCaster {
    /// Of a whole of window depth.
    pub depth_bias: f32,
    pub slope_bias: f32,
}

/// `render_object_has_lightmap_shadow`: not if the object says it casts
/// none; by default only bipeds and vehicles; `always` all but equipment,
/// projectiles and light fixtures. `blur` takes the occlusion spheres'
/// ambient path, which is not built.
pub fn reach_shadow_caster(object: &TagFile, model: &TagFile) -> Option<ReachShadowCaster> {
    let holder = object_block(object, "lightmap shadow mode")?;
    if has_flag(holder, "flags", "does not cast shadow") {
        return None;
    }
    let mode = holder
        .read_enum_option("lightmap shadow mode")
        .unwrap_or_default();
    let group = object.group().tag.to_be_bytes();
    casts(&mode, group).then_some(())?;
    // `render_third_person_shadows`: the model's own pair as
    // `model_postprocess` left it (a set slope in radians).
    let root = model.root();
    let slope = root.read_real("shadow slope scale bias").unwrap_or(0.0);
    Some(if slope != 0.0 {
        ReachShadowCaster {
            depth_bias: root.read_real("shadow depth compare bias").unwrap_or(0.0),
            slope_bias: slope * DEGREES_TO_RADIANS,
        }
    } else {
        ReachShadowCaster {
            depth_bias: DEFAULT_DEPTH_BIAS,
            slope_bias: DEFAULT_SLOPE_BIAS,
        }
    })
}

pub fn casts(mode: &str, group: [u8; 4]) -> bool {
    match mode {
        "default" => matches!(&group, b"bipd" | b"vehi"),
        "always" => !matches!(&group, b"eqip" | b"proj" | b"lifi"),
        _ => false,
    }
}

pub type Vector = [f32; 3];

/// `object_shadow_visible`'s camera over one object's bounding sphere.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachShadowCamera {
    /// From the light toward the object.
    pub direction: Vector,
    /// The hull's frame: its centre, then `left` and `up` across the light.
    pub center: Vector,
    pub left: Vector,
    pub up: Vector,
    /// Half the box's depth, and its half width.
    pub half_depth: f32,
    pub radius: f32,
    /// The map's side, in texels.
    pub pixels: i32,
    /// `compute_object_shadow_resolution`'s share of the surface, unclamped.
    pub share: f32,
    /// `View_Projection` for the map, rowed for HLSL, in OpenGL's clip depth.
    pub view_projection: [f32; 16],
}

/// Which `shadow_apply` filters the map (MCC's remap of `dword_1418553E8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReachShadowFilter {
    /// 76, one fetch.
    Point,
    /// 77, 3x3 points weighted to a bilinear 2x2.
    Bilinear,
    /// 78, 4x4 points weighted to a bilinear 3x3.
    Fancy,
}

impl ReachShadowCamera {
    /// `direction` from the light toward the object; `diameter` the object's
    /// size on screen, in pixels.
    pub fn new(direction: Vector, center: Vector, radius: f32, diameter: f32) -> Self {
        let d = unit_or_unchanged(direction);
        let radius = radius.max(2e-4);
        let along = d[0].abs().max(d[1].abs());
        let plane: Vector = std::array::from_fn(|axis| center[axis] - radius * d[axis]);
        let depth = 3.0 * radius + along;
        let side = if d[1].abs() >= 0.9 {
            [-1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let up = unit_or_unchanged(cross(d, side));
        let left = cross(up, d);
        let a = unit_or_unchanged(cross(d, up));
        let b = unit_or_unchanged(cross(a, d));
        // `compute_shadow_resolution_pixels`, doubled by MCC's high quality.
        let pixels = (diameter as i32).clamp(16, 512) * HIGH_QUALITY;
        // x and y across the map, depth along it into [-1, 1]; the half texel
        // offset `render_camera_build_orthogonal_projection` keeps.
        let texel = 1.0 / pixels as f32;
        let rows = [
            (
                a.map(|value| value / radius),
                -dot(plane, a) / radius - texel,
            ),
            (
                b.map(|value| value / radius),
                -dot(plane, b) / radius + texel,
            ),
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
        let half_depth = depth / 2.0;
        let hull_center = std::array::from_fn(|axis| plane[axis] + half_depth * d[axis]);
        let share = HIGH_QUALITY as f32 * diameter / SURFACE;
        Self {
            direction: d,
            center: hull_center,
            left,
            up,
            half_depth,
            radius,
            pixels,
            share,
            view_projection,
        }
    }

    /// `render_shadow_apply`'s choice by how much of MCC's surface the
    /// object would take.
    pub fn filter(&self) -> ReachShadowFilter {
        if self.share <= 0.18 {
            ReachShadowFilter::Point
        } else if self.share < 1.0 {
            ReachShadowFilter::Bilinear
        } else {
            ReachShadowFilter::Fancy
        }
    }
}

/// The apply's hull (M .rdata 0x141855050): an octagonal prism along the
/// light, its near end bevelled; x along the light, y left, z up.
pub const HULL_VERTICES: [Vector; 16] = [
    [1.0, 1.0, 0.4142],
    [1.0, 0.4142, 1.0],
    [1.0, 0.4142, -1.0],
    [1.0, 1.0, -0.4142],
    [1.0, -0.4142, 1.0],
    [1.0, -0.4142, -1.0],
    [1.0, -1.0, 0.4142],
    [1.0, -1.0, -0.4142],
    [-0.6667, 1.0, 0.4142],
    [-0.6667, 1.0, -0.4142],
    [-1.0, 0.4142, -1.0],
    [-1.0, 0.4142, 1.0],
    [-1.0, -0.4142, -1.0],
    [-1.0, -0.4142, 1.0],
    [-0.6667, -1.0, -0.4142],
    [-0.6667, -1.0, 0.4142],
];
pub const HULL_QUADS: [[usize; 4]; 14] = [
    [0, 1, 2, 3],
    [1, 4, 5, 2],
    [4, 6, 7, 5],
    [8, 9, 10, 11],
    [11, 10, 12, 13],
    [13, 12, 14, 15],
    [0, 3, 9, 8],
    [6, 15, 14, 7],
    [1, 11, 13, 4],
    [2, 5, 12, 10],
    [1, 0, 8, 11],
    [5, 7, 14, 12],
    [3, 2, 10, 9],
    [4, 13, 15, 6],
];

/// The hull's faces as planes facing out, `(normal, distance)`: a point is
/// inside where it lies behind all of them. The stencil the game marks the
/// hull's pixels with keeps exactly the scene inside it.
pub fn hull_planes() -> [[f32; 4]; 14] {
    let count = HULL_VERTICES.len() as f32;
    let middle: Vector = std::array::from_fn(|axis| {
        HULL_VERTICES.iter().map(|vertex| vertex[axis]).sum::<f32>() / count
    });
    HULL_QUADS.map(|[first, second, third, _]| {
        let [p, q, r] = [first, second, third].map(|index| HULL_VERTICES[index]);
        let edge = |to: Vector| std::array::from_fn(|axis| to[axis] - p[axis]);
        let mut normal = unit_or_unchanged(cross(edge(q), edge(r)));
        let toward_middle: Vector = std::array::from_fn(|axis| middle[axis] - p[axis]);
        if dot(normal, toward_middle) > 0.0 {
            normal = normal.map(|value| -value);
        }
        [normal[0], normal[1], normal[2], dot(normal, p)]
    })
}

