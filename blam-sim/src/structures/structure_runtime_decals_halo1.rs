//! Halo CE placed decals: the runtime decal list the game rebuilds at every
//! structure BSP load, and the geometry `decal_new` builds for each one.
//! Package CE-E (no Ares counterpart: Halo CE's
//! `structure_bsp_definitions.c`, `decals.c`, `decal_definitions.c`).
//!
//! # The list
//!
//! The sbsp postprocess (MCC `0x8906F0`, 3-ce §F.1.3) throws the loose
//! `runtime decals` away and rebuilds them from the merged scenario's
//! `decals`: each with a palette tag gets the direction of its yaw and pitch
//! bytes, the point 0.1 wu back along it (float32, as the game computes it:
//! its bits seed the decal), and is kept when that point is in a leaf of
//! this BSP, sorted by that leaf's cluster.
//!
//! # The geometry
//!
//! `decal_new` (MCC `0x5209D0`) and `decal_new_from_collision` (MCC
//! `0x520BC0`), transcribed in 3-ce §E: the generator seeded from the
//! position's bits; a ray one unit long at front-facing structure; a basis
//! (random rotation, or aligned with the direction for `no random rotation`);
//! sequence, radius and extent; a projection that drops the dominant axis of
//! its normal; a flood over collision surfaces clipping the quad in 2D
//! (`decal_clip_to_surface` MCC `0x51F9C0`); for scratch, splatter and burn
//! decals a wrap pass folding the quad over the edges of the surfaces the
//! flood passed; vertices lifted off their surfaces, uv quantised to 8 bits,
//! fans. The intensity and colour draws follow.
//!
//! Not done: the media test of the ray (a nearer water or fog plane hit
//! refuses the decal), the 1,024-vertex budget's interaction with the
//! game's queue order beyond what is transcribed, and the per-cluster list
//! order (the game's `qsort` is not stable; this sort is).

use std::collections::HashMap;
use std::f32::consts::TAU;

use blam_tags::TagFile;
use blam_tags::bitmap::BitmapDefinition;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags_definitions::runtime::fold;

use crate::geometry::geometry_sampling::read_tag;
use crate::physics::bsp2d::{PROJECTION_AXES, projection_axis};
use crate::physics::collision_bsp::{CollisionBspModel, CollisionTestFlags};
use crate::physics::collisions::BspCollision;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::{BackendTags, TagRef};

/// `π/127` (MCC `0xA9A478`).
const YAW_STEP: f32 = 0.024_736_95;
/// `(π/2)/127` (MCC `0xB2F530`).
const PITCH_STEP: f32 = 0.012_368_475;
/// The pull-back along the direction (MCC `0xA2BC9C`).
const PULL_BACK: f32 = 0.1;
/// The surface offset (MCC `0xC55190`).
const SURFACE_OFFSET: f32 = 0.003_906_25;
/// Most vertices of one decal.
const MAXIMUM_DECAL_VERTICES: usize = 1024;
/// Most queued and deviant surfaces.
const MAXIMUM_QUEUE: usize = 1024;
/// Most vertices of a clipped polygon.
const MAXIMUM_POLYGON: usize = 12;
/// Degrees to radians as the game multiplies them.
const DEGREES: f32 = 0.017_453_292;

/// One runtime decal as the sbsp postprocess rebuilds it.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1RuntimeDecal {
    /// The decal's index in [`crate::scenario::scenario::ScenarioModel::decals`].
    pub scenario_decal: u32,
    pub definition: TagRef,
    /// The pulled-back point: the ray's start and the seed.
    pub position: [f32; 3],
    pub yaw: i8,
    pub pitch: i8,
    /// Unit, from the yaw and pitch bytes.
    pub direction: [f32; 3],
    pub bsp: BspIndex,
    /// The cluster of the pulled-back point's leaf.
    pub cluster: u16,
}

/// `vector3d_from_euler_angles2d` of a decal's yaw and pitch bytes (MCC
/// `0x7BCB00`), in the float32 sequence the postprocess uses: angles as
/// float32, each cosine and sine taken in double and rounded back.
pub fn halo1_decal_direction(yaw: i8, pitch: i8) -> [f32; 3] {
    let yaw_f = f32::from(yaw) * YAW_STEP;
    let pitch_f = f32::from(pitch) * PITCH_STEP;
    let cp = f64::from(pitch_f).cos() as f32;
    let cy = f64::from(yaw_f).cos() as f32;
    let sy = f64::from(yaw_f).sin() as f32;
    let sp = f64::from(pitch_f).sin() as f32;
    [cy * cp, sy * cp, sp]
}

/// The runtime decal point: `position − 0.1 × direction`, per component in
/// float32.
pub fn halo1_runtime_decal_point(position: [f32; 3], direction: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|k| position[k] - direction[k] * PULL_BACK)
}

/// BSP `bsp`'s runtime decals (3-ce §F.1.3), sorted by cluster.
pub fn structure_bsp_build_runtime_decals_halo1(level: &Level, bsp: BspIndex) -> Vec<Halo1RuntimeDecal> {
    let Some(collision) = level.collision.bsp(bsp) else { return Vec::new() };
    let mut out: Vec<Halo1RuntimeDecal> = Vec::new();
    for (i, d) in level.scenario.decals.iter().enumerate() {
        let (Some(definition), Some((yaw, pitch))) = (d.definition.clone(), d.yaw_pitch) else { continue };
        let direction = halo1_decal_direction(yaw, pitch);
        let position = halo1_runtime_decal_point([d.position.x, d.position.y, d.position.z], direction);
        let at = RealPoint3d { x: position[0], y: position[1], z: position[2] };
        let Some(cluster) = collision.structure.bsp3d_test_point(at).and_then(|leaf| collision.cluster_of_leaf(leaf)) else { continue };
        out.push(Halo1RuntimeDecal { scenario_decal: i as u32, definition, position, yaw, pitch, direction, bsp, cluster });
    }
    out.sort_by_key(|d| d.cluster);
    out
}

// ---------------------------------------------------------------- definitions

/// One sprite of a decal's map: its rect, registration offset and image.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DecalSprite {
    pub bitmap_index: i16,
    pub left: f32,
    pub right: f32,
    pub top: f32,
    pub bottom: f32,
    pub registration: [f32; 2],
}

/// A `decal` tag after `decal_definition_postprocess` (MCC `0x51F6E0`,
/// 3-ce §E.3), with what the geometry reads from its map.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo1DecalDefinition {
    pub tag: TagRef,
    pub geometry_inherited_by_next: bool,
    pub interpolate_in_hsv: bool,
    pub more_colors: bool,
    pub no_random_rotation: bool,
    /// Set by the postprocess exactly when `layer` is water.
    pub water_effect: bool,
    pub snap_to_axis: bool,
    pub preserve_aspect: bool,
    /// 0 scratch, 1 splatter, 2 burn, 3 painted sign.
    pub kind: u8,
    /// 0 primary, 1 secondary, 2 light, 3 alpha-tested, 4 water.
    pub layer: u8,
    pub next: Option<TagRef>,
    pub radius: (f32, f32),
    pub intensity: (f32, f32),
    pub color_lower: [f32; 3],
    pub color_upper: [f32; 3],
    pub lifetime: (f32, f32),
    pub decay_time: (f32, f32),
    /// `framebuffer blend function`: 0 alpha blend, 1 multiply, 2 double
    /// multiply, 3 add, 4 subtract, 5 component min, 6 component max, 7
    /// alpha-multiply add.
    pub blend_function: u8,
    pub map: Option<TagRef>,
    /// The map's `type` is `sprites`.
    pub map_is_sprites: bool,
    /// Per sequence of the map, its sprites.
    pub sequences: Vec<Vec<DecalSprite>>,
    /// Per image of the map, `(width, height)`.
    pub bitmap_sizes: Vec<(u16, u16)>,
    /// Recomputed at load from the map's sprites (16 without a map).
    pub maximum_sprite_extent: f32,
}

fn option_index(name: Option<String>, options: &[&str]) -> u8 {
    name.map(|n| fold(&n)).and_then(|n| options.iter().position(|o| fold(o) == n)).unwrap_or(0) as u8
}

/// A `decal` tag postprocessed, with its map read through `p`.
pub fn halo1_decal_definition_read(p: &BackendTags, tag: TagRef, file: &TagFile, warnings: &mut Vec<String>) -> Halo1DecalDefinition {
    let root = file.root();
    let flags: Vec<String> = root.read_flag_names("flags").unwrap_or_default().iter().map(|(_, n)| fold(n)).collect();
    let has = |name: &str| flags.contains(&fold(name));
    let bounds = |name: &str| {
        let b = root.read_real_bounds(name);
        (b.lower, b.upper)
    };
    let fraction = |name: &str| {
        let b = root.read_fraction_bounds(name);
        (b.lower, b.upper)
    };
    let rgb = |name: &str| {
        let c = root.read_rgb(name);
        [c.red, c.green, c.blue]
    };
    let layer = option_index(root.read_enum_name("layer"), &["primary", "secondary", "light", "alpha-tested", "water"]);
    let mut d = Halo1DecalDefinition {
        geometry_inherited_by_next: has("geometry inherited by next decal in chain"),
        interpolate_in_hsv: has("interpolate color in hsv"),
        more_colors: has("...more colors"),
        no_random_rotation: has("no random rotation"),
        water_effect: layer == 4,
        snap_to_axis: has("SAPIEN- snap to axis"),
        preserve_aspect: has("preserve aspect"),
        kind: option_index(root.read_enum_name("type"), &["scratch", "splatter", "burn", "painted sign"]),
        layer,
        next: tag_ref_field(&root, "next decal in chain"),
        radius: bounds("radius"),
        intensity: fraction("intensity"),
        color_lower: rgb("color lower bounds"),
        color_upper: rgb("color upper bounds"),
        lifetime: bounds("lifetime"),
        decay_time: bounds("decay time"),
        blend_function: option_index(
            root.read_enum_name("framebuffer blend function"),
            &["alpha blend", "multiply", "double multiply", "add", "subtract", "component min", "component max", "alpha-multiply add"],
        ),
        map: tag_ref_field(&root, "map"),
        maximum_sprite_extent: 16.0,
        tag,
        ..Halo1DecalDefinition::default()
    };
    // The postprocess (load mode).
    if d.intensity == (0.0, 0.0) {
        d.intensity = (1.0, 1.0);
    }
    if d.lifetime.0 == 0.0 && d.lifetime.1 > 0.0 {
        d.lifetime.0 = 0.03125;
    }
    d.lifetime.1 = d.lifetime.1.max(d.lifetime.0);
    if d.radius.0 == 0.0 {
        d.radius.0 = 0.125;
    }
    d.radius.1 = d.radius.1.max(d.radius.0);
    if d.color_lower == [0.0; 3] && d.color_upper == [0.0; 3] {
        d.color_lower = [1.0; 3];
        d.color_upper = [1.0; 3];
    }
    if let Some(map) = d.map.clone()
        && let Some(bitmap) = read_tag(p, &map, warnings)
    {
        let def = BitmapDefinition::from_tag(&bitmap);
        d.map_is_sprites = bitmap.root().read_enum_name("type").is_some_and(|t| fold(&t) == fold("sprites"));
        d.bitmap_sizes = def.images.iter().map(|i| (i.width, i.height)).collect();
        d.sequences = def
            .sequences
            .iter()
            .map(|s| {
                s.sprites
                    .iter()
                    .map(|sp| DecalSprite { bitmap_index: sp.bitmap_index, left: sp.left, right: sp.right, top: sp.top, bottom: sp.bottom, registration: sp.registration_point })
                    .collect()
            })
            .collect();
        d.maximum_sprite_extent = maximum_sprite_extent(&d.sequences, &d.bitmap_sizes);
    }
    d
}

/// The run-time `maximum sprite extent`: the largest of `reg.x × W`, `reg.y ×
/// H`, `(width − reg.x) × W`, `(height − reg.y) × H` over every sprite.
pub fn maximum_sprite_extent(sequences: &[Vec<DecalSprite>], sizes: &[(u16, u16)]) -> f32 {
    let mut m = 0.0f32;
    for sp in sequences.iter().flatten() {
        let (w, h) = usize::try_from(sp.bitmap_index).ok().and_then(|i| sizes.get(i)).map_or((0.0, 0.0), |&(w, h)| (f32::from(w), f32::from(h)));
        m = m.max(sp.registration[0] * w).max(sp.registration[1] * h).max(((sp.right - sp.left) - sp.registration[0]) * w).max(((sp.bottom - sp.top) - sp.registration[1]) * h);
    }
    m
}

/// Every decal definition the level's scenario decals (and their chains)
/// name, read once each.
#[derive(Debug, Clone, Default)]
pub struct Halo1DecalInputs {
    pub definitions: HashMap<String, Halo1DecalDefinition>,
    pub warnings: Vec<String>,
}

impl Halo1DecalInputs {
    pub fn definition(&self, r: &TagRef) -> Option<&Halo1DecalDefinition> {
        self.definitions.get(&r.path.to_ascii_lowercase())
    }
}

/// [`Halo1DecalInputs`] for `level`.
pub fn halo1_decal_inputs_load(p: &BackendTags, level: &Level) -> Halo1DecalInputs {
    let mut out = Halo1DecalInputs::default();
    halo1_decal_inputs_add(p, &mut out, level.scenario.decals.iter().filter_map(|d| d.definition.clone()));
    out
}

/// The definitions `refs` name, and the chains they lead, read into
/// `inputs` (an effect's decal parts).
pub fn halo1_decal_inputs_add(p: &BackendTags, inputs: &mut Halo1DecalInputs, refs: impl IntoIterator<Item = TagRef>) {
    let mut todo: Vec<TagRef> = refs.into_iter().collect();
    while let Some(r) = todo.pop() {
        let key = r.path.to_ascii_lowercase();
        if inputs.definitions.contains_key(&key) {
            continue;
        }
        let Some(file) = read_tag(p, &r, &mut inputs.warnings) else { continue };
        let d = halo1_decal_definition_read(p, r, &file, &mut inputs.warnings);
        if let Some(next) = &d.next {
            todo.push(next.clone());
        }
        inputs.definitions.insert(key, d);
    }
}

// ---------------------------------------------------------------- generator

/// The local generator a permanent decal is seeded into: `seed × 1664525 +
/// 1013904223`, the high 16 bits drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecalRandom(pub u32);

impl DecalRandom {
    /// `bits(x) ^ bits(y) ^ bits(z) ^ 0xDEADC0DE` (3-ce §E.2).
    pub fn seeded(position: [f32; 3]) -> DecalRandom {
        DecalRandom(position[0].to_bits() ^ position[1].to_bits() ^ position[2].to_bits() ^ 0xDEAD_C0DE)
    }

    pub fn step(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 >> 16
    }

    /// `real_seed_random_range(lo, hi)`.
    pub fn real(&mut self, lo: f32, hi: f32) -> f32 {
        (self.step() as f32 * 1.525_902_2e-5) * (hi - lo) + lo
    }

    /// `seed_random_range(0, count)`: `(h × count) >> 16`.
    pub fn range(&mut self, count: i16) -> i32 {
        (self.step().wrapping_mul(count as i32 as u32) >> 16) as i32
    }
}

// ---------------------------------------------------------------- vectors

type V3 = [f32; 3];

fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: V3, k: f32) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}

/// `normalize3d`: `(v, length)`, `v` unchanged below 0.0001.
fn normalize(v: V3) -> (V3, f32) {
    let len = dot(v, v).sqrt();
    if len < 0.0001 { (v, len) } else { (scale(v, 1.0 / len), len) }
}

/// `perpendicular3d` (MCC `0x7B7C80`).
pub fn perpendicular3d(v: V3) -> V3 {
    let (ax, ay, az) = (v[0].abs(), v[1].abs(), v[2].abs());
    if ay < ax || az < ax {
        if az < ay { [v[1], -v[0], 0.0] } else { [-v[2], 0.0, v[0]] }
    } else {
        [0.0, v[2], -v[1]]
    }
}

/// `angle_between_normals3d`: 0 when bitwise equal, else the arc cosine of
/// the clamped dot.
fn angle_between_normals(a: V3, b: V3) -> f32 {
    if a.map(f32::to_bits) == b.map(f32::to_bits) {
        return 0.0;
    }
    f64::from(dot(a, b).clamp(-1.0, 1.0)).acos() as f32
}

fn axis_vector(k: usize, sign: f32) -> V3 {
    let mut v = [0.0; 3];
    v[k] = sign;
    v
}

/// The projection's 2D frame: the dominant axis of its normal dropped.
fn project(p: V3, axis: usize, sign: bool) -> [f32; 2] {
    let (i, j) = PROJECTION_AXES[axis][usize::from(sign)];
    [p[i], p[j]]
}

/// A decal's basis: `forward`, `left`, `up`, at `position`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecalBasis {
    pub forward: V3,
    pub left: V3,
    pub up: V3,
    pub position: V3,
}

/// `decal_projection_create` (MCC `0x522E70`, 3-ce §E.4.4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecalProjection {
    pub basis: DecalBasis,
    pub plane_d: f32,
    pub axis: usize,
    pub sign: bool,
    pub points: [[f32; 2]; 4],
    pub u_axis: [f32; 2],
    pub v_axis: [f32; 2],
    pub texture_scale: f32,
}

impl DecalProjection {
    /// The projection of `basis` over `extent = (x0, x1, y0, y1)`.
    pub fn new(basis: DecalBasis, extent: [f32; 4]) -> DecalProjection {
        let up = basis.up;
        let axis = projection_axis(up);
        let sign = up[axis] > 0.0;
        let [x0, x1, y0, y1] = extent;
        let corner = |ex: f32, ey: f32| add(add(basis.position, scale(basis.forward, ex)), scale(basis.left, ey));
        let points = [corner(x0, y0), corner(x1, y0), corner(x1, y1), corner(x0, y1)].map(|c| project(c, axis, sign));
        let u_axis = [points[1][0] - points[0][0], points[1][1] - points[0][1]];
        let v_axis = [points[3][0] - points[0][0], points[3][1] - points[0][1]];
        DecalProjection {
            basis,
            plane_d: dot(up, basis.position),
            axis,
            sign,
            points,
            u_axis,
            v_axis,
            texture_scale: 1.0 / (v_axis[1] * u_axis[0] - u_axis[1] * v_axis[0]),
        }
    }
}

/// `decal_wrap_parameters[type]` (MCC `0xA4D700`): `(minimum wrap angle,
/// minimum skip angle, radius exclusion multiplier, wrap)`, angles in
/// degrees.
pub fn decal_wrap_parameters(kind: u8) -> (f32, f32, f32, bool) {
    if kind == 3 { (10.0, 10.0, 1.5, false) } else { (40.0, 110.0, 1.5, true) }
}

/// `fast_vector_intersects_sphere` (MCC `0x7B6A10`): whether the segment from
/// `a` along `v` comes within `r` of `c`.
pub fn fast_vector_intersects_sphere(a: V3, v: V3, c: V3, r: f32) -> bool {
    let d = sub(a, c);
    let b = dot(v, d);
    let cc = dot(d, d) - r * r;
    let aa = dot(v, v);
    if cc < 0.0 {
        return true;
    }
    if b >= 0.0 || b * b - aa * cc < 0.0 {
        return false;
    }
    -aa - b < 0.0 || b * b - aa * cc >= (aa + b) * (aa + b)
}

/// `convex_polygon2d_clip_to_plane` (MCC `0x7AE9D0`, epsilon 0): keeps the
/// side where `n·p − d >= 0`. `(polygon, edge flags, clipped)`; `None` when
/// the result would pass 12 vertices.
fn clip_polygon(poly: &[[f32; 2]], flags: u32, n: [f32; 2], d: f32) -> Option<(Vec<[f32; 2]>, u32, bool)> {
    let side = |p: [f32; 2]| n[0] * p[0] + n[1] * p[1] - d;
    let mut out: Vec<[f32; 2]> = Vec::with_capacity(MAXIMUM_POLYGON);
    let mut out_flags = 0u32;
    let (mut clipped, mut any_in, mut any_out) = (false, false, false);
    let mut prev = *poly.last()?;
    let mut prev_in = side(prev) >= 0.0;
    for (i, &cur) in poly.iter().enumerate() {
        let dcur = side(cur);
        let cur_in = dcur >= 0.0;
        if dcur > 0.0 {
            any_in = true;
        } else if dcur < 0.0 {
            any_out = true;
        }
        if cur_in != prev_in {
            if out.len() == MAXIMUM_POLYGON {
                return None;
            }
            clipped = true;
            let dd = [prev[0] - cur[0], prev[1] - cur[1]];
            let den = n[1] * dd[1] + n[0] * dd[0];
            let t = if den == 0.0 { 0.0 } else { (-(dcur / den)).clamp(0.0, 1.0) };
            out_flags |= 1 << out.len();
            out.push([cur[0] + dd[0] * t, cur[1] + dd[1] * t]);
        }
        if cur_in {
            if out.len() == MAXIMUM_POLYGON {
                return None;
            }
            if flags & (1 << i) != 0 {
                out_flags |= 1 << out.len();
            }
            out.push(cur);
        }
        prev = cur;
        prev_in = cur_in;
    }
    if !any_in {
        Some((Vec::new(), 0, clipped))
    } else if !any_out {
        Some((poly.to_vec(), flags, clipped))
    } else if out.len() >= 3 {
        Some((out, out_flags, clipped))
    } else {
        Some((Vec::new(), 0, clipped))
    }
}

/// One edge of a surface's ring: the directed segment `b → a` and the
/// surface across it.
#[derive(Debug, Clone, Copy)]
struct RingEdge {
    a: V3,
    b: V3,
    neighbour: i32,
}

fn ring(bsp: &CollisionBspModel, s: usize) -> Vec<RingEdge> {
    let mut out = Vec::new();
    let Some(surface) = bsp.surfaces.get(s) else { return out };
    let first = surface.first_edge;
    let mut e = first;
    let v = |i: u32| bsp.vertices.get(i as usize).map(|p| [p.x, p.y, p.z]);
    for _ in 0..256 {
        let Some(edge) = bsp.edges.get(e as usize) else { return Vec::new() };
        let right = edge.right_surface == s as i32;
        let (Some(a), Some(b)) = (v(if right { edge.start_vertex } else { edge.end_vertex }), v(if right { edge.end_vertex } else { edge.start_vertex })) else {
            return Vec::new();
        };
        out.push(RingEdge { a, b, neighbour: if right { edge.left_surface } else { edge.right_surface } });
        e = if right { edge.reverse_edge } else { edge.forward_edge };
        if e == first {
            return out;
        }
    }
    Vec::new()
}

/// Surface `s`'s plane, facing its front (negated when the designator says
/// it faces the plane's back).
fn surface_plane(bsp: &CollisionBspModel, s: usize) -> Option<(V3, f32)> {
    let surface = bsp.surfaces.get(s)?;
    let p = bsp.planes.get(surface.plane_index() as usize)?;
    let k = if surface.faces_back() { -1.0 } else { 1.0 };
    Some(([p.i * k, p.j * k, p.k * k], p.d * k))
}

/// One vertex of a decal: its world position and its uv in `[0, 1]`
/// (quantised to 8 bits as the game packs it, never reaching 1).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo1DecalVertex {
    pub position: [f32; 3],
    pub texcoord: [f32; 2],
}

/// The geometry a decal is clipping into.
#[derive(Debug, Default)]
struct Geometry {
    /// Per polygon, its first vertex, count, and the front-facing plane
    /// `(n, d)` of the collision surface it lies on.
    polygons: Vec<(usize, usize, V3, f32)>,
    /// Position and `(u, v)` before the uv rect.
    vertices: Vec<(V3, [f32; 2])>,
}

/// The flood's state across the surfaces of one decal.
struct Flood<'a> {
    bsp: &'a CollisionBspModel,
    center: V3,
    exclusion: f32,
    wrap_angle: f32,
    skip_angle: f32,
    queue: Vec<usize>,
    deviant: Vec<usize>,
    geometry: Geometry,
}

impl Flood<'_> {
    fn enqueue(&mut self, e: &RingEdge) {
        if self.queue.len() < MAXIMUM_QUEUE
            && fast_vector_intersects_sphere(e.a, sub(e.b, e.a), self.center, self.exclusion)
            && let Ok(n) = usize::try_from(e.neighbour)
            && !self.queue.contains(&n)
        {
            self.queue.push(n);
        }
    }

    /// `decal_clip_to_surface` (MCC `0x51F9C0`, 3-ce §E.4.5).
    fn clip_to_surface(&mut self, proj: &DecalProjection, s: usize, update_queue: bool) {
        let Some((n_s, d_s)) = surface_plane(self.bsp, s) else { return };
        let edges = ring(self.bsp, s);
        if update_queue && angle_between_normals(n_s, proj.basis.up) > self.wrap_angle {
            for e in &edges {
                self.enqueue(e);
            }
            if angle_between_normals(n_s, proj.basis.up) <= self.skip_angle && self.deviant.len() < MAXIMUM_QUEUE {
                self.deviant.push(s);
            }
            return;
        }
        let mut poly: Vec<[f32; 2]> = proj.points.to_vec();
        let mut flags = 0u32;
        let Some(first) = edges.first() else { return };
        let mut p1 = project(first.b, proj.axis, proj.sign);
        for e in &edges {
            let p0 = project(e.a, proj.axis, proj.sign);
            let n = [p1[1] - p0[1], p0[0] - p1[0]];
            let len = (n[0] * n[0] + n[1] * n[1]).sqrt();
            if len.abs() < 0.0001 {
                poly.clear();
            } else {
                let n = [n[0] / len, n[1] / len];
                let dist = n[0] * p0[0] + n[1] * p0[1];
                match clip_polygon(&poly, flags, n, dist) {
                    Some((next, next_flags, clipped)) => {
                        poly = next;
                        flags = next_flags;
                        if update_queue && clipped {
                            self.enqueue(e);
                        }
                    }
                    None => return,
                }
            }
            p1 = p0;
            if poly.is_empty() {
                break;
            }
        }
        let surface_flags = self.bsp.surfaces.get(s).map_or(0, |x| x.flags);
        if poly.len() < 3 || poly.len() > MAXIMUM_DECAL_VERTICES - self.geometry.vertices.len() || surface_flags & 0x0B != 0 {
            return;
        }
        let (i, j) = PROJECTION_AXES[proj.axis][usize::from(proj.sign)];
        let first_vertex = self.geometry.vertices.len();
        for (k, p) in poly.iter().enumerate() {
            let dx = p[0] - proj.points[0][0];
            let dy = p[1] - proj.points[0][1];
            let u = (dx * proj.v_axis[1] - dy * proj.v_axis[0]) * proj.texture_scale;
            let v = -((proj.u_axis[1] * dx - proj.u_axis[0] * dy) * proj.texture_scale);
            let mut pos = [0.0; 3];
            pos[i] = p[0];
            pos[j] = p[1];
            pos[proj.axis] = if n_s[proj.axis].abs() >= 0.0001 { ((d_s - n_s[i] * p[0]) - n_s[j] * p[1]) / n_s[proj.axis] } else { 0.0 };
            if flags & (1 << k) == 0 {
                pos = add(pos, scale(n_s, SURFACE_OFFSET));
            }
            self.geometry.vertices.push((pos, [u, v]));
        }
        self.geometry.polygons.push((first_vertex, poly.len(), n_s, d_s));
    }
}

/// `matrix4x3_rotation_from_axis_and_angle` (MCC `0x7B2770`) applied to `v`.
fn rotate(axis: V3, s: f32, c: f32, v: V3) -> V3 {
    let [x, y, z] = axis;
    let forward = [(1.0 - x * x) * c + x * x, x * y * (1.0 - c) + z * s, z * x * (1.0 - c) - y * s];
    let left = [x * y * (1.0 - c) - z * s, (1.0 - y * y) * c + y * y, z * y * (1.0 - c) + x * s];
    let up = [z * x * (1.0 - c) + y * s, z * y * (1.0 - c) - x * s, (1.0 - z * z) * c + z * z];
    add(add(scale(forward, v[0]), scale(left, v[1])), scale(up, v[2]))
}

/// The game's fan over one clipped polygon (E.4.7): `(b, b+k, b+k+1)` and
/// `(b, b+k+1, b+k+2 or b)` for `k = 1, 3, …`, indices local to the polygon.
/// The whole polygon is reversed when its right-handed (Newell) normal
/// opposes `normal`, so it faces counter-clockwise like the level's meshes
/// (the game's clockwise fan is D3D's front face under its CCW cull).
/// Also returns how many non-degenerate triangles are wound against the
/// polygon: 0 for any convex polygon.
pub fn halo1_decal_polygon_fan(corners: &[[f32; 3]], normal: [f32; 3]) -> (Vec<u32>, usize) {
    let count = corners.len();
    // Relative to the first corner: summed over world coordinates (hundreds
    // of units) the cross products of a polygon a few hundredths across
    // cancel in float32 and the sign is noise.
    let origin = corners.first().copied().unwrap_or_default();
    let mut newell = [0.0f32; 3];
    for (i, &p) in corners.iter().enumerate() {
        newell = add(newell, cross(sub(p, origin), sub(corners[(i + 1) % count], origin)));
    }
    let polygon = dot(newell, normal);
    let reverse = polygon < 0.0;
    let n = count as u32;
    let mut out = Vec::new();
    let mut against = 0;
    let mut k = 1;
    while k + 1 < n {
        let fan = [0, k, k + 1, 0, k + 1, if k + 2 < n { k + 2 } else { 0 }];
        for tri in fan.as_chunks::<3>().0 {
            let [p0, p1, p2] = [tri[0], tri[1], tri[2]].map(|i| corners[i as usize]);
            let facing = dot(cross(sub(p1, p0), sub(p2, p0)), normal);
            against += usize::from(facing != 0.0 && (facing < 0.0) != (polygon < 0.0));
            if reverse {
                out.extend_from_slice(&[tri[0], tri[2], tri[1]]);
            } else {
                out.extend_from_slice(tri);
            }
        }
        k += 2;
    }
    (out, against)
}

/// One placed decal's geometry and colour.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1DecalMesh {
    /// Index into the BSP's runtime decal list.
    pub runtime_decal: u32,
    pub scenario_decal: u32,
    pub definition: TagRef,
    pub bsp: BspIndex,
    /// The cluster of the hit point: the list the game files it under.
    pub cluster: u16,
    pub layer: u8,
    pub blend_function: u8,
    pub map: Option<TagRef>,
    pub sequence: usize,
    /// The image of the map the decal draws.
    pub bitmap_index: usize,
    /// `(a, r, g, b)` bytes: the vertex colour, alpha `~((255 × A + 127) >>
    /// 8)` from the intensity byte `A`.
    pub color: [u8; 4],
    pub vertices: Vec<Halo1DecalVertex>,
    /// Triangles facing counter-clockwise (right-handed normal along their
    /// surface's), as the level's meshes do.
    pub indices: Vec<u32>,
    /// Per triangle of [`Self::indices`], the front-facing plane `(n, d)` of
    /// the collision surface it lies on (before the mesh's uniform offset).
    pub triangle_planes: Vec<[f32; 4]>,
    /// Triangles wound against their polygon: a clipped polygon that is not
    /// convex, which a correct clip cannot produce.
    pub against_polygon: usize,
    /// Polygons the wrap pass added.
    pub wrapped_polygons: usize,
    pub radius: f32,
    /// The intensity byte `A` the colour's alpha came from (the draw folds a
    /// fading decal's fade byte into it: `rasterizer_decals_draw_unbatched`
    /// MCC `0x842CD0`, alpha `255 − ((A × fade + 127) >> 8)`).
    pub intensity: u8,
    /// `lifetime` and `decay time`, drawn after the geometry (E.4.8's
    /// calls 4 and 5; `decal_new_from_collision` keeps them at +28 and +32
    /// for `decals_update`, which a permanent scenario decal skips).
    pub lifetime: f32,
    pub decay: f32,
    /// The pages its vertices take in the decal vertex cache.
    pub pages: u32,
    /// Its entry in the [`Halo1DecalCache`] (an effect's decal), and whether
    /// `decal_insert` locked it.
    pub cache_id: Option<u64>,
    pub locked: bool,
}

/// The decal vertex cache and the `decals` array an effect's decal is made
/// in (`decal_new_from_collision` MCC tag_test `0x520BC0`): its vertices
/// take `pages` pages of the `decal vertex cache` (an LRU of 10240 pages of
/// 64 bytes, `0x843070`), which may evict the least recently drawn decal
/// that is neither locked nor permanent; then `decal_insert` (`0x5206E0`)
/// takes a datum of the `decals` array (0x2000, `0x5238D0`). Either failing
/// ends the decal before its later draws from the random.
pub trait Halo1DecalCache {
    /// Room for `pages` pages for a decal of cluster `cell` (`(bsp,
    /// cluster)`), or none.
    fn allocate(&mut self, pages: u32, cell: (BspIndex, u16)) -> Option<u64>;
    /// A datum for decal `id`; false (and `id`'s pages freed) when the
    /// array is full.
    fn insert(&mut self, id: u64) -> bool;
    /// `decal_insert`'s draw: whether `id` is locked.
    fn lock(&mut self, id: u64, locked: bool);
}

/// A cache that always has room (a decal made on its own, or a test's).
#[derive(Debug, Default, Clone, Copy)]
pub struct UnlimitedDecalCache;

impl Halo1DecalCache for UnlimitedDecalCache {
    fn allocate(&mut self, _pages: u32, _cell: (BspIndex, u16)) -> Option<u64> {
        Some(0)
    }

    fn insert(&mut self, _id: u64) -> bool {
        true
    }

    fn lock(&mut self, _id: u64, _locked: bool) {}
}

/// `decal_insert`'s chance of locking: `100 × h < 0x9FFF6` for the draw's
/// high 16 bits `h` (one in ten).
pub fn halo1_decal_locks(high: u32) -> bool {
    100 * high < 0x9FFF6
}

/// Pages of the decal vertex cache a decal's polygons take: per polygon of
/// `n` vertices, `(n − 1) / 2` (`decal_new_from_collision`'s count, each
/// page 64 bytes).
pub fn halo1_decal_pages(polygon_vertex_counts: impl IntoIterator<Item = usize>) -> u32 {
    polygon_vertex_counts.into_iter().map(|n| (n.saturating_sub(1) / 2) as u32).sum()
}

/// Why a runtime decal built nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Halo1DecalMiss {
    NoDefinition,
    WaterLayer,
    /// No front-facing structure within one unit.
    NoHit,
    /// The hit surface gave no polygon.
    NoPolygon,
}

/// The state that carries between the definitions of a chain.
#[derive(Debug, Clone, Copy)]
struct Inherited {
    basis: DecalBasis,
    sequence: i32,
    radius: f32,
}

/// `decal_new` + `decal_new_from_collision` for one runtime decal (module
/// doc; 3-ce §E.7). One mesh per definition of the chain that produced a
/// polygon.
pub fn halo1_decal_new(collision: &BspCollision, inputs: &Halo1DecalInputs, rd: &Halo1RuntimeDecal, index: u32) -> Result<Vec<Halo1DecalMesh>, Halo1DecalMiss> {
    let ids = DecalIds { runtime_decal: index, scenario_decal: rd.scenario_decal, bsp: rd.bsp, cluster: rd.cluster };
    let mut rng = DecalRandom::seeded(rd.position);
    decal_new_along(collision, inputs, &rd.definition, rd.position, rd.direction, 1.0, ids, &mut rng, None)
}

/// An effect's `decal` part (`sub_524E40` → `decal_new` MCC `0x5209D0` with
/// `a5` 0): the cast runs along `vector` (the part's velocity, whole) from
/// `start`, the radius is the definition's times `radius_modifier` (0
/// reads 1). `decal_new` with `a5` 0 leaves the local random where it is:
/// the decal draws from `seed` (the effects' stream, `dword_5544538`,
/// `get_global_local_random_seed_address`), which is left where the decal
/// leaves it; a cast that meets nothing draws nothing. Not modelled: the cast's media bit (`0x100061`: a water
/// surface met first makes no decal).
#[allow(clippy::too_many_arguments, reason = "the game's call takes these")]
pub fn halo1_decal_new_from_effect(
    collision: &BspCollision,
    inputs: &Halo1DecalInputs,
    definition: &TagRef,
    start: [f32; 3],
    vector: [f32; 3],
    radius_modifier: f32,
    seed: &mut u32,
    cache: &mut dyn Halo1DecalCache,
) -> Result<Vec<Halo1DecalMesh>, Halo1DecalMiss> {
    let at = RealPoint3d { x: start[0], y: start[1], z: start[2] };
    let cluster = collision.structure.bsp3d_test_point(at).and_then(|leaf| collision.cluster_of_leaf(leaf)).unwrap_or(0);
    let ids = DecalIds { runtime_decal: u32::MAX, scenario_decal: u32::MAX, bsp: collision.index, cluster };
    let modifier = if radius_modifier == 0.0 { 1.0 } else { radius_modifier };
    let mut rng = DecalRandom(*seed);
    let made = decal_new_along(collision, inputs, definition, start, vector, modifier, ids, &mut rng, Some(cache));
    *seed = rng.0;
    made
}

/// What a decal's meshes are filed under.
#[derive(Debug, Clone, Copy)]
struct DecalIds {
    runtime_decal: u32,
    scenario_decal: u32,
    bsp: BspIndex,
    cluster: u16,
}

/// `decal_new` + `decal_new_from_collision` from `start` along `dir`.
#[allow(clippy::too_many_arguments, reason = "the game's call takes these")]
fn decal_new_along(
    collision: &BspCollision,
    inputs: &Halo1DecalInputs,
    first: &TagRef,
    start: [f32; 3],
    dir: [f32; 3],
    radius_modifier: f32,
    ids: DecalIds,
    rng: &mut DecalRandom,
    mut cache: Option<&mut dyn Halo1DecalCache>,
) -> Result<Vec<Halo1DecalMesh>, Halo1DecalMiss> {
    let first = inputs.definition(first).ok_or(Halo1DecalMiss::NoDefinition)?;
    if first.water_effect {
        return Err(Halo1DecalMiss::WaterLayer);
    }
    let bsp = &collision.structure;
    let position = start;
    let start = RealPoint3d { x: start[0], y: start[1], z: start[2] };
    let hit = bsp.test_vector(start, RealVector3d { i: dir[0], j: dir[1], k: dir[2] }, 1.0, CollisionTestFlags::front_facing()).ok_or(Halo1DecalMiss::NoHit)?;
    let normal = bsp.hit_normal(&hit);
    let n = [normal.i, normal.j, normal.k];
    let mut origin = [hit.point.x, hit.point.y, hit.point.z];
    // The leaf fix-up (flag 0x100000).
    let leaf_at = |p: V3| bsp.bsp3d_test_point(RealPoint3d { x: p[0], y: p[1], z: p[2] });
    let mut leaf = leaf_at(origin);
    if leaf != Some(hit.leaf) {
        origin = add(origin, scale(n, 0.000_244_140_62));
        leaf = leaf_at(origin);
        let along = dot(n, dir).abs();
        let step = if along == 0.0 { 0.03125 } else { 0.000_244_140_62 / along };
        for _ in 0..64 {
            if leaf.is_some() {
                break;
            }
            origin = sub(origin, scale(dir, step));
            leaf = leaf_at(origin);
        }
    }
    let cluster = leaf.and_then(|l| collision.cluster_of_leaf(l)).or_else(|| collision.cluster_of_leaf(hit.leaf)).unwrap_or(ids.cluster);

    let _ = position;
    let mut out = Vec::new();
    let mut inherited: Option<Inherited> = None;
    let mut definition = first;
    for _ in 0..16 {
        let (basis, sequence, radius) = match inherited {
            Some(i) => (i.basis, i.sequence, i.radius),
            None => {
                let basis = decal_basis(rng, definition, dir, n, origin);
                let count = definition.sequences.len() as i16;
                let mut sequence = rng.range(count);
                if sequence >= i32::from(count) {
                    sequence = i32::from(count) - 1;
                }
                let radius = rng.real(definition.radius.0, definition.radius.1) * radius_modifier;
                (basis, sequence, radius)
            }
        };
        let (uv_rect, extent, bitmap_index) = decal_extent(definition, sequence, radius);
        let (wrap_deg, skip_deg, exclusion, wraps) = decal_wrap_parameters(definition.kind);
        let p0 = DecalProjection::new(basis, extent);
        let mut flood = Flood {
            bsp,
            center: origin,
            exclusion: exclusion * radius,
            wrap_angle: wrap_deg * DEGREES,
            skip_angle: skip_deg * DEGREES,
            queue: vec![hit.surface as usize],
            deviant: Vec::new(),
            geometry: Geometry::default(),
        };
        let mut read = 0;
        while read < flood.queue.len() {
            let s = flood.queue[read];
            read += 1;
            flood.clip_to_surface(&p0, s, true);
        }
        let primary_polygons = flood.geometry.polygons.len();
        let (mut bbox_min, mut bbox_max) = (basis.up, basis.up);
        if wraps {
            let mut deviant = std::mem::take(&mut flood.deviant);
            while !deviant.is_empty() {
                let lead = deviant.remove(0);
                let Some((lead_n, _)) = surface_plane(bsp, lead) else { continue };
                let mut bunch = vec![lead];
                deviant.retain(|&x| {
                    let close = surface_plane(bsp, x).is_some_and(|(xn, _)| angle_between_normals(lead_n, xn) <= flood.wrap_angle);
                    if close {
                        bunch.push(x);
                    }
                    !close
                });
                let mut best: Option<(f32, f32, V3, V3, V3)> = None;
                for &b in &bunch {
                    let Some((bn, _)) = surface_plane(bsp, b) else { continue };
                    for e in ring(bsp, b) {
                        let da = (dot(e.a, p0.basis.up) - p0.plane_d).abs();
                        let db = (dot(e.b, p0.basis.up) - p0.plane_d).abs();
                        let (lo, hi) = (da.min(db), da.max(db));
                        if best.is_none_or(|(blo, bhi, ..)| blo >= lo && bhi >= hi) {
                            best = Some((lo, hi, bn, e.a, e.b));
                        }
                    }
                }
                let Some((_, _, sn, a, b)) = best else { continue };
                let (axis, len) = normalize(sub(b, a));
                let p1 = if len <= 0.0 {
                    p0
                } else {
                    let pn = p0.basis.up;
                    let sgn = if dot(cross(sn, pn), axis) < 0.0 { 1.0 } else { -1.0 };
                    let angle = sgn * angle_between_normals(sn, pn);
                    let (s, c) = (f64::from(angle).sin() as f32, f64::from(angle).cos() as f32);
                    let r = |v: V3| rotate(axis, s, c, v);
                    let folded = DecalBasis { forward: r(basis.forward), left: r(basis.left), up: r(basis.up), position: add(r(sub(origin, a)), a) };
                    bbox_min = [0, 1, 2].map(|k| bbox_min[k].min(folded.up[k]));
                    bbox_max = [0, 1, 2].map(|k| bbox_max[k].max(folded.up[k]));
                    DecalProjection::new(folded, extent)
                };
                for &b in &bunch {
                    flood.clip_to_surface(&p1, b, false);
                }
            }
        }
        let geometry = flood.geometry;
        if geometry.polygons.is_empty() {
            return if out.is_empty() { Err(Halo1DecalMiss::NoPolygon) } else { Ok(out) };
        }
        // E.4.7: the offset, uv packing and fans.
        let span_ok = (0..3).all(|k| bbox_max[k] - bbox_min[k] <= 0.5);
        let offset = if span_ok { scale(normalize(add(bbox_min, bbox_max)).0, SURFACE_OFFSET) } else { [0.0; 3] };
        let [u0, u1, v0, v1] = uv_rect;
        let pack = |t: f32| ((t * 255.0).clamp(0.0, 254.0) + 0.5).floor() / 255.0;
        let vertices: Vec<Halo1DecalVertex> = geometry
            .vertices
            .iter()
            .map(|&(p, t)| Halo1DecalVertex {
                position: add(p, offset),
                texcoord: [pack((t[0] * (u1 - u0) + u0).clamp(0.0, 1.0)), pack((t[1] * (v1 - v0) + v0).clamp(0.0, 1.0))],
            })
            .collect();
        // The game's fan (E.4.7) keeps the clipped polygon's winding, which
        // is the quad's: `forward × left = −up`, clockwise seen from the
        // surface's front (D3D's front face under its CCW cull). The level's
        // meshes face counter-clockwise (right-handed normal along the
        // surface's), so each polygon whose right-handed normal opposes its
        // surface's is emitted reversed: the same triangles, facing as the
        // structure under them.
        let mut indices = Vec::new();
        let mut triangle_planes = Vec::new();
        let mut against_polygon = 0;
        for &(b, count, surface_normal, surface_d) in &geometry.polygons {
            let corners: Vec<V3> = geometry.vertices[b..b + count].iter().map(|v| v.0).collect();
            let (fan, against) = halo1_decal_polygon_fan(&corners, surface_normal);
            against_polygon += against;
            indices.extend(fan.iter().map(|&i| i + b as u32));
            triangle_planes.extend(std::iter::repeat_n([surface_normal[0], surface_normal[1], surface_normal[2], surface_d], fan.len() / 3));
        }
        // An effect's decal (not permanent): its pages of the vertex cache
        // (which may evict another, or fail), then `decal_insert` (MCC
        // tag_test 0x5206E0, before the vertices are written): a datum, then
        // one draw from the local random, whether it is locked (one in ten).
        // Either failing ends the decal here, drawing nothing more.
        let pages = halo1_decal_pages(geometry.polygons.iter().map(|&(_, count, _, _)| count));
        let (mut cache_id, mut locked) = (None, true);
        if let Some(cache) = cache.as_deref_mut() {
            let Some(id) = cache.allocate(pages, (ids.bsp, cluster)) else { break };
            if !cache.insert(id) {
                break;
            }
            locked = halo1_decal_locks(rng.step());
            cache.lock(id, locked);
            cache_id = Some(id);
        }
        // E.4.8: calls 4–7 (`lifetime`, `decay time`, intensity, colour).
        let lifetime = rng.real(definition.lifetime.0, definition.lifetime.1);
        let decay = rng.real(definition.decay_time.0, definition.decay_time.1);
        let i_t = rng.real(definition.intensity.0, definition.intensity.1);
        let c_t = rng.real(0.0, 1.0);
        let rgb = rgb_colors_interpolate(definition.interpolate_in_hsv, definition.more_colors, definition.color_lower, definition.color_upper, c_t);
        let a = ((i_t * 255.0) as i32 & 0xFF) as u32;
        let alpha = !((255 * a + 127) >> 8) as u8;
        let byte = |v: f32| ((v * 255.0) as i32 & 0xFF) as u8;
        out.push(Halo1DecalMesh {
            runtime_decal: ids.runtime_decal,
            scenario_decal: ids.scenario_decal,
            definition: definition.tag.clone(),
            bsp: ids.bsp,
            cluster,
            layer: definition.layer,
            blend_function: definition.blend_function,
            map: definition.map.clone(),
            sequence: sequence.max(0) as usize,
            bitmap_index,
            color: [alpha, byte(rgb[0]), byte(rgb[1]), byte(rgb[2])],
            vertices,
            indices,
            triangle_planes,
            against_polygon,
            wrapped_polygons: geometry.polygons.len() - primary_polygons,
            radius,
            intensity: a as u8,
            lifetime,
            decay,
            pages,
            cache_id,
            locked,
        });
        // The chain.
        let inherit = definition.geometry_inherited_by_next;
        let Some(next) = definition.next.as_ref().and_then(|r| inputs.definition(r)) else { break };
        inherited = inherit.then_some(Inherited { basis, sequence, radius });
        definition = next;
    }
    Ok(out)
}

/// The basis of E.4.2 (random call 1 on the random-rotation branch).
fn decal_basis(rng: &mut DecalRandom, d: &Halo1DecalDefinition, dir: V3, n: V3, origin: V3) -> DecalBasis {
    let (c, s, p, q) = if !d.no_random_rotation || dot(dir, n) >= -0.0001 {
        let a = (rng.step() as f32 * 1.525_902_2e-5) * TAU;
        let p = perpendicular3d(n);
        (f64::from(a).cos() as f32, f64::from(a).sin() as f32, p, cross(n, p))
    } else if !d.snap_to_axis {
        let p = cross(n, dir);
        (-1.0, 0.0, p, cross(n, p))
    } else {
        let k = projection_axis(dir);
        let a = axis_vector(k, if dir[k] <= 0.0 { -1.0 } else { 1.0 });
        let a2 = normalize(if dot(n, dir) <= 0.0 { sub(a, n) } else { add(a, n) }).0;
        let mut p = cross(n, a2);
        let mut q = cross(n, p);
        if dot(p, p) < 0.0001 || dot(q, q) < 0.0001 {
            let t = sub(dir, scale(n, dot(n, dir)));
            let k = projection_axis(t);
            let a = axis_vector(k, if t[k] > 0.0 { 1.0 } else { -1.0 });
            let a2 = normalize(if dot(a, n) <= 0.0 { sub(a, n) } else { add(a, n) }).0;
            p = cross(n, a2);
            q = cross(n, p);
        }
        (-1.0, 0.0, p, q)
    };
    let (p, q) = (normalize(p).0, normalize(q).0);
    DecalBasis { forward: sub(scale(q, c), scale(p, s)), left: add(scale(q, s), scale(p, c)), up: n, position: origin }
}

/// E.4.3: `(uv rect (u0, u1, v0, v1), extent (x0, x1, y0, y1), image)`.
fn decal_extent(d: &Halo1DecalDefinition, sequence: i32, radius: f32) -> ([f32; 4], [f32; 4], usize) {
    let sprite = usize::try_from(sequence).ok().and_then(|s| d.sequences.get(s)).and_then(|s| s.first());
    if d.map_is_sprites
        && let Some(sp) = sprite
    {
        let image = usize::try_from(sp.bitmap_index).unwrap_or(0);
        let (w, h) = d.bitmap_sizes.get(image).map_or((0.0, 0.0), |&(w, h)| (f32::from(w), f32::from(h)));
        let aspect = if d.preserve_aspect && w != 0.0 && sp.bottom != sp.top { ((sp.right - sp.left) / (sp.bottom - sp.top)) * (h / w) } else { 1.0 };
        let k = if d.maximum_sprite_extent != 0.0 { radius / d.maximum_sprite_extent } else { 0.0 };
        let sx = w * k;
        let sy = (h * k) * aspect;
        let [rx, ry] = sp.registration;
        let extent = [-(sx * rx), ((sp.right - rx) - sp.left) * sx, -(ry * sy), ((sp.bottom - ry) - sp.top) * sy];
        return ([sp.left, sp.right, sp.top, sp.bottom], extent, image);
    }
    let aspect = match d.bitmap_sizes.first() {
        Some(&(w, h)) if d.preserve_aspect && w != 0 => f32::from(h) / f32::from(w),
        _ => 1.0,
    };
    ([0.0, 1.0, 0.0, 1.0], [-radius, radius, -radius * aspect, radius * aspect], 0)
}

/// `real_rgb_color_to_real_hsv_color` (MCC `0x4E6B80`).
fn rgb_to_hsv(c: V3) -> V3 {
    let max = c[0].max(c[1]).max(c[2]);
    let min = c[0].min(c[1]).min(c[2]);
    let s = if max == 0.0 { 0.0 } else { (max - min) / max };
    if s == 0.0 {
        return [0.0, 0.0, max];
    }
    let delta = max - min;
    let sector = if max == c[0] {
        (c[1] - c[2]) / delta
    } else if max == c[1] {
        (c[2] - c[0]) / delta + 2.0
    } else {
        (c[0] - c[1]) / delta + 4.0
    };
    let mut h = sector / 6.0;
    if h < 0.0 {
        h += 1.0;
    }
    [h, s, max]
}

fn hsv_to_rgb(c: V3) -> V3 {
    let [h, s, v] = c;
    if s == 0.0 {
        return [v; 3];
    }
    let i = (6.0 * h).floor();
    let f = 6.0 * h - i;
    let p = (1.0 - s) * v;
    let q = (1.0 - s * f) * v;
    let w = (1.0 - (1.0 - f) * s) * v;
    match (i as i32).rem_euclid(6) {
        0 => [v, w, p],
        1 => [q, v, p],
        2 => [p, v, w],
        3 => [p, q, v],
        4 => [w, p, v],
        _ => [v, p, q],
    }
}

/// `rgb_colors_interpolate` (MCC `0x4E6DC0`, 3-ce §E.4.8).
pub fn rgb_colors_interpolate(hsv: bool, more_colors: bool, lower: V3, upper: V3, t: f32) -> V3 {
    if !hsv {
        return [0, 1, 2].map(|k| lower[k] * (1.0 - t) + upper[k] * t);
    }
    let (mut a, mut b) = (rgb_to_hsv(lower), rgb_to_hsv(upper));
    if ((a[0] - b[0]).abs() > 0.5) != more_colors {
        if a[0] < b[0] {
            a[0] += 1.0;
        } else {
            b[0] += 1.0;
        }
    }
    let mut c = [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * t);
    if c[0] > 1.0 {
        c[0] -= 1.0;
    }
    hsv_to_rgb(c)
}

/// Every runtime decal of every loaded BSP and its geometry.
#[derive(Debug, Clone, Default)]
pub struct Halo1Decals {
    pub runtime: Vec<Halo1RuntimeDecal>,
    pub meshes: Vec<Halo1DecalMesh>,
    /// Why runtime decals built nothing, counted.
    pub misses: HashMap<Halo1DecalMiss, usize>,
}

/// The runtime decals of each of `level`'s BSPs and their meshes.
pub fn halo1_decals(level: &Level, inputs: &Halo1DecalInputs) -> Halo1Decals {
    let mut out = Halo1Decals::default();
    for b in &level.bsps {
        let Some(collision) = level.collision.bsp(b.index) else { continue };
        for rd in structure_bsp_build_runtime_decals_halo1(level, b.index) {
            let index = out.runtime.len() as u32;
            match halo1_decal_new(collision, inputs, &rd, index) {
                Ok(meshes) => out.meshes.extend(meshes),
                Err(miss) => *out.misses.entry(miss).or_default() += 1,
            }
            out.runtime.push(rd);
        }
    }
    out
}

/// The most decals standing at once: the `decals` data array's size
/// (`decals_initialize` MCC tag_test `0x5238D0`: 0x2000). When it is full
/// `decal_insert` (`0x5206E0`) fails and the new decal is not made.
pub const MOST_DECALS: usize = 0x2000;

/// How old a decal is at its set's time, and the alpha byte its fade gives:
/// `decals_update` (`0x523D10`) fades over the last `decay` seconds of its
/// `lifetime` (none for a lifetime of 0, which stands for good), and
/// `rasterizer_decals_draw_unbatched` (`0x842CD0`) takes `255 − ((A × fade +
/// 127) >> 8)`. `None` past its lifetime.
pub fn live_decal_alpha((lifetime, decay, intensity): (f32, f32, u8), age: f32) -> Option<u8> {
    if lifetime != 0.0 && lifetime <= age {
        return None;
    }
    let fade = if lifetime > 0.0 && decay > 0.0 && decay > lifetime - age { (((lifetime - age) / decay) * 255.0) as u32 } else { 255 };
    Some((255 - ((u32::from(intensity) * fade + 127) >> 8)) as u8)
}

/// The level's decal vertex cache and `decals` array
/// ([`Halo1DecalCache`]), shared by the sets' decal makers and the live
/// decals: `capacity` pages (10240, `0x843070`) and [`MOST_DECALS`] datums,
/// the scenario's permanent decals holding theirs for good. A decal that
/// does not fit evicts the least recently drawn decal neither locked nor
/// permanent (`lruv_cache` with `sub_843970`'s locked test: flags & 3);
/// recency is the step a decal was made or its batch last drew, whichever
/// is later. The cache's pages are counted, not placed: the game's are
/// contiguous runs, so it can also fail for want of a run.
#[derive(Debug, Default)]
pub struct CeDecalCache {
    state: std::sync::Mutex<CacheState>,
}

/// Pages of the `decal vertex cache` (`0x843070`: 10240 of 64 bytes).
pub const DECAL_CACHE_PAGES: u32 = 10240;

#[derive(Debug, Default)]
struct CacheState {
    capacity: u32,
    datums: usize,
    permanent_pages: u32,
    permanent_datums: usize,
    used: u32,
    inserted: usize,
    next: u64,
    step: u64,
    entries: Vec<CacheEntry>,
    drawn: HashMap<Option<(u8, u16)>, u64>,
    cells: std::collections::HashSet<(u8, u16)>,
    evicted: usize,
}

#[derive(Debug, Clone, Copy)]
struct CacheEntry {
    id: u64,
    pages: u32,
    inserted: bool,
    locked: bool,
    made: u64,
    cell: (u8, u16),
}

impl CeDecalCache {
    /// A cache of `capacity` pages and `datums` datums, with the scenario's
    /// decals (`permanent`) in it for good.
    pub fn new(capacity: u32, datums: usize, permanent: &[Halo1DecalMesh]) -> Self {
        let permanent_pages = permanent.iter().map(|mesh| mesh.pages).sum::<u32>().min(capacity);
        let permanent_datums = permanent.len().min(datums);
        Self { state: std::sync::Mutex::new(CacheState { capacity, datums, permanent_pages, permanent_datums, used: permanent_pages, inserted: permanent_datums, next: 1, ..CacheState::default() }) }
    }

    /// The game's: [`DECAL_CACHE_PAGES`] and [`MOST_DECALS`].
    pub fn game(permanent: &[Halo1DecalMesh]) -> Self {
        Self::new(DECAL_CACHE_PAGES, MOST_DECALS, permanent)
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, CacheState> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Empty of effect decals (the sets started again).
    pub fn reset(&self) {
        let mut s = self.lock_state();
        s.entries.clear();
        s.drawn.clear();
        s.used = s.permanent_pages;
        s.inserted = s.permanent_datums;
        s.evicted = 0;
    }

    /// The clusters that have batches of their own (others draw with a key's batch of none).
    pub fn set_cells(&self, cells: impl IntoIterator<Item = (u8, u16)>) {
        self.lock_state().cells = cells.into_iter().collect();
    }

    /// One more step of the level clock.
    pub fn step(&self) {
        self.lock_state().step += 1;
    }

    /// The batch of `cell` drew now.
    pub fn touch(&self, cell: Option<(u8, u16)>) {
        let mut s = self.lock_state();
        let step = s.step;
        s.drawn.insert(cell, step);
    }

    pub fn alive(&self, id: u64) -> bool {
        self.lock_state().entries.iter().any(|entry| entry.id == id)
    }

    /// Let decal `id` go (past its lifetime).
    pub fn free(&self, id: u64) {
        let mut s = self.lock_state();
        if let Some(at) = s.entries.iter().position(|entry| entry.id == id) {
            let entry = s.entries.remove(at);
            s.used -= entry.pages;
            if entry.inserted {
                s.inserted -= 1;
            }
        }
    }

    /// Decals evicted for room since the last reset.
    pub fn evicted(&self) -> usize {
        self.lock_state().evicted
    }

    /// Pages in use.
    pub fn used(&self) -> u32 {
        self.lock_state().used
    }
}

impl CacheState {
    fn recency(&self, entry: &CacheEntry) -> u64 {
        let batch = if self.cells.contains(&entry.cell) { Some(entry.cell) } else { None };
        entry.made.max(self.drawn.get(&batch).copied().unwrap_or(0))
    }
}

impl Halo1DecalCache for &CeDecalCache {
    fn allocate(&mut self, pages: u32, cell: (u8, u16)) -> Option<u64> {
        let mut s = self.lock_state();
        if pages > s.capacity - s.permanent_pages {
            return None;
        }
        while s.used + pages > s.capacity {
            let victim = s.entries.iter().enumerate().filter(|(_, entry)| !entry.locked).min_by_key(|(at, entry)| (s.recency(entry), *at)).map(|(at, _)| at)?;
            let entry = s.entries.remove(victim);
            s.used -= entry.pages;
            if entry.inserted {
                s.inserted -= 1;
            }
            s.evicted += 1;
        }
        let id = s.next;
        s.next += 1;
        let made = s.step;
        s.used += pages;
        // Unlocked until `decal_insert` says (the game's datum is not yet there).
        s.entries.push(CacheEntry { id, pages, inserted: false, locked: false, made, cell });
        Some(id)
    }

    fn insert(&mut self, id: u64) -> bool {
        let mut s = self.lock_state();
        let Some(at) = s.entries.iter().position(|entry| entry.id == id) else { return false };
        if s.inserted >= s.datums {
            let entry = s.entries.remove(at);
            s.used -= entry.pages;
            return false;
        }
        s.inserted += 1;
        s.entries[at].inserted = true;
        true
    }

    fn lock(&mut self, id: u64, locked: bool) {
        let mut s = self.lock_state();
        if let Some(entry) = s.entries.iter_mut().find(|entry| entry.id == id) {
            entry.locked = locked;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CE-FX-AUDIT: the decal vertex cache, full, evicts the least recently
    /// drawn decal neither locked nor permanent (`lruv_cache`, locked test
    /// `sub_843970`): of two old unlocked decals, the one whose cluster drew
    /// since keeps its pages and the other goes. Controls: a locked decal is
    /// never evicted (with only it left, a new decal does not fit and is not
    /// made), and the `decals` array refuses a datum past its size.
    #[test]
    fn the_decal_cache_evicts_the_least_recently_drawn_unlocked_decal() {
        let cache = CeDecalCache::new(10, 8, &[]);
        cache.set_cells([(0, 1), (0, 2), (0, 3)]);
        let mut handle: &CeDecalCache = &cache;
        let make = |handle: &mut &CeDecalCache, pages: u32, cell: (u8, u16), locked: bool| -> Option<u64> {
            let id = handle.allocate(pages, cell)?;
            assert!(handle.insert(id));
            handle.lock(id, locked);
            Some(id)
        };
        let locked = make(&mut handle, 4, (0, 3), true).expect("room");
        let a = make(&mut handle, 3, (0, 1), false).expect("room");
        cache.step();
        let b = make(&mut handle, 3, (0, 2), false).expect("room");
        cache.step();
        cache.touch(Some((0, 1)));
        cache.step();
        let c = make(&mut handle, 3, (0, 1), false).expect("room once one goes");
        assert!(cache.alive(a), "cluster 1 drew since: kept");
        assert!(!cache.alive(b), "the least recently drawn goes");
        assert!(cache.alive(c) && cache.alive(locked));
        assert_eq!(cache.used(), 10);
        // Controls: only the locked one would be left to evict.
        cache.free(a);
        cache.free(c);
        assert!(make(&mut handle, 7, (0, 1), false).is_none(), "a locked decal is never evicted");
        let small = CeDecalCache::new(100, 1, &[]);
        let mut small_handle: &CeDecalCache = &small;
        let first = small_handle.allocate(1, (0, 1)).expect("room");
        assert!(small_handle.insert(first));
        let second = small_handle.allocate(1, (0, 1)).expect("pages");
        assert!(!small_handle.insert(second), "the decals array is full");
        assert!(!small.alive(second) && small.used() == 1);
    }

    /// CE-FX-AUDIT: a decal on the clock stands at its full alpha until its
    /// last `decay` seconds, fades through them, and is gone at its
    /// lifetime; control: a lifetime of 0 stands for good, whatever its age.
    #[test]
    fn a_live_decal_fades_over_its_decay_and_goes_at_its_lifetime() {
        let decal = (10.0, 4.0, 255);
        assert_eq!(live_decal_alpha(decal, 1.0), Some(1), "full intensity: alpha byte !254, wholly drawn");
        let half = live_decal_alpha(decal, 8.0).expect("still there");
        assert!((100..=160).contains(&half), "halfway through its decay: {half}");
        assert_eq!(live_decal_alpha(decal, 10.0), None, "gone at its lifetime");
        let lasting = (0.0, 4.0, 255);
        assert_eq!(live_decal_alpha(lasting, 1.0e6), Some(1), "control: lifetime 0 stands for good");
    }

    #[test]
    fn the_direction_and_pull_back_follow_the_bytes() {
        let d = halo1_decal_direction(0, 0);
        assert_eq!(d, [1.0, 0.0, 0.0]);
        // 127 yaw steps is π: backwards.
        let back = halo1_decal_direction(127, 0);
        assert!((back[0] + 1.0).abs() < 1e-6);
        // 127 pitch steps is straight up.
        let up = halo1_decal_direction(0, 127);
        assert!((up[2] - 1.0).abs() < 1e-6);
        assert_eq!(halo1_runtime_decal_point([1.0, 2.0, 3.0], [1.0, 0.0, 0.0]), [0.9, 2.0, 3.0]);
    }

    #[test]
    fn the_generator_draws_the_high_bits() {
        let mut r = DecalRandom(0);
        assert_eq!(r.step(), 1_013_904_223 >> 16);
        let mut r = DecalRandom(0);
        // `(h × 4) >> 16` lies in 0..4.
        assert!((0..4).contains(&r.range(4)));
        let s = DecalRandom::seeded([1.0, 1.0, 0.0]);
        assert_eq!(s.0, 0xDEAD_C0DE);
    }

    #[test]
    fn the_perpendicular_is_perpendicular() {
        for v in [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.3, -0.9, 0.1], [0.0, 1.0, 0.0]] {
            let p = perpendicular3d(v);
            assert!(dot(p, v).abs() < 1e-6 && dot(p, p) > 0.0, "{v:?}");
        }
    }

    #[test]
    fn a_quad_clips_to_a_square_surface() {
        let quad = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        // Keep x <= 0.5: n = (-1, 0), d = -0.5.
        let (out, flags, clipped) = clip_polygon(&quad, 0, [-1.0, 0.0], -0.5).unwrap();
        assert!(clipped);
        assert_eq!(out.len(), 4);
        // The two new vertices lie on x = 0.5 and carry the edge flag.
        assert_eq!(out.iter().filter(|p| p[0] == 0.5).count(), 2);
        assert_eq!(flags.count_ones(), 2);
        // Wholly inside: unchanged and not clipped.
        let (same, _, clipped) = clip_polygon(&quad, 0, [-1.0, 0.0], -5.0).unwrap();
        assert!(!clipped && same.len() == 4);
        // Wholly outside: empty.
        assert!(clip_polygon(&quad, 0, [-1.0, 0.0], 5.0).unwrap().0.is_empty());
    }

    #[test]
    fn a_convex_polygon_fans_without_disagreement_and_a_crossed_one_does_not() {
        let up = [0.0, 0.0, 1.0];
        // Clockwise seen from +z, as the game's clip leaves it: reversed.
        let square = [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let (fan, against) = halo1_decal_polygon_fan(&square, up);
        assert_eq!(against, 0);
        assert_eq!(&fan[..3], &[0, 2, 1]);
        // The disagreeing case: a self-intersecting quad (its second fan
        // triangle turns the other way).
        let crossed = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [1.0, 3.0, 0.0], [3.0, 1.0, 0.0]];
        assert_eq!(halo1_decal_polygon_fan(&crossed, up).1, 1);
        // A small square far from the origin keeps its orientation.
        let far = square.map(|p| [p[0] * 0.02 + 900.0, p[1] * 0.02 - 700.0, 350.0]);
        let (fan, against) = halo1_decal_polygon_fan(&far, up);
        assert_eq!((against, &fan[..3]), (0, &[0, 2, 1][..]));
    }

    #[test]
    fn the_sphere_test_takes_segments_that_pass_close() {
        assert!(fast_vector_intersects_sphere([-2.0, 0.5, 0.0], [4.0, 0.0, 0.0], [0.0; 3], 1.0));
        assert!(!fast_vector_intersects_sphere([-2.0, 1.5, 0.0], [4.0, 0.0, 0.0], [0.0; 3], 1.0));
        // Starting inside.
        assert!(fast_vector_intersects_sphere([0.1, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0; 3], 1.0));
        // Pointing away.
        assert!(!fast_vector_intersects_sphere([2.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0; 3], 1.0));
    }

    #[test]
    fn a_projection_maps_its_corners_to_the_unit_square() {
        let basis = DecalBasis { forward: [1.0, 0.0, 0.0], left: [0.0, -1.0, 0.0], up: [0.0, 0.0, 1.0], position: [0.0; 3] };
        let p = DecalProjection::new(basis, [-1.0, 1.0, -1.0, 1.0]);
        let uv = |q: [f32; 2]| {
            let (dx, dy) = (q[0] - p.points[0][0], q[1] - p.points[0][1]);
            [(dx * p.v_axis[1] - dy * p.v_axis[0]) * p.texture_scale, -((p.u_axis[1] * dx - p.u_axis[0] * dy) * p.texture_scale)]
        };
        let near = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6;
        assert!(near(uv(p.points[0]), [0.0, 0.0]));
        assert!(near(uv(p.points[1]), [1.0, 0.0]));
        assert!(near(uv(p.points[3]), [0.0, 1.0]));
    }

    #[test]
    fn colours_interpolate_in_rgb_and_hsv() {
        assert_eq!(rgb_colors_interpolate(false, false, [0.0; 3], [1.0; 3], 0.5), [0.5; 3]);
        // Red to blue the short way round passes magenta, not green.
        let mid = rgb_colors_interpolate(true, false, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.5);
        assert!(mid[1] < 0.01 && mid[0] > 0.9 && mid[2] > 0.9, "{mid:?}");
        let long = rgb_colors_interpolate(true, true, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.5);
        assert!(long[1] > 0.9, "{long:?}");
    }
}
