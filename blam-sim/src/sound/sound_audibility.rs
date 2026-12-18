//! Halo 3's zone-set audibility generator, prepared in memory: room mapping,
//! room distance codes and bounds, door side masks and room → door candidate
//! bits, generated together from the active BSPs' clusters, portals and
//! seams (h3-audibility.md "Native generation"; Sapien
//! `halo3_sapien.exe` `0x140621610`).
//!
//! The output is an [`AudibilityRow`] in the layout of a saved `zone set
//! audibility` element, so [`crate::sound::sound_obstruction::ObstructionWorld::apply_audibility`] takes it
//! exactly as it takes a saved row. h3-zone-doors.md: a saved row can
//! disagree with the current BSPs (all five `030_outskirts` rows do), and
//! Guardian has none; the policy is to regenerate the whole row as one
//! derived preview result rather than patch saved codes.
//!
//! **Passes** (each cites the Sapien routine it ports; the arithmetic is
//! `f32` in the native operation order):
//!
//! 1. **Rooms** (`0x14076F630`). Active BSPs in index order, clusters in
//!    order. A cluster's seam-connected clusters (`0x140618670`, initial
//!    cluster excluded; the seams `0x140617E90` registered) decide its room:
//!    if the *last* of them comes after the cluster in (BSP, cluster) order
//!    the cluster opens a new room, otherwise it joins the room of the
//!    lowest earlier one ([`assign_rooms`]). A room's portal list is the
//!    portals of its first cluster and that cluster's seam-connected
//!    clusters. Each portal's two sides become rooms (`back`, `front`).
//! 2. **Portal paths** (`0x140622780` → recursive `0x140624D90`). From each
//!    portal, shortest paths over portals by centroid distance
//!    (`0x140622D50`). A portal flagged `no-way` or `no one can hear
//!    through this` (`0x28`) is neither a start nor a step; a step from
//!    room `r` skips a `one-way` portal whose back room is `r` and a
//!    `one-way-reversed` portal whose front room is `r` (the same test runs
//!    on the portal being left, together with `no-way`). A portal is
//!    expanded only while its distance is below 512. The recursive search
//!    relaxes on a strictly shorter distance, which gives the same distances
//!    and paths as the Dijkstra search used here (checked below).
//! 3. **Path lengths** (`0x140624900`, `0x1406239C0`, `0x140624330`). One
//!    pass over the path's portals places a point on each: the first is the
//!    second portal's centroid clamped onto the first portal; an interior
//!    point is where the segment from the previous point to the next
//!    portal's centroid crosses the portal's plane (or, with both ends on
//!    one side, the native's spheroid tangency construction), clamped onto
//!    the portal; the last is the previous point clamped onto the last
//!    portal. The clamp projects onto the plane, drops the plane's dominant
//!    axis and, when the ray from the portal's centroid to the point leaves
//!    through an edge line, moves the point onto the edge whose foot point
//!    is nearest the centroid. The length is the sum of the segments.
//! 4. **Room distances** (`0x140621610`, "encoding cluster distances"): for
//!    each room pair, the minimum over the two rooms' portal lists of the
//!    portal-pair length (a shared portal gives zero, even for distinct
//!    rooms; a room with no portals stays unreachable).
//! 5. **Bounds and codes** ([`distance_bounds`], [`encode_distance`],
//!    `0x14065C310`, `0x14065C1A0`): bounds over distances strictly inside
//!    `(0.001, 256)`; codes 0 below `0.0001`, 255 at or above 256, else `1 +
//!    round(253 · clamp((d − lo)/(hi − lo), 0, 1))`, at [`pair_index`].
//! 6. **Door masks** (`0x140622F60`, written by `0x14065BFA0`). For a door
//!    portal, every portal its path search reached (other than itself)
//!    marks both of its rooms with the side of the door the path left by;
//!    a room marked from both sides is dropped. Row `2d` takes side 0 (the
//!    back room's side), row `2d + 1` side 1. A room reached only through
//!    the door itself is in neither mask (`030_outskirts` `ab`: `0x7c, 0`).
//! 7. **Door candidates** (`0x140621610` "determining cluster=>door
//!    connectivity", `0x14065BE90`, `0x14065C370`): room `r` lists door `d`
//!    when one of its portals is at a portal-path length below
//!    [`DOOR_CANDIDATE_DISTANCE`] from the door's portal **and** `r` is in
//!    either of the door's side masks.
//!
//! Doors are read through the zone set's **PVS** index (`0x1406EB510`,
//! `0x1406EB480`: `zone set pvs[pvs index] / portal=>device mapping[bsp] /
//! game portal to portal map`), numbered in BSP then game-portal order
//! (`game portal to door occluder mapping` = running `(first, count)`).
//!
//! **Checked against the native.** A Python port of exactly these passes
//! reproduced H3 Sapien's generator (run under Unicorn by
//! `docs/preview-audio-research/verify_h3_audibility.py`) bit for bit on
//! `guardian` (26 rooms, all 325 pre-encoding distances, bounds
//! `0.017275 / 24.381083`, every code) and on `030_outskirts` zone `ab`
//! authored and with the door moved (21 distances, bounds `26.044945 /
//! 166.260040`, masks `0x7c, 0` and `0x5c, 0x22`, candidates). The only
//! library calls are `sqrt` (exact) and, in the same-side branch,
//! `atan2`/`cos`/`sin`, whose last bit can differ between C runtimes.
//!
//! **Not ported:** the AI-deafening PAS (the `ai can't hear through this`
//! bit, `0x14065C0D0`), which no preview consumer reads.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_lights::{elements_of, has_flag};
use crate::scenario::scenario_zone_sets::BspSelection;
use crate::scenario::scenario_zone_state::Level;
use crate::sound::sound_obstruction::AudibilityRow;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::BackendTags;

/// A room pair whose portal-path distance is below this is a door candidate
/// for the room (Sapien `0x140621610`: `distance < 20.0`).
pub const DOOR_CANDIDATE_DISTANCE: f32 = 20.0;

/// A portal is expanded by the path search only below this accumulated
/// centroid distance (`0x140624D90`: `distance < 512.0`).
pub const PATH_SEARCH_CUTOFF: f32 = 512.0;

/// Distances at or above this encode as 255 and stay out of the bounds.
pub const DISTANCE_SENTINEL: f32 = 256.0;

/// Distances at or below this stay out of the bounds (`> 0.001`).
pub const BOUNDS_MINIMUM: f32 = 0.001;

/// Magnitudes below this encode as 0 (`0x14065C1A0`).
pub const ZERO_DISTANCE: f32 = 0.0001;

/// `k_maximum_portals_per_zone_set` (`0x140622D50` asserts it).
pub const MAXIMUM_PORTALS: usize = 4096;

/// The generator's room storage (`0x14076F630`: 1,024 zone-set clusters).
pub const MAXIMUM_ROOMS: usize = 1024;

/// Room door flags are 128 bits (`0x14065B630` asserts `door < 128`).
pub const MAXIMUM_DOORS: usize = 128;

/// A cluster reference packs the cluster in a byte.
pub const MAXIMUM_CLUSTERS_PER_BSP: usize = 256;

/// The search's "unreachable" distance.
const UNREACHED: f32 = f32::MAX;

/// Projection axes by `(sign + 2·axis)` (`word_140E46B98`): the two
/// coordinates kept when the plane's dominant axis is dropped.
const PROJECTION: [usize; 18] = [2, 1, 0, 1, 2, 0, 0, 2, 1, 2, 0, 1, 1, 0, 2, 0, 1, 2];

/// A portal's flags as the generator reads them, by option name
/// (`structure_bsp_cluster_portal_flags_definition`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AudibilityPortalFlags {
    /// `one-way`: not entered from, nor left into, its back room.
    pub one_way: bool,
    /// `door`.
    pub door: bool,
    /// `no-way`.
    pub no_way: bool,
    /// `one-way-reversed`: the same for its front room.
    pub one_way_reversed: bool,
    /// `no one can hear through this`.
    pub no_one_can_hear: bool,
}

impl AudibilityPortalFlags {
    /// Flags `0x28`: the path search never uses the portal.
    pub fn excluded(self) -> bool {
        self.no_way || self.no_one_can_hear
    }
}

/// One portal as the generator reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct AudibilityPortal {
    pub back: u16,
    pub front: u16,
    /// The collision plane the portal names (`i, j, k, d`).
    pub plane: [f32; 4],
    /// The stored `centroid`.
    pub centroid: [f32; 3],
    pub vertices: Vec<[f32; 3]>,
    pub flags: AudibilityPortalFlags,
}

/// One active BSP's clusters and portals.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AudibilityBsp {
    pub index: BspIndex,
    /// Per cluster, its portal indices into [`Self::portals`].
    pub cluster_portals: Vec<Vec<u16>>,
    pub portals: Vec<AudibilityPortal>,
}

/// Everything the generator reads.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AudibilityInput {
    /// The scenario's `structure bsps` count (the row's span blocks have
    /// one element per scenario BSP, active or not).
    pub scenario_bsp_count: usize,
    /// The active BSPs, any order (sorted by index when generating).
    pub bsps: Vec<AudibilityBsp>,
    /// Per cluster on a seam, its seam-connected clusters without itself,
    /// in the seam query's order (`SeamMap::connected_cluster_references(c,
    /// false)`); clusters on no seam may be left out.
    pub seam_links: HashMap<ClusterReference, Vec<ClusterReference>>,
    /// Per scenario BSP index, its `game portal to portal map` (the door
    /// list, through the zone set's PVS index); missing: no doors.
    pub doors: Vec<Vec<i16>>,
}

/// The generator's room assignment: per active BSP (index order), per
/// cluster, its room; and per room, the cluster that opened it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RoomAssignment {
    pub rooms: HashMap<ClusterReference, u16>,
    pub masters: Vec<ClusterReference>,
}

/// Index of the unordered room pair `(a, b)`, `a ≠ b`, in an `n`-room packed
/// distance table: for `i < j`, `i·n − i(i + 1)/2 + j − i − 1`
/// (h3-audibility.md step 5; acoustic-dsp.md "Resolve the zone"). `None`
/// on the diagonal (not stored) or out of range.
pub fn pair_index(n: usize, a: usize, b: usize) -> Option<usize> {
    let (i, j) = (a.min(b), a.max(b));
    if i == j || j >= n {
        return None;
    }
    Some(i * n - i * (i + 1) / 2 + j - i - 1)
}

/// The distance bounds over `distances` (`0x140621610`): the minimum and
/// maximum of those strictly between [`BOUNDS_MINIMUM`] and
/// [`DISTANCE_SENTINEL`]; `(f32::MAX, 0)` when there are none, as the
/// native leaves them.
pub fn distance_bounds(distances: impl IntoIterator<Item = f32>) -> (f32, f32) {
    let (mut lo, mut hi) = (f32::MAX, 0.0f32);
    for d in distances {
        if d > BOUNDS_MINIMUM && d < DISTANCE_SENTINEL {
            lo = lo.min(d);
            hi = d.max(hi);
        }
    }
    (lo, hi)
}

/// One distance's code (`0x14065C1A0`): 0 when `|d| < 0.0001`; 255 when `d
/// ≥ 256`; else `1 + ⌊253·t + 0.5⌋` with `t = clamp((d − lo)/(hi − lo), 0,
/// 1)`, or, for bounds closer than 0.0001, `t = 0` below `lo` and 1
/// otherwise.
pub fn encode_distance(d: f32, (lo, hi): (f32, f32)) -> u8 {
    if (d - 0.0).abs() < ZERO_DISTANCE {
        return 0;
    }
    if d >= DISTANCE_SENTINEL {
        return 255;
    }
    let t = if (lo - hi).abs() < ZERO_DISTANCE {
        if lo > d { 0.0 } else { 1.0 }
    } else {
        (d - lo) / (hi - lo)
    };
    let mut t = t.max(0.0);
    if t >= 1.0 {
        t = 1.0;
    }
    let scaled = t * 253.0;
    let sign = if scaled < 0.0 { -1.0f32 } else { 1.0 };
    // `(int)` truncates toward zero.
    let rounded = (sign * 0.5 + scaled) as i32;
    (rounded.clamp(0, 253) + 1) as u8
}

/// Pass 1 (`0x14076F630`): rooms by seam membership. `bsps` in index order.
pub fn assign_rooms(bsps: &[AudibilityBsp], seam_links: &HashMap<ClusterReference, Vec<ClusterReference>>) -> RoomAssignment {
    let mut out = RoomAssignment::default();
    for b in bsps {
        for c in 0..b.cluster_portals.len() {
            let Ok(cluster) = u16::try_from(c) else { break };
            let me = ClusterReference { bsp: b.index, cluster };
            let key = |r: ClusterReference| (r.bsp, r.cluster);
            let refs = seam_links.get(&me).map(Vec::as_slice).unwrap_or(&[]);
            // Only the last reference's order decides (the native resets its
            // flag per reference); the master is the lowest earlier one.
            let mut later = false;
            let mut master = me;
            for &r in refs {
                if key(r) > key(me) {
                    later = true;
                } else {
                    later = false;
                    if key(r) <= key(master) {
                        master = r;
                    }
                }
            }
            // A master that never got a room (an inactive BSP; the native
            // asserts) opens a new one.
            let joined = if refs.is_empty() || later { None } else { out.rooms.get(&master).copied() };
            let room = joined.unwrap_or_else(|| {
                out.masters.push(me);
                (out.masters.len() - 1) as u16
            });
            out.rooms.insert(me, room);
        }
    }
    out
}

/// A portal prepared for the search and the clamp (`0x14076F630` record and
/// `0x140624900` projection data).
#[derive(Debug, Clone)]
struct Prepared {
    rooms: [u16; 2],
    flags: AudibilityPortalFlags,
    plane: [f32; 4],
    centroid: [f32; 3],
    /// The dropped (dominant) axis.
    axis: usize,
    /// The kept coordinates.
    u: usize,
    w: usize,
    centroid_2d: [f32; 2],
    vertices_2d: Vec<[f32; 2]>,
}

impl Prepared {
    fn new(p: &AudibilityPortal, rooms: [u16; 2]) -> Self {
        let n = p.plane;
        let (ax, ay, az) = (n[0].abs(), n[1].abs(), n[2].abs());
        let axis = if az < ay || az < ax { usize::from(ay >= ax) } else { 2 };
        let sign = usize::from(n[axis] > 0.0);
        let base = 3 * (sign + 2 * axis);
        let (u, w) = (PROJECTION[base], PROJECTION[base + 1]);
        Prepared {
            rooms,
            flags: p.flags,
            plane: n,
            centroid: p.centroid,
            axis,
            u,
            w,
            centroid_2d: [p.centroid[u], p.centroid[w]],
            vertices_2d: p.vertices.iter().map(|v| [v[u], v[w]]).collect(),
        }
    }

    /// `0x140623890`: the point projected onto the portal's plane.
    fn project(&self, p: [f32; 3]) -> [f32; 3] {
        let n = self.plane;
        let nn = (n[1] * n[1] + n[0] * n[0]) + n[2] * n[2];
        let t = if nn == 0.0 { 0.0 } else { -((((n[1] * p[1]) + (n[0] * p[0])) + (n[2] * p[2])) - n[3]) / nn };
        [n[0] * t + p[0], t * n[1] + p[1], t * n[2] + p[2]]
    }

    /// `0x140624330`: the point projected onto the plane and, when the ray
    /// from the centroid to it leaves through an edge line, moved onto the
    /// crossed edge whose foot point is nearest the centroid.
    fn clamp(&self, p: [f32; 3]) -> [f32; 3] {
        let n = self.plane;
        let nn = ((n[0] * n[0]) + (n[1] * n[1])) + n[2] * n[2];
        let t = if nn == 0.0 { 0.0 } else { -((((p[0] * n[0]) + (p[1] * n[1])) + (p[2] * n[2])) - n[3]) / nn };
        let q = [n[0] * t + p[0], n[1] * t + p[1], n[2] * t + p[2]];
        let (px, py) = (q[self.u], q[self.w]);
        let [cx, cy] = self.centroid_2d;
        let (dx, dy) = (px - cx, py - cy);
        let mut best = f32::MAX;
        let (mut rx, mut ry) = (px, py);
        let count = self.vertices_2d.len();
        for i in 0..count {
            let [vx, vy] = self.vertices_2d[i];
            let [nx, ny] = self.vertices_2d[(i + 1) % count];
            let (mut ex, mut ey) = (ny - vy, vx - nx);
            let length = normalize_2d(&mut ex, &mut ey);
            let k = if length == 0.0 { 0.0 } else { vx * ex + vy * ey };
            let along = dx * ex + dy * ey;
            if along == 0.0 {
                continue;
            }
            let crossing = -(((ex * cx) + (ey * cy)) - k) / along;
            let crosses = crossing > 0.0 && crossing < 1.0;
            if !crosses {
                continue;
            }
            let ee = ex * ex + ey * ey;
            let s = if ee == 0.0 { 0.0 } else { -(((px * ex) + (py * ey)) - k) / ee };
            let (fx, fy) = (ex * s + px, ey * s + py);
            let d2 = (fy - cy) * (fy - cy) + (fx - cx) * (fx - cx);
            if best > d2 {
                let (ox, oy) = (fx - vx, fy - vy);
                let (mut gx, mut gy) = (nx - vx, ny - vy);
                let edge = normalize_2d(&mut gx, &mut gy);
                let mut along_edge = ox * gx + oy * gy;
                if edge <= along_edge.max(0.0) {
                    along_edge = edge;
                } else if along_edge <= 0.0 {
                    along_edge = 0.0;
                }
                best = d2;
                rx = gx * along_edge + vx;
                ry = gy * along_edge + vy;
            }
        }
        let mut out = [0.0f32; 3];
        out[self.u] = rx;
        out[self.w] = ry;
        out[self.axis] = if (n[self.axis] - 0.0).abs() >= ZERO_DISTANCE { ((n[3] - rx * n[self.u]) - ry * n[self.w]) / n[self.axis] } else { 0.0 };
        out
    }
}

/// `0x14013CFD0`: normalize in place, returning the length; below 0.0001
/// the vector is left alone and 0 returned.
fn normalize_2d(x: &mut f32, y: &mut f32) -> f32 {
    let length = (*x * *x + *y * *y).sqrt();
    if (length - 0.0).abs() < ZERO_DISTANCE {
        return 0.0;
    }
    let inverse = 1.0 / length;
    *x *= inverse;
    *y *= inverse;
    length
}

/// `0x14005EFA0`.
fn normalize_3d(v: [f32; 3]) -> [f32; 3] {
    let length = ((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]).sqrt();
    if (length - 0.0).abs() < ZERO_DISTANCE {
        return v;
    }
    let inverse = 1.0 / length;
    [v[0] * inverse, v[1] * inverse, v[2] * inverse]
}

fn dot_3d(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] * b[0]) + (a[1] * b[1])) + (a[2] * b[2])
}

/// `0x14007D630`.
fn valid_normal(v: [f32; 3]) -> bool {
    let e = dot_3d(v, v) - 1.0;
    e.is_finite() && e.abs() < 0.001
}

/// A `real_matrix4x3`: scale, forward, left, up, position (13 floats).
type Matrix = [f32; 13];

const IDENTITY: Matrix = [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];

/// `0x1403E3340`.
fn transform_point(m: &Matrix, p: [f32; 3]) -> [f32; 3] {
    let (x, y, z) = (m[0] * p[0], m[0] * p[1], m[0] * p[2]);
    std::array::from_fn(|i| ((y * m[4 + i] + x * m[1 + i]) + z * m[7 + i]) + m[10 + i])
}

/// `0x1403E31F0`.
fn transform_vector(m: &Matrix, v: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| (v[1] * m[4 + i] + v[0] * m[1 + i]) + v[2] * m[7 + i])
}

/// `0x1403E3280`.
fn transform_plane(m: &Matrix, plane: [f32; 4]) -> [f32; 4] {
    let n = transform_vector(m, [plane[0], plane[1], plane[2]]);
    let d = ((n[1] * m[11] + n[0] * m[10]) + n[2] * m[12]) + plane[3] * m[0];
    [n[0], n[1], n[2], d]
}

/// `0x1403E2340`.
fn inverse_transform_point(m: &Matrix, p: [f32; 3]) -> [f32; 3] {
    let mut v = [p[0] - m[10], p[1] - m[11], p[2] - m[12]];
    if m[0] != 1.0 {
        let s = if m[0] < 0.0 { (-ZERO_DISTANCE).min(m[0]) } else { m[0].max(ZERO_DISTANCE) };
        let inverse = 1.0 / s;
        v = v.map(|x| x * inverse);
    }
    std::array::from_fn(|i| (v[1] * m[2 + 3 * i] + v[0] * m[1 + 3 * i]) + v[2] * m[3 + 3 * i])
}

/// `0x1403E24F0`: `a ∘ b` (apply `b`, then `a`).
fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    let (f0, f1, f2) = (a[1], a[2], a[3]);
    let (l0, l1, l2) = (a[4], a[5], a[6]);
    let (u0, u1, u2) = (a[7], a[8], a[9]);
    let (bf0, bf1, bf2) = (b[1], b[2], b[3]);
    let (bl0, bl1, bl2) = (b[4], b[5], b[6]);
    let (bu0, bu1, bu2) = (b[7], b[8], b[9]);
    let (px, py, pz) = (b[10], b[11], b[12]);
    [
        a[0] * b[0],
        ((f0 * bf0) + (l0 * bf1)) + (u0 * bf2),
        ((l1 * bf1) + (f1 * bf0)) + (u1 * bf2),
        ((bf1 * l2) + (bf0 * f2)) + (bf2 * u2),
        ((l0 * bl1) + (f0 * bl0)) + (u0 * bl2),
        ((l1 * bl1) + (f1 * bl0)) + (u1 * bl2),
        ((l2 * bl1) + (f2 * bl0)) + (u2 * bl2),
        ((l0 * bu1) + (f0 * bu0)) + (u0 * bu2),
        ((f1 * bu0) + (l1 * bu1)) + (u1 * bu2),
        ((l2 * bu1) + (f2 * bu0)) + (u2 * bu2),
        (((px * f0) + (py * l0)) + (pz * u0)) * a[0] + a[10],
        (((px * f1) + (py * l1)) + (pz * u1)) * a[0] + a[11],
        (((px * f2) + (py * l2)) + (pz * u2)) * a[0] + a[12],
    ]
}

/// `0x1403B61A0`: `v` rotated by the unit quaternion `q` (`x, y, z, w`).
fn quaternion_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let [qx, qy, qz, qw] = q;
    let w2 = qw + qw;
    let dot = ((v[0] * qx) + (v[1] * qy)) + (v[2] * qz);
    let dot2 = dot + dot;
    let ww = (qw * qw + qw * qw) - 1.0;
    let cz = (qx * v[1]) - (v[0] * qy);
    let cy = (v[0] * qz) - (qx * v[2]);
    [
        (((v[2] * qy) - (qz * v[1])) * w2) + ((qx * dot2) + (v[0] * ww)),
        (cy * w2) + ((ww * v[1]) + (dot2 * qy)),
        (cz * w2) + ((ww * v[2]) + (dot2 * qz)),
    ]
}

/// `0x1403E2880`: the rotation taking unit `from` to unit `to`.
fn rotation_from_to(from: [f32; 3], to: [f32; 3]) -> Matrix {
    let mut cosine = ((to[0] * from[0]) + (to[1] * from[1])) + (to[2] * from[2]);
    if cosine.max(-1.0) >= 1.0 {
        cosine = 1.0;
    } else if cosine <= -1.0 {
        cosine = -1.0;
    }
    let w = ((cosine + 1.0) * 0.5).sqrt();
    let s = ((1.0 - cosine) * 0.5).sqrt();
    let denominator = (s + s) * w;
    let q = if denominator == 0.0 {
        if cosine >= 0.0 {
            [0.0, 0.0, 0.0, 1.0]
        } else {
            // `0x1403B31B0`: a vector perpendicular to `from`.
            let (ax, ay, az) = (from[0].abs(), from[1].abs(), from[2].abs());
            let p = if ay < ax || az < ax {
                if az < ay { [from[1], -from[0], 0.0] } else { [-from[2], 0.0, from[0]] }
            } else {
                [0.0, from[2], -from[1]]
            };
            [p[0], p[1], p[2], 0.0]
        }
    } else {
        let k = s / denominator;
        [((to[2] * from[1]) - (from[2] * to[1])) * k, ((from[2] * to[0]) - (to[2] * from[0])) * k, ((from[0] * to[1]) - (to[0] * from[1])) * k, w]
    };
    let mut forward = quaternion_rotate(q, [1.0, 0.0, 0.0]);
    let mut up = quaternion_rotate(q, [0.0, 0.0, 1.0]);
    let mut left = quaternion_rotate(q, [0.0, 1.0, 0.0]);
    let orthonormal = valid_normal(forward)
        && valid_normal(left)
        && valid_normal(up)
        && dot_3d(forward, left).abs() < 0.001
        && dot_3d(left, up).abs() < 0.001
        && dot_3d(forward, up).abs() < 0.001;
    if !orthonormal {
        up = normalize_3d(up);
        left = normalize_3d([(forward[2] * up[1]) - (up[2] * forward[1]), (up[2] * forward[0]) - (forward[2] * up[0]), (forward[1] * up[0]) - (up[1] * forward[0])]);
        forward = [(up[2] * left[1]) - (left[2] * up[1]), (left[2] * up[0]) - (up[2] * left[0]), (up[1] * left[0]) - (left[1] * up[0])];
    }
    [1.0, forward[0], forward[1], forward[2], left[0], left[1], left[2], up[0], up[1], up[2], 0.0, 0.0, 0.0]
}

/// `0x1403E2E30`: rotation about unit `axis` by the angle with this sine and
/// cosine.
fn rotation_about(axis: [f32; 3], sine: f32, cosine: f32) -> Matrix {
    let [x, y, z] = axis;
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xs, ys, zs) = (x * sine, y * sine, z * sine);
    let xy = (x * y) * (1.0 - cosine);
    let zx = (z * x) * (1.0 - cosine);
    let zy = (z * y) * (1.0 - cosine);
    [1.0, (1.0 - xx) * cosine + xx, zs + xy, zx - ys, xy - zs, (1.0 - yy) * cosine + yy, xs + zy, ys + zx, zy - xs, (1.0 - zz) * cosine + zz, 0.0, 0.0, 0.0]
}

/// `0x1406239C0`'s branch for a previous point and a next centroid on the
/// same side of the portal's plane: frame the two points on the x axis
/// around their midpoint, turn the plane's normal into the x–y plane, take
/// the ellipse through the nearer point's foot with the two points as foci,
/// and return its tangency with the plane's line (back in world space).
/// Degenerate cases return the nearer point.
fn same_side_point(previous: [f32; 3], next: [f32; 3], plane: [f32; 4], length: f32, direction: [f32; 3]) -> [f32; 3] {
    let mut m = IDENTITY;
    // `0x1403B4840` with 0.5.
    let middle: [f32; 3] = std::array::from_fn(|i| 0.5 * previous[i] + 0.5 * next[i]);
    m[10] = -middle[0];
    m[11] = -middle[1];
    m[12] = -middle[2];
    if length > 0.0 {
        m = multiply(&rotation_from_to(direction, [1.0, 0.0, 0.0]), &m);
    }
    let normal = transform_vector(&m, [plane[0], plane[1], plane[2]]);
    let angle = -normal[2].atan2(normal[1]);
    m = multiply(&rotation_about([1.0, 0.0, 0.0], angle.sin(), angle.cos()), &m);
    let p = transform_point(&m, previous);
    let q = transform_point(&m, next);
    let mut local = transform_plane(&m, plane);
    let mut side_p = (((plane[0] * previous[0]) + (plane[1] * previous[1])) + (plane[2] * previous[2])) - plane[3];
    let mut side_q = (((plane[0] * next[0]) + (plane[1] * next[1])) + (plane[2] * next[2])) - plane[3];
    if 0.0 > side_p {
        side_p = -side_p;
        side_q = -side_q;
    } else {
        local = local.map(|v| -v);
    }
    let [nx, ny, nz, d] = local;
    let nn = ((nx * nx) + (ny * ny)) + (nz * nz);
    let foot = |a: [f32; 3]| {
        let t = if nn == 0.0 { 0.0 } else { -((((a[0] * nx) + (a[1] * ny)) + (nz * a[2])) - d) / nn };
        [t * nx + a[0], t * ny + a[1], nz * t + a[2]]
    };
    let distance = |a: [f32; 3], b: [f32; 3]| (((a[1] - b[1]) * (a[1] - b[1]) + (a[0] - b[0]) * (a[0] - b[0])) + (a[2] - b[2]) * (a[2] - b[2])).sqrt();
    let (sum, fallback) = if side_q > side_p { (distance(foot(p), q) + side_p, previous) } else { (distance(foot(q), p) + side_q, next) };
    if sum < 0.0 {
        return fallback;
    }
    let half_focal = length * 0.5;
    let semi_major = sum * 0.5;
    let a2 = semi_major * semi_major;
    let b2 = a2 - half_focal * half_focal;
    if b2 < 0.001 || ZERO_DISTANCE > (ny - 0.0).abs() {
        return fallback;
    }
    let slope = -(nx / ny);
    let intercept = -(d / ny);
    let x = -(((intercept * a2) * slope) / ((slope * slope) * a2 + b2));
    let y = x * slope + intercept;
    inverse_transform_point(&m, [x, y, 0.0])
}

/// Pass 3 (`0x140624900` → `0x1406239C0` per point): the length of the path
/// through `chain` (portal indices, at least two).
fn path_length(portals: &[Prepared], chain: &[usize]) -> f32 {
    let mut points: Vec<[f32; 3]> = chain.iter().map(|&p| portals[p].centroid).collect();
    let n = chain.len();
    for k in 0..n {
        let here = &portals[chain[k]];
        points[k] = if k == 0 {
            here.clamp(portals[chain[1]].project(points[1]))
        } else if k == n - 1 {
            here.clamp(portals[chain[k - 1]].project(points[k - 1]))
        } else {
            let (a, b, plane) = (points[k - 1], points[k + 1], here.plane);
            let (dx, dy, dz) = (b[0] - a[0], b[1] - a[1], b[2] - a[2]);
            let across = ((dx * plane[0]) + (dy * plane[1])) + (dz * plane[2]);
            let t = if across == 0.0 { f32::MAX } else { -((((a[0] * plane[0]) + (a[1] * plane[1])) + (a[2] * plane[2])) - plane[3]) / across };
            let raw = ((dy * dy) + (dx * dx) + (dz * dz)).sqrt();
            let (length, direction) = if ZERO_DISTANCE > raw.abs() {
                (0.0, [dx, dy, dz])
            } else {
                let inverse = 1.0 / raw;
                (raw, [inverse * dx, inverse * dy, inverse * dz])
            };
            let point = if (-0.001..=1.001).contains(&t) || ZERO_DISTANCE > (across - length).abs() {
                let s = length * t;
                [s * direction[0] + a[0], s * direction[1] + a[1], direction[2] * s + a[2]]
            } else {
                same_side_point(a, b, plane, length, direction)
            };
            here.clamp(point)
        };
    }
    let mut total = 0.0f32;
    for pair in points.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        total += (((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1])) + (b[2] - a[2]) * (b[2] - a[2])).sqrt();
    }
    total
}

/// `0x140622D50`: centroid distance.
fn centroid_distance(a: &Prepared, b: &Prepared) -> f32 {
    let (p, q) = (a.centroid, b.centroid);
    (((q[1] - p[1]) * (q[1] - p[1]) + (q[0] - p[0]) * (q[0] - p[0])) + (q[2] - p[2]) * (q[2] - p[2])).sqrt()
}

/// One start portal's search: per portal its distance, predecessor and the
/// start side the path left by (`-1`: none).
struct Search {
    distance: Vec<f32>,
    previous: Vec<u32>,
    side: Vec<i8>,
}

/// Pass 2 from `start` (`0x140624D90`'s relaxation, as Dijkstra).
fn search(portals: &[Prepared], room_portals: &[Vec<u32>], start: usize) -> Search {
    let n = portals.len();
    let mut s = Search { distance: vec![UNREACHED; n], previous: vec![u32::MAX; n], side: vec![-1; n] };
    s.distance[start] = 0.0;
    if portals[start].flags.excluded() {
        return s;
    }
    let mut done = vec![false; n];
    let mut heap = BinaryHeap::new();
    heap.push(Reverse((0.0f32.to_bits(), start as u32)));
    while let Some(Reverse((bits, u))) = heap.pop() {
        let (d, u) = (f32::from_bits(bits), u as usize);
        if done[u] || d > s.distance[u] {
            continue;
        }
        done[u] = true;
        let expands = d < PATH_SEARCH_CUTOFF;
        if !expands {
            continue;
        }
        let here = &portals[u];
        for (side_index, &room) in here.rooms.iter().enumerate() {
            let f = here.flags;
            if f.no_way || (f.one_way && here.rooms[0] == room) || (f.one_way_reversed && here.rooms[1] == room) {
                continue;
            }
            for &v in room_portals.get(usize::from(room)).map(Vec::as_slice).unwrap_or(&[]) {
                let v = v as usize;
                if v == u || done[v] {
                    continue;
                }
                let there = &portals[v];
                let g = there.flags;
                if g.excluded() || (g.one_way && there.rooms[0] == room) || (g.one_way_reversed && there.rooms[1] == room) {
                    continue;
                }
                let candidate = centroid_distance(here, there) + d;
                if s.distance[v] > candidate {
                    s.distance[v] = candidate;
                    s.previous[v] = u as u32;
                    s.side[v] = if u == start { side_index as i8 } else { s.side[u] };
                    heap.push(Reverse((candidate.to_bits(), v as u32)));
                }
            }
        }
    }
    s
}

/// Generate the zone set's audibility row from `input` (Sapien
/// `0x140621610`; see the module docs). Errors name the limit or input
/// that stopped it; nothing panics on data.
pub fn generate(input: &AudibilityInput) -> Result<AudibilityRow, String> {
    let mut bsps: Vec<AudibilityBsp> = input.bsps.clone();
    bsps.sort_by_key(|b| b.index);
    if let Some(b) = bsps.iter().find(|b| b.cluster_portals.len() > MAXIMUM_CLUSTERS_PER_BSP) {
        return Err(format!("BSP {} has {} clusters (at most {MAXIMUM_CLUSTERS_PER_BSP})", b.index, b.cluster_portals.len()));
    }
    let assignment = assign_rooms(&bsps, &input.seam_links);
    let room_count = assignment.masters.len();
    if room_count == 0 {
        return Err("no clusters".to_string());
    }
    if room_count > MAXIMUM_ROOMS {
        return Err(format!("{room_count} rooms (at most {MAXIMUM_ROOMS})"));
    }
    // Zone portal numbering: active BSPs in index order.
    let mut base: HashMap<BspIndex, usize> = HashMap::new();
    let mut portals: Vec<Prepared> = Vec::new();
    for b in &bsps {
        base.insert(b.index, portals.len());
        for (i, p) in b.portals.iter().enumerate() {
            let room = |c: u16| assignment.rooms.get(&ClusterReference { bsp: b.index, cluster: c }).copied();
            let (Some(back), Some(front)) = (room(p.back), room(p.front)) else {
                return Err(format!("BSP {} portal {i} names clusters {} / {} of {}", b.index, p.back, p.front, b.cluster_portals.len()));
            };
            portals.push(Prepared::new(p, [back, front]));
        }
    }
    let n = portals.len();
    if n > MAXIMUM_PORTALS {
        return Err(format!("{n} portals (at most {MAXIMUM_PORTALS})"));
    }
    let by_index: HashMap<BspIndex, &AudibilityBsp> = bsps.iter().map(|b| (b.index, b)).collect();
    // Each room's portal list: its first cluster's and that cluster's
    // seam-connected clusters' portals (duplicates kept, as the native).
    let room_portals: Vec<Vec<u32>> = assignment
        .masters
        .iter()
        .map(|&m| {
            let mut list = Vec::new();
            let links = input.seam_links.get(&m).map(Vec::as_slice).unwrap_or(&[]);
            for c in std::iter::once(m).chain(links.iter().copied()) {
                let (Some(b), Some(&first)) = (by_index.get(&c.bsp), base.get(&c.bsp)) else { continue };
                for &p in b.cluster_portals.get(usize::from(c.cluster)).map(Vec::as_slice).unwrap_or(&[]) {
                    if usize::from(p) < b.portals.len() {
                        list.push((first + usize::from(p)) as u32);
                    }
                }
            }
            list
        })
        .collect();
    let mut rooms_of_portal: Vec<Vec<u16>> = vec![Vec::new(); n];
    for (r, list) in room_portals.iter().enumerate() {
        for &p in list {
            rooms_of_portal[p as usize].push(r as u16);
        }
    }
    // Doors in scenario-BSP then game-portal order; each door's zone portal
    // (an inactive BSP's door has none).
    let span_count = input.scenario_bsp_count.max(input.doors.len()).max(bsps.iter().map(|b| usize::from(b.index) + 1).max().unwrap_or(0));
    let mut door_spans = Vec::with_capacity(span_count);
    let mut door_portals: Vec<Option<usize>> = Vec::new();
    for bsp in 0..span_count {
        let list = input.doors.get(bsp).map(Vec::as_slice).unwrap_or(&[]);
        door_spans.push((door_portals.len() as i32, list.len() as i32));
        let first = BspIndex::try_from(bsp).ok().and_then(|b| Some((*base.get(&b)?, by_index.get(&b)?.portals.len())));
        for &game in list {
            door_portals.push(first.and_then(|(f, count)| usize::try_from(game).ok().filter(|&g| g < count).map(|g| f + g)));
        }
    }
    let door_count = door_portals.len();
    if door_count > MAXIMUM_DOORS {
        return Err(format!("{door_count} doors (at most {MAXIMUM_DOORS})"));
    }
    // A physical portal keeps the last door that maps to it (`0x1407703C0`).
    let mut door_of_portal: HashMap<usize, usize> = HashMap::new();
    for (d, p) in door_portals.iter().enumerate() {
        if let Some(p) = p {
            door_of_portal.insert(*p, d);
        }
    }
    let room_words = room_count.div_ceil(32);
    let mut door_pas = vec![0u32; 2 * door_count * room_words];
    // Per door portal, its distance to every portal.
    let mut door_columns: HashMap<usize, Vec<f32>> = door_portals.iter().flatten().map(|&p| (p, vec![UNREACHED; n])).collect();
    let mut room_distance = vec![UNREACHED; room_count * room_count];
    for start in 0..n {
        let mut s = search(&portals, &room_portals, start);
        // Refine the lengths to the later portals.
        for j in start..n {
            if j == start {
                s.distance[j] = 0.0;
                continue;
            }
            if s.distance[j] < UNREACHED {
                let mut chain = vec![j];
                let mut at = s.previous[j];
                while at != u32::MAX && chain.len() <= n {
                    chain.push(at as usize);
                    at = s.previous[at as usize];
                }
                chain.reverse();
                s.distance[j] = path_length(&portals, &chain);
            }
        }
        for j in start..n {
            let value = s.distance[j];
            if value < UNREACHED {
                for &a in &rooms_of_portal[start] {
                    for &b in &rooms_of_portal[j] {
                        if a != b {
                            let (i, k) = (usize::from(a.min(b)), usize::from(a.max(b)));
                            let slot = &mut room_distance[i * room_count + k];
                            *slot = value.min(*slot);
                        }
                    }
                }
            }
        }
        for (&door_portal, column) in door_columns.iter_mut() {
            if start <= door_portal {
                column[start] = s.distance[door_portal];
            }
            if start == door_portal {
                column[start..].copy_from_slice(&s.distance[start..]);
            }
        }
        // Pass 6: the door's side masks from this search.
        if portals[start].flags.door
            && let Some(&d) = door_of_portal.get(&start)
        {
            let mut tag = vec![0i8; room_count];
            let mut conflicted = vec![false; room_count];
            for j in 0..n {
                let reached = s.distance[j] < UNREACHED;
                if j == start || !reached || s.side[j] < 0 {
                    continue;
                }
                let mark = if s.side[j] == 0 { 1 } else { -1 };
                for &room in &portals[j].rooms {
                    let r = usize::from(room);
                    if tag[r] == 0 {
                        tag[r] = mark;
                    } else if tag[r] != mark {
                        conflicted[r] = true;
                    }
                }
            }
            for r in 0..room_count {
                if conflicted[r] || tag[r] == 0 {
                    continue;
                }
                let row = 2 * d + usize::from(tag[r] < 0);
                door_pas[row * room_words + r / 32] |= 1 << (r % 32);
            }
        }
    }
    // Passes 4 and 5.
    let pairs: Vec<f32> = (0..room_count).flat_map(|i| ((i + 1)..room_count).map(move |j| (i, j))).map(|(i, j)| room_distance[i * room_count + j]).collect();
    let bounds = distance_bounds(pairs.iter().copied());
    let distances: Vec<u8> = pairs.iter().map(|&d| encode_distance(d, bounds)).collect();
    // Pass 7.
    let door_words = door_count.div_ceil(32);
    let mut room_door_pas = vec![0u32; room_count * door_words];
    for (r, list) in room_portals.iter().enumerate() {
        for (d, door_portal) in door_portals.iter().enumerate() {
            let Some(column) = door_portal.and_then(|p| door_columns.get(&p)) else { continue };
            let in_mask = |side: usize| door_pas[(2 * d + side) * room_words + r / 32] & (1 << (r % 32)) != 0;
            if list.iter().any(|&p| column[p as usize] < DOOR_CANDIDATE_DISTANCE) && (in_mask(0) || in_mask(1)) {
                room_door_pas[r * door_words + d / 32] |= 1 << (d % 32);
            }
        }
    }
    // `bsp cluster to room bounds` (`0x140623350`): per scenario BSP, the
    // running first index and its cluster count when active.
    let mut room_spans = Vec::with_capacity(span_count);
    let mut room_indices = Vec::new();
    for bsp in 0..span_count {
        let first = room_indices.len() as i32;
        if let Some(b) = BspIndex::try_from(bsp).ok().and_then(|b| by_index.get(&b)) {
            for c in 0..b.cluster_portals.len() {
                let room = assignment.rooms.get(&ClusterReference { bsp: b.index, cluster: c as u16 }).map_or(-1, |&r| r as i16);
                room_indices.push(room);
            }
        }
        room_spans.push((first, room_indices.len() as i32 - first));
    }
    Ok(AudibilityRow { room_count, door_count, distance_bounds: bounds, distances, door_pas, room_door_pas, door_spans, room_spans, room_indices })
}

/// The generator's input from a prepared level: the active BSPs' portal
/// graph (`level.portals`), the `no one can hear through this` bit read by
/// name from each structure tag (the portal graph keeps the other four
/// flags), the seams, and the active zone set's door lists through its PVS
/// index. Notes say what could not be read.
pub fn input_from_level(level: &Level, tags: Option<&BackendTags>) -> (AudibilityInput, Vec<String>) {
    let mut notes = Vec::new();
    let mut input = AudibilityInput { scenario_bsp_count: level.scenario.bsps.len(), ..AudibilityInput::default() };
    let mut graphs: Vec<_> = level.portals.bsps.iter().filter(|g| level.active.contains(g.index)).collect();
    graphs.sort_by_key(|g| g.index);
    for g in graphs {
        let hearing: Vec<bool> = match (tags, level.scenario.bsps.get(usize::from(g.index)).and_then(|s| s.structure.as_ref())) {
            (Some(tags), Some(reference)) => match tags.read_reference(reference) {
                Ok(tag) => elements_of(&tag.root(), "cluster portals").iter().map(|p| has_flag(p, "flags", "no one can hear through this")).collect(),
                Err(e) => {
                    notes.push(format!("InputUnavailable: BSP {}: structure did not read ({e:?}); `no one can hear through this` taken as clear", g.index));
                    Vec::new()
                }
            },
            _ => Vec::new(),
        };
        if !hearing.is_empty() && hearing.len() != g.portals.len() {
            notes.push(format!("InputUnavailable: BSP {}: {} tag portals for {} graph portals; `no one can hear through this` taken as clear", g.index, hearing.len(), g.portals.len()));
        }
        let portals = g
            .portals
            .iter()
            .enumerate()
            .map(|(i, p)| AudibilityPortal {
                back: p.back,
                front: p.front,
                plane: [p.plane.i, p.plane.j, p.plane.k, p.plane.d],
                centroid: [p.centroid.x, p.centroid.y, p.centroid.z],
                vertices: p.vertices.iter().map(|v| [v.x, v.y, v.z]).collect(),
                flags: AudibilityPortalFlags {
                    one_way: p.flags.one_way,
                    door: p.flags.door,
                    no_way: p.flags.no_way,
                    one_way_reversed: p.flags.one_way_reversed,
                    no_one_can_hear: hearing.len() == g.portals.len() && hearing[i],
                },
            })
            .collect();
        let cluster_portals: Vec<Vec<u16>> = g.clusters.iter().map(|c| c.portals.clone()).collect();
        for c in 0..cluster_portals.len() {
            let Ok(cluster) = u16::try_from(c) else { break };
            let me = ClusterReference { bsp: g.index, cluster };
            let links = level.portals.seams.connected_cluster_references(me, false);
            if !links.is_empty() {
                input.seam_links.insert(me, links);
            }
        }
        input.bsps.push(AudibilityBsp { index: g.index, cluster_portals, portals });
    }
    if let BspSelection::ZoneSet(set) = level.selection
        && let Some(pvs) = level.scenario.zone_sets.get(usize::from(set)).and_then(|z| z.pvs_index).and_then(|i| level.scenario.zone_set_pvs.get(usize::from(i)))
    {
        input.doors = pvs.portal_device_map.iter().map(|m| m.game_portal_to_portal.clone()).collect();
    }
    (input, notes)
}

/// [`input_from_level`] then [`generate`].
pub fn generate_for_level(level: &Level, tags: Option<&BackendTags>) -> (Result<AudibilityRow, String>, Vec<String>) {
    let (input, notes) = input_from_level(level, tags);
    (generate(&input), notes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A square portal of half-size 2 in the plane `x = at`, facing +x.
    fn portal(at: f32, back: u16, front: u16) -> AudibilityPortal {
        AudibilityPortal {
            back,
            front,
            plane: [1.0, 0.0, 0.0, at],
            centroid: [at, 0.0, 0.0],
            vertices: vec![[at, -2.0, -2.0], [at, 2.0, -2.0], [at, 2.0, 2.0], [at, -2.0, 2.0]],
            flags: AudibilityPortalFlags::default(),
        }
    }

    /// Four clusters in a row, portal `k` between clusters `k` and `k + 1`
    /// at `x = 10(k + 1)`.
    fn corridor() -> AudibilityBsp {
        AudibilityBsp {
            index: 0,
            cluster_portals: vec![vec![0], vec![0, 1], vec![1, 2], vec![2]],
            portals: vec![portal(10.0, 0, 1), portal(20.0, 1, 2), portal(30.0, 2, 3)],
        }
    }

    #[test]
    fn pair_index_formula() {
        // i*N − i(i+1)/2 + j − i − 1, swapped inputs, no diagonal.
        let n = 7;
        let mut expected = 0;
        for i in 0..n {
            for j in (i + 1)..n {
                assert_eq!(pair_index(n, i, j), Some(expected));
                assert_eq!(pair_index(n, j, i), Some(expected));
                assert_eq!(pair_index(n, i, j), Some(i * n - i * (i + 1) / 2 + j - i - 1));
                expected += 1;
            }
            assert_eq!(pair_index(n, i, i), None);
        }
        assert_eq!(expected, n * (n - 1) / 2);
        assert_eq!(pair_index(n, 0, 7), None);
    }

    #[test]
    fn code_mapping() {
        let bounds = (10.0, 263.0);
        assert_eq!(encode_distance(0.0, bounds), 0);
        assert_eq!(encode_distance(0.00009, bounds), 0);
        assert_eq!(encode_distance(256.0, bounds), 255);
        assert_eq!(encode_distance(f32::MAX, bounds), 255);
        // 1 + round(253 · clamp((d − lo)/(hi − lo), 0, 1)).
        assert_eq!(encode_distance(10.0, bounds), 1);
        assert_eq!(encode_distance(11.0, bounds), 2);
        assert_eq!(encode_distance(11.4, bounds), 2);
        assert_eq!(encode_distance(11.6, bounds), 3);
        assert_eq!(encode_distance(5.0, bounds), 1, "below the lower bound clamps to 0");
        assert_eq!(encode_distance(255.0, (10.0, 100.0)), 254, "above the upper bound clamps to 1");
        // Degenerate bounds: below lo → 1, otherwise 254.
        assert_eq!(encode_distance(4.0, (5.0, 5.0)), 1);
        assert_eq!(encode_distance(5.0, (5.0, 5.0)), 254);
    }

    #[test]
    fn bounds_are_strict() {
        assert_eq!(distance_bounds([0.0, 0.001, 0.0011, 50.0, 255.9, 256.0, f32::MAX]), (0.0011, 255.9));
        assert_eq!(distance_bounds([0.0, 256.0]), (f32::MAX, 0.0));
    }

    #[test]
    fn corridor_distances_and_codes() {
        let input = AudibilityInput { scenario_bsp_count: 1, bsps: vec![corridor()], ..AudibilityInput::default() };
        let row = generate(&input).unwrap();
        assert_eq!(row.room_count, 4);
        assert_eq!(row.room_indices, vec![0, 1, 2, 3]);
        assert_eq!(row.room_spans, vec![(0, 4)]);
        // Shared portals are zero; one and two portal steps are 10 and 20.
        assert_eq!(row.distance_bounds, (10.0, 20.0));
        let code = |a, b| row.distances[pair_index(4, a, b).unwrap()];
        assert_eq!(code(0, 1), 0);
        assert_eq!(code(1, 2), 0);
        assert_eq!(code(2, 3), 0);
        assert_eq!(code(0, 2), 1);
        assert_eq!(code(1, 3), 1);
        assert_eq!(code(0, 3), 254);
        // The obstruction reader decodes what this wrote.
        assert_eq!(row.distance(0, 2), Some(10.0));
        assert_eq!(row.distance(0, 3), Some(20.0));
    }

    #[test]
    fn excluded_portal_is_unreachable_but_shared_rooms_stay_zero() {
        let mut bsp = corridor();
        bsp.portals[1].flags.no_one_can_hear = true;
        let input = AudibilityInput { scenario_bsp_count: 1, bsps: vec![bsp], ..AudibilityInput::default() };
        let row = generate(&input).unwrap();
        let code = |a, b| row.distances[pair_index(4, a, b).unwrap()];
        assert_eq!(code(1, 2), 0, "the excluded portal still joins its own rooms");
        assert_eq!(code(0, 2), 255);
        assert_eq!(code(1, 3), 255);
        assert_eq!(code(0, 3), 255);
    }

    #[test]
    fn door_masks_and_candidates() {
        // Door on portal 0 (back room 0, front room 1).
        let mut bsp = corridor();
        bsp.portals[0].flags.door = true;
        let input = AudibilityInput { scenario_bsp_count: 1, bsps: vec![bsp], doors: vec![vec![0]], ..AudibilityInput::default() };
        let row = generate(&input).unwrap();
        assert_eq!(row.door_count, 1);
        assert_eq!(row.door_spans, vec![(0, 1)]);
        assert_eq!(row.door_game_portal(0), Some((0, 0)));
        // Side 0 (room 0) reaches nothing but the door: empty. Side 1 reaches
        // portals 1 and 2: rooms 1, 2, 3.
        assert_eq!(row.door_pas, vec![0, 0b1110]);
        // Room 0 is at distance 0 but on neither side; room 1 holds the door
        // portal; room 2's portal 1 is 10 away; room 3's nearest portal is
        // 20 away (not below 20).
        let listed: Vec<bool> = (0..4).map(|r| row.room_lists_door(r, 0)).collect();
        assert_eq!(listed, vec![false, true, true, false]);
    }

    #[test]
    fn room_reached_from_both_sides_is_dropped() {
        // A ring: 0 –p0(door)– 1 –p1– 2 –p2– 0. Side 0 reaches p2 (rooms 2,
        // 0), side 1 reaches p1 (rooms 1, 2): room 2 is marked from both
        // sides and dropped; p1 → p2 ties p0 → p2 and does not replace it.
        let bsp = AudibilityBsp {
            index: 0,
            cluster_portals: vec![vec![0, 2], vec![0, 1], vec![1, 2]],
            portals: vec![
                AudibilityPortal { flags: AudibilityPortalFlags { door: true, ..Default::default() }, ..portal(10.0, 0, 1) },
                portal(20.0, 1, 2),
                portal(30.0, 2, 0),
            ],
        };
        let input = AudibilityInput { scenario_bsp_count: 1, bsps: vec![bsp], doors: vec![vec![0]], ..AudibilityInput::default() };
        let row = generate(&input).unwrap();
        assert_eq!(row.door_pas, vec![0b001, 0b010]);
        // Room 2's portal 1 is 10 from the door, but room 2 is on neither
        // side: not a candidate.
        let listed: Vec<bool> = (0..3).map(|r| row.room_lists_door(r, 0)).collect();
        assert_eq!(listed, vec![true, true, false]);
    }

    #[test]
    fn seam_merge() {
        let a = AudibilityBsp { index: 0, cluster_portals: vec![vec![], vec![]], portals: vec![] };
        let b = AudibilityBsp { index: 1, cluster_portals: vec![vec![0], vec![0], vec![]], portals: vec![portal(10.0, 0, 1)] };
        let c = |bsp, cluster| ClusterReference { bsp, cluster };
        let mut seam_links = HashMap::new();
        seam_links.insert(c(0, 1), vec![c(1, 1)]);
        seam_links.insert(c(1, 1), vec![c(0, 1)]);
        // BSP 2 is not active: its span is empty.
        let input = AudibilityInput { scenario_bsp_count: 3, bsps: vec![b, a], seam_links, doors: vec![] };
        let row = generate(&input).unwrap();
        // (0,1) has a later partner: new room 1. (1,1)'s partner is earlier:
        // it joins room 1 (030_outskirts `ab`: `[0,1]`, `[2,3,4,5,6,1]`).
        assert_eq!(row.room_count, 4);
        assert_eq!(row.room_indices, vec![0, 1, 2, 1, 3]);
        assert_eq!(row.room_spans, vec![(0, 2), (2, 3), (5, 0)]);
        // Room 1's portal list includes BSP 1 cluster 1's portal, shared
        // with room 2.
        assert_eq!(row.distances[pair_index(4, 1, 2).unwrap()], 0);
        // Room 0 has no portals: unreachable from everything.
        assert!((1..4).all(|r| row.distances[pair_index(4, 0, r).unwrap()] == 255));
    }

    #[test]
    fn last_seam_partner_decides() {
        let c = |bsp, cluster| ClusterReference { bsp, cluster };
        let bsps = vec![
            AudibilityBsp { index: 0, cluster_portals: vec![vec![]], portals: vec![] },
            AudibilityBsp { index: 1, cluster_portals: vec![vec![]], portals: vec![] },
            AudibilityBsp { index: 2, cluster_portals: vec![vec![]], portals: vec![] },
        ];
        let mut links = HashMap::new();
        // BSP 1's cluster lists an earlier then a later partner: the later
        // one is last, so it opens its own room.
        links.insert(c(1, 0), vec![c(0, 0), c(2, 0)]);
        links.insert(c(2, 0), vec![c(1, 0)]);
        let rooms = assign_rooms(&bsps, &links);
        assert_eq!(rooms.rooms[&c(0, 0)], 0);
        assert_eq!(rooms.rooms[&c(1, 0)], 1);
        assert_eq!(rooms.rooms[&c(2, 0)], 1);
        assert_eq!(rooms.masters, vec![c(0, 0), c(1, 0)]);
    }

    #[test]
    fn clamp_moves_outside_points_onto_the_edge() {
        let p = Prepared::new(&portal(10.0, 0, 1), [0, 1]);
        assert_eq!(p.clamp([12.0, 1.0, -1.0]), [10.0, 1.0, -1.0], "inside: projected only");
        assert_eq!(p.clamp([10.0, 5.0, 0.0]), [10.0, 2.0, 0.0], "outside: onto the crossed edge");
    }

    #[test]
    fn same_side_path_bends_at_the_portal() {
        // Three portals; the middle one is offset so both neighbors' points
        // lie on one side of its plane. The bend goes through the middle
        // portal and is at least the straight-line distance.
        let a = portal(0.0, 0, 1);
        let mut middle = portal(5.0, 1, 2);
        middle.plane = [0.0, 1.0, 0.0, 10.0];
        middle.centroid = [5.0, 10.0, 0.0];
        middle.vertices = vec![[3.0, 10.0, -2.0], [7.0, 10.0, -2.0], [7.0, 10.0, 2.0], [3.0, 10.0, 2.0]];
        let c = portal(10.0, 2, 3);
        let portals: Vec<Prepared> = [a, middle, c].iter().map(|p| Prepared::new(p, [0, 0])).collect();
        let length = path_length(&portals, &[0, 1, 2]);
        assert!(length.is_finite() && length >= 10.0, "{length}");
    }
}
