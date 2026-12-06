//! Vertex welding, as `tool.exe` does it.
//!
//! A JMS stores an unshared triangle soup: every triangle carries three
//! fresh vertices, so a cube arrives as 36 vertices rather than 8.
//! `tool.exe` welds them, and welding is not an optimisation here: it
//! decides the vertex count, which decides whether a mesh fits inside
//! the 65,535 vertices a mesh can index.
//!
//! [`weld`] is a port of Halo 3 MCC tool's
//! `connected_geometry_point_welder.cpp` (`sub_14012E3C0` and what it
//! calls), followed by the vertex stage. Addresses below are that binary's.
//!
//! # What goes in
//!
//! Tool splits the JMS into sections *before* welding, and a JMS vertex
//! used by two sections is copied once per section (`sub_14010C4E0`,
//! "copying vertices"). Each copy then gets a point of its own
//! (`sub_140111350`), so the welder starts with points and vertices 1:1
//! and no point shared by two sections. [`WeldInput`] takes geometry in
//! that shape: the caller makes the per-section copies, and
//! [`crate::render_import`] does.
//!
//! A point is a position, a skin binding (four nodes and weights) and the
//! list of vertices on it. Its binding starts canonical: an influence
//! with a weight outside `(0, 1]` or a node outside the model is dropped,
//! the four are bubble-sorted heaviest first, and a point left with none
//! is bound to node 0 at full weight.
//!
//! # Stage 1: the point welder
//!
//! The point welder merges *points*; normals, texcoords and materials are
//! never compared at this stage. The driver (`sub_140104130`) calls it
//! once over every point, then once more per section at 70% of both
//! position tolerances, but **only for instanced-geometry sections**
//! (`0x140104454`). An ordinary render model has none, so the second call
//! never runs for one.
//!
//! One call has one or two stages: two when the precise and coarse
//! tolerances differ, one when they are equal. Stage 0 welds at the
//! precise tolerance and **runs only if some admitted point is precise**
//! (`sub_14012D2A0`), in which case it welds every admitted point; stage
//! 1 welds the non-precise points at the coarse tolerance. So with equal
//! tolerances and no precise material nothing welds at all.
//!
//! Each stage repeats **passes until one welds nothing**. A pass
//!
//! 1. sorts the admitted points into slabs along x, then y, then z, each
//!    slab narrower than the tolerance, and sorts them by `(z, y, x)` slab
//!    with Bungie's unstable quicksort (`qsort_elements`, ported here);
//! 2. finds each point's *neighbourhood*: the connected group of points
//!    reachable through pairs closer than the tolerance whose skin
//!    bindings agree to within the node-weight tolerance. The group's
//!    first point in that sort order is its survivor;
//! 3. moves the survivor to the f32 mean of the group's positions, blends
//!    the group's skin weights onto it (summed per node, heaviest four,
//!    normalised), and merges the others into it one by one.
//!
//! Merging a point into another **destroys every triangle with corners on
//! both**, destroys any vertex left with no triangle, and deletes a point
//! left with no vertex. After each pass the survivors are compacted in
//! their original order and each point's binding is reset to what its
//! sections' classifications allow (`sub_140104990`).
//!
//! The ten passes are shared by both stages of a call, and a pass that
//! welds nothing does not use one up. Still welding on the tenth is
//! tool's "unable to weld points" fatal error, which fails the import;
//! [`weld`] returns [`WeldError::NotConverged`].
//!
//! # Stage 2: the vertex welder
//!
//! The vertex welder then merges *within each point*, and only there:
//! position is never compared again because it is implied. Two vertices
//! of one point merge when
//!
//! * every texture coordinate agrees to better than its tolerance, under
//!   the **Chebyshev** (L∞) metric, strictly less than; and
//! * their normals are within an **angle**, not a per-component epsilon.
//!
//! Nothing is averaged. The survivor keeps its own texcoords and normal
//! verbatim; it takes its point's position and skin binding. Each point's
//! vertices are taken in the order the point welder left them (its own,
//! then each merged point's, in merge order).
//!
//! The predicate is `sub_1401358A0` at `0x140135ACE`: three `mulss` and
//! two `addss`, a plain dot product, clamped to [-1, 1] and compared with
//! the stored `cos(tolerance)`. No `sqrtss`, so tool does not normalise
//! in the test; [`weld`] normalises on the way in instead, which tool
//! gets for free because what reaches its welder already is unit.
//!
//! # Tolerances
//!
//! The values `import_render_model` passes, as recovered from the
//! binary:
//!
//! | tolerance | value |
//! |---|---|
//! | precise position | `1/32768` = 3.0517578e-05 |
//! | coarse position | `clamp(bbox_extent/512, 1/16384, 1/1024)`, or the precise one when the importer's `0x20` flag is set |
//! | node weight | `1/64` |
//! | texcoord 0 and 1 | `1/1024` = 0.0009765625 |
//! | texcoord 2 and 3 | 0.0, always: the driver only fills the first two |
//! | normal | 1.0 degree |
//!
//! A zero tolerance is floored at `FLT_MIN`, so it means "exactly equal",
//! for positions and for skin weights alike.
//!
//! # Which materials are precise
//!
//! A JMS material *name*'s leading and trailing symbol runs become a
//! bitmask, bit *i* being the *i*th entry of the 25-byte table at
//! `.rdata 0x140FBA568` (`sub_14010FDA0`), stored at
//! `import_material+36`. `sub_14010E0F0` maps that onto
//! `connected_material.flags`, and the precise bit falls out of its tail:
//!
//! ```c
//! v33 = v15 | 8;
//! if ((a3 & 0x2000) == 0) v33 = v15;
//! ```
//!
//! Symbol bit 13 is table index 13, `0x29`, which is **`)`**. So a
//! material named `flood_fronds)!%` is precise, and one named `foo)bar`
//! is not: the symbols have to be a run at one end.
//! [`crate::jms_split::material_is_precise`] implements it, and
//! `render_import` marks every corner of a precise material's triangles,
//! as `sub_1400FE9E0` does.
//!
//! **No weld makes a tag invalid.** Any correct weld produces valid
//! geometry; the count only decides how close to the 65,535-per-mesh
//! limit a mesh lands.

use crate::math::{RealPoint2d, RealPoint3d, RealVector3d};
use crate::sort::{qsort_elements, qsort_elements_by_key};

/// `1/32768`, the tightest position tolerance `import_render_model` uses.
pub const PRECISE_POSITION_TOLERANCE: f32 = 3.0517578e-05;
/// `1/1024`, the texcoord tolerance for channels 0 and 1.
pub const TEXCOORD_TOLERANCE: f32 = 0.0009765625;
/// Degrees. Normals further apart than this do not weld.
pub const NORMAL_TOLERANCE_DEGREES: f32 = 1.0;
/// `1/64`, the skin-weight tolerance `import_render_model` passes.
pub const NODE_WEIGHT_TOLERANCE: f32 = 0.015625;
/// Passes one point-welder call may take before tool gives up
/// (`connected_geometry_point_welder.cpp:169`).
pub const MAX_WELD_PASSES: u32 = 10;

/// `FLT_MIN`, the floor tool puts under every tolerance.
const FLT_MIN: f32 = f32::MIN_POSITIVE;
/// `0.7f` (`0x3F333333`, `dword_14144C2F0`): the per-section call's
/// share of both position tolerances.
const SECTION_TOLERANCE_SCALE: f32 = 0.7;
/// The lightest weight the skin blend keeps (`0.000099999997f`).
const BLEND_MIN_WEIGHT: f32 = 0.000_1;

/// The coarse position tolerance for a model of this extent.
///
/// `clamp(max_extent/512, 1/16384, 1/1024)`, read off `0x1400D5470`
/// (`fmaxf(extent * 0.001953125, 0.000061035156)` then capped at
/// `0.0009765625`). Tool skips this and uses the precise tolerance for
/// both stages when the importer's `0x20` flag is set.
pub fn coarse_position_tolerance(bbox_extent: f32) -> f32 {
    (bbox_extent / 512.0).clamp(1.0 / 16384.0, 1.0 / 1024.0)
}

/// How aggressively to weld.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeldTolerances {
    /// Tool's *precise* position tolerance: stage 0 welds at it, when
    /// some point is precise.
    pub position: f32,
    /// The *coarse* position tolerance, stage 1's. Points from a material
    /// with the precise flag sit this stage out, and when it equals
    /// [`Self::position`] there is no stage 1 at all.
    ///
    /// `import_render_model` passes `clamp(max_extent/512, 1/16384,
    /// 1/1024)`, or the precise tolerance itself when its flag `0x20` is
    /// set: see [`coarse_position_tolerance`].
    pub coarse_position: f32,
    /// Per-channel texcoord tolerance, Chebyshev. Channels 2 and 3 are
    /// 0.0 in every shipped import path.
    pub texcoord: [f32; 4],
    /// Maximum angle between normals, in degrees.
    pub normal_degrees: f32,
    /// Two points only merge if their skin weights also agree to within
    /// this. `import_render_model` passes 1/64. Zero means the weights
    /// must match exactly.
    pub node_weight: f32,
}

impl WeldTolerances {
    /// What `import_render_model` passes, for a model of the given
    /// extent.
    ///
    /// Read out of `0x1400D5470`: the precise tolerance is always
    /// 1/32768, and the coarse one scales with the model but is clamped
    /// at both ends, so a tiny prop and a dropship weld comparably.
    ///
    /// ```text
    /// precise = 1/32768
    /// coarse  = precise
    /// if ((flags & 0x20) == 0)
    ///     coarse = clamp(max_extent/512, 1/16384, 1/1024)
    /// ```
    pub fn for_render_model(bbox_extent: f32) -> Self {
        Self { coarse_position: coarse_position_tolerance(bbox_extent), ..Self::precise() }
    }

    /// Both position tolerances at 1/32768: what `import_render_model`
    /// passes with its `0x20` flag set.
    ///
    /// That is a single stage, the precise one, so only geometry with
    /// some precise point welds at all (see the module docs).
    pub fn precise() -> Self {
        Self {
            position: PRECISE_POSITION_TOLERANCE,
            coarse_position: PRECISE_POSITION_TOLERANCE,
            texcoord: [TEXCOORD_TOLERANCE, TEXCOORD_TOLERANCE, 0.0, 0.0],
            normal_degrees: NORMAL_TOLERANCE_DEGREES,
            node_weight: NODE_WEIGHT_TOLERANCE,
        }
    }
}

/// One vertex as it goes into the welder.
#[derive(Debug, Clone, PartialEq)]
pub struct WeldVertex {
    pub position: RealPoint3d,
    pub normal: RealVector3d,
    pub texcoords: Vec<RealPoint2d>,
    /// `(node index, weight)`, at most four read. The welder makes them
    /// canonical as tool does (see the module docs); on the way out a
    /// vertex carries its point's final binding.
    pub influences: Vec<(i16, f32)>,
    pub color: Option<RealPoint3d>,
}

/// A section's geometry classification, which bounds how many nodes its
/// points may be bound to (`sub_140104990`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Classification {
    /// No skinning: a point keeps no node at all.
    World,
    /// Bound to the section's [`WeldSection::rigid_node`].
    Rigid,
    /// Bound to the node each triangle names
    /// ([`WeldInput::triangle_nodes`]).
    RigidBoned,
    /// Up to four nodes; the welder leaves the binding alone.
    #[default]
    Skinned,
}

/// What the welder needs to know about one section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeldSection {
    /// The instanced mesh definition the section came from, or -1 for
    /// ordinary geometry. Only sections with one get the second,
    /// per-section welder call.
    pub instance_index: i32,
    pub classification: Classification,
    /// The node a [`Classification::Rigid`] section is bound to, or -1.
    pub rigid_node: i32,
}

impl Default for WeldSection {
    fn default() -> Self {
        Self { instance_index: -1, classification: Classification::Skinned, rigid_node: -1 }
    }
}

/// The geometry to weld.
///
/// Vertices are one per section use: a vertex two sections share is
/// given twice, as tool copies it, and every triangle's three vertices
/// belong to the triangle's section.
#[derive(Debug, Clone, Copy)]
pub struct WeldInput<'a> {
    pub vertices: &'a [WeldVertex],
    /// Corners, as indices into [`Self::vertices`].
    pub triangles: &'a [[u32; 3]],
    /// Each vertex's index into [`Self::sections`]. Empty puts every
    /// vertex in section 0.
    pub vertex_sections: &'a [u32],
    /// Empty means one ordinary, skinned section.
    pub sections: &'a [WeldSection],
    /// Vertices whose material carries the precise flag. Missing entries
    /// are not precise.
    pub precise: &'a [bool],
    /// Each triangle's node, read by [`Classification::RigidBoned`]
    /// sections only. Missing entries are -1.
    pub triangle_nodes: &'a [i32],
    /// How many nodes the model has. An influence on a node outside it
    /// is dropped.
    pub node_count: i32,
}

impl<'a> WeldInput<'a> {
    /// One ordinary skinned section, nothing precise, and a node count
    /// that admits every node the vertices name.
    pub fn new(vertices: &'a [WeldVertex], triangles: &'a [[u32; 3]]) -> Self {
        let node_count = vertices
            .iter()
            .flat_map(|v| v.influences.iter().take(4))
            .map(|&(node, _)| i32::from(node) + 1)
            .max()
            .unwrap_or(0);
        Self {
            vertices,
            triangles,
            vertex_sections: &[],
            sections: &[],
            precise: &[],
            triangle_nodes: &[],
            node_count,
        }
    }
}

/// Why welding failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeldError {
    /// Points were still welding on the last of the
    /// [`MAX_WELD_PASSES`]: tool's "unable to weld points", which aborts
    /// its import.
    NotConverged { passes: u32 },
    /// A triangle names a vertex past the end of the list.
    BadVertexIndex { triangle: usize, index: u32 },
    /// A vertex names a section past the end of the list.
    BadSection { vertex: usize, section: u32 },
    /// A triangle's corners are in different sections. Give a vertex two
    /// sections use once per section.
    MixedSections { triangle: usize },
}

impl std::fmt::Display for WeldError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotConverged { passes } => write!(
                f,
                "unable to weld points: points still not welded after the maximum number of \
                 passes ({passes})"
            ),
            Self::BadVertexIndex { triangle, index } => {
                write!(f, "triangle {triangle} names vertex {index}, which does not exist")
            }
            Self::BadSection { vertex, section } => {
                write!(f, "vertex {vertex} names section {section}, which does not exist")
            }
            Self::MixedSections { triangle } => {
                write!(f, "triangle {triangle} has corners in more than one section")
            }
        }
    }
}

impl std::error::Error for WeldError {}

/// What the welder produced.
#[derive(Debug, Clone, PartialEq)]
pub struct Welded {
    /// The surviving vertices, point by point, each point's in the order
    /// the point welder left them.
    pub vertices: Vec<WeldVertex>,
    /// For each input vertex, the index of its survivor, or `u32::MAX`
    /// for a vertex the point welder destroyed (every triangle it was a
    /// corner of collapsed).
    pub remap: Vec<u32>,
    /// For each input triangle, its corners in [`Self::vertices`], or
    /// `None` when welding collapsed it.
    pub triangles: Vec<Option<[u32; 3]>>,
    /// For each surviving vertex, the *point* it belongs to. Vertices
    /// sharing a point share a position exactly.
    pub point_of: Vec<u32>,
    /// How many distinct points survived.
    pub points: usize,
}

impl Welded {
    /// The triangles that survived, in input order.
    pub fn kept_triangles(&self) -> impl Iterator<Item = (usize, [u32; 3])> + '_ {
        self.triangles.iter().enumerate().filter_map(|(i, t)| t.map(|t| (i, t)))
    }
}

/// Weld `input` as tool does: the point welder (every point, then each
/// instanced section at 70%), then the vertex welder within each point.
pub fn weld(input: &WeldInput<'_>, tol: &WeldTolerances) -> Result<Welded, WeldError> {
    let mut geometry = Geometry::new(input)?;

    // `sub_140104130`: one call over every point, then one per instanced
    // section, in index order, until one fails.
    let mut ok = geometry.weld_points(None, tol.position, tol.coarse_position, tol.node_weight);
    for section in 0..geometry.sections.len() {
        if !ok {
            break;
        }
        // 0x140104454: `cmp [section+21Ch], -1`.
        if geometry.sections[section].instance_index != -1 {
            ok = geometry.weld_points(
                Some(section as i32),
                tol.position * SECTION_TOLERANCE_SCALE,
                tol.coarse_position * SECTION_TOLERANCE_SCALE,
                tol.node_weight,
            );
        }
    }
    if !ok {
        return Err(WeldError::NotConverged { passes: MAX_WELD_PASSES });
    }
    Ok(geometry.weld_vertices(input, tol))
}

/// Whether two vertices of one point are the same vertex: Chebyshev on
/// each texcoord channel, an angle on the normal, and nothing else.
/// Position is not compared; it is implied by the shared point.
fn same_vertex(a: &WeldVertex, b: &WeldVertex, tol: &WeldTolerances, cos_limit: f32) -> bool {
    let channels = a.texcoords.len().max(b.texcoords.len());
    for k in 0..channels {
        let t = *tol.texcoord.get(k).unwrap_or(&0.0);
        let zero = RealPoint2d { x: 0.0, y: 0.0 };
        let ua = a.texcoords.get(k).copied().unwrap_or(zero);
        let ub = b.texcoords.get(k).copied().unwrap_or(zero);
        let du = (ua.x - ub.x).abs();
        let dv = (ua.y - ub.y).abs();
        // A zero tolerance means exact equality, which is what channels
        // 2 and 3 always get.
        if du.max(dv) >= t.max(FLT_MIN) {
            return false;
        }
    }
    // A limit of -1 (180 degrees, which is how the collision importer
    // says "never split on normals") would still refuse exactly opposite
    // normals under the strict `>`, leaving the two back-to-back faces of
    // a two-sided plane on separate vertices whose edges never pair. At
    // -1 every pair of normals is compatible.
    if cos_limit <= -1.0 {
        return true;
    }
    let d = a.normal.dot(b.normal);
    d.clamp(-1.0, 1.0) > cos_limit
}

/// A JMS influence list as a point's binding (`sub_1401141A0`): an
/// influence with a weight outside `(0, 1]` or a node outside
/// `0..node_count` becomes `(-1, 0)`, the four are bubble-sorted
/// heaviest first, and no influence left binds node 0 at full weight.
fn canonical_skin(influences: &[(i16, f32)], node_count: i32) -> ([i32; 4], [f32; 4]) {
    let mut node = [-1i32; 4];
    let mut weight = [0.0f32; 4];
    for (k, &(n, w)) in influences.iter().take(4).enumerate() {
        let n = i32::from(n);
        // The binary's test, so a NaN weight passes it as it does there.
        if !(w <= 0.0 || w > 1.0 || n < 0 || n >= node_count) {
            node[k] = n;
            weight[k] = w;
        }
    }
    for last in (0..4).rev() {
        for k in 0..last {
            if weight[k + 1] > weight[k] {
                weight.swap(k, k + 1);
                node.swap(k, k + 1);
            }
        }
    }
    if node[0] == -1 {
        node[0] = 0;
        weight[0] = 1.0;
    }
    (node, weight)
}

/// Whether two skin bindings may share a point: `sub_1400FE3D0`, as the
/// binary has it.
///
/// Each side's distinct valid nodes are taken in *descending* order and
/// the two lists walked together, the side with the *smaller* node
/// advancing (so a node both name can be checked as two one-sided
/// entries when the lists are out of step). A one-sided weight must be
/// within `tolerance` of zero, a shared one within `tolerance` of the
/// other side's.
fn skinning_compatible(
    a: (&[i32; 4], &[f32; 4]),
    b: (&[i32; 4], &[f32; 4]),
    node_count: i32,
    tolerance: f32,
) -> bool {
    fn order(node: &[i32; 4], node_count: i32) -> [i32; 4] {
        let mut cap = node_count;
        let mut out = [-1i32; 4];
        for o in &mut out {
            let (mut best, mut slot) = (-1i32, -1i32);
            for (k, &n) in node.iter().enumerate() {
                if n > best && n < cap {
                    best = n;
                    slot = k as i32;
                }
            }
            *o = slot;
            if slot != -1 {
                cap = node[slot as usize];
            }
        }
        out
    }
    let (oa, ob) = (order(a.0, node_count), order(b.0, node_count));
    let entry = |order: &[i32; 4], i: usize, side: (&[i32; 4], &[f32; 4])| -> (i32, f32) {
        match order.get(i) {
            Some(&slot) if slot != -1 => (side.0[slot as usize], side.1[slot as usize]),
            _ => (-1, 0.0),
        }
    };
    let (mut i, mut j) = (0usize, 0usize);
    loop {
        let (na, wa) = entry(&oa, i, a);
        let (nb, wb) = entry(&ob, j, b);
        if na == -1 && nb == -1 {
            return true;
        }
        if na != -1 && (na < nb || nb == -1) {
            if wa.abs() > tolerance {
                return false;
            }
            i += 1;
        } else if nb < na || na == -1 {
            if wb.abs() > tolerance {
                return false;
            }
            j += 1;
        } else {
            if (wa - wb).abs() > tolerance {
                return false;
            }
            i += 1;
            j += 1;
        }
    }
}

struct Point {
    /// -1 once its vertices are in more than one section.
    section: i32,
    position: [f32; 3],
    node: [i32; 4],
    weight: [f32; 4],
    precise: bool,
    instanced: bool,
    vertices: Vec<usize>,
}

struct Vertex {
    section: i32,
    point: usize,
    /// `(triangle, corner)`, in the order the triangles were added.
    corners: Vec<(usize, usize)>,
    /// Index into the caller's vertices.
    input: usize,
}

struct Triangle {
    section: i32,
    vertices: [usize; 3],
    node: i32,
    /// Index into the caller's triangles.
    input: usize,
}

/// One admitted point in a pass (`sub_14012D2A0`'s 24-byte reference).
///
/// `position` is a copy of the point's position as admitted. Nothing moves
/// a point between admission and the neighbourhood search, so the slab
/// sorts, the groups and the distance test read it here, beside the
/// reference, instead of chasing `point` into the point list on every
/// comparison (a quarter of a large render import's time went on those
/// lookups).
#[derive(Clone, Copy)]
struct Ref {
    point: usize,
    position: [f32; 3],
    slab: [i32; 3],
    group: usize,
    hood: usize,
}

/// A run of references sharing a slab cell (`sub_14012CAA0`).
struct Group {
    slab: [i32; 3],
    min: [f32; 3],
    max: [f32; 3],
    /// Its references: a run of the sorted list, so a range of it.
    members: std::ops::Range<usize>,
    neighbours: Vec<usize>,
}

/// Tool's connected geometry, as much of it as the point welder reads.
struct Geometry {
    points: Vec<Point>,
    vertices: Vec<Vertex>,
    triangles: Vec<Triangle>,
    point_deleted: Vec<bool>,
    vertex_deleted: Vec<bool>,
    triangle_deleted: Vec<bool>,
    sections: Vec<WeldSection>,
    node_count: i32,
}

const NO_HOOD: usize = usize::MAX;

impl Geometry {
    /// One point per vertex, in vertex order (`sub_140111350`), with its
    /// binding canonical and its precise byte from the vertex
    /// (`sub_1400FE9E0`).
    fn new(input: &WeldInput<'_>) -> Result<Self, WeldError> {
        let sections: Vec<WeldSection> =
            if input.sections.is_empty() { vec![WeldSection::default()] } else { input.sections.to_vec() };
        let mut points = Vec::with_capacity(input.vertices.len());
        let mut vertices = Vec::with_capacity(input.vertices.len());
        for (i, v) in input.vertices.iter().enumerate() {
            let section = input.vertex_sections.get(i).copied().unwrap_or(0);
            let Some(info) = sections.get(section as usize) else {
                return Err(WeldError::BadSection { vertex: i, section });
            };
            let (node, weight) = canonical_skin(&v.influences, input.node_count);
            points.push(Point {
                section: section as i32,
                position: [v.position.x, v.position.y, v.position.z],
                node,
                weight,
                precise: input.precise.get(i).copied().unwrap_or(false),
                // `+70` is set only for points of instanced mesh
                // definitions (0x14011375c).
                instanced: info.instance_index != -1,
                vertices: vec![i],
            });
            vertices.push(Vertex { section: section as i32, point: i, corners: Vec::new(), input: i });
        }
        let mut triangles = Vec::with_capacity(input.triangles.len());
        for (t, corners) in input.triangles.iter().enumerate() {
            let mut idx = [0usize; 3];
            for (k, &c) in corners.iter().enumerate() {
                if c as usize >= vertices.len() {
                    return Err(WeldError::BadVertexIndex { triangle: t, index: c });
                }
                idx[k] = c as usize;
            }
            let section = vertices[idx[0]].section;
            if idx.iter().any(|&v| vertices[v].section != section) {
                return Err(WeldError::MixedSections { triangle: t });
            }
            for (k, &v) in idx.iter().enumerate() {
                vertices[v].corners.push((t, k));
            }
            triangles.push(Triangle {
                section,
                vertices: idx,
                node: input.triangle_nodes.get(t).copied().unwrap_or(-1),
                input: t,
            });
        }
        Ok(Self {
            point_deleted: vec![false; points.len()],
            vertex_deleted: vec![false; vertices.len()],
            triangle_deleted: vec![false; triangles.len()],
            points,
            vertices,
            triangles,
            sections,
            node_count: input.node_count,
        })
    }

    /// One `weld_points` call (`sub_14012E3C0`): `section` is `None` for
    /// the call over every non-instanced point, `Some(s)` for the
    /// per-section call. False when it did not converge.
    fn weld_points(&mut self, section: Option<i32>, precise: f32, coarse: f32, node_tolerance: f32) -> bool {
        let mut ok = true;
        // Shared by both stages, and not reset between them.
        let mut pass = 0u32;
        // Exact f32 compare: `v15 = a4 != a5 ? 2 : 1`.
        let stages = if precise != coarse { 2 } else { 1 };
        for stage in 0..stages {
            let tolerance = if stage == 0 { precise } else { coarse };
            let precise_stage = stage == 0;
            let eps = FLT_MIN.max(tolerance);
            // From the unfloored tolerance, floored separately.
            let eps2 = FLT_MIN.max(tolerance * tolerance);
            let node_tolerance = FLT_MIN.max(node_tolerance);
            if !ok {
                continue;
            }
            while pass < MAX_WELD_PASSES {
                let start_count = self.points.len();
                let mut refs = self.admit(section, precise_stage);
                if !refs.is_empty() {
                    let slabs = Self::slabs(&mut refs, eps);
                    // `sub_14012DC00`: (z, y, x) slab, no further tie-break.
                    qsort_elements_by_key(&mut refs, |r| (r.slab[2], r.slab[1], r.slab[0]), |a, b| a > b);
                    let mut groups = self.groups(&mut refs);
                    Self::neighbours(&mut groups, &slabs, eps);
                    let hoods = self.neighbourhoods(&mut refs, &groups, eps2, node_tolerance);
                    self.average_positions(&refs, &hoods);
                    // Gated on `geom+540`, which every import path sets.
                    self.blend_skinning(&refs, &hoods);
                    for hood in &hoods {
                        let mut survivor: Option<usize> = None;
                        for &r in hood {
                            let q = refs[r].point;
                            survivor = match survivor {
                                None => Some(q),
                                Some(acc) => self.merge(q, acc),
                            };
                        }
                    }
                }
                self.compact();
                self.reapply_classifications();
                let welded = start_count - self.points.len();
                if welded == 0 {
                    // Ends the stage without using up a pass.
                    break;
                }
                if pass == MAX_WELD_PASSES - 1 {
                    // "### FATAL ERROR unable to weld points, aborting import"
                    ok = false;
                }
                pass += 1;
                if !ok {
                    break;
                }
            }
        }
        ok
    }

    /// `sub_14012D2A0`: the points this stage considers, in index order.
    /// The precise stage runs only if one of them is precise
    /// (0x14012d49a), and then takes every one.
    fn admit(&self, section: Option<i32>, precise_stage: bool) -> Vec<Ref> {
        let mut refs = Vec::new();
        let mut precise_seen = 0usize;
        for (p, point) in self.points.iter().enumerate() {
            let considered = match section {
                Some(s) => point.section == s,
                None => !point.instanced,
            };
            if !considered {
                continue;
            }
            if point.precise {
                precise_seen += 1;
            }
            if !point.precise || precise_stage {
                refs.push(Ref {
                    point: p,
                    position: point.position,
                    slab: [-1; 3],
                    group: usize::MAX,
                    hood: NO_HOOD,
                });
            }
        }
        if precise_stage && precise_seen == 0 {
            refs.clear();
        }
        refs
    }

    /// `sub_14012D4F0`: slabs along x, then y, then z, re-sorting the
    /// references in place for each (comparator `sub_14012DB70`). A slab
    /// starts at its smallest coordinate and takes points while
    /// `c - start < eps`. Returns each axis's `(start, end)` list.
    fn slabs(refs: &mut [Ref], eps: f32) -> [Vec<(f32, f32)>; 3] {
        let mut slabs: [Vec<(f32, f32)>; 3] = Default::default();
        for axis in 0..3 {
            qsort_elements_by_key(refs, |r| r.position[axis], |a, b| a > b);
            let list = &mut slabs[axis];
            for (i, r) in refs.iter_mut().enumerate() {
                let c = r.position[axis];
                if i == 0 || c - list.last().map_or(0.0, |s| s.0) >= eps {
                    list.push((c, c));
                }
                if let Some(last) = list.last_mut() {
                    last.1 = c;
                }
                r.slab[axis] = (list.len() - 1) as i32;
            }
        }
        slabs
    }

    /// `sub_14012CAA0`: one group per slab cell, in sorted order, with the
    /// bounding box of its members.
    fn groups(&self, refs: &mut [Ref]) -> Vec<Group> {
        let mut groups: Vec<Group> = Vec::new();
        for i in 0..refs.len() {
            let p = refs[i].position;
            match groups.last_mut() {
                Some(g) if g.slab == refs[i].slab => {
                    for a in 0..3 {
                        g.min[a] = g.min[a].min(p[a]);
                        g.max[a] = p[a].max(g.max[a]);
                    }
                    g.members.end = i + 1;
                }
                _ => groups.push(Group {
                    slab: refs[i].slab,
                    min: p,
                    max: p,
                    members: i..i + 1,
                    neighbours: Vec::new(),
                }),
            }
            refs[i].group = groups.len() - 1;
        }
        groups
    }

    /// `sub_14012C620`: each group's neighbours among the 26 cells around
    /// it (and itself), z outermost, x innermost, pruned on slab bounds
    /// and bounding boxes with strict `eps > d`.
    fn neighbours(groups: &mut [Group], slabs: &[Vec<(f32, f32)>; 3], eps: f32) {
        let by_cell: crate::fast_hash::IntMap<[i32; 3], usize> =
            groups.iter().enumerate().map(|(i, g)| (g.slab, i)).collect();
        let near_slab = |axis: usize, s: i32, g: &Group| -> bool {
            usize::try_from(s).ok().and_then(|s| slabs[axis].get(s)).is_some_and(|&(start, end)| {
                eps > start - g.max[axis] && eps > g.min[axis] - end
            })
        };
        for gi in 0..groups.len() {
            let mut list = Vec::new();
            let g = &groups[gi];
            for dz in -1..=1 {
                if !near_slab(2, g.slab[2] + dz, g) {
                    continue;
                }
                for dy in -1..=1 {
                    if !near_slab(1, g.slab[1] + dy, g) {
                        continue;
                    }
                    for dx in -1..=1 {
                        if !near_slab(0, g.slab[0] + dx, g) {
                            continue;
                        }
                        if (dx, dy, dz) == (0, 0, 0) {
                            list.push(gi);
                            continue;
                        }
                        let cell = [g.slab[0] + dx, g.slab[1] + dy, g.slab[2] + dz];
                        let Some(&hi) = by_cell.get(&cell) else { continue };
                        let h = &groups[hi];
                        if (0..3).all(|a| eps > h.min[a] - g.max[a] && eps > g.min[a] - h.max[a]) {
                            list.push(hi);
                        }
                    }
                }
            }
            groups[gi].neighbours = list;
        }
    }

    /// `sub_14012CF50`: the connected groups of `near` points, seeded in
    /// sorted order and grown breadth first.
    fn neighbourhoods(&self, refs: &mut [Ref], groups: &[Group], eps2: f32, node_tolerance: f32) -> Vec<Vec<usize>> {
        let mut hoods: Vec<Vec<usize>> = Vec::new();
        for i in 0..refs.len() {
            if refs[i].hood != NO_HOOD {
                continue;
            }
            let h = hoods.len();
            refs[i].hood = h;
            let mut hood = vec![i];
            let mut k = 0;
            while k < hood.len() {
                let m = hood[k];
                k += 1;
                for &g in &groups[refs[m].group].neighbours {
                    for r in groups[g].members.clone() {
                        if refs[r].hood == NO_HOOD
                            && self.near(&refs[m], &refs[r], eps2, node_tolerance)
                        {
                            refs[r].hood = h;
                            hood.push(r);
                        }
                    }
                }
            }
            hoods.push(hood);
        }
        hoods
    }

    /// `sub_14012DC60`: closer than the tolerance, in f32 and in the
    /// binary's order, and skin bindings that agree.
    fn near(&self, a: &Ref, b: &Ref, eps2: f32, node_tolerance: f32) -> bool {
        let dx = b.position[0] - a.position[0];
        let dy = b.position[1] - a.position[1];
        let dz = b.position[2] - a.position[2];
        let d2 = (dy * dy + dx * dx) + dz * dz;
        if eps2 <= d2 {
            return false;
        }
        let (pa, pb) = (&self.points[a.point], &self.points[b.point]);
        skinning_compatible((&pa.node, &pa.weight), (&pb.node, &pb.weight), self.node_count, node_tolerance)
    }

    /// `sub_14012EAD0`: each neighbourhood's survivor moves to the f32
    /// mean of its points' current positions, summed from +0 in member
    /// order and divided (0x14012ee00..0x14012ee39).
    fn average_positions(&mut self, refs: &[Ref], hoods: &[Vec<usize>]) {
        for hood in hoods {
            let mut sum = [0.0f32; 3];
            for &r in hood {
                let p = self.points[refs[r].point].position;
                for a in 0..3 {
                    sum[a] += p[a];
                }
            }
            let n = hood.len() as f32;
            let seed = &mut self.points[refs[hood[0]].point];
            for a in 0..3 {
                seed.position[a] = sum[a] / n;
            }
        }
    }

    /// `sub_140135DB0`: each neighbourhood's influences summed per node
    /// (ascending node order), the heaviest four kept and normalised onto
    /// the survivor. Singletons too.
    fn blend_skinning(&mut self, refs: &[Ref], hoods: &[Vec<usize>]) {
        for hood in hoods {
            let mut pairs: Vec<(i32, f32)> = Vec::new();
            for &r in hood {
                let p = &self.points[refs[r].point];
                for k in 0..4 {
                    if p.node[k] != -1 && p.weight[k] > BLEND_MIN_WEIGHT {
                        pairs.push((p.node[k], p.weight[k]));
                    }
                }
            }
            // `sub_1400FE3C0`: ascending node.
            qsort_elements(&mut pairs, |a, b| a.0 > b.0);
            let mut merged: Vec<(i32, f32)> = Vec::new();
            for (n, w) in pairs {
                match merged.last_mut() {
                    // `w + last` in the binary; f32 addition commutes exactly.
                    Some(last) if last.0 >= n => last.1 += w,
                    _ => merged.push((n, w + 0.0)),
                }
            }
            // `sub_140136390`: descending weight.
            qsort_elements(&mut merged, |a, b| b.1 > a.1);
            merged.truncate(4);
            let mut total = 0.0f32;
            for e in &merged {
                total += e.1;
            }
            let seed = &mut self.points[refs[hood[0]].point];
            for k in 0..4 {
                match merged.get(k) {
                    Some(&(n, w)) => {
                        seed.node[k] = n;
                        seed.weight[k] = w / total;
                    }
                    None => {
                        seed.node[k] = -1;
                        seed.weight[k] = 0.0;
                    }
                }
            }
        }
    }

    /// The point merge (`sub_14010AAC0`): `member` into
    /// `survivor`, returning the next survivor.
    fn merge(&mut self, member: usize, survivor: usize) -> Option<usize> {
        let (member_gone, survivor_gone) = (self.point_deleted[member], self.point_deleted[survivor]);
        if member_gone && survivor_gone {
            return None;
        }
        if survivor_gone {
            return Some(member);
        }
        if member_gone {
            return Some(survivor);
        }
        // Triangles with a corner on each point become degenerate.
        let mut collapse: Vec<(usize, usize)> = Vec::new();
        for &v in &self.points[member].vertices {
            for &(t, c) in &self.vertices[v].corners {
                let tri = &self.triangles[t];
                let (c1, c2) = ((c + 1) % 3, (c + 2) % 3);
                if self.vertices[tri.vertices[c1]].point == survivor {
                    collapse.push((t, c2));
                } else if self.vertices[tri.vertices[c2]].point == survivor {
                    collapse.push((t, c1));
                }
            }
        }
        for (t, third) in collapse {
            // Only a triangle that was already degenerate (two corners on
            // one point) can be listed twice; tool would assert on it.
            if !self.triangle_deleted[t] {
                self.remove_triangle(t, third);
            }
        }
        // `sub_140103680`: the member's remaining vertices move across,
        // after the survivor's own.
        let moved = std::mem::take(&mut self.points[member].vertices);
        let member_section = self.points[member].section;
        for v in moved {
            self.vertices[v].point = survivor;
            self.points[survivor].vertices.push(v);
            if self.points[survivor].section != member_section {
                self.points[survivor].section = -1;
            }
        }
        if self.points[member].precise {
            self.points[survivor].precise = true;
        }
        self.delete_point(member);
        if self.points[survivor].vertices.is_empty() {
            self.delete_point(survivor);
        } else {
            self.refresh_point(survivor);
        }
        Some(survivor)
    }

    /// `sub_140105D40` with edges absent and no refresh: every corner
    /// leaves its vertex, a vertex left with no corner is destroyed, and
    /// the `third` corner's point is deleted if that left it empty.
    fn remove_triangle(&mut self, t: usize, third: usize) {
        for i in 0..3 {
            let v = self.triangles[t].vertices[i];
            let corners = &mut self.vertices[v].corners;
            if let Some(at) = corners.iter().position(|&c| c == (t, i)) {
                corners.remove(at);
            }
            if self.vertices[v].corners.is_empty() {
                let p = self.vertices[v].point;
                let list = &mut self.points[p].vertices;
                if let Some(at) = list.iter().position(|&x| x == v) {
                    list.remove(at);
                }
                if self.points[p].vertices.is_empty() && i == third {
                    self.delete_point(p);
                }
                // `sub_140103450`.
                self.vertex_deleted[v] = true;
            }
        }
        self.triangle_deleted[t] = true;
    }

    /// `sub_140103290`.
    fn delete_point(&mut self, p: usize) {
        self.points[p].vertices.clear();
        self.points[p].section = -1;
        self.point_deleted[p] = true;
    }

    /// `sub_14010A660`: each vertex's section becomes its triangles'
    /// common one, then the point's its vertices' (-1 where they differ).
    fn refresh_point(&mut self, p: usize) {
        fn common(mut it: impl Iterator<Item = i32>) -> i32 {
            let Some(first) = it.next() else { return -1 };
            if it.all(|s| s == first) { first } else { -1 }
        }
        for k in 0..self.points[p].vertices.len() {
            let v = self.points[p].vertices[k];
            // Tool never holds a vertex without a triangle; a caller's
            // loose vertex keeps the section it was given.
            if self.vertices[v].corners.is_empty() {
                continue;
            }
            let section = common(self.vertices[v].corners.iter().map(|&(t, _)| self.triangles[t].section));
            self.vertices[v].section = section;
        }
        self.points[p].section =
            common(self.points[p].vertices.iter().map(|&v| self.vertices[v].section));
    }

    /// `sub_140100920`: drop what was deleted, keeping the order of what
    /// survives, and renumber.
    fn compact(&mut self) {
        fn renumber(deleted: &[bool]) -> Vec<usize> {
            let mut next = 0usize;
            deleted
                .iter()
                .map(|&gone| {
                    if gone {
                        usize::MAX
                    } else {
                        next += 1;
                        next - 1
                    }
                })
                .collect()
        }
        let point_map = renumber(&self.point_deleted);
        let vertex_map = renumber(&self.vertex_deleted);
        let triangle_map = renumber(&self.triangle_deleted);

        fn survivors<T>(items: Vec<T>, deleted: &[bool]) -> Vec<T> {
            items.into_iter().zip(deleted).filter(|(_, gone)| !**gone).map(|(item, _)| item).collect()
        }
        let mut points = survivors(std::mem::take(&mut self.points), &self.point_deleted);
        for p in &mut points {
            for v in &mut p.vertices {
                *v = vertex_map[*v];
            }
        }
        let mut vertices = survivors(std::mem::take(&mut self.vertices), &self.vertex_deleted);
        for v in &mut vertices {
            v.point = point_map[v.point];
            for c in &mut v.corners {
                c.0 = triangle_map[c.0];
            }
        }
        let mut triangles = survivors(std::mem::take(&mut self.triangles), &self.triangle_deleted);
        for t in &mut triangles {
            for v in &mut t.vertices {
                *v = vertex_map[*v];
            }
        }
        self.point_deleted = vec![false; points.len()];
        self.vertex_deleted = vec![false; vertices.len()];
        self.triangle_deleted = vec![false; triangles.len()];
        self.points = points;
        self.vertices = vertices;
        self.triangles = triangles;
    }

    /// `sub_140104990`: every point's binding cut back to what the
    /// classifications of its vertices' sections allow.
    fn reapply_classifications(&mut self) {
        for p in 0..self.points.len() {
            let mut max_influences = 4;
            let mut rigid = -1i32;
            for &v in &self.points[p].vertices {
                let vertex = &self.vertices[v];
                let Some(section) = usize::try_from(vertex.section).ok().and_then(|s| self.sections.get(s))
                else {
                    continue;
                };
                match section.classification {
                    Classification::World => max_influences = 0,
                    Classification::Rigid => {
                        if rigid == -1 {
                            rigid = section.rigid_node;
                        }
                        max_influences = max_influences.min(1);
                    }
                    Classification::RigidBoned => {
                        for &(t, _) in &vertex.corners {
                            if rigid == -1 {
                                rigid = self.triangles[t].node;
                            }
                        }
                        max_influences = max_influences.min(1);
                    }
                    Classification::Skinned => max_influences = max_influences.min(4),
                }
            }
            if max_influences >= 4 {
                continue;
            }
            let point = &mut self.points[p];
            if rigid == -1 {
                if max_influences <= 0 {
                    point.node[0] = -1;
                    point.weight[0] = 0.0;
                }
                for k in 1..4 {
                    point.node[k] = -1;
                    point.weight[k] = 0.0;
                }
                let w0 = point.weight[0] + 0.0;
                if max_influences > 0 && w0 != 0.0 {
                    point.weight[0] /= w0;
                }
            } else {
                point.node = [rigid, -1, -1, -1];
                point.weight = [1.0, 0.0, 0.0, 0.0];
            }
        }
    }

    /// Stage 2: within each point, in point order and each point's vertex
    /// order, a vertex merges into the first earlier survivor of the same
    /// point it matches.
    fn weld_vertices(&self, input: &WeldInput<'_>, tol: &WeldTolerances) -> Welded {
        // The test is the binary's raw dot product against
        // `cos(tolerance)`, the cosine of the angle only while both
        // vectors are unit; normalise once here so a short normal still
        // gets the angle it meant.
        let normalised = |v: &WeldVertex| -> WeldVertex {
            let mut v = v.clone();
            let l = v.normal.length();
            if l > 0.0 && (l - 1.0).abs() > 1e-6 {
                v.normal = v.normal.normalized();
            }
            v
        };
        let cos_limit = tol.normal_degrees.to_radians().cos();
        let mut out: Vec<WeldVertex> = Vec::new();
        let mut point_of: Vec<u32> = Vec::new();
        let mut remap: Vec<u32> = vec![u32::MAX; input.vertices.len()];
        let mut by_vertex: Vec<u32> = vec![u32::MAX; self.vertices.len()];
        for (p, point) in self.points.iter().enumerate() {
            let first = out.len();
            let influences: Vec<(i16, f32)> = (0..4)
                .filter(|&k| point.node[k] != -1)
                .map(|k| (point.node[k] as i16, point.weight[k]))
                .collect();
            for &v in &point.vertices {
                let source = normalised(&input.vertices[self.vertices[v].input]);
                let hit = (first..out.len()).find(|&c| same_vertex(&source, &out[c], tol, cos_limit));
                let idx = match hit {
                    Some(c) => c as u32,
                    None => {
                        let mut kept = source;
                        kept.position =
                            RealPoint3d { x: point.position[0], y: point.position[1], z: point.position[2] };
                        kept.influences.clone_from(&influences);
                        out.push(kept);
                        point_of.push(p as u32);
                        (out.len() - 1) as u32
                    }
                };
                by_vertex[v] = idx;
                remap[self.vertices[v].input] = idx;
            }
        }
        let mut triangles: Vec<Option<[u32; 3]>> = vec![None; input.triangles.len()];
        for t in &self.triangles {
            triangles[t.input] = Some(t.vertices.map(|v| by_vertex[v]));
        }
        Welded { vertices: out, remap, triangles, point_of, points: self.points.len() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(p: [f32; 3], n: [f32; 3], uv: [f32; 2]) -> WeldVertex {
        WeldVertex {
            position: RealPoint3d { x: p[0], y: p[1], z: p[2] },
            normal: RealVector3d { i: n[0], j: n[1], k: n[2] },
            texcoords: vec![RealPoint2d { x: uv[0], y: uv[1] }],
            influences: vec![(0, 1.0)],
            color: None,
        }
    }

    /// A vertex at `p` with a texcoord of its own, so the vertex stage
    /// keeps every one and the point welder's work shows in the output.
    fn at(p: [f32; 3], uv: f32) -> WeldVertex {
        v(p, [0.0, 0.0, 1.0], [uv, 0.0])
    }

    /// Two stages: a tiny precise tolerance, and `coarse` for stage 1.
    fn coarse(coarse: f32) -> WeldTolerances {
        WeldTolerances { position: coarse / 1000.0, coarse_position: coarse, ..WeldTolerances::precise() }
    }

    fn soup(vertices: &[WeldVertex], tol: &WeldTolerances) -> Welded {
        weld(&WeldInput::new(vertices, &[]), tol).expect("welds")
    }

    fn position(w: &Welded, input: usize) -> [f32; 3] {
        let p = w.vertices[w.remap[input] as usize].position;
        [p.x, p.y, p.z]
    }

    /// A point that only comes within reach once a pass has moved its
    /// neighbours to their mean is welded by a second pass. Tool repeats
    /// passes until one welds nothing; one greedy pass leaves it alone
    /// when it comes first.
    #[test]
    fn passes_repeat_until_one_welds_nothing() {
        // A and B are 0.9 apart and weld; their mean is the origin. C is
        // 0.95 from the origin but 1.05 from both A and B.
        let e = 1.0;
        let c = at([0.0, 0.95, 0.0], 0.0);
        let a = at([-0.45, 0.0, 0.0], 0.1);
        let b = at([0.45, 0.0, 0.0], 0.2);
        let w = soup(&[c, a, b], &coarse(e));
        assert_eq!(w.points, 1, "the second pass brings C in");
        // Pass one: A and B to the origin. Pass two: C and the origin.
        assert_eq!(position(&w, 0), [0.0, 0.95 / 2.0, 0.0]);
    }

    /// A neighbourhood is the transitive closure of "near": A-B and B-C
    /// are within reach and A-C is not, and all three become one point
    /// at their f32 mean, summed from zero in member order and divided.
    #[test]
    fn a_chain_merges_as_one_group_at_its_f32_mean() {
        let (a, b, c) = (0.0f32, 0.9f32, 1.8f32);
        let w = soup(&[at([a, 0.0, 0.0], 0.0), at([b, 0.0, 0.0], 0.1), at([c, 0.0, 0.0], 0.2)], &coarse(1.0));
        assert_eq!(w.points, 1);
        let mean = (((0.0f32 + a) + b) + c) / 3.0;
        assert_eq!(position(&w, 0), [mean, 0.0, 0.0]);
    }

    /// Points in one slab cell compare equal in the survivor sort, and
    /// Bungie's unstable quicksort decides which comes first. For three
    /// equal points that is the second, so its vertex leads the merged
    /// point's list; the lowest index does not survive.
    #[test]
    fn the_survivor_is_first_in_tools_sort_order_not_the_lowest_index() {
        let p = [1.0, 2.0, 3.0];
        let w = soup(&[at(p, 0.0), at(p, 0.25), at(p, 0.5)], &coarse(1.0 / 1024.0));
        assert_eq!(w.points, 1);
        // Four short sorts of three equal keys rotate them to [1, 2, 0]:
        // survivor 1, then 2 merged, then 0.
        assert_eq!(w.remap, vec![2, 0, 1]);
    }

    /// Stage 0 runs only when some point is precise. With one stage and
    /// no precise material nothing welds; one precise point and the
    /// stage welds everything, precise or not.
    #[test]
    fn the_precise_stage_runs_only_when_a_point_is_precise() {
        let tol = WeldTolerances { position: 0.5, coarse_position: 0.5, ..WeldTolerances::precise() };
        let vertices = [at([0.0; 3], 0.0), at([0.1, 0.0, 0.0], 0.1), at([0.2, 0.0, 0.0], 0.2)];
        let none = soup(&vertices, &tol);
        assert_eq!(none.points, 3, "one stage, nothing precise: nothing welds");

        let precise = [false, false, true];
        let input = WeldInput { precise: &precise, ..WeldInput::new(&vertices, &[]) };
        assert_eq!(weld(&input, &tol).unwrap().points, 1, "one precise point admits them all");

        // Two stages: the precise point is welded at the precise
        // tolerance only, and sits the coarse stage out.
        let tol = WeldTolerances { position: 0.05, coarse_position: 0.5, ..WeldTolerances::precise() };
        let input = WeldInput { precise: &precise, ..WeldInput::new(&vertices, &[]) };
        assert_eq!(weld(&input, &tol).unwrap().points, 2, "0 and 1 weld; 2 is precise and 0.1 away");
    }

    /// Instanced sections are left out of the global call and get the
    /// per-section one at 70% of the tolerances; ordinary sections get
    /// only the global one.
    #[test]
    fn only_instanced_sections_get_the_seventy_percent_pass() {
        // Pairs 0.8 apart under a coarse tolerance of 1: inside it, but
        // outside 0.7 of it.
        let vertices = [
            at([0.0, 0.0, 0.0], 0.0),
            at([0.8, 0.0, 0.0], 0.1),
            at([0.0, 5.0, 0.0], 0.2),
            at([0.8, 5.0, 0.0], 0.3),
            at([0.0, 9.0, 0.0], 0.4),
            at([0.5, 9.0, 0.0], 0.5),
        ];
        let sections = [
            WeldSection::default(),
            WeldSection { instance_index: 0, ..WeldSection::default() },
        ];
        let vertex_sections = [0, 0, 1, 1, 1, 1];
        let input = WeldInput { sections: &sections, vertex_sections: &vertex_sections, ..WeldInput::new(&vertices, &[]) };
        let w = weld(&input, &coarse(1.0)).unwrap();
        // The ordinary pair welds; the instanced pair 0.8 apart does not;
        // the instanced pair 0.5 apart does, at 0.7.
        assert_eq!(w.points, 4);
        assert_eq!(w.point_of[w.remap[0] as usize], w.point_of[w.remap[1] as usize]);
        assert_ne!(w.point_of[w.remap[2] as usize], w.point_of[w.remap[3] as usize]);
        assert_eq!(w.point_of[w.remap[4] as usize], w.point_of[w.remap[5] as usize]);
    }

    /// Welding the two near corners of a sliver destroys the triangle,
    /// every vertex it leaves without a triangle, and the third corner's
    /// point; a vertex another triangle still uses survives.
    #[test]
    fn a_collapsed_triangle_takes_its_orphaned_vertices_and_points_with_it() {
        let d = 0.25;
        let vertices = [
            // Triangle 0: a sliver whose first two corners are `d` apart.
            at([0.0, 0.0, 0.0], 0.0),
            at([d, 0.0, 0.0], 0.1),
            at([0.0, 10.0, 0.0], 0.2),
            // Triangle 1: shares the second corner's position only.
            at([d, 0.0, 0.0], 0.3),
            at([20.0, 0.0, 0.0], 0.4),
            at([20.0, 10.0, 0.0], 0.5),
        ];
        let triangles = [[0, 1, 2], [3, 4, 5]];
        let w = weld(&WeldInput::new(&vertices, &triangles), &coarse(1.0)).unwrap();
        assert_eq!(w.triangles[0], None, "the sliver collapses");
        assert!(w.triangles[1].is_some(), "the other triangle has one corner on the weld");
        assert_eq!(&w.remap[..3], &[u32::MAX; 3], "the sliver's vertices had no other triangle");
        assert_eq!(w.vertices.len(), 3);
        assert_eq!(w.points, 3, "the merged point, and triangle 1's other two");
        let [a, b, c] = w.triangles[1].unwrap();
        assert_eq!([a, b, c], [w.remap[3], w.remap[4], w.remap[5]]);
    }

    /// A neighbourhood's influences are summed per node, the heaviest
    /// four kept and normalised onto every vertex of the point.
    #[test]
    fn skin_weights_blend_keep_the_heaviest_four_and_normalise() {
        let tol = WeldTolerances { node_weight: 1.0, ..coarse(1.0) };
        let mut a = at([0.0; 3], 0.0);
        a.influences = vec![(0, 0.6), (1, 0.4)];
        let mut b = at([0.1, 0.0, 0.0], 0.5);
        b.influences = vec![(2, 0.6), (0, 0.4)];
        let w = soup(&[a, b], &tol);
        assert_eq!(w.points, 1);
        // node 0: 1.0, node 2: 0.6, node 1: 0.4, over a total of 2.0.
        let want = vec![(0, 1.0 / 2.0), (2, 0.6 / 2.0), (1, 0.4 / 2.0)];
        assert_eq!(w.vertices[0].influences, want);
        assert_eq!(w.vertices[1].influences, want, "every vertex takes its point's binding");

        // Five nodes between them: the lightest is dropped before the
        // weights are normalised.
        let mut a = at([0.0; 3], 0.0);
        a.influences = vec![(0, 0.5), (1, 0.3), (2, 0.2)];
        let mut b = at([0.1, 0.0, 0.0], 0.5);
        b.influences = vec![(3, 0.5), (4, 0.25), (0, 0.25)];
        let w = soup(&[a, b], &tol);
        let nodes: Vec<i16> = w.vertices[0].influences.iter().map(|i| i.0).collect();
        assert_eq!(nodes, vec![0, 3, 1, 4], "node 2 (0.2) is the lightest of five");
        let total = ((0.75f32 + 0.5) + 0.3) + 0.25;
        assert_eq!(w.vertices[0].influences[0].1, 0.75 / total);
    }

    /// A zero tolerance is floored at `FLT_MIN`, not treated as "off":
    /// skin weights must then match exactly, and positions too.
    #[test]
    fn a_zero_tolerance_means_an_exact_match() {
        let tol = WeldTolerances { node_weight: 0.0, ..coarse(1.0) };
        let mut a = at([0.0; 3], 0.0);
        a.influences = vec![(0, 0.5), (1, 0.5)];
        let mut b = at([0.1, 0.0, 0.0], 0.5);
        b.influences = vec![(0, 0.5), (1, 0.5)];
        assert_eq!(soup(&[a.clone(), b.clone()], &tol).points, 1, "identical weights weld");
        b.influences = vec![(0, 0.5 + 1e-6), (1, 0.5 - 1e-6)];
        assert_eq!(soup(&[a, b], &tol).points, 2, "weights a millionth apart do not");

        let tol = WeldTolerances { position: 0.0, coarse_position: 1.0, ..WeldTolerances::precise() };
        let vertices = [at([1.0; 3], 0.0), at([1.0; 3], 0.5), at([1.0, 1.0, 1.0 + 1e-6], 0.25)];
        let precise = [true; 3];
        let input = WeldInput { precise: &precise, ..WeldInput::new(&vertices, &[]) };
        assert_eq!(weld(&input, &tol).unwrap().points, 2, "only the identical positions weld at 0");
    }

    /// Fifteen points at one place each, along a line, whose skins let
    /// each pass weld exactly one more into the growing point. Ten points
    /// converge in ten passes (the tenth welds nothing); eleven still weld
    /// on the tenth, which is tool's fatal error.
    #[test]
    fn welding_that_does_not_converge_in_ten_passes_fails() {
        let skins: [&[(i16, f32)]; 11] = [
            &[(8, 0.395833), (11, 0.343750), (7, 0.135417), (10, 0.125000)],
            &[(1, 0.413793), (10, 0.310345), (0, 0.206897), (7, 0.068966)],
            &[(11, 0.568627), (3, 0.196078), (4, 0.156863), (0, 0.078431)],
            &[(10, 0.483871), (11, 0.451613), (0, 0.064516)],
            &[(3, 0.346154), (7, 0.278846), (6, 0.278846), (11, 0.096154)],
            &[(11, 0.769231), (4, 0.230769)],
            &[(11, 0.523810), (10, 0.476190)],
            &[(3, 0.348315), (11, 0.269663), (6, 0.213483), (2, 0.168539)],
            &[(11, 0.808511), (2, 0.191489)],
            &[(10, 0.515152), (11, 0.303030), (9, 0.181818)],
            &[(11, 0.294118), (5, 0.264706), (9, 0.250000), (4, 0.191176)],
        ];
        // Point j sits at 0.475(j+1) (point 0 at the origin), so the
        // growing point, at 0.475k after k passes, reaches only the next
        // one; the skins keep every other near pair apart.
        let points: Vec<WeldVertex> = skins
            .iter()
            .enumerate()
            .map(|(j, skin)| {
                let x = if j == 0 { 0.0 } else { 0.475 * (j as f32 + 1.0) };
                let mut p = at([x, 0.0, 0.0], j as f32 / 16.0);
                p.influences = skin.to_vec();
                p
            })
            .collect();
        let tol = WeldTolerances { node_weight: 0.45, ..coarse(1.0) };
        let ten = soup(&points[..10], &tol);
        assert_eq!(ten.points, 1, "nine welding passes and a tenth that welds nothing");
        let eleven = weld(&WeldInput::new(&points, &[]), &tol);
        assert_eq!(eleven, Err(WeldError::NotConverged { passes: MAX_WELD_PASSES }));
    }

    /// The JMS influences become tool's canonical binding: bad entries
    /// dropped, heaviest first, and node 0 when nothing is left.
    #[test]
    fn influences_are_made_canonical_as_tool_does() {
        assert_eq!(canonical_skin(&[(2, 0.25), (1, 0.75)], 4), ([1, 2, -1, -1], [0.75, 0.25, 0.0, 0.0]));
        assert_eq!(
            canonical_skin(&[(9, 0.5), (1, 1.5), (-1, 0.5), (3, 0.0)], 4),
            ([0, -1, -1, -1], [1.0, 0.0, 0.0, 0.0]),
            "a node past the model, a weight over 1, no node and no weight"
        );
        assert_eq!(canonical_skin(&[], 0), ([0, -1, -1, -1], [1.0, 0.0, 0.0, 0.0]));
    }

    /// A rigid section's points end every pass bound to its node.
    #[test]
    fn a_rigid_section_resets_its_points_to_its_node() {
        let mut a = at([0.0; 3], 0.0);
        a.influences = vec![(1, 0.5), (2, 0.5)];
        let vertices = [a];
        let sections = [WeldSection { classification: Classification::Rigid, rigid_node: 3, ..WeldSection::default() }];
        let input = WeldInput { sections: &sections, node_count: 4, ..WeldInput::new(&vertices, &[]) };
        let w = weld(&input, &coarse(1.0)).unwrap();
        assert_eq!(w.vertices[0].influences, vec![(3, 1.0)]);
    }

    #[test]
    fn identical_vertices_weld_to_one() {
        let a = v([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5]);
        let w = soup(&[a.clone(), a.clone(), a], &WeldTolerances::for_render_model(1.0));
        assert_eq!(w.vertices.len(), 1);
        assert_eq!(w.remap, vec![0, 0, 0]);
        assert_eq!(w.points, 1);
    }

    /// Under a 180-degree normal tolerance, two vertices at one point with
    /// exactly opposite normals are one vertex: nothing splits on normals.
    #[test]
    fn exactly_opposite_normals_weld_under_a_180_degree_tolerance() {
        let tol = WeldTolerances { normal_degrees: 180.0, ..WeldTolerances::for_render_model(1.0) };
        let mut up = v([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]);
        let mut down = v([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0]);
        up.texcoords.clear();
        down.texcoords.clear();
        let welded = soup(&[up, down], &tol);
        assert_eq!(welded.vertices.len(), 1);
        assert_eq!(welded.remap, vec![0, 0]);
    }

    #[test]
    fn a_uv_seam_shares_a_point_but_not_a_vertex() {
        // Same place, same normal, different texcoords: this is what a
        // UV seam is, and it must NOT weld, or the texture tears.
        let a = v([1.0, 2.0, 3.0], [0.0, 0.0, 1.0], [0.0, 0.0]);
        let b = v([1.0, 2.0, 3.0], [0.0, 0.0, 1.0], [1.0, 0.0]);
        let w = soup(&[a, b], &WeldTolerances::for_render_model(1.0));
        assert_eq!(w.points, 1, "one position, so one point");
        assert_eq!(w.vertices.len(), 2, "two texcoords, so two vertices");
        assert_eq!(w.point_of, vec![0, 0]);
    }

    #[test]
    fn a_hard_edge_shares_a_point_but_not_a_vertex() {
        // Same place, same uv, normals 90 degrees apart.
        let a = v([0.0; 3], [0.0, 0.0, 1.0], [0.5, 0.5]);
        let b = v([0.0; 3], [1.0, 0.0, 0.0], [0.5, 0.5]);
        let w = soup(&[a, b], &WeldTolerances::for_render_model(1.0));
        assert_eq!(w.points, 1);
        assert_eq!(w.vertices.len(), 2);
    }

    #[test]
    fn normals_inside_one_degree_weld_and_outside_do_not() {
        let base = v([0.0; 3], [0.0, 0.0, 1.0], [0.5, 0.5]);
        for (deg, expect) in [(0.5f32, 1usize), (0.9, 1), (1.5, 2), (5.0, 2)] {
            let r = deg.to_radians();
            let tilted = v([0.0; 3], [r.sin(), 0.0, r.cos()], [0.5, 0.5]);
            let w = soup(&[base.clone(), tilted], &WeldTolerances::for_render_model(1.0));
            assert_eq!(w.vertices.len(), expect, "{deg} degrees");
        }
    }

    #[test]
    fn texcoords_use_chebyshev_not_euclidean() {
        // Both components just under the tolerance: Chebyshev accepts,
        // Euclidean distance (which would be tol*sqrt(2)) would not.
        let t = TEXCOORD_TOLERANCE * 0.9;
        let a = v([0.0; 3], [0.0, 0.0, 1.0], [0.5, 0.5]);
        let b = v([0.0; 3], [0.0, 0.0, 1.0], [0.5 + t, 0.5 + t]);
        let w = soup(&[a, b], &WeldTolerances::for_render_model(1.0));
        assert_eq!(w.vertices.len(), 1, "L-infinity, so both under tol is a match");
    }

    #[test]
    fn positions_within_the_coarse_tolerance_share_a_point_and_outside_do_not() {
        let tol = WeldTolerances::for_render_model(1.0);
        for (scale, points) in [(0.5f32, 1usize), (4.0, 2)] {
            let d = tol.coarse_position * scale;
            let a = v([0.0; 3], [0.0, 0.0, 1.0], [0.5, 0.5]);
            let b = v([d, 0.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5]);
            let w = soup(&[a, b], &tol);
            assert_eq!(w.points, points, "{scale} tolerances apart");
            assert_eq!(w.vertices.len(), points);
        }
    }

    #[test]
    fn texcoords_and_normals_are_not_averaged() {
        // The surviving vertex keeps its own texcoords and normal; a
        // merged-in vertex must not shift them.
        let a = v([0.0; 3], [0.0, 0.0, 1.0], [0.5, 0.5]);
        let t = TEXCOORD_TOLERANCE * 0.5;
        let b = v([0.0; 3], [0.0, 0.0, 1.0], [0.5 + t, 0.5]);
        let w = soup(&[a.clone(), b], &WeldTolerances::for_render_model(1.0));
        assert_eq!(w.vertices.len(), 1);
        assert_eq!(w.vertices[0], a, "the first vertex survives unchanged");
    }

    #[test]
    fn a_cube_soup_welds_to_twenty_four_vertices_and_eight_points() {
        // Six faces, two triangles each, unshared: 36 input vertices.
        // Each corner is shared by three faces with different normals,
        // so 8 points and 24 vertices: the textbook answer, and the one
        // that proves points and vertices are different things.
        let mut input = Vec::new();
        let mut triangles = Vec::new();
        let corners = [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
        ];
        let faces: [([usize; 4], [f32; 3]); 6] = [
            ([0, 3, 2, 1], [0.0, 0.0, -1.0]),
            ([4, 5, 6, 7], [0.0, 0.0, 1.0]),
            ([0, 1, 5, 4], [0.0, -1.0, 0.0]),
            ([2, 3, 7, 6], [0.0, 1.0, 0.0]),
            ([1, 2, 6, 5], [1.0, 0.0, 0.0]),
            ([3, 0, 4, 7], [-1.0, 0.0, 0.0]),
        ];
        for (quad, normal) in faces {
            for tri in [[0usize, 1, 2], [0, 2, 3]] {
                let base = input.len() as u32;
                for k in tri {
                    input.push(v(corners[quad[k]], normal, [0.5, 0.5]));
                }
                triangles.push([base, base + 1, base + 2]);
            }
        }
        assert_eq!(input.len(), 36);
        let w = weld(&WeldInput::new(&input, &triangles), &WeldTolerances::for_render_model(1.0)).unwrap();
        assert_eq!(w.points, 8, "eight distinct positions");
        assert_eq!(w.vertices.len(), 24, "three normals at each corner");
        assert!(w.triangles.iter().all(Option::is_some), "a cube has no degenerate triangle");
        assert!(w.remap.iter().all(|r| (*r as usize) < w.vertices.len()));
    }

    #[test]
    fn the_render_model_tolerance_scales_with_the_model_but_is_clamped() {
        // The scaling one is the *coarse* tolerance; the precise one is
        // the same 1/32768 whatever the model.
        assert_eq!(
            WeldTolerances::for_render_model(1.0).position,
            PRECISE_POSITION_TOLERANCE,
            "the precise tolerance does not scale"
        );

        // Tiny model: clamped up to 1/16384.
        assert_eq!(WeldTolerances::for_render_model(0.001).coarse_position, 1.0 / 16384.0);
        // Huge model: clamped down to 1/1024.
        assert_eq!(WeldTolerances::for_render_model(10_000.0).coarse_position, 1.0 / 1024.0);
        // The unclamped band is narrow: extent/512 only lands between
        // the clamps for extents in [0.03125, 0.5] world units. Anything
        // bigger than half a world unit (nearly every model) sits on the
        // 1/1024 ceiling.
        let mid = WeldTolerances::for_render_model(0.25).coarse_position;
        assert!((mid - 0.25 / 512.0).abs() < 1e-9, "got {mid}");
        assert_eq!(
            WeldTolerances::for_render_model(1.0).coarse_position,
            1.0 / 1024.0,
            "a 1-world-unit model is already on the ceiling"
        );
    }

    /// Normals that are not unit length still weld by their angle.
    ///
    /// A raw dot product scales by the lengths, so two identical
    /// directions written slightly short would read as far apart and
    /// refuse to weld.
    #[test]
    fn short_normals_weld_by_angle_not_by_length() {
        let tol = WeldTolerances::for_render_model(1.0);
        // The same direction, one of them 0.1% short: at a 1 degree
        // tolerance the raw dot product is 0.999 against a limit of
        // 0.999848.
        let a = v([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5]);
        let b = v([0.0, 0.0, 0.0], [0.0, 0.0, 0.999], [0.5, 0.5]);
        assert_eq!(soup(&[a, b], &tol).vertices.len(), 1, "same direction, different length");

        // And a real angle still splits, whatever the lengths.
        let c = v([0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.5, 0.5]);
        let d = v([0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.5, 0.5]);
        assert_eq!(soup(&[c, d], &tol).vertices.len(), 2, "90 degrees apart");
    }

    #[test]
    fn bad_input_is_an_error_not_a_panic() {
        let vertices = [at([0.0; 3], 0.0), at([1.0; 3], 0.0)];
        let tol = WeldTolerances::for_render_model(1.0);
        assert_eq!(
            weld(&WeldInput::new(&vertices, &[[0, 1, 2]]), &tol),
            Err(WeldError::BadVertexIndex { triangle: 0, index: 2 })
        );
        let sections = [WeldSection::default(); 2];
        let input = WeldInput { sections: &sections, vertex_sections: &[0, 1], ..WeldInput::new(&vertices, &[[0, 1, 1]]) };
        assert_eq!(weld(&input, &tol), Err(WeldError::MixedSections { triangle: 0 }));
        let input = WeldInput { vertex_sections: &[0, 4], ..WeldInput::new(&vertices, &[]) };
        assert_eq!(weld(&input, &tol), Err(WeldError::BadSection { vertex: 1, section: 4 }));
    }
}
