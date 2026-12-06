//! `collision_bsp_test` — does the tree agree with the surfaces it indexes?
//!
//! A wrong collision BSP is the one defect in this whole importer that
//! cannot be seen by looking at the output. The tag loads, the model
//! appears, and shots pass through a wall or stop in mid-air. Everything
//! else here is checkable by eye or by a count; this is not, so it needs
//! an instrument.
//!
//! # What it compares
//!
//! A `collision_model` carries two independent descriptions of the same
//! geometry:
//!
//! * the **surfaces** — polygons, reachable by walking each surface's
//!   edge ring through the winged-edge structure;
//! * the **tree** — bsp3d nodes over planes, ending in leaves that index
//!   those surfaces through bsp2d references.
//!
//! The surfaces are the ground truth: they are the collision geometry,
//! and they are read without consulting the tree at all. The tree is what
//! is under test. Casting a ray at the polygons directly and casting the
//! same ray through the tree must produce the same hit — if the tree
//! routes a ray to the wrong leaf, or to a leaf that does not index the
//! surface the ray actually strikes, the two answers diverge.
//!
//! That is a real independence: a builder bug cannot hide, because
//! nothing in the truth side comes from the tree.
//!
//! # It runs on a tag, which is the point
//!
//! Taking a `TagFile` rather than the builder's own structures means it
//! can be pointed at **tool's** shipped collision models. Those must
//! pass. A verifier that fails them is a broken verifier, not a
//! discovery, and having that control available is worth more than the
//! convenience of checking an in-memory tree.

use crate::collision_codec::{
    flagged, plane2d_distance, projection_of, projection_row, ref_index, unpack_node3d, unpack_s15,
    NONE,
};
use crate::math::RealPlane2d;
use crate::TagFile;

/// How near a polygon's rim counts as clipping it, in world units.
///
/// A millimetre. Vertices are f32 and level coordinates reach a few
/// hundred, where the spacing between representable values is around
/// 3e-5 and a plane test accumulates a few times that; inside a
/// millimetre the side a ray falls on is decided by rounding, not by the
/// tree. Outside it, a disagreement is a real one.
const GRAZE: f32 = 1e-3;

/// How many surfaces to aim a ray at, per BSP.
///
/// The truth side scans every surface, so this bounds the check at
/// `SURFACE_SAMPLE * surfaces` polygon tests rather than `surfaces`
/// squared.
const SURFACE_SAMPLE: usize = 250;

/// The deepest any walk of a tree goes before giving up on the branch. A
/// well-formed tree is far shallower (the importer caps its own at 128); a
/// node that names itself as a descendant would otherwise loop forever.
const MAX_WALK_DEPTH: usize = 512;

/// A surface, ready to intersect.
#[derive(Clone, Copy)]
struct Poly {
    first: u32,
    count: u32,
    normal: [f32; 3],
    d: f32,
    lo: [f32; 3],
    hi: [f32; 3],
    /// Whether `normal` and `d` are the surface's own plane from the tag;
    /// `false` when its plane index named no plane and they were derived
    /// from the ring's first corners instead.
    tag_plane: bool,
}

/// What a ray found.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Hit {
    t: f32,
    surface: u32,
}

/// One BSP's worth of decoded collision.
struct Decoded {
    vertices: Vec<[f32; 3]>,
    /// Each surface's vertex ring, in order.
    rings: Vec<Vec<u32>>,
    /// The rings' positions, flattened, so a polygon test never
    /// allocates: surface `i` owns `flat[polys[i].first ..][.. count]`.
    flat: Vec<[f32; 3]>,
    /// Per surface: `(first, count, normal, d, lo, hi)`.
    polys: Vec<Poly>,
    planes: Vec<[f32; 4]>,
    /// Packed `bsp3d_node` values.
    nodes: Vec<i64>,
    /// Each bsp2d node's plane and its left and right children, in the
    /// [`crate::collision_codec`] reference convention.
    bsp2d: Vec<(RealPlane2d, i32, i32)>,
    /// Each bsp2d reference's plane (flagged when the surfaces face its
    /// back) and the bsp2d child it starts at.
    bsp2d_refs: Vec<(i32, i32)>,
    /// Surfaces each leaf indexes, through its bsp2d references.
    leaf_surfaces: Vec<Vec<u32>>,
    /// Deepest root-to-leaf path.
    max_depth: usize,
}

/// Why a model could not be tested.
#[derive(Debug, Clone, PartialEq)]
pub enum VerifyError {
    /// The tag has no collision geometry to check.
    Empty,
    /// A block the check needs is missing or unreadable.
    Malformed(String),
    /// The tag has surfaces and a node array, but the tree in it does not
    /// reach a single leaf — so nothing can collide with any of it.
    ///
    /// This is a finding about the *tag*, not a limit of the check: a
    /// node array that is entirely zero, say, where every node claims
    /// plane 0 with both children pointing at node 0. A layout whose nodes
    /// this check cannot decode at all (Halo 2's, where the node is an
    /// opaque `skip`) is reported as [`Self::UndecodedLayout`] instead, not
    /// as this.
    NoUsableTree { nodes: usize, surfaces: usize },
    /// The tag's nodes are in a layout this check does not decode (Halo 2's
    /// node is an opaque `skip` with no `node data designator`). A limit of
    /// the check, not a finding about the tag: there is nothing to verify it
    /// against, rather than a tree that reaches no leaf.
    UndecodedLayout(String),
}

impl std::fmt::Display for VerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "no collision geometry in this tag"),
            Self::Malformed(m) => write!(f, "cannot read the collision structures: {m}"),
            Self::UndecodedLayout(m) => write!(f, "this check cannot decode the collision structures: {m}"),
            Self::NoUsableTree { nodes, surfaces } => write!(
                f,
                "the bsp3d tree reaches no leaf: {nodes} nodes over {surfaces} surfaces, so none of this collision can be hit"
            ),
        }
    }
}

impl std::error::Error for VerifyError {}

/// What the check found.
#[derive(Debug, Clone, Default)]
pub struct VerifyReport {
    pub bsps: usize,
    pub surfaces: usize,
    /// Rays cast in total.
    pub rays: usize,
    /// Rays where the tree and the surfaces agreed.
    pub agreed: usize,
    /// The tree found nothing where the surfaces were hit.
    pub missed: usize,
    /// The tree found a different surface than the nearest one, or one
    /// where the surfaces had none.
    pub wrong_surface: usize,
    /// Of the surfaces aimed at (every surface, or an even stride of about
    /// `SURFACE_SAMPLE` of them in a larger BSP), those a ray at their own
    /// centre could not reach through the tree — collision that is present
    /// in the list but unreachable.
    pub unreachable_surfaces: usize,
    /// How many surfaces a ray was aimed at, the sample
    /// [`Self::unreachable_surfaces`] counts within: a clean count says
    /// nothing about the surfaces outside it.
    pub surfaces_aimed: usize,
    /// Deepest root-to-leaf path.
    pub max_depth: usize,
    /// Leaves, and how many surface references they hold between them —
    /// a tree whose leaves index nothing cannot find anything.
    pub leaves: usize,
    pub leaf_refs: usize,
    /// Rings that did not close (or walked onto an edge that is not the
    /// surface's), so they have no polygon to test, plus rings shorter than
    /// three corners.
    pub open_rings: usize,
    /// Distinct planes the tree carries.
    pub planes: usize,
    /// Of the missed rays, how many struck within `GRAZE` (a millimetre,
    /// in world units) of a polygon edge — grazing, where the tree may
    /// legitimately have filed that sliver with the neighbour.
    pub missed_grazing: usize,
    /// Disagreements where the nearer surface is clipped at its very
    /// rim. Counted apart because at that margin the answer is decided
    /// by f32 noise, not by the tree.
    pub wrong_surface_grazing: usize,
    /// The largest margin among disagreements that were *not* grazes —
    /// the size of any real defect left.
    pub worst_solid_margin: f32,
    /// The first few disagreements, for a human.
    pub examples: Vec<String>,
}

impl VerifyReport {
    /// Did every ray agree?
    pub fn clean(&self) -> bool {
        self.missed == 0
            && self.wrong_surface == 0
            && self.unreachable_surfaces == 0
    }
}

/// Check every BSP in a `collision_model`.
///
/// `rays_per_bsp` random rays are cast in addition to one per sampled
/// surface (every surface, or an even stride of about `SURFACE_SAMPLE` of
/// them in a larger BSP); pass 0 for the per-surface check alone.
pub fn test_collision_model(
    tag: &TagFile,
    rays_per_bsp: usize,
) -> Result<VerifyReport, VerifyError> {
    let mut report = VerifyReport::default();
    let root = tag.root();
    let regions = root
        .field_path("regions")
        .and_then(|f| f.as_block())
        .ok_or_else(|| VerifyError::Malformed("regions".into()))?;

    for region in regions.iter() {
        let Some(perms) = region.field("permutations").and_then(|f| f.as_block()) else {
            continue;
        };
        for perm in perms.iter() {
            let Some(bsps) = perm.field("bsps").and_then(|f| f.as_block()) else { continue };
            for bsp_el in bsps.iter() {
                let Some(bsp) = bsp_el.descend("bsp") else { continue };
                check_one_bsp(&bsp, rays_per_bsp, &mut report)?;
            }
        }
    }

    if report.bsps == 0 {
        return Err(VerifyError::Empty);
    }
    Ok(report)
}


/// How far each surface's written ring strays from its own plane.
///
/// The checker tests the polygon it walks out of the edge rings. If that
/// walk reconstructs a different polygon than the builder placed — a
/// mis-linked edge on a merged ring, say — the checker would be firing
/// at geometry the tree was never told about, and the disagreement would
/// look like a tree defect.
///
/// Every corner is measured against the surface's plane as the tag stores
/// it (`n·p = d`, flipped with the surface), so a ring that sits wholly off
/// its plane shows, not only one that bends. Returns `(worst deviation,
/// surfaces off by more than a millimetre, the most corners among those,
/// surfaces whose plane index names no plane)`; the last are not measured,
/// since a plane derived from their own corners would agree with them by
/// construction.
pub fn ring_planarity(bsp: &crate::TagStruct<'_>) -> Option<(f32, usize, usize, usize)> {
    Some(planarity_of(&decode(bsp)?))
}

/// [`ring_planarity`] over decoded rings.
fn planarity_of(d: &Decoded) -> (f32, usize, usize, usize) {
    let mut worst = 0.0f32;
    let mut bad = 0usize;
    let mut worst_ring = 0usize;
    let mut no_plane = 0usize;
    for poly in &d.polys {
        if poly.count < 3 {
            continue;
        }
        if !poly.tag_plane {
            no_plane += 1;
            continue;
        }
        let nrm = poly.normal;
        let base = poly.first as usize;
        let off = (0..poly.count as usize)
            .map(|k| (dot(nrm, d.flat[base + k]) - poly.d).abs())
            .fold(0.0f32, f32::max);
        worst = worst.max(off);
        if off > 1e-3 {
            bad += 1;
            worst_ring = worst_ring.max(poly.count as usize);
        }
    }
    (worst, bad, worst_ring, no_plane)
}

/// Each surface's polygon as the checker walks it out of the tag.
pub fn decoded_rings(bsp: &crate::TagStruct<'_>) -> Option<Vec<Vec<[f32; 3]>>> {
    let d = decode(bsp)?;
    Some(
        (0..d.polys.len())
            .map(|si| {
                let p = d.polys[si];
                (0..p.count as usize).map(|k| d.flat[p.first as usize + k]).collect()
            })
            .collect(),
    )
}

/// The surfaces each leaf of a collision BSP indexes.
pub fn leaf_surface_lists(bsp: &crate::TagStruct<'_>) -> Option<Vec<Vec<u32>>> {
    Some(decode(bsp)?.leaf_surfaces)
}

/// A point inside each leaf of a collision BSP.
///
/// Descends from the root carrying a box, halving it at every plane, and
/// takes the centre of whatever box arrives at a leaf. That point is
/// inside the cell by construction, which a centroid of the leaf's
/// surfaces would not be — a cell is bounded by planes, not by the
/// surfaces it happens to index, and plenty of cells index none at all.
///
/// The box starts at `bounds`, which has to contain the level. Leaves
/// the descent never reaches keep `None`.
pub fn leaf_centres(
    bsp: &crate::TagStruct<'_>,
    bounds: [[f32; 2]; 3],
) -> Option<Vec<Option<[f32; 3]>>> {
    let d = decode(bsp)?;
    let mut out = vec![None; d.leaf_surfaces.len()];

    // Iterative, with an explicit stack: a structure BSP is deep enough
    // that recursion here is a stack overflow waiting for a big level.
    let mut stack = vec![(0i32, bounds, 0usize)];
    while let Some((at, box_, depth)) = stack.pop() {
        if depth > MAX_WALK_DEPTH {
            continue;
        }
        if at < 0 {
            if let Some(slot) = flagged(at).and_then(|leaf| out.get_mut(leaf))
                && slot.is_none() {
                    *slot = Some([
                        0.5 * (box_[0][0] + box_[0][1]),
                        0.5 * (box_[1][0] + box_[1][1]),
                        0.5 * (box_[2][0] + box_[2][1]),
                    ]);
                }
            continue;
        }
        let Some(&packed) = d.nodes.get(at as usize) else { continue };
        let (pi, back, front) = unpack_node3d(packed);
        let Some(pl) = d.planes.get(pi as usize) else { continue };

        // Split the box on the axis the plane most nearly faces. An
        // oblique plane does not cut the box into boxes, so this keeps
        // the halves as the tightest axis-aligned boxes that still
        // contain the true cells — the centre stays inside.
        let nrm = [pl[0], pl[1], pl[2]];
        let axis = (0..3)
            .max_by(|&a, &b| nrm[a].abs().total_cmp(&nrm[b].abs()))
            .unwrap_or(0);
        if nrm[axis].abs() <= 0.0 {
            continue;
        }
        // Where the plane crosses that axis through the box centre.
        let mut at_axis = pl[3];
        for k in 0..3 {
            if k != axis {
                at_axis -= nrm[k] * 0.5 * (box_[k][0] + box_[k][1]);
            }
        }
        at_axis /= nrm[axis];
        let cut = at_axis.clamp(box_[axis][0], box_[axis][1]);

        let (mut lo_box, mut hi_box) = (box_, box_);
        lo_box[axis][1] = cut;
        hi_box[axis][0] = cut;
        // Positive side of the plane is the front child.
        let (front_box, back_box) =
            if nrm[axis] > 0.0 { (hi_box, lo_box) } else { (lo_box, hi_box) };
        stack.push((front, front_box, depth + 1));
        stack.push((back, back_box, depth + 1));
    }
    Some(out)
}

/// Leaf references in the bsp3d tree that point past the end of the leaf
/// block.
///
/// A dangling reference is not a near miss: every ray routed into one
/// finds no surfaces at all, so the collision is simply absent there
/// while the tag still looks well formed. Counting them separates a
/// builder that put a surface in the wrong cell from one that wrote a
/// cell that does not exist.
pub fn dangling_leaf_refs(bsp: &crate::TagStruct<'_>) -> Option<(usize, usize, usize)> {
    let d = decode(bsp)?;
    let mut dangling = 0usize;
    let mut worst = 0usize;
    for &packed in &d.nodes {
        let (_, back, front) = unpack_node3d(packed);
        for c in [back, front] {
            if let Some(li) = flagged(c)
                && li >= d.leaf_surfaces.len() {
                    dangling += 1;
                    worst = worst.max(li);
                }
        }
    }
    Some((dangling, worst, d.leaf_surfaces.len()))
}

/// One collision BSP read out of a tag for checking, by this module's own
/// decoder rather than the writer's packer, so it cannot agree with a
/// wrong layout the writer shares. [`decode_bsp`] makes one.
pub struct DecodedBsp(Decoded);

/// Why a surface cannot be reached through its BSP, as [`DecodedBsp::reach`]
/// finds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unreached {
    /// Its edge ring does not close (see [`DecodedBsp::ring`]).
    OpenRing,
    /// Its plane index names no plane, so it has no back to stand behind.
    NoPlane,
    /// The descent from just behind it reached no leaf.
    NoLeaf,
    /// The descent reached a leaf past the end of the leaf block.
    LeafPastBlock { leaf: usize },
    /// The descent reached a leaf whose references do not name it.
    NotIndexed { leaf: usize },
}

impl std::fmt::Display for Unreached {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OpenRing => write!(f, "its edge ring does not close"),
            Self::NoPlane => write!(f, "its plane is past the planes written"),
            Self::NoLeaf => write!(f, "descends to nothing"),
            Self::LeafPastBlock { leaf } => write!(f, "descends to leaf {leaf}, past the leaves written"),
            Self::NotIndexed { leaf } => write!(f, "is not in leaf {leaf}"),
        }
    }
}

/// Decode a BSP-shaped struct (see [`test_collision_bsp`] for where each
/// group keeps one), or `None` when a block it needs is missing or its
/// nodes are in a layout this module does not decode.
pub fn decode_bsp(bsp: &crate::TagStruct<'_>) -> Option<DecodedBsp> {
    decode(bsp).map(DecodedBsp)
}

impl DecodedBsp {
    /// How many bsp3d nodes the tree has.
    pub fn node_count(&self) -> usize {
        self.0.nodes.len()
    }

    /// How many surfaces the BSP has.
    pub fn surface_count(&self) -> usize {
        self.0.rings.len()
    }

    /// The deepest root-to-leaf path ([`bsp3d_depth`]).
    pub fn depth(&self) -> usize {
        self.0.max_depth
    }

    /// Surface `surface`'s vertex ring, walked through the winged edges;
    /// empty when the ring is broken or does not close within 64 steps.
    pub fn ring(&self, surface: usize) -> &[u32] {
        self.0.rings.get(surface).map_or(&[], Vec::as_slice)
    }

    /// Whether the runtime can reach `surface`: descending the tree from a
    /// point just behind its face, at its ring's centre, must land in a
    /// leaf whose bsp2d references name it.
    pub fn reach(&self, surface: usize) -> Result<(), Unreached> {
        let d = &self.0;
        let poly = *d.polys.get(surface).ok_or(Unreached::OpenRing)?;
        if poly.count == 0 {
            return Err(Unreached::OpenRing);
        }
        if !poly.tag_plane {
            return Err(Unreached::NoPlane);
        }
        let ring = &d.flat[poly.first as usize..][..poly.count as usize];
        let mut centre = [0.0f32; 3];
        for p in ring {
            for k in 0..3 {
                centre[k] += p[k];
            }
        }
        let n = poly.count as f32;
        let behind = |k: usize| centre[k] / n - poly.normal[k] * 1e-4;
        let leaf = flagged(descend_point(d, [behind(0), behind(1), behind(2)])).ok_or(Unreached::NoLeaf)?;
        let surfaces = d.leaf_surfaces.get(leaf).ok_or(Unreached::LeafPastBlock { leaf })?;
        if surfaces.contains(&(surface as u32)) { Ok(()) } else { Err(Unreached::NotIndexed { leaf }) }
    }
}

/// Check one BSP-shaped struct.
///
/// A `collision_model` wraps each in a `bsp` struct under
/// `regions/permutations/bsps`; a `scenario_structure_bsp` keeps the
/// sealed world at `resource interface/raw_resources/raw_items/collision
/// bsp` with the same blocks directly on the element. Same structure,
/// same check. Only that small collision-BSP layout is decoded; Reach's,
/// Halo 4's and Halo 2 Anniversary's `large collision bsp` is not.
pub fn test_collision_bsp(
    bsp: &crate::TagStruct<'_>,
    rays: usize,
) -> Result<VerifyReport, VerifyError> {
    let mut report = VerifyReport::default();
    check_one_bsp(bsp, rays, &mut report)?;
    if report.bsps == 0 {
        return Err(VerifyError::Empty);
    }
    Ok(report)
}

/// Whether the bsp's nodes carry the packed `node data designator` this
/// check decodes. An empty node block has nothing to read, so it passes.
fn node_designators_readable(bsp: &crate::TagStruct<'_>) -> bool {
    let Some(nodes) = bsp.field("bsp3d nodes").and_then(|f| f.as_block()) else { return true };
    nodes.element(0).is_none_or(|e| e.read_int_any("node data designator").is_some())
}

fn check_one_bsp(
    bsp: &crate::TagStruct<'_>,
    rays: usize,
    report: &mut VerifyReport,
) -> Result<(), VerifyError> {
    let Some(d) = decode(bsp) else {
        if !node_designators_readable(bsp) {
            return Err(VerifyError::UndecodedLayout(
                "bsp3d nodes without a `node data designator` (this game's node layout is not decoded)"
                    .into(),
            ));
        }
        return Err(VerifyError::Malformed("a bsp block".into()));
    };
    // A BSP with no surfaces has nothing to check. One with surfaces and
    // no tree at all is the extreme of an unusable tree: none of them can
    // ever be hit.
    if d.rings.is_empty() {
        return Ok(());
    }
    // A tree that reaches no leaf cannot be tested, and is not the
    // check's failure — say so rather than count every ray as a
    // disagreement.
    if d.nodes.is_empty() || !reaches_a_leaf(&d) {
        return Err(VerifyError::NoUsableTree {
            nodes: d.nodes.len(),
            surfaces: d.rings.len(),
        });
    }
    report.bsps += 1;
    report.surfaces += d.rings.len();
    report.max_depth = report.max_depth.max(d.max_depth);
    report.leaves += d.leaf_surfaces.len();
    report.leaf_refs += d.leaf_surfaces.iter().map(|l| l.len()).sum::<usize>();
    report.open_rings += d.rings.iter().filter(|r| r.len() < 3).count();
    report.planes += d.planes.len();
    check(&d, rays, report);
    Ok(())
}

/// How many surfaces under a bsp2d tree its own planes send somewhere else:
/// `(misrouted, tested)`.
///
/// For every surface under every bsp2d reference, a point inside it (its
/// centroid -- collision surfaces are convex) is projected as the reference
/// projects and descended by the game's rule: a 2D plane is `n·q − d`, and a
/// point goes right when that is `>= 0`. A correct tree lands each surface's
/// point on that surface. Collecting the surfaces under a tree -- all the
/// other checks do -- cannot see a mirrored plane; this can. Measured on 400
/// shipped H3 collision models: 2 of 20,124 surfaces misroute (degenerate
/// slivers), and no other sign, child order or projection gets past 9,699.
pub fn bsp2d_misroutes(bsp: &crate::TagStruct<'_>) -> Option<(usize, usize)> {
    Some(misroutes(&decode(bsp)?))
}

/// [`bsp2d_misroutes`] over a decoded BSP.
fn misroutes(d: &Decoded) -> (usize, usize) {
    let (mut misrouted, mut tested) = (0usize, 0usize);
    for &(plane, node) in &d.bsp2d_refs {
        if node < 0 || plane == NONE {
            continue;
        }
        let Some(pl) = d.planes.get(ref_index(plane)) else { continue };
        let n = [f64::from(pl[0]), f64::from(pl[1]), f64::from(pl[2])];
        let (axis, sign) = projection_of(n, plane < 0);
        let t = projection_row(axis, sign);
        let mut under = Vec::new();
        let mut budget = 4096;
        collect_2d(&d.bsp2d, node, &mut under, &mut budget);
        for surface in under {
            let Some(ring) = d.rings.get(surface as usize).filter(|ring| ring.len() >= 3) else { continue };
            let mut c = [0.0f32; 3];
            for &v in ring {
                let p = d.vertices[v as usize];
                for k in 0..3 {
                    c[k] += p[k] / ring.len() as f32;
                }
            }
            let q = [c[t[0]], c[t[1]]];
            let mut at = node;
            for _ in 0..256 {
                if at < 0 {
                    break;
                }
                let Some((p, left, right)) = d.bsp2d.get(at as usize) else {
                    at = NONE;
                    break;
                };
                at = if plane2d_distance(p, q) >= 0.0 { *right } else { *left };
            }
            tested += 1;
            if flagged(at) != Some(surface as usize) {
                misrouted += 1;
            }
        }
    }
    (misrouted, tested)
}

// ------------------------------------------------------------- decoding

/// One winged edge as `decode` reads it: start vertex, end vertex, forward
/// edge, reverse edge, left surface, right surface.
type WingedEdge = (i32, i32, i32, i32, i32, i32);

/// Surface `surface`'s vertex ring, walked from `first` through the winged
/// edges, or an empty ring when the walk does not come back to `first`.
///
/// The ring runs start->end along an edge whose left surface is this one
/// and end->start along one whose right surface is, as
/// `geometry::walk_surface_ring` reads it. An edge that names this surface
/// on neither side, a link or vertex out of range, or a walk past 64 steps
/// is a broken ring: kept, its corners so far would close with a chord into
/// a polygon that is not the surface and be tested as if it were. Empty, it
/// counts as an open ring and is left out of the polygons.
fn walk_ring(surface: i32, first: i32, edges: &[WingedEdge], vertex_count: usize) -> Vec<u32> {
    let mut ring = Vec::new();
    let mut at = first;
    for _ in 0..64 {
        let Some(&(start, end, forward, reverse, left, right)) =
            usize::try_from(at).ok().and_then(|i| edges.get(i))
        else {
            return Vec::new();
        };
        let (v, next) = if left == surface {
            (start, forward)
        } else if right == surface {
            (end, reverse)
        } else {
            return Vec::new();
        };
        if v < 0 || v as usize >= vertex_count {
            return Vec::new();
        }
        ring.push(v as u32);
        at = next;
        if at == first {
            return ring;
        }
    }
    Vec::new()
}

fn decode(bsp: &crate::TagStruct<'_>) -> Option<Decoded> {
    let blk = |name: &str| bsp.field(name).and_then(|f| f.as_block());

    let mut vertices = Vec::new();
    for e in blk("vertices")?.iter() {
        let p = e.read_point3d("point");
        vertices.push([p.x, p.y, p.z]);
    }

    let mut edges = Vec::new();
    for e in blk("edges")?.iter() {
        // Unsigned words, read through the one rule that knows it — see
        // `geometry::index_field`. This used to be spelled out here, and the
        // exporter had the opposite reading.
        let g = |n: &str| crate::geometry::index_field(&e, n);
        edges.push((
            g("start vertex"),
            g("end vertex"),
            g("forward edge"),
            g("reverse edge"),
            g("left surface"),
            g("right surface"),
        ));
    }

    let mut planes = Vec::new();
    for e in blk("planes")?.iter() {
        let p = e.read_plane3d("plane");
        planes.push([p.i, p.j, p.k, p.d]);
    }

    // A layout without `node data designator` (Halo 2's node is an opaque
    // `skip`) cannot be decoded here. Reading it as 0 made every node claim
    // plane 0 with both children node 0, and the tag was then blamed for a
    // tree that reaches no leaf.
    let mut nodes = Vec::new();
    for e in blk("bsp3d nodes")?.iter() {
        nodes.push(e.read_int_any("node data designator")? as i64);
    }

    // The rings, walked through the winged edge: an edge's `forward`
    // continues the surface on its left, its `reverse` the one on its
    // right.
    let surfaces = blk("surfaces")?;
    let mut rings: Vec<Vec<u32>> = Vec::new();
    // A surface names its plane with a flag bit saying it faces the
    // plane's back. That, not the ring's winding, is which way the
    // surface looks — and collision is one sided, so it decides whether
    // a ray can hit it at all.
    let mut facing: Vec<(u32, bool)> = Vec::new();
    for (si, sf) in surfaces.iter().enumerate() {
        // A surface names its plane in a signed *word*: fifteen bits of
        // index, bit 15 saying the surface faces the plane's back. The
        // same s15 transport a bsp2d child uses.
        //
        // Masking 31 bits instead read a flipped surface's index as
        // 0x7FFF-something, `planes` had no such entry, and the code
        // below quietly fell back to deriving the normal from the ring's
        // first three corners. For a triangle that is the same plane, so
        // nothing showed. For a merged ring whose leading corners are
        // nearly collinear it is not: it reported 54 of `anchor_point`'s
        // rings sitting up to 4.4 mm off their own plane, when the
        // builder had them within 6 microns.
        let plane_field = crate::collision_import::surface_plane_field(&sf);
        let plane = unpack_s15(sf.read_int_any(plane_field).unwrap_or(0) as i16);
        facing.push(if plane == NONE { (u32::MAX, false) } else { (ref_index(plane) as u32, plane < 0) });
        // At the field's own width, as the edge links are: a structure
        // BSP has more than 32,767 edges (read signed, this walk stopped
        // before it started), and a large BSP stores the field as a long,
        // where narrowing to a word wrapped edge 65,536 back to edge 0.
        // `index_field` already reads NONE as -1.
        let first = crate::geometry::index_field(&sf, "first edge");
        rings.push(walk_ring(si as i32, first, &edges, vertices.len()));
    }

    // Which surfaces each leaf indexes. A bsp2d node's children are
    // either another node or a surface, flagged in the top bit.
    // A bsp2d child is a signed *word*, not a long: `0xFFFF` is none,
    // bit 15 says the low 15 bits are a surface rather than a node.
    // Reading it as a 32-bit value sign-extends the flag and the index
    // comes out as a nonsense 0x7FFF-something.
    let s15 = |v: i128| unpack_s15(v as i16);
    let mut bsp2d: Vec<(RealPlane2d, i32, i32)> = Vec::new();
    if let Some(b) = blk("bsp2d nodes") {
        for e in b.iter() {
            let plane = match e.field("plane").and_then(|f| f.value()) {
                Some(crate::TagFieldData::RealPlane2d(p)) => p,
                _ => RealPlane2d::default(),
            };
            bsp2d.push((
                plane,
                e.read_int_any("left child").map(s15).unwrap_or(NONE),
                e.read_int_any("right child").map(s15).unwrap_or(NONE),
            ));
        }
    }
    let mut bsp2d_refs: Vec<(i32, i32)> = Vec::new();
    if let Some(b) = blk("bsp2d references") {
        for e in b.iter() {
            bsp2d_refs.push((
                e.read_int_any("plane").map(s15).unwrap_or(NONE),
                e.read_int_any("bsp2d node").map(s15).unwrap_or(NONE),
            ));
        }
    }

    let mut leaf_surfaces = Vec::new();
    if let Some(b) = blk("leaves") {
        for e in b.iter() {
            // Both come from the tag, so the run is clamped to the
            // references that exist: a start near i32::MAX would overflow
            // the add, and a huge count would spin through misses.
            let first = e.read_int_any("first bsp2d reference").unwrap_or(-1);
            let count = e.read_int_any("bsp2d reference count").unwrap_or(0);
            let mut list = Vec::new();
            let start = usize::try_from(first).unwrap_or(usize::MAX);
            let take = usize::try_from(count).unwrap_or(0);
            for &(_, node) in bsp2d_refs.iter().skip(start).take(take) {
                let mut budget = 4096u32;
                collect_2d(&bsp2d, node, &mut list, &mut budget);
            }
            list.sort_unstable();
            list.dedup();
            leaf_surfaces.push(list);
        }
    }

    // Flatten the rings once and precompute each surface's plane and
    // bounds.
    let mut flat: Vec<[f32; 3]> = Vec::new();
    let mut polys: Vec<Poly> = Vec::with_capacity(rings.len());
    for ring in &rings {
        let first = flat.len() as u32;
        for &v in ring {
            flat.push(vertices[v as usize]);
        }
        let count = ring.len() as u32;
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for k in 0..count as usize {
            let p = flat[first as usize + k];
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        let (normal, d, tag_plane) = if count >= 3 {
            let p0 = flat[first as usize];
            // The surface's own plane, flipped when it faces the back.
            let (pi, flipped) = facing[polys.len()];
            match planes.get(pi as usize) {
                Some(pl) => {
                    let s = if flipped { -1.0 } else { 1.0 };
                    let u = [pl[0] * s, pl[1] * s, pl[2] * s];
                    (u, pl[3] * s, true)
                }
                None => {
                    let p1 = flat[first as usize + 1];
                    let p2 = flat[first as usize + 2];
                    let nn = cross(sub(p1, p0), sub(p2, p0));
                    let l = dot(nn, nn).sqrt();
                    if l > 0.0 {
                        let u = [nn[0] / l, nn[1] / l, nn[2] / l];
                        (u, dot(u, p0), false)
                    } else {
                        ([0.0; 3], 0.0, false)
                    }
                }
            }
        } else {
            ([0.0; 3], 0.0, false)
        };
        polys.push(Poly { first, count, normal, d, lo, hi, tag_plane });
    }

    let mut d = Decoded {
        vertices,
        rings,
        flat,
        polys,
        planes,
        nodes,
        bsp2d,
        bsp2d_refs,
        leaf_surfaces,
        max_depth: 0,
    };
    d.max_depth = bsp3d_depth(&d.nodes);
    Some(d)
}

/// Every surface a bsp2d subtree resolves to.
///
/// Bounded by node visits, not depth. This descends both children, so a
/// depth guard alone leaves a mis-decoded cycle costing 2^depth rather
/// than looping — which reads as a hang on a model small enough that
/// nothing else could be slow.
fn collect_2d(nodes: &[(RealPlane2d, i32, i32)], at: i32, out: &mut Vec<u32>, budget: &mut u32) {
    if *budget == 0 {
        return;
    }
    *budget -= 1;
    if at == NONE {
        return;
    }
    if let Some(surface) = flagged(at) {
        out.push(surface as u32);
        return;
    }
    let Some(&(_, l, r)) = nodes.get(at as usize) else { return };
    collect_2d(nodes, l, out, budget);
    collect_2d(nodes, r, out, budget);
}

/// Can the tree get from its root to any leaf at all?
///
/// A node whose children point back at itself — which is what an
/// all-zero node array decodes to — leaves every descent going nowhere.
fn reaches_a_leaf(d: &Decoded) -> bool {
    let mut seen = vec![false; d.nodes.len()];
    let mut stack = vec![0i32];
    while let Some(at) = stack.pop() {
        if at == NONE {
            continue;
        }
        if at < 0 {
            return true;
        }
        let idx = at as usize;
        if idx >= d.nodes.len() || seen[idx] {
            continue;
        }
        seen[idx] = true;
        let (_, back, front) = unpack_node3d(d.nodes[idx]);
        stack.push(back);
        stack.push(front);
    }
    false
}

/// Deepest root-to-leaf path of a BSP's `bsp3d nodes`, each a packed
/// `node data designator` ([`crate::collision_codec::unpack_node3d`]); a
/// child that is a leaf, none, or past the block ends the path there.
///
/// Memoised, because this descends both children: a depth guard alone
/// makes a mis-decoded cycle cost 2^depth, which is a hang rather than a
/// wrong answer. Caching each node's depth makes it linear whatever the
/// bytes say.
pub fn bsp3d_depth(nodes: &[i64]) -> usize {
    let mut memo: Vec<u32> = vec![u32::MAX; nodes.len()];
    let mut stack: Vec<(usize, bool)> = vec![(0, false)];
    while let Some((at, expanded)) = stack.pop() {
        if at >= nodes.len() {
            continue;
        }
        let (_, back, front) = unpack_node3d(nodes[at]);
        if !expanded {
            if memo[at] != u32::MAX {
                continue;
            }
            memo[at] = 0; // marks in-progress, so a cycle cannot loop
            stack.push((at, true));
            for c in [back, front] {
                if c >= 0 && (c as usize) < nodes.len() && memo[c as usize] == u32::MAX {
                    stack.push((c as usize, false));
                }
            }
        } else {
            let at_depth = |c: i32| -> u32 {
                if c >= 0 && (c as usize) < nodes.len() {
                    memo[c as usize]
                } else {
                    0
                }
            };
            memo[at] = 1 + at_depth(back).max(at_depth(front));
        }
    }
    memo.first().copied().unwrap_or(0) as usize
}

// -------------------------------------------------------------- the test

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Where a ray meets a polygon, if it does.
///
/// The polygon is planar by construction, so this is a plane hit
/// followed by an inside test against every edge — no triangulation,
/// which would need a winding this does not want to assume.
fn ray_polygon(d: &Decoded, si: usize, o: [f32; 3], dir: [f32; 3]) -> Option<f32> {
    let poly = *d.polys.get(si)?;
    if poly.count < 3 {
        return None;
    }
    let n = poly.normal;
    let denom = dot(n, dir);
    // One sided. A ray arriving at the back of a surface passes through
    // it — which is also why the tree need not route to it, so counting
    // such a hit as truth would make a correct tree look wrong.
    if denom > -1e-12 {
        return None;
    }
    let t = (poly.d - dot(n, o)) / denom;
    if t < 1e-5 {
        return None;
    }
    let x = [o[0] + dir[0] * t, o[1] + dir[1] * t, o[2] + dir[2] * t];
    // Cheap reject before the edge walk. The slack absorbs the float
    // error in landing exactly on a boundary vertex, and has to grow with
    // the coordinates: on an axis-aligned floor `lo == hi` on its normal
    // axis, and at level scale a flat 1e-5 is below the f32 spacing there,
    // so the hit point would have to land on the plane exactly or the
    // floor vanished from both sides of the check at once.
    for a in 0..3 {
        if x[a] < poly.lo[a] - box_slack(poly.lo[a], poly.hi[a], x[a])
            || x[a] > poly.hi[a] + box_slack(poly.lo[a], poly.hi[a], x[a])
        {
            return None;
        }
    }
    // Inside if it stays on the same side of every edge.
    let base = poly.first as usize;
    let count = poly.count as usize;
    let mut sign = 0.0f32;
    for k in 0..count {
        let a = d.flat[base + k];
        let b = d.flat[base + (k + 1) % count];
        let s = dot(cross(sub(b, a), sub(x, a)), n);
        if s.abs() < 1e-9 {
            continue;
        }
        if sign == 0.0 {
            sign = s.signum();
        } else if s.signum() != sign {
            return None;
        }
    }
    Some(t)
}

/// How far outside a polygon's bounds, on one axis, a hit still counts as
/// on it: a share of the polygon's span plus a few f32 steps at the size of
/// the coordinates involved, the same shape as the importer's
/// quantisation epsilon.
fn box_slack(lo: f32, hi: f32, x: f32) -> f32 {
    let magnitude = lo.abs().max(hi.abs()).max(x.abs());
    (hi - lo).abs() * 1e-4 + magnitude * 4.0 * f32::EPSILON + 1e-5
}

/// Whether the tree's answer is the surfaces' answer. The same surface is
/// always agreement (both sides run the one polygon test, so its `t` is
/// identical). A different surface agrees only at the same distance within
/// float error, which happens where two coplanar surfaces share an edge. A
/// tolerance relative to the model's size used to wave through a tree that
/// skipped a floor for a ledge a third of a unit behind it on a level.
fn same_answer(truth: Hit, tree: Hit) -> bool {
    truth.surface == tree.surface || (truth.t - tree.t).abs() <= GRAZE.max(1e-5 * truth.t)
}

/// The nearest surface the ray meets, over every surface — no tree.
fn brute_force(d: &Decoded, o: [f32; 3], dir: [f32; 3]) -> Option<Hit> {
    let mut best: Option<Hit> = None;
    for si in 0..d.rings.len() {
        if let Some(t) = ray_polygon(d, si, o, dir)
            && best.is_none_or(|h| t < h.t) {
                best = Some(Hit { t, surface: si as u32 });
            }
    }
    best
}

/// What [`through_tree`] found: the nearest hit among the candidates, and
/// the candidate set itself, sorted, so a disagreement can say whether the
/// tree offered the surface at all.
struct TreeHit {
    hit: Option<Hit>,
    candidates: Vec<u32>,
}

impl TreeHit {
    fn offered(&self, surface: u32) -> bool {
        self.candidates.binary_search(&surface).is_ok()
    }
}

/// The nearest surface the ray meets, out of the candidates the tree
/// gives it.
///
/// The candidate set is every surface indexed by a cell the ray segment
/// passes through, gathered by [`visit_cells`], which splits the segment
/// at each node's plane the way the runtime does.
///
/// The candidate set is the thing under test. If the tree routes a ray
/// past the surface it is about to hit, that surface never enters the set
/// and the answer differs from a scan of every surface.
fn through_tree(d: &Decoded, o: [f32; 3], dir: [f32; 3], reach: f32) -> TreeHit {
    let mut candidates: Vec<u32> = Vec::new();
    visit_cells(d, 0, o, dir, 0.0, reach, 0, &mut |leaf| {
        if let Some(list) = d.leaf_surfaces.get(leaf) {
            candidates.extend_from_slice(list);
        }
    });
    candidates.sort_unstable();
    candidates.dedup();

    let mut best: Option<Hit> = None;
    for &si in &candidates {
        if let Some(t) = ray_polygon(d, si as usize, o, dir)
            && t <= reach && best.is_none_or(|h| t < h.t) {
                best = Some(Hit { t, surface: si });
            }
    }
    TreeHit { hit: best, candidates }
}

/// Every cell the ray segment truly passes through.
///
/// Sampling the ray at a stride cannot do this. The builder registers a
/// surface in the cell a point 1e-4 behind its face descends into, and at
/// structure scale the tree is subdivided finely enough that such a cell
/// is thinner than any practical step — a march over `armory` steps
/// 0.0028 at a time and jumps clean over the cell that holds the answer.
/// Raising the step count 4x moved the agreement 1.6 points and would
/// have needed 74 million samples to close, which is the shape of a
/// method that is wrong rather than merely slow.
///
/// So this splits the segment at the exact parameter where it crosses
/// each node's plane and recurses into the near half then the far half,
/// which visits every cell however thin, and is what the runtime does.
///
/// `depth` is how many nodes deep the walk is. A malformed tree can name a
/// node as its own descendant, and when the crossing falls outside the
/// segment that recursion would repeat on the same interval until the stack
/// overflowed; past [`MAX_WALK_DEPTH`] the branch is abandoned, as
/// [`descend_point`] abandons a point.
#[allow(clippy::too_many_arguments)]
fn visit_cells(
    d: &Decoded,
    at: i32,
    o: [f32; 3],
    dir: [f32; 3],
    tmin: f32,
    tmax: f32,
    depth: usize,
    out: &mut impl FnMut(usize),
) {
    if tmin > tmax || depth > MAX_WALK_DEPTH {
        return;
    }
    if at < 0 {
        if let Some(leaf) = flagged(at) {
            out(leaf);
        }
        return;
    }
    let Some(&packed) = d.nodes.get(at as usize) else { return };
    let (pi, back, front) = unpack_node3d(packed);
    let Some(pl) = d.planes.get(pi as usize) else { return };

    let nrm = [pl[0], pl[1], pl[2]];
    let denom = dot(nrm, dir);
    let dist = dot(nrm, o) - pl[3];
    // Which side the segment starts on decides which child is near.
    // Which side the segment starts on. When it starts *exactly* on the
    // plane — which is every far half of a split, by construction — the
    // position says nothing and the direction decides: a ray with denom
    // > 0 is heading into the front. Reading the degenerate zero as
    // "front" instead sends every far half back into the front subtree,
    // and the whole back side of the tree is never visited.
    let at_min = dist + denom * tmin;
    let side = if at_min != 0.0 { at_min > 0.0 } else { denom > 0.0 };
    let (near, far) = if side { (front, back) } else { (back, front) };

    if denom == 0.0 {
        visit_cells(d, near, o, dir, tmin, tmax, depth + 1, out);
        return;
    }
    let t = -dist / denom;
    if t <= tmin || t >= tmax {
        // The crossing is outside the segment: one side only.
        visit_cells(d, near, o, dir, tmin, tmax, depth + 1, out);
    } else {
        visit_cells(d, near, o, dir, tmin, t, depth + 1, out);
        visit_cells(d, far, o, dir, t, tmax, depth + 1, out);
    }
}

/// The leaf a point lands in, walking the same tree the ray does.
///
/// Used only to explain a disagreement: it separates "the descent went
/// to the wrong leaf" from "the descent was right but that leaf does not
/// index the surface".
fn descend_point(d: &Decoded, x: [f32; 3]) -> i32 {
    let mut at = 0i32;
    for _ in 0..MAX_WALK_DEPTH {
        if at < 0 {
            return at;
        }
        let Some(&packed) = d.nodes.get(at as usize) else { return NONE };
        let (pi, back, front) = unpack_node3d(packed);
        let Some(pl) = d.planes.get(pi as usize) else { return NONE };
        let dist = dot([pl[0], pl[1], pl[2]], x) - pl[3];
        at = if dist >= 0.0 { front } else { back };
    }
    NONE
}


/// How far the point is from its polygon's nearest edge, in world units.
///
/// A ray that clips a surface's very edge is ambiguous: the polygon test
/// says hit, and the tree may legitimately have filed that sliver of
/// space with the neighbour. Reporting the margin is what distinguishes
/// "the tree is wrong" from "this ray grazed".
fn edge_margin(d: &Decoded, si: usize, x: [f32; 3]) -> f32 {
    let Some(poly) = d.polys.get(si) else { return 0.0 };
    let (base, count) = (poly.first as usize, poly.count as usize);
    if count < 3 {
        return 0.0;
    }
    let mut nearest = f32::MAX;
    for k in 0..count {
        let a = d.flat[base + k];
        let b = d.flat[base + (k + 1) % count];
        let ab = sub(b, a);
        let len = dot(ab, ab).sqrt();
        if len <= 0.0 {
            continue;
        }
        let t = (dot(sub(x, a), ab) / (len * len)).clamp(0.0, 1.0);
        let proj = [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t];
        let dv = sub(x, proj);
        nearest = nearest.min(dot(dv, dv).sqrt());
    }
    // Absolute, in world units. As a fraction of the model this was
    // meaningless across scales: a thousandth of a two-unit weapon is two
    // millimetres and genuinely ambiguous, while a thousandth of a
    // 150-unit level is fifteen centimetres and nowhere near an edge.
    // The question being asked is whether f32 could have decided the
    // side, and that is an absolute distance.
    if nearest == f32::MAX { 0.0 } else { nearest }
}

/// Tally a ray whose tree answer is a different surface from the true hit
/// `a`: grazing when the hit lies within [`GRAZE`] of the surface's edge,
/// otherwise its edge margin raises the worst solid margin. Returns whether
/// it grazed.
fn tally_wrong_surface(d: &Decoded, o: [f32; 3], dir: [f32; 3], a: Hit, report: &mut VerifyReport) -> bool {
    let m = edge_margin(
        d,
        a.surface as usize,
        [o[0] + dir[0] * a.t, o[1] + dir[1] * a.t, o[2] + dir[2] * a.t],
    );
    if m < GRAZE {
        report.wrong_surface_grazing += 1;
    } else {
        report.worst_solid_margin = report.worst_solid_margin.max(m);
    }
    m < GRAZE
}

fn check(d: &Decoded, rays: usize, report: &mut VerifyReport) {
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for v in &d.vertices {
        for a in 0..3 {
            lo[a] = lo[a].min(v[a]);
            hi[a] = hi[a].max(v[a]);
        }
    }
    let extent = (0..3).fold(0.0f32, |m, a| m.max(hi[a] - lo[a])).max(1e-4);
    let centre = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
    // How far a ray is followed: every ray here starts outside and is
    // aimed across the model.
    let reach = extent * 5.0;

    // One ray per surface, fired at its own centre from outside along
    // its normal. If the tree cannot deliver a ray to the surface it is
    // aimed at, that collision is not there.
    //
    // Sampled with a stride on big models: the ground-truth side is a
    // scan of every surface, so testing all of them is quadratic and
    // `stanchion` alone would be 289 million polygon tests. A stride
    // covers the model evenly and is deterministic, so a failure is
    // reproducible.
    let stride = (d.rings.len() / SURFACE_SAMPLE).max(1);
    for si in (0..d.rings.len()).step_by(stride) {
        let poly = d.polys[si];
        if poly.count < 3 {
            continue;
        }
        let base = poly.first as usize;
        let count = poly.count as usize;
        let mut c = [0.0f32; 3];
        for k in 0..count {
            let q = d.flat[base + k];
            for a in 0..3 {
                c[a] += q[a] / count as f32;
            }
        }
        let n = poly.normal;
        if dot(n, n) <= 0.0 {
            continue;
        }
        report.surfaces_aimed += 1;
        // Fired from just in front of the surface, not from outside the
        // model: from outside, any surface facing the same way in front of
        // it (a roof over a floor, an outer shell over an inner face)
        // answers for both sides and the target itself is never tested.
        // Ten graze widths is clear of float error at level scale and
        // close enough that little else fits in between.
        let back = GRAZE * 10.0;
        let o = [c[0] + n[0] * back, c[1] + n[1] * back, c[2] + n[2] * back];
        let dir = [-n[0], -n[1], -n[2]];

        report.rays += 1;
        let truth = brute_force(d, o, dir);
        let walk = through_tree(d, o, dir, reach);
        match (truth, walk.hit) {
            (Some(a), Some(b)) => {
                if same_answer(a, b) {
                    report.agreed += 1;
                } else {
                    report.wrong_surface += 1;
                    let graze = tally_wrong_surface(d, o, dir, a, report);
                    // Only the non-grazing ones are worth an example: a
                    // rim clip is ambiguous by nature and tool's own
                    // trees show it too, so it would crowd out the real
                    // defects.
                    if !graze && report.examples.len() < 8 {
                        // The tree finds the surface aimed at but misses
                        // a nearer one. Same discriminator as a miss: is
                        // the surface the tree skipped in any leaf at
                        // all, was it offered, and does the cell just
                        // past where the ray crosses it know about it?
                        let anywhere = d
                            .leaf_surfaces
                            .iter()
                            .filter(|l| l.contains(&a.surface))
                            .count();
                        let offered = walk.offered(a.surface);
                        let step = 1e-4f32;
                        let probe = |m: f32| {
                            let q = [
                                o[0] + dir[0] * (a.t + m),
                                o[1] + dir[1] * (a.t + m),
                                o[2] + dir[2] * (a.t + m),
                            ];
                            let c = descend_point(d, q);
                            if let Some(li) = flagged(c) {
                                (
                                    li as i64,
                                    d.leaf_surfaces
                                        .get(li)
                                        .map(|l| l.contains(&a.surface))
                                        .unwrap_or(false),
                                )
                            } else {
                                (-1, false)
                            }
                        };
                        let (lb, kb) = probe(-step);
                        let (la, ka) = probe(step);
                        let margin = edge_margin(
                            d,
                            a.surface as usize,
                            [
                                o[0] + dir[0] * a.t,
                                o[1] + dir[1] * a.t,
                                o[2] + dir[2] * a.t,
                            ],
                        );
                        report.examples.push(format!(
                            "surface {si}: surfaces say {} at {:.5}, tree says {} at {:.5}; missed one is in {anywhere} leaves, offered={offered}, margin={margin:.6}, cell before={lb} knows={kb}, cell after={la} knows={ka}",
                            a.surface, a.t, b.surface, b.t
                        ));
                    }
                }
            }
            (Some(a), None) => {
                report.missed += 1;
                // Unreachable means the surface aimed at; a miss of some
                // other surface in the way is a miss, not this.
                if a.surface as usize == si {
                    report.unreachable_surfaces += 1;
                }
                let x = [o[0] + dir[0] * a.t, o[1] + dir[1] * a.t, o[2] + dir[2] * a.t];
                if edge_margin(d, a.surface as usize, x) < GRAZE {
                    report.missed_grazing += 1;
                }
                if report.examples.len() < 8 {
                    // Where does the hit point itself land, and does that
                    // leaf know about the surface?
                    let x = [
                        o[0] + dir[0] * a.t,
                        o[1] + dir[1] * a.t,
                        o[2] + dir[2] * a.t,
                    ];
                    let leaf = descend_point(d, x);
                    let knows = flagged(leaf)
                        .and_then(|li| d.leaf_surfaces.get(li))
                        .is_some_and(|l| l.contains(&a.surface));
                    let offered = walk.offered(a.surface);
                    let n_cand = walk.candidates.len();

                    // The discriminator: is the surface in *any* leaf?
                    // "no leaf has it" is the builder losing it; "some
                    // leaf has it but not this one" is the tree routing
                    // the ray past it. They need different fixes.
                    let anywhere = d
                        .leaf_surfaces
                        .iter()
                        .filter(|l| l.contains(&a.surface))
                        .count();
                    report.examples.push(format!(
                        "surface {si}: truth {} at {:.5}; indexed by {anywhere} leaves; the tree offered {n_cand} candidates {} include it; the hit point lands in leaf {} which {} index it",
                        a.surface,
                        a.t,
                        if offered { "which DO" } else { "which do NOT" },
                        flagged(leaf).map_or(-1, |li| li as i64),
                        if knows { "does" } else { "does NOT" }
                    ));
                }
            }
            // The tree's candidates are a subset of the surfaces the brute
            // force scans with the same test, so a tree hit with no surface
            // hit cannot happen; were it to, it is a disagreement.
            (None, Some(b)) => {
                report.wrong_surface += 1;
                if report.examples.len() < 8 {
                    report.examples
                        .push(format!("surface {si}: tree invented {} at {:.5}", b.surface, b.t));
                }
            }
            (None, None) => report.agreed += 1,
        }
    }

    // And rays from every direction, to catch a tree that happens to work
    // for face-on shots. Deterministic, so a failure can be reproduced.
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f32 / (1u64 << 53) as f32
    };
    for _ in 0..rays {
        let dir = {
            let z = next() * 2.0 - 1.0;
            let a = next() * std::f32::consts::TAU;
            let r = (1.0 - z * z).max(0.0).sqrt();
            [r * a.cos(), r * a.sin(), z]
        };
        let o = [
            centre[0] - dir[0] * extent * 2.0 + (next() - 0.5) * extent,
            centre[1] - dir[1] * extent * 2.0 + (next() - 0.5) * extent,
            centre[2] - dir[2] * extent * 2.0 + (next() - 0.5) * extent,
        ];
        report.rays += 1;
        let truth = brute_force(d, o, dir);
        let tree = through_tree(d, o, dir, reach).hit;
        match (truth, tree) {
            (Some(a), Some(b)) => {
                if same_answer(a, b) {
                    report.agreed += 1;
                } else {
                    report.wrong_surface += 1;
                    tally_wrong_surface(d, o, dir, a, report);
                    if report.examples.len() < 8 {
                        report.examples.push(format!(
                            "ray: surfaces say {} at {:.5}, tree says {} at {:.5}",
                            a.surface, a.t, b.surface, b.t
                        ));
                    }
                }
            }
            (Some(a), None) => {
                report.missed += 1;
                let x = [o[0] + dir[0] * a.t, o[1] + dir[1] * a.t, o[2] + dir[2] * a.t];
                let margin = edge_margin(d, a.surface as usize, x);
                if margin < GRAZE {
                    report.missed_grazing += 1;
                }
                if report.examples.len() < 8 {
                    report.examples.push(format!(
                        "ray: surfaces say {} at {:.5}, tree found nothing (edge margin {margin:.2e})",
                        a.surface, a.t
                    ));
                }
            }
            // Cannot happen (see the per-surface pass); a disagreement if it did.
            (None, Some(_)) => report.wrong_surface += 1,
            (None, None) => report.agreed += 1,
        }
    }
}

#[cfg(test)]
mod bsp2d_routing_tests {
    use super::*;

    /// The rule `bsp2d_misroutes` descends by is the game's: on the kit's own
    /// collision models nearly every surface routes home. This is what makes it
    /// a check rather than a restatement of the builder.
    #[test]
    fn shipped_bsp2d_trees_route_their_surfaces_home() {
        let Some(kit) = std::env::var_os("BLAM_TEST_H3EK").map(std::path::PathBuf::from) else {
            eprintln!("skipped: no BLAM_TEST_H3EK");
            return;
        };
        let mut files = Vec::new();
        let mut stack = vec![kit.join("tags").join("objects")];
        while let Some(dir) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&dir) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x == "collision_model") {
                    files.push(p);
                }
            }
        }
        files.sort();
        files.truncate(100);
        let (mut misrouted, mut tested) = (0usize, 0usize);
        for file in &files {
            let Ok(tag) = crate::TagFile::read(file) else { continue };
            let root = tag.root();
            let Some(regions) = root.field("regions").and_then(|f| f.as_block()) else { continue };
            for region in regions.iter() {
                for perm in region.field("permutations").and_then(|f| f.as_block()).iter().flat_map(|b| b.iter()) {
                    for el in perm.field("bsps").and_then(|f| f.as_block()).iter().flat_map(|b| b.iter()) {
                        let Some(bsp) = el.descend("bsp") else { continue };
                        if let Some((m, t)) = bsp2d_misroutes(&bsp) {
                            misrouted += m;
                            tested += t;
                        }
                    }
                }
            }
        }
        assert!(tested > 1000, "only {tested} surfaces under trees in the kit's first models");
        assert!(misrouted * 1000 <= tested, "{misrouted} of {tested} shipped surfaces misroute");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision_codec::flag_ref;

    /// A triangle's three edges, surface 0 on the left of each, walk to its
    /// ring; an edge that names neither side as surface 0, or a walk that
    /// never returns to its first edge, is an open (empty) ring rather than
    /// a polygon closed by a chord.
    #[test]
    fn a_ring_that_does_not_close_or_strays_onto_another_surface_is_open() {
        // Edges 0: 0->1, 1: 1->2, 2: 2->0, each continuing to the next.
        let edges: Vec<WingedEdge> = vec![(0, 1, 1, -1, 0, -1), (1, 2, 2, -1, 0, -1), (2, 0, 0, -1, 0, -1)];
        assert_eq!(walk_ring(0, 0, &edges, 3), vec![0, 1, 2]);
        // Edge 1 names surfaces 5 and 6, not 0.
        let mut mislinked = edges.clone();
        mislinked[1] = (1, 2, 2, -1, 5, 6);
        assert!(walk_ring(0, 0, &mislinked, 3).is_empty());
        // Edge 2 leads off the end instead of back to edge 0.
        let mut broken = edges;
        broken[2] = (2, 0, 7, -1, 0, -1);
        assert!(walk_ring(0, 0, &broken, 3).is_empty());
    }

    /// A ring lying flat but a centimetre off the plane the tag gives its
    /// surface is reported, though it bends nowhere; one with no plane is
    /// counted apart rather than measured against its own corners.
    #[test]
    fn a_ring_wholly_off_its_plane_is_measured_against_the_tags_plane() {
        let mut d = floors(&[1.0], vec![0], 0);
        assert_eq!(planarity_of(&d), (0.0, 0, 0, 0));
        d.polys[0].d = 1.01;
        let (worst, bad, corners, _) = planarity_of(&d);
        assert!((worst - 0.01).abs() < 1e-5, "{worst}");
        assert_eq!((bad, corners), (1, 4));
        d.polys[0].tag_plane = false;
        assert_eq!(planarity_of(&d).3, 1);
    }

    /// Square floors over x, y in `[290, 310]`, one per height, facing +z,
    /// under a one-node tree whose leaf 0 indexes `leaf`.
    fn floors(zs: &[f32], leaf: Vec<u32>, packed_root: i64) -> Decoded {
        let mut vertices = Vec::new();
        let mut rings = Vec::new();
        let mut flat = Vec::new();
        let mut polys = Vec::new();
        let mut planes = Vec::new();
        for &z in zs {
            let base = vertices.len() as u32;
            let corners = [[290.0, 290.0, z], [310.0, 290.0, z], [310.0, 310.0, z], [290.0, 310.0, z]];
            vertices.extend_from_slice(&corners);
            rings.push((base..base + 4).collect());
            polys.push(Poly {
                first: flat.len() as u32,
                count: 4,
                normal: [0.0, 0.0, 1.0],
                d: z,
                lo: [290.0, 290.0, z],
                hi: [310.0, 310.0, z],
                tag_plane: true,
            });
            flat.extend_from_slice(&corners);
            planes.push([0.0, 0.0, 1.0, z]);
        }
        Decoded {
            vertices,
            rings,
            flat,
            polys,
            planes,
            nodes: vec![packed_root],
            bsp2d: Vec::new(),
            bsp2d_refs: Vec::new(),
            leaf_surfaces: vec![leaf],
            max_depth: 1,
        }
    }

    /// Two coplanar floors either side of `x = 25` under one bsp2d node on
    /// that line, written with the tag constant `d`: the line is `x = 25`
    /// only when `d` is `+25`, the game reading `n·q − d`.
    fn halves_split_by(d: f32) -> Decoded {
        let mut decoded = floors(&[0.0], vec![], 0);
        let (left, right) = ([[20.0, 0.0, 0.0], [25.0, 0.0, 0.0], [25.0, 10.0, 0.0], [20.0, 10.0, 0.0]],
            [[25.0, 0.0, 0.0], [30.0, 0.0, 0.0], [30.0, 10.0, 0.0], [25.0, 10.0, 0.0]]);
        decoded.vertices = left.iter().chain(&right).copied().collect();
        decoded.rings = vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]];
        decoded.bsp2d =
            vec![(RealPlane2d { i: 1.0, j: 0.0, d }, flag_ref(0), flag_ref(1))];
        decoded.bsp2d_refs = vec![(0, 0)];
        decoded
    }

    /// The 2D check reads the tag's plane with the game's sign, so it
    /// passes the correctly signed line and catches the mirrored one: a
    /// check that agreed with both would not be checking the sign.
    #[test]
    fn a_mirrored_bsp2d_plane_misroutes_and_the_right_one_does_not() {
        assert_eq!(misroutes(&halves_split_by(25.0)), (0, 2), "the correctly signed line");
        assert_eq!(misroutes(&halves_split_by(-25.0)), (1, 2), "the line mirrored through the origin");
    }

    /// Node 0 on plane 0 with both children leaf 0.
    const BOTH_LEAF_0: i64 = (0x80_0000i64 << 16) | (0x80_0000i64 << 40);

    /// At level scale the box reject still lets through a hit one f32 step
    /// off an axis-aligned floor's plane. A flat 1e-5 slack rounded away.
    #[test]
    fn a_hit_one_float_step_off_a_level_scale_floor_is_not_rejected() {
        let z = 300.0f32;
        let above = f32::from_bits(z.to_bits() + 1);
        assert!(above <= z + box_slack(z, z, above));
        assert!(f32::from_bits(z.to_bits() - 1) >= z - box_slack(z, z, z));
    }

    /// A tree whose root names itself as both children, with the crossing
    /// outside the segment, ends the walk instead of overflowing the stack.
    #[test]
    fn a_node_that_is_its_own_child_ends_the_walk() {
        let d = floors(&[300.0], vec![0], 0);
        let walk = through_tree(&d, [300.0, 300.0, 900.0], [0.0, 0.0, -1.0], 10.0);
        assert!(walk.hit.is_none());
        assert!(walk.candidates.is_empty());
    }

    /// The walk hands back the candidates it gathered, so a disagreement
    /// can say whether the surface was offered.
    #[test]
    fn the_walk_reports_the_candidates_it_offered() {
        let d = floors(&[300.0], vec![0], BOTH_LEAF_0);
        let walk = through_tree(&d, [300.0, 300.0, 310.0], [0.0, 0.0, -1.0], 100.0);
        assert_eq!(walk.candidates, vec![0]);
        assert!(walk.offered(0));
        assert_eq!(walk.hit.map(|h| h.surface), Some(0));
    }

    /// A different surface a fifth of a unit behind is a wrong answer, even
    /// on a model hundreds of units across.
    #[test]
    fn a_surface_behind_the_nearest_one_is_not_agreement() {
        let truth = Hit { t: 10.0, surface: 0 };
        assert!(!same_answer(truth, Hit { t: 10.2, surface: 1 }));
        assert!(same_answer(truth, Hit { t: 10.0, surface: 0 }));
        assert!(same_answer(truth, Hit { t: 10.0 + 1e-5, surface: 1 }));
    }

    /// A floor under a roof that faces the same way is still tested: the
    /// tree's leaf indexes only the roof, so the floor is unreachable, and
    /// the per-surface ray has to say so rather than agree on the roof.
    #[test]
    fn an_occluded_surface_the_tree_cannot_reach_is_counted_unreachable() {
        let mut d = floors(&[300.0, 301.0], vec![1], BOTH_LEAF_0);
        d.max_depth = bsp3d_depth(&d.nodes);
        let mut report = VerifyReport::default();
        check(&d, 0, &mut report);
        assert_eq!(report.unreachable_surfaces, 1, "{report:#?}");
        // Both floors were aimed at: the unreachable count is out of two.
        assert_eq!(report.surfaces_aimed, 2, "{report:#?}");
    }

    /// A surface is reached when the descent from just behind it lands in a
    /// leaf that names it, and not when the leaf names another, the
    /// descent ends nowhere, its plane is missing or its ring is open.
    #[test]
    fn a_surface_is_reached_only_through_a_leaf_that_names_it() {
        let both = DecodedBsp(floors(&[300.0, 301.0], vec![0, 1], BOTH_LEAF_0));
        assert_eq!((both.reach(0), both.reach(1)), (Ok(()), Ok(())));
        let roof = DecodedBsp(floors(&[300.0, 301.0], vec![1], BOTH_LEAF_0));
        assert_eq!(roof.reach(0), Err(Unreached::NotIndexed { leaf: 0 }));
        assert_eq!(roof.reach(1), Ok(()));
        // The root names itself as both children: no leaf.
        assert_eq!(DecodedBsp(floors(&[300.0], vec![0], 0)).reach(0), Err(Unreached::NoLeaf));
        let mut no_leaves = floors(&[300.0], vec![0], BOTH_LEAF_0);
        no_leaves.leaf_surfaces.clear();
        assert_eq!(DecodedBsp(no_leaves).reach(0), Err(Unreached::LeafPastBlock { leaf: 0 }));
        let mut no_plane = floors(&[300.0], vec![0], BOTH_LEAF_0);
        no_plane.polys[0].tag_plane = false;
        assert_eq!(DecodedBsp(no_plane).reach(0), Err(Unreached::NoPlane));
        let mut open = floors(&[300.0], vec![0], BOTH_LEAF_0);
        open.polys[0].count = 0;
        assert_eq!(DecodedBsp(open).reach(0), Err(Unreached::OpenRing));
        assert_eq!(both.reach(2), Err(Unreached::OpenRing), "a surface past the block");
    }
}
