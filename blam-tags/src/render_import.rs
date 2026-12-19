//! JMS → `render_model`, without `tool.exe`.
//!
//! # The shape of it
//!
//! A JMS has no mesh concept: one flat vertex list, one flat triangle
//! list, and a material index per triangle. Sections come entirely from
//! the material *definition line* — every distinct
//! `(lod, permutation, region)` triple becomes one section, and each
//! permutation writes one of its sections as its mesh. Verified against
//! the shipped corpus: grouping this way reproduces the built tag's mesh
//! count exactly on 86 of 87 comparable models.
//!
//! The pipeline is:
//!
//! 1. **Weld** the whole model at once ([`crate::weld`]) — the point
//!    welder runs across sections, so it cannot be done per mesh. As
//!    tool does, a JMS vertex two sections use goes in once per section,
//!    and triangles the weld makes degenerate are dropped.
//! 2. **Tangent space** ([`crate::tangent`]) over the welded vertices.
//! 3. **Split into meshes** by material label, remapping to a local
//!    vertex list per mesh.
//! 4. **Stripify** ([`crate::strip`]) — H3 ships triangle strips
//!    exclusively.
//! 5. **Encode** positions and texcoords against one model-global
//!    bounding box.
//! 6. Write the tag.
//!
//! # Encoding
//!
//! There is no GPU packing on the PC MCC path — `raw vertices` are plain
//! `float32`. The only compression is an affine remap onto `[0,1]`:
//!
//! ```text
//! stored = (world - lo) / (hi - lo)
//! ```
//!
//! with `lo`/`hi` the **exact per-axis min and max over every vertex of
//! every mesh** — no padding and no snapping. The bounds are taken from
//! the vertices as they arrive, **before** welding. The welder moves a survivor to the mean of everything on it,
//! which pulls the extremes inward; tool's own compression bounds show no
//! such pull, reproducing the raw JMS bounding box to 1e-9 on every model
//! whose source matches its tag. Computing them from welded positions
//! agreed with tool on 86 of 110 shipped models; from the source, 101.
//!
//! `hi = max(hi, lo + 0.01)`. That last clamp is not an edge case: 25 of
//! 200 sampled tags have an axis exactly 0.01 wide, because decals and
//! panels are flat and without it the divide is by zero.
//!
//! `compression info` is **model-global**. The block permits 65,536
//! elements but the `mesh` block has no field selecting one, every
//! shipped tag has exactly one, and the writer asserts index 0 — so one
//! is written and the bounds cover the whole model.
//!
//! Positions scale by 0.01 on the way in, and the texcoord V is flipped
//! (`v := 1 - v`). Both proven against shipped tags to the last digit.
//!
//! # PRT, and what is not written
//!
//! **PRT.** Transfer is solved here — see [`crate::prt`] — and written
//! with the coefficients in `per_mesh_prt_data`. Ambient (`PRT vertex
//! type` `PRT Ambient`) is the default; [`RenderOptions::prt_order`] 1 or 2 writes
//! linear or quadratic instead, the same visibility projected onto more
//! spherical-harmonic bands (31% of shipped meshes between them, against
//! ambient's 48%).
//!
//! Passing `prt_samples: None` writes `PRT vertex type` `No PRT`, which 21% of shipped meshes also use, so it is
//! a shape the engine already handles — but a model imported this way
//! will not have PRT self-shadowing until that is built.
//!
//! The JMS's SKYLIGHT entries become the model's `sky lights`, as tool
//! imports them.
//!
//! Also not written: instance placements, volume samples,
//! the `errors` block, and each material's `render method`: a JMS names a
//! shader, not a tag path, so the references are left null and the slot
//! names go in [`RenderReport::material_names`] and a `skipped` line.

use std::collections::BTreeMap;
use std::path::Path;

use crate::jms::JmsFile;
use crate::jms_split::{material_base_name, material_is_precise, MaterialLabel};
use crate::math::{RealPoint2d, RealPoint3d, RealVector3d};
use crate::strip::stripify;
use crate::tag_writer::{node_links, string_id, RootLinks, try_set, try_set_flags, try_set_index_run, try_set_option};
use crate::tangent;
use crate::weld::{weld, WeldError, WeldInput, WeldSection, WeldTolerances, WeldVertex};
use crate::{TagFieldData, TagFile};

/// JMS units are hundredths of a world unit.
pub use crate::geometry::JMS_TO_WORLD;
/// The minimum width the compression bounds are widened to.
pub const MIN_BOUND_WIDTH: f32 = 0.01;
/// The format's per-mesh vertex ceiling,
/// [`crate::geometry::FORMAT_MAX_VERTICES_PER_MESH`], and the default of
/// [`RenderOptions::max_vertices_per_mesh`].
///
/// Tool's own cap is lower for Halo 3 and ODST: 32,767, refused as "section
/// has too many vertices" ([`crate::geometry::tool_section_vertex_limit`]).
/// [`render_model_from_jms`] applies that cap for the game the schema
/// belongs to on top of the option.
pub const MAX_VERTICES_PER_MESH: usize = crate::geometry::FORMAT_MAX_VERTICES_PER_MESH;
/// A mesh gets at most this many indices.
pub const MAX_INDICES_PER_MESH: usize = 65_535;
/// The most indices one part may name.
///
/// `index count` is a `short_integer`. Past 32,767 it writes negative,
/// and a reader that treats a non-positive count as an empty range drops
/// the run without a word — the same silent loss that cost a mesh on the
/// structure side. Even, so a strip chunk keeps its winding parity.
const MAX_INDICES_PER_PART: usize = 32_766;

/// How to interpret the JMS.
#[derive(Debug, Clone)]
pub struct RenderOptions {
    /// JMS units to world units, for vertices, nodes and markers alike.
    pub scale: f32,
    /// Weld tolerances. See [`crate::weld`].
    ///
    /// `coarse_position` is not read: tool scales the coarse tolerance with
    /// the model's bounding box, so the importer always replaces it with
    /// [`crate::weld::coarse_position_tolerance`] of the geometry's extent.
    /// The other tolerances are used as given.
    pub weld: WeldTolerances,
    /// Refuse a mesh above this many welded vertices. Defaults to
    /// [`MAX_VERTICES_PER_MESH`], the 65,535 the format can index; the
    /// game's tool cap ([`crate::geometry::max_vertices_per_mesh`], 32,767 for
    /// Halo 3 and ODST) applies as well, whichever is lower.
    pub max_vertices_per_mesh: usize,
    /// Rays per vertex for the ambient PRT solve, or `None` to write
    /// every mesh as `No PRT`.
    ///
    /// 21% of shipped meshes really are `No PRT`, so that is a legitimate
    /// output and not just a stub — but 48% are `PRT Ambient`, which is
    /// what this computes.
    pub prt_samples: Option<usize>,
    /// Spherical-harmonic order for the PRT solve: 0 ambient, 1 linear,
    /// 2 quadratic. Shipped meshes are 48% ambient, 8% linear and 23%
    /// quadratic, so ambient is both the cheapest and the commonest.
    pub prt_order: u32,
    /// Threads for the PRT solve — see [`crate::prt::PrtOptions::threads`].
    /// 1 by default; the tag written is the same for any count.
    pub prt_threads: usize,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            scale: JMS_TO_WORLD,
            weld: WeldTolerances::precise(),
            max_vertices_per_mesh: MAX_VERTICES_PER_MESH,
            prt_samples: Some(64),
            prt_order: 0,
            prt_threads: 1,
        }
    }
}

/// Why a `render_model` could not be written.
#[derive(Debug, Clone, PartialEq)]
pub enum RenderError {
    Schema(String),
    MissingField(String),
    /// A mesh exceeds the per-section vertex limit. Split it in the
    /// source — see [`crate::jms_split`].
    MeshTooLarge { region: String, permutation: String, vertices: usize, max: usize },
    /// A mesh needs more indices than the format can hold.
    TooManyIndices { region: String, permutation: String, indices: usize },
    /// More regions than the engine allows. This one is real: three
    /// enforcement sites including the runtime.
    TooManyRegions(usize),
    /// More nodes than a u8 node map can address.
    TooManyNodes(usize),
    BadMaterial(i32),
    Empty,
    /// The point welder failed, as tool's does when it has not converged
    /// in ten passes. See [`crate::weld`].
    Weld(WeldError),
    /// The node graph has more than one root, which H3 tool refuses
    /// ([`crate::jms::single_root`]).
    TwoRoots(crate::jms::TwoRoots),
    /// More SKYLIGHT entries than the `sky lights` block holds; H3 tool's
    /// append fails on the full array and asserts.
    TooManySkyLights { count: usize, max: usize },
}

impl From<WeldError> for RenderError {
    fn from(error: WeldError) -> Self {
        Self::Weld(error)
    }
}

impl From<crate::jms::TwoRoots> for RenderError {
    fn from(error: crate::jms::TwoRoots) -> Self {
        Self::TwoRoots(error)
    }
}

impl From<crate::tag_writer::MissingField> for RenderError {
    fn from(missing: crate::tag_writer::MissingField) -> Self {
        Self::MissingField(missing.0)
    }
}

impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Schema(m) => write!(f, "{m}"),
            Self::TwoRoots(error) => write!(f, "{error}"),
            Self::MissingField(m) => write!(f, "the schema has no field {m:?}"),
            Self::MeshTooLarge { region, permutation, vertices, max } => write!(
                f,
                "{}, counted after welding. Split it across extra regions — `split-jms` does this.",
                crate::geometry::section_vertex_cap_message(&format!("{permutation} {region}"), *vertices, *max)
            ),
            Self::TooManyIndices { region, permutation, indices } => write!(
                f,
                "mesh '{permutation} {region}' needs {indices} indices, over the 65535 a mesh \
                 can hold. Split it across extra regions."
            ),
            Self::TooManyRegions(n) => {
                write!(f, "{n} regions, but the engine allows 16")
            }
            Self::TooManyNodes(n) => write!(f, "{n} nodes, but node maps are u8 and allow 255"),
            Self::BadMaterial(i) => write!(f, "material index {i} does not exist"),
            Self::Empty => write!(f, "no triangles to import"),
            Self::Weld(error) => write!(f, "{error}"),
            Self::TooManySkyLights { count, max } => {
                write!(f, "{count} sky lights, but a render model holds {max}")
            }
        }
    }
}

impl std::error::Error for RenderError {}

type R<T> = Result<T, RenderError>;

/// What [`render_model_from_jms`] produced.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RenderReport {
    pub regions: usize,
    pub permutations: usize,
    pub meshes: usize,
    pub materials: usize,
    pub nodes: usize,
    pub markers: usize,
    /// Vertices before and after welding.
    pub source_vertices: usize,
    pub welded_vertices: usize,
    /// Source triangles.
    pub triangles: usize,
    /// Triangles left once welding has collapsed the degenerate ones (one
    /// with an invalid material is kept, with material 0, as tool does).
    pub welded_triangles: usize,
    pub indices: usize,
    pub largest_mesh_vertices: usize,
    /// Per built mesh, `(source triangles, welded vertices, indices)`.
    ///
    /// The index run is what binds first on dense meshes, and how many
    /// indices a triangle costs depends on how well it strips. Recorded
    /// so [`crate::jms_split::SplitBudget::indices_per_triangle`] can be
    /// fitted against real content rather than assumed.
    pub per_mesh: Vec<(usize, usize, usize)>,
    /// Vertices the PRT solve covered, and their mean visibility. Zero
    /// vertices means no PRT was written.
    pub prt_vertices: usize,
    pub prt_mean_visibility: f32,
    /// 0 ambient, 1 linear, 2 quadratic.
    pub prt_order: u32,
    /// The shader name each tag `materials` slot stands for, by slot. The
    /// slots' `render method` references are written null, so this is the
    /// only record of which material is which.
    pub material_names: Vec<String>,
    pub skipped: Vec<String>,
    /// `sky lights` written, one per JMS SKYLIGHT entry.
    pub sky_lights: usize,
}

/// One mesh's geometry, after welding and splitting.
struct Mesh {
    region: String,
    permutation: String,
    /// Indices into the global welded vertex list.
    vertices: Vec<u32>,
    /// One part per material used, in first-use order.
    parts: Vec<(i16, Vec<[u32; 3]>)>,
}

/// A JMS vertex's position in world units: the source position times
/// `scale` (the importer's [`RenderOptions::scale`], normally
/// [`JMS_TO_WORLD`]).
pub fn world_position(v: &crate::jms::JmsVertex, scale: f32) -> RealPoint3d {
    RealPoint3d { x: v.position.x * scale, y: v.position.y * scale, z: v.position.z * scale }
}

/// The per-axis `(min, max)` of `jms`'s vertices in world units (see
/// [`world_position`]), or `None` for a scene with no vertices.
pub fn world_bounds(jms: &JmsFile, scale: f32) -> Option<([f32; 3], [f32; 3])> {
    if jms.vertices.is_empty() {
        return None;
    }
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for v in &jms.vertices {
        let p = world_position(v, scale);
        for (a, c) in [p.x, p.y, p.z].into_iter().enumerate() {
            lo[a] = lo[a].min(c);
            hi[a] = hi[a].max(c);
        }
    }
    Some((lo, hi))
}

/// The largest side of `jms`'s [`world_bounds`], which the coarse weld
/// tolerance scales with; 0 for a scene with no vertices.
pub fn world_extent(jms: &JmsFile, scale: f32) -> f32 {
    world_bounds(jms, scale).map_or(0.0, |(lo, hi)| (0..3).fold(0.0f32, |m, a| m.max(hi[a] - lo[a])))
}

/// A JMS vertex as the welder sees it, the importer's own conversion:
/// positions times `scale` (the welder's tolerances are in world units), V
/// flipped (here rather than at encode time, so the welder compares what
/// the tag will store), and the influences the tag can hold (at most four,
/// the heaviest, summing to 1, zero weights dropped; the welder makes them
/// canonical as tool does).
pub fn weld_vertex(v: &crate::jms::JmsVertex, scale: f32) -> WeldVertex {
    WeldVertex {
        position: world_position(v, scale),
        normal: v.normal,
        texcoords: v.uvs.iter().map(|t| RealPoint2d { x: t.x, y: 1.0 - t.y }).collect(),
        influences: crate::render_model::heaviest_four_influences(
            v.node_sets.iter().map(|&(node, weight)| (i32::from(node), weight)),
        )
        .into_iter()
        .map(|(node, weight)| (i16::from(node), weight))
        .collect(),
        color: v.color,
    }
}

/// Build a `render_model` tag from a JMS scene.
pub fn render_model_from_jms(
    jms: &JmsFile,
    schema: &Path,
    opts: &RenderOptions,
) -> R<(TagFile, RenderReport)> {
    // The JMS as tool's loader leaves it: a triangle with an invalid corner
    // discarded, one with an invalid material read as material 0.
    let (loaded, load_notes) = jms.as_loaded();
    let jms: &JmsFile = &loaded;
    if jms.triangles.is_empty() {
        return Err(RenderError::Empty);
    }
    if jms.nodes.len() > 255 {
        return Err(RenderError::TooManyNodes(jms.nodes.len()));
    }
    crate::jms::single_root(&jms.nodes)?;
    // Tool's per-section cap for the schema's game, within the option's.
    let max_vertices = opts
        .max_vertices_per_mesh
        .min(crate::geometry::max_vertices_per_mesh(crate::geometry::game_of_definition(schema)));
    let mut report = RenderReport {
        source_vertices: jms.vertices.len(),
        triangles: jms.triangles.len(),
        ..Default::default()
    };

    // ---- sections ---------------------------------------------------
    // A triangle's section is its material's, so each material's section
    // is worked out once here rather than a key built per triangle.
    let (section_keys, section_of_material) = material_sections(jms, &mut report.skipped);
    let section_of_triangle = |tri: &crate::jms::JmsTriangle| -> Option<usize> {
        section_of_material.get(jms.triangle_material(tri)?).copied()
    };
    // Section -> its triangles, in JMS order.
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); section_keys.len()];
    // Mesh order: sections in first-use order, so output is stable.
    let mut order: Vec<usize> = Vec::new();
    for (i, tri) in jms.triangles.iter().enumerate() {
        // Tool treats an out-of-range material as a *repair*, not a
        // failure: it reports "had N triangles with invalid material
        // indices" and imports them with material 0
        // ([`JmsFile::triangle_material`]). A file with no materials was
        // given a `none` one by `as_loaded`, so every triangle has a section.
        let Some(section) = section_of_triangle(tri) else { continue };
        if buckets[section].is_empty() {
            order.push(section);
        }
        buckets[section].push(i);
    }
    report.skipped.extend(load_notes);
    one_section_per_permutation(&section_keys, &mut buckets, &mut order, &mut report.skipped);

    // ---- per-section vertex copies ----------------------------------
    // Tool splits the JMS into sections before it welds, and a JMS vertex
    // used by two sections is copied once per section (`sub_14010C4E0`,
    // "copying vertices"): section by section, each vertex in the order
    // the section's triangles first use it. The welder takes geometry in
    // that shape, so a vertex is never in two sections.
    let mut copy_source: Vec<u32> = Vec::new();
    let mut copy_section: Vec<u32> = Vec::new();
    // The welder's triangles, section by section, and the JMS triangle
    // each one is.
    let mut weld_triangles: Vec<[u32; 3]> = Vec::with_capacity(jms.triangles.len());
    let mut weld_triangle_source: Vec<usize> = Vec::with_capacity(jms.triangles.len());
    let mut weld_triangles_of_section: Vec<std::ops::Range<usize>> = Vec::with_capacity(buckets.len());
    {
        let mut local: Vec<u32> = vec![u32::MAX; jms.vertices.len()];
        for (section, tris) in buckets.iter().enumerate() {
            let first_copy = copy_source.len();
            let first_triangle = weld_triangles.len();
            for &t in tris {
                let corners = jms.triangles[t].v.map(|v| {
                    let slot = &mut local[v as usize];
                    if *slot == u32::MAX {
                        *slot = copy_source.len() as u32;
                        copy_source.push(v);
                        copy_section.push(section as u32);
                    }
                    *slot
                });
                weld_triangles.push(corners);
                weld_triangle_source.push(t);
            }
            weld_triangles_of_section.push(first_triangle..weld_triangles.len());
            for &v in &copy_source[first_copy..] {
                local[v as usize] = u32::MAX;
            }
        }
    }

    // ---- weld -------------------------------------------------------
    // Scale first: the tolerances are in world units.
    let s = opts.scale;
    let source: Vec<WeldVertex> = copy_source.iter().map(|&i| weld_vertex(&jms.vertices[i as usize], s)).collect();

    let extent = world_extent(jms, s);

    // Which copies came from a precise material. `sub_1400FE9E0`: for
    // each triangle whose material carries the flag, mark all three
    // corners (and their points) precise.
    let precise_vertex: Vec<bool> = {
        let precise_material: Vec<bool> =
            jms.materials.iter().map(|m| material_is_precise(&m.name)).collect();
        let mut of = vec![false; copy_source.len()];
        for (corners, &t) in weld_triangles.iter().zip(&weld_triangle_source) {
            let material = jms.triangle_material(&jms.triangles[t]).unwrap_or(usize::MAX);
            if precise_material.get(material).copied().unwrap_or(false) {
                for &v in corners {
                    of[v as usize] = true;
                }
            }
        }
        of
    };

    // The coarse tolerance scales with the model, so it can only be
    // settled once the geometry is in hand.
    let tol = WeldTolerances {
        coarse_position: crate::weld::coarse_position_tolerance(extent),
        ..opts.weld
    };
    // Every section ordinary and skinned: render-model sections come
    // from no instanced mesh definition, and the importer settles rigid
    // against skinned per mesh after welding (`write_mesh`).
    let sections = vec![WeldSection::default(); section_keys.len()];
    let welded = weld(
        &WeldInput {
            vertex_sections: &copy_section,
            sections: &sections,
            precise: &precise_vertex,
            node_count: jms.nodes.len() as i32,
            ..WeldInput::new(&source, &weld_triangles)
        },
        &tol,
    )?;
    report.welded_vertices = welded.vertices.len();
    report.welded_triangles = welded.kept_triangles().count();

    // ---- tangent space ----------------------------------------------
    let positions: Vec<RealPoint3d> = welded.vertices.iter().map(|v| v.position).collect();
    let normals: Vec<RealVector3d> = welded.vertices.iter().map(|v| v.normal).collect();
    let uv0: Vec<RealPoint2d> = welded
        .vertices
        .iter()
        .map(|v| v.texcoords.first().copied().unwrap_or(RealPoint2d { x: 0.0, y: 0.0 }))
        .collect();
    // The triangles that will be written: every one the weld kept (one
    // with no material reaches it only when the file has none at all).
    let kept_tris: Vec<[u32; 3]> = welded.kept_triangles().map(|(_, g)| g).collect();
    let basis = tangent::build(&positions, &normals, &uv0, &kept_tris);

    // ---- split into meshes ------------------------------------------
    let mut meshes: Vec<Mesh> = Vec::new();
    for &section in &order {
        let key = &section_keys[section];
        // Local vertex list, in first-use order.
        let mut local: BTreeMap<u32, u32> = BTreeMap::new();
        let mut vertices: Vec<u32> = Vec::new();
        let mut by_material: BTreeMap<i16, Vec<[u32; 3]>> = BTreeMap::new();
        let mut material_order: Vec<i16> = Vec::new();

        for w in weld_triangles_of_section[section].clone() {
            // A triangle the weld collapsed draws nothing.
            let Some(g) = welded.triangles[w] else { continue };
            let mut l = [0u32; 3];
            for k in 0..3 {
                let next = vertices.len() as u32;
                let idx = *local.entry(g[k]).or_insert_with(|| {
                    vertices.push(g[k]);
                    next
                });
                l[k] = idx;
            }
            // Every triangle here has a material: one with none never
            // reached a section.
            let m = jms.triangle_material(&jms.triangles[weld_triangle_source[w]]).unwrap_or(0) as i16;
            if !by_material.contains_key(&m) {
                material_order.push(m);
            }
            by_material.entry(m).or_default().push(l);
        }
        if vertices.is_empty() {
            // Every triangle of the section collapsed.
            continue;
        }

        if vertices.len() > max_vertices {
            return Err(RenderError::MeshTooLarge {
                region: key.2.clone(),
                permutation: key.1.clone(),
                vertices: vertices.len(),
                max: max_vertices,
            });
        }

        let parts: Vec<(i16, Vec<[u32; 3]>)> = material_order
            .iter()
            .map(|m| (*m, by_material.remove(m).unwrap_or_default()))
            .collect();
        meshes.push(Mesh {
            region: key.2.clone(),
            permutation: key.1.clone(),
            vertices,
            parts,
        });
    }
    report.meshes = meshes.len();
    report.largest_mesh_vertices = meshes.iter().map(|m| m.vertices.len()).max().unwrap_or(0);

    // Only materials a triangle actually references become tag
    // materials, and part indices are remapped onto that compacted list.
    let mut used: Vec<i16> = Vec::new();
    for m in &meshes {
        for (mat, _) in &m.parts {
            if !used.contains(mat) {
                used.push(*mat);
            }
        }
    }
    used.sort_unstable();
    // Two JMS materials can name one shader. The symbol runs on a name
    // are flags — `rubber` and `rubber %` are the same material with
    // different bits set — so a tag material is one distinct *name*, not
    // one distinct JMS entry. Compacting by entry emitted 17 materials
    // for masterchief where tool emits 11.
    let base_of = |m: i16| -> &str {
        jms.materials
            .get(m.max(0) as usize)
            .map(|x| material_base_name(&x.name))
            .unwrap_or("")
    };
    let mut names: Vec<&str> = Vec::new();
    for &m in &used {
        let b = base_of(m);
        if !names.contains(&b) {
            names.push(b);
        }
    }
    let material_slot = |m: i16| -> i16 {
        let b = base_of(m);
        names.iter().position(|u| *u == b).map(|p| p as i16).unwrap_or(0)
    };
    for m in &mut meshes {
        for (mat, _) in &mut m.parts {
            *mat = material_slot(*mat);
        }
    }

    // ---- compression bounds, over every welded vertex ---------------
    // Only vertices a mesh actually references. A welded vertex left
    // behind by a discarded triangle would otherwise stretch the box,
    // and the bounds are supposed to be the exact extent of what ships.
    let mut referenced = vec![false; welded.vertices.len()];
    for m in &meshes {
        for &g in &m.vertices {
            referenced[g as usize] = true;
        }
    }
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    let (mut ulo, mut uhi) = ([f32::MAX; 2], [f32::MIN; 2]);
    // Positions come from *before* welding. The welder moves a survivor
    // to the mean of everything on it, which pulls the extremes inward,
    // and tool's own bounds do not show that — they reproduce the raw
    // JMS bounding box to 1e-9 on every model whose source matches its
    // tag. Taking them from the welded positions was invisible while the
    // only stage was the tight one and moved almost nothing; adding the
    // coarse stage made it visible as 24 models whose bounds no longer
    // matched tool's.
    for (i, sv) in source.iter().enumerate() {
        let w = welded.remap[i] as usize;
        if !referenced.get(w).copied().unwrap_or(false) {
            continue;
        }
        for (a, c) in [sv.position.x, sv.position.y, sv.position.z].into_iter().enumerate() {
            lo[a] = lo[a].min(c);
            hi[a] = hi[a].max(c);
        }
    }
    for (vi, v) in welded.vertices.iter().enumerate() {
        if !referenced[vi] {
            continue;
        }
        if let Some(t) = v.texcoords.first() {
            ulo[0] = ulo[0].min(t.x);
            uhi[0] = uhi[0].max(t.x);
            ulo[1] = ulo[1].min(t.y);
            uhi[1] = uhi[1].max(t.y);
        }
    }
    let bounds = QuantizeBounds::widened(lo, hi, ulo, uhi);

    // ---- write ------------------------------------------------------
    let mut tag = TagFile::new(schema).map_err(|e| {
        RenderError::Schema(format!("cannot create a render_model from {}: {e}", schema.display()))
    })?;

    write_nodes(&mut tag, jms, opts.scale)?;
    report.nodes = jms.nodes.len();
    let regions = region_table(&meshes);
    report.markers = write_markers(&mut tag, jms, opts.scale, &regions, &mut report.skipped)?;
    report.materials = write_materials(&mut tag, names.len())?;
    report.material_names = names.iter().map(|name| (*name).to_owned()).collect();
    if !names.is_empty() {
        let slots: Vec<String> =
            names.iter().enumerate().map(|(slot, name)| format!("{slot} = {name}")).collect();
        report.skipped.push(format!(
            "material render method references (left null); slots: {}",
            slots.join(", ")
        ));
    }
    write_regions(&mut tag, &regions, &mut report)?;
    write_compression(&mut tag, &bounds)?;
    report.sky_lights = write_sky_lights(&mut tag, jms, &mut report.skipped)?;

    // Ambient transfer, solved once over the whole model rather than
    // per mesh: a vertex is shadowed by everything around it, not only by
    // the mesh it happens to belong to.
    let order = opts.prt_order.min(2);
    let visibility: Option<Vec<Vec<f32>>> = opts.prt_samples.filter(|s| *s > 0).map(|samples| {
        // The welded positions and normals the tangent pass collected.
        crate::prt::sh_transfer(
            &positions,
            &normals,
            &kept_tris,
            order,
            &crate::prt::PrtOptions { samples, threads: opts.prt_threads, ..Default::default() },
        )
    });
    if let Some(v) = &visibility {
        // The order-0 coefficient over Y00 is the visibility, whatever
        // the order — a useful single number to report.
        report.prt_mean_visibility =
            v.iter().map(|c| c[0] / crate::prt::Y00).sum::<f32>() / v.len().max(1) as f32;
        report.prt_vertices = v.len();
        report.prt_order = order;
    }

    let mut total_indices = 0usize;
    for mesh in &meshes {
        let prt = if visibility.is_some() {
            PRT_VERTEX_TYPES.get(order as usize + 1).copied().unwrap_or(PRT_VERTEX_TYPES[0])
        } else {
            PRT_VERTEX_TYPES[0]
        };
        let indices = write_mesh(&mut tag, mesh, &welded, &basis, &bounds, prt)?;
        let triangles: usize = mesh.parts.iter().map(|(_, t)| t.len()).sum();
        report.per_mesh.push((triangles, mesh.vertices.len(), indices));
        total_indices += indices;
    }
    report.indices = total_indices;

    // The coefficients themselves, in each mesh's own vertex order.
    if let Some(visibility) = &visibility {
        let mut root = tag.root_mut();
        let mut fld = root
            .field_path_mut("render geometry/per_mesh_prt_data")
            .ok_or_else(|| RenderError::MissingField("render geometry/per_mesh_prt_data".into()))?;
        let mut block = fld
            .as_block_mut()
            .ok_or_else(|| RenderError::MissingField("per_mesh_prt_data".into()))?;
        for mesh in &meshes {
            let vis: Vec<&[f32]> =
                mesh.vertices.iter().map(|g| visibility[*g as usize].as_slice()).collect();
            let bytes = crate::prt::sh_pca_data(&vis);
            let i = block.add_element();
            let mut e = block.element_mut(i).expect("just added");
            // The solve is the point of this block: an element without
            // its coefficients would be a PRT mesh that shadows nothing.
            crate::tag_writer::set_required(&mut e, "mesh pca data", TagFieldData::Data(bytes))?;
        }
    }

    // `runtime flags = 0x4` on 193 of 200 sampled tags; bit 0 is never
    // set on any of them. Bit 2 is named per game: Halo 3 and ODST call it
    // `version 2`, Reach and Halo 4 `has valid budgets (really)`. The bit
    // is what the sample showed, so it is the bit that is written, by the
    // name each schema gives it.
    {
        let mut root = tag.root_mut();
        let mut geometry = root
            .field_path_mut("render geometry")
            .ok_or_else(|| RenderError::MissingField("render geometry".into()))?;
        let mut geometry = geometry
            .as_struct_mut()
            .ok_or_else(|| RenderError::MissingField("render geometry (not a struct)".into()))?;
        if geometry.field_mut("runtime flags").is_none() {
            return Err(RenderError::MissingField("render geometry/runtime flags".into()));
        }
        let named = try_set_flags(&mut geometry, "runtime flags", &["version 2"])
            || try_set_flags(&mut geometry, "runtime flags", &["has valid budgets (really)"]);
        if !named {
            report.skipped.push(
                "render geometry/runtime flags: the schema names neither `version 2` nor \
                 `has valid budgets (really)`, so the bit was not set"
                    .into(),
            );
        }
    }
    if visibility.is_none() {
        report.skipped.push("PRT — meshes are written as `No PRT`".into());
    }

    Ok((tag, report))
}

// ---------------------------------------------------------------- helpers

/// A section's key: tool's LOD index (`0` for `l1`, `1` for everything
/// else), then the permutation and region, case folded.
type SectionKey = (u8, String, String);

/// Tool's LOD index for a material's LOD token, and whether the token is
/// one tool knows. H3 MCC tool's material-name parser (`sub_14010FE80`)
/// takes `l<n>` as LOD index `n - 1` and accepts only 0 and 1; any other is
/// "material has unknown LOD index" and the token is dropped. The section
/// builder (`sub_14010F250`) then gives a material with no LOD index LOD
/// index 1. So `l1` is 0, and no token, `l2` and an unknown token are 1.
fn tool_lod_index(lod: &str) -> (u8, bool) {
    match lod {
        "l1" => (0, true),
        "" | "l2" => (1, true),
        _ => (1, false),
    }
}

/// How a section key reads in a report line: its LOD as tool's token
/// (`l1` or `l2`), permutation and region.
fn section_label((lod, permutation, region): &SectionKey) -> String {
    format!("l{} {permutation} {region}", lod + 1)
}

/// Each JMS material's section (its [`SectionKey`]) as an index into the
/// distinct keys, in material order. Materials whose LOD tokens tool reads
/// as one LOD index share a section, as tool keys sections by that index
/// (`sub_140101CB0`). An unknown LOD token is reported in `errors`, as
/// tool reports it, and the material is LOD index 1.
fn material_sections(jms: &JmsFile, errors: &mut Vec<String>) -> (Vec<SectionKey>, Vec<usize>) {
    let mut keys: Vec<SectionKey> = Vec::new();
    let of_material = jms
        .materials
        .iter()
        .map(|m| {
            let (lod, permutation, region) = MaterialLabel::parse(&m.material_name).section_key();
            let (index, known) = tool_lod_index(&lod);
            if !known {
                errors.push(format!(
                    "material '{}' has an unknown LOD index '{lod}': tool knows l1 and l2, and \
                     reads it as no LOD index (l2)",
                    m.material_name
                ));
            }
            let key = (index, permutation, region);
            match keys.iter().position(|k| *k == key) {
                Some(i) => i,
                None => {
                    keys.push(key);
                    keys.len() - 1
                }
            }
        })
        .collect();
    (keys, of_material)
}

/// Keep one section per `(permutation, region)`: its LOD index 1 section,
/// else its LOD index 0 one, and say which section was not written.
///
/// Tool writes one render_model permutation per name in a region, with
/// `mesh count` 1 and `mesh index` the permutation's `lod_section_index[1]`
/// (H3 MCC tool.exe `sub_140164DC0`, "writing regions"). `sub_14010D490`
/// fills `lod_section_index[highest LOD index]` with each section, then
/// fills an empty slot from the other, so slot 1 is the LOD index 1 section
/// (no token, or `l2`), or the `l1` section when there is none.
fn one_section_per_permutation(
    keys: &[SectionKey],
    buckets: &mut [Vec<usize>],
    order: &mut Vec<usize>,
    skipped: &mut Vec<String>,
) {
    let same_permutation = |a: &SectionKey, b: &SectionKey| (&a.1, &a.2) == (&b.1, &b.2);
    // The section each permutation keeps: LOD index 1 over LOD index 0.
    let kept_for = |key: &SectionKey| -> Option<usize> {
        order
            .iter()
            .copied()
            .filter(|&other| keys.get(other).is_some_and(|k| same_permutation(k, key)))
            .max_by_key(|&other| (keys[other].0, std::cmp::Reverse(other)))
    };
    let mut kept: Vec<usize> = Vec::with_capacity(order.len());
    for &section in order.iter() {
        let Some(key) = keys.get(section) else { continue };
        match kept_for(key) {
            Some(chosen) if chosen != section => {
                let triangles = buckets.get(section).map_or(0, Vec::len);
                skipped.push(format!(
                    "section '{}' ({triangles} triangles) not written: permutation '{} {}' takes \
                     its one mesh from section '{}', as tool does",
                    section_label(key),
                    key.1,
                    key.2,
                    section_label(&keys[chosen])
                ));
                if let Some(bucket) = buckets.get_mut(section) {
                    bucket.clear();
                }
            }
            _ => kept.push(section),
        }
    }
    *order = kept;
}

/// [`crate::tag_writer::with_block`], failing with this importer's error.
fn with_block<T>(
    root: &mut crate::TagStructMut<'_>,
    path: &str,
    f: impl FnOnce(&mut crate::TagBlockMut<'_>) -> R<T>,
) -> R<T> {
    crate::tag_writer::with_block(root, path, f)
}

fn point3(p: RealPoint3d) -> TagFieldData {
    TagFieldData::RealPoint3d(p)
}

fn write_nodes(tag: &mut TagFile, jms: &JmsFile, scale: f32) -> R<()> {
    let parents: Vec<i16> = jms.nodes.iter().map(|node| node.parent).collect();
    let (first_child, sibling) = node_links(&parents, RootLinks::Unlinked);
    let mut root = tag.root_mut();
    with_block(&mut root, "nodes", |block| {
        for (i, node) in jms.nodes.iter().enumerate() {
            let idx = block.add_element();
            let mut el = block.element_mut(idx).expect("just added");
            crate::tag_writer::set_model_node_links(&mut el, node, i, &first_child, &sibling);
            // JMS node transforms are world-space bind pose; the tag
            // wants them local to the parent, so chain the inverse.
            let (t, r) = local_transform(jms, i, scale);
            try_set(&mut el, "default translation", point3(t));
            try_set(&mut el, "default rotation", TagFieldData::RealQuaternion(r));
            try_set(&mut el, "inverse scale", TagFieldData::Real(1.0));
            try_set(&mut el, "distance from parent", TagFieldData::Real(0.0));
        }
        Ok(())
    })
}

/// A node's transform relative to its parent, from JMS's world-space one.
fn local_transform(jms: &JmsFile, i: usize, scale: f32) -> (RealPoint3d, crate::math::RealQuaternion) {
    let node = &jms.nodes[i];
    let world_t = RealPoint3d {
        x: node.translation.x * scale,
        y: node.translation.y * scale,
        z: node.translation.z * scale,
    };
    let p = node.parent;
    if p < 0 || (p as usize) >= jms.nodes.len() {
        return (world_t, node.rotation);
    }
    let parent = &jms.nodes[p as usize];
    let pt = RealPoint3d {
        x: parent.translation.x * scale,
        y: parent.translation.y * scale,
        z: parent.translation.z * scale,
    };
    // inverse(parent) * child, for a rotation-plus-translation.
    let pq = parent.rotation;
    let inv = pq.conjugate();
    (inv.rotate_point((world_t - pt).as_point()), inv * node.rotation)
}

/// Each region and its permutations, with the mesh each permutation draws, in
/// first-use order: the order `write_regions` writes them in, so a position
/// here is the region (or permutation) index the tag ends up with.
type RegionTable = Vec<(String, Vec<(String, usize)>)>;

fn region_table(meshes: &[Mesh]) -> RegionTable {
    // A permutation has one mesh ([`one_section_per_permutation`]), so each
    // permutation's list is one long.
    crate::tag_writer::group_by_region_permutation(
        meshes.iter().enumerate().map(|(mi, m)| (m.region.clone(), m.permutation.clone(), mi)),
    )
    .into_iter()
    .map(|(region, permutations)| {
        let permutations = permutations
            .into_iter()
            .flat_map(|(name, list)| list.into_iter().map(move |mi| (name.clone(), mi)))
            .collect();
        (region, permutations)
    })
    .collect()
}

/// A marker's `(permutation region)` scope as the region and permutation
/// indices `regions` assigns, case-folded as section keys are. -1 is "every":
/// no scope, or a `(region)` scope's permutation. A token that names nothing
/// in the model also leaves -1, and says so in `skipped`.
fn marker_scope_indices(
    marker: &str,
    regions: &RegionTable,
    skipped: &mut Vec<String>,
) -> (i8, i8) {
    let (permutation, region, _) = crate::jms_generation::marker_scope_tokens(marker);
    let Some(region) = region else {
        return (-1, -1);
    };
    let Some(region_index) = regions.iter().position(|(name, _)| name.eq_ignore_ascii_case(region))
    else {
        skipped.push(format!(
            "marker '{marker}' names region '{region}', which the model does not have; it is \
             left on every region"
        ));
        return (-1, -1);
    };
    let region_index = i8::try_from(region_index).unwrap_or(-1);
    let Some(permutation) = permutation else {
        return (region_index, -1);
    };
    let permutations = &regions[region_index.max(0) as usize].1;
    match permutations.iter().position(|(name, _)| name.eq_ignore_ascii_case(permutation)) {
        Some(index) => (region_index, i8::try_from(index).unwrap_or(-1)),
        None => {
            skipped.push(format!(
                "marker '{marker}' names permutation '{permutation}', which region '{region}' \
                 does not have; it is left on every permutation"
            ));
            (region_index, -1)
        }
    }
}

fn write_markers(
    tag: &mut TagFile,
    jms: &JmsFile,
    scale: f32,
    regions: &RegionTable,
    skipped: &mut Vec<String>,
) -> R<usize> {
    if jms.markers.is_empty() {
        return Ok(0);
    }
    // One group per distinct marker name; Halo's markers are named and a
    // group collects the instances of one name. The name is the bare one: a
    // `(permutation region)` prefix is the marker's scope, which goes into
    // its region and permutation indices, not into the group's name — the
    // exporter writes scoped names, so keeping the prefix renamed every
    // scoped marker on a round trip.
    // Each marker's index, and its region and permutation scope.
    type Members = Vec<(usize, (i8, i8))>;
    let mut groups: Vec<(String, Members)> = Vec::new();
    for (i, m) in jms.markers.iter().enumerate() {
        let (_, _, bare) = crate::jms_generation::marker_scope_tokens(&m.name);
        let name = bare.to_ascii_lowercase();
        let scope = marker_scope_indices(&m.name, regions, skipped);
        match groups.iter_mut().find(|(n, _)| *n == name) {
            Some((_, v)) => v.push((i, scope)),
            None => groups.push((name, vec![(i, scope)])),
        }
    }
    let count = jms.markers.len();
    let mut root = tag.root_mut();
    with_block(&mut root, "marker groups", |block| {
        for (name, members) in &groups {
            let gi = block.add_element();
            let mut g = block.element_mut(gi).expect("just added");
            try_set(&mut g, "name", string_id(name));
            let mut fld = g
                .field_mut("markers")
                .ok_or_else(|| RenderError::MissingField("markers".into()))?;
            let mut mb = fld
                .as_block_mut()
                .ok_or_else(|| RenderError::MissingField("markers".into()))?;
            for &(mi, (region_index, permutation_index)) in members {
                let m = &jms.markers[mi];
                let i = mb.add_element();
                let mut el = mb.element_mut(i).expect("just added");
                try_set(&mut el, "region index", TagFieldData::CharInteger(region_index));
                try_set(&mut el, "permutation index", TagFieldData::CharInteger(permutation_index));
                try_set(
                    &mut el,
                    "node index",
                    TagFieldData::CharInteger(node_byte(m.node_index)),
                );
                try_set(
                    &mut el,
                    "translation",
                    point3(RealPoint3d {
                        x: m.translation.x * scale,
                        y: m.translation.y * scale,
                        z: m.translation.z * scale,
                    }),
                );
                try_set(&mut el, "rotation", TagFieldData::RealQuaternion(m.rotation));
                try_set(&mut el, "scale", TagFieldData::Real(marker_scale(m.radius, scale)));
            }
        }
        Ok(count)
    })
}

/// The tag `scale` of a JMS marker `radius`: the radius takes the same
/// factor as positions, and a negative one (the `-1` an unset radius is
/// written as) becomes 0. Tool's JMS reader (H3 `sub_1400E5E50`) multiplies
/// the radius by 0.01 and its validation pass (`sub_1400E39B0`) then clamps
/// every marker's scale to `max(scale, 0)`, asserting it is never negative.
fn marker_scale(radius: f32, scale: f32) -> f32 {
    (radius * scale).max(0.0)
}

/// The JMS's SKYLIGHT entries as the render model's `sky lights`, as H3
/// MCC tool.exe imports them: the reader (`sub_1400E78B0`) normalizes each
/// direction whose length is at least 0.0001 and keeps the intensity and
/// solid angle as written, and the render import (`sub_14010B880`) appends
/// every entry to the model's sky lights in file order. A schema with no
/// `sky lights` block (Halo 4) gets none, and says so.
fn write_sky_lights(tag: &mut TagFile, jms: &JmsFile, skipped: &mut Vec<String>) -> R<usize> {
    if jms.skylights.is_empty() {
        return Ok(0);
    }
    let mut root = tag.root_mut();
    let Some(max) = root
        .field_mut("sky lights")
        .and_then(|mut f| f.as_block_mut().map(|b| b.definition().max_count() as usize))
    else {
        skipped.push(format!(
            "{} sky lights: this game's render model has no `sky lights` block",
            jms.skylights.len()
        ));
        return Ok(0);
    };
    if jms.skylights.len() > max {
        return Err(RenderError::TooManySkyLights { count: jms.skylights.len(), max });
    }
    with_block(&mut root, "sky lights", |block| {
        for light in &jms.skylights {
            let idx = block.add_element();
            let mut el = block.element_mut(idx).expect("just added");
            try_set(&mut el, "direction", TagFieldData::RealVector3d(normalized_sky_direction(light.direction)));
            try_set(&mut el, "intensity", TagFieldData::RealVector3d(light.intensity));
            try_set(&mut el, "solid angle", TagFieldData::Real(light.solid_angle));
        }
        Ok(jms.skylights.len())
    })
}

/// A SKYLIGHT direction as tool's reader leaves it: divided by its length
/// when that is at least 0.0001, otherwise as written.
fn normalized_sky_direction(d: RealVector3d) -> RealVector3d {
    let length = d.length();
    if (length - 0.0).abs() < 0.0001 {
        return d;
    }
    let inverse = 1.0 / length;
    RealVector3d { i: d.i * inverse, j: d.j * inverse, k: d.k * inverse }
}

fn write_materials(tag: &mut TagFile, count: usize) -> R<usize> {
    let n = count;
    let mut root = tag.root_mut();
    with_block(&mut root, "materials", |block| {
        for i in 0..count {
            let idx = block.add_element();
            let mut el = block.element_mut(idx).expect("just added");
            // The shader reference is left null: a JMS names a material,
            // not a tag path, and Tool resolves it against the shader
            // directory. Nothing here can invent that mapping.
            try_set(&mut el, "imported material index", TagFieldData::LongInteger(i as i32));
            try_set(&mut el, "breakable surface index", TagFieldData::CharInteger(-1));
        }
        Ok(n)
    })
}

fn write_regions(tag: &mut TagFile, regions: &RegionTable, report: &mut RenderReport) -> R<()> {
    if regions.len() > crate::tag_writer::MAX_REGIONS {
        return Err(RenderError::TooManyRegions(regions.len()));
    }
    report.regions = regions.len();
    report.permutations = regions.iter().map(|(_, p)| p.len()).sum();

    let mut root = tag.root_mut();
    with_block(&mut root, "regions", |block| {
        for (name, perms) in regions {
            let ri = block.add_element();
            let mut r = block.element_mut(ri).expect("just added");
            try_set(&mut r, "name", string_id(name));
            let mut fld = r
                .field_mut("permutations")
                .ok_or_else(|| RenderError::MissingField("permutations".into()))?;
            let mut pb = fld
                .as_block_mut()
                .ok_or_else(|| RenderError::MissingField("permutations".into()))?;
            for (pname, mesh_index) in perms {
                let pi = pb.add_element();
                let mut p = pb.element_mut(pi).expect("just added");
                try_set(&mut p, "name", string_id(pname));
                try_set(&mut p, "mesh index", TagFieldData::ShortInteger(*mesh_index as i16));
                // Hardwired to 1 by Tool, and 462 of 462 shipped
                // permutations agree. The draw path carries one mesh per
                // region and never reads a count above 1.
                try_set(&mut p, "mesh count", TagFieldData::ShortInteger(1));
            }
        }
        Ok(())
    })
}

/// The box positions and texture coordinates are quantized against: the
/// `compression info` the importer writes, and what each raw vertex is
/// normalized by. The structure importer quantizes its instanced geometry
/// definitions with the same rules.
#[derive(Debug, Clone, Copy)]
pub(crate) struct QuantizeBounds {
    lo: [f32; 3],
    hi: [f32; 3],
    ulo: [f32; 2],
    uhi: [f32; 2],
}

impl QuantizeBounds {
    /// The bounds of a running min/max, widened as tool widens them: an axis
    /// nothing reached becomes `[0, MIN_BOUND_WIDTH]`, and every axis is at
    /// least [`MIN_BOUND_WIDTH`] wide, `hi = max(hi, lo + 0.01)`.
    pub(crate) fn widened(mut lo: [f32; 3], mut hi: [f32; 3], mut ulo: [f32; 2], mut uhi: [f32; 2]) -> Self {
        for a in 0..3 {
            if !lo[a].is_finite() {
                lo[a] = 0.0;
                hi[a] = MIN_BOUND_WIDTH;
            }
            hi[a] = hi[a].max(lo[a] + MIN_BOUND_WIDTH);
        }
        for a in 0..2 {
            if !ulo[a].is_finite() {
                ulo[a] = 0.0;
                uhi[a] = MIN_BOUND_WIDTH;
            }
            uhi[a] = uhi[a].max(ulo[a] + MIN_BOUND_WIDTH);
        }
        Self { lo, hi, ulo, uhi }
    }

    /// The widened bounds of these positions and texture coordinates.
    pub(crate) fn of(positions: &[RealPoint3d], texcoords: &[RealPoint2d]) -> Self {
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        let (mut ulo, mut uhi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for p in positions {
            for (a, c) in [p.x, p.y, p.z].into_iter().enumerate() {
                lo[a] = lo[a].min(c);
                hi[a] = hi[a].max(c);
            }
        }
        for t in texcoords {
            for (a, c) in [t.x, t.y].into_iter().enumerate() {
                ulo[a] = ulo[a].min(c);
                uhi[a] = uhi[a].max(c);
            }
        }
        Self::widened(lo, hi, ulo, uhi)
    }

    /// A position as the raw vertex stores it, 0..1 across the box.
    pub(crate) fn normalize_position(&self, p: RealPoint3d) -> RealPoint3d {
        let span = |a: usize| (self.hi[a] - self.lo[a]).max(f32::MIN_POSITIVE);
        RealPoint3d {
            x: (p.x - self.lo[0]) / span(0),
            y: (p.y - self.lo[1]) / span(1),
            z: (p.z - self.lo[2]) / span(2),
        }
    }

    /// A texture coordinate as the raw vertex stores it, 0..1 across the box.
    pub(crate) fn normalize_texcoord(&self, t: RealPoint2d) -> RealPoint2d {
        let span = |a: usize| (self.uhi[a] - self.ulo[a]).max(f32::MIN_POSITIVE);
        RealPoint2d { x: (t.x - self.ulo[0]) / span(0), y: (t.y - self.ulo[1]) / span(1) }
    }

    /// Write these bounds into one `compression info` element: compressed
    /// position and texcoord, the positions as three (min, max) pairs.
    pub(crate) fn write_into(&self, el: &mut crate::TagStructMut<'_>) {
        let _ = self.try_write_into(el);
    }

    pub(crate) fn try_write_into(&self, el: &mut crate::TagStructMut<'_>) -> bool {
        let QuantizeBounds { lo, hi, ulo, uhi } = *self;
        // Compressed position and texcoord, on 160 of 160 sampled tags.
        let flags = try_set_flags(el, "compression flags", &["compressed position", "compressed texcoord"]);
        // These are three (min,max) PAIRS packed as two point3d, not two
        // corners of a box. Reading them as corners fails on 97.5% of
        // shipped tags.
        let position_x_y = try_set(el, "position bounds 0", point3(RealPoint3d { x: lo[0], y: hi[0], z: lo[1] }));
        let position_y_z = try_set(el, "position bounds 1", point3(RealPoint3d { x: hi[1], y: lo[2], z: hi[2] }));
        let texcoord_u = try_set(el, "texcoord bounds 0", TagFieldData::RealPoint2d(RealPoint2d { x: ulo[0], y: uhi[0] }));
        let texcoord_v = try_set(el, "texcoord bounds 1", TagFieldData::RealPoint2d(RealPoint2d { x: ulo[1], y: uhi[1] }));
        flags && position_x_y && position_y_z && texcoord_u && texcoord_v
    }
}

/// `PRT vertex type` by option name, indexed by the solved order plus one;
/// the first is no PRT at all.
const PRT_VERTEX_TYPES: [&str; 4] = ["No PRT", "PRT Ambient", "PRT Linear", "PRT Quadratic"];

fn write_compression(tag: &mut TagFile, bounds: &QuantizeBounds) -> R<()> {
    let mut root = tag.root_mut();
    with_block(&mut root, "render geometry/compression info", |block| {
        let i = block.add_element();
        let mut el = block.element_mut(i).expect("just added");
        bounds.write_into(&mut el);
        Ok(())
    })
}

/// Write one mesh: its `meshes` element with parts and subparts, and its
/// raw vertices and indices in `per mesh temporary`. `prt` is the `PRT
/// vertex type` option to write, by name.
fn write_mesh(
    tag: &mut TagFile,
    mesh: &Mesh,
    welded: &crate::weld::Welded,
    basis: &[tangent::TangentBasis],
    bounds: &QuantizeBounds,
    prt: &str,
) -> R<usize> {
    // Parts, in the order their materials were first used; each part's
    // triangles are stripified into one run and the runs concatenated,
    // so a part is a contiguous index window.
    let mut indices: Vec<u32> = Vec::new();
    let mut parts: Vec<(i16, usize, usize)> = Vec::new(); // material, start, count
    for (material, tris) in &mesh.parts {
        let start = indices.len();
        let run = stripify(tris);
        // A part must begin on an even triangle boundary or its winding
        // inverts, same rule as stitching two strips.
        if !start.is_multiple_of(2) && !indices.is_empty() {
            let last = *indices.last().expect("non-empty");
            indices.push(last);
        }
        if !indices.is_empty() && !run.is_empty() {
            let last = *indices.last().expect("non-empty");
            indices.push(last);
            indices.push(run[0]);
            if !indices.len().is_multiple_of(2) {
                indices.push(run[0]);
            }
        }
        let real_start = indices.len();
        indices.extend_from_slice(&run);
        // One part per chunk of the run, so `index count` stays inside a
        // signed word. The chunks overlap by two indices and begin at an
        // even offset: a strip's triangle `i` is `(i, i+1, i+2)` with its
        // winding flipped on odd `i`, so an even start keeps the parity
        // and the overlap keeps the two triangles that span the join.
        let len = indices.len() - real_start;
        let mut at = 0usize;
        while at < len {
            let take = (len - at).min(MAX_INDICES_PER_PART);
            parts.push((*material, real_start + at, take));
            if at + take >= len {
                break;
            }
            at += take - 2;
            if !at.is_multiple_of(2) {
                at -= 1;
            }
        }
    }

    if indices.len() > MAX_INDICES_PER_MESH {
        return Err(RenderError::TooManyIndices {
            region: mesh.region.clone(),
            permutation: mesh.permutation.clone(),
            indices: indices.len(),
        });
    }

    // Is every vertex bound to exactly one node, and the same one?
    let mut rigid_node: Option<i16> = None;
    let mut is_rigid = true;
    for &g in &mesh.vertices {
        let inf = &welded.vertices[g as usize].influences;
        if inf.len() != 1 {
            is_rigid = false;
            break;
        }
        match rigid_node {
            None => rigid_node = Some(inf[0].0),
            Some(n) if n == inf[0].0 => {}
            Some(_) => {
                is_rigid = false;
                break;
            }
        }
    }
    let vertex_type = if is_rigid { "rigid" } else { "skinned" };

    let n_indices = indices.len();
    let mut root = tag.root_mut();

    with_block(&mut root, "render geometry/meshes", |block| {
        let mi = block.add_element();
        let mut el = block.element_mut(mi).expect("just added");
        try_set(&mut el, "index buffer index", TagFieldData::ShortInteger(-1));
        try_set(&mut el, "index buffer tessellation", TagFieldData::ShortInteger(-1));
        try_set(
            &mut el,
            "rigid node index",
            TagFieldData::CharInteger(if is_rigid {
                node_byte(rigid_node.unwrap_or(0))
            } else {
                -1
            }),
        );
        try_set_option(&mut el, "vertex type", vertex_type);
        // 313 of 313 shipped meshes are triangle strips.
        try_set_option(&mut el, "index buffer type", "triangle strip");
        // `No PRT` (76 of 313 shipped meshes carry it too), otherwise
        // ambient, linear or quadratic by the solved order.
        try_set_option(&mut el, "PRT vertex type", prt);

        {
            let mut fld = el
                .field_mut("parts")
                .ok_or_else(|| RenderError::MissingField("parts".into()))?;
            let mut pb = fld
                .as_block_mut()
                .ok_or_else(|| RenderError::MissingField("parts".into()))?;
            for (pi, (material, start, count)) in parts.iter().enumerate() {
                let i = pb.add_element();
                let mut p = pb.element_mut(i).expect("just added");
                try_set(&mut p, "render method index", TagFieldData::ShortBlockIndex(*material));
                try_set(&mut p, "transparent sorting index", TagFieldData::ShortBlockIndex(-1));
                try_set_index_run(&mut p, "index start", *start);
                try_set_index_run(&mut p, "index count", *count);
                try_set(&mut p, "subpart start", TagFieldData::ShortInteger(pi as i16));
                try_set(&mut p, "subpart count", TagFieldData::ShortInteger(1));
                try_set(&mut p, "part type", TagFieldData::CharInteger(2));
                try_set(
                    &mut p,
                    "budget vertex count",
                    TagFieldData::ShortInteger(mesh.vertices.len().min(65535) as i16),
                );
            }
        }
        {
            let mut fld = el
                .field_mut("subparts")
                .ok_or_else(|| RenderError::MissingField("subparts".into()))?;
            let mut sb = fld
                .as_block_mut()
                .ok_or_else(|| RenderError::MissingField("subparts".into()))?;
            for (pi, (_m, start, count)) in parts.iter().enumerate() {
                let i = sb.add_element();
                let mut s = sb.element_mut(i).expect("just added");
                try_set_index_run(&mut s, "index start", *start);
                try_set_index_run(&mut s, "index count", *count);
                try_set(&mut s, "part index", TagFieldData::ShortBlockIndex(pi as i16));
                try_set(
                    &mut s,
                    "budget vertex count",
                    TagFieldData::ShortInteger(mesh.vertices.len().min(65535) as i16),
                );
            }
        }
        Ok(())
    })?;

    // The geometry itself lives inline, in `per mesh temporary`.
    let mut root = tag.root_mut();
    with_block(&mut root, "render geometry/per mesh temporary", |block| {
        let ti = block.add_element();
        let mut el = block.element_mut(ti).expect("just added");
        try_set_flags(&mut el, "flags", &["indices are triangle strips"]);
        {
            let mut fld = el
                .field_mut("raw vertices")
                .ok_or_else(|| RenderError::MissingField("raw vertices".into()))?;
            let mut vb = fld
                .as_block_mut()
                .ok_or_else(|| RenderError::MissingField("raw vertices".into()))?;
            for &g in &mesh.vertices {
                let v = &welded.vertices[g as usize];
                let b = basis[g as usize];
                let i = vb.add_element();
                let mut e = vb.element_mut(i).expect("just added");
                try_set(&mut e, "position", point3(bounds.normalize_position(v.position)));
                let t0 = v.texcoords.first().copied().unwrap_or(RealPoint2d { x: 0.0, y: 0.0 });
                try_set(&mut e, "texcoord", TagFieldData::RealPoint2d(bounds.normalize_texcoord(t0)));
                try_set(&mut e, "normal", point3(RealPoint3d {
                    x: v.normal.i, y: v.normal.j, z: v.normal.k,
                }));
                // Halo's `binormal` is the classic tangent and its
                // `tangent` is the bitangent. The names are swapped.
                try_set(&mut e, "binormal", point3(RealPoint3d {
                    x: b.tangent.i, y: b.tangent.j, z: b.tangent.k,
                }));
                try_set(&mut e, "tangent", point3(RealPoint3d {
                    x: b.bitangent.i, y: b.bitangent.j, z: b.bitangent.k,
                }));
                write_skin(&mut e, &v.influences);
                if let Some(c) = v.color {
                    try_set(&mut e, "vertex color", point3(c));
                }
            }
        }
        {
            let mut fld = el
                .field_mut("raw indices")
                .ok_or_else(|| RenderError::MissingField("raw indices".into()))?;
            let mut ib = fld
                .as_block_mut()
                .ok_or_else(|| RenderError::MissingField("raw indices".into()))?;
            for idx in &indices {
                let i = ib.add_element();
                let mut e = ib.element_mut(i).expect("just added");
                try_set(&mut e, "word", TagFieldData::ShortInteger(*idx as i16));
            }
        }
        Ok(())
    })?;

    Ok(n_indices)
}

/// A node index as the `char` field stores it. Node maps are `u8`, so
/// nodes 128 to 254 keep their bit pattern (and read back as negative in a
/// signed field) rather than being rebound to node 0. The node count is
/// already capped at 255 by the time anything is written.
fn node_byte(node: i16) -> i8 {
    node as u8 as i8
}

/// Node indices are four `char`s with `-1` for none; weights are four
/// floats. Both are arrays, so they are written element by element.
fn write_skin(el: &mut crate::TagStructMut<'_>, influences: &[(i16, f32)]) {
    if let Some(mut fld) = el.field_mut("node indices")
        && let Some(mut arr) = fld.as_array_mut() {
            for k in 0..4 {
                let Some(mut slot) = arr.element_mut(k) else { continue };
                let v = influences.get(k).map(|&(n, _)| node_byte(n)).unwrap_or(-1);
                try_set(&mut slot, "node index", TagFieldData::CharInteger(v));
            }
        }
    if let Some(mut fld) = el.field_mut("node weights")
        && let Some(mut arr) = fld.as_array_mut() {
            for k in 0..4 {
                let Some(mut slot) = arr.element_mut(k) else { continue };
                let w = influences.get(k).map(|(_, w)| *w).unwrap_or(0.0);
                try_set(&mut slot, "node weight", TagFieldData::Real(w));
            }
        }
}

#[cfg(test)]
mod written_tests {
    use super::{render_model_from_jms, RenderOptions};
    use crate::jms::{JmsFile, JmsMaterial, JmsNode, JmsTriangle, JmsVertex};
    use crate::math::{RealPoint2d, RealPoint3d, RealQuaternion, RealVector3d};

    /// One rigid triangle on one node, with one material.
    fn one_triangle() -> JmsFile {
        let vertex = |x: f32, y: f32| JmsVertex {
            position: RealPoint3d { x, y, z: 0.0 },
            normal: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            tangent: None,
            binormal: None,
            node_sets: vec![(0, 1.0)],
            uvs: vec![RealPoint2d { x, y }],
            color: None,
        };
        JmsFile {
            nodes: vec![JmsNode {
                name: "root".into(),
                parent: -1,
                rotation: RealQuaternion::IDENTITY,
                translation: RealPoint3d::default(),
            }],
            materials: vec![JmsMaterial { name: "metal_plate".into(), material_name: "(1) base body".into() }],
            vertices: vec![vertex(0.0, 0.0), vertex(10.0, 0.0), vertex(0.0, 10.0)],
            triangles: vec![JmsTriangle { material: 0, v: [0, 1, 2], region: 0 }],
            ..Default::default()
        }
    }

    /// Enums and flags reach the tag by their option names, and the
    /// material slot names reach the report.
    #[test]
    fn a_rigid_mesh_is_written_by_option_name_and_reports_its_material_slots() {
        let opts = RenderOptions { prt_samples: None, ..Default::default() };
        let schema = crate::test_kits::definition("halo3_mcc/render_model.json");
        let (tag, report) = render_model_from_jms(&one_triangle(), &schema, &opts).expect("imports");
        assert_eq!(report.material_names, vec!["metal_plate".to_owned()]);
        assert!(
            report.skipped.iter().any(|line| line.contains("0 = metal_plate")),
            "{:?}",
            report.skipped
        );
        let root = tag.root();
        let first = |block: &str| root.field_path(block).and_then(|f| f.as_block()).and_then(|b| b.element(0));
        let mesh = first("render geometry/meshes").expect("a mesh");
        assert_eq!(mesh.read_enum_option("vertex type").as_deref(), Some("rigid"));
        assert_eq!(mesh.read_enum_option("index buffer type").as_deref(), Some("triangle strip"));
        assert_eq!(mesh.read_enum_option("PRT vertex type").as_deref(), Some("No PRT"));
        let set = |holder: &crate::TagStruct<'_>, field: &str, name: &str| {
            holder.field(field).and_then(|f| f.flag(name)).is_some_and(|f| f.is_set())
        };
        let geometry = root.field_path("render geometry").and_then(|f| f.as_struct()).expect("geometry");
        assert!(set(&geometry, "runtime flags", "version 2"));
        let compression = first("render geometry/compression info").expect("compression info");
        assert!(set(&compression, "compression flags", "compressed position"));
        assert!(set(&compression, "compression flags", "compressed texcoord"));
        let temporary = first("render geometry/per mesh temporary").expect("raw geometry");
        assert!(set(&temporary, "flags", "indices are triangle strips"));
    }

    /// A triangle with a corner past the vertex list is discarded with a
    /// report line naming the count, as H3 MCC tool's shared JMS loader
    /// discards it (`sub_1400E3F40`, "JMS '%s' discarded %d triangles because
    /// of invalid vertex indices"), and the model builds from the rest. The
    /// importer used to refuse the whole file; a file whose every triangle is
    /// discarded has nothing to import.
    #[test]
    fn a_triangle_with_an_invalid_corner_is_discarded_not_refused() {
        let opts = RenderOptions { prt_samples: None, ..Default::default() };
        let schema = crate::test_kits::definition("halo3_mcc/render_model.json");
        let mut jms = one_triangle();
        jms.triangles.push(JmsTriangle { material: 0, v: [0, 1, 3], region: 0 });
        let (_, report) = render_model_from_jms(&jms, &schema, &opts).expect("the good triangle imports");
        assert_eq!(report.triangles, 1, "{report:?}");
        assert_eq!(report.welded_triangles, 1);
        assert!(
            report.skipped.iter().any(|line| line.starts_with("1 triangle(s) discarded because a corner names a vertex")),
            "{:?}",
            report.skipped
        );
        jms.triangles.remove(0);
        assert!(matches!(render_model_from_jms(&jms, &schema, &opts), Err(super::RenderError::Empty)));
    }

    /// A JMS with triangles but no materials imports them with one material
    /// named `none`, as H3 MCC tool's shared JMS loader adds it
    /// (`sub_1400E39B0`). The importer used to discard every triangle.
    #[test]
    fn a_file_with_no_materials_imports_with_a_none_material() {
        let opts = RenderOptions { prt_samples: None, ..Default::default() };
        let schema = crate::test_kits::definition("halo3_mcc/render_model.json");
        let mut jms = one_triangle();
        jms.materials.clear();
        let (_, report) = render_model_from_jms(&jms, &schema, &opts).expect("the triangle imports");
        assert_eq!(report.welded_triangles, 1, "{report:?}");
        assert_eq!(report.material_names, vec!["none".to_owned()]);
        assert!(report.skipped.iter().any(|line| line.contains("no materials")), "{:?}", report.skipped);
    }

    /// SKYLIGHT entries become the model's `sky lights` in file order, each
    /// direction normalized as tool's reader normalizes it (one shorter than
    /// 0.0001 kept as written), intensity and solid angle unchanged; and the
    /// extractor writes them back out.
    #[test]
    fn skylights_import_as_sky_lights_and_extract_back() {
        let opts = RenderOptions { prt_samples: None, ..Default::default() };
        let schema = crate::test_kits::definition("halo3_mcc/render_model.json");
        let mut jms = one_triangle();
        let v = |i: f32, j: f32, k: f32| RealVector3d { i, j, k };
        jms.skylights = vec![
            crate::jms::JmsSkylight { direction: v(0.0, 0.0, 2.0), intensity: v(0.5, 0.25, 2.0), solid_angle: 0.03 },
            crate::jms::JmsSkylight { direction: v(0.00001, 0.0, 0.0), intensity: v(1.0, 1.0, 1.0), solid_angle: 0.5 },
        ];
        let (tag, report) = render_model_from_jms(&jms, &schema, &opts).expect("imports");
        assert_eq!(report.sky_lights, 2);
        let block = tag.root().field("sky lights").and_then(|f| f.as_block()).expect("sky lights");
        assert_eq!(block.len(), 2);
        let first = block.element(0).unwrap();
        assert_eq!(first.read_vec3("direction"), v(0.0, 0.0, 1.0));
        assert_eq!(first.read_vec3("intensity"), v(0.5, 0.25, 2.0));
        assert_eq!(first.read_real("solid angle"), Some(0.03));
        assert_eq!(block.element(1).unwrap().read_vec3("direction"), v(0.00001, 0.0, 0.0));

        let back = JmsFile::from_render_model(&tag).expect("extracts");
        assert_eq!(back.skylights.len(), 2);
        assert_eq!(back.skylights[0].direction, v(0.0, 0.0, 1.0));
        assert_eq!(back.skylights[1].solid_angle, 0.5);
    }

    /// A game whose render model has no `sky lights` block (Halo 4) imports
    /// the model without them and says so.
    #[test]
    fn skylights_on_a_game_without_sky_lights_are_reported() {
        let opts = RenderOptions { prt_samples: None, ..Default::default() };
        let schema = crate::test_kits::definition("halo4_mcc/render_model.json");
        let mut jms = one_triangle();
        jms.skylights = vec![crate::jms::JmsSkylight {
            direction: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            intensity: RealVector3d { i: 1.0, j: 1.0, k: 1.0 },
            solid_angle: 0.5,
        }];
        let (_, report) = render_model_from_jms(&jms, &schema, &opts).expect("imports");
        assert_eq!(report.sky_lights, 0);
        assert!(report.skipped.iter().any(|line| line.contains("sky lights")), "{:?}", report.skipped);
    }

    /// E04c-S2-08: two LOD sections of one permutation are one permutation in
    /// the region, as tool writes it, and the second section is reported, not
    /// written as a second permutation of the same name.
    #[test]
    fn lod_sections_of_one_permutation_write_one_permutation() {
        let mut jms = one_triangle();
        jms.materials = vec![
            JmsMaterial { name: "near".into(), material_name: "(1) l1 base body".into() },
            JmsMaterial { name: "far".into(), material_name: "(2) l2 base body".into() },
        ];
        let far: Vec<_> = jms.vertices.iter().cloned().map(|mut v| {
            v.position.z = 50.0;
            v
        }).collect();
        jms.vertices.extend(far);
        jms.triangles.push(JmsTriangle { material: 1, v: [3, 4, 5], region: 0 });
        let opts = RenderOptions { prt_samples: None, ..Default::default() };
        let schema = crate::test_kits::definition("halo3_mcc/render_model.json");
        let (tag, report) = render_model_from_jms(&jms, &schema, &opts).expect("imports");
        assert_eq!((report.regions, report.permutations), (1, 1));
        assert!(report.skipped.iter().any(|line| line.contains("'l1 base body'")), "{:?}", report.skipped);
        assert!(!report.skipped.iter().any(|line| line.contains("'l2 base body' (")), "{:?}", report.skipped);
        let permutations = tag.root().field_path("regions[0]/permutations").and_then(|f| f.as_block()).map(|b| b.len());
        assert_eq!(permutations, Some(1));
    }

    /// Tool keys sections by LOD index, and no token, `l2` and an unknown
    /// token are all LOD index 1: they are one section (both triangles in
    /// one mesh), and the unknown token is reported. An `l1` section beside
    /// it is the one not written, whichever comes first.
    #[test]
    fn no_token_l2_and_unknown_tokens_are_one_lod_1_section() {
        let mut jms = one_triangle();
        jms.materials = vec![
            JmsMaterial { name: "near".into(), material_name: "(1) l1 base body".into() },
            JmsMaterial { name: "plain".into(), material_name: "(2) base body".into() },
            JmsMaterial { name: "odd".into(), material_name: "(3) l7 base body".into() },
        ];
        let shifted = |z: f32| -> Vec<_> {
            jms.vertices.iter().cloned().map(|mut v| {
                v.position.z = z;
                v
            }).collect()
        };
        let (b, c) = (shifted(50.0), shifted(100.0));
        jms.vertices.extend(b);
        jms.vertices.extend(c);
        jms.triangles.push(JmsTriangle { material: 1, v: [3, 4, 5], region: 0 });
        jms.triangles.push(JmsTriangle { material: 2, v: [6, 7, 8], region: 0 });
        let opts = RenderOptions { prt_samples: None, ..Default::default() };
        let schema = crate::test_kits::definition("halo3_mcc/render_model.json");
        let (_, report) = render_model_from_jms(&jms, &schema, &opts).expect("imports");
        assert_eq!((report.permutations, report.meshes), (1, 1));
        assert_eq!(report.per_mesh.first().map(|m| m.0), Some(2), "{:?}", report.per_mesh);
        assert!(report.skipped.iter().any(|line| line.contains("unknown LOD index 'l7'")), "{:?}", report.skipped);
        assert!(report.skipped.iter().any(|line| line.contains("'l1 base body'")), "{:?}", report.skipped);
    }

    /// E04c-S2-04: Halo 3's tool refuses a section over 32,767 vertices, so
    /// a Halo 3 mesh of 33,124 is refused at that cap, not at the format's
    /// 65,535 (where it would only fail later, on its index count).
    #[test]
    fn a_halo3_mesh_over_tools_section_cap_is_refused() {
        const N: usize = 182;
        let mut jms = one_triangle();
        let template = jms.vertices[0].clone();
        jms.vertices = (0..N * N)
            .map(|i| crate::jms::JmsVertex {
                position: RealPoint3d { x: (i % N) as f32 * 10.0, y: (i / N) as f32 * 10.0, z: 0.0 },
                uvs: vec![RealPoint2d { x: (i % N) as f32 / N as f32, y: (i / N) as f32 / N as f32 }],
                ..template.clone()
            })
            .collect();
        jms.triangles = (0..N - 1)
            .flat_map(|y| (0..N - 1).map(move |x| (y * N + x) as u32))
            .flat_map(|a| {
                let n = N as u32;
                [[a, a + 1, a + n], [a + 1, a + n + 1, a + n]]
            })
            .map(|v| JmsTriangle { material: 0, v, region: 0 })
            .collect();
        let opts = RenderOptions { prt_samples: None, ..Default::default() };
        let schema = crate::test_kits::definition("halo3_mcc/render_model.json");
        match render_model_from_jms(&jms, &schema, &opts) {
            Err(super::RenderError::MeshTooLarge { vertices, max, .. }) => {
                assert_eq!((vertices, max), (N * N, 32_767));
            }
            other => panic!("expected the section cap, got {:?}", other.map(|(_, report)| report.meshes)),
        }
    }
}

#[cfg(test)]
mod marker_scope_tests {
    use super::{RegionTable, local_transform, marker_scale, marker_scope_indices, node_byte};

    /// A JMS radius takes the position factor into the tag's scale, and the
    /// unset `-1` becomes 0 as Tool clamps it, never a negative scale.
    #[test]
    fn a_marker_radius_imports_as_its_scale_and_an_unset_one_as_zero() {
        assert!((marker_scale(100.0, 0.01) - 1.0).abs() < 1e-6);
        assert_eq!(marker_scale(-1.0, 0.01), 0.0);
    }

    #[test]
    fn node_translations_follow_the_scale_option() {
        use crate::jms::{JmsFile, JmsNode};
        use crate::math::{RealPoint3d, RealQuaternion};
        let node = |parent, x| JmsNode {
            name: "n".into(),
            parent,
            rotation: RealQuaternion::IDENTITY,
            translation: RealPoint3d { x, y: 0.0, z: 0.0 },
        };
        let jms = JmsFile { nodes: vec![node(-1, 10.0), node(0, 30.0)], ..Default::default() };
        let (root, _) = local_transform(&jms, 0, 2.0);
        assert!((root.x - 20.0).abs() < 1e-5, "{root:?}");
        let (child, _) = local_transform(&jms, 1, 2.0);
        assert!((child.x - 40.0).abs() < 1e-5, "{child:?}");
    }

    #[test]
    fn nodes_past_127_keep_their_byte_rather_than_becoming_node_zero() {
        assert_eq!(node_byte(5), 5);
        assert_eq!(node_byte(200) as u8, 200);
        assert_eq!(node_byte(254) as u8, 254);
        assert_eq!(node_byte(-1), -1);
    }

    fn regions() -> RegionTable {
        vec![
            ("base".to_owned(), vec![("default".to_owned(), 0)]),
            ("l_pod".to_owned(), vec![("default".to_owned(), 1), ("base".to_owned(), 2)]),
        ]
    }

    /// A scoped marker comes out on the region and permutation its prefix
    /// names, case-folded, instead of on every region with the prefix left in
    /// its name.
    #[test]
    fn a_scoped_marker_resolves_to_the_regions_and_permutations_indices() {
        let mut skipped = Vec::new();
        assert_eq!(marker_scope_indices("(BASE l_pod)fx_boost", &regions(), &mut skipped), (1, 1));
        assert_eq!(marker_scope_indices("(l_pod)fx_boost", &regions(), &mut skipped), (1, -1));
        assert_eq!(marker_scope_indices("fx_boost", &regions(), &mut skipped), (-1, -1));
        assert!(skipped.is_empty(), "{skipped:?}");
    }

    #[test]
    fn a_scope_naming_nothing_in_the_model_stays_global_and_is_reported() {
        let mut skipped = Vec::new();
        assert_eq!(marker_scope_indices("(nowhere)fx", &regions(), &mut skipped), (-1, -1));
        assert_eq!(marker_scope_indices("(ghost base)fx", &regions(), &mut skipped), (0, -1));
        assert_eq!(skipped.len(), 2, "{skipped:?}");
    }

    #[test]
    fn the_group_name_is_the_bare_marker_name() {
        let (_, _, bare) = crate::jms_generation::marker_scope_tokens("(base l_pod)fx_boost");
        assert_eq!(bare, "fx_boost");
    }
}
