//! ASS → `scenario_structure_bsp`, the geometry core.
//!
//! [`crate::ass`] takes a structure BSP apart into an ASS scene and
//! [`crate::ass_parse`] reads one back. This puts a scene into a tag,
//! which is the direction an importer needs.
//!
//! # Scope, stated plainly
//!
//! An sbsp has 56 top-level blocks. This writes materials, world bounds,
//! clusters and the render geometry they point at, the structure
//! collision BSP, cluster portals, the leaf partition that files every
//! leaf under a cluster, and instanced geometry (unless turned off). It
//! leaves the rest empty, so it is **not** enough for a level to run:
//! pathfinding, lightmap data, weather and the FX palettes are absent,
//! and the report's `not_written` says so on every build.
//!
//! # What is easy to get silently wrong
//!
//! **sbsp meshes are triangle lists, not strips.** `render_model` uses
//! strips and shares the same `global_mesh_block` layout, `index buffer
//! type` even reads `triangle strip` on some shipped sbsp meshes, and
//! reading one as the other produces a mesh that looks plausible and is
//! wrong everywhere — [`crate::ass`] measured list interpretation at
//! 1.000 face-normal correlation against ~0.50 for strips. Lists it is.
//!
//! **Positions are centimetres in ASS and world units in the tag**, a
//! factor of 100, and the V coordinate is flipped between them. Both are
//! silent if missed: the model is simply the wrong size or its textures
//! are upside down.
//!
//! # Checking it
//!
//! The pair of modules is its own oracle. Build a tag from a scene,
//! export it back with [`crate::ass::AssFile::from_scenario_structure_bsp`],
//! and the geometry must come back unchanged — same vertex count, same
//! positions, same triangles with the same materials and winding. The
//! test does that against scenes taken from shipped BSPs, so the inputs
//! are real rather than hand-made.

use std::path::Path;

use crate::ass::{AssFile, AssObjectPayload};
use crate::math::{RealOrientation, RealPoint2d, RealPoint3d, RealVector3d};
use crate::render_import::QuantizeBounds;
use crate::shader_collections::{NoShaders, ShaderResolver, ShaderTag};
use crate::tag_writer::{block_limit, try_set, try_set_index_run, try_set_option};
use crate::{TagFieldData, TagFile};

/// ASS centimetres to world units.
const ASS_TO_WORLD: f32 = crate::geometry::JMS_TO_WORLD;

/// Triangles per part.
///
/// `index count` is a `short_integer`, so a part's run must stay under
/// 32,768 indices; 10,922 triangles is 32,766 of them and a whole number
/// of triangles. Going over writes a negative count, and a reader that
/// treats that as an empty range drops the geometry without complaining.
const MAX_TRIANGLES_PER_PART: usize = 10_922;

/// Why a scene could not be written.
#[derive(Debug, Clone, PartialEq)]
pub enum SbspError {
    Schema(String),
    MissingField(String),
    /// No mesh in the scene had any geometry.
    Empty,
    /// Every render mesh is placed more than once, so all of it became
    /// instanced geometry and nothing is left to be a cluster, which a
    /// structure needs. Importing with instancing off bakes them instead.
    NoClusters,
    /// A mesh needs more indices than the block can address (65,535, the
    /// render importer's limit too). Refused, not split.
    TooManyIndices { object: usize, section: String, indices: usize },
    /// A mesh has more vertices than tool's per-section cap for the schema's
    /// game ([`crate::geometry::max_vertices_per_mesh`]). Refused like tool
    /// refuses it, never split: `section` names the object as the scene does
    /// (its first instance's name).
    TooManyVertices { object: usize, section: String, vertices: usize, max: usize },
    /// A mesh triangle names a vertex past the end of its object's list.
    BadVertexIndex { object: usize, index: u32, vertices: usize },
    /// The scene needs more elements in a block than the schema allows.
    TooMany { block: &'static str, count: usize, max: usize },
    /// The point welder failed on the structure collision, as tool's does
    /// when it has not converged in ten passes. See [`crate::weld`].
    Weld(crate::weld::WeldError),
}

impl From<crate::weld::WeldError> for SbspError {
    fn from(error: crate::weld::WeldError) -> Self {
        Self::Weld(error)
    }
}

impl From<crate::tag_writer::MissingField> for SbspError {
    fn from(missing: crate::tag_writer::MissingField) -> Self {
        Self::MissingField(missing.0)
    }
}

impl std::fmt::Display for SbspError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Schema(m) => write!(f, "{m}"),
            Self::MissingField(m) => write!(f, "the schema has no field {m:?}"),
            Self::Empty => write!(f, "the scene has no geometry to import"),
            Self::NoClusters => write!(
                f,
                "every render mesh in the scene is placed more than once, so all of it is instanced geometry and no cluster is left; place one mesh once, or import with instanced geometry off"
            ),
            Self::TooMany { block, count, max } => write!(
                f,
                "the scene needs {count} {block}, over the {max} the structure allows"
            ),
            Self::TooManyIndices { object, section, indices } => write!(
                f,
                "section '{section}' (object {object}) needs {indices} indices, over the 65,535 a mesh can address; split it in the scene"
            ),
            Self::TooManyVertices { object, section, vertices, max } => write!(
                f,
                "{} (object {object}); split it in the scene",
                crate::geometry::section_vertex_cap_message(section, *vertices, *max)
            ),
            Self::BadVertexIndex { object, index, vertices } => write!(
                f,
                "object {object} has a triangle naming vertex {index}, but only {vertices} vertices"
            ),
            Self::Weld(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for SbspError {}

type R<T> = Result<T, SbspError>;

/// What a mesh in a structure scene is for.
///
/// Decided by the material its triangles use. `ass.rs` writes these
/// markers when it takes a BSP apart, and tool recognises the same names
/// when re-importing one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshRole {
    /// Ordinary render geometry: becomes a cluster.
    Render,
    /// A cluster portal, one convex polygon per mesh.
    Portal,
    /// A weather polyhedron.
    Weather,
    /// Collision-only geometry, which never reaches the render path.
    Collision,
}

/// A mesh's role: its first triangle's material's ([`role_of_material`]),
/// and plain render geometry when it has no triangles or that triangle no
/// material (-1, which is not material 0's role) or one past the list.
pub fn mesh_role(ass: &AssFile, triangles: &[crate::ass::AssTriangle]) -> MeshRole {
    triangles
        .first()
        .and_then(|t| usize::try_from(t.material).ok().and_then(|m| ass.materials.get(m)))
        .map(|m| role_of_material(&m.name))
        .unwrap_or(MeshRole::Render)
}

/// Which role a material name marks.
///
/// All three are prefixes, matched as written: `+portal` and `+weather`
/// start the name, and any name starting `@` is collision only, which
/// covers both spellings `ass.rs` and the kit use (`@collision_only`,
/// `@CollideOnly`).
pub fn role_of_material(name: &str) -> MeshRole {
    if name.starts_with("+portal") {
        MeshRole::Portal
    } else if name.starts_with("+weather") {
        MeshRole::Weather
    } else if name.starts_with('@') {
        MeshRole::Collision
    } else {
        MeshRole::Render
    }
}

/// What was written.
#[derive(Debug, Clone, Default)]
pub struct SbspReport {
    pub materials: usize,
    pub clusters: usize,
    pub vertices: usize,
    pub triangles: usize,
    /// Objects that carried no geometry, or none this writes.
    pub skipped_objects: usize,
    /// Meshes recognised as portals, weather or collision. Portals become
    /// cluster portals and collision meshes the structure collision BSP;
    /// weather is counted here but not written.
    pub portals: usize,
    pub weather: usize,
    pub collision_meshes: usize,
    /// Surfaces in the structure collision BSP.
    pub collision_surfaces: usize,
    /// (leaf, surface) pairs the collision builder assigned.
    pub collision_pairs: usize,
    /// Winged edges the collision needs.
    pub collision_edges: usize,
    /// Worst distance a surface vertex sits from its own plane.
    pub worst_plane_offset: f32,
    /// Cluster portals written, and their vertices.
    pub portals_written: usize,
    pub portal_vertices: usize,
    /// Instanced geometry: distinct definitions, and placements of them.
    pub instance_definitions: usize,
    pub instance_placements: usize,
    /// Leaves given a cluster, and cluster-to-portal links written.
    pub leaves_written: usize,
    pub cluster_portal_links: usize,
    /// Portals with the same cluster on both sides.
    pub portals_dividing_nothing: usize,
    /// The sealed world was built from the render geometry, because the
    /// scene marked no collision meshes.
    pub collision_from_render: bool,
    /// Leaves no cluster could reach, filed by nearest geometry instead.
    pub leaves_unseeded: usize,
    pub adjacency_fragments: usize,
    pub adjacency_joins: usize,
    pub regions_found: usize,
    pub largest_region: usize,
    pub solid_leaves: usize,
    pub portal_same_leaf: usize,
    pub portal_same_region: usize,
    pub portal_same_cluster_diff_region: usize,
    pub portal_notes: Vec<String>,
    /// Each collision surface's ring, as built.
    pub collision_rings: Vec<Vec<[f32; 3]>>,

    /// What became of materials that did not resolve as written: shaders
    /// not found, unknown `+type`s, and types given no sbsp material.
    pub material_notes: Vec<MaterialNote>,

    /// Blocks a running level needs that this does not fill.
    pub not_written: Vec<String>,
}

/// A note about the scene's materials, kept apart from
/// [`SbspReport::not_written`] so a caller can pick them out without
/// matching text. [`Display`](std::fmt::Display) renders each as one line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MaterialNote {
    /// Material `material` names a `+type` tool does not know, `token`;
    /// tool reads it as none, and so does this.
    UnknownType { material: String, token: String },
    /// These materials are of a type tool gives no sbsp material; their
    /// triangles name none.
    NoSbspMaterial { materials: Vec<String> },
    /// No shader by these names was found, so their materials' render
    /// method is `shaders\invalid`.
    ShaderNotFound { shaders: Vec<String> },
}

impl std::fmt::Display for MaterialNote {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownType { material, token } => {
                write!(f, "material '{material}': unknown material type '{token}', read as none, as tool does")
            }
            Self::NoSbspMaterial { materials } => write!(
                f,
                "materials of a type tool gives no sbsp material ({}): their triangles name none",
                materials.join(", ")
            ),
            Self::ShaderNotFound { shaders } => write!(
                f,
                "material render methods: unable to find shader ({}) anywhere, so they are shaders\\invalid",
                shaders.join(", ")
            ),
        }
    }
}

/// What to write beyond the geometry every scene has.
#[derive(Debug, Clone, Copy)]
pub struct SbspOptions {
    /// Write instanced geometry definitions and their placements.
    ///
    /// On. A prop placed a hundred times is one definition and a hundred
    /// placements, which is what instancing is for and what the tag
    /// expects. Turning this off treats every authored mesh as its own
    /// cluster baked at its *first* placement: an object placed more than
    /// once keeps only that one copy, and the report's `not_written` says
    /// how many placements were dropped.
    ///
    /// Verified by placing the scene rather than by matching objects one
    /// to one. Those are not the same claim: the trip through world
    /// units quantises, so two near-identical copies of a prop land on
    /// the same values and merge into one definition placed twice. The
    /// object count moves and the scene does not.
    pub instanced_geometry: bool,
}

impl Default for SbspOptions {
    fn default() -> Self {
        Self { instanced_geometry: true }
    }
}

/// Build a `scenario_structure_bsp` from an ASS scene.
pub fn structure_bsp_from_ass(ass: &AssFile, schema: &Path) -> R<(TagFile, SbspReport)> {
    structure_bsp_from_ass_with(ass, schema, SbspOptions::default())
}

/// Build a `scenario_structure_bsp`, choosing what else to write. No
/// shader is resolved ([`NoShaders`]): every material is written as
/// `shaders\invalid` and reported; [`structure_bsp_from_ass_resolving`]
/// takes a resolver.
pub fn structure_bsp_from_ass_with(
    ass: &AssFile,
    schema: &Path,
    opts: SbspOptions,
) -> R<(TagFile, SbspReport)> {
    structure_bsp_from_ass_resolving(ass, schema, opts, &NoShaders)
}

/// Build a `scenario_structure_bsp`, resolving each material's shader as
/// tool does through `shaders` (a kit's [`crate::shader_collections::ShaderCollections`]).
pub fn structure_bsp_from_ass_resolving(
    ass: &AssFile,
    schema: &Path,
    opts: SbspOptions,
    shaders: &dyn ShaderResolver,
) -> R<(TagFile, SbspReport)> {
    let mut report = SbspReport::default();
    let mut tag = TagFile::new(schema).map_err(|e| {
        SbspError::Schema(format!(
            "cannot create a scenario_structure_bsp from {}: {e}",
            schema.display()
        ))
    })?;
    // Tool's per-section vertex cap for the schema's game; an object over it
    // is refused, as tool refuses it.
    let max_vertices = crate::geometry::max_vertices_per_mesh(crate::geometry::game_of_definition(schema));

    // Every MESH that carries geometry becomes one cluster. A real
    // importer partitions space into clusters by visibility, which this
    // does not compute; one cluster per authored mesh keeps the geometry
    // intact and the mapping obvious, and the portals only divide them.
    let mut meshes: Vec<(usize, &Vec<crate::ass::AssVertex>, &Vec<crate::ass::AssTriangle>)> =
        Vec::new();
    let mut with_geometry = 0usize;
    // Portal and collision objects, by index: they are placed below,
    // once the instance transforms are known.
    let mut collision_objects: Vec<usize> = Vec::new();
    let mut portal_objects: Vec<usize> = Vec::new();
    for (i, o) in ass.objects.iter().enumerate() {
        let AssObjectPayload::Mesh { vertices, triangles } = &o.payload else { continue };
        if vertices.is_empty() || triangles.is_empty() {
            continue;
        }
        // The text parser refuses these, but an `AssFile` can be built in
        // code, and everything below indexes the object's vertices by them.
        if let Some(&index) =
            triangles.iter().flat_map(|t| t.v.iter()).find(|&&v| v as usize >= vertices.len())
        {
            return Err(SbspError::BadVertexIndex { object: i, index, vertices: vertices.len() });
        }
        with_geometry += 1;
        // A mesh's role is its material's, and a marker material means
        // the geometry belongs somewhere other than the render path.
        match mesh_role(ass, triangles) {
            MeshRole::Render => meshes.push((i, vertices, triangles)),
            MeshRole::Portal => {
                report.portals += 1;
                portal_objects.push(i);
            }
            MeshRole::Weather => report.weather += 1,
            MeshRole::Collision => {
                report.collision_meshes += 1;
                collision_objects.push(i);
            }
        }
    }
    report.skipped_objects = ass.objects.len() - with_geometry;
    if meshes.is_empty() {
        return Err(SbspError::Empty);
    }

    // An object too big for one mesh is refused, as H3 MCC tool refuses
    // it ("section has too many vertices", `sub_14015E100`, unconditional):
    // tool never splits a section, and neither does this.
    for (object, v, t) in &meshes {
        // Every vertex of the object is written to its mesh.
        let vertices = v.len();
        if vertices > max_vertices {
            return Err(SbspError::TooManyVertices {
                object: *object,
                section: object_section_name(ass, *object),
                vertices,
                max: max_vertices,
            });
        }
        if t.len() * 3 > MAX_INDICES_PER_MESH {
            return Err(SbspError::TooManyIndices {
                object: *object,
                section: object_section_name(ass, *object),
                indices: t.len() * 3,
            });
        }
    }

    // A cluster also carries its placement in its vertices. A cluster is
    // placed by one INSTANCE and the tag has nowhere to put that
    // transform, so it has to be baked in: an artist places the whole
    // structure wherever the scene sits. Ignoring it left 209 of armory's
    // placements at the origin instead of where they belong.
    let placements = instance_placements(ass);
    let instance_world = instance_world_orientations(ass);
    let authored: Vec<usize> = meshes.iter().map(|(object, _, _)| *object).collect();
    if !opts.instanced_geometry
        && let Some(line) = dropped_placements_note(&authored, &placements) {
            report.not_written.push(line);
        }
    let (pieces, instanced_placements) = structure_pieces(ass, &authored, &placements, opts.instanced_geometry);
    let geometry: std::collections::BTreeMap<usize, (&Vec<crate::ass::AssVertex>, &Vec<crate::ass::AssTriangle>)> =
        meshes.iter().map(|(object, v, t)| (*object, (*v, *t))).collect();
    // A structure piece's geometry, moved to where its placement puts it.
    // Instanced geometry stays as authored: the placement block carries
    // its transforms.
    let baked: Vec<Option<(Vec<crate::ass::AssVertex>, Vec<crate::ass::AssTriangle>)>> = pieces
        .iter()
        .map(|piece| {
            if piece.instanced {
                return None;
            }
            let place = piece.placement.and_then(|i| instance_world.get(i)).and_then(Placement::of)?;
            let &(v, t) = geometry.get(&piece.object)?;
            Some((v.iter().map(|vert| place.apply(vert)).collect(), place.place_triangles(t)))
        })
        .collect();
    let mut meshes: Vec<MeshRef<'_>> = Vec::with_capacity(pieces.len());
    let mut is_definition: Vec<bool> = Vec::with_capacity(pieces.len());
    for (piece, moved) in pieces.iter().zip(&baked) {
        let Some(&(v, t)) = geometry.get(&piece.object) else { continue };
        let (verts, tris) = moved.as_ref().map_or((v, t), |(mv, mt)| (mv, mt));
        let mesh = meshes.len();
        meshes.push(MeshRef { object: piece.object, mesh, verts, tris });
        is_definition.push(piece.instanced);
    }

    // Split the render meshes into clusters and instanced geometry, by
    // the instance names, as tool splits them ([`structure_pieces`]).
    let mut clusters: Vec<MeshRef<'_>> = Vec::new();
    let mut definitions: Vec<MeshRef<'_>> = Vec::new();
    for (m, definition) in meshes.iter().zip(&is_definition) {
        if *definition {
            definitions.push(*m);
        } else {
            clusters.push(*m);
        }
    }
    if clusters.is_empty() {
        // `meshes` is not empty (checked above), so the scene has geometry:
        // every piece of it went to instanced geometry.
        return Err(SbspError::NoClusters);
    }

    // The definitions' meshes are moved to the front once folded
    // ([`definitions_first`]), as tool lays them out; clusters and
    // definitions each keep their authored order, which is the order the
    // exporter emits them in.
    // Two definitions with identical geometry are one definition placed
    // twice — that is what instancing is for, and the exporter collapses
    // them on the way out, so leaving them separate here makes a scene
    // that cannot round-trip. The survivor keeps the first object's
    // mesh, and the duplicate's placements point at it.
    let Folded { meshes, clusters, definitions, alias } =
        fold_identical_definitions(meshes, clusters, definitions);
    let (meshes, clusters, definitions) = definitions_first(&meshes, clusters, definitions);
    // Fold the duplicates' placements onto the survivor.
    let mut instanced_placements = instanced_placements;
    for (dup, first) in &alias {
        if let Some(extra) = instanced_placements.remove(dup) {
            instanced_placements.entry(*first).or_default().extend(extra);
        }
    }

    // `add_element` does not enforce a block's limit, so the blocks a
    // scene sizes are checked against the schema before anything is
    // written past what the game reads.
    let materials = plan_materials(ass, shaders, &mut report);
    for (block, count) in [
        ("materials", materials.entries.len()),
        ("render geometry/meshes", meshes.len()),
        ("clusters", clusters.len()),
    ] {
        if let Some(max) = block_limit(&tag, block)
            && count > max
        {
            return Err(SbspError::TooMany { block, count, max });
        }
    }
    write_materials(&mut tag, &materials, &mut report)?;
    write_world_bounds(&mut tag, &clusters)?;
    write_render_geometry(&mut tag, &meshes, &materials.remap, definitions.len(), max_vertices, &mut report)?;
    write_clusters(&mut tag, &clusters, &mut report)?;
    // A sealed world, from whatever the scene offers.
    //
    // A scene exported from a tag marks its collision with
    // `@collision_only`, because that is how the exporter round-trips
    // what the tag already held. An artist scene does not: not one of
    // the kit's fourteen source levels carries a collision-marked mesh,
    // and they are what a level is actually built from. For those the
    // sealed world is the level's own surfaces, which is what tool
    // derives it from too — without this they imported with no collision
    // at all, and so no partition either.
    //
    // Portals and collision sit where their instances put them, as the
    // render geometry does: tool bakes every mesh instance's world
    // orientation into its vertices whatever its material, so a portal or
    // a collision mesh under a moved frame moves with it. One copy per
    // placement; an object nothing places is taken as authored.
    let placed_portals = placed_copies(ass, &portal_objects, &placements, &instance_world);
    let portals: Vec<(&[crate::ass::AssVertex], &Vec<crate::ass::AssTriangle>)> =
        placed_portals.iter().map(|(v, t)| (&**v, *t)).collect();
    let placed_collision = placed_copies(ass, &collision_objects, &placements, &instance_world);
    let collision: Vec<(&[crate::ass::AssVertex], &Vec<crate::ass::AssTriangle>)> =
        placed_collision.iter().map(|(v, t)| (&**v, *t)).collect();
    let from_render: Vec<(&[crate::ass::AssVertex], &Vec<crate::ass::AssTriangle>)> =
        clusters.iter().map(|m| (m.verts.as_slice(), m.tris)).collect();
    let collision_source = if collision.is_empty() { &from_render } else { &collision };
    if collision.is_empty() {
        report.collision_from_render = true;
    }
    // The portals come first: their planes are forced into the sealed
    // world so that no cell straddles one, which is what lets the two
    // sides of a portal be different clusters at all.
    let mut portal_rings = portal_rings(&portals, &mut report);
    // The limit is the game's: 1024 for Halo 3 to Reach, 1000 after.
    if let Some(limit) = block_limit(&tag, "cluster portals")
        && portal_rings.len() > limit
    {
        report.not_written.push(format!(
            "cluster portals: {} of them, over the {limit} a structure may carry",
            portal_rings.len()
        ));
        portal_rings.clear();
    }
    let world = world_box(&clusters, &collision, &portal_rings);
    let collides: Vec<bool> = ass.materials.iter().map(material_collides).collect();
    let sealed =
        write_structure_collision(&mut tag, collision_source, &materials.remap, &collides, &portal_rings, world, &mut report)?;
    if !portal_rings.is_empty() {
        write_portal_block(&mut tag, &portal_rings, &mut report)?;
    }
    write_instanced_geometry(&mut tag, &instance_world, &definitions, &instanced_placements, &mut report)?;

    // The partition needs both: the tree supplies the leaves, and the
    // portals are what divides the clusters they are filed under.
    if let Some(sealed) = &sealed {
        write_partition(&mut tag, sealed, &clusters, &portal_rings, world, &mut report)?;
    } else {
        report.not_written.push("the leaf partition (no sealed world to divide)".into());
    }

    // What a level still needs that this does not author, or authors
    // only approximately. Kept honest as each piece lands.
    // Extended, not assigned: everything pushed above (a refused collision
    // BSP, dropped meshes, a missing partition) has to reach the caller too.
    report.not_written.extend(
        [
            "tool's own leaf partition (leaves are grouped into regions \
             flooded across leaf adjacency up to the portals, each region is \
             filed under the cluster its seed leaves vote for, and only a \
             region no seed reached falls back to the nearest cluster \
             geometry)",
            "pathfinding data",
            "lightmap-facing data (per-vertex lighting, PRT, lightmap texcoords)",
            "weather, atmosphere, sound and camera FX palettes",
        ]
        .iter()
        .map(|s| (*s).to_owned()),
    );
    if !opts.instanced_geometry {
        report.not_written.push("instanced geometry (turned off for this build)".into());
    }

    Ok((tag, report))
}

/// With instancing off, each render mesh becomes one cluster baked at its
/// first placement, so every further placement of the same object is not
/// written. Says how many, or `None` when every object is placed once.
fn dropped_placements_note<V>(
    authored: &[usize],
    placements: &std::collections::BTreeMap<usize, Vec<V>>,
) -> Option<String> {
    let mut objects = 0usize;
    let mut dropped = 0usize;
    let mut seen = std::collections::HashSet::new();
    for object in authored {
        if !seen.insert(*object) {
            continue;
        }
        if let Some(list) = placements.get(object).filter(|list| list.len() > 1) {
            objects += 1;
            dropped += list.len() - 1;
        }
    }
    (dropped > 0).then(|| {
        format!(
            "{dropped} placements of {objects} objects placed more than once (instanced geometry \
             is off, so each such object is baked once, at its first placement)"
        )
    })
}

/// Positions, and triangles as corners plus a material.
type Soup = (Vec<RealPoint3d>, Vec<([u32; 3], i16)>);

/// One point per position, at the collision path's own tolerances (positions
/// only; collision does not split on normals), with the triangles renumbered
/// onto them and those the weld collapsed dropped.
fn weld_collision_soup(
    positions: &[RealPoint3d],
    tris: &[([u32; 3], i16)],
) -> Result<Soup, crate::weld::WeldError> {
    let source: Vec<crate::weld::WeldVertex> = positions
        .iter()
        .map(|&position| crate::weld::WeldVertex {
            position,
            normal: Default::default(),
            texcoords: Vec::new(),
            influences: Vec::new(),
            color: None,
        })
        .collect();
    let corners: Vec<[u32; 3]> = tris.iter().map(|(corners, _)| *corners).collect();
    let welded = crate::collision_import::weld_collision(
        &source,
        &corners,
        &crate::collision_import::CollisionOptions::default().weld,
    )?;
    let positions = welded.vertices.iter().map(|vertex| vertex.position).collect();
    // A triangle the weld collapsed is gone.
    let tris = welded.kept_triangles().map(|(i, corners)| (corners, tris[i].1)).collect();
    Ok((positions, tris))
}

/// Build and write the sealed world from the collision-marked meshes.
///
/// A structure BSP keeps its collision in the same shape a
/// `collision_model` does, so this is the same builder and the same ray
/// check — no second implementation to keep honest.
fn write_structure_collision(
    tag: &mut TagFile,
    meshes: &[(&[crate::ass::AssVertex], &Vec<crate::ass::AssTriangle>)],
    material_remap: &[i32],
    collides: &[bool],
    portals: &[Vec<RealPoint3d>],
    world: [[f32; 2]; 3],
    report: &mut SbspReport,
) -> R<Option<crate::collision_import::CollisionBsp>> {
    if meshes.is_empty() {
        report.not_written.push("the structure collision BSP (no collision-marked meshes)".into());
        return Ok(None);
    }

    // Merge every collision mesh into one soup: the sealed world is a
    // single BSP, not one per authored object.
    let mut positions: Vec<RealPoint3d> = Vec::new();
    let mut tris: Vec<([u32; 3], i16)> = Vec::new();
    for (verts, triangles) in meshes {
        let base = positions.len() as u32;
        for v in verts.iter() {
            positions.push(RealPoint3d {
                x: v.position.x * ASS_TO_WORLD,
                y: v.position.y * ASS_TO_WORLD,
                z: v.position.z * ASS_TO_WORLD,
            });
        }
        for t in triangles.iter() {
            // A material that does not collide (`!` render only, `+portal`
            // and the rest, [`material_collides`]) adds nothing to the
            // sealed world. No material, or one past the list, is kept.
            if usize::try_from(t.material).ok().and_then(|m| collides.get(m)) == Some(&false) {
                continue;
            }
            tris.push((
                [t.v[0] + base, t.v[1] + base, t.v[2] + base],
                // No material (-1) stays none rather than taking material 0's
                // shader and physics; nor does one tool writes no entry for.
                i16::try_from(remap_material(material_remap, t.material)).unwrap_or(-1),
            ));
        }
    }

    // Welded first, as the collision_model path is. An ASS vertex is split by
    // normal and texcoord, and every mesh brings its own copy of a corner it
    // shares with the next, so the soup as gathered shares no edge at all:
    // nothing could merge into a polygon, every triangle stayed a surface
    // with three edges of its own, and a level Tool fits in the small format
    // (bunkerworld: 41,710 edges) came out at 89,721 and was refused.
    let (positions, tris) = weld_collision_soup(&positions, &tris)?;

    let planes: Vec<([f32; 3], f32)> = portals
        .iter()
        .filter(|r| r.len() >= 3)
        .filter_map(|r| {
            let n = ring_normal(r)?;
            Some((n, n[0] * r[0].x + n[1] * r[0].y + n[2] * r[0].z))
        })
        .collect();
    let bsp = match crate::collision_import::collision_bsp_from_triangles_with_portals(
        &positions,
        &tris,
        &planes,
        world,
    ) {
        Ok(b) => b,
        Err(e) => {
            // A refusal here is worth saying out loud rather than
            // leaving as an empty block that reads as "no collision".
            report
                .not_written
                .push(format!("the structure collision BSP — the builder refused it: {e}"));
            return Ok(None);
        }
    };
    report.collision_surfaces = bsp.surfaces();
    report.collision_pairs = bsp.assigned_pairs();
    report.collision_rings = bsp.rings();
    report.collision_edges = bsp.edges();
    report.worst_plane_offset = bsp.worst_plane_offset();


    let mut root = tag.root_mut();
    with_raw_items(&mut root, |item| {
        let mut cf = item
            .field_mut("collision bsp")
            .ok_or_else(|| SbspError::MissingField("collision bsp".into()))?;
        let mut cb = cf
            .as_block_mut()
            .ok_or_else(|| SbspError::MissingField("collision bsp (not a block)".into()))?;
        let bi = cb.add_element();
        let mut el = cb
            .element_mut(bi)
            .ok_or_else(|| SbspError::MissingField("collision bsp element".into()))?;
        crate::collision_import::write_collision_bsp(&mut el, &bsp)
            .map_err(|e| SbspError::Schema(format!("cannot write the collision bsp: {e}")))
    })?;

    Ok(Some(bsp))
}

/// The largest ring a cluster portal may have: the schema's own limit, and
/// the same in every game.
const MAX_PORTAL_VERTICES: usize = 128;

/// The ring of each `+portal` mesh, in world units.
fn portal_rings(
    portals: &[(&[crate::ass::AssVertex], &Vec<crate::ass::AssTriangle>)],
    report: &mut SbspReport,
) -> Vec<Vec<RealPoint3d>> {
    let mut rings: Vec<Vec<RealPoint3d>> = Vec::new();
    for (verts, triangles) in portals {
        let Some(order) = portal_boundary(verts, triangles) else {
            // Too few corners to have a boundary at all is the size refusal
            // below, said the same way; anything else is a shape that has no
            // single ring.
            let mut corners: Vec<u32> = triangles.iter().flat_map(|t| t.v).collect();
            corners.sort_unstable();
            corners.dedup();
            report.not_written.push(if corners.len() < 3 {
                format!(
                    "a cluster portal with {} vertices, which is outside 3..={MAX_PORTAL_VERTICES}",
                    corners.len()
                )
            } else {
                format!(
                    "a cluster portal of {} triangles whose edges do not bound a single loop",
                    triangles.len()
                )
            });
            continue;
        };
        if order.len() < 3 || order.len() > MAX_PORTAL_VERTICES {
            report.not_written.push(format!(
                "a cluster portal with {} vertices, which is outside 3..={MAX_PORTAL_VERTICES}",
                order.len()
            ));
            continue;
        }
        let ring: Vec<RealPoint3d> = order
            .iter()
            .filter_map(|&i| verts.get(i as usize))
            .map(|v| RealPoint3d {
                x: v.position.x * ASS_TO_WORLD,
                y: v.position.y * ASS_TO_WORLD,
                z: v.position.z * ASS_TO_WORLD,
            })
            .collect();
        if ring.len() != order.len() {
            continue;
        }
        // A ring with no plane (every corner collinear, or edges too short
        // to measure) would force a made-up plane through the whole world.
        if ring_normal(&ring).is_none() {
            report.not_written.push(format!(
                "a cluster portal with {} vertices that are collinear or coincident, so it has no plane",
                ring.len()
            ));
            continue;
        }
        rings.push(ring);
    }
    rings
}

/// The corners of a portal mesh in the order its boundary runs.
///
/// The corners in the order the triangles first name them are the boundary
/// only for a fan from the first corner: a quad split on its other diagonal
/// comes out as a bow-tie. So the ring is walked along the boundary edges
/// (the edges one triangle alone uses), in the triangles' own winding, after
/// corners at the same position are welded so a mesh that does not share
/// its vertices still has inner edges. `None` when the boundary is not one
/// simple loop (holes, separate pieces, a corner met twice, or windings
/// that disagree), or a triangle names a vertex the mesh lacks.
fn portal_boundary(
    verts: &[crate::ass::AssVertex],
    triangles: &[crate::ass::AssTriangle],
) -> Option<Vec<u32>> {
    use std::collections::HashMap;
    let mut welded: HashMap<[u32; 3], u32> = HashMap::new();
    let mut weld = |i: u32| -> Option<u32> {
        let p = &verts.get(i as usize)?.position;
        Some(*welded.entry([p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]).or_insert(i))
    };
    let mut uses: HashMap<(u32, u32), usize> = HashMap::new();
    let mut edges: Vec<(u32, u32)> = Vec::new();
    for t in triangles {
        let c = [weld(t.v[0])?, weld(t.v[1])?, weld(t.v[2])?];
        if c[0] == c[1] || c[1] == c[2] || c[0] == c[2] {
            continue;
        }
        for k in 0..3 {
            let (a, b) = (c[k], c[(k + 1) % 3]);
            edges.push((a, b));
            *uses.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let boundary: Vec<(u32, u32)> =
        edges.into_iter().filter(|&(a, b)| uses[&(a.min(b), a.max(b))] == 1).collect();
    let mut next: HashMap<u32, u32> = HashMap::new();
    for &(a, b) in &boundary {
        if next.insert(a, b).is_some() {
            return None;
        }
    }
    let start = boundary.first()?.0;
    let mut ring = vec![start];
    let mut at = *next.get(&start)?;
    while at != start {
        if ring.len() >= boundary.len() {
            return None;
        }
        ring.push(at);
        at = *next.get(&at)?;
    }
    (ring.len() == boundary.len()).then_some(ring)
}

/// Write the rings into `cluster portals`.
fn write_portal_block(
    tag: &mut TagFile,
    rings: &[Vec<RealPoint3d>],
    report: &mut SbspReport,
) -> R<()> {
    let mut root = tag.root_mut();
    let (written, points) = with_block(&mut root, "cluster portals", |block| {
        let (mut written, mut points) = (0usize, 0usize);
        for ring in rings {
            let i = block.add_element();
            let mut el = block
                .element_mut(i)
                .ok_or_else(|| SbspError::MissingField("cluster portal element".into()))?;

            let inv = 1.0 / ring.len() as f32;
            let c = ring.iter().fold([0.0f32; 3], |a, p| {
                [a[0] + p.x * inv, a[1] + p.y * inv, a[2] + p.z * inv]
            });
            let radius = ring
                .iter()
                .map(|p| {
                    let (dx, dy, dz) = (p.x - c[0], p.y - c[1], p.z - c[2]);
                    (dx * dx + dy * dy + dz * dz).sqrt()
                })
                .fold(0.0f32, f32::max);

            try_set(&mut el, "back cluster", TagFieldData::ShortInteger(-1));
            try_set(&mut el, "front cluster", TagFieldData::ShortInteger(-1));
            try_set(&mut el, "plane index", TagFieldData::LongInteger(-1));
            try_set(
                &mut el,
                "centroid",
                TagFieldData::RealPoint3d(RealPoint3d { x: c[0], y: c[1], z: c[2] }),
            );
            try_set(&mut el, "bounding radius", TagFieldData::Real(radius));
            // No portal flags: a new element's are already clear.

            with_block(&mut el, "vertices", |vb| {
                for p in ring {
                    let vi = vb.add_element();
                    let mut ve = vb.element_mut(vi).ok_or_else(|| {
                        SbspError::MissingField("cluster portal vertex".into())
                    })?;
                    try_set(&mut ve, "point", TagFieldData::RealPoint3d(*p));
                    points += 1;
                }
                Ok(())
            })?;
            written += 1;
        }
        Ok((written, points))
    })?;

    report.portals_written = written;
    report.portal_vertices = points;
    Ok(())
}

/// An instance transform, ready to apply to a vertex.
struct Placement {
    rotation: [[f32; 3]; 3],
    translation: [f32; 3],
    scale: f32,
}

impl Placement {
    /// `None` when the orientation does not move anything, so the common
    /// case copies no vertices.
    fn of(o: &RealOrientation) -> Option<Self> {
        if !o.moves(1e-6) {
            return None;
        }
        let t = &o.translation;
        // Row-major, from the quaternion's columns.
        let c = o.rotation.to_basis_columns();
        Some(Self {
            rotation: [
                [c[0][0], c[1][0], c[2][0]],
                [c[0][1], c[1][1], c[2][1]],
                [c[0][2], c[1][2], c[2][2]],
            ],
            translation: [t.x, t.y, t.z],
            scale: o.scale,
        })
    }

    fn apply(&self, v: &crate::ass::AssVertex) -> crate::ass::AssVertex {
        let r = &self.rotation;
        let turn = |p: [f32; 3]| {
            [
                r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2],
                r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2],
                r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2],
            ]
        };
        let p = turn([
            v.position.x * self.scale,
            v.position.y * self.scale,
            v.position.z * self.scale,
        ]);
        // The normal turns but neither moves nor scales; a negative
        // scale is a mirror, and the sign belongs on it too.
        let sign = self.scale.signum();
        let nrm = turn([v.normal.i * sign, v.normal.j * sign, v.normal.k * sign]);
        let mut out = v.clone();
        out.position = RealPoint3d {
            x: p[0] + self.translation[0],
            y: p[1] + self.translation[1],
            z: p[2] + self.translation[2],
        };
        out.normal = RealVector3d { i: nrm[0], j: nrm[1], k: nrm[2] };
        out
    }

    /// The triangles of a copy placed by this. A negative scale is a point
    /// reflection: the turned corners keep their winding's normal while the
    /// surface's outside flips (and [`Self::apply`] flips the vertex
    /// normals), so the winding is reversed to match.
    fn place_triangles(&self, t: &[crate::ass::AssTriangle]) -> Vec<crate::ass::AssTriangle> {
        if self.scale < 0.0 {
            t.iter()
                .map(|tri| crate::ass::AssTriangle {
                    material: tri.material,
                    v: [tri.v[0], tri.v[2], tri.v[1]],
                })
                .collect()
        } else {
            t.to_vec()
        }
    }
}

/// Which ASS instances place each object.
fn instance_placements(ass: &AssFile) -> std::collections::BTreeMap<usize, Vec<usize>> {
    let mut out: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for (i, inst) in ass.instances.iter().enumerate() {
        if inst.object_index >= 0 {
            out.entry(inst.object_index as usize).or_default().push(i);
        }
    }
    out
}

/// Where each instance puts its geometry, in ASS units: tool's
/// geometry-to-world orientation.
///
/// An instance's `parent_id` is the *index* of its parent in the
/// instance list (tool range-checks it against the instance count and
/// indexes the list with it; the unique id plays no part), or -1 for a
/// root. Tool chains the object orientations down from the roots, each
/// one the parent's times the instance's own local orientation, and
/// then places the geometry at that times the pivot. The pivot moves
/// only the instance's own geometry: children chain from the object
/// orientation, not from the pivoted one.
///
/// A parent index out of range, or a loop, is taken as a root. Tool
/// refuses the first when it reads the file and never reaches an
/// instance in the second.
fn instance_world_orientations(ass: &AssFile) -> Vec<RealOrientation> {
    let local = |inst: &crate::ass::AssInstance| RealOrientation {
        rotation: inst.local_rotation,
        translation: inst.local_translation,
        scale: inst.local_scale,
    };
    let count = ass.instances.len();
    let mut object: Vec<Option<RealOrientation>> = vec![None; count];
    for start in 0..count {
        if object[start].is_some() {
            continue;
        }
        // Walk up to the first resolved ancestor (or a root), then come
        // back down composing.
        let mut chain: Vec<usize> = vec![start];
        loop {
            let at = chain[chain.len() - 1];
            let parent = ass.instances[at].parent_id;
            if parent < 0 || parent as usize >= count || chain.contains(&(parent as usize)) {
                break;
            }
            if object[parent as usize].is_some() {
                chain.push(parent as usize);
                break;
            }
            chain.push(parent as usize);
        }
        let mut above: Option<RealOrientation> = None;
        for &i in chain.iter().rev() {
            if let Some(done) = object[i] {
                above = Some(done);
                continue;
            }
            let own = local(&ass.instances[i]);
            let placed = match above {
                Some(parent) => parent.multiply(own),
                None => own,
            };
            object[i] = Some(placed);
            above = Some(placed);
        }
    }
    ass.instances
        .iter()
        .zip(object)
        .map(|(inst, o)| {
            let pivot = RealOrientation {
                rotation: inst.pivot_rotation,
                translation: inst.pivot_translation,
                scale: inst.pivot_scale,
            };
            o.unwrap_or(RealOrientation::IDENTITY).multiply(pivot)
        })
        .collect()
}



/// Each of `objects` where its instances put it: one copy per placement,
/// with the placement baked into the vertices. An object no instance
/// places is kept as authored, and a placement that moves nothing keeps
/// the authored vertices without copying them.
fn placed_copies<'a>(
    ass: &'a AssFile,
    objects: &[usize],
    placements: &std::collections::BTreeMap<usize, Vec<usize>>,
    world: &[RealOrientation],
) -> Vec<(std::borrow::Cow<'a, [crate::ass::AssVertex]>, &'a Vec<crate::ass::AssTriangle>)> {
    use std::borrow::Cow;
    let mut out = Vec::new();
    for &object in objects {
        let Some(crate::ass::AssObjectPayload::Mesh { vertices, triangles }) =
            ass.objects.get(object).map(|o| &o.payload)
        else {
            continue;
        };
        match placements.get(&object) {
            None => out.push((Cow::Borrowed(vertices.as_slice()), triangles)),
            Some(list) => {
                for &i in list {
                    let copy = match world.get(i).and_then(Placement::of) {
                        Some(place) => Cow::Owned(vertices.iter().map(|v| place.apply(v)).collect()),
                        None => Cow::Borrowed(vertices.as_slice()),
                    };
                    out.push((copy, triangles));
                }
            }
        }
    }
    out
}

/// One render mesh's share of the scene: its object, the instance whose
/// placement is baked into it (`None` for an object no instance places,
/// and for instanced geometry), and whether it is instanced geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Piece {
    object: usize,
    placement: Option<usize>,
    instanced: bool,
}

/// Does an instance's name make it instanced geometry?
///
/// H3 MCC tool.exe's structure importer sorts each mesh instance by the
/// first character of its name (`sub_140189700`): `%` makes it instanced
/// geometry (`sub_140187E30`, then `sub_1401882C0`), and a mesh instance
/// with no prefix is structure (`sub_1400F4F00`). How many times an object
/// is placed, or whether its placement moves it, plays no part. The tag
/// keeps the name without the `%`: docks' source `%?BELT_Shell_02` is
/// `?belt_shell_02` in its instanced geometry instances.
fn names_instanced_geometry(instance: &crate::ass::AssInstance) -> bool {
    instance.name.starts_with('%')
}

/// The render meshes the scene makes, and each instanced object's
/// placements.
///
/// With instancing on, tool's rule ([`names_instanced_geometry`]): an
/// object placed by a `%` instance is one instanced geometry definition,
/// placed by those instances, and every other instance of it is structure
/// with its placement baked in, one piece per instance, as tool adds each
/// structure instance's geometry. An object no instance places is taken
/// as authored, as structure. With instancing off every object is one
/// structure piece at its first placement.
///
/// Docks' source places 396 objects by 515 `%` instances and has 213
/// render mesh instances without one; the old placement-count rule made
/// 454 clusters of it, over the 256 a structure holds.
fn structure_pieces(
    ass: &AssFile,
    objects: &[usize],
    placements: &std::collections::BTreeMap<usize, Vec<usize>>,
    instanced_geometry: bool,
) -> (Vec<Piece>, std::collections::BTreeMap<usize, Vec<usize>>) {
    let mut pieces = Vec::new();
    let mut instanced: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for &object in objects {
        let list: &[usize] = placements.get(&object).map(Vec::as_slice).unwrap_or(&[]);
        if !instanced_geometry {
            pieces.push(Piece { object, placement: list.first().copied(), instanced: false });
            continue;
        }
        if list.is_empty() {
            pieces.push(Piece { object, placement: None, instanced: false });
            continue;
        }
        let named: Vec<usize> = list
            .iter()
            .copied()
            .filter(|&i| ass.instances.get(i).is_some_and(names_instanced_geometry))
            .collect();
        if !named.is_empty() {
            pieces.push(Piece { object, placement: None, instanced: true });
        }
        for &i in list.iter().filter(|i| !named.contains(i)) {
            pieces.push(Piece { object, placement: Some(i), instanced: false });
        }
        if !named.is_empty() {
            instanced.insert(object, named);
        }
    }
    (pieces, instanced)
}

/// Write instanced geometry definitions and their placements.
///
/// A definition names its geometry by an index into the mesh list, which
/// each `MeshRef` carries — the meshes keep their authored order, so a
/// definition's index is simply where its object already sits. The
/// placement carries the transform as three basis vectors and a
/// position, which is what the exporter reads back.
///
/// A definition's own collision BSP is not built here. That is the same
/// work the structure collision does, once per definition, and it is
/// worth doing; leaving it empty keeps the render geometry and the
/// placements, which were dropped whole before.
fn write_instanced_geometry(
    tag: &mut TagFile,
    world: &[RealOrientation],
    definitions: &[MeshRef<'_>],
    placements: &std::collections::BTreeMap<usize, Vec<usize>>,
    report: &mut SbspReport,
) -> R<()> {
    if definitions.is_empty() {
        return Ok(());
    }
    // Both limits are the game's: Reach and later carry more of each. The
    // definitions' block sits inside a resource that may not have an element
    // yet, so its limit is read where the block is reached.
    let placement_limit = block_limit(tag, "instanced geometry instances").unwrap_or(usize::MAX);
    let mut over_definition_limit = None;

    let mut root = tag.root_mut();
    with_raw_items(&mut root, |item| {
        with_block(item, "instanced geometries definitions", |defs| {
            let limit = defs.definition().max_count() as usize;
            if definitions.len() > limit {
                over_definition_limit = Some(limit);
                return Ok(());
            }
            for (k, definition) in definitions.iter().enumerate() {
                let verts = definition.verts;
                let di = defs.add_element();
                let mut el = defs
                    .element_mut(di)
                    .ok_or_else(|| SbspError::MissingField("definition element".into()))?;
                let (c, radius) = bounding_sphere(verts);
                try_set(&mut el, "bounding sphere center", TagFieldData::RealPoint3d(c));
                try_set(&mut el, "bounding sphere radius", TagFieldData::Real(radius));
                let mi = definition.mesh;
                try_set(&mut el, "mesh index", TagFieldData::ShortInteger(mi as i16));
                // Definition `k`'s own `compression info` element, which
                // `write_render_geometry` wrote at index `k`: tool asserts
                // `compression_index == poop_definition_index`.
                try_set(&mut el, "compression index", TagFieldData::ShortInteger(k as i16));
            }
            Ok(())
        })
    })?;
    if let Some(limit) = over_definition_limit {
        report.not_written.push(format!(
            "instanced geometry: {} definitions, over the {limit} allowed",
            definitions.len()
        ));
        return Ok(());
    }
    report.instance_definitions = definitions.len();

    let mut root = tag.root_mut();
    let written = with_block(&mut root, "instanced geometry instances", |block| {
        let mut written = 0usize;
        for (k, definition) in definitions.iter().enumerate() {
            let object = &definition.object;
            let Some(list) = placements.get(object) else { continue };
            for &pi in list {
                if written >= placement_limit {
                    break;
                }
                // Where tool puts it: the parent chain and the pivot,
                // not the instance's own local orientation alone.
                let Some(place) = world.get(pi) else { continue };
                let i = block.add_element();
                let mut el = block
                    .element_mut(i)
                    .ok_or_else(|| SbspError::MissingField("instance element".into()))?;
                let (f, l, u) = basis_of(&place.rotation);
                try_set(&mut el, "scale", TagFieldData::Real(place.scale));
                try_set(&mut el, "forward", TagFieldData::RealVector3d(f));
                try_set(&mut el, "left", TagFieldData::RealVector3d(l));
                try_set(&mut el, "up", TagFieldData::RealVector3d(u));
                try_set(
                    &mut el,
                    "position",
                    TagFieldData::RealPoint3d(RealPoint3d {
                        x: place.translation.x * ASS_TO_WORLD,
                        y: place.translation.y * ASS_TO_WORLD,
                        z: place.translation.z * ASS_TO_WORLD,
                    }),
                );
                try_set(&mut el, "instance definition", TagFieldData::ShortBlockIndex(k as i16));
                written += 1;
            }
        }
        Ok(written)
    })?;
    let placed: usize = definitions
        .iter()
        .filter_map(|m| placements.get(&m.object))
        .map(Vec::len)
        .sum();
    if written < placed {
        report.not_written.push(format!(
            "instanced geometry: {placed} placements, over the {placement_limit} allowed; \
             the first {written} were written"
        ));
    }
    report.instance_placements = written;
    Ok(())
}

/// A mesh's bounding sphere, in world units.
fn bounding_sphere(verts: &[crate::ass::AssVertex]) -> (RealPoint3d, f32) {
    let inv = 1.0 / verts.len().max(1) as f32;
    let c = verts.iter().fold([0.0f32; 3], |a, v| {
        [
            a[0] + v.position.x * ASS_TO_WORLD * inv,
            a[1] + v.position.y * ASS_TO_WORLD * inv,
            a[2] + v.position.z * ASS_TO_WORLD * inv,
        ]
    });
    let r = verts
        .iter()
        .map(|v| {
            let dx = v.position.x * ASS_TO_WORLD - c[0];
            let dy = v.position.y * ASS_TO_WORLD - c[1];
            let dz = v.position.z * ASS_TO_WORLD - c[2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        })
        .fold(0.0f32, f32::max);
    (RealPoint3d { x: c[0], y: c[1], z: c[2] }, r)
}

/// A rotation as the three basis vectors the tag stores.
fn basis_of(q: &crate::math::RealQuaternion) -> (RealVector3d, RealVector3d, RealVector3d) {
    let column = |c: [f32; 3]| RealVector3d { i: c[0], j: c[1], k: c[2] };
    let [c0, c1, c2] = q.to_basis_columns();
    (column(c0), column(c1), column(c2))
}

/// The most clusters a structure may hold, per the schema. A leaf names
/// its cluster in a single `char_integer`, so the index also has to stay
/// inside a byte.
///
/// The game reads that byte unsigned, so clusters 128 and up are written
/// as the negative `char_integer` with the same bits, as tool writes
/// them: ODST's `l200_040` has 144 clusters and its leaves store
/// clusters 128-143 as -128 to -113.
const MAX_CLUSTERS: usize = 255;

/// A leaf's cluster index as the `char_integer` that stores it: the game
/// reads the byte unsigned, so 128 and up go in as their negative
/// two's-complement bit pattern.
fn leaf_cluster_byte(cluster: i16) -> i8 {
    cluster as u8 as i8
}

/// Assign every leaf of the sealed world to a cluster, and link the
/// portals to the clusters they divide.
///
/// The `leaves` block runs parallel to the collision BSP's leaves — one
/// entry each, measured on shipped levels, where guardian has 11,305 of
/// both and isolation 19,594 — and every entry names a real cluster:
/// across five levels and 114,162 leaves, tool never writes a negative
/// one.
///
/// Which cluster is a question about a point in space. Tool's clusters are
/// the regions its portals cut space into, and this follows that: the
/// leaves are flooded into regions across their adjacency, not crossing a
/// portal (`leaf_regions`), each region takes the cluster its seeds vote
/// for, and only a region no seed reached falls back to the nearest
/// cluster geometry.
///
/// What is written is at least self-consistent: a portal's two clusters
/// come from the same assignment the leaves got, and a cluster's portal
/// list is exactly the portals naming it.
fn write_partition(
    tag: &mut TagFile,
    bsp: &crate::collision_import::CollisionBsp,
    clusters: &[MeshRef<'_>],
    portals: &[Vec<RealPoint3d>],
    world: [[f32; 2]; 3],
    report: &mut SbspReport,
) -> R<()> {
    if clusters.is_empty() || bsp.leaf_count() == 0 {
        return Ok(());
    }
    if clusters.len() > MAX_CLUSTERS {
        report.not_written.push(format!(
            "the leaf partition: {} clusters, over the {MAX_CLUSTERS} a leaf can name",
            clusters.len()
        ));
        return Ok(());
    }

    let points: Vec<Vec<[f32; 3]>> = clusters
        .iter()
        .map(|m| {
            m.verts
                .iter()
                .map(|v| {
                    [
                        v.position.x * ASS_TO_WORLD,
                        v.position.y * ASS_TO_WORLD,
                        v.position.z * ASS_TO_WORLD,
                    ]
                })
                .collect()
        })
        .collect();

    // A uniform grid over that geometry. Without one this is every leaf
    // against every vertex, which on a real level is billions of
    // distance tests.
    let grid = Grid::build(&points, world);
    // A leaf the descent never reached keeps cluster 0 rather than a
    // negative: tool writes no negative leaf, and an index the runtime
    // cannot follow is worse than a merely wrong one.
    let cells = bsp.leaf_cells(world);

    // Regions, then a cluster for each region.
    let rings: Vec<(Vec<[f32; 3]>, [f32; 3])> = portals
        .iter()
        .filter(|r| r.len() >= 3)
        .filter_map(|r| Some((r.iter().map(|p| [p.x, p.y, p.z]).collect(), ring_normal(r)?)))
        .collect();
    let solidity = Solidity::build(bsp.rings(), world);
    let solid: Vec<bool> = cells
        .iter()
        .map(|c| {
            c.map(|b| {
                solidity.is_solid([
                    0.5 * (b[0][0] + b[0][1]),
                    0.5 * (b[1][0] + b[1][1]),
                    0.5 * (b[2][0] + b[2][1]),
                ])
            })
            .unwrap_or(false)
        })
        .collect();
    report.solid_leaves = solid.iter().filter(|s| **s).count();
    let centres: Vec<Option<[f32; 3]>> = cells
        .iter()
        .map(|c| {
            c.map(|b| {
                [
                    0.5 * (b[0][0] + b[0][1]),
                    0.5 * (b[1][0] + b[1][1]),
                    0.5 * (b[2][0] + b[2][1]),
                ]
            })
        })
        .collect();
    let (region, fragments, joins) = leaf_regions(bsp, world, &rings, &solid, &centres);
    report.adjacency_fragments = fragments;
    report.adjacency_joins = joins;

    // A region belongs to whichever cluster seeded most of its cells. A
    // seed steps off a cluster triangle along its normal, because a
    // vertex sits on the surface itself and descends to whichever side
    // rounding picks.
    let mut votes: std::collections::HashMap<(u32, i16), usize> = Default::default();
    for (ci, cluster) in clusters.iter().enumerate() {
        let (verts, tris) = (cluster.verts, cluster.tris);
        for t in tris.iter() {
            let p: Vec<[f32; 3]> = t
                .v
                .iter()
                .filter_map(|&i| verts.get(i as usize))
                .map(|v| {
                    [
                        v.position.x * ASS_TO_WORLD,
                        v.position.y * ASS_TO_WORLD,
                        v.position.z * ASS_TO_WORLD,
                    ]
                })
                .collect();
            if p.len() != 3 {
                continue;
            }
            let e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
            let e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
            let nv = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let l = (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]).sqrt();
            if l <= 1e-12 {
                continue;
            }
            let c = [
                (p[0][0] + p[1][0] + p[2][0]) / 3.0,
                (p[0][1] + p[1][1] + p[2][1]) / 3.0,
                (p[0][2] + p[1][2] + p[2][2]) / 3.0,
            ];
            for dir in [1.0f32, -1.0] {
                let q = [
                    c[0] + nv[0] / l * dir * 0.02,
                    c[1] + nv[1] / l * dir * 0.02,
                    c[2] + nv[2] / l * dir * 0.02,
                ];
                if let Some(&r) = region.get(bsp.leaf_at(q)) {
                    *votes.entry((r, ci as i16)).or_default() += 1;
                }
            }
        }
    }
    // In key order, so a tie goes to the lowest-numbered cluster. Walking
    // the hash map instead handed a tied region to whichever cluster it
    // happened to reach first, which changed from run to run.
    let mut votes: Vec<_> = votes.into_iter().collect();
    votes.sort_unstable_by_key(|&(key, _)| key);
    let mut owner: std::collections::HashMap<u32, (i16, usize)> = Default::default();
    for ((r, ci), count) in &votes {
        let e = owner.entry(*r).or_insert((*ci, 0));
        if *count > e.1 {
            *e = (*ci, *count);
        }
    }

    // A region nothing seeded — sealed in a wall, or outside the level —
    // takes the cluster nearest one of its cells. Tool writes no
    // negative leaf, so every cell names something.
    let mut assigned = vec![0i16; cells.len()];
    let mut unseeded = 0usize;
    for (i, cell) in cells.iter().enumerate() {
        let r = region.get(i).copied().unwrap_or(0);
        assigned[i] = match owner.get(&r) {
            Some((ci, _)) => *ci,
            None => {
                unseeded += 1;
                cell.map(|b| {
                    grid.nearest(
                        &points,
                        [
                            0.5 * (b[0][0] + b[0][1]),
                            0.5 * (b[1][0] + b[1][1]),
                            0.5 * (b[2][0] + b[2][1]),
                        ],
                    )
                })
                .unwrap_or(0)
            }
        };
    }
    report.leaves_unseeded = unseeded;
    {
        let mut sizes: std::collections::HashMap<u32, usize> = Default::default();
        for r in &region {
            *sizes.entry(*r).or_default() += 1;
        }
        report.regions_found = sizes.len();
        report.largest_region = sizes.values().copied().max().unwrap_or(0);
    }

    let mut root = tag.root_mut();
    with_block(&mut root, "leaves", |block| {
        for c in &assigned {
            let i = block.add_element();
            let mut el = block
                .element_mut(i)
                .ok_or_else(|| SbspError::MissingField("leaf element".into()))?;
            // The same bits as the unsigned index the game reads.
            try_set(&mut el, "cluster", TagFieldData::CharInteger(leaf_cluster_byte(*c)));
        }
        Ok(())
    })?;
    report.leaves_written = assigned.len();

    // A portal divides two clusters: step off its face either way and
    // see which leaf, and so which cluster, each side lands in.
    let mut sides: Vec<(i16, i16)> = Vec::with_capacity(portals.len());
    for ring in portals {
        let inv = 1.0 / ring.len().max(1) as f32;
        let c = ring
            .iter()
            .fold([0.0f32; 3], |a, p| [a[0] + p.x * inv, a[1] + p.y * inv, a[2] + p.z * inv]);
        // `portal_rings` keeps only rings with a plane.
        let Some(n) = ring_normal(ring) else {
            sides.push((-1, -1));
            continue;
        };
        let side = |dir: f32| -> i16 {
            let q = [
                c[0] + n[0] * dir * 0.05,
                c[1] + n[1] * dir * 0.05,
                c[2] + n[2] * dir * 0.05,
            ];
            assigned.get(bsp.leaf_at(q)).copied().unwrap_or(-1)
        };
        let leaf_of = |dir: f32| -> usize {
            bsp.leaf_at([
                c[0] + n[0] * dir * 0.05,
                c[1] + n[1] * dir * 0.05,
                c[2] + n[2] * dir * 0.05,
            ])
        };
        let (b, f) = (side(-1.0), side(1.0));
        // A portal that finds the same cluster on both sides is
        // dividing nothing the partition knows about — worth
        // counting, because a level full of them has a partition
        // that is not tracking its own portals.
        if b == f {
            report.portals_dividing_nothing += 1;
            let (la, lb) = (leaf_of(-1.0), leaf_of(1.0));
            let (ra, rb) = (
                region.get(la).copied().unwrap_or(u32::MAX),
                region.get(lb).copied().unwrap_or(u32::MAX),
            );
            if la == lb {
                report.portal_same_leaf += 1;
            } else if ra == rb {
                report.portal_same_region += 1;
            } else {
                report.portal_same_cluster_diff_region += 1;
            }
            if report.portal_notes.len() < 4 {
                let lb = bsp.leaf_at([
                    c[0] - n[0] * 0.05,
                    c[1] - n[1] * 0.05,
                    c[2] - n[2] * 0.05,
                ]);
                let lf = bsp.leaf_at([
                    c[0] + n[0] * 0.05,
                    c[1] + n[1] * 0.05,
                    c[2] + n[2] * 0.05,
                ]);
                report.portal_notes.push(format!(
                    "portal at ({:.1},{:.1},{:.1}) n=({:.2},{:.2},{:.2}): leaves {lb} and {lf}, both cluster {b}",
                    c[0], c[1], c[2], n[0], n[1], n[2]
                ));
            }
        }
        sides.push((b, f));
    }

    let mut root = tag.root_mut();
    with_block(&mut root, "cluster portals", |block| {
        for (i, (back, front)) in sides.iter().enumerate() {
            let Some(mut el) = block.element_mut(i) else { continue };
            try_set(&mut el, "back cluster", TagFieldData::ShortInteger(*back));
            try_set(&mut el, "front cluster", TagFieldData::ShortInteger(*front));
        }
        Ok(())
    })?;

    let mut root = tag.root_mut();
    with_block(&mut root, "clusters", |block| {
        for ci in 0..clusters.len() {
            let Some(mut el) = block.element_mut(ci) else { continue };
            let mine: Vec<usize> = sides
                .iter()
                .enumerate()
                .filter(|(_, (b, f))| *b as usize == ci || *f as usize == ci)
                .map(|(i, _)| i)
                .collect();
            let mut over = None;
            with_block(&mut el, "portals", |pb| {
                // `add_element` does not hold to the schema's limit (512 in
                // every game), and a cluster may border more portals than
                // that; the ones past it are left out and reported.
                let limit = pb.definition().max_count() as usize;
                if mine.len() > limit {
                    over = Some(limit);
                }
                for pi in mine.iter().take(limit) {
                    let k = pb.add_element();
                    let mut pe = pb
                        .element_mut(k)
                        .ok_or_else(|| SbspError::MissingField("cluster portal index".into()))?;
                    try_set(&mut pe, "portal index", TagFieldData::ShortInteger(*pi as i16));
                }
                Ok(())
            })?;
            if let Some(limit) = over {
                report.not_written.push(format!(
                    "cluster {ci}: {} portal references, over the {limit} allowed; the first {limit} were written",
                    mine.len()
                ));
            }
            report.cluster_portal_links += mine.len().min(over.unwrap_or(usize::MAX));
        }
        Ok(())
    })?;
    Ok(())
}

/// Which cells sit inside solid, worked out by counting crossings.
///
/// A region has to stop at a wall, and the fragments the adjacency finds
/// do not say so on their own: a wall is a volume, the tree splits its
/// inside with planes no surface lies on, and a fragment there is
/// "uncovered" and joins the two cells straight through the wall. That
/// leak put 46,355 of 53,079 leaves in one region.
///
/// So each cell is asked whether it is inside the sealed world instead.
/// Fire a ray along +X and count the surfaces it crosses: an odd count
/// means the point started inside solid. Cells inside solid are left out
/// of every region, and two rooms with a wall between them then have no
/// path at all, because every path would have to pass through one.
///
/// Surfaces are bucketed by the Y and Z they span so a query only tests
/// the few that could possibly be in the way.
struct Solidity {
    origin: [f32; 2],
    cell: f32,
    dims: [usize; 2],
    buckets: Vec<Vec<u32>>,
    polys: Vec<Vec<[f32; 3]>>,
}

impl Solidity {
    fn build(polys: Vec<Vec<[f32; 3]>>, world: [[f32; 2]; 3]) -> Self {
        let span = (world[1][1] - world[1][0]).max(world[2][1] - world[2][0]).max(1e-3);
        let n = 96usize;
        let cell = span / n as f32;
        let dims = [n + 1, n + 1];
        let origin = [world[1][0], world[2][0]];
        let mut buckets = vec![Vec::new(); dims[0] * dims[1]];
        for (i, poly) in polys.iter().enumerate() {
            if poly.len() < 3 {
                continue;
            }
            let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
            for p in poly {
                for (k, c) in [p[1], p[2]].into_iter().enumerate() {
                    lo[k] = lo[k].min(c);
                    hi[k] = hi[k].max(c);
                }
            }
            let idx = |c: f32, k: usize| {
                (((c - origin[k]) / cell).floor().max(0.0) as usize).min(dims[k] - 1)
            };
            for y in idx(lo[0], 0)..=idx(hi[0], 0) {
                for z in idx(lo[1], 1)..=idx(hi[1], 1) {
                    buckets[z * dims[0] + y].push(i as u32);
                }
            }
        }
        Self { origin, cell, dims, buckets, polys }
    }

    fn is_solid(&self, p: [f32; 3]) -> bool {
        let idx = |c: f32, k: usize| {
            (((c - self.origin[k]) / self.cell).floor().max(0.0) as usize).min(self.dims[k] - 1)
        };
        let b = &self.buckets[idx(p[2], 1) * self.dims[0] + idx(p[1], 0)];
        let mut crossings = 0usize;
        for &si in b {
            let poly = &self.polys[si as usize];
            if poly.len() < 3 {
                continue;
            }
            // The plane, from the first corner that gives a normal.
            let mut n = [0.0f32; 3];
            for k in 1..poly.len() - 1 {
                let a = [
                    poly[k][0] - poly[0][0],
                    poly[k][1] - poly[0][1],
                    poly[k][2] - poly[0][2],
                ];
                let c = [
                    poly[k + 1][0] - poly[0][0],
                    poly[k + 1][1] - poly[0][1],
                    poly[k + 1][2] - poly[0][2],
                ];
                let m = [
                    a[1] * c[2] - a[2] * c[1],
                    a[2] * c[0] - a[0] * c[2],
                    a[0] * c[1] - a[1] * c[0],
                ];
                if m[0] * m[0] + m[1] * m[1] + m[2] * m[2] > 1e-20 {
                    n = m;
                    break;
                }
            }
            if n[0].abs() <= 1e-12 {
                continue; // parallel to the ray, cannot be crossed
            }
            let d = n[0] * poly[0][0] + n[1] * poly[0][1] + n[2] * poly[0][2];
            let t = (d - n[1] * p[1] - n[2] * p[2]) / n[0] - p[0];
            if t <= 1e-4 {
                continue;
            }
            // Inside the outline, in the Y/Z plane the ray travels through.
            let hit = [p[1], p[2]];
            let mut inside = false;
            let mut j = poly.len() - 1;
            for i in 0..poly.len() {
                let (c, e) = ([poly[i][1], poly[i][2]], [poly[j][1], poly[j][2]]);
                if (c[1] > hit[1]) != (e[1] > hit[1]) {
                    let x = c[0] + (hit[1] - c[1]) / (e[1] - c[1]) * (e[0] - c[0]);
                    if hit[0] < x {
                        inside = !inside;
                    }
                }
                j = i;
            }
            if inside {
                crossings += 1;
            }
        }
        crossings % 2 == 1
    }
}

/// Group the leaves into regions: the cells you can move between
/// without passing through a surface or a portal.
///
/// That is what a cluster is, and it is why a portal always divides two
/// of them. Filing leaves by whichever cluster geometry is nearest does
/// not: 357 portals came back with the same cluster on both sides, where
/// tool has none at all across 252.
///
/// The adjacency comes from [`CollisionBsp::leaf_adjacency`], which
/// clips a polygon on each node's plane down both subtrees, so every
/// fragment lies between exactly two cells. A fragment is passable where
/// it is neither covered by a surface nor covered by a portal — open
/// space, in other words — and cells joined by a passable fragment are
/// the same region.
fn leaf_regions(
    bsp: &crate::collision_import::CollisionBsp,
    world: [[f32; 2]; 3],
    portals: &[(Vec<[f32; 3]>, [f32; 3])],
    solid: &[bool],
    centres: &[Option<[f32; 3]>],
) -> (Vec<u32>, usize, usize) {
    let n_leaves = bsp.leaf_count();
    let mut parent: Vec<u32> = (0..n_leaves as u32).collect();
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            parent[x as usize] = parent[parent[x as usize] as usize];
            x = parent[x as usize];
        }
        x
    }

    // Each ring's box, so the per-fragment portal test only walks the rings
    // a segment could reach: a level has up to 1,024 portals against tens of
    // thousands of fragments.
    let ring_boxes: Vec<([f32; 3], [f32; 3])> = portals.iter().map(|(ring, _)| ring_box(ring)).collect();
    let adj = bsp.leaf_adjacency(world);
    let total = adj.len();
    let mut joined = 0usize;
    for crate::collision_import::LeafContact { back: a, front: b, fragment: frag, plane } in &adj {
        if *a as usize >= n_leaves || *b as usize >= n_leaves {
            continue;
        }
        // Neither cell may be inside a wall: a region stops at solid.
        if solid.get(*a as usize).copied().unwrap_or(false)
            || solid.get(*b as usize).copied().unwrap_or(false)
        {
            continue;
        }
        // Samples across the fragment: its centre, and a point part way
        // from the centre to each corner. A doorway is a fragment part
        // covered by wall and part open, and it only takes one open
        // sample for the two cells to be connected.
        let inv = 1.0 / frag.len() as f64;
        let c = frag.iter().fold([0.0f64; 3], |acc, p| {
            [acc[0] + p[0] * inv, acc[1] + p[1] * inv, acc[2] + p[2] * inv]
        });
        // A portal blocks the *path* between the two cells, not just
        // the plane the fragment sits on. A doorway is an opening with
        // volume: the portal spans it, but the cells either side also
        // meet on fragments beside that plane, and testing only the
        // fragment let the flood walk round the portal through its own
        // doorway. That left one region holding 23,402 of 53,079 cells.
        if let (Some(ca), Some(cb)) =
            (centres.get(*a as usize).copied().flatten(), centres.get(*b as usize).copied().flatten())
            && portals.iter().zip(&ring_boxes).any(|((ring, pn), bounds)| {
                segment_meets_box(ca, cb, bounds) && segment_crosses_ring(ca, cb, ring, *pn)
            }) {
                continue;
            }
        let mut probes = std::iter::once(c).chain(frag.iter().map(|q| {
            [
                c[0] + (q[0] - c[0]) * 0.6,
                c[1] + (q[1] - c[1]) * 0.6,
                c[2] + (q[2] - c[2]) * 0.6,
            ]
        }));
        let open = probes.any(|p| !bsp.covered_by_surface(*plane, p));
        if !open {
            continue;
        }
        let (ra, rb) = (find(&mut parent, *a), find(&mut parent, *b));
        if ra != rb {
            parent[rb as usize] = ra;
            joined += 1;
        }
    }

    let regions: Vec<u32> = (0..n_leaves as u32).map(|i| find(&mut parent, i)).collect();
    (regions, total, joined)
}

/// How far a ring's box reaches past its corners: [`point_in_ring`] takes a
/// crossing up to 0.05 off the ring's plane, and a ring that is not quite
/// flat puts its plane a little outside its corners.
const RING_BOX_MARGIN: f32 = 0.1;

/// A ring's corners' box, grown by [`RING_BOX_MARGIN`].
fn ring_box(ring: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for p in ring {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a] - RING_BOX_MARGIN);
            hi[a] = hi[a].max(p[a] + RING_BOX_MARGIN);
        }
    }
    (lo, hi)
}

/// Can the segment `a`..`b` reach the box at all? Its own box has to
/// overlap the box on every axis, which every crossing of the ring inside
/// that box needs.
fn segment_meets_box(a: [f32; 3], b: [f32; 3], (lo, hi): &([f32; 3], [f32; 3])) -> bool {
    (0..3).all(|k| a[k].min(b[k]) <= hi[k] && a[k].max(b[k]) >= lo[k])
}

/// Does the segment `a`..`b` pass through this ring?
fn segment_crosses_ring(a: [f32; 3], b: [f32; 3], ring: &[[f32; 3]], n: [f32; 3]) -> bool {
    if ring.len() < 3 {
        return false;
    }
    let d = n[0] * ring[0][0] + n[1] * ring[0][1] + n[2] * ring[0][2];
    let da = n[0] * a[0] + n[1] * a[1] + n[2] * a[2] - d;
    let db = n[0] * b[0] + n[1] * b[1] + n[2] * b[2] - d;
    if (da > 0.0) == (db > 0.0) {
        return false;
    }
    let t = da / (da - db);
    let p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
    point_in_ring(p, ring, n)
}

/// Is this point inside a ring lying in its own plane?
fn point_in_ring(p: [f32; 3], ring: &[[f32; 3]], n: [f32; 3]) -> bool {
    if ring.len() < 3 {
        return false;
    }
    // The point has to be on the ring's plane before being inside it.
    let d = n[0] * ring[0][0] + n[1] * ring[0][1] + n[2] * ring[0][2];
    if (n[0] * p[0] + n[1] * p[1] + n[2] * p[2] - d).abs() > 0.05 {
        return false;
    }
    let axis = (0..3).max_by(|&a, &b| n[a].abs().total_cmp(&n[b].abs())).unwrap_or(0);
    let (u, v) = match axis {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let pt2 = [p[u], p[v]];
    let mut inside = false;
    let mut j = ring.len() - 1;
    for i in 0..ring.len() {
        let (c, e) = ([ring[i][u], ring[i][v]], [ring[j][u], ring[j][v]]);
        if (c[1] > pt2[1]) != (e[1] > pt2[1]) {
            let x = c[0] + (pt2[1] - c[1]) / (e[1] - c[1]) * (e[0] - c[0]);
            if pt2[0] < x {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// A polygon's unit normal, from the first corner that gives one; `None`
/// when no corner does (a collinear or collapsed ring).
fn ring_normal(ring: &[RealPoint3d]) -> Option<[f32; 3]> {
    for k in 1..ring.len().saturating_sub(1) {
        let a = [ring[k].x - ring[0].x, ring[k].y - ring[0].y, ring[k].z - ring[0].z];
        let b = [
            ring[k + 1].x - ring[0].x,
            ring[k + 1].y - ring[0].y,
            ring[k + 1].z - ring[0].z,
        ];
        let n = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if l > 1e-12 {
            return Some([n[0] / l, n[1] / l, n[2] / l]);
        }
    }
    None
}

/// A uniform grid over the cluster geometry, for nearest-cluster queries.
struct Grid {
    origin: [f32; 3],
    cell: f32,
    dims: [usize; 3],
    cells: Vec<Vec<i16>>,
}

impl Grid {
    fn build(points: &[Vec<[f32; 3]>], world: [[f32; 2]; 3]) -> Self {
        let span = (0..3).fold(0.0f32, |m, k| m.max(world[k][1] - world[k][0])).max(1e-3);
        let n = 64usize;
        let cell = span / n as f32;
        let dims = [n + 1, n + 1, n + 1];
        let mut cells = vec![Vec::new(); dims[0] * dims[1] * dims[2]];
        let origin = [world[0][0], world[1][0], world[2][0]];
        for (ci, pts) in points.iter().enumerate() {
            for p in pts {
                let slot = &mut cells[Self::cell_of(origin, cell, dims, *p)];
                if !slot.contains(&(ci as i16)) {
                    slot.push(ci as i16);
                }
            }
        }
        Self { origin, cell, dims, cells }
    }

    fn cell_of(origin: [f32; 3], cell: f32, dims: [usize; 3], p: [f32; 3]) -> usize {
        let c =
            |k: usize| (((p[k] - origin[k]) / cell).floor().max(0.0) as usize).min(dims[k] - 1);
        (c(2) * dims[1] + c(1)) * dims[0] + c(0)
    }

    /// The nearest cluster, searching outward one shell of cells at a
    /// time so a distant cluster is never measured against.
    fn nearest(&self, points: &[Vec<[f32; 3]>], p: [f32; 3]) -> i16 {
        let base = [
            (((p[0] - self.origin[0]) / self.cell).floor().max(0.0) as usize)
                .min(self.dims[0] - 1),
            (((p[1] - self.origin[1]) / self.cell).floor().max(0.0) as usize)
                .min(self.dims[1] - 1),
            (((p[2] - self.origin[2]) / self.cell).floor().max(0.0) as usize)
                .min(self.dims[2] - 1),
        ];
        let mut seen: Vec<i16> = Vec::new();
        let mut measured = 0usize;
        let mut best = (f32::MAX, 0i16);
        for r in 0..self.dims[0] {
            let rr = r as isize;
            for dz in -rr..=rr {
                for dy in -rr..=rr {
                    for dx in -rr..=rr {
                        if dx.abs() != rr && dy.abs() != rr && dz.abs() != rr {
                            continue;
                        }
                        let (x, y, z) =
                            (base[0] as isize + dx, base[1] as isize + dy, base[2] as isize + dz);
                        if x < 0 || y < 0 || z < 0 {
                            continue;
                        }
                        let (x, y, z) = (x as usize, y as usize, z as usize);
                        if x >= self.dims[0] || y >= self.dims[1] || z >= self.dims[2] {
                            continue;
                        }
                        for &ci in &self.cells[(z * self.dims[1] + y) * self.dims[0] + x] {
                            if !seen.contains(&ci) {
                                seen.push(ci);
                            }
                        }
                    }
                }
            }
            for &ci in &seen[measured..] {
                for q in &points[ci as usize] {
                    let d = (0..3).map(|k| (p[k] - q[k]) * (p[k] - q[k])).sum::<f32>();
                    if d < best.0 {
                        best = (d, ci);
                    }
                }
            }
            measured = seen.len();
            // Every cell of the next shell is more than `r` cells from `p`
            // on some axis, so once the best found is within that reach no
            // later shell can hold anything nearer. A hit in shell `r` can
            // be up to sqrt(3)(r + 1) cells away, so stopping a fixed
            // number of shells after it could miss a nearer cluster.
            let reach = r as f32 * self.cell;
            if best.0 < f32::MAX && reach * reach >= best.0 {
                break;
            }
        }
        if seen.is_empty() {
            return 0;
        }
        best.1
    }

}


/// [`crate::tag_writer::with_block`], failing with this importer's error.
/// How many elements the block at `path` may hold, by the schema the tag was
/// built from; `None` where the schema has no such block.
fn with_block<T>(
    root: &mut crate::TagStructMut<'_>,
    path: &str,
    f: impl FnOnce(&mut crate::TagBlockMut<'_>) -> R<T>,
) -> R<T> {
    crate::tag_writer::with_block(root, path, f)
}

/// Run `f` on the structure's `raw_items`, in the first
/// `resource interface/raw_resources` element (added when there is none).
/// `raw_items` is a struct, not a block: the resource holds one set of
/// items, not a list of them.
fn with_raw_items<T>(
    root: &mut crate::TagStructMut<'_>,
    f: impl FnOnce(&mut crate::TagStructMut<'_>) -> R<T>,
) -> R<T> {
    with_block(root, "resource interface/raw_resources", |raw| {
        let ri = if !raw.is_empty() { 0 } else { raw.add_element() };
        let mut res = raw.element_mut(ri).ok_or_else(|| {
            SbspError::MissingField("resource interface/raw_resources element".into())
        })?;
        let mut items_f = res
            .field_mut("raw_items")
            .ok_or_else(|| SbspError::MissingField("raw_items".into()))?;
        let mut item = items_f
            .as_struct_mut()
            .ok_or_else(|| SbspError::MissingField("raw_items (not a struct)".into()))?;
        f(&mut item)
    })
}

/// H3 tool's connected-geometry material types, by type index
/// (`off_141598210`): a material name's `+type` token.
const MATERIAL_TYPES: [&str; 11] = [
    "UNUSED",
    "sky",
    "portal",
    "weatherpoly",
    "seamsealer",
    "media",
    "unused",
    "seam:",
    "soft_ceiling:",
    "soft_kill:",
    "slip_surface:",
];

/// The `+seam:` type, the one type besides none that gets an sbsp material.
const MATERIAL_TYPE_SEAM: usize = 7;

/// The characters H3 tool reads as material flags at either end of a name
/// (`sub_14010FDA0`, the table at `0x140FBA568`).
const MATERIAL_FLAG_CHARACTERS: &str = "%#?!@*$^-&=.;)><|~({['";

/// A material name's `+type`, as H3 tool's `sub_1401108D0` parses it: the
/// first `+` anywhere in the name, then the first table entry the text
/// after it starts with, case and all. Entries up to `+unused` must end at
/// a non-letter; the `name:` ones need not. Returns the type index (0 for
/// none), the name with the token blanked as tool blanks it, and the
/// unknown token when nothing matched (tool reports "didn't understand
/// material type" and treats it as none).
fn material_type(name: &str) -> (usize, String, Option<String>) {
    let Some(plus) = name.find('+') else { return (0, name.to_owned(), None) };
    let rest = &name[plus + 1..];
    if rest.is_empty() {
        return (0, name.to_owned(), None);
    }
    let blank = |len: usize| {
        let end = (plus + len).min(name.len());
        format!("{}{}{}", &name[..plus], " ".repeat(end - plus), &name[end..])
    };
    for (index, entry) in MATERIAL_TYPES.iter().enumerate() {
        let whole_word = !rest[entry.len().min(rest.len())..].starts_with(|c: char| c.is_ascii_alphabetic());
        if rest.starts_with(entry) && ((MATERIAL_TYPE_SEAM..=10).contains(&index) || whole_word) {
            return (index, blank(entry.len() + 1), None);
        }
    }
    let word = rest.find(|c: char| !c.is_ascii_alphabetic()).unwrap_or(rest.len());
    (0, blank(word + 1), Some(format!("+{}", &rest[..word])))
}

/// A material's flag symbols as H3 tool reads them from an ASS: the
/// symbol runs at either end of its name ([`crate::jms_split::material_symbol_flags`])
/// and its `BM_FLAGS` string.
///
/// `BM_FLAGS` is a row of `0` and `1` characters, one per symbol: tool
/// reads it with `"%s %s"` and keeps each character's `== '1'`
/// (`sub_1400F1BF0`), then ORs character *i* into the symbol bits
/// (`sub_140114520`, the switch at `0x140114815`): characters 0-17 set
/// bits 0-17 (`%` to `~`), 18-20 set bits 19-21 (`{`, `}`, `[`), and
/// character 21 sets bit 23. So docks' `"RO precise"` materials, whose
/// flags are `0001000000000100000000`, carry `!` (render only) and `)`.
fn material_symbols(material: &crate::ass::AssMaterial) -> u32 {
    let mut symbols = crate::jms_split::material_symbol_flags(&material.name);
    for line in &material.bm_strings {
        let mut words = line.split_whitespace();
        if words.next() != Some("BM_FLAGS") {
            continue;
        }
        let Some(bits) = words.next() else { continue };
        for (i, c) in bits.bytes().take(22).enumerate() {
            if c != b'1' {
                continue;
            }
            let bit = match i {
                0..=17 => i,
                18..=20 => i + 1,
                _ => 23,
            };
            symbols |= 1 << bit;
        }
    }
    symbols
}

/// Does a material's geometry go into the structure collision?
///
/// H3 MCC tool.exe `sub_14010E0F0` (`connected_geometry_build.cpp`), the
/// collision bit `0x8000` of a structure material: a material of no type
/// collides unless its symbols carry `!` (render only), `;` or `'` (mask
/// `0x401008`); `+sky`, `+seamsealer` and `+seam:` always collide;
/// `+portal`, `+weatherpoly`, `+soft_ceiling:`, `+soft_kill:` and
/// `+slip_surface:` never do. `+media` collides only when it is drawn,
/// which tool decides from its shader; it is taken as drawn here.
fn material_collides(material: &crate::ass::AssMaterial) -> bool {
    let (kind, _, _) = material_type(&material.name);
    match MATERIAL_TYPES.get(kind).copied() {
        Some("UNUSED") => material_symbols(material) & 0x40_1008 == 0,
        Some("sky" | "seamsealer" | "seam:" | "media") => true,
        _ => false,
    }
}

/// The shader name a material resolves by: its name without its `+type`
/// token or the flag characters at either end.
fn material_shader_name(blanked: &str) -> String {
    let flag = |c: char| MATERIAL_FLAG_CHARACTERS.contains(c) || c.is_whitespace();
    blanked.trim_matches(flag).to_owned()
}

/// The sbsp `materials` block a scene gets, and each ASS material's entry
/// in it (`-1` for none).
struct MaterialPlan {
    entries: Vec<ShaderTag>,
    remap: Vec<i32>,
}

/// An ASS material index's sbsp material, `-1` for none or out of range.
fn remap_material(remap: &[i32], material: i32) -> i32 {
    usize::try_from(material).ok().and_then(|m| remap.get(m)).copied().unwrap_or(-1)
}

/// Which ASS materials get an sbsp `materials` entry, as H3 MCC tool's
/// `sub_140185020` (structure_builder.cpp:654) decides: only a material of
/// no type or `+seam:` does; `+sky`, `+portal`, `+weatherpoly`,
/// `+seamsealer`, `+media`, `+soft_ceiling:`, `+soft_kill:` and
/// `+slip_surface:` get none and their triangles' index is -1. `@` and the
/// other flag characters change no type, so `@collision_only` keeps its
/// entry. Entries are merged by resolved shader; one tool cannot find is
/// `rmsh shaders\invalid` (`sub_140119360`) and reported.
///
/// Tool's entry test also needs bit `0x8000` of the material's flags,
/// which is not traced here; every typed-as-kept material is written.
fn plan_materials(ass: &AssFile, shaders: &dyn ShaderResolver, report: &mut SbspReport) -> MaterialPlan {
    let mut plan = MaterialPlan { entries: Vec::new(), remap: Vec::with_capacity(ass.materials.len()) };
    let mut skipped: Vec<String> = Vec::new();
    let mut unresolved: Vec<String> = Vec::new();
    for m in &ass.materials {
        let (kind, blanked, unknown) = material_type(&m.name);
        if let Some(token) = unknown {
            report.material_notes.push(MaterialNote::UnknownType { material: m.name.clone(), token });
        }
        if kind != 0 && kind != MATERIAL_TYPE_SEAM {
            skipped.push(m.name.clone());
            plan.remap.push(-1);
            continue;
        }
        let shader_name = material_shader_name(&blanked);
        let shader = shaders.resolve(&shader_name).unwrap_or_else(|| {
            unresolved.push(shader_name);
            ShaderTag::invalid()
        });
        let index = match plan.entries.iter().position(|e| *e == shader) {
            Some(i) => i,
            None => {
                plan.entries.push(shader);
                plan.entries.len() - 1
            }
        };
        plan.remap.push(index as i32);
    }
    if !skipped.is_empty() {
        report.material_notes.push(MaterialNote::NoSbspMaterial { materials: skipped });
    }
    if !unresolved.is_empty() {
        report.material_notes.push(MaterialNote::ShaderNotFound { shaders: unresolved });
    }
    plan
}

fn write_materials(tag: &mut TagFile, plan: &MaterialPlan, report: &mut SbspReport) -> R<()> {
    let mut root = tag.root_mut();
    with_block(&mut root, "materials", |block| {
        for shader in &plan.entries {
            let i = block.add_element();
            let mut e = block.element_mut(i).expect("just added");
            crate::tag_writer::set_required(
                &mut e,
                "render method",
                TagFieldData::TagReference(crate::tag_files::tag_fields::TagReferenceData {
                    group_tag_and_name: Some((shader.group_tag, shader.path.clone())),
                }),
            )?;
            try_set(&mut e, "imported material index", TagFieldData::LongInteger(-1));
            try_set(&mut e, "breakable surface index", TagFieldData::CharInteger(-1));
        }
        Ok(())
    })?;
    report.materials = plan.entries.len();
    Ok(())
}

/// The mesh list, clusters and definitions once identical definitions are
/// folded together, and which object each dropped one now places.
struct Folded<'a> {
    meshes: Vec<MeshRef<'a>>,
    clusters: Vec<MeshRef<'a>>,
    definitions: Vec<MeshRef<'a>>,
    /// Dropped definition's object to the surviving one's.
    alias: std::collections::BTreeMap<usize, usize>,
}

/// Fold definitions with identical geometry into the first of them.
///
/// Identical means every vertex (position, normal, colour, texture
/// coordinates) and every triangle (corners and material): two definitions
/// that share positions but not UVs are two looks and stay two. The dropped
/// definitions' meshes leave the mesh list too, since nothing would name them
/// and the tag would carry geometry no cluster or definition draws, and every
/// survivor's `mesh index` is renumbered to match.
fn fold_identical_definitions<'a>(
    meshes: Vec<MeshRef<'a>>,
    clusters: Vec<MeshRef<'a>>,
    definitions: Vec<MeshRef<'a>>,
) -> Folded<'a> {
    let mut by_hash: crate::fast_hash::IntMap<u64, Vec<usize>> = Default::default();
    let mut kept: Vec<MeshRef<'a>> = Vec::with_capacity(definitions.len());
    let mut alias = std::collections::BTreeMap::new();
    let mut dropped = std::collections::BTreeSet::new();
    for m in definitions {
        let candidates = by_hash.entry(geometry_hash(&m)).or_default();
        match candidates.iter().find(|&&k| same_geometry(&kept[k], &m)) {
            Some(&k) => {
                alias.insert(m.object, kept[k].object);
                dropped.insert(m.mesh);
            }
            None => {
                candidates.push(kept.len());
                kept.push(m);
            }
        }
    }
    let mut renumber = vec![0usize; meshes.len()];
    let mut next = 0usize;
    for m in &meshes {
        if let Some(slot) = renumber.get_mut(m.mesh) {
            *slot = next;
        }
        if !dropped.contains(&m.mesh) {
            next += 1;
        }
    }
    let renumbered = |mut m: MeshRef<'a>| {
        m.mesh = renumber.get(m.mesh).copied().unwrap_or(m.mesh);
        m
    };
    Folded {
        meshes: meshes.into_iter().filter(|m| !dropped.contains(&m.mesh)).map(renumbered).collect(),
        clusters: clusters.into_iter().map(renumbered).collect(),
        definitions: kept.into_iter().map(renumbered).collect(),
        alias,
    }
}

/// A digest of everything [`same_geometry`] compares, so only meshes whose
/// digests agree are compared in full.
fn geometry_hash(m: &MeshRef<'_>) -> u64 {
    use std::hash::Hasher;
    let mut h = crate::fast_hash::IntHasher::default();
    for v in m.verts.iter() {
        for c in vertex_words(v) {
            h.write_u32(c);
        }
        for uv in &v.uvs {
            for c in [uv.x, uv.y, uv.z] {
                h.write_u32(c.to_bits());
            }
        }
    }
    for t in m.tris.iter() {
        for c in t.v {
            h.write_u32(c);
        }
        h.write_u32(t.material as u32);
    }
    h.finish()
}

/// A vertex's position, normal and colour, bit for bit.
fn vertex_words(v: &crate::ass::AssVertex) -> [u32; 9] {
    [
        v.position.x.to_bits(),
        v.position.y.to_bits(),
        v.position.z.to_bits(),
        v.normal.i.to_bits(),
        v.normal.j.to_bits(),
        v.normal.k.to_bits(),
        v.color.red.to_bits(),
        v.color.green.to_bits(),
        v.color.blue.to_bits(),
    ]
}

/// Do two meshes carry the same vertices and triangles, bit for bit?
fn same_geometry(a: &MeshRef<'_>, b: &MeshRef<'_>) -> bool {
    let uv_bits = |v: &crate::ass::AssVertex| -> Vec<[u32; 3]> {
        v.uvs.iter().map(|uv| [uv.x.to_bits(), uv.y.to_bits(), uv.z.to_bits()]).collect()
    };
    a.verts.len() == b.verts.len()
        && a.tris.len() == b.tris.len()
        && a.verts.iter().zip(b.verts.iter()).all(|(x, y)| {
            vertex_words(x) == vertex_words(y) && uv_bits(x) == uv_bits(y)
        })
        && a.tris.iter().zip(b.tris.iter()).all(|(x, y)| x.v == y.v && x.material == y.material)
}

/// One render mesh, as the pipeline carries it: the ASS object it came from,
/// its position in the mesh list (which is the tag's `mesh index`), and its
/// geometry.
///
/// The position is a field rather than a lookup by object, so the clusters and
/// definitions resolve their `mesh index` from the mesh list itself (an
/// object-keyed map once left every piece of a split object pointing at the
/// last one; objects are no longer split, but the mesh list is still the one
/// source of truth for the index).
#[derive(Clone, Copy)]
struct MeshRef<'a> {
    object: usize,
    mesh: usize,
    verts: &'a Vec<crate::ass::AssVertex>,
    tris: &'a Vec<crate::ass::AssTriangle>,
}

// The most indices a single mesh can address: indices are unsigned words,
// so 65,535 — 21,845 triangles (the render importer's limit). The vertex cap
// is tool's per-section one for the schema's game
// (`crate::geometry::max_vertices_per_mesh`: 32,767 for Halo 3 and ODST,
// the format's 65,535 for Reach, whose tool allows 16,777,214).
use crate::render_import::MAX_INDICES_PER_MESH;
#[cfg(test)]
const MAX_TRIANGLES_PER_MESH: usize = MAX_INDICES_PER_MESH / 3;

/// What an over-cap error calls an object: the name of the first instance
/// that places it (the scene's own name for it), else its xref object name,
/// else `object N`. ASS objects carry no name of their own.
fn object_section_name(ass: &AssFile, object: usize) -> String {
    ass.instances
        .iter()
        .find(|instance| usize::try_from(instance.object_index).ok() == Some(object))
        .map(|instance| instance.name.clone())
        .or_else(|| ass.objects.get(object).map(|o| o.xref_objectname.clone()))
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| format!("object {object}"))
}

/// The world box the clusters occupy, in world units.
///
/// Padded a little: the partition descends a box down the tree and
/// a leaf whose cell reaches the very edge would otherwise get a
/// centre sitting exactly on it.
fn world_box(
    meshes: &[MeshRef<'_>],
    collision: &[(&[crate::ass::AssVertex], &Vec<crate::ass::AssTriangle>)],
    portals: &[Vec<RealPoint3d>],
) -> [[f32; 2]; 3] {
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    // Collision meshes count as well as the clusters: when the scene has
    // them they are the sealed world, and collision outside the render
    // geometry (invisible walls, soft ceilings) would otherwise have its
    // leaves squashed onto the box's faces.
    let render = meshes.iter().flat_map(|m| m.verts.iter());
    let sealed = collision.iter().flat_map(|(verts, _)| verts.iter());
    for v in render.chain(sealed) {
        for (a, c) in [v.position.x, v.position.y, v.position.z].into_iter().enumerate() {
            lo[a] = lo[a].min(c * ASS_TO_WORLD);
            hi[a] = hi[a].max(c * ASS_TO_WORLD);
        }
    }
    // The portals count too. A portal outside the cluster geometry
    // would otherwise sit outside the box, its plane would never be
    // forced into the tree, and both its sides would land in the same
    // cell — 82 of them did.
    for ring in portals {
        for p in ring {
            for (a, c) in [p.x, p.y, p.z].into_iter().enumerate() {
                lo[a] = lo[a].min(c);
                hi[a] = hi[a].max(c);
            }
        }
    }
    let mut out = [[0.0f32; 2]; 3];
    for a in 0..3 {
        if lo[a] > hi[a] {
            return [[-1.0, 1.0]; 3];
        }
        let pad = (hi[a] - lo[a]).max(1.0) * 0.05;
        out[a] = [lo[a] - pad, hi[a] + pad];
    }
    out
}

fn write_world_bounds(tag: &mut TagFile, meshes: &[MeshRef<'_>]) -> R<()> {
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for m in meshes {
        let verts = m.verts;
        for v in verts.iter() {
            let p = [v.position.x, v.position.y, v.position.z];
            for a in 0..3 {
                lo[a] = lo[a].min(p[a] * ASS_TO_WORLD);
                hi[a] = hi[a].max(p[a] * ASS_TO_WORLD);
            }
        }
    }
    let mut root = tag.root_mut();
    for (a, name) in ["world bounds x", "world bounds y", "world bounds z"].iter().enumerate() {
        // Every structure schema has them; left zero, the level's bounds
        // would describe no space at all, so a failed write is an error.
        crate::tag_writer::set_required(
            &mut root,
            name,
            TagFieldData::RealBounds(crate::math::RealBounds { lower: lo[a], upper: hi[a] }),
        )?;
    }
    Ok(())
}

/// A vertex's first UV set as the tag stores it: V is flipped between ASS
/// and the tag.
fn tag_texcoord(v: &crate::ass::AssVertex) -> RealPoint2d {
    let uv = v.uvs.first().copied().unwrap_or_default();
    RealPoint2d { x: uv.x, y: 1.0 - uv.y }
}

/// Put the instanced geometry definitions' meshes first, in definition
/// order, and the clusters' after, as tool lays a structure out: definition
/// `k` draws mesh `k` and reads `compression info[k]` (H3 MCC tool.exe
/// `sub_140185540`, structure_builder.cpp:1528, asserts
/// `compression_index == poop_definition_index`; shipped tags put every
/// cluster mesh after the definitions'). Readers pair mesh `i` with
/// compression `i`, and treat a mesh past the compression count as a
/// cluster's, so the order is what keeps the two apart. Clusters and
/// definitions keep their own order, which is the order the exporter emits
/// them in.
fn definitions_first<'a>(
    meshes: &[MeshRef<'a>],
    clusters: Vec<MeshRef<'a>>,
    definitions: Vec<MeshRef<'a>>,
) -> (Vec<MeshRef<'a>>, Vec<MeshRef<'a>>, Vec<MeshRef<'a>>) {
    let mut position = vec![usize::MAX; meshes.len()];
    for (new, m) in definitions.iter().chain(&clusters).enumerate() {
        if let Some(slot) = position.get_mut(m.mesh) {
            *slot = new;
        }
    }
    let moved = |mut m: MeshRef<'a>| {
        m.mesh = position.get(m.mesh).copied().unwrap_or(m.mesh);
        m
    };
    let definitions: Vec<MeshRef<'a>> = definitions.into_iter().map(moved).collect();
    let clusters: Vec<MeshRef<'a>> = clusters.into_iter().map(moved).collect();
    let meshes = definitions.iter().chain(&clusters).cloned().collect();
    (meshes, clusters, definitions)
}

/// Write every mesh. The first `definitions` are the instanced geometry
/// definitions' ([`definitions_first`]): each gets its own `compression
/// info` element at its index, its raw positions and texture coordinates
/// normalized against it and its vertex type `rigid`, as tool writes them
/// (`sub_1401638D0`, render_geometry_import.cpp:29, one element per
/// definition with that mesh's bounds). Cluster meshes stay `world`, in
/// world units, with no element.
fn write_render_geometry(
    tag: &mut TagFile,
    meshes: &[MeshRef<'_>],
    material_remap: &[i32],
    definitions: usize,
    max_vertices: usize,
    report: &mut SbspReport,
) -> R<()> {
    for (position, m) in meshes.iter().enumerate() {
        let (object, verts, tris) = (m.object, m.verts, m.tris);
        // Triangles are grouped by the sbsp material they draw with into
        // parts, in first-use order, so each part owns one contiguous index
        // run.
        let mut order: Vec<i32> = Vec::new();
        let mut by_material: std::collections::BTreeMap<i32, Vec<[u32; 3]>> = Default::default();
        for t in tris.iter() {
            let material = remap_material(material_remap, t.material);
            if !by_material.contains_key(&material) {
                order.push(material);
            }
            by_material.entry(material).or_default().push(t.v);
        }

        let mut indices: Vec<u32> = Vec::new();
        let mut ranges: Vec<(i32, usize, usize)> = Vec::new();
        for m in &order {
            // `index count` is a signed word, so a run has to stay under
            // 32,768. 10,922 triangles is the largest chunk whose index
            // count does, and being a multiple of three keeps every
            // triangle whole.
            for chunk in by_material[m].chunks(MAX_TRIANGLES_PER_PART) {
                let start = indices.len();
                for t in chunk {
                    indices.extend_from_slice(t);
                }
                ranges.push((*m, start, indices.len() - start));
            }
        }
        // Objects over either limit were refused before any mesh was
        // written: tool's per-section vertex cap ("section has too many
        // vertices") and the index count a word can address.
        debug_assert!(verts.len() <= max_vertices, "object {object}: {} vertices over {max_vertices}", verts.len());
        debug_assert!(indices.len() <= MAX_INDICES_PER_MESH, "object {object}: {} indices", indices.len());

        // A tangent frame per vertex, built as the render importer builds
        // it, from the positions, normals and the first UV set as the tag
        // stores it (V flipped): a normal-mapped structure surface with a
        // zero frame has no direction to bend its normals in.
        let positions: Vec<RealPoint3d> = verts
            .iter()
            .map(|v| RealPoint3d {
                x: v.position.x * ASS_TO_WORLD,
                y: v.position.y * ASS_TO_WORLD,
                z: v.position.z * ASS_TO_WORLD,
            })
            .collect();
        let normals: Vec<RealVector3d> = verts.iter().map(|v| v.normal).collect();
        let texcoords: Vec<RealPoint2d> = verts.iter().map(tag_texcoord).collect();
        let triangles: Vec<[u32; 3]> = tris.iter().map(|t| t.v).collect();
        let basis = crate::tangent::build(&positions, &normals, &texcoords, &triangles);

        // A definition's mesh is quantized against its own bounds, taken over
        // its raw vertices as the render importer takes a model's.
        let quantize = (position < definitions).then(|| QuantizeBounds::of(&positions, &texcoords));
        let mut root = tag.root_mut();
        if let Some(bounds) = &quantize {
            with_block(&mut root, "render geometry/compression info", |block| {
                let i = block.add_element();
                let mut el = block.element_mut(i).expect("just added");
                bounds.write_into(&mut el);
                Ok(())
            })?;
        }
        // The mesh header: parts and subparts.
        with_block(&mut root, "render geometry/meshes", |block| {
            let i = block.add_element();
            let mut mesh = block.element_mut(i).expect("just added");
            // One part per material per chunk, and `add_element` does not
            // hold to the schema's limit (255): an object with more
            // materials than that would write parts past what the game
            // reads, so it is refused instead.
            let part_limit = mesh
                .field_mut("parts")
                .and_then(|mut f| f.as_block_mut().map(|b| b.definition().max_count() as usize));
            if let Some(max) = part_limit
                && ranges.len() > max
            {
                return Err(SbspError::TooMany { block: "render geometry/meshes/parts", count: ranges.len(), max });
            }
            try_set(&mut mesh, "rigid node index", TagFieldData::CharInteger(-1));
            if quantize.is_some() {
                // The vertex format that decompresses through the bounds.
                try_set_option(&mut mesh, "vertex type", "rigid");
            }
            try_set(&mut mesh, "index buffer index", TagFieldData::ShortInteger(0));
            // A list, not a strip. `render_model` writes `triangle strip`
            // here and the enum offers it, but sbsp geometry is read as a
            // list whatever this says — writing a strip would be a lie that
            // happens to work and would mislead the next reader.
            try_set_option(&mut mesh, "index buffer type", "DEFAULT");

            for (k, (material, start, count)) in ranges.iter().enumerate() {
                if let Some(mut pf) = mesh.field_mut("parts")
                    && let Some(mut parts) = pf.as_block_mut() {
                        let pi = parts.add_element();
                        let mut part = parts.element_mut(pi).expect("just added");
                        try_set(
                            &mut part,
                            "render method index",
                            TagFieldData::ShortBlockIndex(*material as i16),
                        );
                        try_set_index_run(&mut part, "index start", *start);
                        try_set_index_run(&mut part, "index count", *count);
                        try_set(&mut part, "subpart start", TagFieldData::ShortInteger(k as i16));
                        try_set(&mut part, "subpart count", TagFieldData::ShortInteger(1));
                    }
                if let Some(mut sf) = mesh.field_mut("subparts")
                    && let Some(mut subs) = sf.as_block_mut() {
                        let si = subs.add_element();
                        let mut sub = subs.element_mut(si).expect("just added");
                        try_set_index_run(&mut sub, "index start", *start);
                        try_set_index_run(&mut sub, "index count", *count);
                        try_set(&mut sub, "part index", TagFieldData::ShortBlockIndex(k as i16));
                    }
            }
            Ok(())
        })?;

        // The geometry itself.
        with_block(&mut root, "render geometry/per mesh temporary", |block| {
            let i = block.add_element();
            let mut pmt = block.element_mut(i).expect("just added");
            if let Some(mut vf) = pmt.field_mut("raw vertices")
                && let Some(mut vb) = vf.as_block_mut() {
                    for (vi, v) in verts.iter().enumerate() {
                        let k = vb.add_element();
                        let mut e = vb.element_mut(k).expect("just added");
                        let position = match &quantize {
                            Some(bounds) => bounds.normalize_position(positions[vi]),
                            None => positions[vi],
                        };
                        try_set(&mut e, "position", TagFieldData::RealPoint3d(position));
                        try_set(
                            &mut e,
                            "normal",
                            TagFieldData::RealPoint3d(RealPoint3d {
                                x: v.normal.i,
                                y: v.normal.j,
                                z: v.normal.k,
                            }),
                        );
                        let texcoord = match &quantize {
                            Some(bounds) => bounds.normalize_texcoord(texcoords[vi]),
                            None => texcoords[vi],
                        };
                        try_set(&mut e, "texcoord", TagFieldData::RealPoint2d(texcoord));
                        // Halo's `binormal` is the classic tangent and its
                        // `tangent` the bitangent, as the render importer
                        // writes them.
                        let b = basis[vi];
                        let point = |d: RealVector3d| {
                            TagFieldData::RealPoint3d(RealPoint3d { x: d.i, y: d.j, z: d.k })
                        };
                        try_set(&mut e, "binormal", point(b.tangent));
                        try_set(&mut e, "tangent", point(b.bitangent));
                        try_set(
                            &mut e,
                            "vertex color",
                            TagFieldData::RealPoint3d(RealPoint3d {
                                x: v.color.red,
                                y: v.color.green,
                                z: v.color.blue,
                            }),
                        );
                    }
                }
            if let Some(mut inf) = pmt.field_mut("raw indices")
                && let Some(mut ib) = inf.as_block_mut() {
                    for idx in &indices {
                        let k = ib.add_element();
                        let mut e = ib.element_mut(k).expect("just added");
                        try_set(&mut e, "word", TagFieldData::ShortInteger(*idx as i16));
                    }
                }
            Ok(())
        })?;

        report.vertices += verts.len();
        report.triangles += tris.len();
    }
    Ok(())
}

/// One cluster per authored mesh, each naming its geometry.
///
/// The mesh index has to be the position in the *whole* mesh list, not
/// in the clusters. With instanced geometry on, the definitions sit in
/// that list too — interleaved, since the authored order is kept — so
/// counting along the clusters alone points every cluster after the
/// first definition at the wrong geometry. On `construct` that moved
/// three of them, and nowhere else, because nowhere else does a cluster
/// follow a definition.
fn write_clusters(
    tag: &mut TagFile,
    meshes: &[MeshRef<'_>],
    report: &mut SbspReport,
) -> R<()> {
    let mut root = tag.root_mut();
    with_block(&mut root, "clusters", |block| {
        for m in meshes.iter() {
            let verts = m.verts;
            let k = m.mesh;
            let i = block.add_element();
            let mut c = block.element_mut(i).expect("just added");
            try_set(&mut c, "mesh index", TagFieldData::ShortBlockIndex(k as i16));
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for v in verts.iter() {
                for (a, x) in [v.position.x, v.position.y, v.position.z].into_iter().enumerate() {
                    lo[a] = lo[a].min(x * ASS_TO_WORLD);
                    hi[a] = hi[a].max(x * ASS_TO_WORLD);
                }
            }
            for (a, name) in ["bounds x", "bounds y", "bounds z"].iter().enumerate() {
                try_set(&mut c, name, TagFieldData::RealBounds(crate::math::RealBounds { lower: lo[a], upper: hi[a] }));
            }
            // No sky, atmosphere or fx assigned: those are scenario-side
            // choices an ASS does not carry.
            for name in ["scenario sky index", "atmosphere index", "camera fx index"] {
                try_set(&mut c, name, TagFieldData::CharInteger(-1));
            }
        }
        Ok(())
    })?;
    report.clusters = meshes.len();
    Ok(())
}

#[cfg(test)]
mod split_tests {
    use super::{
        material_shader_name, material_type, MaterialNote, plan_materials, structure_bsp_from_ass,
        structure_bsp_from_ass_resolving, SbspOptions, SbspReport, MATERIAL_TYPE_SEAM, MAX_TRIANGLES_PER_MESH,
    };
    use crate::shader_collections::{ShaderResolver, ShaderTag};
    use crate::ass::{AssFile, AssMaterial, AssObject, AssObjectPayload, AssTriangle, AssVertex};
    use crate::math::{RealPoint3d, RealRgbColor, RealVector3d};
    use std::path::Path;

    /// A flat `n × n` grid mesh: enough triangles to blow past one mesh's index
    /// limit while staying under the vertex limit, so the only limit it breaks
    /// is the triangle count.
    fn one_oversized_object() -> AssFile {
        const N: usize = 150;
        let mut vertices = Vec::with_capacity(N * N);
        for y in 0..N {
            for x in 0..N {
                vertices.push(AssVertex {
                    position: RealPoint3d {
                        x: (x as f32) * 10.0,
                        y: (y as f32) * 10.0,
                        z: 0.0,
                    },
                    normal: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
                    color: RealRgbColor { red: 1.0, green: 1.0, blue: 1.0 },
                    node_set: Vec::new(),
                    uvs: Vec::new(),
                });
            }
        }
        let mut triangles = Vec::with_capacity(2 * (N - 1) * (N - 1));
        for y in 0..N - 1 {
            for x in 0..N - 1 {
                let a = (y * N + x) as u32;
                let cell = [a, a + 1, a + N as u32, a + N as u32 + 1];
                triangles.push(AssTriangle { material: 0, v: [cell[0], cell[1], cell[2]] });
                triangles.push(AssTriangle { material: 0, v: [cell[1], cell[3], cell[2]] });
            }
        }
        assert!(
            triangles.len() > MAX_TRIANGLES_PER_MESH,
            "the fixture has to exceed one mesh's triangle count: {} vs {MAX_TRIANGLES_PER_MESH}",
            triangles.len(),
        );
        AssFile {
            header_tool: "test".into(),
            header_tool_version: "1".into(),
            header_user: "test".into(),
            header_machine: "test".into(),
            materials: vec![AssMaterial {
                name: "default".into(),
                material_name: String::new(),
                bm_strings: Vec::new(),
            }],
            objects: vec![AssObject {
                xref_filepath: String::new(),
                xref_objectname: "grid".into(),
                payload: AssObjectPayload::Mesh { vertices, triangles },
            }],
            instances: Vec::new(),
        }
    }

    /// One mapped, coloured quad: the oversized fixture's scene with its
    /// object swapped for something small.
    fn one_quad() -> AssFile {
        let vertex = |x: f32, y: f32| AssVertex {
            position: RealPoint3d { x, y, z: 0.0 },
            normal: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            color: RealRgbColor { red: 0.25, green: 0.5, blue: 0.75 },
            node_set: Vec::new(),
            uvs: vec![RealPoint3d { x: x / 100.0, y: y / 100.0, z: 0.0 }],
        };
        let mut ass = one_oversized_object();
        ass.objects[0].payload = AssObjectPayload::Mesh {
            vertices: vec![vertex(0.0, 0.0), vertex(100.0, 0.0), vertex(100.0, 100.0), vertex(0.0, 100.0)],
            triangles: vec![
                AssTriangle { material: 0, v: [0, 1, 2] },
                AssTriangle { material: 0, v: [0, 2, 3] },
            ],
        };
        ass
    }

    /// A material no shader resolves for is `shaders\invalid`, and the
    /// report names it rather than leaving it to look resolved.
    #[test]
    fn unresolved_material_names_are_reported() {
        let (_, report) = structure_bsp_from_ass(
            &one_quad(),
            Path::new("../definitions/halo3_mcc/scenario_structure_bsp.json"),
        )
        .expect("the quad imports");
        assert!(
            report
                .material_notes
                .iter()
                .any(|note| matches!(note, MaterialNote::ShaderNotFound { shaders } if shaders.iter().any(|s| s == "default"))),
            "{:?}",
            report.material_notes
        );
        assert!(report.not_written.iter().all(|line| !line.starts_with("material")), "{:?}", report.not_written);
    }

    /// The `+type` table as H3 tool reads it: `+` anywhere, whole words
    /// for the plain types, a bare prefix for the `name:` ones, and an
    /// unknown word read as none.
    #[test]
    fn a_material_type_is_read_as_tool_reads_it() {
        assert_eq!(material_type("rock").0, 0);
        assert_eq!(material_type("+sky").0, 1);
        assert_eq!(material_type("blah +portal").0, 2);
        assert_eq!(material_type("+weatherpoly").0, 3);
        assert_eq!(material_type("+seam:bridge rock").0, MATERIAL_TYPE_SEAM);
        assert_eq!(material_type("+soft_kill:pit").0, 9);
        assert_eq!(material_type("+Sky").0, 0, "case and all");
        let (kind, blanked, unknown) = material_type("+weather");
        assert_eq!((kind, unknown.as_deref()), (0, Some("+weather")));
        assert_eq!(blanked.trim(), "");
        assert_eq!(material_shader_name(&material_type("@collision_only").1), "collision_only");
        assert_eq!(material_shader_name("%rock!"), "rock");
    }

    struct Kit;
    impl ShaderResolver for Kit {
        fn resolve(&self, name: &str) -> Option<ShaderTag> {
            (name == "rock" || name == "collision_only")
                .then(|| ShaderTag { group_tag: u32::from_be_bytes(*b"rmsh"), path: format!(r"levels\shared\shaders\{name}") })
        }
    }

    fn material(name: &str) -> AssMaterial {
        AssMaterial { name: name.into(), material_name: String::new(), bm_strings: Vec::new() }
    }

    /// Typed materials get no entry (-1), `@collision_only` keeps one,
    /// two names for one shader share an entry, and a miss is
    /// `shaders\invalid`, reported.
    #[test]
    fn materials_tool_skips_are_minus_one_and_duplicates_merge() {
        let mut ass = one_quad();
        ass.materials = ["rock", "+sky", "%rock", "@collision_only", "+portal", "missing", "+seamsealer"]
            .into_iter()
            .map(material)
            .collect();
        let mut report = SbspReport::default();
        let plan = plan_materials(&ass, &Kit, &mut report);
        assert_eq!(plan.remap, vec![0, -1, 0, 1, -1, 2, -1]);
        assert_eq!(plan.entries[2], ShaderTag::invalid());
        assert_eq!(plan.entries[0].path, r"levels\shared\shaders\rock");
        assert_eq!(
            report.material_notes,
            vec![
                MaterialNote::NoSbspMaterial { materials: vec!["+sky".into(), "+portal".into(), "+seamsealer".into()] },
                MaterialNote::ShaderNotFound { shaders: vec!["missing".into()] },
            ]
        );
        assert_eq!(
            report.material_notes[1].to_string(),
            "material render methods: unable to find shader (missing) anywhere, so they are shaders\\invalid"
        );

        let (tag, report) = structure_bsp_from_ass_resolving(
            &ass,
            Path::new("../definitions/halo3_mcc/scenario_structure_bsp.json"),
            SbspOptions::default(),
            &Kit,
        )
        .expect("the quad imports");
        assert_eq!(report.materials, 3);
        let written = tag.root().field("materials").and_then(|f| f.as_block()).map(|b| b.len());
        assert_eq!(written, Some(3));
    }

    /// A structure vertex gets a tangent frame and keeps its colour, rather
    /// than a zero frame that leaves a normal map nothing to bend.
    #[test]
    fn a_structure_vertex_carries_a_tangent_frame_and_its_colour() {
        let ass = one_quad();
        let (tag, _) = structure_bsp_from_ass(
            &ass,
            Path::new("../definitions/halo3_mcc/scenario_structure_bsp.json"),
        )
        .expect("the quad imports");
        let root = tag.root();
        let raw = root
            .field_path("render geometry/per mesh temporary")
            .and_then(|f| f.as_block())
            .and_then(|b| b.element(0))
            .and_then(|m| m.field("raw vertices").and_then(|f| f.as_block()).and_then(|b| b.element(0)))
            .expect("a raw vertex");
        assert!((raw.read_point3d("binormal").as_vector().length() - 1.0).abs() < 1e-3);
        assert!((raw.read_point3d("tangent").as_vector().length() - 1.0).abs() < 1e-3);
        let color = raw.read_point3d("vertex color");
        assert_eq!((color.x, color.y, color.z), (0.25, 0.5, 0.75));
    }

    /// Every material name resolves to a shader of its own, so no two
    /// materials merge.
    struct EveryName;
    impl ShaderResolver for EveryName {
        fn resolve(&self, name: &str) -> Option<ShaderTag> {
            Some(ShaderTag { group_tag: u32::from_be_bytes(*b"rmsh"), path: format!(r"shaders\{name}") })
        }
    }

    /// A mesh needing more parts than the schema's 255 is refused rather
    /// than written past what the game reads. Each material resolves to a
    /// shader of its own: unresolved, all 300 would merge as
    /// `shaders\invalid` into one part, as tool merges them.
    #[test]
    fn a_mesh_with_more_parts_than_the_schema_allows_is_refused() {
        let mut ass = one_oversized_object();
        let AssObjectPayload::Mesh { triangles, .. } = &mut ass.objects[0].payload else {
            panic!("the fixture is a mesh");
        };
        triangles.truncate(300);
        for (k, t) in triangles.iter_mut().enumerate() {
            t.material = k as i32;
        }
        ass.materials = (0..300)
            .map(|k| AssMaterial { name: format!("m{k}"), material_name: String::new(), bm_strings: Vec::new() })
            .collect();
        let Err(error) = structure_bsp_from_ass_resolving(
            &ass,
            Path::new("../definitions/halo3_mcc/scenario_structure_bsp.json"),
            SbspOptions::default(),
            &EveryName,
        ) else {
            panic!("300 parts in one mesh imported");
        };
        assert!(
            matches!(error, super::SbspError::TooMany { block: "render geometry/meshes/parts", count: 300, max: 255 }),
            "{error}"
        );
    }

    /// An object needing more indices than a mesh can address is refused,
    /// naming it, not split across meshes.
    #[test]
    fn an_object_over_the_index_limit_is_refused_not_split() {
        let Err(error) = structure_bsp_from_ass(
            &one_oversized_object(),
            Path::new("../definitions/halo3_mcc/scenario_structure_bsp.json"),
        ) else {
            panic!("an object over the index limit imported");
        };
        assert!(
            matches!(&error, super::SbspError::TooManyIndices { object: 0, section, indices }
                if section == "grid" && *indices > super::MAX_INDICES_PER_MESH),
            "{error}"
        );
    }

    /// An object over Halo 3 tool's 32,767-vertex section cap is refused with
    /// tool's message, naming the section and its count; the same object fits
    /// Reach, whose cap is the format's 65,535.
    #[test]
    fn an_object_over_the_halo_3_vertex_cap_is_refused_and_fits_reach() {
        let mut ass = one_oversized_object();
        let AssObjectPayload::Mesh { vertices, triangles } = &mut ass.objects[0].payload else {
            panic!("the fixture is a mesh");
        };
        let template = vertices[0].clone();
        vertices.resize(32_768, template);
        triangles.truncate(2);
        ass.instances.push(crate::ass::AssInstance {
            object_index: 0,
            name: "big_wall".into(),
            unique_id: 0,
            parent_id: -1,
            inheritance_flag: 0,
            local_rotation: crate::math::RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 1.0 },
            local_translation: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
            local_scale: 1.0,
            pivot_rotation: crate::math::RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 1.0 },
            pivot_translation: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
            pivot_scale: 1.0,
            bone_groups: Vec::new(),
        });
        let Err(error) = structure_bsp_from_ass(
            &ass,
            Path::new("../definitions/halo3_mcc/scenario_structure_bsp.json"),
        ) else {
            panic!("32,768 vertices imported for Halo 3");
        };
        assert!(
            matches!(&error, super::SbspError::TooManyVertices { object: 0, section, vertices: 32_768, max: 32_767 }
                if section == "big_wall"),
            "{error}"
        );
        assert!(
            error.to_string().contains("section 'big_wall' has too many vertices (count=32768, max=32767)"),
            "{error}"
        );
        // Named without `%`, so it is structure: a `%` instance is instanced
        // geometry, and a scene of nothing else has no cluster to import.
        structure_bsp_from_ass(&ass, Path::new("../definitions/haloreach_mcc/scenario_structure_bsp.json"))
            .expect("Reach's cap is over 32,768");
    }
}

#[cfg(test)]
mod placement_tests {
    use super::{dropped_placements_note, instance_placements, instance_world_orientations, leaf_cluster_byte, placed_copies};
    use crate::ass::{AssFile, AssInstance, AssObject, AssObjectPayload, AssTriangle, AssVertex};
    use crate::math::{RealPoint3d, RealQuaternion, RealRgbColor, RealVector3d};
    use std::collections::BTreeMap;

    /// With instancing off, an object placed three times loses two of its
    /// placements, and the report has to say so.
    #[test]
    fn placements_dropped_with_instancing_off_are_reported() {
        let mut placements: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        placements.insert(0, vec![1, 2, 3]);
        placements.insert(1, vec![4]);
        let note = dropped_placements_note(&[0, 0, 1], &placements).expect("a note");
        assert!(note.starts_with("2 placements of 1 objects"), "{note}");
        placements.insert(0, vec![1]);
        assert_eq!(dropped_placements_note(&[0, 1], &placements), None);
    }

    /// A quarter turn about +Z.
    fn quarter_turn() -> RealQuaternion {
        let h = std::f32::consts::FRAC_1_SQRT_2;
        RealQuaternion { i: 0.0, j: 0.0, k: h, w: h }
    }

    fn close(a: RealPoint3d, b: [f32; 3]) -> bool {
        (a.x - b[0]).abs() < 1e-3 && (a.y - b[1]).abs() < 1e-3 && (a.z - b[2]).abs() < 1e-3
    }

    /// Scene Root, a turned and moved frame, and a mesh under the frame
    /// with a pivot of its own. The unique ids deliberately differ from the
    /// list positions: a parent is named by its position.
    fn nested_scene() -> AssFile {
        let vertex = |x: f32, y: f32| AssVertex {
            position: RealPoint3d { x, y, z: 0.0 },
            normal: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            color: RealRgbColor { red: 1.0, green: 1.0, blue: 1.0 },
            node_set: Vec::new(),
            uvs: Vec::new(),
        };
        AssFile {
            header_tool: "test".into(),
            header_tool_version: "1".into(),
            header_user: "test".into(),
            header_machine: "test".into(),
            materials: Vec::new(),
            objects: vec![AssObject {
                xref_filepath: String::new(),
                xref_objectname: String::new(),
                payload: AssObjectPayload::Mesh {
                    vertices: vec![vertex(0.0, 0.0), vertex(1.0, 0.0), vertex(0.0, 1.0)],
                    triangles: vec![AssTriangle { material: 0, v: [0, 1, 2] }],
                },
            }],
            instances: vec![
                AssInstance {
                    object_index: -1,
                    name: "Scene Root".into(),
                    unique_id: -1,
                    parent_id: -1,
                    ..Default::default()
                },
                AssInstance {
                    object_index: -1,
                    name: "frame".into(),
                    unique_id: 70,
                    parent_id: 0,
                    local_rotation: quarter_turn(),
                    local_translation: RealPoint3d { x: 100.0, y: 0.0, z: 0.0 },
                    ..Default::default()
                },
                AssInstance {
                    object_index: 0,
                    name: "piece".into(),
                    unique_id: 0,
                    parent_id: 1,
                    local_translation: RealPoint3d { x: 10.0, y: 0.0, z: 0.0 },
                    pivot_translation: RealPoint3d { x: 0.0, y: 5.0, z: 0.0 },
                    ..Default::default()
                },
            ],
        }
    }

    /// A nested instance lands where tool puts it: the frame's orientation,
    /// then the instance's own, then its pivot.
    #[test]
    fn a_nested_instance_is_placed_through_its_parent_and_its_pivot() {
        let world = instance_world_orientations(&nested_scene());
        // (10, 0, 0) turned a quarter and moved by the frame is (100, 10, 0);
        // the pivot's (0, 5, 0), turned the same way, adds (-5, 0, 0).
        assert!(close(world[2].translation, [95.0, 10.0, 0.0]), "{:?}", world[2].translation);
        let q = world[2].rotation;
        assert!((q.k - quarter_turn().k).abs() < 1e-5 && (q.w - quarter_turn().w).abs() < 1e-5, "{q:?}");
    }

    /// A pivot moves only its own instance's geometry; children chain from
    /// the unpivoted orientation.
    #[test]
    fn a_pivot_does_not_carry_on_to_the_children() {
        let mut ass = nested_scene();
        ass.instances[1].pivot_translation = RealPoint3d { x: 0.0, y: 0.0, z: 1000.0 };
        let world = instance_world_orientations(&ass);
        assert!(close(world[1].translation, [100.0, 0.0, 1000.0]), "{:?}", world[1].translation);
        assert!(close(world[2].translation, [95.0, 10.0, 0.0]), "{:?}", world[2].translation);
    }

    /// A loop of parents still resolves, each loop taken as rooted where
    /// the walk met it, rather than recursing forever.
    #[test]
    fn a_loop_of_parents_does_not_hang() {
        let mut ass = nested_scene();
        ass.instances[1].parent_id = 2;
        assert_eq!(instance_world_orientations(&ass).len(), 3);
    }

    /// A portal or collision mesh is moved by its instance chain, as a
    /// render mesh is, rather than used where it was authored.
    #[test]
    fn portal_and_collision_meshes_are_placed_by_their_instances() {
        let ass = nested_scene();
        let world = instance_world_orientations(&ass);
        let placements = instance_placements(&ass);
        let copies = placed_copies(&ass, &[0], &placements, &world);
        assert_eq!(copies.len(), 1);
        // The authored origin corner lands on the instance's world position.
        assert!(close(copies[0].0[0].position, [95.0, 10.0, 0.0]), "{:?}", copies[0].0[0].position);
        // (1, 0, 0) turns a quarter onto +Y.
        assert!(close(copies[0].0[1].position, [95.0, 11.0, 0.0]), "{:?}", copies[0].0[1].position);
    }

    /// The game reads a leaf's cluster byte unsigned, so cluster 143 is
    /// stored as -113 and reads back as 143.
    #[test]
    fn a_leaf_names_a_cluster_past_127_by_its_unsigned_bits() {
        assert_eq!(leaf_cluster_byte(143), -113);
        assert_eq!(leaf_cluster_byte(143) as u8, 143);
        assert_eq!(leaf_cluster_byte(5), 5);
    }

    /// A shipped level with more than 128 clusters: read unsigned, its
    /// leaves name every cluster and nothing past the last.
    #[test]
    fn shipped_leaves_name_clusters_past_127_as_unsigned_bytes() {
        let Some(root) = std::env::var_os("BLAM_TEST_ODSTEK").map(std::path::PathBuf::from) else {
            eprintln!("skipping shipped_leaves_name_clusters_past_127_as_unsigned_bytes: set BLAM_TEST_ODSTEK");
            return;
        };
        let tags = if root.join("tags").is_dir() { root.join("tags") } else { root };
        let path = tags.join("levels/atlas/l200/l200_040.scenario_structure_bsp");
        let tag = crate::TagFile::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let root = tag.root();
        let clusters = root.field("clusters").and_then(|f| f.as_block()).expect("clusters").len();
        assert!(clusters > 128, "l200_040 has {clusters} clusters");
        let leaves = root.field("leaves").and_then(|f| f.as_block()).expect("leaves");
        let mut named = std::collections::BTreeSet::new();
        for i in 0..leaves.len() {
            let byte = leaves.element(i).and_then(|l| l.read_int_any("cluster")).expect("leaf cluster");
            named.insert(byte as i8 as u8 as usize);
        }
        assert_eq!(named.len(), clusters);
        assert_eq!(named.last().copied(), Some(clusters - 1));
    }
}

#[cfg(test)]
mod grid_tests {
    use super::{fold_identical_definitions, portal_boundary, ring_normal, Grid, MeshRef, Placement};
    use crate::ass::{AssTriangle, AssVertex};
    use crate::math::{RealPoint3d, RealRgbColor, RealVector3d};

    fn corner(x: f32, z: f32) -> AssVertex {
        AssVertex {
            position: RealPoint3d { x, y: 0.0, z },
            normal: RealVector3d { i: 0.0, j: -1.0, k: 0.0 },
            color: RealRgbColor { red: 1.0, green: 1.0, blue: 1.0 },
            node_set: Vec::new(),
            uvs: Vec::new(),
        }
    }

    /// A quad split on its 1-3 diagonal walks its boundary, not the
    /// bow-tie its corners' first-appearance order makes.
    #[test]
    fn a_portal_quad_split_on_the_other_diagonal_rings_along_its_boundary() {
        let verts = [corner(0.0, 0.0), corner(1.0, 0.0), corner(1.0, 1.0), corner(0.0, 1.0)];
        let tris = [
            AssTriangle { material: 0, v: [0, 1, 3] },
            AssTriangle { material: 0, v: [1, 2, 3] },
        ];
        assert_eq!(portal_boundary(&verts, &tris), Some(vec![0, 1, 2, 3]));
        // A fan from corner 0 keeps the order it always had.
        let fan = [
            AssTriangle { material: 0, v: [0, 1, 2] },
            AssTriangle { material: 0, v: [0, 2, 3] },
        ];
        assert_eq!(portal_boundary(&verts, &fan), Some(vec![0, 1, 2, 3]));
    }

    /// Triangles that do not share their vertices still make one ring of
    /// four corners, not six.
    #[test]
    fn a_portal_with_unshared_vertices_welds_its_corners_before_the_walk() {
        let verts = [
            corner(0.0, 0.0),
            corner(1.0, 0.0),
            corner(1.0, 1.0),
            corner(0.0, 0.0),
            corner(1.0, 1.0),
            corner(0.0, 1.0),
        ];
        let tris = [
            AssTriangle { material: 0, v: [0, 1, 2] },
            AssTriangle { material: 0, v: [3, 4, 5] },
        ];
        assert_eq!(portal_boundary(&verts, &tris), Some(vec![0, 1, 2, 5]));
    }

    /// Identical definitions fold into one, the dropped one's mesh leaves the
    /// mesh list, and every survivor's mesh index is renumbered; a definition
    /// that differs only in its UVs is not folded.
    #[test]
    fn folded_definitions_leave_no_mesh_nothing_names() {
        let quad = vec![corner(0.0, 0.0), corner(1.0, 0.0), corner(1.0, 1.0)];
        let mut moved_uvs = quad.clone();
        moved_uvs[0].uvs = vec![RealPoint3d { x: 0.5, y: 0.0, z: 0.0 }];
        let tris = vec![AssTriangle { material: 0, v: [0, 1, 2] }];
        let world = vec![corner(9.0, 9.0), corner(8.0, 9.0), corner(8.0, 8.0)];
        let mesh = |object: usize, mesh: usize, verts| MeshRef { object, mesh, verts, tris: &tris };
        // Mesh 0 is a cluster; 1 and 2 are identical definitions; 3 has other UVs.
        let meshes = vec![mesh(0, 0, &world), mesh(1, 1, &quad), mesh(2, 2, &quad), mesh(3, 3, &moved_uvs)];
        let folded = fold_identical_definitions(
            meshes.clone(),
            vec![meshes[0]],
            vec![meshes[1], meshes[2], meshes[3]],
        );
        assert_eq!(folded.alias.into_iter().collect::<Vec<_>>(), vec![(2, 1)]);
        let listed: Vec<(usize, usize)> = folded.meshes.iter().map(|m| (m.object, m.mesh)).collect();
        assert_eq!(listed, vec![(0, 0), (1, 1), (3, 2)]);
        let named: Vec<(usize, usize)> = folded
            .clusters
            .iter()
            .chain(&folded.definitions)
            .map(|m| (m.object, m.mesh))
            .collect();
        assert_eq!(named, listed, "every mesh is named once, by the index it now has");
    }

    /// The box filter never turns away a segment that crosses the ring, and
    /// turns away one that passes well clear of it.
    #[test]
    fn a_segment_through_a_ring_meets_its_box_and_one_far_off_does_not() {
        use super::{ring_box, segment_crosses_ring, segment_meets_box};
        let ring = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]];
        let n = [0.0, 1.0, 0.0];
        let bounds = ring_box(&ring);
        let (a, b) = ([0.5, -1.0, 0.5], [0.5, 1.0, 0.5]);
        assert!(segment_crosses_ring(a, b, &ring, n));
        assert!(segment_meets_box(a, b, &bounds));
        assert!(!segment_meets_box([5.0, -1.0, 5.0], [5.0, 1.0, 5.0], &bounds));
    }

    /// Two separate triangles are two loops, which no single ring can be.
    #[test]
    fn a_portal_of_two_pieces_has_no_ring() {
        let verts = [
            corner(0.0, 0.0),
            corner(1.0, 0.0),
            corner(1.0, 1.0),
            corner(5.0, 0.0),
            corner(6.0, 0.0),
            corner(6.0, 1.0),
        ];
        let tris = [
            AssTriangle { material: 0, v: [0, 1, 2] },
            AssTriangle { material: 0, v: [3, 4, 5] },
        ];
        assert_eq!(portal_boundary(&verts, &tris), None);
    }

    /// A mirrored placement reverses its triangles' winding, so the copy is
    /// not inside out; an ordinary one keeps it.
    #[test]
    fn a_mirrored_placement_reverses_the_winding() {
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let tris = [AssTriangle { material: 2, v: [0, 1, 2] }];
        let mirror = Placement { rotation: identity, translation: [0.0; 3], scale: -1.0 };
        let placed = mirror.place_triangles(&tris);
        assert_eq!((placed[0].material, placed[0].v), (2, [0, 2, 1]));
        let plain = Placement { rotation: identity, translation: [0.0; 3], scale: 2.0 };
        assert_eq!(plain.place_triangles(&tris)[0].v, [0, 1, 2]);
    }

    /// A cluster found first in a near shell's far corner must not hide a
    /// nearer one a few shells out along an axis.
    #[test]
    fn the_nearest_cluster_wins_over_the_first_one_found() {
        let world = [[0.0, 64.0], [0.0, 64.0], [0.0, 64.0]];
        // Cluster 0 sits diagonally in the next cell, about 3.45 away;
        // cluster 1 is three cells along x, 2.5 away.
        let points = vec![vec![[11.99, 11.99, 11.99]], vec![[7.5, 10.0, 10.0]]];
        let grid = Grid::build(&points, world);
        assert_eq!(grid.nearest(&points, [10.0, 10.0, 10.0]), 1);
    }

    /// A collinear ring has no plane, rather than a made-up horizontal one.
    #[test]
    fn a_collinear_ring_has_no_normal() {
        let p = |x: f32| RealPoint3d { x, y: 2.0 * x, z: 0.5 };
        assert_eq!(ring_normal(&[p(0.0), p(1.0), p(2.0), p(3.0)]), None);
        let square = [
            RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
            RealPoint3d { x: 1.0, y: 0.0, z: 0.0 },
            RealPoint3d { x: 1.0, y: 0.0, z: 1.0 },
        ];
        let n = ring_normal(&square).expect("a plane");
        assert!((n[1] + 1.0).abs() < 1e-6, "{n:?}");
    }
}

#[cfg(test)]
mod collision_material_tests {
    use super::{material_collides, material_symbols};
    use crate::ass::AssMaterial;

    fn material(name: &str, flags: &str) -> AssMaterial {
        AssMaterial { name: name.into(), material_name: String::new(), bm_strings: vec![format!("BM_FLAGS {flags}")] }
    }

    /// `BM_FLAGS` sets the symbol bits tool's switch maps it to: docks'
    /// "RO precise" row is `!` and `)`, and characters 18-21 skip bit 18
    /// and put the last one on bit 23.
    #[test]
    fn bm_flags_set_the_symbols_tool_reads() {
        assert_eq!(
            material_symbols(&material("docks metal_grooved_guide_rail", "0001000000000100000000")),
            (1 << 3) | (1 << 13)
        );
        let tail = format!("{}1001", "0".repeat(18));
        assert_eq!(material_symbols(&material("m", &tail)), (1 << 19) | (1 << 23));
        // The name's own symbol runs count too.
        assert_eq!(material_symbols(&material("rail!", "")), 1 << 3);
    }

    /// Render-only (`!`, from the name or `BM_FLAGS`) and the marker types
    /// add nothing to the structure collision; sky and collision-only
    /// geometry do.
    #[test]
    fn render_only_and_marker_materials_do_not_collide() {
        assert!(!material_collides(&material("docks metal_grooved_guide_rail", "0001000000000100000000")));
        assert!(material_collides(&material("docks coorigated_generic", "0000000000000000000000")));
        assert!(!material_collides(&material("rail!", "")));
        assert!(!material_collides(&material("lightmap only", "0000000000001000000000")));
        assert!(!material_collides(&material("+portal", "")));
        assert!(!material_collides(&material("+weatherpoly", "")));
        assert!(material_collides(&material("+sky", "0001000000000000000000")));
        assert!(material_collides(&material("@collision_only", "")));
    }
}
