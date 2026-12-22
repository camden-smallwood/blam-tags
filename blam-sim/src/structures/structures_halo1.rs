//! Halo CE structure BSPs read natively: one walk over surfaces, materials
//! and clusters ([`Halo1Walk`]), from which the structure's form and its
//! meshes are made. No Ares counterpart.
//!
//! Rules (MCC `halo1.dll`, 1-ce §2–§3):
//! - Geometry is `lightmaps[i]/materials[j]`: each material's vertex blob and
//!   its run `[surfaces, surfaces + surface count)` of the root `surfaces`
//!   (three vertex indices local to the material). Materials partition the
//!   surfaces in tag order.
//! - The game draws visible surfaces only: each visible cluster's
//!   subclusters or legacy surface lists name them (`structure_render_build_dynamic_triangles`
//!   `0x8938B0`), then for each lightmap in tag order, each material in tag
//!   order, one draw of the material's visible triangles
//!   (`structure_render_pass` `0x893EA0`). So the meshes here are one per
//!   cluster, a part per material with triangles in it, the parts in
//!   lightmap → material order within each run. The visible surfaces are one bit vector
//!   (`environment_surface_flags`), so a surface several clusters name
//!   draws once: it sits in the lowest such cluster's mesh only, after that
//!   cluster's own parts, in a run its [`SharedParts`] lists with every
//!   cluster naming it. A material's index is its place in that
//!   flattened order, which [`StructureBspModel::materials`] follows. The
//!   per-subcluster references and original mesh triangle addresses are
//!   available from [`Halo1SurfaceVisibility`].
//! - Opaque passes see only materials whose shader type is not transparent
//!   (`shader_type_is_transparent`): `shader_environment` is the opaque one.

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::render_geometry::{GeometryParams, RenderGeometry, build_render_geometry};
use blam_tags::render_model::{GeometryPartType, MeshPartFlags, MeshVertexType, RenderMeshPart};
use blam_tags::{Reads, TagLoadError, TagStruct, Want};
use blam_tags_definitions::runtime::TagReference;
use blam_tags_definitions::structures::structure_bsp_definitions::{StructureCluster, StructureMarker as MarkerRecord};

use crate::geometry::geometry_definitions_halo1::{Halo1Vertices, StructureMeshes};
use crate::geometry::render_geometry::{conversion_threads, not_usable, same_geometry};
use crate::structures::structures::{
    Halo1Structure, MeshInfo, SharedParts, StructureBspModel, StructureClusterInfo, StructureError, StructureMarker, StructureOwn, filled_block,
    int_rows, owned, read_leaves,
};
use crate::structures::structures_halo2::portal_indices;
use crate::tag_files::decode_block;
use crate::tag_files::runtime_tag::{BuildContext, Keep, RuntimeTag, layer};

const GAME: GameId = GameId::HaloCe;

mod receiver_bsp;
pub use receiver_bsp::Halo1ReceiverBsp;
mod legacy_surfaces;

/// One baked subcluster tested against its rendered cluster's clipped
/// frustum (5-ce §A.3).
#[derive(Debug, Clone, PartialEq)]
pub struct Halo1Subcluster {
    pub lower: [f32; 3],
    pub upper: [f32; 3],
    /// Indices into the BSP's root render `surfaces` block.
    pub surface_ids: Vec<u32>,
}

/// The original tag triangle corresponding to an emitted mesh triangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Halo1MeshTriangle {
    pub surface_id: u32,
    /// Zero-based triangle index within the material's tag surface run.
    pub material_triangle_ordinal: u32,
}

/// One reference from a legacy cluster surface list.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo1LegacySurface {
    pub surface_id: u32,
    /// Positions from the list's lightmap/material's compressed vertex stream.
    pub corners: [[f32; 3]; 3],
}

/// The baked inputs to Halo CE's surface selection.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo1SurfaceVisibility {
    /// Size of the root render `surfaces` block.
    pub surface_count: usize,
    /// In tag cluster order. A surface can occur in several subclusters.
    /// Cluster zero's subcluster count determines whether the engine
    /// uses this data or the legacy cluster surface lists.
    pub subclusters: Vec<Vec<Halo1Subcluster>>,
    /// In tag cluster order. Present only when cluster zero has no subclusters.
    pub legacy_surfaces: Option<Vec<Vec<Halo1LegacySurface>>>,
    /// Indexed by the mesh's number in the structure's `RenderGeometry`, then
    /// by the triangle offset in that mesh's index buffer, before any
    /// compaction. For a triangle at a part-local offset `i`, use
    /// `part.index_start / 3 + i`. Shared surfaces have one entry in
    /// the lowest cluster that names them.
    pub mesh_triangles: Vec<Vec<Halo1MeshTriangle>>,
}

impl Halo1SurfaceVisibility {
    pub(super) fn heap_bytes(&self) -> usize {
        let subclusters = self.subclusters.iter().map(|cluster| {
            size_of_val(cluster) + cluster.iter().map(|sub| size_of_val(sub) + size_of_val(&*sub.surface_ids)).sum::<usize>()
        });
        let legacy = self.legacy_surfaces.iter().flatten().map(|surfaces| size_of_val(surfaces) + size_of_val(&**surfaces));
        let triangles = self.mesh_triangles.iter().map(|triangles| size_of_val(triangles) + size_of_val(&**triangles));
        subclusters.chain(legacy).chain(triangles).sum()
    }
}

/// What reading a Halo CE BSP found, for the census.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Halo1ReadStats {
    pub materials: usize,
    /// Materials whose lightmap has a page.
    pub lit_materials: usize,
    /// Lit materials whose blob carries the lightmap stream.
    pub lit_with_lightmap_stream: usize,
    /// Materials whose blob size the game's postprocess refuses.
    pub refused_blobs: usize,
    pub surfaces: usize,
    /// Surfaces no cluster names via its active visibility data: never drawn.
    pub unowned_surfaces: usize,
    /// Extra cluster memberships: a surface two clusters name counts once
    /// here; it sits in the lower cluster's mesh only, in a
    /// [`SharedParts`] run.
    pub shared_surfaces: usize,
    /// Triangles naming a vertex missing from their material.
    pub dropped_triangles: usize,
    /// Surfaces past the last material's run ("there are more surfaces than
    /// materials that reference them").
    pub surfaces_past_materials: usize,
}

impl Halo1ReadStats {
    pub fn read(root: &TagStruct<'_>) -> Result<Self, StructureError> {
        Ok(Halo1Walk::read(root)?.stats)
    }
}

/// One material of `lightmaps[i]/materials[j]`.
struct Material<'a> {
    shader: TagReference,
    first_surface: usize,
    surface_count: usize,
    vertices: Halo1Vertices<'a>,
}

struct SurfaceFields;

impl Reads for SurfaceFields {
    const FIELDS: &'static [Want] = &[Want::new("vertices")];
}

struct CornerFields;

impl Reads for CornerFields {
    const FIELDS: &'static [Want] = &[Want::new("a")];
}

/// The rows of `subclusters[]/surface indices` and of a cluster's `surface
/// indices`.
struct SurfaceIndexFields;

impl Reads for SurfaceIndexFields {
    const FIELDS: &'static [Want] = &[Want::new("index")];
}

/// The root `surfaces`: three vertices of the surface's material.
fn read_surfaces(root: &TagStruct<'_>) -> Vec<[u16; 3]> {
    let Some(block) = filled_block(root, "surfaces") else { return Vec::new() };
    let plan = block.plan::<SurfaceFields>();
    let mut corner_plan = None;
    block
        .iter()
        .map(|surface| {
            let mut vertices = [u16::MAX; 3];
            if let Some(corners) = surface.planned(&plan, 0).and_then(|field| field.as_array()) {
                for (vertex, corner) in vertices.iter_mut().zip(corners.iter()) {
                    let plan = corner_plan.get_or_insert_with(|| corner.plan::<CornerFields>());
                    *vertex = corner.planned(plan, 0).and_then(|field| field.value()?.int_any()).map_or(u16::MAX, |v| v as u16);
                }
            }
            vertices
        })
        .collect()
}

/// Every material in lightmap → material order. `stats` counts the lit ones:
/// those whose lightmap has a page.
fn read_materials<'a>(root: &TagStruct<'a>, stats: &mut Halo1ReadStats) -> Result<Vec<Material<'a>>, StructureError> {
    let lightmaps = root.field("lightmaps").and_then(|field| field.as_block()).ok_or_else(|| StructureError::Missing("lightmaps".into()))?;
    let has_pages = root.reference("lightmap bitmaps").is_some();
    let mut materials = Vec::new();
    for lightmap in lightmaps.iter() {
        let lit = has_pages && lightmap.int_or("bitmap", -1) >= 0;
        for material in lightmap.elements("materials") {
            let whole = |name: &str| usize::try_from(material.int(name)).unwrap_or(0);
            let count = material.elements("vertex buffers").first().map_or(0, |buffer| usize::try_from(buffer.int("count")).unwrap_or(0));
            let blob = material.field("uncompressed vertices").and_then(|field| field.as_data()).unwrap_or_default();
            let vertices = Halo1Vertices::new(count, blob);
            stats.materials += 1;
            stats.refused_blobs += usize::from(vertices.is_refused());
            stats.lit_materials += usize::from(lit);
            stats.lit_with_lightmap_stream += usize::from(lit && vertices.has_lightmap());
            materials.push(Material {
                shader: material.reference("shader").map(owned).unwrap_or_default(),
                first_surface: whole("surfaces"),
                surface_count: whole("surface count"),
                vertices,
            });
        }
    }
    Ok(materials)
}

fn read_subclusters(root: &TagStruct<'_>, surface_count: usize) -> Vec<Vec<Halo1Subcluster>> {
    let subcluster = |subcluster: &TagStruct<'_>| {
        let bounds = ["world bounds x", "world bounds y", "world bounds z"].map(|name| subcluster.bounds(name));
        Halo1Subcluster {
            lower: bounds.map(|[lower, _]| lower),
            upper: bounds.map(|[_, upper]| upper),
            surface_ids: int_rows::<SurfaceIndexFields>(subcluster, "surface indices")
                .into_iter()
                .filter_map(|id| u32::try_from(id).ok())
                .filter(|&id| (id as usize) < surface_count)
                .collect(),
        }
    };
    root.elements("clusters").iter().map(|cluster| cluster.elements("subclusters").iter().map(subcluster).collect()).collect()
}

/// Surfaces of one run of parts, by material.
type MaterialSurfaces = BTreeMap<usize, Vec<usize>>;

/// The surfaces one cluster's mesh holds.
#[derive(Default)]
struct ClusterSurfaces {
    own: MaterialSurfaces,
    /// By the clusters that name them.
    shared: Vec<(Vec<u16>, MaterialSurfaces)>,
}

/// One mesh: which vertex of which material each of its vertices is.
pub(crate) struct Halo1ClusterMesh {
    pub(crate) vertices: Vec<(u16, u16)>,
    pub(crate) indices: Vec<u32>,
    pub(crate) parts: Vec<RenderMeshPart>,
    shared_parts: Vec<SharedParts>,
    triangles: Vec<Halo1MeshTriangle>,
}

/// The walk over a BSP's surfaces, materials and clusters. The structure's
/// form and its meshes both come from it, so that a mesh's triangles and
/// what [`Halo1SurfaceVisibility`] says of them agree.
pub(crate) struct Halo1Walk<'a> {
    materials: Vec<Material<'a>>,
    surfaces: Vec<[u16; 3]>,
    subclusters: Vec<Vec<Halo1Subcluster>>,
    legacy_surfaces: Option<Vec<Vec<Halo1LegacySurface>>>,
    clusters: Vec<ClusterSurfaces>,
    pub(crate) stats: Halo1ReadStats,
}

impl<'a> Halo1Walk<'a> {
    pub(crate) fn read(root: &TagStruct<'a>) -> Result<Self, StructureError> {
        let mut stats = Halo1ReadStats::default();
        let materials = read_materials(root, &mut stats)?;
        let surfaces = read_surfaces(root);
        stats.surfaces = surfaces.len();
        let subclusters = read_subclusters(root, surfaces.len());
        let legacy_surfaces = legacy_surfaces::read(root, &surfaces, &subclusters);
        let mut walk = Self { materials, surfaces, subclusters, legacy_surfaces, clusters: Vec::new(), stats };
        walk.share_out();
        Ok(walk)
    }

    pub(crate) fn cluster_count(&self) -> usize {
        self.clusters.len()
    }

    fn meshes(&self) -> Vec<Halo1ClusterMesh> {
        (0..self.cluster_count()).map(|cluster| self.cluster_mesh(cluster)).collect()
    }

    fn into_drawn_surfaces(self, meshes: Vec<Halo1ClusterMesh>) -> Halo1DrawnSurfaces {
        let mut mesh_info = Vec::with_capacity(meshes.len());
        let mut mesh_triangles = Vec::with_capacity(meshes.len());
        let mut shared_parts = Vec::with_capacity(meshes.len());
        for mesh in meshes {
            mesh_info.push(MeshInfo { vertex_type: MeshVertexType::World, part_count: mesh.parts.len() as u32, ..MeshInfo::default() });
            mesh_triangles.push(mesh.triangles);
            shared_parts.push(mesh.shared_parts);
        }
        Halo1DrawnSurfaces {
            meshes: mesh_info,
            shared_parts,
            materials: self.materials.into_iter().map(|material| material.shader).collect(),
            visibility: Arc::new(Halo1SurfaceVisibility {
                surface_count: self.surfaces.len(),
                subclusters: self.subclusters,
                legacy_surfaces: self.legacy_surfaces,
                mesh_triangles,
            }),
        }
    }

    /// The vertices of a material that [`Halo1ClusterMesh::vertices`] names.
    pub(crate) fn vertices(&self, material: u16) -> Option<&Halo1Vertices<'a>> {
        self.materials.get(usize::from(material)).map(|material| &material.vertices)
    }

    /// Gives every surface to the mesh of the one cluster that keeps it.
    fn share_out(&mut self) {
        // Surface → the clusters whose visibility lists name it. A surface on a
        // cluster boundary is named by both, and either cluster being visible
        // puts it in the frame's surface list.
        let mut owners: Vec<Vec<u16>> = vec![Vec::new(); self.surfaces.len()];
        for (ci, cluster) in self.subclusters.iter().enumerate() {
            let mut add_owner = |id: u32| {
                let Some(list) = owners.get_mut(id as usize) else { return };
                if list.last() != Some(&(ci as u16)) {
                    list.push(ci as u16);
                }
            };
            match &self.legacy_surfaces {
                Some(legacy) => legacy.get(ci).into_iter().flatten().for_each(|surface| add_owner(surface.surface_id)),
                None => cluster.iter().flat_map(|sub| sub.surface_ids.iter().copied()).for_each(add_owner),
            }
        }
        self.stats.unowned_surfaces = owners.iter().filter(|o| o.is_empty()).count();
        self.stats.shared_surfaces = owners.iter().map(|o| o.len().saturating_sub(1)).sum();
        let covered = self.materials.iter().map(|m| m.first_surface.saturating_add(m.surface_count)).max().unwrap_or(0);
        self.stats.surfaces_past_materials = self.surfaces.len().saturating_sub(covered);

        // Per cluster, per material: the triangles only it names, in surface
        // order; and per set of clusters naming the same surfaces, per
        // material, the shared ones, kept in the lowest cluster's mesh only.
        // The game draws a visible surface once however many visible clusters
        // name it (one bit per surface, `structure_render_preprocess`); a copy
        // per cluster drew a shared surface twice, its multiplying passes
        // darkening it (a30's zigzag streak).
        let mut clusters: Vec<ClusterSurfaces> = self.subclusters.iter().map(|_| ClusterSurfaces::default()).collect();
        let mut shared: BTreeMap<&[u16], MaterialSurfaces> = BTreeMap::new();
        for (mi, material) in self.materials.iter().enumerate() {
            let end = material.first_surface.saturating_add(material.surface_count).min(self.surfaces.len());
            for si in material.first_surface..end {
                let named = owners[si].as_slice();
                if named.is_empty() {
                    continue;
                }
                if self.surfaces[si].iter().any(|&vertex| usize::from(vertex) >= material.vertices.len()) {
                    self.stats.dropped_triangles += 1;
                    continue;
                }
                let list = match named {
                    [cluster] => &mut clusters[usize::from(*cluster)].own,
                    _ => shared.entry(named).or_default(),
                };
                list.entry(mi).or_default().push(si);
            }
        }
        for (set, surfaces) in shared {
            clusters[usize::from(set[0])].shared.push((set.to_vec(), surfaces));
        }
        self.clusters = clusters;
    }

    /// The mesh of cluster `cluster`: its own surfaces, then each run it keeps
    /// for several; a part for each material in a run. Vertices stand in the
    /// order they are first used.
    pub(crate) fn cluster_mesh(&self, cluster: usize) -> Halo1ClusterMesh {
        let mut mesh =
            Halo1ClusterMesh { vertices: Vec::new(), indices: Vec::new(), parts: Vec::new(), shared_parts: Vec::new(), triangles: Vec::new() };
        let Some(cluster) = self.clusters.get(cluster) else { return mesh };
        let mut places = BTreeMap::new();
        self.append(&cluster.own, &mut places, &mut mesh);
        for (set, surfaces) in &cluster.shared {
            let first = mesh.parts.len() as u16;
            self.append(surfaces, &mut places, &mut mesh);
            mesh.shared_parts.push(SharedParts { parts: first..mesh.parts.len() as u16, clusters: set.clone() });
        }
        mesh
    }

    /// `places`: by material, each of its vertices' place in the mesh.
    fn append(&self, surfaces: &MaterialSurfaces, places: &mut BTreeMap<usize, Vec<u32>>, mesh: &mut Halo1ClusterMesh) {
        for (&mi, list) in surfaces {
            let material = &self.materials[mi];
            let places = places.entry(mi).or_insert_with(|| vec![u32::MAX; material.vertices.len()]);
            let index_start = mesh.indices.len() as u32;
            for &si in list {
                for vertex in self.surfaces[si] {
                    let place = &mut places[usize::from(vertex)];
                    if *place == u32::MAX {
                        *place = mesh.vertices.len() as u32;
                        mesh.vertices.push((mi as u16, vertex));
                    }
                    mesh.indices.push(*place);
                }
                mesh.triangles.push(Halo1MeshTriangle { surface_id: si as u32, material_triangle_ordinal: (si - material.first_surface) as u32 });
            }
            let transparent = material.shader.group != Some(u32::from_be_bytes(*b"senv"));
            mesh.parts.push(RenderMeshPart {
                material_index: mi as u16,
                index_start,
                index_count: mesh.indices.len() as u32 - index_start,
                part_type: if transparent { GeometryPartType::Transparent } else { GeometryPartType::OpaqueShadowCasting },
                sort_position: None,
                flags: MeshPartFlags { transparent, ..MeshPartFlags::default() },
            });
        }
    }
}

#[derive(Debug, PartialEq)]
struct Halo1DrawnSurfaces {
    meshes: Vec<MeshInfo>,
    shared_parts: Vec<Vec<SharedParts>>,
    materials: Vec<TagReference>,
    visibility: Arc<Halo1SurfaceVisibility>,
}

/// The two runtime forms read the same CE surface walk. Triangle addresses in
/// the visibility form must agree with the packed draw indices.
#[derive(Debug)]
pub(crate) struct Halo1DrawnBsp {
    pub(crate) geometry: RenderGeometry,
    surfaces: Halo1DrawnSurfaces,
}

impl RuntimeTag for Halo1DrawnBsp {
    type Params = ();
    const LAYER: u8 = layer::GEOMETRY - 1;
    const KEEP: Keep = Keep::WhileHeld;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        let tag = cx.own_raw()?;
        let walk = Halo1Walk::read(&tag.root()).map_err(|error| not_usable(cx, error.to_string()))?;
        let meshes = walk.meshes();
        let reader = StructureMeshes { walk: &walk, meshes: &meshes };
        let params = GeometryParams::level();
        let threads = conversion_threads(cx, &reader, &params);
        let geometry = build_render_geometry(&reader, &params, threads, &|note| cx.note(note))?;
        Ok(Self { geometry, surfaces: walk.into_drawn_surfaces(meshes) })
    }

    fn heap_bytes(&self) -> usize {
        self.geometry.heap_bytes()
            + self.surfaces.visibility.heap_bytes()
            + size_of_val(&*self.surfaces.meshes)
            + size_of_val(&*self.surfaces.materials)
            + self.surfaces.shared_parts.iter().flatten().map(|part| size_of_val(part) + size_of_val(&*part.clusters)).sum::<usize>()
    }

    fn same(&self, old: &Self) -> bool {
        same_geometry(&self.geometry, &old.geometry) && self.surfaces == old.surfaces
    }
}

/// A Halo CE structure BSP. Its lightmap is a form of its own
/// (`LightmapBsp`), its [`Halo1Structure::receivers`] want the collision.
pub(super) fn structure_bsp_read_halo1(root: &TagStruct<'_>, drawn: Option<Arc<Halo1DrawnBsp>>) -> Result<StructureBspModel, StructureError> {
    let surfaces;
    let data = match &drawn {
        Some(drawn) => &drawn.surfaces,
        None => {
            let walk = Halo1Walk::read(root)?;
            let meshes = walk.meshes();
            surfaces = walk.into_drawn_surfaces(meshes);
            &surfaces
        }
    };
    let (cluster_records, _) = decode_block::<StructureCluster>(*root, "clusters", GAME);
    let cluster_rows = root.elements("clusters");
    let mut clusters = Vec::with_capacity(data.meshes.len());
    for (ci, (record, row)) in cluster_records.iter().zip(&cluster_rows).enumerate() {
        clusters.push(StructureClusterInfo {
            mesh: Some(ci as u16),
            portals: portal_indices(row),
            sky: record.sky.filter(|&s| s >= 0),
            weather: record.weather.and_then(|w| w.index).map(|w| w as i16),
            shared_parts: data.shared_parts.get(ci).cloned().unwrap_or_default(),
            ..StructureClusterInfo::default()
        });
    }
    let (marker_records, _) = decode_block::<MarkerRecord>(*root, "markers", GAME);
    let markers = marker_records
        .into_iter()
        .map(|m| StructureMarker { name: m.name.unwrap_or_default(), rotation: m.rotation, position: m.position, marker_type: None, parameter: String::new() })
        .collect();
    Ok(StructureBspModel {
        materials: data.materials.clone(),
        leaves: read_leaves(root),
        markers,
        has_render_geometry: data.meshes.iter().any(|mesh| mesh.part_count > 0),
        meshes: data.meshes.clone(),
        own: StructureOwn::Halo1(Halo1Structure {
            visibility: Arc::clone(&data.visibility),
            receivers: Arc::default(),
            lightmap: root.reference("lightmap bitmaps").map(owned),
            _drawn: drawn,
        }),
        clusters,
        ..StructureBspModel::empty(GAME, 0)
    })
}

/// Whether a triangle's bounds meet the sphere at `center` of `radius`.
pub fn meets_sphere(corners: &[[f32; 3]; 3], center: [f32; 3], radius: f32) -> bool {
    let mut d2 = 0.0;
    for k in 0..3 {
        let lo = corners.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
        let hi = corners.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
        let d = if center[k] < lo { lo - center[k] } else if center[k] > hi { center[k] - hi } else { 0.0 };
        d2 += d * d;
    }
    d2 <= radius * radius
}

/// Whether a triangle's bounds, in the frame of `axes` round `origin`, meet
/// the box `lower..=upper` along each axis.
pub fn meets_box(corners: &[[f32; 3]; 3], origin: [f32; 3], axes: &[[f32; 3]; 3], lower: [f32; 3], upper: [f32; 3]) -> bool {
    (0..3).all(|k| {
        let along = corners.map(|p| (p[0] - origin[0]) * axes[k][0] + (p[1] - origin[1]) * axes[k][1] + (p[2] - origin[2]) * axes[k][2]);
        let lo = along.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = along.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        hi >= lower[k] && lo <= upper[k]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A triangle beside the sphere meets it; one past its reach does not.
    #[test]
    fn triangles_meet_a_sphere_by_their_bounds() {
        let near = [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]];
        assert!(meets_sphere(&near, [0.0; 3], 1.5));
        assert!(!meets_sphere(&near, [0.0; 3], 0.5), "the control: out of reach");
    }

    /// The box test reads the triangle in the box's own frame.
    #[test]
    fn triangles_meet_a_box_in_its_frame() {
        let axes = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]];
        let floor = [[0.0, 0.0, -1.0], [0.2, 0.0, -1.0], [0.0, 0.2, -1.0]];
        // One unit below: along the third axis (down) it is +1.
        assert!(meets_box(&floor, [0.0; 3], &axes, [-0.5, -0.5, -0.25], [0.5, 0.5, 2.0]));
        assert!(!meets_box(&floor, [0.0; 3], &axes, [-0.5, -0.5, -0.25], [0.5, 0.5, 0.5]), "the control: past the box's end");
    }
}
