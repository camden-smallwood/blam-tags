//! CE's environment surface flags and dynamic triangle list. The editor
//! keeps cluster meshes for its tree, picking and per-instance filtering.
//! The colour passes share one visible index run per material instead.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use blam_sim::structures::structures_halo1::Halo1SurfaceVisibility;
use blam_tags::math::real_math::Aabb;
use crate::render::render_mesh::{MeshDesc, PartKind};
use crate::render::render_scene::Scene;
use crate::render::render_visibility::VisibleSet;
use crate::render_methods::render_method_submit::MaterialId;
use super::CeLevelPart;
use super::receivers::ReceiverMesh;

pub(crate) fn surface_flags(
    assembly: &blam_sim::scenario::scenario_level_assembly_halo1::Halo1LevelAssembly,
    visibility: &crate::render::render_visibility::CeVisibility,
) -> Vec<Vec<bool>> {
    let mut flags = Vec::new();
    for bsp in &assembly.bsps {
        let index = usize::from(bsp.index);
        if flags.len() <= index {
            flags.resize_with(index + 1, Vec::new);
        }
        flags[index] = bsp_surface_flags(&bsp.surface_visibility, bsp.index, visibility);
    }
    flags
}

fn bsp_surface_flags(
    data: &Halo1SurfaceVisibility,
    bsp: u8,
    visibility: &crate::render::render_visibility::CeVisibility,
) -> Vec<bool> {
    let mut selected = vec![false; data.surface_count];
    for hit in visibility.clusters.iter().filter(|hit| hit.cluster.bsp == bsp) {
        let cluster = usize::from(hit.cluster.cluster);
        if let Some(legacy) = &data.legacy_surfaces {
            let Some(surfaces) = legacy.get(cluster) else { continue };
            for surface in surfaces {
                if let Some(flag) = selected.get_mut(surface.surface_id as usize)
                    && !*flag && hit.triangle_visible(&surface.corners)
                {
                    *flag = true;
                }
            }
        } else if let Some(subclusters) = data.subclusters.get(cluster) {
            for sub in subclusters {
                if hit.cube_visible(&Aabb { min: sub.lower, max: sub.upper }) {
                    for &surface in &sub.surface_ids {
                        if let Some(flag) = selected.get_mut(surface as usize) {
                            *flag = true;
                        }
                    }
                }
            }
        }
    }
    selected
}

#[derive(Debug)]
struct Triangle {
    surface: u32,
    instance: u32,
    part: u32,
    indices: [u32; 3],
}

#[derive(Debug)]
struct Material {
    bsp: u8,
    kind: PartKind,
    triangles: Vec<Triangle>,
    spans: Vec<Range<usize>>,
}

impl Material {
    fn sort_triangles(&mut self) {
        self.triangles.sort_unstable_by_key(|t| t.surface);
        let mut start = 0;
        // Group only adjacent triangles. One part may appear again after
        // another part in the original surface order.
        for span in self.triangles.chunk_by(|a, b| (a.instance, a.part) == (b.instance, b.part)) {
            let end = start + span.len();
            self.spans.push(start..end);
            start = end;
        }
    }
}

#[derive(Debug)]
struct ReceiverTriangle {
    material: MaterialId,
    indices: [u32; 3],
}

#[derive(Debug)]
pub(crate) struct SurfaceGeometry {
    water: std::collections::HashSet<u32>,
    vertices: [Option<MeshDesc>; 2],
    materials: Vec<Option<Material>>,
    instance_count: usize,
    receiver_triangles: HashMap<(u8, u32), ReceiverTriangle>,
}

impl SurfaceGeometry {
    pub(crate) fn build(part: &CeLevelPart, number: impl Fn(u8, u16, usize) -> Option<u32>) -> Option<Self> {
        let mut vertices: [Vec<u8>; 2] = Default::default();
        let mut geometry = Self {
            water: part.water_materials.clone(),
            vertices: [None, None],
            materials: std::iter::repeat_with(|| None).take(part.scene.materials.len()).collect(),
            instance_count: part.source_triangles.len(),
            receiver_triangles: HashMap::new(),
        };
        for (i, starts) in part.source_triangles.iter().enumerate() {
            let mesh = part.scene.instances[i].mesh.0 as usize;
            let (bsp, original) = part.meshes[mesh];
            let desc = &part.scene.meshes[mesh].desc;
            let slot = usize::from(desc.parts.first()?.kind == PartKind::Transparent);
            let data = &mut vertices[slot];
            let base = u32::try_from(data.len() / desc.layout.stride as usize).ok()?;
            data.extend_from_slice(&desc.vertices);
            geometry.vertices[slot].get_or_insert_with(|| MeshDesc {
                layout: desc.layout.clone(), vertices: Arc::from([]), indices: Arc::from([]),
                parts: Vec::new(), streams: Vec::new(), bounds: part.scene.bounds,
            });
            for (p, (&start, range)) in starts.iter().zip(&desc.parts).enumerate() {
                let material = geometry.materials[range.material.0 as usize].get_or_insert_with(|| Material {
                    bsp, kind: range.kind, triangles: Vec::new(), spans: Vec::new(),
                });
                let first = range.index_start as usize;
                let indices = desc.indices.get(first..first + range.index_count as usize)?;
                for (k, triangle) in indices.as_chunks::<3>().0.iter().enumerate() {
                    let surface = number(bsp, original, start + k)?;
                    let indices = triangle.map(|v| base + v);
                    if range.kind == PartKind::Opaque {
                        geometry.receiver_triangles.insert((bsp, surface), ReceiverTriangle { material: range.material, indices });
                    }
                    material.triangles.push(Triangle {
                        surface, instance: i as u32, part: p as u32, indices,
                    });
                }
            }
        }
        for (slot, data) in geometry.vertices.iter_mut().zip(vertices) {
            if let Some(desc) = slot {
                desc.vertices = data.into();
            }
        }
        for material in geometry.materials.iter_mut().flatten() {
            material.sort_triangles();
        }
        Some(geometry)
    }

    pub(crate) fn opaque_materials(&self) -> impl Iterator<Item = MaterialId> + '_ {
        self.materials.iter().enumerate().filter_map(|(index, material)| {
            (material.as_ref()?.kind == PartKind::Opaque).then_some(MaterialId(index as u32))
        })
    }

    pub(crate) fn opaque_vertices(&self) -> Option<&MeshDesc> {
        self.vertices[0].as_ref()
    }
}

/// Immutable for a submitted view. Stage copies share the snapshot even
/// when another viewport updates the same level before submission.
pub struct SurfaceView {
    pub(crate) geometry: Arc<SurfaceGeometry>,
    pub(crate) flags: Option<Arc<Vec<Vec<bool>>>>,
}

impl std::fmt::Debug for SurfaceView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SurfaceView")
            .field("instances", &self.geometry.instance_count)
            .field("materials", &self.geometry.materials.len())
            .field("walked", &self.flags.is_some())
            .finish()
    }
}

/// Ordered receiver indices for one view and stage. Each light or caster
/// adds its own independently capped gather.
#[derive(Default)]
pub struct ReceiverView {
    parts: std::collections::BTreeMap<(u32, u32), Vec<u32>>,
}

impl std::fmt::Debug for ReceiverView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReceiverView").field("parts", &self.parts.len()).finish()
    }
}

impl ReceiverView {
    /// One triangle for each of `parts` (instance, part): enough for a frame
    /// that only asks for their resources, whatever the parts' lights reach.
    pub(crate) fn requests(parts: impl IntoIterator<Item = (u32, u32)>) -> Self {
        Self { parts: parts.into_iter().map(|part| (part, vec![0; 3])).collect() }
    }

    pub(crate) fn parts(&self, instance: u32) -> impl Iterator<Item = u32> + '_ {
        self.parts.range((instance, 0)..=(instance, u32::MAX)).map(|(&(_, part), _)| part)
    }

    /// The actual triangles redrawn by this stage for one receiver.
    #[cfg(any(test, feature = "test-support"))]
    pub fn triangles(&self, instance: u32) -> impl Iterator<Item = &[u32; 3]> {
        self.parts.iter().filter(move |((id, _), _)| *id == instance)
            .flat_map(|(_, indices)| indices.as_chunks::<3>().0)
    }

    /// Resolve the native list through opaque material dispatch. IDs that
    /// have no receive pass have already had their chance to fill the cap.
    pub(crate) fn add(&mut self, geometry: &SurfaceGeometry, mesh: &ReceiverMesh, bsp: u8, ids: &[u32]) -> bool {
        let mut added = false;
        for &id in ids {
            let Some(triangle) = geometry.receiver_triangles.get(&(bsp, id)) else { continue };
            let Some(part) = mesh.part(triangle.material) else { continue };
            self.parts.entry((mesh.instance, part)).or_default().extend_from_slice(&triangle.indices);
            added = true;
        }
        added
    }

    pub(crate) fn collect(&self, instance: u32, part: u32, _scene: &Scene, indices: &mut Vec<u32>) -> Option<Range<u32>> {
        let start = indices.len() as u32;
        if let Some(selected) = self.parts.get(&(instance, part)) {
            indices.extend_from_slice(selected);
        }
        Some(start..indices.len() as u32)
    }
}

pub(crate) struct Run {
    pub(crate) instance: u32,
    pub(crate) part: u32,
    pub(crate) indices: Range<u32>,
}

impl SurfaceView {
    pub(crate) fn metal_water(&self, material: u32, indices: &mut [u32]) {
        if self.geometry.water.contains(&material) && let Some(mesh) = self.vertices(PartKind::Transparent) {
            super::align_water_triangles(indices, |i| Some(crate::render::render_structure::mesh_vertex_position(mesh, i as usize)));
        }
    }

    pub(crate) fn vertices(&self, kind: PartKind) -> Option<&MeshDesc> {
        self.geometry.vertices[usize::from(kind == PartKind::Transparent)].as_ref()
    }

    pub(crate) fn collect(&self, scene: &Scene, visible: &VisibleSet, indices: &mut Vec<u32>) -> Vec<Option<Run>> {
        let mut listed = vec![false; self.geometry.instance_count];
        for &(i, _) in &visible.instances {
            if let Some(slot) = listed.get_mut(i as usize) {
                *slot = true;
            }
        }
        #[cfg(any(test, feature = "test-support"))]
        if crate::render::render::frame_caches_off("ce_parts") {
            return self.reference_runs(scene, &listed, indices);
        }
        let per_triangle = crate::render::render::frame_caches_off("campaign_ce");
        self.geometry.materials.iter().map(|material| {
            let material = material.as_ref()?;
            let flags = self.flags.as_ref().and_then(|f| f.get(material.bsp as usize)).map(Vec::as_slice);
            let start = indices.len() as u32;
            let mut first = None;
            if per_triangle {
                for t in &material.triangles {
                    if listed[t.instance as usize] && surface_selected(flags, t) && part_enabled(scene, t) {
                        first.get_or_insert(t);
                        indices.extend_from_slice(&t.indices);
                    }
                }
            } else {
                for span in &material.spans {
                    let triangles = &material.triangles[span.clone()];
                    if !listed[triangles[0].instance as usize] {
                        continue;
                    }
                    let mut selected = triangles.iter().filter(|t| surface_selected(flags, t)).peekable();
                    let Some(&part) = selected.peek() else { continue };
                    // Read the current scene so layer and part edits apply
                    // to the same immutable geometry snapshot.
                    if !part_enabled(scene, part) {
                        continue;
                    }
                    first.get_or_insert(part);
                    for t in selected {
                        indices.extend_from_slice(&t.indices);
                    }
                }
            }
            let t = first?;
            Some(Run { instance: t.instance, part: t.part, indices: start..indices.len() as u32 })
        }).collect()
    }

    /// Reference for the compact walk: reconstruct native's per-surface
    /// table, then scan accepted IDs in increasing order. The same bit set
    /// can name one triangle through more than one cluster.
    #[cfg(any(test, feature = "test-support"))]
    fn reference_runs(&self, scene: &Scene, listed: &[bool], indices: &mut Vec<u32>) -> Vec<Option<Run>> {
        self.geometry.materials.iter().map(|material| {
            let material = material.as_ref()?;
            let mut selected = std::collections::BTreeMap::new();
            for t in &material.triangles {
                let mesh = scene.instances[t.instance as usize].mesh;
                let part = &scene.meshes[mesh.0 as usize].desc.parts[t.part as usize];
                if !listed[t.instance as usize] || part.index_count == 0 {
                    continue;
                }
                if let Some(bits) = self.flags.as_ref().and_then(|all| all.get(material.bsp as usize))
                    && bits.get(t.surface as usize) == Some(&false)
                {
                    continue;
                }
                selected.insert(t.surface, t);
            }
            let first = *selected.first_key_value()?.1;
            let start = indices.len() as u32;
            indices.extend(selected.values().flat_map(|t| t.indices));
            Some(Run { instance: first.instance, part: first.part, indices: start..indices.len() as u32 })
        }).collect()
    }
}

fn surface_selected(flags: Option<&[bool]>, triangle: &Triangle) -> bool {
    flags.and_then(|bits| bits.get(triangle.surface as usize)) != Some(&false)
}

fn part_enabled(scene: &Scene, triangle: &Triangle) -> bool {
    let mesh = scene.instances[triangle.instance as usize].mesh;
    scene.meshes[mesh.0 as usize].desc.parts.get(triangle.part as usize).is_some_and(|part| part.index_count != 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::structures::structure_bsp_constants::ClusterReference;
    use blam_sim::structures::structures_halo1::{Halo1LegacySurface, Halo1Subcluster};
    use blam_sim::visibility::visibility_collection::{VisibilityRegion, VisibleCluster};
    use blam_sim::visibility::visibility_projections_and_volumes::{VisibilityProjection, VisibilityVolume};
    use blam_tags::math::{RealPoint3d, RealRectangle2d, RealVector3d};
    use crate::render::render_instance::DrawableTags;

    #[test]
    fn ce_surface_flags_use_the_reached_clusters_and_the_active_bsp_mode() {
        let projection = VisibilityProjection {
            position: RealPoint3d::default(),
            forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            tan_half: [1.0; 2],
            z_near: 1.0,
            z_far: Some(20.0),
        };
        let mut region = VisibilityRegion::default();
        region.clusters.push(VisibleCluster { cluster: ClusterReference { bsp: 3, cluster: 1 }, first_volume: 0, volume_count: 1 });
        let bounds = RealRectangle2d { x0: 0.0, x1: 0.5, y0: -0.5, y1: 0.5 };
        region.volumes.push(VisibilityVolume { frustum_bounds: bounds, ..Default::default() });
        let visibility = crate::render::render_visibility::CeVisibility::from_region(&region, &projection, 20.0);
        let triangle = |surface_id, corners| Halo1LegacySurface { surface_id, corners };
        let inside = [[10.0, -2.0, 0.0], [10.0, -3.0, 0.0], [10.0, -2.0, 1.0]];
        let beyond_side = inside.map(|[x, y, z]| [x, y - 5.0, z]);
        let beyond_far = inside.map(|[x, y, z]| [x + 11.0, y, z]);
        let boundary = inside.map(|[x, _, z]| [x, 0.0, z]);
        let crossing = [beyond_side[0], beyond_side[1], boundary[2]];
        let data = Halo1SurfaceVisibility {
            surface_count: 5,
            subclusters: vec![Vec::new(), Vec::new()],
            legacy_surfaces: Some(vec![
                vec![triangle(0, inside), triangle(4, inside)],
                vec![triangle(0, beyond_side), triangle(1, beyond_far), triangle(2, crossing), triangle(2, crossing), triangle(3, boundary)],
            ]),
            ..Default::default()
        };
        assert_eq!(bsp_surface_flags(&data, 3, &visibility), [false, true, true, true, false]);
        assert_eq!(bsp_surface_flags(&data, 0, &visibility), [false; 5]);
        assert_eq!(bsp_surface_flags(&data, 3, &Default::default()), [false; 5]);

        let subcluster = |point, surface_id| Halo1Subcluster { lower: point, upper: point, surface_ids: vec![surface_id] };
        let modern = Halo1SurfaceVisibility {
            subclusters: vec![
                vec![subcluster(inside[0], 4)],
                vec![subcluster(inside[0], 0), subcluster(beyond_side[0], 1), subcluster(beyond_far[0], 2)],
            ],
            legacy_surfaces: None,
            ..data
        };
        assert_eq!(bsp_surface_flags(&modern, 3, &visibility), [true, false, false, false, false]);
    }

    #[test]
    fn ce_surface_spans_preserve_order_and_read_current_scene_parts() {
        use crate::render::render::FRAME_PART_OFF;

        let mut scene = Scene::default();
        let mut material = Material {
            bsp: 0,
            kind: PartKind::Opaque,
            triangles: [(4, 0), (2, 1), (0, 0), (3, 0), (1, 0)].map(|(surface, instance)| Triangle {
                surface, instance, part: 0, indices: [surface, surface + 10, surface + 20],
            }).into(),
            spans: Vec::new(),
        };
        material.sort_triangles();
        let geometry = SurfaceGeometry {
            water: Default::default(),
            vertices: [Some(MeshDesc {
                layout: super::super::structure_layout(), vertices: Arc::from([]), indices: Arc::from([]),
                parts: Vec::new(), streams: Vec::new(), bounds: scene.bounds,
            }), None],
            materials: vec![Some(material)],
            instance_count: 2,
            receiver_triangles: HashMap::new(),
        };
        for _ in 0..2 {
            super::super::receivers::place(
                &mut scene, &geometry, [(MaterialId(0), MaterialId(0))], DrawableTags::STRUCTURE, 11,
            ).unwrap();
        }
        scene.meshes[0].desc.parts[0].index_count = 12;
        scene.meshes[1].desc.parts[0].index_count = 3;
        // Out-of-range flag IDs retain the existing visible fallback.
        let surface = SurfaceView { geometry: Arc::new(geometry), flags: Some(Arc::new(vec![vec![false, false, true, true]])) };
        let mut visible = VisibleSet { instances: vec![(0, 1.0), (1, 1.0)], objects: Vec::new() };
        let collect = |scene: &Scene, visible: &VisibleSet, control| {
            let previous = FRAME_PART_OFF.replace(control);
            let mut indices = vec![99];
            let runs = surface.collect(scene, visible, &mut indices);
            FRAME_PART_OFF.set(previous);
            let run = runs[0].as_ref().unwrap();
            (run.instance, run.part, run.indices.clone(), indices)
        };

        let actual = collect(&scene, &visible, None);
        assert_eq!(actual, collect(&scene, &visible, Some("campaign_ce")));
        assert_eq!(actual, (1, 0, 1..10, vec![99, 2, 12, 22, 3, 13, 23, 4, 14, 24]));

        scene.meshes[1].desc.parts[0].index_count = 0;
        let actual = collect(&scene, &visible, None);
        assert_eq!(actual, collect(&scene, &visible, Some("campaign_ce")));
        assert_eq!(actual, (0, 0, 1..7, vec![99, 3, 13, 23, 4, 14, 24]));

        scene.meshes[1].desc.parts[0].index_count = 3;
        visible.instances.remove(0);
        let actual = collect(&scene, &visible, None);
        assert_eq!(actual, collect(&scene, &visible, Some("campaign_ce")));
        assert_eq!(actual, (1, 0, 1..4, vec![99, 2, 12, 22]));
    }

    #[test]
    fn receiver_runs_preserve_original_winding_and_material_slots() {
        let mut scene = Scene::default();
        let geometry = SurfaceGeometry {
            water: Default::default(),
            vertices: [Some(MeshDesc {
                layout: super::super::structure_layout(), vertices: Arc::from([]), indices: Arc::from([]),
                parts: Vec::new(), streams: Vec::new(), bounds: scene.bounds,
            }), None],
            materials: Vec::new(),
            instance_count: 0,
            receiver_triangles: HashMap::from([
                ((0, 0), ReceiverTriangle { material: MaterialId(2), indices: [2, 1, 0] }),
                ((0, 1), ReceiverTriangle { material: MaterialId(2), indices: [0, 1, 2] }),
                ((0, 2), ReceiverTriangle { material: MaterialId(4), indices: [4, 3, 5] }),
                ((0, 3), ReceiverTriangle { material: MaterialId(5), indices: [8, 6, 7] }),
                ((1, 0), ReceiverTriangle { material: MaterialId(5), indices: [0, 0, 0] }),
            ]),
        };
        let mesh = super::super::receivers::place(
            &mut scene, &geometry,
            [(MaterialId(2), MaterialId(9)), (MaterialId(5), MaterialId(9))],
            DrawableTags::SHADOW_VOLUME, 11,
        ).unwrap();
        let mut receiver = ReceiverView::default();
        assert!(receiver.add(&geometry, &mesh, 0, &[0, 1, 2, 3]));
        let mut indices = Vec::new();
        assert_eq!(receiver.collect(mesh.instance, 0, &scene, &mut indices), Some(0..6));
        assert_eq!(receiver.collect(mesh.instance, 1, &scene, &mut indices), Some(6..9));
        assert_eq!(receiver.parts(mesh.instance).collect::<Vec<_>>(), [0, 1]);
        assert_eq!(indices, [2, 1, 0, 0, 1, 2, 8, 6, 7]);
    }
}
