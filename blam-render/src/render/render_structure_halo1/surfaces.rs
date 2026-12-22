//! Visible surface lists. All their indices are relative to the shared
//! vertex ranges of the scene's structure meshes.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, PoisonError};

use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::cluster_partitions::{engine_point, structure_clusters_in_sphere};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structures::StructureOwn;
use blam_sim::structures::structures_halo1::{Halo1ReceiverBsp, Halo1SurfaceVisibility};
use blam_sim::visibility::visibility_collection::PortalGraph;
use blam_sim::visibility::visibility_portal_traversal_halo1::CeVisibility;
use blam_tags::math::real_math::Aabb;

use crate::render::render_mesh::PartKind;
use crate::render::render_scene::Scene;
use crate::render::render_stages::{DrawOverrides, ViewIndices};
use crate::render::render_structure::StructureLayer;
use crate::render_methods::dressed::Dressed;
use crate::render_methods::render_method_submit::{EntryName, VertexKind, next_revision};

use super::bindings::LightRows;
use super::receiver_surfaces::{MAX_SURFACES, ReceiverGather, ReceiverVolume, traverse_clusters};
use super::receivers::ReceiverRuns;
pub use super::receivers::ReceiverIndices;
use super::{DIFFUSE, FOG, IMMEDIATE, LIGHTMAP, MIRROR, MIRROR_GLASS, REFLECTION, REFLECTION_MASK, TRANSPARENT, TRANSPARENT_WATER};

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SurfaceFlags(pub Vec<Vec<bool>>);

impl SurfaceFlags {
    pub fn of(level: &Level, seen: &CeVisibility) -> Self {
        let mut flags = Vec::new();
        for bsp in &level.bsps {
            let StructureOwn::Halo1(data) = &bsp.structure.own else { continue };
            let index = usize::from(bsp.index);
            if flags.len() <= index {
                flags.resize_with(index + 1, Vec::new);
            }
            flags[index] = bsp_surface_flags(&data.visibility, bsp.index, seen);
        }
        Self(flags)
    }

    fn bits(&self, bsp: BspIndex) -> Option<&[bool]> {
        self.0.get(usize::from(bsp)).map(Vec::as_slice).filter(|bits| !bits.is_empty())
    }
}

fn bsp_surface_flags(data: &Halo1SurfaceVisibility, bsp: BspIndex, visibility: &CeVisibility) -> Vec<bool> {
    let mut selected = vec![false; data.surface_count];
    for hit in visibility.clusters.iter().filter(|hit| hit.cluster.bsp == bsp) {
        let cluster = usize::from(hit.cluster.cluster);
        if let Some(legacy) = &data.legacy_surfaces {
            for surface in legacy.get(cluster).into_iter().flatten() {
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

const ENTRIES: [EntryName; 10] = [LIGHTMAP, DIFFUSE, REFLECTION_MASK, REFLECTION, MIRROR, FOG, IMMEDIATE, TRANSPARENT_WATER, TRANSPARENT, MIRROR_GLASS];
const IMMEDIATE_INDEX: usize = 6;
const TRANSPARENT_INDEX: usize = 8;
const MIRROR_GLASS_INDEX: usize = 9;

#[derive(Clone, Copy, Debug)]
struct Triangle {
    surface: u32,
    indices: [u32; 3],
}

#[derive(Debug)]
struct Run {
    bsp: BspIndex,
    slot: u32,
    part: u16,
    material: u16,
    triangles: Arc<[Triangle]>,
    entries: [bool; ENTRIES.len()],
    transparent: bool,
    light: Option<LightRows>,
    glass_rows: Option<Arc<[[f32; 4]]>>,
    glass: bool,
}

#[derive(Debug)]
struct BspReceivers {
    bsp: BspIndex,
    data: Arc<Halo1SurfaceVisibility>,
    collision: Arc<Halo1ReceiverBsp>,
    triangles: Vec<[u32; 2]>,
}

/// Kept per world. A triangle stores indices into the source mesh's vertex
/// range; no vertex buffer is built again for the draw or for its receivers.
#[derive(Debug)]
pub struct SurfaceGeometry {
    revision: u64,
    runs: Vec<Run>,
    bsps: Vec<BspReceivers>,
    portals: Arc<PortalGraph>,
}

impl SurfaceGeometry {
    pub fn of(level: &Level, scene: &Scene, structure: &StructureLayer) -> Self {
        let mut runs = Vec::new();
        let mut shared = HashMap::new();
        for (slot, row) in scene.instances.iter().take(structure.origins.instances.len()).enumerate() {
            let Some(origin) = structure.origins.meshes.get(row.mesh.0 as usize) else { continue };
            let Some(bsp) = level.bsp(origin.bsp) else { continue };
            let StructureOwn::Halo1(data) = &bsp.structure.own else { continue };
            let Some(numbers) = data.visibility.mesh_triangles.get(usize::from(origin.mesh)) else { continue };
            let Some(mesh) = scene.meshes.get(row.mesh.0 as usize).map(|mesh| &mesh.desc) else { continue };
            for (part, range) in mesh.parts.iter().enumerate() {
                let Some(Some((_, material))) = structure.origins.materials.get(range.material.0 as usize) else { continue };
                let Some(drawn) = scene.materials.get(range.material.0 as usize) else { continue };
                let facts = bsp.structure.parts.palettes.halo1.as_ref().and_then(|env| env.materials.get(usize::from(*material)));
                let group = bsp.structure.materials.get(usize::from(*material)).and_then(|shader| shader.group).map(u32::to_be_bytes);
                let entries = ENTRIES.map(|entry| drawn.passes.pass(entry, VertexKind::World).is_some());
                let first = range.index_start / 3;
                let end = first.saturating_add(range.index_count / 3);
                let key = (bsp.index, origin.mesh, mesh.indices.buffer.id(), mesh.indices.first, first, end);
                let triangles: &Arc<[Triangle]> = shared.entry(key).or_insert_with(|| {
                    let mut triangles: Vec<_> = (first..end).filter_map(|at| {
                        Some(Triangle { surface: numbers.get(at as usize)?.surface_id, indices: mesh.indices.triangle(at)? })
                    }).collect();
                    triangles.sort_by_key(|triangle| triangle.surface);
                    if group == Some(*b"swat") {
                        super::clip::align_water(&mut triangles, |vertex| super::clip::position(mesh, vertex), |triangle| &mut triangle.indices);
                    }
                    triangles.into()
                });
                if triangles.is_empty() {
                    continue;
                }
                let glass = group == Some(*b"sgla");
                let glass_rows = glass.then(|| {
                    let material: &dyn std::any::Any = &*drawn.passes;
                    let overrides = material.downcast_ref::<Dressed>()?.overrides.as_deref()?;
                    LightRows::texture_rows(overrides)
                }).flatten();
                runs.push(Run {
                    bsp: bsp.index, slot: slot as u32, part: part as u16, material: *material, triangles: Arc::clone(triangles), entries,
                    transparent: range.kind == PartKind::Transparent,
                    light: facts.map(|facts| LightRows::new(&facts.lighting)),
                    glass_rows, glass,
                });
            }
        }
        // Material indices follow the BSP's authored lightmap and material blocks.
        runs.sort_by_key(|run| (run.bsp, run.material, run.slot, run.part));
        let mut bsps: Vec<_> = level.bsps.iter().filter_map(|bsp| {
            let StructureOwn::Halo1(data) = &bsp.structure.own else { return None };
            Some(BspReceivers {
                bsp: bsp.index, data: Arc::clone(&data.visibility), collision: Arc::clone(&data.receivers),
                triangles: vec![[u32::MAX; 2]; data.visibility.surface_count],
            })
        }).collect();
        for (run_index, run) in runs.iter().enumerate().filter(|(_, run)| !run.transparent) {
            let Some(bsp) = bsps.iter_mut().find(|bsp| bsp.bsp == run.bsp) else { continue };
            for (triangle_index, triangle) in run.triangles.iter().enumerate() {
                if let Some(place) = bsp.triangles.get_mut(triangle.surface as usize)
                    && place[0] == u32::MAX
                {
                    *place = [run_index as u32, triangle_index as u32];
                }
            }
        }
        Self { revision: next_revision(), runs, bsps, portals: Arc::clone(&level.portals) }
    }

    pub fn visible(&self, flags: &SurfaceFlags, previous: Option<&Arc<SurfaceRuns>>) -> Arc<SurfaceRuns> {
        if let Some(previous) = previous.filter(|old| old.geometry == self.revision && &old.flags == flags) {
            return Arc::clone(previous);
        }
        let mut entries: [ViewIndices; ENTRIES.len()] = Default::default();
        let mut with_mirror = ViewIndices::default();
        let mut last_light = None;
        let mut immediate = Vec::new();
        let mut transparent = Vec::new();
        let mut mirrored = Vec::new();
        let mut previous_glass = None;
        let mut selected = Vec::new();
        for run in &self.runs {
            selected.clear();
            let bits = flags.bits(run.bsp);
            selected.extend(run.triangles.iter().filter(|t| bits.and_then(|bits| bits.get(t.surface as usize)) != Some(&false)).flat_map(|t| t.indices));
            if selected.is_empty() {
                continue;
            }
            let glass_surface = run.glass.then(|| run.triangles.as_ptr());
            let later_glass_turn = glass_surface.is_some() && glass_surface == previous_glass;
            previous_glass = glass_surface;
            let contributes = |index| {
                if ENTRIES[index] == TRANSPARENT_WATER {
                    run.transparent && !later_glass_turn
                } else if ENTRIES[index] == TRANSPARENT {
                    run.entries[index] && !run.entries[MIRROR_GLASS_INDEX]
                } else {
                    run.entries[index]
                }
            };
            for (index, out) in entries.iter_mut().enumerate() {
                if contributes(index) {
                    append(out, run, &selected);
                }
            }
            if run.entries[TRANSPARENT_INDEX] || run.entries[MIRROR_GLASS_INDEX] {
                append(&mut with_mirror, run, &selected);
            }
            if run.entries[0] && let Some(light) = run.light {
                last_light = Some(light);
            }
            if run.glass && let Some(light) = run.light {
                let glass = GlassDraw { slot: run.slot, rows: run.glass_rows.clone(), light };
                if run.entries[IMMEDIATE_INDEX] {
                    immediate.push(glass);
                } else if run.entries[MIRROR_GLASS_INDEX] {
                    mirrored.push(glass);
                } else if run.entries[TRANSPARENT_INDEX] {
                    transparent.push(glass.clone());
                    mirrored.push(glass);
                }
            }
        }
        // 0x753E10 sets the light record for queued groups only. A decal
        // glass draw uses the window's preceding lit structure record.
        if let Some(light) = last_light {
            for glass in &mut immediate {
                glass.light = light;
            }
        }
        let stamp = |mut indices: ViewIndices| {
            indices.revision = next_revision();
            Arc::new(indices)
        };
        let mut kept: Vec<Arc<ViewIndices>> = Vec::new();
        let mut stamp = |indices: ViewIndices| {
            if let Some(same) = kept.iter().find(|same| same.runs == indices.runs) {
                return Arc::clone(same);
            }
            let made = stamp(indices);
            kept.push(Arc::clone(&made));
            made
        };
        Arc::new(SurfaceRuns {
            geometry: self.revision, flags: flags.clone(), entries: entries.map(&mut stamp),
            with_mirror: stamp(with_mirror), empty: Arc::new(ViewIndices::default()),
            immediate_light: GlassOverrides::new(immediate),
            transparent_light: GlassOverrides::new(transparent),
            mirrored_light: GlassOverrides::new(mirrored),
        })
    }

    pub fn receivers(&self, volume: &ReceiverVolume, view: Option<&SurfaceRuns>, gather: &mut ReceiverGather) -> ReceiverIndices {
        let mut count = 0;
        let mut selected = BTreeMap::new();
        for bsp in &self.bsps {
            let bits = view.filter(|view| view.geometry == self.revision).and_then(|view| view.flags.bits(bsp.bsp));
            let ids = gather.gather(bsp.data.surface_count, bits, MAX_SURFACES - count, |append| {
                let sphere = volume.sphere;
                // For a large receiver start at the volume's center, even if
                // the light itself has a stored list of clusters (0x8951B0).
                if sphere.radius >= 2.0 && bsp.data.subclusters.first().is_some_and(|sub| !sub.is_empty())
                    && let Some(cluster) = bsp.collision.cluster_at(sphere.center)
                {
                    let seed = ClusterReference { bsp: bsp.bsp, cluster };
                    let order = structure_clusters_in_sphere(&self.portals, seed, engine_point(sphere.center), sphere.radius, 512);
                    let clusters = order.iter().filter(|cluster| cluster.bsp == bsp.bsp).map(|cluster| cluster.cluster);
                    traverse_clusters(&bsp.data, clusters, *volume, append);
                } else {
                    bsp.collision.gather(sphere, volume.bounds, volume.planes(), append);
                }
            });
            count += ids.len();
            for &id in ids {
                if let Some(&[run, triangle]) = bsp.triangles.get(id as usize)
                    && run != u32::MAX
                {
                    let indices: &mut Vec<u32> = selected.entry(run as usize).or_default();
                    indices.extend_from_slice(&self.runs[run as usize].triangles[triangle as usize].indices);
                }
            }
            if count == MAX_SURFACES {
                break;
            }
        }
        let mut runs = ReceiverRuns::default();
        for (index, vertices) in selected {
            let run = &self.runs[index];
            runs.push(run.slot, run.part, &vertices);
        }
        runs.finish(count as u32)
    }
}

fn append(out: &mut ViewIndices, run: &Run, indices: &[u32]) {
    let first = out.indices.len() as u32;
    out.indices.extend_from_slice(indices);
    out.runs.push((run.slot, run.part, first..out.indices.len() as u32));
}

#[derive(Debug, Clone)]
struct GlassDraw {
    slot: u32,
    rows: Option<Arc<[[f32; 4]]>>,
    light: LightRows,
}

#[derive(Debug)]
struct GlassOverrides {
    draws: Vec<GlassDraw>,
    kept: Mutex<Option<([u32; 4], Arc<DrawOverrides>)>>,
}

impl GlassOverrides {
    fn new(draws: Vec<GlassDraw>) -> Self {
        Self { draws, kept: Mutex::default() }
    }

    fn at(&self, fog: [f32; 4]) -> Option<Arc<DrawOverrides>> {
        if self.draws.is_empty() {
            return None;
        }
        let key = fog.map(f32::to_bits);
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((previous, overrides)) = &*kept && *previous == key {
            return Some(Arc::clone(overrides));
        }
        let mut overrides = DrawOverrides::default();
        for draw in &self.draws {
            draw.light.write(&mut overrides, Some(draw.slot), draw.rows.as_deref(), Some(fog));
        }
        let overrides = Arc::new(overrides);
        *kept = Some((key, Arc::clone(&overrides)));
        Some(overrides)
    }
}

/// Runs for one visible set; stages and the mirror share these immutable lists.
#[derive(Debug)]
pub struct SurfaceRuns {
    geometry: u64,
    flags: SurfaceFlags,
    entries: [Arc<ViewIndices>; ENTRIES.len()],
    with_mirror: Arc<ViewIndices>,
    empty: Arc<ViewIndices>,
    immediate_light: GlassOverrides,
    transparent_light: GlassOverrides,
    mirrored_light: GlassOverrides,
}

impl SurfaceRuns {
    pub fn indices(&self, entry: EntryName) -> Arc<ViewIndices> {
        Arc::clone(ENTRIES.iter().position(|known| *known == entry).map_or(&self.empty, |at| &self.entries[at]))
    }

    pub(super) fn transparents(&self, mirror: bool) -> Arc<ViewIndices> {
        if mirror { Arc::clone(&self.with_mirror) } else { self.indices(TRANSPARENT) }
    }

    pub(super) fn immediate_light(&self, fog: [f32; 4]) -> Option<Arc<DrawOverrides>> {
        self.immediate_light.at(fog)
    }

    pub(super) fn transparent_light(&self, mirror: bool, fog: [f32; 4]) -> Option<Arc<DrawOverrides>> {
        let lights = if mirror { &self.mirrored_light } else { &self.transparent_light };
        lights.at(fog)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::render::render_objects_static_lighting_halo1::RenderLighting;
    use blam_sim::structures::structures_halo1::{Halo1LegacySurface, Halo1Subcluster};
    use blam_sim::visibility::visibility_collection::{VisibilityRegion, VisibleCluster};
    use blam_sim::visibility::visibility_projections_and_volumes::{VisibilityProjection, VisibilityVolume};
    use blam_tags::math::{RealPoint3d, RealRectangle2d, RealVector3d};
    use crate::render::render_stages::OverrideValue;

    #[test]
    fn flags_use_only_reached_clusters_and_the_bsps_surface_list_mode() {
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
        let frustum_bounds = RealRectangle2d { x0: 0.0, x1: 0.5, y0: -0.5, y1: 0.5 };
        region.volumes.push(VisibilityVolume { frustum_bounds, ..VisibilityVolume::default() });
        let visibility = CeVisibility::from_region(&region, &projection, 20.0);
        let triangle = |surface_id, corners| Halo1LegacySurface { surface_id, corners };
        let inside = [[10.0, -2.0, 0.0], [10.0, -3.0, 0.0], [10.0, -2.0, 1.0]];
        let outside = inside.map(|[x, y, z]| [x, y - 5.0, z]);
        let crossing = [outside[0], outside[1], [10.0, 0.0, 1.0]];
        let legacy = Halo1SurfaceVisibility {
            surface_count: 4,
            legacy_surfaces: Some(vec![
                vec![triangle(3, inside)],
                vec![triangle(0, outside), triangle(1, inside), triangle(2, crossing), triangle(2, crossing)],
            ]),
            ..Halo1SurfaceVisibility::default()
        };
        assert_eq!(bsp_surface_flags(&legacy, 3, &visibility), [false, true, true, false]);
        assert_eq!(bsp_surface_flags(&legacy, 0, &visibility), [false; 4]);
        let box_at = |point, id| Halo1Subcluster { lower: point, upper: point, surface_ids: vec![id] };
        let modern = Halo1SurfaceVisibility {
            subclusters: vec![vec![box_at(inside[0], 3)], vec![box_at(inside[0], 0), box_at(outside[0], 1)]],
            legacy_surfaces: None,
            ..legacy
        };
        assert_eq!(bsp_surface_flags(&modern, 3, &visibility), [true, false, false, false]);
    }

    fn run(slot: u32, surface: u32, entry: EntryName) -> Run {
        Run {
            bsp: 0, slot, part: 0, material: slot as u16,
            triangles: Arc::from([Triangle { surface, indices: [surface, 2, 1] }]),
            entries: ENTRIES.map(|known| known == entry), transparent: entry != LIGHTMAP,
            light: None, glass_rows: None, glass: false,
        }
    }

    #[test]
    fn stable_flags_reuse_lists_and_water_lists_every_visible_transparent() {
        let geometry = SurfaceGeometry {
            revision: next_revision(),
            runs: vec![run(0, 0, LIGHTMAP), run(1, 1, TRANSPARENT), run(2, 2, MIRROR_GLASS), run(3, 3, IMMEDIATE)],
            bsps: Vec::new(), portals: Arc::default(),
        };
        let flags = SurfaceFlags(vec![vec![true, true, true, false]]);
        let view = geometry.visible(&flags, None);
        assert!(Arc::ptr_eq(&view, &geometry.visible(&flags, Some(&view))));
        assert_eq!(view.indices(TRANSPARENT_WATER).runs, [(1, 0, 0..3), (2, 0, 3..6)]);
        assert_eq!(view.transparents(false).runs, [(1, 0, 0..3)]);
        assert_eq!(view.transparents(true).runs, [(1, 0, 0..3), (2, 0, 3..6)]);
        let all = geometry.visible(&SurfaceFlags::default(), Some(&view));
        assert_eq!(all.indices(TRANSPARENT_WATER).runs.len(), 3);
        assert_eq!(all.indices(IMMEDIATE).indices, [3, 2, 1]);
    }

    #[test]
    fn decal_glass_carries_the_last_visible_wall_light_and_keeps_its_map_rows() {
        let lit = |ambient| Some(LightRows::new(&RenderLighting { ambient: [ambient; 3], ..RenderLighting::default() }));
        let geometry = SurfaceGeometry {
            revision: next_revision(),
            runs: vec![
                Run { light: lit(0.25), ..run(0, 0, LIGHTMAP) },
                Run { light: lit(0.5), ..run(1, 1, LIGHTMAP) },
                Run { light: lit(0.75), glass_rows: Some(Arc::from([[2.0; 4]; 10])), glass: true, ..run(2, 2, IMMEDIATE) },
            ],
            bsps: Vec::new(), portals: Arc::default(),
        };
        for (visible, expected) in [([true, true, true], 0.5), ([true, false, true], 0.25), ([false, false, true], 0.75)] {
            let view = geometry.visible(&SurfaceFlags(vec![visible.into()]), None);
            let fog = [0.2, 0.3, 0.4, 3.0];
            let overrides = view.immediate_light(fog).unwrap();
            assert!(Arc::ptr_eq(&overrides, &view.immediate_light(fog).unwrap()));
            let rows = LightRows::texture_rows(&overrides).unwrap();
            assert_eq!(rows[..4], [[2.0; 4]; 4]);
            assert_eq!(rows[4], [expected, expected, expected, 0.0]);
            assert_eq!(rows[9], fog);
            assert!(overrides.values.iter().any(|(slot, name, value)| *slot == Some(2) && *name == "u_ce_light"
                && matches!(value, OverrideValue::Rows(rows) if rows[0][0] == expected)));
        }
    }
}
