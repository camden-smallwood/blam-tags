//! Ares `render/render_debug_structure`: structure debug colouring, cluster boxes, pathfinding and outside-the-BSP geometry.

// ---------------------------------------------------------------------------
// The camera outside the BSP: Sapien's automatic structure wireframe
// (`render_debug_structure`'s branch `debug_structure ||
// (debug_structure_automatic && <camera lost>)`; the lost test is
// `blam_sim::structures::structures::camera_lost`).
//
// Every edge of each active structure BSP's collision BSP, green; a red box
// round the union of the active BSPs' `world bounds`; Halo CE and Halo 2
// only, each collision surface flagged invisible as a fan of triangles from
// its first vertex, red at alpha 0.25. Halo 2's lines write depth (its
// `rasterizer_debug_begin(1)`), the others' do not.

pub mod outside_bsp {
    use blam_tags::math::real_math::Aabb;
    use blam_sim::physics::collision_bsp::CollisionSurface;
    use blam_sim::scenario::scenario_zone_state::Level;
    use blam_sim::structures::structures::{fills_invisible_surfaces, lines_write_depth};
    use blam_tags::math::RealPoint3d;

    use crate::render::render_debug_commands::OverlayOut;

    /// The collision edges: `global_real_argb_green` (Halo 2 MCC `0xC76290`,
    /// Halo 3 `0x140E36A70`: argb 1, 0, 1, 0).
    pub const EDGE_COLOUR: [u8; 4] = [0, 255, 0, 255];
    /// The world bounds: `global_real_argb_red` (argb 1, 1, 0, 0).
    pub const WORLD_BOUNDS_COLOUR: [u8; 4] = [255, 0, 0, 255];
    /// Halo CE's and Halo 2's invisible surfaces: argb 0.25, 1, 0, 0 (CE
    /// Sapien's `j_0`, Halo 2 MCC `0xD958B0`).
    pub const INVISIBLE_SURFACE_COLOUR: [u8; 4] = [255, 0, 0, 64];

    fn point(p: RealPoint3d) -> [f32; 3] {
        [p.x, p.y, p.z]
    }

    /// The edges (and, Halo CE / Halo 2, the invisible surfaces) of each
    /// active BSP's structure collision.
    pub fn geometry_out<M>(level: &Level) -> OverlayOut<M> {
        let mut out = OverlayOut::default();
        let fill = fills_invisible_surfaces(level.scenario.game);
        out.lines.write_depth = lines_write_depth(level.scenario.game);
        for b in level.collision.bsps.iter().filter(|b| level.active.contains(b.index)) {
            let bsp = &b.structure;
            for edge in &bsp.edges {
                let (Some(&a), Some(&z)) = (bsp.vertices.get(edge.start_vertex as usize), bsp.vertices.get(edge.end_vertex as usize)) else { continue };
                out.lines.line(point(a), point(z), EDGE_COLOUR);
            }
            if !fill {
                continue;
            }
            for (s, surface) in bsp.surfaces.iter().enumerate() {
                if surface.flags & CollisionSurface::INVISIBLE == 0 {
                    continue;
                }
                let polygon: Vec<[f32; 3]> = bsp.surface_polygon(s as u32).into_iter().map(point).collect();
                for pair in polygon.windows(2).skip(1) {
                    out.lines.triangle(polygon[0], pair[0], pair[1], INVISIBLE_SURFACE_COLOUR);
                }
            }
        }
        out
    }

    /// What the camera outside the BSP adds: `geometry` and the bounds box.
    pub fn compose<M: Clone>(geometry: &OverlayOut<M>, bounds: Option<&Aabb>) -> OverlayOut<M> {
        let mut out = geometry.clone();
        if let Some(bounds) = bounds {
            out.lines.aabb(bounds, WORLD_BOUNDS_COLOUR);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Sapien's cluster tools and structure debug views: the cluster palette and
// PVS colourings (a copy of the scene whose structure instances carry their
// palette entry or PVS key in place of their cluster, so the plain cluster
// colouring colours by it), portals (outline, with Sapien's 0–10 "Portal
// transparency" as a fan of lines at that opacity), unpainted clusters, the
// PVS set, structure markers, the collision edges, collision planes and
// pathfinding (`blam_sim::scenario::scenario_pathfinding_view`'s reader; Halo
// 4's Havok navmesh is not decoded, [U]).

/// The BSP byte a palette colouring writes into a structure instance's
/// cluster, its cluster word the entry: no real BSP has it (a scenario has
/// at most 32 BSPs here), so a palette key never takes a real cluster's
/// colour by accident.
pub const PALETTE_KEY_BSP: u8 = 0xFE;
/// The BSP byte of the PVS colouring's two keys: cluster 0 the chosen
/// cluster, 1 the clusters its row holds.
pub const PVS_KEY_BSP: u8 = 0xFD;

/// The instances a colouring recolours: the level's own geometry.
pub const STRUCTURE_TAGS: crate::render::render_instance::DrawableTags = crate::render::render_instance::DrawableTags::STRUCTURE.union(crate::render::render_instance::DrawableTags::INSTANCE);

/// `scene` with every structure instance's cluster replaced by `key` of its
/// cluster (`None` draws the cluster shader's grey), and every other
/// instance's cleared (grey): the plain cluster colouring then colours by
/// the key. Meshes and materials are shared, as `scene_at` shares them.
pub fn colouring_scene(scene: &crate::render::render_scene::Scene, key: impl Fn(blam_sim::structures::structure_bsp_constants::ClusterReference) -> Option<(u8, u16)>) -> crate::render::render_scene::Scene {
    let instances = scene
        .instances
        .iter()
        .map(|i| {
            let mut i = i.clone();
            i.cluster = match i.cluster {
                Some((bsp, cluster)) if i.tags.intersects(STRUCTURE_TAGS) => key(blam_sim::structures::structure_bsp_constants::ClusterReference { bsp, cluster }),
                _ => None,
            };
            i
        })
        .collect();
    crate::render::render_scene::Scene {
        meshes: scene.meshes.clone(),
        instances,
        objects: scene.objects.clone(),
        materials: scene.materials.iter().map(|m| crate::render_methods::render_method_submit::MaterialEntry { passes: std::sync::Arc::clone(&m.passes) }).collect(),
        constants: scene.constants.clone(),
        bounds: scene.bounds,
        moving: Default::default(),
    }
}

/// The palette colouring's key of a cluster: its entry of `kind` under
/// [`PALETTE_KEY_BSP`], `None` when unpainted.
pub fn palette_key(table: &blam_sim::structures::structure_cluster_palettes::ClusterPaletteTable, kind: blam_sim::structures::structure_cluster_palettes::ClusterPaletteKind, c: blam_sim::structures::structure_bsp_constants::ClusterReference) -> Option<(u8, u16)> {
    table.entry(c, kind).map(|e| (PALETTE_KEY_BSP, e.min(u32::from(u16::MAX)) as u16))
}

/// The PVS colouring's key of a cluster: the chosen cluster, one in its
/// set, or `None` (grey).
pub fn pvs_key(from: blam_sim::structures::structure_bsp_constants::ClusterReference, set: &std::collections::HashSet<blam_sim::structures::structure_bsp_constants::ClusterReference>, c: blam_sim::structures::structure_bsp_constants::ClusterReference) -> Option<(u8, u16)> {
    if c == from {
        Some((PVS_KEY_BSP, 0))
    } else if set.contains(&c) {
        Some((PVS_KEY_BSP, 1))
    } else {
        None
    }
}

/// The cluster shader's colour for a record's cluster word (`plain.rs`
/// `id_color`, the same hash), as linear RGB 0–1: for the card's swatches.
pub fn shader_cluster_colour(key: Option<(u8, u16)>) -> [f32; 3] {
    let Some((bsp, cluster)) = key else { return [0.5; 3] };
    let id = u32::from(bsp) << 16 | u32::from(cluster);
    let mut x = id.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    x = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277_803_737);
    x ^= x >> 22;
    let c = |shift: u32| f32::from(((x >> shift) & 255) as u8) / 255.0 * 0.75 + 0.25;
    [c(0), c(8), c(16)]
}

/// What the pathfinding debug draws, from P2-F's reader
/// (`blam_sim::scenario::scenario_pathfinding_view::read_level_pathfinding`)
/// in world lines ([`PathfindingDraw::from_level`]), kept per tab
/// (the host's `load_pathfinding`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PathfindingDraw {
    /// Sector outlines (closed), world space, and whether the sector is
    /// walkable.
    pub sectors: Vec<(Vec<[f32; 3]>, bool)>,
    /// Links flagged ledge or threshold (the plain links are the outlines).
    pub special_links: Vec<[[f32; 3]; 2]>,
    /// Sectors whose outline walk broke (P2-F's `PathSector::broken`).
    pub broken: usize,
    /// Halo 4: the navmesh is Havok-serialized and not decoded (P2-F \[U\]):
    /// nothing is drawn; the count of meshes it holds, for the card.
    pub undecoded_navmeshes: usize,
}

impl PathfindingDraw {

    /// The level's pathfinding as lines: each BSP's sector outlines (the
    /// engine's link walk) and its ledge / threshold links.
    pub fn from_level(level: &blam_sim::scenario::scenario_pathfinding_view::LevelPathfinding) -> PathfindingDraw {
        let mut out = PathfindingDraw::default();
        for (_, view) in &level.bsps {
            for (s, sector) in view.sectors.iter().enumerate() {
                if sector.broken {
                    out.broken += 1;
                    continue;
                }
                let outline: Vec<[f32; 3]> = view.sector_outline(s).into_iter().map(structure_point).collect();
                if outline.len() >= 2 {
                    out.sectors.push((outline, sector.walkable));
                }
            }
            for (l, link) in view.links.iter().enumerate() {
                if (link.ledge || link.threshold)
                    && let Some((a, b)) = view.link_segment(l)
                {
                    out.special_links.push([structure_point(a), structure_point(b)]);
                }
            }
        }
        if let Some(navmesh) = &level.navmesh {
            out.undecoded_navmeshes = navmesh.bsp_meshes.len() + navmesh.mobile_meshes.len();
        }
        out
    }
}

pub const PORTAL_COLOUR: [u8; 4] = [64, 200, 255, 255];
pub const DOOR_PORTAL_COLOUR: [u8; 4] = [255, 128, 32, 255];
pub const UNPAINTED_COLOUR: [u8; 4] = [255, 48, 48, 255];
pub const PVS_FROM_COLOUR: [u8; 4] = [255, 230, 32, 255];
pub const PVS_SET_COLOUR: [u8; 4] = [64, 255, 96, 200];
pub const MARKER_COLOUR: [u8; 4] = [255, 64, 255, 255];
pub const COLLISION_COLOUR: [u8; 4] = [160, 160, 160, 160];
pub const COLLISION_PLANE_COLOUR: [u8; 4] = [255, 160, 220, 255];
pub const PATHFINDING_COLOUR: [u8; 4] = [80, 255, 200, 220];
pub const PATHFINDING_BLOCKED_COLOUR: [u8; 4] = [255, 96, 96, 220];
pub const PATHFINDING_LINK_COLOUR: [u8; 4] = [255, 255, 255, 220];

/// A point as an array.
fn structure_point(p: blam_tags::math::RealPoint3d) -> [f32; 3] {
    [p.x, p.y, p.z]
}

/// Each cluster's world box: the union of its structure instances' boxes
/// (every game draws its clusters as instances carrying their cluster);
/// a cluster with none takes its sbsp `bounds` when they hold a volume.
pub fn cluster_boxes(level: &blam_sim::scenario::scenario_zone_state::Level, scene: &crate::render::render_scene::Scene) -> std::collections::HashMap<blam_sim::structures::structure_bsp_constants::ClusterReference, blam_tags::math::real_math::Aabb> {
    let mut out: std::collections::HashMap<blam_sim::structures::structure_bsp_constants::ClusterReference, blam_tags::math::real_math::Aabb> = std::collections::HashMap::new();
    for instance in &scene.instances {
        let (Some((bsp, cluster)), true) = (instance.cluster, instance.tags.intersects(crate::render::render_instance::DrawableTags::STRUCTURE)) else { continue };
        let Some(mesh) = scene.meshes.get(instance.mesh.0 as usize) else { continue };
        let world = mesh.desc.bounds.transformed(&instance.transform);
        let entry = out.entry(blam_sim::structures::structure_bsp_constants::ClusterReference { bsp, cluster }).or_insert(blam_tags::math::real_math::Aabb::EMPTY);
        *entry = entry.union(world);
    }
    for b in &level.bsps {
        for (c, info) in b.structure.clusters.iter().enumerate() {
            let key = blam_sim::structures::structure_bsp_constants::ClusterReference { bsp: b.index, cluster: c as u16 };
            let stored = blam_tags::math::real_math::Aabb { min: std::array::from_fn(|i| info.bounds[i].lower), max: std::array::from_fn(|i| info.bounds[i].upper) };
            let volume = (0..3).all(|i| stored.max[i] > stored.min[i] && stored.max[i] < 1e18);
            if volume && out.get(&key).is_none_or(blam_tags::math::real_math::Aabb::is_empty) {
                out.insert(key, stored);
            }
        }
    }
    out
}

/// Every portal of the active BSPs: its outline (door portals in their
/// own colour) and, when `transparency` (0–10) is above 0, a fan from its
/// centroid at that opacity, the lines' stand-in for Sapien's filled
/// plane.
pub fn portals_out(level: &blam_sim::scenario::scenario_zone_state::Level, transparency: u8) -> crate::render::render_debug_commands::OverlayOut {
    let mut out = crate::render::render_debug_commands::OverlayOut::default();
    let fill = (u32::from(transparency.min(10)) * 255 / 10) as u8;
    for b in &level.portals.bsps {
        for portal in &b.portals {
            let colour = if portal.flags.door { DOOR_PORTAL_COLOUR } else { PORTAL_COLOUR };
            let vertices: Vec<[f32; 3]> = portal.vertices.iter().copied().map(structure_point).collect();
            for (i, &v) in vertices.iter().enumerate() {
                out.lines.line(v, vertices[(i + 1) % vertices.len()], colour);
            }
            if fill > 0 && vertices.len() >= 3 {
                let centre = structure_point(portal.centroid);
                for &v in &vertices {
                    out.lines.line(centre, v, [colour[0], colour[1], colour[2], fill]);
                }
            }
        }
    }
    out
}

/// Boxes round the clusters that take no entry of `kind`.
pub fn unpainted_out(level: &blam_sim::scenario::scenario_zone_state::Level, scene: &crate::render::render_scene::Scene, table: &blam_sim::structures::structure_cluster_palettes::ClusterPaletteTable, kind: blam_sim::structures::structure_cluster_palettes::ClusterPaletteKind) -> crate::render::render_debug_commands::OverlayOut {
    let mut out = crate::render::render_debug_commands::OverlayOut::default();
    let boxes = cluster_boxes(level, scene);
    for c in table.unpainted(kind) {
        if let Some(b) = boxes.get(&c) {
            out.lines.aabb(b, UNPAINTED_COLOUR);
        }
    }
    out
}

/// The PVS from `from`: its set's boxes, the chosen cluster's own box and
/// its label. Nothing where the level stores no PVS.
pub fn pvs_out(level: &blam_sim::scenario::scenario_zone_state::Level, scene: &crate::render::render_scene::Scene, from: blam_sim::structures::structure_bsp_constants::ClusterReference) -> crate::render::render_debug_commands::OverlayOut {
    let mut out = crate::render::render_debug_commands::OverlayOut::default();
    let Some(set) = blam_sim::scenario::scenario_pvs::pvs_set(level, from) else { return out };
    let boxes = cluster_boxes(level, scene);
    for c in set.iter().filter(|&&c| c != from) {
        if let Some(b) = boxes.get(c) {
            out.lines.aabb(b, PVS_SET_COLOUR);
        }
    }
    if let Some(b) = boxes.get(&from) {
        out.lines.aabb(b, PVS_FROM_COLOUR);
        let subject = Some(blam_sim::scenario::scenario_subjects::SubjectRef::Cluster { bsp: from.bsp, cluster: from.cluster });
        out.label(b.center(), format!("PVS from cluster {}:{} ({} visible)", from.bsp, from.cluster, set.len()), PVS_FROM_COLOUR, crate::render::render_debug_commands::LabelRole::Name, subject);
    }
    out
}

/// The active BSPs' structure markers: a cross, the facing (the rotation
/// applied to +x) and the name.
pub fn markers_out(level: &blam_sim::scenario::scenario_zone_state::Level) -> crate::render::render_debug_commands::OverlayOut {
    let mut out = crate::render::render_debug_commands::OverlayOut::default();
    for b in &level.bsps {
        for marker in &b.structure.markers {
            let p = structure_point(marker.position);
            out.lines.cross(p, crate::render::render_debug_commands::MARKER_HALF * 2.0, MARKER_COLOUR);
            let q = marker.rotation;
            let (i, j, k, w) = (q.i, q.j, q.k, q.w);
            let forward = [1.0 - 2.0 * (j * j + k * k), 2.0 * (i * j + w * k), 2.0 * (i * k - w * j)];
            crate::render::render_debug_commands::glyph_arrow(&mut out.lines, p, forward, 0.5, MARKER_COLOUR);
            out.label(p, marker.name.clone(), MARKER_COLOUR, crate::render::render_debug_commands::LabelRole::Name, None);
        }
    }
    out
}

/// Every collision edge of the active BSPs' structure collision (the
/// instanced geometry's own collision is not drawn).
pub fn collision_out(level: &blam_sim::scenario::scenario_zone_state::Level) -> crate::render::render_debug_commands::OverlayOut {
    let mut out = crate::render::render_debug_commands::OverlayOut::default();
    for b in &level.collision.bsps {
        let bsp = &b.structure;
        for edge in &bsp.edges {
            let (Some(&a), Some(&z)) = (bsp.vertices.get(edge.start_vertex as usize), bsp.vertices.get(edge.end_vertex as usize)) else { continue };
            out.lines.line(structure_point(a), structure_point(z), COLLISION_COLOUR);
        }
    }
    out
}

/// The collision planes: each square, a diagonal, its normal and name.
pub fn planes_out(planes: &[blam_sim::physics::collision_bsp::CollisionPlane]) -> crate::render::render_debug_commands::OverlayOut {
    let mut out = crate::render::render_debug_commands::OverlayOut::default();
    for plane in planes {
        let c = plane.corners();
        for i in 0..4 {
            out.lines.line(c[i], c[(i + 1) % 4], COLLISION_PLANE_COLOUR);
        }
        out.lines.line(c[0], c[2], COLLISION_PLANE_COLOUR);
        let n = plane.unit_normal();
        crate::render::render_debug_commands::glyph_arrow(&mut out.lines, plane.point, n, plane.half_extent * 0.5, COLLISION_PLANE_COLOUR);
        out.label(plane.point, plane.name.clone(), COLLISION_PLANE_COLOUR, crate::render::render_debug_commands::LabelRole::Name, None);
    }
    out
}

/// The pathfinding lines: sector outlines (walkable or not) and the
/// ledge / threshold links.
pub fn pathfinding_out(draw: &PathfindingDraw) -> crate::render::render_debug_commands::OverlayOut {
    let mut out = crate::render::render_debug_commands::OverlayOut::default();
    for (sector, walkable) in &draw.sectors {
        let colour = if *walkable { PATHFINDING_COLOUR } else { PATHFINDING_BLOCKED_COLOUR };
        for (i, &v) in sector.iter().enumerate() {
            out.lines.line(v, sector[(i + 1) % sector.len()], colour);
        }
    }
    for &[a, b] in &draw.special_links {
        out.lines.line(a, b, PATHFINDING_LINK_COLOUR);
    }
    out
}

/// The remapped scene of `colour` (no cache): the palette colouring by
/// `table`, the PVS colouring from `pvs_from`.
pub fn colouring_for(level: &blam_sim::scenario::scenario_zone_state::Level, scene: &crate::render::render_scene::Scene, colour: DebugColour, table: &blam_sim::structures::structure_cluster_palettes::ClusterPaletteTable, pvs_from: Option<blam_sim::structures::structure_bsp_constants::ClusterReference>) -> Option<crate::render::render_scene::Scene> {
    match colour {
        DebugColour::Palette(kind) => Some(colouring_scene(scene, |c| palette_key(table, kind, c))),
        DebugColour::Pvs => {
            let from = pvs_from?;
            let set: std::collections::HashSet<blam_sim::structures::structure_bsp_constants::ClusterReference> = blam_sim::scenario::scenario_pvs::pvs_set(level, from).unwrap_or_default().into_iter().collect();
            Some(colouring_scene(scene, |c| pvs_key(from, &set, c)))
        }
        _ => None,
    }
}

#[cfg(test)]
mod structure_overlay_tests {
    use std::collections::HashSet;

    use blam_sim::physics::collision_bsp::CollisionPlane;
    use blam_sim::structures::structure_bsp_constants::ClusterReference;
    use blam_sim::structures::structure_cluster_palettes::{BspPaletteRows, ClusterPaletteKind, ClusterPaletteRow, ClusterPaletteTable, PALETTE_SLOTS};
    use blam_tags::game::GameId;

    use super::*;
    use crate::render::render_instance::{DrawableTags, Instance, PickId};
    use crate::render::render_mesh::MeshId;
    use crate::render::render_scene::Scene;

    fn row(entries: &[(ClusterPaletteKind, u32)]) -> ClusterPaletteRow {
        let mut r: ClusterPaletteRow = [None; PALETTE_SLOTS];
        for &(k, e) in entries {
            r[k.slot()] = Some(e);
        }
        r
    }

    /// One structure instance per cluster of BSP 0, plus an object
    /// instance in cluster 0.
    fn scene(clusters: u16) -> Scene {
        let mut scene = Scene::default();
        let template = |cluster: Option<(u8, u16)>, tags: DrawableTags| Instance {
            mesh: MeshId(0),
            transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            lighting: Default::default(),
            cubemap: None,
            fade: Default::default(),
            cluster,
            tags,
            pick: PickId::default(),
        };
        for c in 0..clusters {
            scene.instances.push(template(Some((0, c)), DrawableTags::STRUCTURE));
        }
        scene.instances.push(template(Some((0, 0)), DrawableTags::OBJECT));
        scene
    }

    fn table() -> ClusterPaletteTable {
        use ClusterPaletteKind::*;
        ClusterPaletteTable {
            game: Some(GameId::Halo3),
            bsps: vec![BspPaletteRows {
                bsp: 0,
                stale: false,
                // Clusters 0 and 2 share weather entry 1; cluster 1 takes 4;
                // cluster 3 is unpainted.
                clusters: vec![row(&[(Weather, 1), (Atmosphere, 0)]), row(&[(Weather, 4)]), row(&[(Weather, 1)]), row(&[])],
            }],
            ..Default::default()
        }
    }

    /// The palette colouring gives clusters with equal entries equal
    /// colours, different entries differ (the control), and an unpainted
    /// cluster and every non-structure instance draw the shader's grey.
    #[test]
    fn palette_colouring_follows_entries() {
        let t = table();
        let s = colouring_scene(&scene(4), |c| palette_key(&t, ClusterPaletteKind::Weather, c));
        let colour = |i: usize| shader_cluster_colour(s.instances[i].cluster);
        assert_eq!(s.instances[0].cluster, s.instances[2].cluster, "clusters 0 and 2 take weather 1");
        assert_eq!(colour(0), colour(2));
        assert_ne!(s.instances[0].cluster, s.instances[1].cluster, "control: entries 1 and 4 must differ");
        assert_ne!(colour(0), colour(1));
        assert_eq!(s.instances[3].cluster, None, "unpainted cluster 3");
        assert_eq!(colour(3), [0.5; 3]);
        assert_eq!(s.instances[4].cluster, None, "the object is not recoloured");
        // Another palette: clusters 0 and 2 no longer agree.
        let a = colouring_scene(&scene(4), |c| palette_key(&t, ClusterPaletteKind::Atmosphere, c));
        assert_ne!(a.instances[0].cluster, a.instances[2].cluster);
        // A key never collides with a real cluster's id.
        assert!(s.instances.iter().filter_map(|i| i.cluster).all(|(bsp, _)| bsp == PALETTE_KEY_BSP));
    }

    #[test]
    fn counts_and_unpainted() {
        let t = table();
        let counts = t.counts(ClusterPaletteKind::Weather);
        assert_eq!(counts.entries.get(&1), Some(&2));
        assert_eq!(counts.entries.get(&4), Some(&1));
        assert_eq!(counts.unpainted, 1);
        assert_eq!(t.unpainted(ClusterPaletteKind::Weather), vec![ClusterReference { bsp: 0, cluster: 3 }]);
        assert_eq!(t.unpainted(ClusterPaletteKind::Atmosphere).len(), 3);
        assert_eq!(t.entry_name(ClusterPaletteKind::Weather, 4), "4");
    }

    #[test]
    fn pvs_keys_mark_the_cluster_and_its_set() {
        let from = ClusterReference { bsp: 0, cluster: 1 };
        let set: HashSet<_> = [from, ClusterReference { bsp: 0, cluster: 2 }].into_iter().collect();
        let s = colouring_scene(&scene(4), |c| pvs_key(from, &set, c));
        assert_eq!(s.instances[1].cluster, Some((PVS_KEY_BSP, 0)));
        assert_eq!(s.instances[2].cluster, Some((PVS_KEY_BSP, 1)));
        assert_eq!(s.instances[0].cluster, None, "control: cluster 0 is not in the set");
    }

    /// The swatch hash is the shader's (`plain.rs` `id_color`): grey for no
    /// cluster, in range and distinct for two keys.
    #[test]
    fn swatch_hash_matches_the_shader_shape() {
        assert_eq!(shader_cluster_colour(None), [0.5; 3]);
        let a = shader_cluster_colour(Some((PALETTE_KEY_BSP, 1)));
        let b = shader_cluster_colour(Some((PALETTE_KEY_BSP, 4)));
        assert!(a.iter().chain(&b).all(|&c| (0.25..=1.0).contains(&c)));
        assert_ne!(a, b);
        // The copy follows the shader: its constants and grey are the WGSL's.
        let wgsl = crate::render::render_plain::PLAIN_WGSL;
        for constant in ["747796405u", "2891336453u", "277803737u", "(x >> 22u) ^ x", "0.75 + 0.25", "vec3<f32>(0.5, 0.5, 0.5)"] {
            assert!(wgsl.contains(constant), "plain.rs id_color no longer has {constant}: update shader_cluster_colour");
        }
    }

    #[test]
    fn colouring_choices_per_game() {
        let ce = DebugColour::choices(Some(GameId::HaloCe));
        assert!(ce.contains(&DebugColour::Palette(ClusterPaletteKind::Fog)));
        assert!(!ce.contains(&DebugColour::Palette(ClusterPaletteKind::Acoustics)), "control: CE has no acoustics palette");
        let h4 = DebugColour::choices(Some(GameId::Halo4));
        assert!(!h4.contains(&DebugColour::Palette(ClusterPaletteKind::Weather)), "Halo 4's Sapien paints no weather");
        assert!(h4.contains(&DebugColour::Pvs));
        assert!(DebugColour::Palette(ClusterPaletteKind::Weather).remaps_clusters() && !DebugColour::Cluster.remaps_clusters());
        for kind in ClusterPaletteKind::ALL {
            assert_eq!(ClusterPaletteKind::from_key(kind.key()), Some(kind));
            assert_eq!(ClusterPaletteKind::ALL[kind.slot()], kind);
        }
    }

    #[test]
    fn collision_plane_corners_lie_in_the_plane() {
        let p = CollisionPlane { name: "a".into(), point: [1.0, 2.0, 3.0], normal: [0.0, 1.0, 1.0], half_extent: 2.0 };
        let n = p.unit_normal();
        for c in p.corners() {
            let d: f32 = (0..3).map(|i| (c[i] - p.point[i]) * n[i]).sum();
            assert!(d.abs() < 1e-5, "{c:?} off the plane by {d}");
            let r: f32 = (0..3).map(|i| (c[i] - p.point[i]).powi(2)).sum::<f32>().sqrt();
            assert!((r - 2.0 * 2f32.sqrt()).abs() < 1e-4, "a corner sits at the half diagonal");
        }
    }

    #[test]
    fn planes_and_pathfinding_draw_their_lines() {
        let planes = [CollisionPlane::level_at("floor".into(), [0.0, 0.0, 1.0])];
        let out = planes_out(&planes);
        assert!(out.lines.len() >= 5 && out.labels.len() == 1);
        assert!(planes_out(&[]).is_empty(), "control: no plane, no lines");
        let draw = PathfindingDraw { sectors: vec![(vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], true)], special_links: vec![[[0.0; 3], [0.0, 0.0, 1.0]]], ..Default::default() };
        assert_eq!(pathfinding_out(&draw).lines.len(), 4);
        assert!(pathfinding_out(&PathfindingDraw::default()).is_empty());
    }
}

// ---------------------------------------------------------------------------
// The level view's debug colourings (moved from Baboon's
// `next::level::debug_frame`): per-part flat colour, lightmap-UV checker,
// cluster colour, a cluster palette's entries or the PVS from a cluster,
// each B-2's plain frame (`render::render_plain::plain_frame`) drawn into
// the host's targets.

/// How the level view draws: the game's own frame, or a debug colouring.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum DebugColour {
    /// The game's frame (Halo 3: `games::halo3::level_frame`); a level with
    /// none draws [`Self::FlatPart`].
    #[default]
    Game,
    /// A flat colour per part, by its material.
    FlatPart,
    /// A checker over the lightmap texcoords.
    LightmapChecker,
    /// A colour per cluster.
    Cluster,
    /// A colour per entry of one cluster palette (Sapien's cluster
    /// properties / cluster palettes, plan §1.1 C14): clusters that take the
    /// same entry share a colour, unpainted (NONE) clusters are grey. The
    /// frame is the cluster colouring's; the scene it draws has each
    /// cluster's id replaced by its entry's
    /// ([`colouring_scene`]), which the panel hands the
    /// viewport in place of the level's scene.
    Palette(blam_sim::structures::structure_cluster_palettes::ClusterPaletteKind),
    /// The PVS from a chosen cluster (Sapien's `pvs!` debug): the chosen
    /// cluster, the clusters its stored PVS row holds, and the rest grey.
    /// Drawn as [`Self::Palette`] is, through a remapped scene.
    Pvs,
}

impl DebugColour {
    /// The colourings every level offers (the Level card's list). The
    /// palette and PVS colourings depend on the game and the level and are
    /// offered by the Clusters card ([`Self::choices`]).
    pub const ALL: [DebugColour; 4] = [DebugColour::Game, DebugColour::FlatPart, DebugColour::LightmapChecker, DebugColour::Cluster];

    /// Every colouring for `game`: [`Self::ALL`], the game's cluster
    /// palettes, then the PVS colouring.
    pub fn choices(game: Option<blam_tags::game::GameId>) -> Vec<DebugColour> {
        let mut out = Self::ALL.to_vec();
        if let Some(game) = game {
            out.extend(blam_sim::structures::structure_cluster_palettes::ClusterPaletteKind::of_game(game).iter().map(|&k| DebugColour::Palette(k)));
        }
        out.push(DebugColour::Pvs);
        out
    }

    /// Whether the colouring draws a remapped scene (cluster ids replaced:
    /// palette entries, the PVS set) rather than the level's own.
    pub fn remaps_clusters(self) -> bool {
        matches!(self, DebugColour::Palette(_) | DebugColour::Pvs)
    }

    /// B-2's plain colouring for it (the game frame's stand-in where a
    /// level has none: flat colours).
    pub fn plain(self) -> crate::render::render_plain::PlainColour {
        use crate::render::render_plain::PlainColour;
        match self {
            DebugColour::Game | DebugColour::FlatPart => PlainColour::Material,
            DebugColour::LightmapChecker => PlainColour::LightmapChecker,
            DebugColour::Cluster | DebugColour::Palette(_) | DebugColour::Pvs => PlainColour::Cluster,
        }
    }

    /// The name the panel shows.
    pub fn label(self) -> &'static str {
        match self {
            DebugColour::Game => "Game shaders",
            DebugColour::FlatPart => "Flat colour per part",
            DebugColour::LightmapChecker => "Lightmap UV checker",
            DebugColour::Cluster => "Cluster colour",
            DebugColour::Palette(kind) => kind.colouring_label(),
            DebugColour::Pvs => "PVS from a cluster",
        }
    }
}

/// The level's debug frame for `colour`: B-2's plain frame, no wireframe.
/// (The game frame needs the level: `LevelScene::frame`.)
pub fn debug_frame(colour: DebugColour) -> crate::render::render_stages::FrameDesc {
    crate::render::render_plain::plain_frame(colour.plain(), false)
}

/// A flat colour for `key`, sRGB bytes with alpha 255: hashed, kept away
/// from black and white.
pub fn key_colour(key: u32) -> [u8; 4] {
    let mut x = key.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    let channel = |shift: u32| 48 + ((x >> shift) & 0xFF) as u8 / 4 * 3;
    [channel(0), channel(8), channel(16), 255]
}

/// [`key_colour`] as a linear, opaque material colour.
pub fn material_colour(key: u32) -> [f32; 4] {
    let [r, g, b, _] = key_colour(key);
    let linear = |c: u8| (f32::from(c) / 255.0).powf(2.2);
    [linear(r), linear(g), linear(b), 1.0]
}


#[cfg(test)]
mod debug_colour_tests {
    use super::{DebugColour, debug_frame, key_colour, material_colour};

    #[test]
    fn each_colouring_is_its_own_plain_entry() {
        let entries: std::collections::HashSet<&str> =
            DebugColour::ALL.iter().filter(|c| **c != DebugColour::Game).map(|c| debug_frame(*c).stages[1].entry.0).collect();
        assert_eq!(entries.len(), 3, "the three colourings must differ");
        assert_eq!(debug_frame(DebugColour::Game).stages[1].entry, debug_frame(DebugColour::FlatPart).stages[1].entry, "without a level, the game frame stands in as flat colour");
        assert_eq!(debug_frame(DebugColour::Cluster).stages[0].name, "depth prepass");
        assert!(!debug_frame(DebugColour::FlatPart).stages.iter().any(|s| s.name == "wireframe"));
    }

    #[test]
    fn key_colours_are_stable_and_differ() {
        assert_eq!(key_colour(7), key_colour(7));
        assert_ne!(key_colour(7), key_colour(8));
        assert!(key_colour(0)[..3].iter().all(|&c| (48..=240).contains(&c)));
        let linear = material_colour(7);
        assert!(linear[..3].iter().all(|&c| c > 0.0 && c < 1.0) && linear[3] == 1.0);
    }
}
