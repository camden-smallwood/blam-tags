//! Ares `render/render_debug_structure`: structure debug coloring, cluster boxes, pathfinding and outside-the-BSP geometry.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use blam_sim::physics::collision_bsp::CollisionPlane;
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_pathfinding_view::LevelPathfinding;
use blam_sim::scenario::scenario_pvs::pvs_set;
use blam_sim::scenario::scenario_subjects::SubjectRef;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structure_cluster_palettes::{ClusterPaletteKind, ClusterPaletteTable};
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::math::real_math::Aabb;

use crate::render::render_debug_commands::{LabelRole, MARKER_HALF, OverlayOut, glyph_arrow};
use crate::render::render_instance::DrawableTags;
use crate::render::render_plain::PlainColor;
use crate::render::render_world::WorldRef;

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
    pub const EDGE_COLOR: [u8; 4] = [0, 255, 0, 255];
    /// The world bounds: `global_real_argb_red` (argb 1, 1, 0, 0).
    pub const WORLD_BOUNDS_COLOR: [u8; 4] = [255, 0, 0, 255];
    /// Halo CE's and Halo 2's invisible surfaces: argb 0.25, 1, 0, 0 (CE
    /// Sapien's `j_0`, Halo 2 MCC `0xD958B0`).
    pub const INVISIBLE_SURFACE_COLOR: [u8; 4] = [255, 0, 0, 64];

    fn point(p: RealPoint3d) -> [f32; 3] {
        [p.x, p.y, p.z]
    }

    /// The edges (and, Halo CE / Halo 2, the invisible surfaces) of each
    /// active BSP's structure collision.
    pub fn geometry_out<M>(level: &Level) -> OverlayOut<M> {
        let mut out = OverlayOut::default();
        let fill = fills_invisible_surfaces(level.scenario.game);
        out.lines.write_depth = lines_write_depth(level.scenario.game);
        for (_, collision) in level.collision.bsps.iter().filter(|(bsp, _)| level.active.contains(*bsp)) {
            let bsp = &collision.structure;
            for edge in &bsp.edges {
                let (Some(&a), Some(&z)) = (bsp.vertices.get(edge.start_vertex as usize), bsp.vertices.get(edge.end_vertex as usize)) else { continue };
                out.lines.line(point(a), point(z), EDGE_COLOR);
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
                    out.lines.triangle(polygon[0], pair[0], pair[1], INVISIBLE_SURFACE_COLOR);
                }
            }
        }
        out
    }

    /// What the camera outside the BSP adds: `geometry` and the bounds box.
    pub fn compose<M: Clone>(geometry: &OverlayOut<M>, bounds: Option<&Aabb>) -> OverlayOut<M> {
        let mut out = geometry.clone();
        if let Some(bounds) = bounds {
            out.lines.aabb(bounds, WORLD_BOUNDS_COLOR);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Sapien's cluster tools and structure debug views: the cluster palette and
// PVS colorings (a color per cluster, which the plain frame reads by the
// cluster it draws), portals (outline, with Sapien's 0–10 "Portal
// transparency" as a fan of lines at that opacity), unpainted clusters, the
// PVS set, structure markers, the collision edges, collision planes and
// pathfinding (`blam_sim::scenario::scenario_pathfinding_view`'s reader; Halo
// 4's Havok navmesh is not decoded).

/// The instances a coloring by cluster colors: the level's own geometry.
pub const STRUCTURE_TAGS: DrawableTags = DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE);

/// What a cluster is colored by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClusterKey {
    /// An entry of the palette: clusters that take the same one share a color.
    Entry(u16),
    /// The cluster whose PVS is shown.
    From,
    /// One in its set.
    Seen,
}

impl ClusterKey {
    /// The number the hash of the plain frame's cluster coloring (`id_color`) is
    /// taken of there, BSP x 65536 + cluster. A scenario has at most 32 BSPs, so
    /// 253 and 254 never take a real cluster's color by accident.
    fn id(self) -> u32 {
        let (bsp, cluster) = match self {
            Self::Entry(entry) => (0xFE_u32, entry),
            Self::From => (0xFD, 0),
            Self::Seen => (0xFD, 1),
        };
        bsp << 16 | u32::from(cluster)
    }

    /// The same hash as `id_color`, so that both colorings look alike.
    fn color(self) -> [u8; 4] {
        let mut x = self.id().wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        x = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277_803_737);
        x ^= x >> 22;
        let channel = |shift: u32| (((x >> shift) & 255) as f32 * 0.75 + 0.25 * 255.0).round() as u8;
        [channel(0), channel(8), channel(16), 255]
    }
}

/// A cluster without an entry or outside the PVS.
const NO_KEY_COLOR: [u8; 4] = [128, 128, 128, 255];

/// A color per cluster, active BSPs in the order of `SceneOrigins::cluster_counts`; gray
/// where the palette has no entry or the PVS row no bit. `None`: `color` needs none.
///
/// The bytes are linear light over 255, not sRGB-encoded: the plain frame shades
/// them and encodes its picture at the end. Alpha is 255.
pub fn cluster_colors(level: &Level, world: WorldRef<'_>, color: DebugColor, table: &ClusterPaletteTable, pvs_from: Option<ClusterReference>) -> Option<Arc<[[u8; 4]]>> {
    let counts = &world.assets.origins.cluster_counts;
    match color {
        DebugColor::Palette(kind) => Some(colors_of(counts, |cluster| palette_key(table, kind, cluster))),
        DebugColor::Pvs => {
            let from = pvs_from?;
            let set: HashSet<ClusterReference> = pvs_set(level, from).unwrap_or_default().into_iter().collect();
            Some(colors_of(counts, |cluster| pvs_key(from, &set, cluster)))
        }
        DebugColor::Game | DebugColor::FlatPart | DebugColor::LightmapChecker | DebugColor::Cluster => None,
    }
}

fn colors_of(counts: &[(BspIndex, usize)], key: impl Fn(ClusterReference) -> Option<ClusterKey>) -> Arc<[[u8; 4]]> {
    let clusters = counts.iter().flat_map(|&(bsp, count)| (0..count).map(move |cluster| ClusterReference { bsp, cluster: cluster as u16 }));
    clusters.map(|cluster| key(cluster).map_or(NO_KEY_COLOR, ClusterKey::color)).collect()
}

fn palette_key(table: &ClusterPaletteTable, kind: ClusterPaletteKind, cluster: ClusterReference) -> Option<ClusterKey> {
    table.entry(cluster, kind).map(|entry| ClusterKey::Entry(entry.min(u32::from(u16::MAX)) as u16))
}

fn pvs_key(from: ClusterReference, set: &HashSet<ClusterReference>, cluster: ClusterReference) -> Option<ClusterKey> {
    if cluster == from {
        Some(ClusterKey::From)
    } else {
        set.contains(&cluster).then_some(ClusterKey::Seen)
    }
}

/// What the pathfinding debug draws, in world lines, from
/// `blam_sim::scenario::scenario_pathfinding_view::read_level_pathfinding`
/// ([`PathfindingDraw::from_level`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PathfindingDraw {
    /// Sector outlines (closed), world space, and whether the sector is
    /// walkable.
    pub sectors: Vec<(Vec<[f32; 3]>, bool)>,
    /// Links flagged ledge or threshold (the plain links are the outlines).
    pub special_links: Vec<[[f32; 3]; 2]>,
    /// Sectors whose outline walk broke (`PathSector::broken`).
    pub broken: usize,
    /// Halo 4: the navmesh is Havok-serialized and not decoded: nothing is
    /// drawn; the count of meshes it holds, for the card.
    pub undecoded_navmeshes: usize,
}

impl PathfindingDraw {
    /// The level's pathfinding as lines: each BSP's sector outlines (the
    /// engine's link walk) and its ledge / threshold links.
    pub fn from_level(level: &LevelPathfinding) -> PathfindingDraw {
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

pub const PORTAL_COLOR: [u8; 4] = [64, 200, 255, 255];
pub const DOOR_PORTAL_COLOR: [u8; 4] = [255, 128, 32, 255];
pub const UNPAINTED_COLOR: [u8; 4] = [255, 48, 48, 255];
pub const PVS_FROM_COLOR: [u8; 4] = [255, 230, 32, 255];
pub const PVS_SET_COLOR: [u8; 4] = [64, 255, 96, 200];
pub const MARKER_COLOR: [u8; 4] = [255, 64, 255, 255];
pub const COLLISION_COLOR: [u8; 4] = [160, 160, 160, 160];
pub const COLLISION_PLANE_COLOR: [u8; 4] = [255, 160, 220, 255];
pub const PATHFINDING_COLOR: [u8; 4] = [80, 255, 200, 220];
pub const PATHFINDING_BLOCKED_COLOR: [u8; 4] = [255, 96, 96, 220];
pub const PATHFINDING_LINK_COLOR: [u8; 4] = [255, 255, 255, 220];

/// A point as an array.
fn structure_point(p: RealPoint3d) -> [f32; 3] {
    [p.x, p.y, p.z]
}

/// Each cluster's world box: the union of its structure instances' boxes
/// (every game draws its clusters as instances carrying their cluster);
/// a cluster with none takes its sbsp `bounds` when they hold a volume.
pub fn cluster_boxes(level: &Level, world: WorldRef<'_>) -> HashMap<ClusterReference, Aabb> {
    let mut out: HashMap<ClusterReference, Aabb> = HashMap::new();
    for (_, instance) in world.instances.iter() {
        let (Some((bsp, cluster)), true) = (instance.cluster, instance.tags.intersects(DrawableTags::STRUCTURE)) else { continue };
        let placed = world.mesh(instance.mesh).desc.bounds.transformed(&instance.transform);
        let entry = out.entry(ClusterReference { bsp, cluster }).or_insert(Aabb::EMPTY);
        *entry = entry.union(placed);
    }
    for b in &level.bsps {
        for (c, info) in b.structure.clusters.iter().enumerate() {
            let key = ClusterReference { bsp: b.index, cluster: c as u16 };
            let stored = Aabb { min: std::array::from_fn(|i| info.bounds[i].lower), max: std::array::from_fn(|i| info.bounds[i].upper) };
            let volume = (0..3).all(|i| stored.max[i] > stored.min[i] && stored.max[i] < 1e18);
            if volume && out.get(&key).is_none_or(Aabb::is_empty) {
                out.insert(key, stored);
            }
        }
    }
    out
}

/// Every portal of the active BSPs: its outline (door portals in their
/// own color) and, when `transparency` (0–10) is above 0, a fan from its
/// centroid at that opacity, the lines' stand-in for Sapien's filled
/// plane.
pub fn portals_out(level: &Level, transparency: u8) -> OverlayOut {
    let mut out = OverlayOut::default();
    let fill = (u32::from(transparency.min(10)) * 255 / 10) as u8;
    for b in &level.portals.bsps {
        for portal in &b.portals {
            let color = if portal.flags.door { DOOR_PORTAL_COLOR } else { PORTAL_COLOR };
            let vertices: Vec<[f32; 3]> = portal.vertices.iter().copied().map(structure_point).collect();
            for (i, &v) in vertices.iter().enumerate() {
                out.lines.line(v, vertices[(i + 1) % vertices.len()], color);
            }
            if fill > 0 && vertices.len() >= 3 {
                let center = structure_point(portal.centroid);
                for &v in &vertices {
                    out.lines.line(center, v, [color[0], color[1], color[2], fill]);
                }
            }
        }
    }
    out
}

/// Boxes round the clusters that take no entry of `kind`.
pub fn unpainted_out(level: &Level, world: WorldRef<'_>, table: &ClusterPaletteTable, kind: ClusterPaletteKind) -> OverlayOut {
    let mut out = OverlayOut::default();
    let boxes = cluster_boxes(level, world);
    for c in table.unpainted(kind) {
        if let Some(b) = boxes.get(&c) {
            out.lines.aabb(b, UNPAINTED_COLOR);
        }
    }
    out
}

/// The PVS from `from`: its set's boxes, the chosen cluster's own box and
/// its label. Nothing where the level stores no PVS.
pub fn pvs_out(level: &Level, world: WorldRef<'_>, from: ClusterReference) -> OverlayOut {
    let mut out = OverlayOut::default();
    let Some(set) = pvs_set(level, from) else { return out };
    let boxes = cluster_boxes(level, world);
    for c in set.iter().filter(|&&c| c != from) {
        if let Some(b) = boxes.get(c) {
            out.lines.aabb(b, PVS_SET_COLOR);
        }
    }
    if let Some(b) = boxes.get(&from) {
        out.lines.aabb(b, PVS_FROM_COLOR);
        let subject = Some(SubjectRef::Cluster { bsp: from.bsp, cluster: from.cluster });
        out.label(b.center(), format!("PVS from cluster {}:{} ({} visible)", from.bsp, from.cluster, set.len()), PVS_FROM_COLOR, LabelRole::Name, subject);
    }
    out
}

/// The active BSPs' structure markers: a cross, the facing (the rotation
/// applied to +x) and the name.
pub fn markers_out(level: &Level) -> OverlayOut {
    let mut out = OverlayOut::default();
    for b in &level.bsps {
        for marker in &b.structure.markers {
            let p = structure_point(marker.position);
            out.lines.cross(p, MARKER_HALF * 2.0, MARKER_COLOR);
            let q = marker.rotation;
            let (i, j, k, w) = (q.i, q.j, q.k, q.w);
            let forward = [1.0 - 2.0 * (j * j + k * k), 2.0 * (i * j + w * k), 2.0 * (i * k - w * j)];
            glyph_arrow(&mut out.lines, p, forward, 0.5, MARKER_COLOR);
            out.label(p, marker.name.clone(), MARKER_COLOR, LabelRole::Name, None);
        }
    }
    out
}

/// Every collision edge of the active BSPs' structure collision (the
/// instanced geometry's own collision is not drawn).
pub fn collision_out(level: &Level) -> OverlayOut {
    let mut out = OverlayOut::default();
    for (_, collision) in &level.collision.bsps {
        let bsp = &collision.structure;
        for edge in &bsp.edges {
            let (Some(&a), Some(&z)) = (bsp.vertices.get(edge.start_vertex as usize), bsp.vertices.get(edge.end_vertex as usize)) else { continue };
            out.lines.line(structure_point(a), structure_point(z), COLLISION_COLOR);
        }
    }
    out
}

/// The collision planes: each square, a diagonal, its normal and name.
pub fn planes_out(planes: &[CollisionPlane]) -> OverlayOut {
    let mut out = OverlayOut::default();
    for plane in planes {
        let c = plane.corners();
        for i in 0..4 {
            out.lines.line(c[i], c[(i + 1) % 4], COLLISION_PLANE_COLOR);
        }
        out.lines.line(c[0], c[2], COLLISION_PLANE_COLOR);
        let n = plane.unit_normal();
        glyph_arrow(&mut out.lines, plane.point, n, plane.half_extent * 0.5, COLLISION_PLANE_COLOR);
        out.label(plane.point, plane.name.clone(), COLLISION_PLANE_COLOR, LabelRole::Name, None);
    }
    out
}

/// The pathfinding lines: sector outlines (walkable or not) and the
/// ledge / threshold links.
pub fn pathfinding_out(draw: &PathfindingDraw) -> OverlayOut {
    let mut out = OverlayOut::default();
    for (sector, walkable) in &draw.sectors {
        let color = if *walkable { PATHFINDING_COLOR } else { PATHFINDING_BLOCKED_COLOR };
        for (i, &v) in sector.iter().enumerate() {
            out.lines.line(v, sector[(i + 1) % sector.len()], color);
        }
    }
    for &[a, b] in &draw.special_links {
        out.lines.line(a, b, PATHFINDING_LINK_COLOR);
    }
    out
}

#[cfg(test)]
mod structure_overlay_tests {
    use blam_sim::structures::structure_cluster_palettes::{BspPaletteRows, ClusterPaletteRow, PALETTE_SLOTS};

    use super::*;

    fn row(entries: &[(ClusterPaletteKind, u32)]) -> ClusterPaletteRow {
        let mut r: ClusterPaletteRow = [None; PALETTE_SLOTS];
        for &(k, e) in entries {
            r[k.slot()] = Some(e);
        }
        r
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

    /// Clusters with equal entries share a color, different entries differ (the
    /// control), an unpainted one is gray, and BSPs follow each other as counted.
    #[test]
    fn a_palette_colors_by_its_entries() {
        let t = table();
        let of = |kind| colors_of(&[(3, 1), (0, 4)], |cluster| palette_key(&t, kind, cluster));
        let weather = of(ClusterPaletteKind::Weather);
        assert_eq!(weather.len(), 5);
        assert_eq!(weather[0], NO_KEY_COLOR, "a BSP the table does not have");
        assert_eq!(weather[1], weather[3], "clusters 0 and 2 take weather 1");
        assert_ne!(weather[1], weather[2], "control: entries 1 and 4 must differ");
        assert_eq!(weather[4], NO_KEY_COLOR, "unpainted cluster 3");
        let atmosphere = of(ClusterPaletteKind::Atmosphere);
        assert_ne!(atmosphere[1], atmosphere[3], "another palette: clusters 0 and 2 no longer agree");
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
    fn the_pvs_colors_the_cluster_its_set_and_the_rest() {
        let from = ClusterReference { bsp: 0, cluster: 1 };
        let set: HashSet<_> = [from, ClusterReference { bsp: 0, cluster: 2 }].into_iter().collect();
        let colors = colors_of(&[(0, 4)], |cluster| pvs_key(from, &set, cluster));
        assert_eq!(*colors, [NO_KEY_COLOR, ClusterKey::From.color(), ClusterKey::Seen.color(), NO_KEY_COLOR]);
        assert_ne!(colors[1], colors[2]);
    }

    /// The copy of the hash follows the shader's `id_color`: its constants and
    /// its gray are in the WGSL.
    #[test]
    fn the_hash_is_the_shaders() {
        let color = ClusterKey::Entry(1).color();
        assert!(color[..3].iter().all(|&c| c >= 63) && color != ClusterKey::Entry(4).color());
        let wgsl = crate::render::render_plain::PLAIN_WGSL;
        for constant in ["747796405u", "2891336453u", "277803737u", "(x >> 22u) ^ x", "0.75 + 0.25", "vec3<f32>(0.5, 0.5, 0.5)"] {
            assert!(wgsl.contains(constant), "`id_color` no longer has {constant}: update `ClusterKey::color`");
        }
    }

    #[test]
    fn coloring_choices_per_game() {
        let ce = DebugColor::choices(Some(GameId::HaloCe));
        assert!(ce.contains(&DebugColor::Palette(ClusterPaletteKind::Fog)));
        assert!(!ce.contains(&DebugColor::Palette(ClusterPaletteKind::Acoustics)), "control: CE has no acoustics palette");
        let h4 = DebugColor::choices(Some(GameId::Halo4));
        assert!(!h4.contains(&DebugColor::Palette(ClusterPaletteKind::Weather)), "Halo 4's Sapien paints no weather");
        assert!(h4.contains(&DebugColor::Pvs));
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
// The level view's debug colorings: per-part flat color, lightmap-UV checker,
// cluster color, a cluster palette's entries or the PVS from a cluster, each a
// plain frame (`render::views::render_plain_frame::plain_level_frame`).

/// How the level view draws: the game's own frame, or a debug coloring.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum DebugColor {
    /// The game's frame; a level with none draws [`Self::FlatPart`].
    #[default]
    Game,
    /// A flat color per part, by its material.
    FlatPart,
    /// A checker over the lightmap texcoords.
    LightmapChecker,
    /// A color per cluster.
    Cluster,
    /// A color per entry of one cluster palette (Sapien's cluster
    /// properties / cluster palettes): clusters that take the same entry share a
    /// color, unpainted (NONE) clusters are gray. The colors are
    /// [`cluster_colors`], which the host hands on in
    /// [`OverlayInput::cluster_colors`](crate::render::render_debug::OverlayInput::cluster_colors).
    Palette(ClusterPaletteKind),
    /// The PVS from a chosen cluster (Sapien's `pvs!` debug): the chosen
    /// cluster, the clusters its stored PVS row holds, and the rest gray.
    /// Drawn as [`Self::Palette`] is.
    Pvs,
}

impl DebugColor {
    /// The colorings every level offers (the Level card's list). The
    /// palette and PVS colorings depend on the game and the level and are
    /// offered by the Clusters card ([`Self::choices`]).
    pub const ALL: [DebugColor; 4] = [DebugColor::Game, DebugColor::FlatPart, DebugColor::LightmapChecker, DebugColor::Cluster];

    /// Every coloring for `game`: [`Self::ALL`], the game's cluster
    /// palettes, then the PVS coloring.
    pub fn choices(game: Option<GameId>) -> Vec<DebugColor> {
        let mut out = Self::ALL.to_vec();
        if let Some(game) = game {
            out.extend(ClusterPaletteKind::of_game(game).iter().map(|&k| DebugColor::Palette(k)));
        }
        out.push(DebugColor::Pvs);
        out
    }

    /// What the plain frame colors by for it (the game frame's stand-in where a
    /// level has none: flat colors).
    pub fn plain(self) -> PlainColor {
        match self {
            DebugColor::Game | DebugColor::FlatPart => PlainColor::Material,
            DebugColor::LightmapChecker => PlainColor::LightmapChecker,
            DebugColor::Cluster | DebugColor::Palette(_) | DebugColor::Pvs => PlainColor::Cluster,
        }
    }

    /// The name the panel shows.
    pub fn label(self) -> &'static str {
        match self {
            DebugColor::Game => "Game shaders",
            DebugColor::FlatPart => "Flat color per part",
            DebugColor::LightmapChecker => "Lightmap UV checker",
            DebugColor::Cluster => "Cluster color",
            DebugColor::Palette(kind) => kind.coloring_label(),
            DebugColor::Pvs => "PVS from a cluster",
        }
    }
}

/// A flat color for `key`, sRGB bytes with alpha 255: hashed, kept away
/// from black and white.
pub fn key_color(key: u32) -> [u8; 4] {
    let mut x = key.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    let channel = |shift: u32| 48 + ((x >> shift) & 0xFF) as u8 / 4 * 3;
    [channel(0), channel(8), channel(16), 255]
}

/// [`key_color`] as a linear, opaque material color.
pub fn material_color(key: u32) -> [f32; 4] {
    let [r, g, b, _] = key_color(key);
    let linear = |c: u8| (f32::from(c) / 255.0).powf(2.2);
    [linear(r), linear(g), linear(b), 1.0]
}

#[cfg(test)]
mod debug_color_tests {
    use super::{key_color, material_color};

    #[test]
    fn key_colors_are_stable_and_differ() {
        assert_eq!(key_color(7), key_color(7));
        assert_ne!(key_color(7), key_color(8));
        assert!(key_color(0)[..3].iter().all(|&c| (48..=240).contains(&c)));
        let linear = material_color(7);
        assert!(linear[..3].iter().all(|&c| c > 0.0 && c < 1.0) && linear[3] == 1.0);
    }
}
