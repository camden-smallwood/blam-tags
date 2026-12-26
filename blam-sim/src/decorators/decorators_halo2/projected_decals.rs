//! Halo 2's projected decals: the boxes of `decorators[0]/decals`, each of
//! which cuts its sprite out of the level's drawn triangles.
//!
//! No tag keeps the cut. MCC Halo 2 Sapien makes it when a structure loads and
//! after each edit, as it fills a leaf's cache block (`0x806540`, `0x8067C0`;
//! `decoratorutils.cpp` `0x82FA30`, `0x830A60`, `0x82FF70`). These are not the
//! scenario's `decals`, which `structure_runtime_decals_halo2` makes.

use std::collections::HashMap;

use blam_tags::TagStruct;
use blam_tags::math::RealMatrix4x3;
use blam_tags::math::real_math::{cross, dot, length, minus, normalize3d, plus_scaled};
use blam_tags::render_geometry::{GeometryPiece, RenderMeshView};
use blam_tags_definitions::runtime::TagReference;

use super::geometry::vertex_color;
use super::placement::{CELL, placement_colour};
use super::{DecoratorGroup, Halo2Decorators};
use crate::decorators::decorator_tag_definitions_halo2::{ClassKind, Halo2Set, Permutation, WHOLE_IMAGE};
use crate::geometry::geometry_sampling::{StoredTexels, vertices_of};
use crate::geometry::geometry_sampling_halo2::{halo2_texel, lightmaps_available, point_in_triangle};
use crate::math::convex_hulls::clip_polygon_to_hull;
use crate::physics::bsp2d::{PROJECTION_AXES, project_point, projection_axis, projection_sign};
use crate::physics::collision_instanced_geometry::to_world;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_lightmap::{LightmapKind, LightmapRecord};
use crate::scenario::scenario_zone_state::{Level, LoadedBsp};
use crate::structures::cluster_partitions::{engine_point, structure_clusters_in_sphere};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::Tags;

type V3 = [f32; 3];

/// The most vertices one decal cuts; a triangle whose share would pass it is
/// left out and the next is tried (`0x8067C0` gives it to `0x82FA30`).
const MAXIMUM_DECAL_VERTICES: usize = 384;
/// The most clusters one decal's sphere reaches (`0x82FA30`).
const MAXIMUM_CLUSTERS: usize = 512;
/// A box thinner than this on any axis cuts nothing (`0x8067C0`).
const THINNEST_EXTENT: f32 = 1e-4;
/// How far a triangle must face the box: the cosine from its normal to the
/// projection's reverse (`0x82FF70`).
const LEAST_FACING: f32 = 0.35;
/// What `0x82FF70` clips with: the tolerance and the most vertices, those of
/// a quad cut by three edges.
const CLIP_EPSILON: f32 = 0.001;
const MAXIMUM_CLIPPED: usize = 7;
/// Under this a plane does not cross its own dominant axis (`0x82FF70`).
const FLAT_AXIS: f32 = 1e-4;

/// The sprite's bits that also pick the tint (`0x8067C0`).
const TINT_BITS: u8 = 7;
const WHITE: u32 = 0x00FF_FFFF;
const BLACK: u32 = 0;

/// One `decorator_projected_decal_block` element.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ProjectedDecal {
    /// An index into [`Halo2Decorators::palette`].
    pub set: Option<u8>,
    pub class: u8,
    pub permutation: u8,
    /// Which sprite of the permutation's sequence, past its count around again.
    pub sprite_index: u8,
    pub position: V3,
    pub left: V3,
    pub up: V3,
    /// Half the box's edges: along the projection, across the sprite, down it.
    pub extents: V3,
}

impl ProjectedDecal {
    pub fn read(element: &TagStruct<'_>) -> Self {
        Self {
            set: element.index("decorator set").and_then(|index| u8::try_from(index).ok()),
            class: element.int("decorator class") as u8,
            permutation: element.int("decorator permutation") as u8,
            sprite_index: element.int("sprite index") as u8,
            position: element.read_point3d("position").to_array(),
            left: element.read_vec3("left").to_array(),
            up: element.read_vec3("up").to_array(),
            extents: element.read_vec3("extents").to_array(),
        }
    }

    /// Whether `0x8067C0` cuts it for `group` in the leaf whose least corner
    /// is `corner`.
    fn is_of(&self, group: &DecoratorGroup, corner: V3) -> bool {
        let leaf = |at: V3| at.map(|c| (c / CELL).floor());
        (self.set, self.class, self.permutation) == (group.set, group.decorator_type, group.class) && leaf(self.position) == leaf(corner)
    }
}

/// One corner of a cut triangle, in the world.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectedVertex {
    pub position: V3,
    pub texcoord: [f32; 2],
    pub color: V3,
}

/// What one group draws: every decal of its leaf and type.
#[derive(Debug, Clone)]
pub struct ProjectedDecalMesh {
    /// The octree leaf and its least corner.
    pub cell: u16,
    pub corner: V3,
    pub set: u8,
    pub class: usize,
    pub permutation: usize,
    /// A triangle list, its colors as [`vertex_color`] packs them.
    pub vertices: Vec<ProjectedVertex>,
}

/// A decal's box. Its frame is the record's with left and up exchanged, as
/// `0x8067C0` hands it over.
struct Projector {
    position: V3,
    forward: V3,
    left: V3,
    up: V3,
    extents: V3,
}

impl Projector {
    fn new(decal: &ProjectedDecal) -> Option<Self> {
        if decal.extents.iter().any(|extent| extent.abs() < THINNEST_EXTENT) {
            return None;
        }
        let ((left, _), (up, _)) = (normalize3d(decal.up), normalize3d(decal.left));
        let (forward, _) = normalize3d(cross(left, up));
        Some(Self { position: decal.position, forward, left, up, extents: decal.extents })
    }

    /// Whether the box and a triangle touch (`0x83DFC0`): no axis of the box,
    /// of the triangle's plane or across two of their edges parts them.
    fn touches(&self, triangle: [V3; 3]) -> bool {
        let corners = triangle.map(|corner| {
            let from = minus(corner, self.position);
            [self.forward, self.left, self.up].map(|axis| dot(from, axis))
        });
        let edges = [minus(corners[1], corners[0]), minus(corners[2], corners[1]), minus(corners[0], corners[2])];
        let boxes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let across = edges.into_iter().flat_map(|edge| boxes.map(|axis| cross(axis, edge)));
        across.chain(boxes).chain([cross(edges[0], edges[1])]).all(|axis| {
            let reach: f32 = (0..3).map(|k| axis[k].abs() * self.extents[k]).sum();
            let along = corners.map(|corner| dot(corner, axis));
            let (least, most) = (along[0].min(along[1]).min(along[2]), along[0].max(along[1]).max(along[2]));
            least <= reach && most >= -reach
        })
    }

    /// Where a point stands on the sprite, 0 to 1 over the box (`0x830A60`).
    fn texcoord(&self, point: V3) -> [f32; 2] {
        let to = minus(self.position, point);
        [dot(to, self.left) / self.extents[1] * 0.5 + 0.5, dot(to, self.up) / self.extents[2] * 0.5 + 0.5]
    }

    /// What of one triangle the box's sprite covers, as a fan of triangles
    /// about its middle (`0x82FF70`); `colors` at the triangle's corners.
    fn cut(&self, triangle: [V3; 3], colors: [V3; 3]) -> Vec<ProjectedVertex> {
        let [a, b, c] = triangle;
        let (normal, _) = normalize3d(cross(minus(b, a), minus(c, a)));
        let distance = dot(normal, a);
        let along = dot(normal, self.forward);
        if -along < LEAST_FACING {
            return Vec::new();
        }
        let [_, y, z] = self.extents;
        let quad = [[y, z], [y, -z], [-y, -z], [-y, z]].map(|[across, down]| {
            let corner = plus_scaled(plus_scaled(self.position, self.left, across), self.up, down);
            plus_scaled(corner, self.forward, -(dot(normal, corner) - distance) / along)
        });
        let axis = projection_axis(normal);
        let sign = projection_sign(normal, axis, false);
        let flat = |point: V3| project_point(point, axis, sign);
        let clipped = clip_polygon_to_hull(&quad.map(flat), &triangle.map(flat), CLIP_EPSILON, MAXIMUM_CLIPPED);
        if clipped.is_empty() {
            return Vec::new();
        }
        let (u, v) = PROJECTION_AXES[axis][usize::from(sign)];
        let lifted = |point: [f32; 2]| {
            let mut out = [0.0; 3];
            (out[u], out[v]) = (point[0], point[1]);
            if normal[axis].abs() >= FLAT_AXIS {
                out[axis] = (distance - normal[u] * point[0] - normal[v] * point[1]) / normal[axis];
            }
            out
        };
        let texcoords = triangle.map(|corner| self.texcoord(corner));
        let vertex = |position: V3| {
            // A point its test turns away takes the first corner's values.
            let (s, t) = point_in_triangle(position, a, b, c).unwrap_or_default();
            ProjectedVertex { position, texcoord: weighted(texcoords, s, t), color: weighted(colors, s, t) }
        };
        let share = 1.0 / clipped.len() as f32;
        let middle = clipped.iter().fold([0.0f32; 2], |sum, point| [sum[0] + point[0], sum[1] + point[1]]).map(|sum| sum * share);
        let middle = vertex(lifted(middle));
        let rim: Vec<ProjectedVertex> = clipped.into_iter().map(|point| vertex(lifted(point))).collect();
        (0..rim.len()).flat_map(|k| [middle, rim[k], rim[(k + 1) % rim.len()]]).collect()
    }

    /// Adds what the box cuts of `triangles`, each with its corners' colors,
    /// to one decal's vertices.
    fn cut_all(&self, triangles: impl Iterator<Item = ([V3; 3], [V3; 3])>, out: &mut Vec<ProjectedVertex>) {
        for (triangle, colors) in triangles {
            let cut = self.cut(triangle, colors);
            if out.len() + cut.len() <= MAXIMUM_DECAL_VERTICES {
                out.extend(cut);
            }
        }
    }
}

/// `a + (b − a)·s + (c − a)·t`.
fn weighted<const N: usize>([a, b, c]: [[f32; N]; 3], s: f32, t: f32) -> [f32; N] {
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * s + (c[k] - a[k]) * t)
}

/// What lights a section's corners (`0x8307D0`). For a `p8` page the game takes
/// a constant (`0xA6C030`, a stub); no lightmap of the kit has one.
enum SectionLight<'a> {
    /// The BSP's lightmaps are not available.
    White,
    /// The page of its cluster's or instance's record. A record without one,
    /// as a per-vertex instance's, gives black.
    Page(Option<&'a StoredTexels>),
}

impl SectionLight<'_> {
    fn word(&self, texcoord: [f32; 2]) -> u32 {
        match self {
            Self::White => WHITE,
            Self::Page(page) => page.and_then(|page| halo2_texel(page, texcoord)).map_or(BLACK, |[r, g, b, _]| {
                [r, g, b].into_iter().fold(0, |word, channel| (word << 8) | (channel * 255.0).round() as u32)
            }),
        }
    }
}

/// The lightmap pages the decals' sections use, each read once.
type Pages = HashMap<(BspIndex, u32), Option<StoredTexels>>;

fn section_light<'a>(bsp: &LoadedBsp, record: Option<&LightmapRecord>, tags: &Tags, pages: &'a mut Pages) -> SectionLight<'a> {
    let Some(lightmap) = bsp.lightmap.as_deref().filter(|lightmap| lightmaps_available(Some(lightmap))) else {
        return SectionLight::White;
    };
    let image = record.and_then(|record| u32::try_from(record.bitmap_index?).ok());
    let (Some(image), LightmapKind::Halo2 { bitmaps, .. }) = (image, &lightmap.kind) else { return SectionLight::Page(None) };
    SectionLight::Page(pages.entry((bsp.index, image)).or_insert_with(|| StoredTexels::load(tags, bitmaps, image)).as_ref())
}

/// The triangles of a section that the box touches, in the world.
fn touched<'a>(
    projector: &'a Projector,
    view: RenderMeshView<'a>,
    transform: Option<&'a RealMatrix4x3>,
    color: impl Fn([f32; 2]) -> V3 + 'a,
) -> impl Iterator<Item = ([V3; 3], [V3; 3])> + 'a {
    (0..view.triangle_count()).filter_map(move |triangle| {
        let vertices = vertices_of(view, triangle)?;
        let corners = vertices.map(|vertex| {
            let position = view.position(vertex);
            transform.map_or(position, |transform| to_world(transform, position))
        });
        projector.touches(corners).then(|| (corners, vertices.map(|vertex| color(view.lightmap_texcoord(vertex)))))
    })
}

/// The cluster the box's middle is in.
fn cluster_at(level: &Level, point: V3) -> Option<ClusterReference> {
    level.bsps.iter().find_map(|bsp| {
        let collision = level.collision.bsp(bsp.index)?;
        let cluster = collision.cluster_of_leaf(collision.structure.bsp3d_test_point(engine_point(point))?)?;
        Some(ClusterReference { bsp: bsp.index, cluster })
    })
}

/// What one decal cuts of the clusters its sphere reaches and of the instances
/// each lists (`0x82FA30`). An instance that two of them list is cut twice, as
/// in the game. A decal outside the level cuts nothing.
fn cut_level(level: &Level, decal: &ProjectedDecal, permutation: &Permutation, tags: &Tags, pages: &mut Pages) -> Vec<ProjectedVertex> {
    let mut out = Vec::new();
    let (Some(projector), Some(start)) = (Projector::new(decal), cluster_at(level, decal.position)) else { return out };
    let color = |light: &SectionLight<'_>, texcoord: [f32; 2]| {
        let light = light.word(texcoord);
        placement_colour(permutation.tints, permutation.base_map_tint, permutation.lightmap_tint, decal.sprite_index & TINT_BITS, WHITE, light)
    };
    let mut section = |bsp: &LoadedBsp, mesh: Option<u16>, transform: Option<&RealMatrix4x3>, record: Option<&LightmapRecord>| {
        let piece = mesh.and_then(|mesh| bsp.geometry.mesh(usize::from(mesh))?.pieces.first());
        let Some(view) = piece.map(GeometryPiece::view) else { return };
        let light = section_light(bsp, record, tags, pages);
        projector.cut_all(touched(&projector, view, transform, |texcoord| color(&light, texcoord)), &mut out);
    };
    let reached = structure_clusters_in_sphere(&level.portals, start, engine_point(decal.position), length(decal.extents), MAXIMUM_CLUSTERS);
    for ClusterReference { bsp, cluster } in reached {
        let Some(bsp) = level.bsps.iter().find(|loaded| loaded.index == bsp) else { continue };
        let number = usize::from(cluster);
        let Some(cluster) = bsp.structure.clusters.get(number) else { continue };
        let lightmap = bsp.lightmap.as_deref();
        section(bsp, cluster.mesh, None, lightmap.and_then(|lightmap| lightmap.clusters.get(number)));
        for number in cluster.instance_buckets.iter().flat_map(|bucket| &bucket.instances).map(|&number| usize::from(number)) {
            let Some(instance) = bsp.structure.instances.get(number) else { continue };
            let definition = instance.definition.and_then(|definition| bsp.structure.definitions.get(usize::from(definition)));
            let record = lightmap.and_then(|lightmap| lightmap.instances.get(number));
            section(bsp, definition.and_then(|definition| definition.mesh), Some(&instance.transform), record);
        }
    }
    out
}

/// The groups that draw projected decals, each with its leaf and that leaf's
/// least corner.
///
/// The draw passes over a group whose `decorator count` is 0 (`0x820280`,
/// tag_test `0x6BE220`), though the cut does not ask for one: a projected
/// decal shows only where its group also holds placements.
fn drawn_groups(decorators: &Halo2Decorators) -> impl Iterator<Item = (u16, V3, &DecoratorGroup)> {
    decorators.leaf_cells().into_iter().flat_map(move |(cell, corner)| {
        let leaf = decorators.cells.get(usize::from(cell)).filter(|leaf| leaf.cache_block.is_some());
        let groups = leaf.and_then(|leaf| decorators.groups.get(leaf.group_start as usize..)?.get(..usize::from(leaf.group_count)));
        let block = leaf.and_then(|leaf| leaf.cache_block);
        groups.unwrap_or_default().iter().filter(move |group| group.count > 0 && group.cache_block == block).map(move |group| (cell, corner, group))
    })
}

/// Every projected decal the level draws, cut from its active BSPs.
pub fn projected_decal_meshes(level: &Level, decorators: &Halo2Decorators, tags: &Tags) -> Vec<ProjectedDecalMesh> {
    if decorators.projected_decals.is_empty() {
        return Vec::new();
    }
    let mut pages = Pages::new();
    let mesh = |(cell, corner, group): (u16, V3, &DecoratorGroup)| {
        let set_index = group.set?;
        let tag: &TagReference = decorators.palette.get(usize::from(set_index))?.as_ref()?;
        let mut decals = decorators.projected_decals.iter().filter(|decal| decal.is_of(group, corner)).peekable();
        decals.peek()?;
        let set = tags.noted(tags.runtime::<Halo2Set>(tag, &()))?;
        let (class, permutation) = (usize::from(group.decorator_type), usize::from(group.class));
        let entry = set.classes.get(class).filter(|entry| entry.kind == Some(ClassKind::ProjectedDecal))?;
        let look = entry.permutations.get(permutation)?;
        let shader = look.shader.filter(|&shader| set.shaders.get(shader).is_some_and(|path| !path.is_empty()))?;
        let sprites = set.plates.get(shader).and_then(Option::as_ref).and_then(|plate| plate.sequences.get(look.index));
        let mut vertices = Vec::new();
        for decal in decals {
            let sprite = sprites.filter(|sprites| !sprites.is_empty()).map_or(WHOLE_IMAGE, |sprites| sprites[usize::from(decal.sprite_index) % sprites.len()]);
            vertices.extend(cut_level(level, decal, look, tags, &mut pages).into_iter().map(|vertex| on_sprite(vertex, sprite.bounds)));
        }
        (!vertices.is_empty()).then_some(ProjectedDecalMesh { cell, corner, set: set_index, class, permutation, vertices })
    };
    drawn_groups(decorators).filter_map(mesh).collect()
}

/// A cut vertex as the cache keeps it (`0x8067C0`): its place on the sprite's
/// part of the plate, its color in bytes.
fn on_sprite(vertex: ProjectedVertex, [left, right, top, bottom]: [f32; 4]) -> ProjectedVertex {
    let [u, v] = vertex.texcoord;
    let [r, g, b, _] = vertex_color(vertex.color);
    ProjectedVertex { texcoord: [u * (right - left) + left, v * (bottom - top) + top], color: [r, g, b], ..vertex }
}

#[cfg(test)]
mod tests {
    use blam_tags::TagFile;

    use super::*;
    use crate::decorators::decorators_halo2::DecoratorCell;
    use crate::tag_files::test_kits::definitions_root;

    /// A box over the floor that projects straight down, half a unit across.
    fn downward() -> ProjectedDecal {
        ProjectedDecal { set: Some(0), left: [1.0, 0.0, 0.0], up: [0.0, 1.0, 0.0], extents: [1.0, 0.5, 0.25], ..ProjectedDecal::default() }
    }

    const FLOOR: [V3; 3] = [[-10.0, -10.0, 0.0], [10.0, -10.0, 0.0], [0.0, 10.0, 0.0]];
    const COLORS: [V3; 3] = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

    /// The floor turned about x, so that it faces the box by `angle`'s cosine.
    fn tipped(angle: f32) -> [V3; 3] {
        FLOOR.map(|[x, y, _]| [x, y * angle.cos(), y * angle.sin()])
    }

    #[test]
    fn a_floor_takes_the_boxs_sprite() {
        let projector = Projector::new(&downward()).unwrap();
        assert_eq!(projector.forward, [0.0, 0.0, -1.0], "across `up` and `left`");
        assert!(projector.touches(FLOOR));
        let cut = projector.cut(FLOOR, COLORS);
        assert_eq!(cut.len(), 12, "four corners about the middle");
        let middle = cut[0];
        assert!(middle.position.iter().all(|c| c.abs() < 1e-6) && middle.texcoord.iter().all(|c| (c - 0.5).abs() < 1e-4), "{middle:?}");
        for vertex in &cut {
            let [x, y, z] = vertex.position;
            // The record's `up` runs across the sprite and its `left` down it,
            // both against the axis.
            assert!((vertex.texcoord[0] - (0.5 - y)).abs() < 1e-4 && (vertex.texcoord[1] - (0.5 - 2.0 * x)).abs() < 1e-4, "{vertex:?}");
            assert!(x.abs() < 0.2501 && y.abs() < 0.5001 && z == 0.0, "{vertex:?}");
            // The floor's colors, by the same weights.
            assert!((vertex.color[1] - (y + 10.0) / 20.0).abs() < 1e-5, "{vertex:?}");
        }
        for triangle in cut.as_chunks::<3>().0 {
            let [a, b, c] = triangle.map(|vertex| vertex.position);
            assert!(cross(minus(b, a), minus(c, a))[2] > 0.0, "faces as the floor does");
        }
    }

    #[test]
    fn a_triangle_facing_too_far_away_takes_none() {
        let projector = Projector::new(&downward()).unwrap();
        let limit = LEAST_FACING.acos();
        assert!(!projector.cut(tipped(limit - 0.01), COLORS).is_empty());
        assert!(projector.cut(tipped(limit + 0.01), COLORS).is_empty());
        let [a, b, c] = FLOOR;
        assert!(projector.cut([a, c, b], COLORS).is_empty(), "its back");
    }

    #[test]
    fn the_box_touches_only_what_reaches_it() {
        let projector = Projector::new(&downward()).unwrap();
        let raised = |z: f32| FLOOR.map(|[x, y, _]| [x, y, z]);
        assert!(projector.touches(raised(1.0)) && projector.touches(raised(-1.0)), "on its faces");
        assert!(!projector.touches(raised(1.01)));
        // Its bounds meet the box; the slanted edge passes the box's corner.
        let past = |by: f32| [[by, 0.0, 0.0], [0.0, by, 0.0], [by, by, 0.0]];
        assert!(projector.touches(past(0.74)));
        assert!(!projector.touches(past(0.76)));
    }

    #[test]
    fn a_thin_box_cuts_nothing() {
        for axis in 0..3 {
            let mut decal = downward();
            decal.extents[axis] = 0.00009;
            assert!(Projector::new(&decal).is_none());
        }
    }

    #[test]
    fn a_full_decal_passes_over_a_triangle_and_goes_on() {
        let projector = Projector::new(&downward()).unwrap();
        // 32 floors of 12 vertices fill it.
        let mut out = Vec::new();
        projector.cut_all(std::iter::repeat_n((FLOOR, COLORS), 40), &mut out);
        assert_eq!(out.len(), MAXIMUM_DECAL_VERTICES);
        // Nine more vertices fit where twelve do not.
        let corner = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]];
        assert_eq!(projector.cut(corner, COLORS).len(), 9);
        out.truncate(MAXIMUM_DECAL_VERTICES - 9);
        projector.cut_all([(FLOOR, COLORS), (corner, COLORS)].into_iter(), &mut out);
        assert_eq!(out.len(), MAXIMUM_DECAL_VERTICES);
    }

    #[test]
    fn a_decal_is_of_its_types_group_in_its_leaf() {
        let decal = ProjectedDecal { class: 2, permutation: 1, position: [-0.5, 8.0, 3.0], ..downward() };
        let group = DecoratorGroup { set: Some(0), decorator_type: 2, class: 1, ..DecoratorGroup::default() };
        assert!(decal.is_of(&group, [-8.0, 8.0, 0.0]));
        assert!(!decal.is_of(&group, [0.0, 8.0, 0.0]), "another leaf");
        assert!(!decal.is_of(&DecoratorGroup { class: 0, ..group }, [-8.0, 8.0, 0.0]), "another permutation");
        assert!(!decal.is_of(&DecoratorGroup { set: Some(1), ..group }, [-8.0, 8.0, 0.0]), "another set");
    }

    #[test]
    fn a_group_without_placements_draws_none() {
        let mut root = DecoratorCell { children: [-1; 8], ..DecoratorCell::default() };
        root.children[7] = 1;
        let leaf = DecoratorCell { children: [-1; 8], cache_block: Some(0), group_start: 1, group_count: 3 };
        let group = |cache_block, count| DecoratorGroup { set: Some(0), cache_block, count, ..DecoratorGroup::default() };
        let decorators = Halo2Decorators {
            cell_count_per_dimension: 2,
            cells: vec![root, leaf],
            groups: vec![group(Some(0), 9), group(Some(0), 0), group(Some(0), 4), group(Some(1), 5)],
            ..Halo2Decorators::default()
        };
        let drawn: Vec<_> = drawn_groups(&decorators).map(|(cell, corner, group)| (cell, corner, group.count)).collect();
        assert_eq!(drawn, [(1, [0.0; 3], 4)]);
    }

    #[test]
    fn a_vertex_takes_its_sprites_part_of_the_plate() {
        let vertex = ProjectedVertex { position: [0.0; 3], texcoord: [0.5, 1.0], color: [0.5, 0.0, 1.0] };
        let placed = on_sprite(vertex, [0.25, 0.75, 0.0, 0.5]);
        assert_eq!(placed.texcoord, [0.5, 0.5]);
        assert_eq!(placed.color, [128.0 / 255.0, 0.0, 1.0], "127.5 to the nearest even");
    }

    #[test]
    fn a_section_without_a_page_is_black_and_one_without_lightmaps_white() {
        assert_eq!(SectionLight::White.word([0.5; 2]), WHITE);
        assert_eq!(SectionLight::Page(None).word([0.5; 2]), BLACK);
    }

    #[test]
    fn the_scenarios_list_is_read() {
        let mut scenario = TagFile::new(definitions_root().join("halo2_mcc").join("scenario.json")).unwrap();
        let mut root = scenario.root_mut();
        root.field_mut("decorators").unwrap().as_block_mut().unwrap().add_element();
        root.field_path_mut("decorators[0]/decals").unwrap().as_block_mut().unwrap().add_element();
        let mut sprite = root.field_path_mut("decorators[0]/decals[0]/sprite index").unwrap();
        sprite.set(sprite.as_ref().value().unwrap().with_int(5).unwrap()).unwrap();
        let read = Halo2Decorators::read(&scenario.root(), "decorators", "decorator palette", "test").unwrap();
        assert_eq!(read.projected_decals.len(), 1);
        assert_eq!(read.projected_decals[0].sprite_index, 5);
        assert_eq!(read.projected_decals[0].extents, [0.0; 3]);
    }
}
