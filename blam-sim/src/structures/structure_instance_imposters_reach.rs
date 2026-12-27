//! Instance imposters, Reach, Halo 4 and Halo 2 Anniversary: what the BSP
//! connect builds from a structure BSP's `instance imposters` tag (`iimz`), so
//! a renderer can draw each instance's imposter past its `imposter transition
//! complete distance`. Ares has no counterpart (Halo 3 has no instance
//! imposters); Reach's source names the file
//! `omaha\structures\instance_imposter_definitions.cpp`.
//!
//! Addresses: X = Reach's Xbox 360 `haloreach_tag_debug.xex` (2011-07-07,
//! symbolled). Halo 4 shares the tag layout (its
//! `blofeld\structures\instance_imposter_definitions.cpp`); its matcher, its
//! last step and its draw were read, the rest of its builder is taken to be
//! Reach's.
//!
//! # When the build runs (`structure_bsp_build_instance_imposter_resources` X `0x833BFEF8`)
//!
//! From `structure_bsp_connect_to_scenario_resources_locked` (X
//! `0x82FECBF0`), after the decorators and before
//! `recalculate_instance_group_bounding_spheres`, when
//! `g_generate_instance_imposters` (X `0x852F1B84`, 1) is set, the sbsp
//! flags hold `has instance groups`, `instance imposters` names a tag and
//! the sbsp has an instance group.
//!
//! # The build (`s_instance_imposter_builder::build` X `0x833BFAE8`)
//!
//! 1. `decompress_instance_imposter_raw_geometry` (X `0x833BC988`), done here
//!    when the tag is read: with the tag's flag `raw geometry compressed` and
//!    as many compression infos and raw-data elements as meshes, every raw
//!    vertex position of mesh `m` becomes `p · scale + offset` of compression
//!    info `m`, read as the optimized layout (a float4 scale at +4, a float4
//!    offset at +20). The kit's tags all clear that flag (they set `use raw
//!    instance imposter verts`): the raw positions are world positions.
//! 2. Per instance group, per member (`initialize_group` X `0x833BD248`):
//!    the member's imposter is found by
//!    `find_matching_instance_in_imposter_tag` (X `0x833BDB30`, inlined in
//!    MCC's `initialize_group` M `0x14028BC10`): the first
//!    `instance checksums` element whose `name` is the instance's name and
//!    whose `transform checksum` is the instance's `checksum`, or whose
//!    `position` lies within 3 wu of the instance's (only when the tag holds
//!    as many `instances` as `instance checksums`). Halo 4 also requires the
//!    instance's `checksum` to be non-zero for the checksum half (M
//!    `0x14039E140`, 360 `midnight` `0x8322AFF8`); Reach's matcher has no such
//!    guard in either build (both read above), so a zero checksum on both
//!    sides matches there. Its `instances` element
//!    gives the mesh (`group index`, NONE: no match) and the subpart; the
//!    checksum element gives the `imposter policy` and `transition
//!    distance`. The subpart's strip must lie inside the mesh's raw indices
//!    and span more than one vertex (max > min of its non-restart indices).
//! 3. Matched members whose imposter is invalid or absent take policy −1
//!    (never matched) or keep the checksum's; policy 4 (`none`) and 5
//!    (`never`) draw nothing, any other draws the **rainbow box**: eight
//!    corners of the unit cube (X `0x852F2240`) shrunk to 85% about the
//!    center of the instance's compression bounds and placed by its matrix,
//!    color `0x00808080` (an exponent byte of 0: black), strip X
//!    `0x852F2204`.
//! 4. `align_instance_imposters_to_instances` (X `0x833BD0A8`): a matched
//!    imposter whose checksum `imposter version` is below 1, or whose
//!    instance's `checksum` is not the element's `transform checksum`, is
//!    moved by `instance matrix · inverse(element matrix)` (the element's
//!    `scale`, squared when the version is below 1, `forward`, `left`, `up`,
//!    `position`).
//! 5. `build_group_buffers` (X `0x833BDF90`) writes each vertex as its
//!    position (UHenDN3 against the group's bounds) and its `color` dword
//!    unchanged; Reach MCC Tool `0x140BDDE90` likewise copies the dword
//!    from source vertex `+12` without interpreting it. `HDR scaler` is
//!    not read. The color is ARGB: the shader
//!    reads `rgb · 2^(a · 63.75 − 31.75)` for a polygon, `(u, v, tile, √(hdr /
//!    128))` for a card.
//! 6. `finalize_instances` (X `0x833BEC38`): per sbsp instance whose
//!    geometry was built (a subpart or step 3's box), flags `card` for
//!    policy 2 or 3, `poly` for 0 or 1, `rainbow box` for step 3's box; that
//!    sbsp instance takes the policy and the transition distance (0 for one
//!    never matched). A member with no geometry (policy 4 or 5 and no valid
//!    subpart) is not written: it keeps its stored `imposter policy` and
//!    `imposter transition complete distance`.
//!
//! Then `calculate_instance_imposter_transition_distances` (X `0x83343F48`):
//! policy 5 → `max(10, 400 r)`; else a distance under 1e−4 →
//! `1.5 + max(0, 2 r · 788.13 / 70)`. Halo 4's rule is
//! `structure_instance_groups_halo4`'s (`max(10, 400 r)`; `10 (r + 1)^0.85`).
//! Reach Sapien `0x140723660` then rebuilds each group's sphere from its
//! members' world spheres in tag order. The two cutoff terms are the largest
//! member transition and the largest member center offset from the new center.
//!
//! Halo 4 (MCC `halo4_tag_test.exe` and the 360 `midnight` build:
//! `finalize_instances` M `0x14039DFB0`, X `0x8322C248`; `render_instances` M
//! `0x1408A2AD0`, X `0x82A980F8`):
//! - a member never matched takes policy −1, as in Reach. Its rainbow box is
//!   built but never drawn: the draw bits come from the policy alone (card
//!   for 2/3, poly for 0/1, an unsigned compare, so −1 is neither) and the
//!   draw reads only those two. Here no box is built for Halo 4;
//! - a matched member's imposter draws only at policy 0–3 (poly 0/1, card
//!   2/3); at any other policy it is built and never drawn;
//! - the sbsp instance's policy is the build's unless its own stored
//!   policy is 4 or 5; its transition distance is the checksum's only when
//!   its own stored one is ≤ 0. Then the distance rule below. In the
//!   visibility (M `0x14077E0F0`) policy 5 keeps the geometry and any
//!   other fades it out past the band, so a never-matched member whose
//!   stored policy is not 4 or 5 fades to nothing.
//!
//! # The draw (`c_imposter_renderer::render_instances` X `0x8278B7E8`)
//!
//! Explicit 117 on vertex type 26, z test and write, color writes on
//! targets 0 and 1, stencil mode 9, primitive restart on: entry 0
//! (`default`, the polygon) for every imposter without the `card` flag,
//! then entry 1 (`albedo`, the card) with the atlas at sampler 2 and
//! `k_vs_atlas_tile_texcoord_scalar` = `256 / (tiles · resolution)` per axis
//! (`local_submit_atlas_texture_and_constants` X `0x8278C648`). A group the
//! visibility gives whole draws its mesh's part 1 (polygons) and part 0
//! (cards); a single imposter its subpart, stippled by its fade byte
//! (`rasterizer_stipple_set_fade_byte(fade, 160, inverted)`).
//!
//! Which imposters the visibility gives. Reach: a group whose center is
//! farther than `maximum imposter distance · s + minimum centrifugal distance`
//! draws whole ([`group_draws_as_imposter`]); otherwise each member whose fade
//! ([`instance_fade_by_distance`]) is below 1 draws its imposter at the
//! inverse fade. The group's distance holds its members': past it every
//! member's fade is 0, so [`imposter_alpha`] gives each 1 there too. Halo 4
//! and Halo 2 Anniversary have the group's rule switched off (Sapien byte
//! 0x14277DDD4 stays 1, H2A 0x142782264): each piece decides by itself.

use std::collections::HashMap;

use blam_tags::game::GameId;
use blam_tags::geometry::strip_to_list;
use blam_tags::math::{RealMatrix4x3, RealPoint3d, RealVector3d};
use blam_tags::{Column, Reads, TagStruct, Want};
use blam_tags_definitions::runtime::TagReference;

use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::LoadedBsp;
use crate::structures::structure_instance_groups_halo4::{InstanceGroup, group_sphere};
use crate::structures::structure_prefabs_halo4::StructurePrefabReport;
use crate::structures::structures::StructureBspModel;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::{TagLoadError, Tags};
use crate::visibility::visibility_collection::instance_fade_by_distance;

/// The structure BSP's flag `has instance groups`.
const HAS_INSTANCE_GROUPS: u32 = 1;

/// How near a checksum's position must be to an instance's to match it
/// without the transform checksum (`find_matching_instance_in_imposter_tag`).
const MATCH_DISTANCE: f32 = 3.0;

/// The rainbow box's share of the instance's compression bounds
/// (`build_group_buffers`: 0.85, centered).
const RAINBOW_BOX_SHARE: f32 = 0.85;

/// The rainbow box's vertex color (X `0x852F2240`): exponent byte 0.
const RAINBOW_BOX_COLOR: u32 = 0x0080_8080;

/// The rainbow box's corners (X `0x852F2240`, 20-byte records).
const RAINBOW_BOX_CORNERS: [[f32; 3]; 8] =
    [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 0.0, 0.0]];

/// The rainbow box's strip (X `0x852F2204`, 30 indices, `0xFFFF` restarts).
const RAINBOW_BOX_STRIP: [u16; 30] = [
    1, 2, 0, 3, 0xFFFF, 5, 6, 4, 7, 0xFFFF, 1, 0, 6, 7, 0xFFFF, 3, 2, 4, 5, 0xFFFF, 3, 4, 0, 7, 0xFFFF, 2, 1, 5, 6, 0xFFFF,
];

/// Reach's `instanced_geometry_imposter_policy_enum`: `never`, and Halo 4's
/// `rainbow box (runtime only)`, share option 5.
pub const POLICY_NEVER_OR_RAINBOW: i8 = 5;
/// Option 4, `none`.
const POLICY_NONE: i8 = 4;

/// Whose rules the build follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImposterRule {
    Reach,
    Halo4,
}

impl ImposterRule {
    pub fn of(game: GameId) -> Option<Self> {
        match game {
            GameId::HaloReach => Some(Self::Reach),
            // Halo 2 Anniversary multiplayer runs Halo 4's imposter build and
            // renderer (`c_imposter_renderer::render` A 0x14089F800 is Halo 4's).
            GameId::Halo4 | GameId::Halo2Amp => Some(Self::Halo4),
            GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        }
    }

    /// The transition distance the BSP connect leaves after the build, from
    /// the build's `distance`, the instance's `policy` and world radius `r`.
    pub fn transition_distance(self, distance: f32, policy: i8, r: f32) -> f32 {
        if policy == POLICY_NEVER_OR_RAINBOW {
            return (400.0 * r).max(10.0);
        }
        if distance >= 0.0001 {
            return distance;
        }
        match self {
            Self::Reach => 1.5 + (2.0 * r * 788.13 / 70.0).max(0.0),
            Self::Halo4 => (r + 1.0).powf(0.85) * 10.0,
        }
    }
}

/// What an imposter draws with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InstanceImposterKind {
    /// Entry 0, `default`: vertex colors.
    #[default]
    Polygon,
    /// Entry 1, `albedo`: the atlas.
    Card,
    /// Entry 0 on the rainbow box.
    RainbowBox,
}

/// One imposter vertex: a world position and the raw ARGB `color`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ImposterVertex {
    pub position: [f32; 3],
    pub color: u32,
}

/// One `instances` element with its `instance checksums` element.
#[derive(Debug, Clone, PartialEq, Default)]
struct ImposterChecksum {
    name: String,
    transform_checksum: i32,
    matrix: RealMatrix4x3,
    version: i16,
    policy: i8,
    transition_distance: f32,
}

/// One render-geometry mesh of the tag: its subparts' index ranges, its raw
/// strip and raw vertices.
#[derive(Debug, Clone, PartialEq, Default)]
struct ImposterMesh {
    subparts: Vec<(i32, i32)>,
    indices: Vec<u16>,
    vertices: Vec<ImposterVertex>,
}

/// An `instance_imposter_definition` as the build reads it, its raw positions
/// decompressed (step 1).
#[derive(Debug, Clone, PartialEq, Default)]
struct ImposterDefinition {
    /// `instances`: (`group index`, `subpart_index`).
    instances: Vec<(i16, i8)>,
    checksums: Vec<ImposterChecksum>,
    atlas: Option<TagReference>,
    atlas_tile_resolution: i16,
    atlas_tiles: [i8; 2],
    meshes: Vec<ImposterMesh>,
    /// Step 1 ran.
    decompressed: bool,
}

impl RuntimeTag for ImposterDefinition {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let definition = Self::of_root(&tag.root());
        let (instances, checksums) = (definition.instances.len(), definition.checksums.len());
        if instances != checksums {
            cx.note(format!(
                "{}.instance_imposter_definition: {instances} instances, {checksums} checksums: nothing matches",
                cx.key().name
            ));
        }
        Ok(definition)
    }

    fn heap_bytes(&self) -> usize {
        let of_mesh = |mesh: &ImposterMesh| {
            size_of_val(mesh.subparts.as_slice()) + size_of_val(mesh.indices.as_slice()) + size_of_val(mesh.vertices.as_slice())
        };
        size_of_val(self.instances.as_slice())
            + size_of_val(self.checksums.as_slice())
            + self.checksums.iter().map(|checksum| checksum.name.capacity()).sum::<usize>()
            + size_of_val(self.meshes.as_slice())
            + self.meshes.iter().map(of_mesh).sum::<usize>()
            + self.atlas.as_ref().map_or(0, |atlas| atlas.path.capacity())
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

struct RawIndexFields;

impl Reads for RawIndexFields {
    const FIELDS: &'static [Want] = &[Want::new("word")];
}

struct RawVertexFields;

impl Reads for RawVertexFields {
    const FIELDS: &'static [Want] = &[Want::new("position"), Want::new("color")];
}

/// A `per mesh temporary` element's raw strip.
fn read_raw_indices(raw: &TagStruct<'_>) -> Vec<u16> {
    let Some(block) = raw.field("raw indices").and_then(|field| field.as_block()) else { return Vec::new() };
    let words = block.column(&block.plan::<RawIndexFields>(), 0);
    (0..block.len()).map(|row| words.map_or(0, |words| words.int(row)) as u16).collect()
}

/// A `per mesh temporary` element's raw vertices.
fn read_raw_vertices(raw: &TagStruct<'_>) -> Vec<ImposterVertex> {
    let Some(block) = raw.field("raw instance imposter verts").and_then(|field| field.as_block()) else { return Vec::new() };
    let plan = block.plan::<RawVertexFields>();
    let [positions, colors]: [Option<Column<'_>>; 2] = [0, 1].map(|field| block.column(&plan, field));
    (0..block.len())
        .map(|row| ImposterVertex {
            position: positions.map_or([0.0; 3], |positions| positions.reals::<3>(row)),
            color: colors.map_or(0, |colors| colors.int(row)) as u32,
        })
        .collect()
}

fn read_checksum(element: &TagStruct<'_>) -> ImposterChecksum {
    ImposterChecksum {
        name: element.string_id("name").to_owned(),
        transform_checksum: element.int("transform checksum") as i32,
        matrix: RealMatrix4x3 {
            scale: element.real_or("scale", 1.0),
            forward: element.read_vec3("forward"),
            left: element.read_vec3("left"),
            up: element.read_vec3("up"),
            position: element.read_point3d("position"),
        },
        version: element.int("imposter version") as i16,
        policy: element.int("imposter policy") as i8,
        transition_distance: element.real("transition distance"),
    }
}

/// A `compression info` element in the optimized layout (step 1), as scale and
/// offset: the scale's floats are `position bounds 0`, the offset's the last
/// two of `position bounds 1` and the first of `texcoord bounds 0`.
fn read_scale_and_offset(element: &TagStruct<'_>) -> [[f32; 3]; 2] {
    let (first, second) = (element.read_point3d("position bounds 0"), element.read_point3d("position bounds 1"));
    [[first.x, first.y, first.z], [second.y, second.z, element.read_point2d("texcoord bounds 0").x]]
}

impl ImposterDefinition {
    fn of_root(root: &TagStruct<'_>) -> Self {
        let raw = root.elements("render geometry/per mesh temporary");
        let mesh = |(index, mesh): (usize, &TagStruct<'_>)| ImposterMesh {
            subparts: mesh
                .elements("subparts")
                .iter()
                .map(|subpart| (subpart.int("index start") as i32, subpart.int("index count") as i32))
                .collect(),
            indices: raw.get(index).map(read_raw_indices).unwrap_or_default(),
            vertices: raw.get(index).map(read_raw_vertices).unwrap_or_default(),
        };
        let mut definition = Self {
            instances: root
                .elements("instances")
                .iter()
                .map(|instance| (instance.int_or("group index", -1) as i16, instance.int("subpart_index") as i8))
                .collect(),
            checksums: root.elements("instance checksums").iter().map(read_checksum).collect(),
            atlas: root
                .reference("atlas texture")
                .map(|atlas| TagReference { group: Some(atlas.group), path: atlas.name.to_owned() }),
            atlas_tile_resolution: root.int("atlas tile resolution") as i16,
            atlas_tiles: ["atlas x tile count", "atlas y tile count"].map(|name| root.int(name) as i8),
            meshes: root.elements("render geometry/meshes").iter().enumerate().map(mesh).collect(),
            decompressed: false,
        };
        if root.has_flag("flags", "raw geometry compressed") {
            let compression: Vec<[[f32; 3]; 2]> =
                root.elements("render geometry/compression info").iter().map(read_scale_and_offset).collect();
            definition.decompressed = definition.decompress(&compression);
        }
        definition
    }

    /// Step 1 of a tag that says its raw positions are compressed: they are
    /// scaled and moved if there is one info a mesh. Whether they were.
    fn decompress(&mut self, compression: &[[[f32; 3]; 2]]) -> bool {
        if compression.len() != self.meshes.len() {
            return false;
        }
        for (mesh, [scale, offset]) in self.meshes.iter_mut().zip(compression) {
            for vertex in &mut mesh.vertices {
                vertex.position = std::array::from_fn(|axis| vertex.position[axis] * scale[axis] + offset[axis]);
            }
        }
        true
    }

    /// `k_vs_atlas_tile_texcoord_scalar`'s x and y: `256 / (tiles ·
    /// resolution)`; 0 for an axis with no tiles.
    fn atlas_tile_scale(&self) -> [f32; 2] {
        self.atlas_tiles.map(|tiles| {
            let texels = f32::from(tiles) * f32::from(self.atlas_tile_resolution);
            if texels > 0.0 { 256.0 / texels } else { 0.0 }
        })
    }

    /// The checksum elements of each name, in the tag's order. None when the
    /// tag's two lists differ in length, for then nothing matches.
    fn by_name(&self) -> HashMap<&str, Vec<usize>> {
        let mut entries: HashMap<&str, Vec<usize>> = HashMap::new();
        if self.instances.len() == self.checksums.len() {
            for (index, checksum) in self.checksums.iter().enumerate() {
                entries.entry(checksum.name.as_str()).or_default().push(index);
            }
        }
        entries
    }
}

fn point(p: RealPoint3d) -> [f32; 3] {
    [p.x, p.y, p.z]
}

fn vector(v: RealVector3d) -> [f32; 3] {
    [v.i, v.j, v.k]
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// What the build reads of one sbsp instance.
#[derive(Debug, Clone, PartialEq, Default)]
struct ImposterInstanceInput<'a> {
    name: &'a str,
    checksum: i32,
    matrix: RealMatrix4x3,
    world_center: [f32; 3],
    world_radius: f32,
    /// Halo 4's `imposter brightness` (the draw adds 1); 0 for Reach.
    brightness: f32,
    /// The instance's compression bounds (`compression_index` into the
    /// sbsp's compression info), each axis `[min, max]`, for the rainbow box.
    bounds: Option<[[f32; 2]; 3]>,
    /// The instance's own `imposter policy` (+134) as stored (a merged
    /// Halo 4 prefab instance's, its override applied).
    stored_policy: i8,
    /// The instance's own `imposter transition complete distance` (+120)
    /// as stored, before `calculate_instance_imposter_transition_distances`.
    stored_transition_distance: f32,
}

/// `p` through `m` (scale, then the basis, then the position).
fn transform_point(m: &RealMatrix4x3, p: [f32; 3]) -> [f32; 3] {
    let (f, l, u, o) = (vector(m.forward), vector(m.left), vector(m.up), point(m.position));
    std::array::from_fn(|k| o[k] + m.scale * (p[0] * f[k] + p[1] * l[k] + p[2] * u[k]))
}

/// `p` through the inverse of `m` (an orthonormal basis and a scale, as
/// `matrix4x3_inverse` takes it).
fn inverse_transform_point(m: &RealMatrix4x3, p: [f32; 3]) -> [f32; 3] {
    let (f, l, u, o) = (vector(m.forward), vector(m.left), vector(m.up), point(m.position));
    let d = [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
    let dot = |a: [f32; 3]| a[0] * d[0] + a[1] * d[1] + a[2] * d[2];
    let s = if m.scale.abs() > f32::EPSILON { 1.0 / m.scale } else { 0.0 };
    [dot(f) * s, dot(l) * s, dot(u) * s]
}

/// `find_matching_instance_in_imposter_tag`: the checksum element `input`
/// matches under `rule`, the first in the tag's order (module doc, step 2).
/// `by_name`: the definition's own.
fn find_matching_imposter(
    rule: ImposterRule,
    input: &ImposterInstanceInput<'_>,
    definition: &ImposterDefinition,
    by_name: &HashMap<&str, Vec<usize>>,
) -> Option<usize> {
    let at = point(input.matrix.position);
    by_name.get(input.name)?.iter().copied().find(|&index| {
        let checksum = &definition.checksums[index];
        let guard = match rule {
            ImposterRule::Reach => true,
            ImposterRule::Halo4 => input.checksum != 0,
        };
        (guard && input.checksum == checksum.transform_checksum) || distance(at, point(checksum.matrix.position)) < MATCH_DISTANCE
    })
}

/// One instance's imposter as the build leaves it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct InstanceImposter {
    /// The sbsp instance.
    pub instance: u16,
    /// Its instance group.
    pub group: u16,
    pub kind: InstanceImposterKind,
    pub policy: i8,
    pub transition_distance: f32,
    pub brightness: f32,
    pub world_center: [f32; 3],
    pub world_radius: f32,
    pub vertices: Vec<ImposterVertex>,
    /// Triangles over `vertices`, the strip's windings kept.
    pub triangles: Vec<[u32; 3]>,
}

/// Counts of what the build found.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImposterBuildCounts {
    /// Group members.
    pub members: usize,
    pub matched: usize,
    /// Matched, but the subpart is out of range or spans one vertex.
    pub empty: usize,
    pub never_matched: usize,
    pub moved: usize,
    pub rainbow_boxes: usize,
    pub cards: usize,
    pub polygons: usize,
}

/// The build's result for one BSP's instances.
#[derive(Debug, Clone, Default)]
pub struct ImposterBuild {
    pub imposters: Vec<InstanceImposter>,
    /// Per sbsp instance, its transition distance after the build; `None`
    /// for an instance no group names (the build leaves it as stored).
    pub transition_distances: Vec<Option<f32>>,
    /// Per sbsp instance, its policy after the build.
    pub policies: Vec<Option<i8>>,
    /// The groups with their updated cutoff distances and, in Reach, their
    /// rebuilt bounding spheres.
    pub groups: Vec<InstanceGroup>,
    pub counts: ImposterBuildCounts,
}

/// The rainbow box of an instance with compression bounds `bounds` placed
/// by `matrix` (step 3).
fn rainbow_box(matrix: &RealMatrix4x3, bounds: [[f32; 2]; 3]) -> (Vec<ImposterVertex>, Vec<[u32; 3]>) {
    let size = bounds.map(|[low, high]| high - low);
    let margin = (1.0 - RAINBOW_BOX_SHARE) * 0.5;
    let vertices = RAINBOW_BOX_CORNERS
        .iter()
        .map(|c| {
            let local = std::array::from_fn(|k| bounds[k][0] + size[k] * margin + c[k] * size[k] * RAINBOW_BOX_SHARE);
            ImposterVertex { position: transform_point(matrix, local), color: RAINBOW_BOX_COLOR }
        })
        .collect();
    let triangles = strip_to_list(&RAINBOW_BOX_STRIP).into_iter().map(|(a, b, c)| [u32::from(a), u32::from(b), u32::from(c)]).collect();
    (vertices, triangles)
}

/// A subpart's strip as triangles over its own vertex range (step 2's
/// validity), or `None` where the game builds nothing.
fn subpart_geometry(mesh: &ImposterMesh, subpart: (i32, i32)) -> Option<(Vec<ImposterVertex>, Vec<[u32; 3]>)> {
    let (start, count) = subpart;
    let len = mesh.indices.len() as i64;
    let (start, count) = (i64::from(start), i64::from(count));
    if count <= 0 || !(0..len).contains(&start) || !(0..len).contains(&(start + count - 1)) {
        return None;
    }
    let strip = &mesh.indices[start as usize..(start + count) as usize];
    let real = strip.iter().copied().filter(|&i| i != 0xFFFF);
    let (lo, hi) = real.fold((u16::MAX, 0u16), |(lo, hi), i| (lo.min(i), hi.max(i)));
    if hi <= lo || usize::from(hi) >= mesh.vertices.len() {
        return None;
    }
    let vertices = mesh.vertices[usize::from(lo)..=usize::from(hi)].to_vec();
    let triangles = strip_to_list(strip).into_iter().map(|(a, b, c)| [u32::from(a - lo), u32::from(b - lo), u32::from(c - lo)]).collect();
    Some((vertices, triangles))
}

/// The build (module doc) over `instances` (by sbsp instance index) in
/// `groups`, against `definition`.
fn build_instance_imposters(
    rule: ImposterRule,
    instances: &[ImposterInstanceInput<'_>],
    groups: &[InstanceGroup],
    definition: &ImposterDefinition,
) -> ImposterBuild {
    let by_name = definition.by_name();
    let mut out = ImposterBuild {
        transition_distances: vec![None; instances.len()],
        policies: vec![None; instances.len()],
        groups: groups.to_vec(),
        ..ImposterBuild::default()
    };
    for (g, group) in groups.iter().enumerate() {
        for &i in &group.instances {
            let Some(input) = instances.get(usize::from(i)) else { continue };
            out.counts.members += 1;
            let found = find_matching_imposter(rule, input, definition, &by_name).and_then(|c| {
                let (mesh, subpart) = *definition.instances.get(c)?;
                Some((c, usize::try_from(mesh).ok()?, subpart))
            });
            let mut policy: i8 = -1;
            let mut distance = 0.0;
            let mut built: Option<(Vec<ImposterVertex>, Vec<[u32; 3]>)> = None;
            if let Some((c, mesh, subpart)) = found {
                let checksum = &definition.checksums[c];
                policy = checksum.policy;
                distance = checksum.transition_distance;
                out.counts.matched += 1;
                built = definition
                    .meshes
                    .get(mesh)
                    .and_then(|m| m.subparts.get(usize::try_from(subpart).ok()?).and_then(|&s| subpart_geometry(m, s)));
                if let Some((vertices, _)) = built.as_mut() {
                    // Step 4.
                    if checksum.version < 1 || input.checksum != checksum.transform_checksum {
                        let mut from = checksum.matrix;
                        if checksum.version < 1 {
                            from.scale *= from.scale;
                        }
                        for v in vertices.iter_mut() {
                            v.position = transform_point(&input.matrix, inverse_transform_point(&from, v.position));
                        }
                        out.counts.moved += 1;
                    }
                } else {
                    out.counts.empty += 1;
                }
            } else {
                out.counts.never_matched += 1;
            }
            let kind = match &built {
                Some(_) if policy == 2 || policy == 3 => InstanceImposterKind::Card,
                Some(_) => InstanceImposterKind::Polygon,
                None => InstanceImposterKind::RainbowBox,
            };
            if built.is_none() && rule == ImposterRule::Reach && policy != POLICY_NONE && policy != POLICY_NEVER_OR_RAINBOW {
                built = input.bounds.map(|b| rainbow_box(&input.matrix, b));
            }
            match rule {
                // Reach's finalize writes only a member whose geometry was
                // built; one without keeps what it stores.
                ImposterRule::Reach if built.is_none() => {
                    policy = input.stored_policy;
                    distance = input.stored_transition_distance;
                }
                ImposterRule::Reach => {}
                // Halo 4's finalize: the stored policy wins at 4 or 5, the
                // stored distance when above 0.
                ImposterRule::Halo4 => {
                    if input.stored_policy == POLICY_NONE || input.stored_policy == POLICY_NEVER_OR_RAINBOW {
                        policy = input.stored_policy;
                    }
                    if input.stored_transition_distance > 0.0 {
                        distance = input.stored_transition_distance;
                    }
                    // Only policies 0–3 set a draw bit.
                    if !(0..=3).contains(&policy) {
                        built = None;
                    }
                }
            }
            let d = rule.transition_distance(distance, policy, input.world_radius);
            out.transition_distances[usize::from(i)] = Some(d);
            out.policies[usize::from(i)] = Some(policy);
            let Some((vertices, triangles)) = built else { continue };
            if triangles.is_empty() {
                continue;
            }
            match kind {
                InstanceImposterKind::Card => out.counts.cards += 1,
                InstanceImposterKind::Polygon => out.counts.polygons += 1,
                InstanceImposterKind::RainbowBox => out.counts.rainbow_boxes += 1,
            }
            out.imposters.push(InstanceImposter {
                instance: i,
                group: g as u16,
                kind,
                policy,
                transition_distance: d,
                brightness: input.brightness,
                world_center: input.world_center,
                world_radius: input.world_radius,
                vertices,
                triangles,
            });
        }
    }
    match rule {
        ImposterRule::Reach => {
            let mut spheres = Vec::new();
            for group in &mut out.groups {
                spheres.clear();
                spheres.extend(group.instances.iter().filter_map(|&member| {
                    let index = usize::from(member);
                    let input = instances.get(index)?;
                    Some((input.world_center, input.world_radius, out.transition_distances[index]?))
                }));
                let ([x, y, z], radius, centrifugal) = group_sphere(&spheres);
                group.center = RealPoint3d { x, y, z };
                group.radius = radius;
                group.minimum_centrifugal_distance = centrifugal;
                group.maximum_imposter_distance = spheres.iter().fold(0.0_f32, |maximum, &(_, _, transition)| maximum.max(transition));
            }
        }
        ImposterRule::Halo4 => {
            for group in &mut out.groups {
                let most = group.instances.iter().filter_map(|&i| out.transition_distances.get(usize::from(i)).copied().flatten()).reduce(f32::max);
                if let Some(most) = most {
                    group.maximum_imposter_distance = most;
                }
            }
        }
    }
    out
}

/// Whether `group` draws whole as its imposters from `camera`
/// (`instance_group_should_render_using_imposters` X `0x82EEAD68`, the
/// distance part; the occlusion query is not modeled), `scale` the view's LOD
/// scale (1 in a preview). Reach's rule alone (module doc).
pub fn group_draws_as_imposter(group: &InstanceGroup, camera: [f32; 3], scale: f32) -> bool {
    let d = distance(camera, point(group.center));
    d > group.maximum_imposter_distance * scale + group.minimum_centrifugal_distance
}

/// An imposter's fade from `camera`: the inverse of its instance's
/// ([`instance_fade_by_distance`] over the instance's world sphere center),
/// 1 when its `group` draws whole: Reach's to give, `None` in the others. 0 is
/// not drawn.
pub fn imposter_alpha(imposter: &InstanceImposter, group: Option<&InstanceGroup>, camera: [f32; 3], scale: f32) -> f32 {
    if group.is_some_and(|g| group_draws_as_imposter(g, camera, scale)) {
        return 1.0;
    }
    let d = distance(camera, imposter.world_center);
    1.0 - instance_fade_by_distance(d, imposter.transition_distance, scale)
}

/// One BSP's instance imposters.
#[derive(Debug, Clone, Default)]
pub struct BspInstanceImposters {
    pub bsp: BspIndex,
    pub tag: TagReference,
    pub atlas: Option<TagReference>,
    /// `k_vs_atlas_tile_texcoord_scalar` (x, y).
    pub atlas_tile_scale: [f32; 2],
    pub build: ImposterBuild,
    /// Step 1 ran.
    pub decompressed: bool,
}

/// The build's inputs for the instances of `structure` (Halo 4's merged).
/// `prefabs` has, for each of them, what its reference overrode; an instance
/// that came with a prefab has no checksum of its own, so only its position can
/// match it.
fn instance_inputs<'a>(structure: &'a StructureBspModel, prefabs: Option<&StructurePrefabReport>) -> Vec<ImposterInstanceInput<'a>> {
    let own_count = prefabs.map_or(usize::MAX, |merge| merge.own.instances);
    structure
        .instances
        .iter()
        .enumerate()
        .map(|(index, instance)| {
            let extra = prefabs.and_then(|merge| merge.imposter_inputs.get(index));
            let bounds = instance.compression_index.and_then(|index| structure.compression.get(usize::from(index)));
            ImposterInstanceInput {
                name: &instance.name,
                checksum: if index < own_count { instance.checksum } else { 0 },
                matrix: instance.transform,
                world_center: point(instance.world_sphere_center),
                world_radius: instance.world_sphere_radius,
                brightness: extra.map_or(instance.imposter_brightness, |extra| extra.brightness),
                bounds: bounds.map(|bounds| bounds.position),
                stored_policy: extra.map_or(instance.imposter_policy.stored() as i8, |extra| extra.policy),
                // The group build has written its default over the instance's
                // own by now; the merge kept what was authored.
                stored_transition_distance: extra.map_or(instance.imposter_transition_distance, |extra| extra.transition_distance),
            }
        })
        .collect()
}

impl BspInstanceImposters {
    /// The imposters of `bsp`, whose structure, prefabs and instance groups are
    /// read. `None`: the game has none, the BSP names none or has no instance
    /// groups (noted), or their tag cannot be read (noted).
    pub fn read(bsp: &LoadedBsp, tags: &Tags) -> Option<Self> {
        let structure = &*bsp.structure;
        let rule = ImposterRule::of(structure.game)?;
        let tag = structure.instance_imposters.as_ref()?;
        let groups = bsp.instance_groups.as_deref().map(|groups| groups.groups.as_slice()).unwrap_or_default();
        if structure.flags & HAS_INSTANCE_GROUPS == 0 || groups.is_empty() {
            tags.note(format!("bsp {}: no instance groups, so no instance imposters", bsp.index));
            return None;
        }
        let definition = tags.noted(tags.runtime::<ImposterDefinition>(tag, &()))?;
        let inputs = instance_inputs(structure, bsp.prefabs.as_deref());
        Some(Self {
            bsp: bsp.index,
            tag: tag.clone(),
            atlas: definition.atlas.clone(),
            atlas_tile_scale: definition.atlas_tile_scale(),
            build: build_instance_imposters(rule, &inputs, groups, &definition),
            decompressed: definition.decompressed,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_at(x: f32, y: f32, z: f32) -> RealMatrix4x3 {
        RealMatrix4x3 {
            scale: 1.0,
            forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
            left: RealVector3d { i: 0.0, j: 1.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            position: RealPoint3d { x, y, z },
        }
    }

    /// One mesh, two subparts: a quad strip over vertices 0–3 and a strip
    /// naming vertex 4 alone (one vertex: empty).
    fn definition() -> ImposterDefinition {
        let v = |x: f32, y: f32| ImposterVertex { position: [x, y, 0.0], color: 0x7F80_8080 };
        ImposterDefinition {
            instances: vec![(0, 0), (0, 1)],
            checksums: vec![
                ImposterChecksum { name: "a".into(), transform_checksum: 7, matrix: identity_at(0.0, 0.0, 0.0), version: 1, policy: 0, transition_distance: -1.0 },
                ImposterChecksum { name: "b".into(), transform_checksum: 9, matrix: identity_at(50.0, 0.0, 0.0), version: 1, policy: 2, transition_distance: 120.0 },
            ],
            meshes: vec![ImposterMesh {
                subparts: vec![(0, 4), (4, 3)],
                indices: vec![0, 1, 2, 3, 4, 4, 4],
                vertices: vec![v(0.0, 0.0), v(1.0, 0.0), v(0.0, 1.0), v(1.0, 1.0), v(5.0, 5.0)],
            }],
            ..ImposterDefinition::default()
        }
    }

    fn input(name: &str, checksum: i32, at: [f32; 3]) -> ImposterInstanceInput<'_> {
        ImposterInstanceInput {
            name,
            checksum,
            matrix: identity_at(at[0], at[1], at[2]),
            world_center: at,
            world_radius: 1.0,
            brightness: 0.0,
            bounds: Some([[-1.0, 1.0]; 3]),
            stored_policy: 0,
            stored_transition_distance: 0.0,
        }
    }

    fn group(members: &[u16]) -> InstanceGroup {
        InstanceGroup { instances: members.to_vec(), ..InstanceGroup::default() }
    }

    /// A name and a transform checksum match; a name with the checksum
    /// changed still matches within 3 wu, not past it; another name never
    /// matches (the control); unequal instance and checksum counts match
    /// nothing. A zero checksum on both sides matches far away under Reach
    /// (no guard) and not under Halo 4 (its non-zero guard).
    #[test]
    fn matching_takes_the_name_and_the_checksum_or_the_position() {
        fn find(rule: ImposterRule, input: &ImposterInstanceInput<'_>, definition: &ImposterDefinition) -> Option<usize> {
            find_matching_imposter(rule, input, definition, &definition.by_name())
        }
        let d = definition();
        let reach = ImposterRule::Reach;
        assert_eq!(find(reach, &input("a", 7, [100.0, 0.0, 0.0]), &d), Some(0));
        assert_eq!(find(reach, &input("a", 8, [2.9, 0.0, 0.0]), &d), Some(0));
        assert_eq!(find(reach, &input("a", 8, [3.1, 0.0, 0.0]), &d), None);
        assert_eq!(find(reach, &input("c", 7, [0.0, 0.0, 0.0]), &d), None);
        let mut uneven = d.clone();
        uneven.instances.pop();
        assert_eq!(find(reach, &input("a", 7, [0.0, 0.0, 0.0]), &uneven), None);
        let mut zero = d.clone();
        zero.checksums[0].transform_checksum = 0;
        assert_eq!(find(reach, &input("a", 0, [100.0, 0.0, 0.0]), &zero), Some(0));
        assert_eq!(find(ImposterRule::Halo4, &input("a", 0, [100.0, 0.0, 0.0]), &zero), None);
        assert_eq!(find(ImposterRule::Halo4, &input("a", 0, [1.0, 0.0, 0.0]), &zero), Some(0), "the position half stands");
        assert_eq!(find(ImposterRule::Halo4, &input("a", 7, [100.0, 0.0, 0.0]), &d), Some(0));
        // Two elements of one name: the first in the tag's order that fits.
        let mut twice = d;
        twice.checksums[1].name = "a".into();
        assert_eq!(find(reach, &input("a", 9, [49.0, 0.0, 0.0]), &twice), Some(1));
        assert_eq!(find(reach, &input("a", 9, [1.0, 0.0, 0.0]), &twice), Some(0));
    }

    /// Instance 0 matches subpart 0 (two triangles, a polygon); instance 1
    /// matches the one-vertex subpart (empty, so Reach builds its rainbow
    /// box); instance 2 never matches (a box too, policy −1); instance 3 is
    /// in no group (no distance). Halo 4 builds no box and leaves the never
    /// matched at policy −1, its distance by Halo 4's rule (the control: the
    /// same inputs under Reach's rules).
    #[test]
    fn the_build_matches_boxes_and_sets_distances() {
        let d = definition();
        let inputs = [input("a", 7, [0.0; 3]), input("b", 9, [50.0, 0.0, 0.0]), input("zz", 1, [9.0; 3]), input("a", 7, [0.0; 3])];
        let groups = [group(&[0, 1]), group(&[2])];
        let reach = build_instance_imposters(ImposterRule::Reach, &inputs, &groups, &d);
        assert_eq!((reach.counts.members, reach.counts.matched, reach.counts.empty, reach.counts.never_matched), (3, 2, 1, 1));
        assert_eq!((reach.counts.polygons, reach.counts.rainbow_boxes, reach.counts.cards), (1, 2, 0));
        let first = &reach.imposters[0];
        assert_eq!((first.instance, first.kind, first.triangles.len(), first.vertices.len()), (0, InstanceImposterKind::Polygon, 2, 4));
        let rainbow = reach.imposters.iter().find(|i| i.instance == 2).unwrap();
        assert_eq!((rainbow.kind, rainbow.vertices.len(), rainbow.triangles.len(), rainbow.policy), (InstanceImposterKind::RainbowBox, 8, 12, -1));
        // Distances: the checksum's -1 and the never matched 0 take Reach's rule; 120 stands.
        let reach_rule = 1.5 + 2.0 * 788.13 / 70.0;
        assert!((reach.transition_distances[0].unwrap() - reach_rule).abs() < 1e-4);
        assert_eq!(reach.transition_distances[1], Some(120.0));
        assert!((reach.transition_distances[2].unwrap() - reach_rule).abs() < 1e-4);
        assert_eq!(reach.transition_distances[3], None, "no group names instance 3");
        assert_eq!(reach.groups[0].maximum_imposter_distance, 120.0);
        let halo4 = build_instance_imposters(ImposterRule::Halo4, &inputs, &groups, &d);
        assert_eq!(halo4.counts.rainbow_boxes, 0);
        assert_eq!(halo4.policies[2], Some(-1));
        assert!((halo4.transition_distances[2].unwrap() - 2f32.powf(0.85) * 10.0).abs() < 1e-4);
        assert!((halo4.transition_distances[0].unwrap() - 2f32.powf(0.85) * 10.0).abs() < 1e-4);
    }

    #[test]
    fn reach_rebuilds_the_group_sphere_and_cutoff_from_its_members() {
        let mut inputs = [input("left", 0, [10.0, 0.0, 0.0]), input("right", 0, [18.0, 0.0, 0.0])];
        inputs[0].world_radius = 2.0;
        // The sphere is authoritative even when the placement origin differs.
        inputs[1].matrix = identity_at(30.0, 0.0, 0.0);
        for (input, distance) in inputs.iter_mut().zip([20.0, 30.0]) {
            input.bounds = None;
            input.stored_transition_distance = distance;
        }
        let stored = InstanceGroup {
            center: RealPoint3d { x: 100.0, y: 1.0, z: -1.0 },
            radius: 10.0,
            minimum_centrifugal_distance: 8.0,
            maximum_imposter_distance: 90.0,
            ..group(&[0, 1])
        };
        let definition = ImposterDefinition::default();
        let reach = build_instance_imposters(ImposterRule::Reach, &inputs, std::slice::from_ref(&stored), &definition);
        assert!(reach.imposters.is_empty(), "members without imposter geometry still set the cutoff");
        let rebuilt = &reach.groups[0];
        // First radius = 2 * 1.0001. Adding the right sphere grows that by
        // (8 + 1 - first radius) * 0.5001 and moves halfway by the excess.
        // No shrink has 0.001 of clearance, so only the final margin is added.
        assert!((rebuilt.center.x - 13.4999).abs() < 1e-5);
        assert_eq!((rebuilt.center.y, rebuilt.center.z), (0.0, 0.0));
        assert!((rebuilt.radius - 5.5018).abs() < 1e-5);
        assert!((rebuilt.minimum_centrifugal_distance - 4.5001).abs() < 1e-5);
        assert_eq!(rebuilt.maximum_imposter_distance, 30.0);
        assert!(!group_draws_as_imposter(rebuilt, [47.99, 0.0, 0.0], 1.0));
        assert!(group_draws_as_imposter(rebuilt, [48.01, 0.0, 0.0], 1.0));

        let halo4 = build_instance_imposters(ImposterRule::Halo4, &inputs, std::slice::from_ref(&stored), &definition);
        assert_eq!(halo4.groups[0], InstanceGroup { maximum_imposter_distance: 30.0, ..stored });
    }

    #[test]
    fn reach_rebuilds_single_member_and_empty_groups() {
        let inputs = [input("only", 0, [2.0, 3.0, 4.0])];
        let groups = [group(&[0]), group(&[])];
        let reach = build_instance_imposters(ImposterRule::Reach, &inputs, &groups, &ImposterDefinition::default());
        assert_eq!(point(reach.groups[0].center), [2.0, 3.0, 4.0]);
        assert_eq!(reach.groups[0].radius, 1.0001 + 0.001);
        assert_eq!(reach.groups[0].minimum_centrifugal_distance, 0.0);
        assert_eq!(reach.groups[0].maximum_imposter_distance, reach.transition_distances[0].unwrap());
        assert_eq!(reach.groups[1], InstanceGroup { radius: -1.0, ..InstanceGroup::default() });
    }

    /// Halo 4's finalize: a stored policy of 4 or 5 wins over the build's (5
    /// keeps the geometry: 400 r), a stored distance above 0 over the
    /// checksum's; a matched imposter at a policy outside 0–3 is not drawn.
    /// Reach writes only a member with geometry: one without keeps what it
    /// stores. The controls: the same inputs with nothing stored.
    #[test]
    fn the_stored_policy_and_distance_follow_each_games_finalize() {
        let d = definition();
        let groups = [group(&[0, 1])];
        let mut stored = [input("a", 7, [0.0; 3]), input("b", 9, [50.0, 0.0, 0.0])];
        stored[0].stored_policy = POLICY_NEVER_OR_RAINBOW;
        stored[1].stored_transition_distance = 75.0;
        let halo4 = build_instance_imposters(ImposterRule::Halo4, &stored, &groups, &d);
        assert_eq!(halo4.policies[0], Some(POLICY_NEVER_OR_RAINBOW));
        assert_eq!(halo4.transition_distances[0], Some(400.0));
        assert!(halo4.imposters.iter().all(|i| i.instance != 0), "policy 5 draws no imposter");
        assert_eq!(halo4.transition_distances[1], Some(75.0));
        let plain = build_instance_imposters(ImposterRule::Halo4, &[input("a", 7, [0.0; 3]), input("b", 9, [50.0, 0.0, 0.0])], &groups, &d);
        assert_eq!((plain.policies[0], plain.transition_distances[1]), (Some(0), Some(120.0)), "control");
        assert!(plain.imposters.iter().any(|i| i.instance == 0));
        // Reach: instance 1's subpart is empty and a policy of 4 builds no
        // box, so it keeps its stored policy and distance.
        let mut none = d.clone();
        none.checksums[1].policy = POLICY_NONE;
        let mut reach_in = [input("a", 7, [0.0; 3]), input("b", 9, [50.0, 0.0, 0.0])];
        reach_in[1].stored_policy = 1;
        reach_in[1].stored_transition_distance = 33.0;
        let reach = build_instance_imposters(ImposterRule::Reach, &reach_in, &groups, &none);
        assert_eq!((reach.policies[1], reach.transition_distances[1]), (Some(1), Some(33.0)));
        let reach_box = build_instance_imposters(ImposterRule::Reach, &reach_in, &groups, &d);
        assert_eq!((reach_box.policies[1], reach_box.transition_distances[1]), (Some(2), Some(120.0)), "control: a box is built, the build's values stand");
    }

    /// The group build writes its default distance into the instances of a
    /// merged structure; the imposters still follow what was authored.
    #[test]
    fn a_merged_structure_keeps_its_authored_distances() {
        use crate::structures::structure_prefabs_halo4::{InstanceExtra, StructurePrefabMerge};
        use crate::structures::structures::InstanceInfo;

        let mut definition = definition();
        definition.checksums[0].transition_distance = 120.0;
        let mut structure = StructureBspModel::empty(GameId::Halo2Amp, 0);
        structure.instances.push(InstanceInfo {
            name: "a".into(),
            checksum: 7,
            transform: identity_at(0.0, 0.0, 0.0),
            world_sphere_radius: 1.0,
            imposter_transition_distance: 2f32.powf(0.85) * 10.0,
            ..Default::default()
        });
        let merged = |authored: f32| StructurePrefabMerge {
            instance_extras: vec![InstanceExtra {
                imposter_policy: 1,
                authored_imposter_transition_distance: authored,
                imposter_brightness: 0.75,
                ..Default::default()
            }],
            ..Default::default()
        }.into_report().0;
        let distances = |merge: &StructurePrefabReport| {
            let inputs = instance_inputs(&structure, Some(merge));
            assert_eq!(inputs[0].checksum, 0, "it came with a prefab");
            assert_eq!(inputs[0].brightness, 0.75, "the prefab can override the source brightness");
            assert_eq!(inputs[0].stored_policy, 1, "the prefab can override the source policy");
            let built = build_instance_imposters(ImposterRule::Halo4, &inputs, &[group(&[0])], &definition);
            (built.transition_distances[0], built.groups[0].maximum_imposter_distance, built.imposters[0].transition_distance)
        };
        assert_eq!(distances(&merged(75.0)), (Some(75.0), 75.0, 75.0));
        assert_eq!(distances(&merged(0.0)), (Some(120.0), 120.0, 120.0), "none authored: the matching imposter's");
        assert_eq!(instance_inputs(&structure, None)[0].checksum, 7, "control: the structure's own");
    }

    /// A card policy with geometry is a card; the box sits in 85% of the
    /// bounds about their center, placed by the matrix.
    #[test]
    fn cards_and_the_rainbow_box() {
        let mut d = definition();
        d.instances[1] = (0, 0);
        let built = build_instance_imposters(ImposterRule::Reach, &[input("b", 9, [50.0, 0.0, 0.0])], &[group(&[0])], &d);
        assert_eq!(built.imposters[0].kind, InstanceImposterKind::Card);
        let (vertices, triangles) = rainbow_box(&identity_at(10.0, 0.0, 0.0), [[0.0, 2.0], [0.0, 4.0], [0.0, 6.0]]);
        assert_eq!(triangles.len(), 12);
        let xs: Vec<f32> = vertices.iter().map(|v| v.position[0]).collect();
        let lo = xs.iter().copied().fold(f32::MAX, f32::min);
        let hi = xs.iter().copied().fold(f32::MIN, f32::max);
        assert!((lo - 10.15).abs() < 1e-5 && (hi - 11.85).abs() < 1e-5, "{lo} {hi}");
        assert!(vertices.iter().all(|v| v.color == RAINBOW_BOX_COLOR));
    }

    /// A moved instance (its checksum no longer the element's) carries its
    /// imposter with it: element at the origin, instance at (0, 0, 2) turned
    /// a quarter about z; a version-0 element squares its scale. Unmoved
    /// (the control), the raw positions stand.
    #[test]
    fn a_moved_instance_takes_its_imposter_along() {
        let d = definition();
        let mut moved = input("a", 1, [0.0, 0.0, 2.0]);
        moved.matrix.forward = RealVector3d { i: 0.0, j: 1.0, k: 0.0 };
        moved.matrix.left = RealVector3d { i: -1.0, j: 0.0, k: 0.0 };
        let built = build_instance_imposters(ImposterRule::Reach, &[moved], &[group(&[0])], &d);
        assert_eq!(built.counts.moved, 1);
        assert_eq!(built.imposters[0].vertices[1].position, [0.0, 1.0, 2.0], "(1, 0, 0) turned onto +y and lifted");
        let still = build_instance_imposters(ImposterRule::Reach, &[input("a", 7, [0.0; 3])], &[group(&[0])], &d);
        assert_eq!((still.counts.moved, still.imposters[0].vertices[1].position), (0, [1.0, 0.0, 0.0]));
        let mut old = d;
        old.checksums[0].version = 0;
        old.checksums[0].matrix.scale = 2.0;
        let built = build_instance_imposters(ImposterRule::Reach, &[input("a", 7, [0.0; 3])], &[group(&[0])], &old);
        assert_eq!(built.imposters[0].vertices[1].position, [0.25, 0.0, 0.0], "scale 2 squared: 1 / 4");
    }

    /// Step 1 needs one compression info a mesh.
    #[test]
    fn raw_positions_decompress_only_with_an_info_a_mesh() {
        let mut d = definition();
        assert!(!d.decompress(&[]));
        assert_eq!(d, definition(), "left as stored");
        assert!(d.decompress(&[[[2.0; 3], [10.0, 0.0, 0.0]]]));
        assert_eq!(d.meshes[0].vertices[1].position, [12.0, 0.0, 0.0]);
    }

    /// The imposter is the instance's complement; past its group's distance
    /// it is whole (and so are all the members' complements: the control
    /// checks a member nearer than the group's distance).
    #[test]
    fn the_imposter_fades_in_as_the_instance_fades_out() {
        let imposter = InstanceImposter { transition_distance: 100.0, world_center: [0.0; 3], ..InstanceImposter::default() };
        assert_eq!(imposter_alpha(&imposter, None, [10.0, 0.0, 0.0], 1.0), 0.0);
        assert_eq!(imposter_alpha(&imposter, None, [100.0, 0.0, 0.0], 1.0), 1.0);
        let mid = imposter_alpha(&imposter, None, [98.5, 0.0, 0.0], 1.0);
        assert!(mid > 0.0 && mid < 1.0);
        let g = InstanceGroup { center: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, maximum_imposter_distance: 20.0, minimum_centrifugal_distance: 5.0, ..InstanceGroup::default() };
        assert!(group_draws_as_imposter(&g, [26.0, 0.0, 0.0], 1.0));
        assert!(!group_draws_as_imposter(&g, [24.0, 0.0, 0.0], 1.0));
        assert_eq!(imposter_alpha(&imposter, Some(&g), [26.0, 0.0, 0.0], 1.0), 1.0);
        assert_eq!(imposter_alpha(&imposter, Some(&g), [24.0, 0.0, 0.0], 1.0), 0.0);
        assert_eq!(ImposterDefinition { atlas_tile_resolution: 64, atlas_tiles: [12, 0], ..ImposterDefinition::default() }.atlas_tile_scale(), [256.0 / 768.0, 0.0]);
    }
}
