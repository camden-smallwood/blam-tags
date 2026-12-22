//! Instance imposters, Reach and Halo 4: what the BSP connect builds from a
//! structure BSP's `instance imposters` tag (`iimz`), so a renderer can draw
//! each instance's imposter past its `imposter transition complete distance`
//! (package W8). Ares has no counterpart (Halo 3 has no instance imposters);
//! Reach's source names the file `omaha\structures\instance_imposter_definitions.cpp`.
//!
//! Addresses: X = Reach's 360 `haloreach_tag_debug.xex` (2011-07-07,
//! symbolled), read for this package. Halo 4 shares the tag layout (its
//! `blofeld\structures\instance_imposter_definitions.cpp`); its builder was
//! not read (W1 owns its database) and is taken to be Reach's but where
//! named below `[inferred]`.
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
//! 1. `decompress_instance_imposter_raw_geometry` (X `0x833BC988`): with
//!    the tag's flag `raw geometry compressed` and as many compression
//!    infos and raw-data elements as meshes, every raw vertex position of
//!    mesh `m` becomes `p · scale + offset` of compression info `m`, read
//!    as the optimized layout (a float4 scale at +4, a float4 offset at
//!    +20). The kit's tags all clear that flag (they set `use raw instance
//!    imposter verts`): the raw positions are world positions.
//! 2. Per instance group, per member (`initialize_group` X `0x833BD248`):
//!    the member's imposter is found by
//!    `find_matching_instance_in_imposter_tag` (X `0x833BDB30`, inlined in
//!    MCC's `initialize_group` M `0x14028BC10`): the first
//!    `instance checksums` element whose `name` is the instance's name and
//!    whose `transform checksum` is the instance's `checksum`, or whose
//!    `position` lies within 3 wu of the instance's (only when the tag holds
//!    as many `instances` as `instance checksums`). Halo 4 also requires the
//!    instance's `checksum` to be non-zero for the checksum half (W1c: M
//!    `sub_14039E140`, X midnight `0x8322AFF8`); Reach's matcher has no such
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
//!    centre of the instance's compression bounds and placed by its matrix,
//!    colour `0x00808080` (an exponent byte of 0: black), strip X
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
//!    not read. The colour is ARGB: the shader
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
//!
//! Halo 4 (W1c, read in MCC `halo4_tag_test.exe` and the 360 `midnight`
//! build: `finalize_instances` M `sub_14039DFB0`, X `0x8322C248`;
//! `render_instances` M `sub_1408A2AD0`, X `0x82A980F8`):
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
//! Explicit 117 on vertex type 26, z test and write, colour writes on
//! targets 0 and 1, stencil mode 9, primitive restart on: entry 0
//! (`default`, the polygon) for every imposter without the `card` flag,
//! then entry 1 (`albedo`, the card) with the atlas at sampler 2 and
//! `k_vs_atlas_tile_texcoord_scalar` = `256 / (tiles · resolution)` per axis
//! (`local_submit_atlas_texture_and_constants` X `0x8278C648`). A group the
//! visibility gives whole draws its mesh's part 1 (polygons) and part 0
//! (cards); a single imposter its subpart, stippled by its fade byte
//! (`rasterizer_stipple_set_fade_byte(fade, 160, inverted)`).
//!
//! Which imposters the visibility gives (5-reach-visibility-sapien §A4,
//! 5-h4-visibility-sapien §A.4): a group whose centre is farther than
//! `maximum imposter distance · s + minimum centrifugal distance` draws
//! whole ([`group_draws_as_imposter`]); otherwise each member whose fade
//! ([`instance_fade_by_distance`]) is below 1 draws its imposter at the
//! inverse fade. The group's distance holds its members': past it every
//! member's fade is 0, so [`imposter_alpha`] gives each 1 there too.

use blam_tags::TagFile;
use blam_tags::{TagBlock, TagStruct};
use blam_tags::game::GameId;
use blam_tags::geometry::{read_compression_bounds_at, strip_to_list};
use blam_tags::math::{RealMatrix4x3, RealPoint3d, RealVector3d};

use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::{Level, LoadedBsp};
use crate::structures::structure_instance_groups_halo4::{InstanceGroup, structure_instance_groups_read_halo4};
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;
use crate::visibility::visibility_collection::instance_fade_by_distance;

/// How near a checksum's position must be to an instance's to match it
/// without the transform checksum (`find_matching_instance_in_imposter_tag`).
pub const MATCH_DISTANCE: f32 = 3.0;

/// The rainbow box's share of the instance's compression bounds
/// (`build_group_buffers`: 0.85, centred).
pub const RAINBOW_BOX_SHARE: f32 = 0.85;

/// The rainbow box's vertex colour (X `0x852F2240`): exponent byte 0.
pub const RAINBOW_BOX_COLOR: u32 = 0x0080_8080;

/// The rainbow box's corners (X `0x852F2240`, 20-byte records).
pub const RAINBOW_BOX_CORNERS: [[f32; 3]; 8] =
    [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 0.0, 0.0]];

/// The rainbow box's strip (X `0x852F2204`, 30 indices, `0xFFFF` restarts).
pub const RAINBOW_BOX_STRIP: [u16; 30] = [
    1, 2, 0, 3, 0xFFFF, 5, 6, 4, 7, 0xFFFF, 1, 0, 6, 7, 0xFFFF, 3, 2, 4, 5, 0xFFFF, 3, 4, 0, 7, 0xFFFF, 2, 1, 5, 6, 0xFFFF,
];

/// Reach's `instanced_geometry_imposter_policy_enum`: `never`, and Halo 4's
/// `rainbow box (runtime only)`, share option 5.
pub const POLICY_NEVER_OR_RAINBOW: i8 = 5;
/// Option 4, `none`.
pub const POLICY_NONE: i8 = 4;

/// Whose rules the build follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImposterRules {
    Reach,
    Halo4,
}

impl ImposterRules {
    pub fn of(game: GameId) -> Option<Self> {
        match game {
            GameId::HaloReach => Some(Self::Reach),
            // Halo 2 Anniversary multiplayer runs Halo 4's imposter build and
            // renderer (`c_imposter_renderer::render` A 0x14089F800 is Halo 4's).
            GameId::Halo4 | GameId::Halo2Amp => Some(Self::Halo4),
            _ => None,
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
    /// Entry 0, `default`: vertex colours.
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

/// One `instance checksums` element.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ImposterChecksum {
    pub name: String,
    pub transform_checksum: i32,
    pub matrix: RealMatrix4x3,
    pub version: i16,
    pub policy: i8,
    pub transition_distance: f32,
}

/// One `instance_imposter_definition` render-geometry mesh: its subparts'
/// index ranges, its raw strip and raw vertices.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ImposterMesh {
    pub subparts: Vec<(i32, i32)>,
    pub indices: Vec<u16>,
    pub vertices: Vec<ImposterVertex>,
}

/// An `instance_imposter_definition` as the build reads it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ImposterDefinition {
    /// Flag `raw geometry compressed`.
    pub raw_compressed: bool,
    /// `instances`: (`group index`, `subpart_index`, `flags`).
    pub instances: Vec<(i16, i8, u8)>,
    pub checksums: Vec<ImposterChecksum>,
    pub atlas: Option<TagReference>,
    pub atlas_tile_resolution: i16,
    pub atlas_tiles: [i8; 2],
    pub meshes: Vec<ImposterMesh>,
    /// Per compression info, the optimized layout's scale and offset (step 1).
    pub compression: Vec<([f32; 3], [f32; 3])>,
}

impl ImposterDefinition {
    /// `k_vs_atlas_tile_texcoord_scalar`'s x and y: `256 / (tiles ·
    /// resolution)`; 0 for an axis with no tiles.
    pub fn atlas_tile_scale(&self) -> [f32; 2] {
        let axis = |tiles: i8| {
            let texels = f32::from(tiles) * f32::from(self.atlas_tile_resolution);
            if texels > 0.0 { 256.0 / texels } else { 0.0 }
        };
        [axis(self.atlas_tiles[0]), axis(self.atlas_tiles[1])]
    }
}

fn block<'a>(s: &TagStruct<'a>, name: &str) -> Option<TagBlock<'a>> {
    s.field_path(name).and_then(|f| f.as_block())
}

fn int(s: &TagStruct<'_>, name: &str) -> i128 {
    s.read_int_any(name).unwrap_or(0)
}

fn point(p: RealPoint3d) -> [f32; 3] {
    [p.x, p.y, p.z]
}

fn vector(v: RealVector3d) -> [f32; 3] {
    [v.i, v.j, v.k]
}

/// `tag`, an `instance_imposter_definition`, as the build reads it.
pub fn imposter_definition_read(tag: &TagFile) -> ImposterDefinition {
    let root = tag.root();
    let flags = root.field("flags").and_then(|f| f.flag_bits()).unwrap_or(0);
    let instances = block(&root, "instances")
        .map(|b| b.iter().map(|e| (int(&e, "group index") as i16, int(&e, "subpart_index") as i8, int(&e, "flags") as u8)).collect())
        .unwrap_or_default();
    let checksums = block(&root, "instance checksums")
        .map(|b| {
            b.iter()
                .map(|e| ImposterChecksum {
                    name: e.read_string_id("name").unwrap_or_default(),
                    transform_checksum: int(&e, "transform checksum") as i32,
                    matrix: RealMatrix4x3 {
                        scale: e.read_real("scale").unwrap_or(1.0),
                        forward: e.read_vec3("forward"),
                        left: e.read_vec3("left"),
                        up: e.read_vec3("up"),
                        position: e.read_point3d("position"),
                    },
                    version: int(&e, "imposter version") as i16,
                    policy: int(&e, "imposter policy") as i8,
                    transition_distance: e.read_real("transition distance").unwrap_or(0.0),
                })
                .collect()
        })
        .unwrap_or_default();
    let temporary: Vec<TagStruct<'_>> = block(&root, "render geometry/per mesh temporary").map(|b| b.iter().collect()).unwrap_or_default();
    let meshes = block(&root, "render geometry/meshes")
        .map(|b| {
            b.iter()
                .enumerate()
                .map(|(m, mesh)| {
                    let subparts = block(&mesh, "subparts")
                        .map(|s| s.iter().map(|e| (int(&e, "index start") as i32, int(&e, "index count") as i32)).collect())
                        .unwrap_or_default();
                    let raw = temporary.get(m);
                    let indices = raw
                        .and_then(|r| block(r, "raw indices"))
                        .map(|w| w.iter().map(|e| int(&e, "word") as u16).collect())
                        .unwrap_or_default();
                    let vertices = raw
                        .and_then(|r| block(r, "raw instance imposter verts"))
                        .map(|v| v.iter().map(|e| ImposterVertex { position: vector(e.read_vec3("position")), color: int(&e, "color") as u32 }).collect())
                        .unwrap_or_default();
                    ImposterMesh { subparts, indices, vertices }
                })
                .collect()
        })
        .unwrap_or_default();
    // The optimized layout (step 1): the scale's floats are `position
    // bounds 0`, the offset's the last two of `position bounds 1` and the
    // first of `texcoord bounds 0`.
    let compression = block(&root, "render geometry/compression info")
        .map(|b| {
            b.iter()
                .map(|e| {
                    let (p0, p1) = (e.read_point3d("position bounds 0"), e.read_point3d("position bounds 1"));
                    let t0 = e.read_point2d("texcoord bounds 0");
                    ([p0.x, p0.y, p0.z], [p1.y, p1.z, t0.x])
                })
                .collect()
        })
        .unwrap_or_default();
    ImposterDefinition {
        raw_compressed: flags & 1 != 0,
        instances,
        checksums,
        atlas: tag_ref_field(&root, "atlas texture"),
        atlas_tile_resolution: int(&root, "atlas tile resolution") as i16,
        atlas_tiles: [int(&root, "atlas x tile count") as i8, int(&root, "atlas y tile count") as i8],
        meshes,
        compression,
    }
}

/// Step 1: decompress every raw position when the tag says so and the
/// counts agree; whether it did.
pub fn decompress_raw_positions(definition: &mut ImposterDefinition) -> bool {
    if !definition.raw_compressed || definition.compression.len() != definition.meshes.len() {
        return false;
    }
    for (mesh, (scale, offset)) in definition.meshes.iter_mut().zip(&definition.compression) {
        for v in &mut mesh.vertices {
            v.position = std::array::from_fn(|k| v.position[k] * scale[k] + offset[k]);
        }
    }
    definition.raw_compressed = false;
    true
}

/// What the build reads of one sbsp instance.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ImposterInstanceInput {
    pub name: String,
    pub checksum: i32,
    pub matrix: RealMatrix4x3,
    pub world_center: [f32; 3],
    pub world_radius: f32,
    /// Halo 4's `imposter brightness` (the draw adds 1); 0 for Reach.
    pub brightness: f32,
    /// The instance's compression bounds (`compression_index` into the
    /// sbsp's compression info): min and max, for the rainbow box.
    pub bounds: Option<[[f32; 3]; 2]>,
    /// The instance's own `imposter policy` (+134) as stored (a merged
    /// Halo 4 prefab instance's, its override applied).
    pub stored_policy: i8,
    /// The instance's own `imposter transition complete distance` (+120)
    /// as stored, before `calculate_instance_imposter_transition_distances`;
    /// 0 for a merged prefab instance past the sbsp's own.
    pub stored_transition_distance: f32,
}

/// `p` through `m` (scale, then the basis, then the position).
pub fn transform_point(m: &RealMatrix4x3, p: [f32; 3]) -> [f32; 3] {
    let (f, l, u, o) = (vector(m.forward), vector(m.left), vector(m.up), point(m.position));
    std::array::from_fn(|k| o[k] + m.scale * (p[0] * f[k] + p[1] * l[k] + p[2] * u[k]))
}

/// `p` through the inverse of `m` (an orthonormal basis and a scale, as
/// `matrix4x3_inverse` takes it).
pub fn inverse_transform_point(m: &RealMatrix4x3, p: [f32; 3]) -> [f32; 3] {
    let (f, l, u, o) = (vector(m.forward), vector(m.left), vector(m.up), point(m.position));
    let d = [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
    let dot = |a: [f32; 3]| a[0] * d[0] + a[1] * d[1] + a[2] * d[2];
    let s = if m.scale.abs() > f32::EPSILON { 1.0 / m.scale } else { 0.0 };
    [dot(f) * s, dot(l) * s, dot(u) * s]
}

/// `find_matching_instance_in_imposter_tag`: the checksum element `input`
/// matches under `rules`, if any (Halo 4's checksum half needs a non-zero
/// instance checksum; module doc, step 2).
pub fn find_matching_imposter(rules: ImposterRules, input: &ImposterInstanceInput, definition: &ImposterDefinition) -> Option<usize> {
    if definition.instances.len() != definition.checksums.len() {
        return None;
    }
    let at = point(input.matrix.position);
    definition.checksums.iter().position(|c| {
        if c.name != input.name {
            return false;
        }
        let p = point(c.matrix.position);
        let distance = ((at[0] - p[0]).powi(2) + (at[1] - p[1]).powi(2) + (at[2] - p[2]).powi(2)).sqrt();
        let checksum_matches = input.checksum == c.transform_checksum && (rules == ImposterRules::Reach || input.checksum != 0);
        checksum_matches || distance < MATCH_DISTANCE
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
    /// The groups, their `maximum imposter distance` taken again over the
    /// members' new distances (`recalculate_instance_group_bounding_spheres`).
    pub groups: Vec<InstanceGroup>,
    pub counts: ImposterBuildCounts,
}

/// The rainbow box of an instance with compression bounds `bounds` placed
/// by `matrix` (step 3).
pub fn rainbow_box(matrix: &RealMatrix4x3, bounds: [[f32; 3]; 2]) -> (Vec<ImposterVertex>, Vec<[u32; 3]>) {
    let size: [f32; 3] = std::array::from_fn(|k| bounds[1][k] - bounds[0][k]);
    let margin = (1.0 - RAINBOW_BOX_SHARE) * 0.5;
    let vertices = RAINBOW_BOX_CORNERS
        .iter()
        .map(|c| {
            let local = std::array::from_fn(|k| bounds[0][k] + size[k] * margin + c[k] * size[k] * RAINBOW_BOX_SHARE);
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
/// `groups`, against `definition` (step 1 already applied).
pub fn build_instance_imposters(rules: ImposterRules, instances: &[ImposterInstanceInput], groups: &[InstanceGroup], definition: &ImposterDefinition) -> ImposterBuild {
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
            let found = find_matching_imposter(rules, input, definition).and_then(|c| {
                let (mesh, subpart, _) = *definition.instances.get(c)?;
                (mesh >= 0).then_some((c, mesh, subpart))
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
                    .get(mesh as usize)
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
            if built.is_none() && rules == ImposterRules::Reach && policy != POLICY_NONE && policy != POLICY_NEVER_OR_RAINBOW {
                built = input.bounds.map(|b| rainbow_box(&input.matrix, b));
            }
            match rules {
                // Reach's finalize writes only a member whose geometry was
                // built; one without keeps what it stores.
                ImposterRules::Reach if built.is_none() => {
                    policy = input.stored_policy;
                    distance = input.stored_transition_distance;
                }
                ImposterRules::Reach => {}
                // Halo 4's finalize: the stored policy wins at 4 or 5, the
                // stored distance when above 0.
                ImposterRules::Halo4 => {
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
            let d = rules.transition_distance(distance, policy, input.world_radius);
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
    for group in &mut out.groups {
        let most = group.instances.iter().filter_map(|&i| out.transition_distances.get(usize::from(i)).copied().flatten()).reduce(f32::max);
        if let Some(most) = most {
            group.maximum_imposter_distance = most;
        }
    }
    out
}

/// Whether `group` draws whole as its imposters from `camera`
/// (`instance_group_should_render_using_imposters` X `0x82EEAD68`, the
/// distance part; the occlusion query is not modelled), `scale` the view's
/// LOD scale (1 in a preview).
pub fn group_draws_as_imposter(group: &InstanceGroup, camera: [f32; 3], scale: f32) -> bool {
    let c = point(group.center);
    let d = ((camera[0] - c[0]).powi(2) + (camera[1] - c[1]).powi(2) + (camera[2] - c[2]).powi(2)).sqrt();
    d > group.maximum_imposter_distance * scale + group.minimum_centrifugal_distance
}

/// An imposter's fade from `camera`: the inverse of its instance's
/// ([`instance_fade_by_distance`] over the instance's world sphere centre),
/// 1 when its group draws whole. 0 is not drawn.
pub fn imposter_alpha(imposter: &InstanceImposter, group: Option<&InstanceGroup>, camera: [f32; 3], scale: f32) -> f32 {
    if group.is_some_and(|g| group_draws_as_imposter(g, camera, scale)) {
        return 1.0;
    }
    let c = imposter.world_center;
    let d = ((camera[0] - c[0]).powi(2) + (camera[1] - c[1]).powi(2) + (camera[2] - c[2]).powi(2)).sqrt();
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

/// What [`instance_imposters_load`] found.
#[derive(Debug, Clone, Default)]
pub struct LevelInstanceImposters {
    pub rules: Option<ImposterRules>,
    pub bsps: Vec<BspInstanceImposters>,
    /// Active BSPs whose sbsp names an `instance imposters` tag (whether or
    /// not it built).
    pub with_tag: Vec<BspIndex>,
    pub warnings: Vec<String>,
}

impl LevelInstanceImposters {
    pub fn bsp(&self, index: BspIndex) -> Option<&BspInstanceImposters> {
        self.bsps.iter().find(|b| b.bsp == index)
    }
}

/// The build's inputs for `bsp`'s instances: the loaded instances (Halo 4's
/// merged), each one's `checksum` from the sbsp (a merged prefab instance
/// past the sbsp's own has none: 0, so only the position can match it),
/// Halo 4's brightness (the merge's, else the sbsp's), the compression
/// bounds.
fn instance_inputs(bsp: &LoadedBsp, root: &TagStruct<'_>) -> Vec<ImposterInstanceInput> {
    let stored: Vec<TagStruct<'_>> = block(root, "instanced geometry instances").map(|b| b.iter().collect()).unwrap_or_default();
    bsp.structure
        .instances
        .iter()
        .enumerate()
        .map(|(i, instance)| {
            let own = stored.get(i);
            let extra = bsp.prefabs.as_ref().and_then(|m| m.instance_extras.get(i));
            let brightness = extra
                .map(|e| e.imposter_brightness)
                .or_else(|| own.and_then(|e| e.read_real("imposter brightness")))
                .unwrap_or(0.0);
            let bounds = instance.compression_index.map(|c| {
                let b = read_compression_bounds_at(root, usize::from(c));
                [[b.px_min, b.py_min, b.pz_min], [b.px_max, b.py_max, b.pz_max]]
            });
            let stored_policy = extra
                .map(|e| e.imposter_policy)
                .or_else(|| own.map(|e| int(e, "imposter policy") as i8))
                .unwrap_or(0);
            ImposterInstanceInput {
                name: instance.name.clone(),
                checksum: own.map_or(0, |e| int(e, "checksum") as i32),
                matrix: instance.transform,
                world_center: point(instance.world_sphere_center),
                world_radius: instance.world_sphere_radius,
                brightness,
                bounds,
                stored_policy,
                stored_transition_distance: own.and_then(|e| e.read_real("imposter transition complete distance"))
                    .or_else(|| extra.map(|e| e.authored_imposter_transition_distance))
                    .unwrap_or(0.0),
            }
        })
        .collect()
}

/// Every active BSP's instance imposters (module doc), Reach and Halo 4;
/// nothing for another game.
pub fn instance_imposters_load(p: &BackendTags, level: &Level) -> LevelInstanceImposters {
    let mut out = LevelInstanceImposters { rules: ImposterRules::of(level.scenario.game), ..LevelInstanceImposters::default() };
    let Some(rules) = out.rules else { return out };
    for bsp in &level.bsps {
        let Some(sbsp_ref) = level.scenario.bsps.get(usize::from(bsp.index)).and_then(|b| b.structure.clone()) else { continue };
        let sbsp = match p.read_reference_shared(&sbsp_ref) {
            Ok(t) => t,
            Err(e) => {
                out.warnings.push(format!("{}: {e}", sbsp_ref.path));
                continue;
            }
        };
        let root = sbsp.root();
        let Some(iimz_ref) = tag_ref_field(&root, "instance imposters") else { continue };
        out.with_tag.push(bsp.index);
        let has_groups = root.field("flags").and_then(|f| f.flag_bits()).is_some_and(|bits| bits & 1 != 0);
        let groups = match &bsp.instance_groups {
            Some(rebuilt) => rebuilt.groups.clone(),
            None => structure_instance_groups_read_halo4(&sbsp).groups,
        };
        if !has_groups || groups.is_empty() {
            out.warnings.push(format!("BSP {}: no instance groups, no imposters built", bsp.index));
            continue;
        }
        let iimz = match p.read_reference_shared(&iimz_ref) {
            Ok(t) => t,
            Err(e) => {
                out.warnings.push(format!("{}: {e}", iimz_ref.path));
                continue;
            }
        };
        let mut definition = imposter_definition_read(&iimz);
        drop(iimz);
        if definition.instances.len() != definition.checksums.len() {
            out.warnings.push(format!("{}: {} instances, {} checksums: nothing matches", iimz_ref.path, definition.instances.len(), definition.checksums.len()));
        }
        let decompressed = decompress_raw_positions(&mut definition);
        let inputs = instance_inputs(bsp, &root);
        let build = build_instance_imposters(rules, &inputs, &groups, &definition);
        out.bsps.push(BspInstanceImposters {
            bsp: bsp.index,
            tag: iimz_ref,
            atlas: definition.atlas.clone(),
            atlas_tile_scale: definition.atlas_tile_scale(),
            build,
            decompressed,
        });
    }
    out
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
            instances: vec![(0, 0, 0), (0, 1, 0)],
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

    fn input(name: &str, checksum: i32, at: [f32; 3]) -> ImposterInstanceInput {
        ImposterInstanceInput {
            name: name.into(),
            checksum,
            matrix: identity_at(at[0], at[1], at[2]),
            world_center: at,
            world_radius: 1.0,
            brightness: 0.0,
            bounds: Some([[-1.0; 3], [1.0; 3]]),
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
        let d = definition();
        let reach = ImposterRules::Reach;
        assert_eq!(find_matching_imposter(reach, &input("a", 7, [100.0, 0.0, 0.0]), &d), Some(0));
        assert_eq!(find_matching_imposter(reach, &input("a", 8, [2.9, 0.0, 0.0]), &d), Some(0));
        assert_eq!(find_matching_imposter(reach, &input("a", 8, [3.1, 0.0, 0.0]), &d), None);
        assert_eq!(find_matching_imposter(reach, &input("c", 7, [0.0, 0.0, 0.0]), &d), None);
        let mut uneven = d.clone();
        uneven.instances.pop();
        assert_eq!(find_matching_imposter(reach, &input("a", 7, [0.0, 0.0, 0.0]), &uneven), None);
        let mut zero = d.clone();
        zero.checksums[0].transform_checksum = 0;
        assert_eq!(find_matching_imposter(reach, &input("a", 0, [100.0, 0.0, 0.0]), &zero), Some(0));
        assert_eq!(find_matching_imposter(ImposterRules::Halo4, &input("a", 0, [100.0, 0.0, 0.0]), &zero), None);
        assert_eq!(find_matching_imposter(ImposterRules::Halo4, &input("a", 0, [1.0, 0.0, 0.0]), &zero), Some(0), "the position half stands");
        assert_eq!(find_matching_imposter(ImposterRules::Halo4, &input("a", 7, [100.0, 0.0, 0.0]), &d), Some(0));
    }

    /// Instance 0 matches subpart 0 (two triangles, a polygon); instance 1
    /// matches the one-vertex subpart (empty, so Reach builds its rainbow
    /// box); instance 2 never matches (a box too, policy −1); instance 3 is
    /// in no group (no distance). Halo 4 builds no box and leaves the never
    /// matched at policy −1 (W1c), its distance by Halo 4's rule (the
    /// control: the same inputs under Reach's rules).
    #[test]
    fn the_build_matches_boxes_and_sets_distances() {
        let d = definition();
        let inputs = [input("a", 7, [0.0; 3]), input("b", 9, [50.0, 0.0, 0.0]), input("zz", 1, [9.0; 3]), input("a", 7, [0.0; 3])];
        let groups = [group(&[0, 1]), group(&[2])];
        let reach = build_instance_imposters(ImposterRules::Reach, &inputs, &groups, &d);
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
        let halo4 = build_instance_imposters(ImposterRules::Halo4, &inputs, &groups, &d);
        assert_eq!(halo4.counts.rainbow_boxes, 0);
        assert_eq!(halo4.policies[2], Some(-1));
        assert!((halo4.transition_distances[2].unwrap() - 2f32.powf(0.85) * 10.0).abs() < 1e-4);
        assert!((halo4.transition_distances[0].unwrap() - 2f32.powf(0.85) * 10.0).abs() < 1e-4);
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
        let halo4 = build_instance_imposters(ImposterRules::Halo4, &stored, &groups, &d);
        assert_eq!(halo4.policies[0], Some(POLICY_NEVER_OR_RAINBOW));
        assert_eq!(halo4.transition_distances[0], Some(400.0));
        assert!(halo4.imposters.iter().all(|i| i.instance != 0), "policy 5 draws no imposter");
        assert_eq!(halo4.transition_distances[1], Some(75.0));
        let plain = build_instance_imposters(ImposterRules::Halo4, &[input("a", 7, [0.0; 3]), input("b", 9, [50.0, 0.0, 0.0])], &groups, &d);
        assert_eq!((plain.policies[0], plain.transition_distances[1]), (Some(0), Some(120.0)), "control");
        assert!(plain.imposters.iter().any(|i| i.instance == 0));
        // Reach: instance 1's subpart is empty and a policy of 4 builds no
        // box, so it keeps its stored policy and distance.
        let mut none = d.clone();
        none.checksums[1].policy = POLICY_NONE;
        let mut reach_in = [input("a", 7, [0.0; 3]), input("b", 9, [50.0, 0.0, 0.0])];
        reach_in[1].stored_policy = 1;
        reach_in[1].stored_transition_distance = 33.0;
        let reach = build_instance_imposters(ImposterRules::Reach, &reach_in, &groups, &none);
        assert_eq!((reach.policies[1], reach.transition_distances[1]), (Some(1), Some(33.0)));
        let reach_box = build_instance_imposters(ImposterRules::Reach, &reach_in, &groups, &d);
        assert_eq!((reach_box.policies[1], reach_box.transition_distances[1]), (Some(2), Some(120.0)), "control: a box is built, the build's values stand");
    }

    #[test]
    fn h2amp_imposter_build_keeps_the_authored_prefab_transition() {
        use crate::structures::structure_prefabs_halo4::{InstanceExtra, StructurePrefabMerge};
        use crate::structures::structures::InstanceInfo;

        let tag = TagFile::new(blam_tags::test_kits::definitions_root().join("halo2amp_mcc/scenario_structure_bsp.json")).unwrap();
        let mut definition = definition();
        definition.checksums[0].transition_distance = 120.0;
        let mut bsp = LoadedBsp {
            index: 0,
            structure: crate::structures::structures::structure_bsp_read(&tag, GameId::Halo2Amp).unwrap(),
            geometry: Default::default(),
            lightmap: None,
            prefabs: Some(StructurePrefabMerge {
                instance_extras: vec![InstanceExtra { authored_imposter_transition_distance: 75.0, ..Default::default() }],
                ..Default::default()
            }),
            instance_groups: None,
        };
        bsp.structure.instances.push(InstanceInfo {
            name: "a".into(),
            transform: identity_at(0.0, 0.0, 0.0),
            world_sphere_radius: 1.0,
            imposter_transition_distance: 75.0,
            ..Default::default()
        });

        let distances = |bsp: &LoadedBsp| {
            let inputs = instance_inputs(bsp, &tag.root());
            let built = build_instance_imposters(ImposterRules::Halo4, &inputs, &[group(&[0])], &definition);
            (built.transition_distances[0], built.groups[0].maximum_imposter_distance, built.imposters[0].transition_distance)
        };
        assert_eq!(distances(&bsp), (Some(75.0), 75.0, 75.0));

        // No authored distance: a group-build default must not replace the
        // matching imposter's baked distance.
        bsp.prefabs.as_mut().unwrap().instance_extras[0].authored_imposter_transition_distance = 0.0;
        bsp.structure.instances[0].imposter_transition_distance = 2f32.powf(0.85) * 10.0;
        assert_eq!(distances(&bsp), (Some(120.0), 120.0, 120.0));
    }

    /// A card policy with geometry is a card; the box sits in 85% of the
    /// bounds about their centre, placed by the matrix.
    #[test]
    fn cards_and_the_rainbow_box() {
        let mut d = definition();
        d.instances[1] = (0, 0, 0);
        let built = build_instance_imposters(ImposterRules::Reach, &[input("b", 9, [50.0, 0.0, 0.0])], &[group(&[0])], &d);
        assert_eq!(built.imposters[0].kind, InstanceImposterKind::Card);
        let (vertices, triangles) = rainbow_box(&identity_at(10.0, 0.0, 0.0), [[0.0; 3], [2.0, 4.0, 6.0]]);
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
        let built = build_instance_imposters(ImposterRules::Reach, &[moved], &[group(&[0])], &d);
        assert_eq!(built.counts.moved, 1);
        assert_eq!(built.imposters[0].vertices[1].position, [0.0, 1.0, 2.0], "(1, 0, 0) turned onto +y and lifted");
        let still = build_instance_imposters(ImposterRules::Reach, &[input("a", 7, [0.0; 3])], &[group(&[0])], &d);
        assert_eq!((still.counts.moved, still.imposters[0].vertices[1].position), (0, [1.0, 0.0, 0.0]));
        let mut old = d;
        old.checksums[0].version = 0;
        old.checksums[0].matrix.scale = 2.0;
        let built = build_instance_imposters(ImposterRules::Reach, &[input("a", 7, [0.0; 3])], &[group(&[0])], &old);
        assert_eq!(built.imposters[0].vertices[1].position, [0.25, 0.0, 0.0], "scale 2 squared: 1 / 4");
    }

    /// Step 1 runs only with the flag and agreeing counts.
    #[test]
    fn raw_positions_decompress_only_when_flagged() {
        let mut d = definition();
        assert!(!decompress_raw_positions(&mut d));
        d.raw_compressed = true;
        assert!(!decompress_raw_positions(&mut d), "no compression infos");
        d.compression = vec![([2.0, 2.0, 2.0], [10.0, 0.0, 0.0])];
        assert!(decompress_raw_positions(&mut d));
        assert_eq!(d.meshes[0].vertices[1].position, [12.0, 0.0, 0.0]);
        assert!(!d.raw_compressed);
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
