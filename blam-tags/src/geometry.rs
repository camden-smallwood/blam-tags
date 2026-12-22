//! Geometry primitives shared across format-specific exporters
//! ([`crate::jms`], [`crate::ass`], future ones). Most items are
//! `pub(crate)` pipeline internals; the module is public for the few that
//! callers outside the crate use (`CompressionBounds`, the strip-to-list
//! helpers, `read_compression_bounds*`, `mesh_vertex_type`,
//! `collision_ring`, `JMS_TO_WORLD`).
//!
//! Categories:
//! - **Compression bounds**: dequantize bounds-compressed positions
//!   and texcoords from `render geometry/compression info[i]`. The
//!   six bounds floats are packed across two `real_point_3d` fields
//!   as the sequential tuple `[xmin, xmax, ymin, ymax, zmin, zmax]`
//!   (NOT min/max corners as the field type suggests).
//! - **Strip → list conversion**: restart-aware (`0xFFFF` sentinel)
//!   triangle-strip decoder with parity-flip windings + degenerate
//!   filtering. Matches TagTool's `ReadTriangleStrip` exactly.
//! - **BSP edge-ring walker** ([`collision_ring`]): the one walk around a
//!   collision surface, for `model_collision_geometry`,
//!   `collision_model` and `scenario_structure_bsp` (all have the same
//!   Halo BSP shape — surfaces walk an edge ring, each edge belongs to
//!   two surfaces, matching side decides start-vs-end vertex emission).
//!
//! Vector / quaternion / point math is now expressed via inherent
//! methods + `Ops` impls on the [`crate::math`] types
//! ([`crate::math::RealVector3d`], [`crate::math::RealPoint3d`],
//! [`crate::math::RealQuaternion`], [`crate::math::RealPlane3d`]).
//! Use those.
//!
//! World-units → JMS/ASS centimeter scale factor `SCALE` also
//! lives here so both format modules use the same value.

use crate::tag_files::tag_groups::{TagBlock, TagStruct};
use crate::tag_files::tag_fields::TagFieldData;
use crate::math::{RealPoint2d, RealPoint3d};
use crate::render_model::MeshVertexType;
use crate::{Reads, Want};

/// World-units → centimeter scale factor used by JMS / ASS export
/// (`position * SCALE` everywhere positions cross into the artist
/// source format).
pub(crate) const SCALE: f32 = 100.0;

/// The inverse: JMS / ASS centimeters → world units, for the importers.
pub const JMS_TO_WORLD: f32 = 1.0 / SCALE;

/// The `"<permutation> <region>"` stand-in cell the exporters give an
/// instance placement whose cell the tag does not record (see
/// [`instance_placement_cells`]): tool's material-name parser needs two
/// tokens (`sub_14010FE80`), and `default default` is its legacy
/// single-region cell.
pub(crate) const INSTANCE_MESH_CELL: &str = "default default";

/// The `"<permutation> <region>"` cell each of a render model's `count`
/// instance placements was authored in, as the exporters write it on the
/// placement's materials. From the comparison of 304 source ASS files with
/// their tags:
///
/// - a model with no regions (decorators and the like) was authored with an
///   empty cell, `""`;
/// - otherwise placement `i` belongs to the one permutation whose `instance
///   mask` has bit `i` set, when exactly one does and the bit is not set in
///   every permutation (Reach and Halo 4 record this; Halo 3 and ODST leave
///   every mask `0xFFFFFFFF`, and the high bits past the placements are set
///   in every cell);
/// - with no single such permutation the cell is not recoverable from the
///   tag, and [`INSTANCE_MESH_CELL`] stands in.
pub(crate) fn instance_placement_cells(root: &TagStruct<'_>, count: usize) -> Vec<String> {
    let mut cells: Vec<(String, [u32; 4])> = Vec::new();
    let regions = root.field_path("regions").and_then(|f| f.as_block());
    for region in regions.iter().flat_map(|block| (0..block.len()).filter_map(|i| block.element(i))) {
        let region_name = region.read_string_id("name").unwrap_or_default();
        let Some(perms) = region.field("permutations").and_then(|f| f.as_block()) else { continue };
        for perm in (0..perms.len()).filter_map(|i| perms.element(i)) {
            let perm_name = perm.read_string_id("name").unwrap_or_default();
            let mask = ["instance mask 0-31", "instance mask 32-63", "instance mask 64-95", "instance mask 96-127"]
                .map(|word| perm.read_int_any(word).unwrap_or(0) as u32);
            cells.push((format!("{perm_name} {region_name}"), mask));
        }
    }
    let region_less = regions.is_none_or(|block| block.is_empty());
    (0..count)
        .map(|i| {
            if region_less {
                return String::new();
            }
            let set = |mask: &[u32; 4]| mask.get(i / 32).is_some_and(|word| word >> (i % 32) & 1 == 1);
            let mut with_bit = cells.iter().filter(|(_, mask)| set(mask));
            match (with_bit.next(), with_bit.next()) {
                (Some((cell, _)), None) if cells.len() > 1 => cell.clone(),
                _ => INSTANCE_MESH_CELL.to_owned(),
            }
        })
        .collect()
}

//================================================================================
// Per-mesh vertex limits
//================================================================================

/// The format's own per-mesh vertex ceiling: `raw_vertex_block`'s `max_count`
/// is `UNSIGNED_SHORT_MAX`, and an index may then reach 65,534 with `0xFFFF`
/// left as the strip-restart sentinel. The importers' writers store indices
/// in words, so no game goes past this here.
pub const FORMAT_MAX_VERTICES_PER_MESH: usize = 65_535;

/// Tool's per-section vertex cap, one check shared by render models,
/// structures and instanced geometry: "section '%s' has too many vertices
/// (count=%d, max=%d)". Halo 3 and ODST refuse a count over `0x7FFF`
/// (H3 MCC tool.exe `sub_14015E100`, reached from `sub_14015BDD0` by
/// `import_render_model`, the structure importer and
/// `structure_build_instanced_geometries`; ODST MCC `sub_140161750`); Reach
/// refuses one over 16,777,214 (Reach MCC tool.exe `sub_1402B8DF0`), and
/// Campaign Evolved writes Reach-format tags. `None` for a game whose tool
/// has not been read.
pub fn tool_section_vertex_limit(game: crate::game::GameId) -> Option<usize> {
    use crate::game::GameId;
    match game {
        GameId::Halo3 | GameId::Halo3Odst => Some(0x7FFF),
        GameId::HaloReach | GameId::CampaignEvolved => Some(16_777_214),
        _ => None,
    }
}

/// The most vertices an importer puts in one mesh for `game`: tool's own
/// cap ([`tool_section_vertex_limit`]) within the format's
/// ([`FORMAT_MAX_VERTICES_PER_MESH`]). An unknown game gets the format's.
pub fn max_vertices_per_mesh(game: Option<crate::game::GameId>) -> usize {
    game.and_then(tool_section_vertex_limit)
        .map_or(FORMAT_MAX_VERTICES_PER_MESH, |limit| limit.min(FORMAT_MAX_VERTICES_PER_MESH))
}

/// Why a section is refused for its vertex count, in tool's words ("section
/// '%s' has too many vertices (count=%d, max=%d)", `sub_14015E100`), shared
/// by the render-model and structure importers. Tool never splits such a
/// section; neither does blam-tags.
pub fn section_vertex_cap_message(section: &str, vertices: usize, max: usize) -> String {
    format!("section '{section}' has too many vertices (count={vertices}, max={max})")
}

/// The game a definition file belongs to, from the folder it sits in
/// (`definitions/halo3_mcc/render_model.json` is Halo 3's).
pub fn game_of_definition(schema: &std::path::Path) -> Option<crate::game::GameId> {
    schema.parent()?.file_name()?.to_str().and_then(crate::game::GameId::from_id)
}

//================================================================================
// CompressionBounds
//================================================================================

/// Per-axis dequantization bounds for a `compression info[i]` entry.
/// Position and texcoord components are stored as 0..1 normalized
/// values; multiplying by `(max - min)` and adding `min` recovers
/// the original world / uv coordinate.
#[derive(Debug, Clone, Copy)]
pub struct CompressionBounds {
    // Default impl below delegates to `identity()` so callers (like
    // `RenderModel` which has `#[derive(Default)]`) compile.
    /// `true` if positions in this group were quantized — when `false`,
    /// [`Self::decompress_position`] is a passthrough.
    pub pos_compressed: bool,
    /// `true` if texcoords were quantized.
    pub uv_compressed: bool,
    pub px_min: f32, pub px_max: f32,
    pub py_min: f32, pub py_max: f32,
    pub pz_min: f32, pub pz_max: f32,
    pub u_min: f32, pub u_max: f32,
    pub v_min: f32, pub v_max: f32,
}

impl Default for CompressionBounds {
    fn default() -> Self { Self::identity() }
}

impl CompressionBounds {
    /// Identity bounds — `decompress_*` returns its input unchanged.
    /// Used for cluster meshes (already in world units) and as a
    /// fallback when the `compression info` index is out of range.
    pub fn identity() -> Self {
        Self {
            pos_compressed: false, uv_compressed: false,
            px_min: 0.0, px_max: 1.0, py_min: 0.0, py_max: 1.0, pz_min: 0.0, pz_max: 1.0,
            u_min: 0.0, u_max: 1.0, v_min: 0.0, v_max: 1.0,
        }
    }

    /// These bounds as the engine applies them to a mesh whose `vertex
    /// type` is `vertex_type` (see [`mesh_vertex_type`]).
    ///
    /// Decompression is gated by the vertex format, not the `compression
    /// flags` word, which [`read_compression_bounds_at`] reads.
    /// `s_compression_info::compression_flags` is referenced only in the
    /// struct definition and never read (checked against both the dllcache
    /// and Ares): the CPU extract path (`extract_rigid_vertex_data`) and the
    /// GPU submit path (`render_mesh_submit_compression`) apply the position
    /// and texcoord bounds whenever the format is rigid or skinned
    /// (positions stored normalized 0..1), and the world path
    /// (`extract_world_vertex_data`) copies full-precision floats with no
    /// bounds. Zanzibar `dome_light` is rigid with normalized vertices and
    /// `compression flags = 0`; trusting the flags rendered it at raw 0..1
    /// scale, about 5x too big and offset by +0.5. So rigid, skinned, flat
    /// rigid and flat skinned always decompress; world and flat world never
    /// do; any other type keeps the flags' answer.
    pub fn for_vertex_type(mut self, vertex_type: Option<MeshVertexType>) -> Self {
        use MeshVertexType as V;
        match vertex_type {
            Some(V::Rigid | V::Skinned | V::FlatRigid | V::FlatSkinned) => {
                self.pos_compressed = true;
                self.uv_compressed = true;
            }
            Some(V::World | V::FlatWorld) => {
                self.pos_compressed = false;
                self.uv_compressed = false;
            }
            _ => {}
        }
        self
    }

    /// [`Self::for_vertex_type`] with `mesh`'s own vertex type: what every
    /// reader of a mesh's vertices should decompress them with.
    pub fn for_mesh(self, mesh: &TagStruct<'_>) -> Self {
        self.for_vertex_type(mesh_vertex_type(mesh))
    }

    /// Map a 0..1 quantized position back into world units.
    /// Passthrough when [`Self::pos_compressed`] is `false`.
    pub fn decompress_position(&self, p: RealPoint3d) -> RealPoint3d {
        if !self.pos_compressed { return p; }
        RealPoint3d {
            x: self.px_min + p.x * (self.px_max - self.px_min),
            y: self.py_min + p.y * (self.py_max - self.py_min),
            z: self.pz_min + p.z * (self.pz_max - self.pz_min),
        }
    }

    /// Map a 0..1 quantized texcoord back into uv units.
    /// Passthrough when [`Self::uv_compressed`] is `false`.
    pub fn decompress_texcoord(&self, uv: RealPoint2d) -> RealPoint2d {
        if !self.uv_compressed { return uv; }
        RealPoint2d {
            x: self.u_min + uv.x * (self.u_max - self.u_min),
            y: self.v_min + uv.y * (self.v_max - self.v_min),
        }
    }
}

/// A `render geometry/meshes[i]` element's `vertex type`, or `None` when it
/// has none. The field is a `char enum` in most tags and resolves by option
/// name, but some (e.g. zanzibar `dome_light`) carry an embedded schema that
/// types it `char integer`, with no names: that value is the option index,
/// and the first options (`world` through `flat skinned`) sit at the same
/// index in every game.
pub fn mesh_vertex_type(mesh: &TagStruct<'_>) -> Option<MeshVertexType> {
    MeshVertexType::of_mesh(mesh).or_else(|| match mesh.field("vertex type")?.value()? {
        TagFieldData::CharInteger(value) => <MeshVertexType as num_traits::FromPrimitive>::from_i8(value)
            .filter(|&kind| (kind as i8) <= MeshVertexType::FlatSkinned as i8),
        _ => None,
    })
}

/// Read `render geometry/compression info[0]`. For `render_model`
/// and sbsp clusters which share the global bounds.
pub fn read_compression_bounds(root: &TagStruct<'_>) -> CompressionBounds {
    read_compression_bounds_at(root, 0)
}

/// Read `render geometry/compression info[index]`. sbsp's instance
/// definitions carry per-definition `compression index` since each
/// instanced geometry has its own bounds. Falls back to identity if
/// the index is out of range.
pub fn read_compression_bounds_at(root: &TagStruct<'_>, index: usize) -> CompressionBounds {
    read_compression_bounds_at_path(root, "render geometry", index)
}

/// As [`read_compression_bounds_at`], for render geometry held under
/// another field (`imposter_model`'s is `geometry`).
pub fn read_compression_bounds_at_path(
    root: &TagStruct<'_>,
    geometry_path: &str,
    index: usize,
) -> CompressionBounds {
    let Some(ci_block) = root
        .field_path(&format!("{geometry_path}/compression info"))
        .and_then(|f| f.as_block())
        else { return CompressionBounds::identity(); };
    if index >= ci_block.len() { return CompressionBounds::identity(); }
    let ci = ci_block.element(index).unwrap();
    let mut pos_compressed = true;
    let mut uv_compressed = true;
    // By option name (every gen3 schema names bits 0 and 1 `compressed
    // position` and `compressed texcoord`), with the bit as a fallback for a
    // schema whose flags carry no names or that stores them as an integer.
    if let Some(flags) = ci.field("compression flags") {
        let raw = flags.flag_bits().or_else(|| flags.value().and_then(|v| v.int_any()).map(|v| v as u64));
        let set = |name: &str, bit: u64| flags.flag(name).map(|f| f.is_set()).or_else(|| raw.map(|v| v & bit != 0));
        if let Some(on) = set("compressed position", 0x1) {
            pos_compressed = on;
        }
        if let Some(on) = set("compressed texcoord", 0x2) {
            uv_compressed = on;
        }
    }
    // Six floats packed as the sequential tuple
    // `[xmin, xmax, ymin, ymax, zmin, zmax]` across two
    // `real_point_3d` fields. Despite the field type, this is NOT a
    // min/max corner pair.
    let pb0 = ci.read_point3d("position bounds 0");
    let pb1 = ci.read_point3d("position bounds 1");
    let tb0 = match ci.field("texcoord bounds 0").and_then(|f| f.value()) {
        Some(TagFieldData::RealPoint2d(p)) => p, _ => RealPoint2d { x: 0.0, y: 1.0 },
    };
    let tb1 = match ci.field("texcoord bounds 1").and_then(|f| f.value()) {
        Some(TagFieldData::RealPoint2d(p)) => p, _ => RealPoint2d { x: 0.0, y: 1.0 },
    };
    CompressionBounds {
        pos_compressed, uv_compressed,
        px_min: pb0.x, px_max: pb0.y,
        py_min: pb0.z, py_max: pb1.x,
        pz_min: pb1.y, pz_max: pb1.z,
        u_min: tb0.x, u_max: tb0.y,
        v_min: tb1.x, v_max: tb1.y,
    }
}

//================================================================================
// Triangle-strip → list
//================================================================================

/// Restart-aware (`0xFFFF` sentinel) triangle-strip decoder. Splits
/// the strip on restart sentinels, then within each sub-strip flips
/// winding parity per local position and drops degenerate windows
/// (any two indices equal — these are splice triangles used to stitch
/// strip pieces together).
pub fn strip_to_list(strip: &[u16]) -> Vec<(u16, u16, u16)> {
    strip_to_list_with(strip, 0xFFFF)
}

/// u32 sibling of [`strip_to_list`] — restart sentinel is `0xFFFFFFFF`
/// instead of `0xFFFF`. Needed for meshes that index >65k vertices via
/// the `raw indices32` block (e.g. H4 X360 monolithic placeholders
/// like `bigmuthafucka`). Same semantics: restart-aware, drops
/// degenerate windows, flips winding parity per local position.
pub fn strip_to_list_u32(strip: &[u32]) -> Vec<(u32, u32, u32)> {
    strip_to_list_with(strip, 0xFFFFFFFF)
}

/// [`strip_to_list`] for any index width, with `restart` as the sentinel.
fn strip_to_list_with<T: Copy + Eq>(strip: &[T], restart: T) -> Vec<(T, T, T)> {
    let mut out = Vec::with_capacity(strip.len().saturating_sub(2));
    for segment in strip.split(|&x| x == restart) {
        for i in 0..segment.len().saturating_sub(2) {
            let (a, b, c) = (segment[i], segment[i + 1], segment[i + 2]);
            if a == b || b == c || a == c { continue; }
            if i % 2 == 0 { out.push((a, b, c)); }
            else          { out.push((a, c, b)); }
        }
    }
    out
}

/// The triangles one Halo 2 geometry part draws from its section's `strip
/// indices`: the part's `strip start index`/`strip length` range, read as a
/// triangle list when the part sets `override triangle list` and as a
/// restart-aware strip ([`strip_to_list`]) otherwise.
///
/// This is the choice halo2_mcc's object renderer makes per part
/// (`rasterizer_visible_section_render`: list when the flag is set, strip
/// when not). Flagged parts (the scarab, the Zanzibar wheel, the Delta Temple
/// gondolas) hold `3 * total triangle count` indices; decoded as a strip they
/// grow ~2.7x the triangles, most of them bridging unrelated vertices.
/// Structure geometry always draws as a list and does not come through here.
pub(crate) fn h2_part_triangles(part: &TagStruct<'_>, indices: &[u16]) -> Vec<(u16, u16, u16)> {
    // Both are `short_integer`, so a start or length past 32,767 reads back
    // negative; unwrap them the way part index starts are.
    let start = index_start(part.read_int_any("strip start index").unwrap_or(0));
    let len = index_count(part.read_int_any("strip length").unwrap_or(0));
    let Some(range) = indices.get(start..start.saturating_add(len).min(indices.len())) else {
        return Vec::new();
    };
    let is_list = part
        .field("flags")
        .and_then(|f| f.flag("override triangle list"))
        .is_some_and(|flag| flag.is_set());
    if is_list {
        range.as_chunks::<3>().0.iter().map(|t| (t[0], t[1], t[2])).collect()
    } else {
        strip_to_list(range)
    }
}

/// A tag reference's name: the last segment of its `\\`-separated path.
/// `None` when that is empty — a null reference, or a path ending in a
/// separator.
///
/// Not `Path::file_stem`: a reference path carries no extension, so a stem
/// would cut a tag named `probe. multipurpose` down to `probe`.
pub(crate) fn tag_path_basename(path: &str) -> Option<&str> {
    path.rsplit('\\').next().filter(|name| !name.is_empty())
}

/// The material name a shader reference gives an extracted JMS/ASS: its
/// [`tag_path_basename`], or `default` for a null reference.
pub(crate) fn shader_basename(path: &str) -> String {
    tag_path_basename(path).unwrap_or("default").to_owned()
}

//================================================================================
// Mesh indices
//================================================================================

/// An element of `raw indices` or `raw indices32`: each has one of the two.
struct RawIndexFields;

impl RawIndexFields {
    const WORD: usize = 0;
    const DWORD: usize = 1;
}

impl Reads for RawIndexFields {
    const FIELDS: &'static [Want] = &[Want::new("word"), Want::new("dword")];
}

/// A mesh's index buffer from its `per mesh temporary` element, widened to
/// `u32`: the 16-bit `raw indices` when it has any, else `raw indices32`
/// (meshes with more vertices than 16 bits can address). `None` when neither
/// has any.
///
/// `raw indices`' `word` is declared `short_integer` in every schema, so an
/// index of 32,768 or more reads back negative; it is masked to its 16 bits.
pub(crate) fn read_mesh_indices(pmt: &TagStruct<'_>) -> Option<Vec<u32>> {
    let read = |block: &str, field: usize, mask: u32| -> Option<Vec<u32>> {
        let block = pmt.field(block).and_then(|f| f.as_block()).filter(|b| !b.is_empty())?;
        let plan = block.plan::<RawIndexFields>();
        Some(match block.column(&plan, field) {
            Some(column) => (0..block.len()).map(|row| column.int(row) as u32 & mask).collect(),
            None => block
                .iter()
                .map(|row| {
                    let value = row.planned(&plan, field).and_then(|f| f.value()).and_then(|v| v.int_any());
                    value.unwrap_or(0) as u32 & mask
                })
                .collect(),
        })
    };
    read("raw indices", RawIndexFields::WORD, 0xFFFF)
        .or_else(|| read("raw indices32", RawIndexFields::DWORD, u32::MAX))
}

/// [`read_mesh_indices`] for a triangle strip, ready for
/// [`strip_to_list_u32`]: a 16-bit strip's restart (0xFFFF) becomes the
/// 32-bit one, so both widths split where they did.
pub(crate) fn read_mesh_strip_indices(pmt: &TagStruct<'_>) -> Option<Vec<u32>> {
    let narrow = pmt.field("raw indices").and_then(|f| f.as_block()).is_some_and(|b| !b.is_empty());
    let mut indices = read_mesh_indices(pmt)?;
    if narrow {
        for index in indices.iter_mut().filter(|index| **index == 0xFFFF) {
            *index = u32::MAX;
        }
    }
    Some(indices)
}

/// A part's or subpart's `index start` as a position in the index buffer.
/// Halo 3 declares it a signed `short_integer`, so a start past 32,767 reads
/// back negative; Halo 4 widened it to `long_integer`. Negative can only be
/// the Halo 3 wrap.
pub(crate) fn index_start(start: i128) -> usize {
    if start < 0 { (start as i16 as u16) as usize } else { start as usize }
}

/// A part's or subpart's index count (or a subpart start or count), unwrapped
/// the way [`index_start`] unwraps a start. Halo 3 and ODST declare these
/// `short_integer`, so a part with more than 32,767 indices reads back
/// negative; Reach and Halo 4 widened them. A negative value can only be the
/// 16-bit wrap, never "no indices".
pub(crate) fn index_count(count: i128) -> usize {
    index_start(count)
}

/// The span of `indices` a raw `index start` / `index count` pair names
/// (unwrapped by [`index_start`] and [`index_count`]), clamped to the buffer,
/// or `None` for an empty span or one that starts past the end.
pub(crate) fn index_range(indices: &[u32], start: i128, count: i128) -> Option<&[u32]> {
    let start = index_start(start);
    let count = index_count(count);
    if count == 0 || start >= indices.len() {
        return None;
    }
    let end = start.saturating_add(count).min(indices.len());
    Some(&indices[start..end])
}

/// [`index_range`] for a part or subpart element's `index start` and `index
/// count` fields (0 when absent).
pub(crate) fn part_index_range<'i>(indices: &'i [u32], part: &TagStruct<'_>) -> Option<&'i [u32]> {
    index_range(
        indices,
        part.read_int_any("index start").unwrap_or(0),
        part.read_int_any("index count").unwrap_or(0),
    )
}

/// A mesh's index buffer read for the way it draws: [`read_mesh_strip_indices`]
/// for a strip, so a 16-bit restart splits the strip in
/// [`strip_to_list_u32`] instead of naming vertex 65,535, and
/// [`read_mesh_indices`] for a list.
pub(crate) fn read_mesh_indices_for(pmt: &TagStruct<'_>, is_strip: bool) -> Option<Vec<u32>> {
    if is_strip { read_mesh_strip_indices(pmt) } else { read_mesh_indices(pmt) }
}

/// Whether a render mesh's indices are a triangle strip. The game decides
/// from the mesh's raw data (`per mesh temporary[i]/flags`):
/// `render_geometry_raw_data_get_part_triangle_count` (Ares, Halo 3 MCC) reads a
/// list when `indices are triangle lists` is set and a strip otherwise. The
/// mesh's `index buffer type` is the cache's runtime record and can be
/// `DEFAULT` on a strip (77 Reach meshes, all strip-flagged; m10's hay bales among them, whose
/// parts run 1,108 indices: no list), so it only decides for a mesh with no
/// raw data flags, defaulting to a strip.
pub(crate) fn mesh_is_triangle_strip(mesh: &TagStruct<'_>, pmt: &TagStruct<'_>) -> bool {
    if let Some(flags) = pmt.read_flag_names("flags") {
        return !flags.iter().any(|(_, name)| name == "indices are triangle lists");
    }
    mesh.field("index buffer type")
        .and_then(|f| f.value())
        .map(|v| matches!(v, TagFieldData::CharEnum { name: Some(n), .. } if n == "triangle strip"))
        .unwrap_or(true)
}

//================================================================================
// BSP edge-ring walker
//================================================================================

/// One winged edge of a collision BSP: vertices, following edges and
/// surfaces by number, -1 for none.
///
/// An edge runs from `start` to `end` around the surface on its `left`,
/// whose ring goes on at `forward`; the surface on its `right` runs along it
/// the other way and goes on at `reverse`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CollisionEdge {
    pub start: i32,
    pub end: i32,
    pub forward: i32,
    pub reverse: i32,
    pub left: i32,
    pub right: i32,
}

/// The vertices of `surface` in order, walked from `first_edge`. `None`: a
/// missing edge, one that names the surface on neither side, or a ring that is
/// not closed after `limit` steps. What was walked until then is no polygon: a
/// chord would close it into a shape that is not the surface.
///
/// `edge` gives an edge by number, `None` past the end. Each caller has its
/// own limit; two sides to an edge make a ring of more than twice the edges
/// impossible.
pub fn collision_ring(
    surface: i32,
    first_edge: i32,
    limit: usize,
    edge: impl Fn(i32) -> Option<CollisionEdge>,
) -> Option<Vec<i32>> {
    let mut ring = Vec::new();
    let mut at = first_edge;
    for _ in 0..limit {
        let here = edge(at)?;
        at = if here.left == surface {
            ring.push(here.start);
            here.forward
        } else if here.right == surface {
            ring.push(here.end);
            here.reverse
        } else {
            return None;
        };
        if at == first_edge {
            return Some(ring);
        }
    }
    None
}

/// Edge `at` of a list, as [`collision_ring`] asks for it.
pub(crate) fn edge_at(edges: &[CollisionEdge], at: i32) -> Option<CollisionEdge> {
    edges.get(usize::try_from(at).ok()?).copied()
}

/// One of Halo's winged-edge index fields, read at the width the tag stores.
///
/// In a small BSP `start vertex`, `forward edge`, `left surface` and `first edge`
/// are `short_integer` — an unsigned word the decoder sign-extends — so NONE
/// (`0xFFFF`) arrives as `-1`, and *so does every real reference from 32,768 up*.
/// Read signed, the ring walk stops at `current < 0` on its first edge, a surface
/// past 32,767 never matches the one being walked, and a vertex past 32,767 reads
/// as missing and exports at the origin. A large BSP keeps the same fields as
/// `long_integer`, where NONE is `0xFFFF_FFFF`, so the width cannot be assumed —
/// it comes from the field.
///
/// A structure BSP really does need the range: armory alone has 46,707 edges.
///
/// `collision_verify` had already worked this out for its own reader, twice, in two
/// spellings, while the exporters read the same fields signed. That rule lives here
/// now and every walker calls it, because the exporter and the verifier disagreeing
/// about what an index means is worse than either being wrong alone — the verifier
/// agrees with itself, reports the tree sound, and the export is missing collision.
pub(crate) fn index_field(tag: &TagStruct<'_>, name: &str) -> i32 {
    tag.field(name).and_then(|field| field.value()).map_or(-1, |value| index_value(&value))
}

/// The rule of [`index_field`] for a value.
fn index_value(value: &TagFieldData) -> i32 {
    // The field's own width decides what NONE is, and how many bits are an index.
    let (bits, width): (u64, usize) = match *value {
        TagFieldData::ByteInteger(v) => (v as u64, 1),
        TagFieldData::CharInteger(v) => (v as u64, 1),
        TagFieldData::WordInteger(v) => (v as u64, 2),
        TagFieldData::ShortInteger(v) => (v as u64, 2),
        TagFieldData::DwordInteger(v) => (v as u64, 4),
        TagFieldData::LongInteger(v) => (v as u64, 4),
        TagFieldData::QwordInteger(v) => (v, 8),
        TagFieldData::Int64Integer(v) => (v as u64, 8),
        // Not an integer field: absent.
        _ => return -1,
    };
    stored_index(bits, width)
}

/// The rule of [`index_field`] for the bits of an integer stored in `width`
/// bytes; bits above them (a decoder's sign extension) do not count.
fn stored_index(bits: u64, width: usize) -> i32 {
    let none = match width {
        1 => u8::MAX as u64,
        2 => u16::MAX as u64,
        4 => u32::MAX as u64,
        _ => u64::MAX,
    };
    let bits = bits & none;
    if bits == none || bits > i32::MAX as u64 {
        return -1;
    }
    bits as i32
}

/// The six fields of an `edges` element, in [`CollisionEdge`]'s order.
struct EdgeFields;

impl Reads for EdgeFields {
    const FIELDS: &'static [Want] = &[
        Want::new("start vertex"),
        Want::new("end vertex"),
        Want::new("forward edge"),
        Want::new("reverse edge"),
        Want::new("left surface"),
        Want::new("right surface"),
    ];
}

/// A BSP's `edges` block, read once so the edge-ring walk doesn't go through
/// the field API per step. Missing fields read as `-1`, and every index goes
/// by the rule of [`index_field`] — these are unsigned words.
pub(crate) fn read_edge_rows(edges: &TagBlock<'_>) -> Vec<CollisionEdge> {
    let plan = edges.plan::<EdgeFields>();
    let columns: [_; 6] = std::array::from_fn(|field| edges.column(&plan, field));
    let index = |row: usize, field: usize| match &columns[field] {
        Some(column) => stored_index(column.int(row) as u64, column.bytes(row).len()),
        None => edges
            .element(row)
            .and_then(|edge| edge.planned(&plan, field)?.value())
            .map_or(-1, |value| index_value(&value)),
    };
    (0..edges.len())
        .map(|row| CollisionEdge {
            start: index(row, 0),
            end: index(row, 1),
            forward: index(row, 2),
            reverse: index(row, 3),
            left: index(row, 4),
            right: index(row, 5),
        })
        .collect()
}

/// [`collision_ring`] over a whole `edges` block, empty for a broken ring.
/// Used by `collision_model` (object collision) and `scenario_structure_bsp`
/// (level collision).
pub(crate) fn walk_surface_ring(
    surface_index: i32,
    first_edge: i32,
    edges: &[CollisionEdge],
) -> Vec<i32> {
    collision_ring(surface_index, first_edge, edges.len() * 2 + 8, |at| edge_at(edges, at)).unwrap_or_default()
}

/// Write `values` tab-separated on one line at the JMS / ASS / JMA text
/// formats' ten decimal places, `-0` written as `0`.
pub(crate) fn write_floats<W: std::io::Write>(w: &mut W, values: &[f32]) -> std::io::Result<()> {
    for (i, v) in values.iter().enumerate() {
        let v = if *v == -0.0 { 0.0 } else { *v };
        if i + 1 < values.len() {
            write!(w, "{:.10}\t", v)?;
        } else {
            writeln!(w, "{:.10}", v)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {

    /// E04-a-S9-02: an inverted span (`max < min`) decompresses to the
    /// authored point, as a forward span does: the compressor stored
    /// `(p − min)/(max − min)` and the two reflections cancel. So a triangle
    /// keeps its authored winding and the exporter must not swap it.
    #[test]
    fn an_inverted_span_decompresses_to_the_authored_point() {
        use super::CompressionBounds;
        use crate::math::RealPoint3d;
        let authored = [
            RealPoint3d { x: 1.0, y: 2.0, z: 3.0 },
            RealPoint3d { x: 4.0, y: 2.5, z: 3.0 },
            RealPoint3d { x: 1.5, y: 6.0, z: 3.5 },
        ];
        let bounds = CompressionBounds {
            pos_compressed: true,
            // x inverted, y and z forward: an odd count.
            px_min: 5.0, px_max: 0.0,
            py_min: 0.0, py_max: 8.0,
            pz_min: 2.0, pz_max: 4.0,
            ..CompressionBounds::identity()
        };
        let compress = |p: RealPoint3d| RealPoint3d {
            x: (p.x - bounds.px_min) / (bounds.px_max - bounds.px_min),
            y: (p.y - bounds.py_min) / (bounds.py_max - bounds.py_min),
            z: (p.z - bounds.pz_min) / (bounds.pz_max - bounds.pz_min),
        };
        let back = authored.map(|p| bounds.decompress_position(compress(p)));
        for (b, a) in back.iter().zip(&authored) {
            assert!(b.distance_to(*a) < 1e-5, "{b:?} vs {a:?}");
        }
        let normal = |t: &[RealPoint3d; 3]| (t[1] - t[0]).cross(t[2] - t[0]);
        assert!(normal(&back).dot(normal(&authored)) > 0.0, "the winding must survive decompression");
    }

    /// E04a-14: a placement's cell comes from the permutation whose instance
    /// mask singles it out (Reach marine), is empty for a region-less model
    /// (a Halo 3 decorator), and is the stand-in where every mask is set
    /// (Halo 3 brute).
    #[test]
    fn instance_placement_cells_follow_the_masks() {
        let cells_of = |var: &str, path: &str| {
            let tags = crate::test_kits::kit_tags(var)?;
            let tag = crate::TagFile::read(tags.join(path)).unwrap_or_else(|e| panic!("read {path}: {e}"));
            let root = tag.root();
            let count = root.field("instance placements").and_then(|f| f.as_block()).map_or(0, |b| b.len());
            Some(super::instance_placement_cells(&root, count))
        };
        if let Some(cells) = cells_of("BLAM_TEST_HREK", "objects/characters/marine/marine.render_model") {
            assert_eq!(cells.len(), 35);
            assert_eq!(cells[0], "trooper_radio flair_backpack");
            assert_eq!(cells[1], "trooper_light flair_backpack");
        }
        if let Some(cells) = cells_of("BLAM_TEST_H3EK", "levels/dlc/shared/decorators/antenna/antenna.render_model") {
            assert!(!cells.is_empty() && cells.iter().all(String::is_empty), "{cells:?}");
        }
        if let Some(cells) = cells_of("BLAM_TEST_H3EK", "objects/characters/brute/brute.render_model") {
            assert!(!cells.is_empty() && cells.iter().all(|c| c == super::INSTANCE_MESH_CELL), "{cells:?}");
        }
    }

    /// Tool's per-section vertex cap: 32,767 for Halo 3 and ODST, within the
    /// format's 65,535 for Reach, the format's for a game not read.
    #[test]
    fn the_per_mesh_vertex_cap_is_tools_for_the_game() {
        use crate::game::GameId;
        assert_eq!(max_vertices_per_mesh(Some(GameId::Halo3)), 32_767);
        assert_eq!(max_vertices_per_mesh(Some(GameId::Halo3Odst)), 32_767);
        assert_eq!(max_vertices_per_mesh(Some(GameId::HaloReach)), 65_535);
        assert_eq!(max_vertices_per_mesh(None), 65_535);
        let schema = std::path::Path::new("definitions/halo3odst_mcc/scenario_structure_bsp.json");
        assert_eq!(game_of_definition(schema), Some(GameId::Halo3Odst));
    }
    use super::*;
    use crate::{TagFieldData, TagFile};

    /// A Halo 3 part with more than 32,767 indices stores a negative
    /// `short_integer` count; it is the 16-bit wrap, not an empty part.
    #[test]
    fn a_short_index_count_past_32767_is_unwrapped_not_dropped() {
        assert_eq!(index_count(40_000i128 - 65_536), 40_000);
        assert_eq!(index_count(-1), 65_535);
        assert_eq!(index_count(0), 0);
        assert_eq!(index_count(70_000), 70_000);
    }

    /// `raw indices` stores `word` as a signed short, so the upper half of the
    /// 16-bit range reads back negative and has to come out as the index it is.
    #[test]
    fn a_16_bit_index_past_32767_is_not_sign_extended() {
        let schema = "../definitions/halo3_mcc/render_model.json";
        if !std::path::Path::new(schema).exists() {
            eprintln!("skipping: {schema} is missing");
            return;
        }
        let mut tag = TagFile::new(schema).unwrap();
        let mut root = tag.root_mut();
        let mut pmt = root.field_path_mut("render geometry/per mesh temporary").unwrap();
        let mut pmt = pmt.as_block_mut().unwrap();
        let element = pmt.add_element();
        let mut element = pmt.element_mut(element).unwrap();
        let mut field = element.field_path_mut("raw indices").unwrap();
        let mut indices = field.as_block_mut().unwrap();
        for value in [0i16, 32767, -32768, -1] {
            let index = indices.add_element();
            let mut word = indices.element_mut(index).unwrap();
            word.field_path_mut("word").unwrap().set(TagFieldData::ShortInteger(value)).unwrap();
        }

        let pmt = tag.root().field_path("render geometry/per mesh temporary").unwrap();
        let pmt = pmt.as_block().unwrap().element(0).unwrap();
        assert_eq!(read_mesh_indices(&pmt), Some(vec![0, 32767, 32768, 65535]));
    }

    /// A 16-bit strip's 0xFFFF is its restart, which [`strip_to_list_u32`]
    /// knows as `u32::MAX`; a 32-bit strip's 0xFFFF is a vertex.
    #[test]
    fn a_16_bit_strip_restart_widens_and_a_32_bit_index_does_not() {
        let schema = "../definitions/haloreach_mcc/render_model.json";
        if !std::path::Path::new(schema).exists() {
            eprintln!("skipping: {schema} is missing");
            return;
        }
        let build = |block: &str, field: &str, values: &[i32], data: fn(i32) -> TagFieldData| {
            let mut tag = TagFile::new(schema).unwrap();
            let mut root = tag.root_mut();
            let mut pmt = root.field_path_mut("render geometry/per mesh temporary").unwrap();
            let mut pmt = pmt.as_block_mut().unwrap();
            let element = pmt.add_element();
            let mut element = pmt.element_mut(element).unwrap();
            let mut holder = element.field_path_mut(block).unwrap();
            let mut indices = holder.as_block_mut().unwrap();
            for &value in values {
                let index = indices.add_element();
                let mut entry = indices.element_mut(index).unwrap();
                entry.field_path_mut(field).unwrap().set(data(value)).unwrap();
            }
            tag
        };
        let narrow = build("raw indices", "word", &[0, 1, -1, 2], |value| TagFieldData::ShortInteger(value as i16));
        let pmt = narrow.root().field_path("render geometry/per mesh temporary").unwrap();
        let pmt = pmt.as_block().unwrap().element(0).unwrap();
        assert_eq!(read_mesh_strip_indices(&pmt), Some(vec![0, 1, u32::MAX, 2]));
        assert_eq!(read_mesh_indices(&pmt), Some(vec![0, 1, 65535, 2]), "a list keeps it");
        let wide = build("raw indices32", "dword", &[0, 70_000, 65535, 2], TagFieldData::LongInteger);
        let pmt = wide.root().field_path("render geometry/per mesh temporary").unwrap();
        let pmt = pmt.as_block().unwrap().element(0).unwrap();
        assert_eq!(read_mesh_strip_indices(&pmt), Some(vec![0, 70_000, 65535, 2]));
    }

    /// The exporters read a strip through the restart-aware reader, so a
    /// 16-bit restart splits the strip instead of naming vertex 65,535 and
    /// shifting the winding of every later segment.
    #[test]
    fn a_strip_read_for_drawing_splits_at_its_16_bit_restart() {
        let schema = "../definitions/haloreach_mcc/render_model.json";
        if !std::path::Path::new(schema).exists() {
            eprintln!("skipping: {schema} is missing");
            return;
        }
        let mut tag = TagFile::new(schema).unwrap();
        let mut root = tag.root_mut();
        let mut pmt = root.field_path_mut("render geometry/per mesh temporary").unwrap();
        let mut pmt = pmt.as_block_mut().unwrap();
        let element = pmt.add_element();
        let mut element = pmt.element_mut(element).unwrap();
        let mut holder = element.field_path_mut("raw indices").unwrap();
        let mut indices = holder.as_block_mut().unwrap();
        for value in [0i16, 1, 2, -1, 3, 4, 5] {
            let index = indices.add_element();
            let mut entry = indices.element_mut(index).unwrap();
            entry.field_path_mut("word").unwrap().set(TagFieldData::ShortInteger(value)).unwrap();
        }
        let pmt = tag.root().field_path("render geometry/per mesh temporary").unwrap();
        let pmt = pmt.as_block().unwrap().element(0).unwrap();
        let strip = read_mesh_indices_for(&pmt, true).unwrap();
        // Two segments, each drawn with its own even-first winding.
        assert_eq!(strip_to_list_u32(&strip), vec![(0, 1, 2), (3, 4, 5)]);
        assert_eq!(read_mesh_indices_for(&pmt, false), Some(vec![0, 1, 2, 65535, 3, 4, 5]));
    }

    /// The game reads strip-or-list from the raw data flags
    /// (`render_geometry_raw_data_get_part_triangle_count`): a mesh whose
    /// `index buffer type` is `DEFAULT` (what a new tag holds) is a strip when
    /// its flags say strip, and a list only when they say list (the control).
    #[test]
    fn strip_or_list_follows_the_raw_data_flags_not_a_default_buffer_type() {
        let schema = "../definitions/haloreach_mcc/render_model.json";
        if !std::path::Path::new(schema).exists() {
            eprintln!("skipping: {schema} is missing");
            return;
        }
        let build = |flags: u32| {
            let mut tag = TagFile::new(schema).unwrap();
            let mut root = tag.root_mut();
            for block in ["render geometry/meshes", "render geometry/per mesh temporary"] {
                root.field_path_mut(block).unwrap().as_block_mut().unwrap().add_element();
            }
            let mut pmt = root.field_path_mut("render geometry/per mesh temporary").unwrap();
            let mut pmt = pmt.as_block_mut().unwrap();
            let mut element = pmt.element_mut(0).unwrap();
            element.field_path_mut("flags").unwrap().set(TagFieldData::LongFlags { value: flags, names: Vec::new() }).unwrap();
            tag
        };
        let is_strip = |tag: &TagFile| {
            let root = tag.root();
            let mesh = root.field_path("render geometry/meshes").unwrap().as_block().unwrap().element(0).unwrap();
            assert!(
                matches!(mesh.field("index buffer type").and_then(|f| f.value()), Some(TagFieldData::CharEnum { name: Some(n), .. }) if n == "DEFAULT"),
                "the mesh's buffer type is DEFAULT"
            );
            let pmt = root.field_path("render geometry/per mesh temporary").unwrap().as_block().unwrap().element(0).unwrap();
            mesh_is_triangle_strip(&mesh, &pmt)
        };
        assert!(is_strip(&build(1)), "indices are triangle strips: a strip");
        assert!(!is_strip(&build(2)), "indices are triangle lists: a list");
        assert!(is_strip(&build(0)), "no flag: the game's strip");
    }

    /// The user's case (m10's hay bales, scenery[11] and [12]): the bale's
    /// one mesh is `DEFAULT` with strip flags and its parts are strips (part
    /// 2 runs 1,108 indices, no list). Read as a list it drew 1,854 scattered
    /// triangles; as the game's strip every part's span decodes whole. The
    /// control, a `triangle strip` mesh, reads the same either way.
    #[test]
    fn reach_hay_bale_decodes_as_the_strip_its_flags_name() {
        let Some(tags) = std::env::var_os("BLAM_TEST_HREK").map(std::path::PathBuf::from) else {
            eprintln!("skipping reach_hay_bale_decodes_as_the_strip_its_flags_name: set BLAM_TEST_HREK");
            return;
        };
        let tags = if tags.join("tags").is_dir() { tags.join("tags") } else { tags };
        let strips = |relative: &str| {
            let path = tags.join(relative);
            let tag = TagFile::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
            let root = tag.root();
            let mesh = root.field_path("render geometry/meshes").unwrap().as_block().unwrap().element(0).unwrap();
            let pmt = root.field_path("render geometry/per mesh temporary").unwrap().as_block().unwrap().element(0).unwrap();
            let buffer_type = match mesh.field("index buffer type").and_then(|f| f.value()) {
                Some(TagFieldData::CharEnum { name: Some(n), .. }) => n,
                other => panic!("{relative}: index buffer type {other:?}"),
            };
            let raw = read_mesh_strip_indices(&pmt).unwrap();
            let parts = mesh.field("parts").unwrap().as_block().unwrap();
            let expected: usize = (0..parts.len())
                .map(|p| part_index_range(&raw, &parts.element(p).unwrap()).map_or(0, |span| strip_to_list_u32(span).len()))
                .sum();
            let decoded = crate::RenderModel::derive_render_meshes(&tag).unwrap();
            (buffer_type, mesh_is_triangle_strip(&mesh, &pmt), decoded[0].indices.len() / 3, expected)
        };
        let (buffer_type, strip, triangles, expected) = strips("objects/props/human/pioneer/farm/hay_bale/hay_bale.render_model");
        assert_eq!(buffer_type, "DEFAULT");
        assert!(strip, "the bale's flags name a strip");
        assert_eq!(triangles, expected, "the bale draws its strips' triangles");
        let (buffer_type, strip, triangles, expected) = strips("objects/props/human/pioneer/farm/hay_bale_stack/hay_bale_stack.render_model");
        assert_eq!(buffer_type, "triangle strip", "the control is a typed strip");
        assert!(strip);
        assert_eq!(triangles, expected);
    }

    #[test]
    fn a_tag_name_keeps_its_dots() {
        assert_eq!(tag_path_basename("shaders\\metal\\plate"), Some("plate"));
        // Shipped CE tags: the dot is part of the name, not an extension.
        assert_eq!(tag_path_basename("bitmaps\\probe. multipurpose"), Some("probe. multipurpose"));
        assert_eq!(tag_path_basename("sound\\stand_sword_melee.mov"), Some("stand_sword_melee.mov"));
        assert_eq!(tag_path_basename("plate"), Some("plate"));
        assert_eq!(tag_path_basename(""), None);
        assert_eq!(tag_path_basename("shaders\\"), None);
    }

    #[test]
    fn a_negative_index_start_is_the_halo_3_short_wrap() {
        assert_eq!(index_start(0), 0);
        assert_eq!(index_start(40_000), 40_000);
        assert_eq!(index_start(-32768), 32768);
        assert_eq!(index_start(-1), 65535);
    }
}

#[cfg(test)]
mod edge_index_tests {
    use super::{collision_ring, edge_at, read_edge_rows, stored_index, walk_surface_ring, CollisionEdge};
    use crate::tag_files::tag_fields::TagFieldData;
    use crate::TagFile;

    const BSP: &str = "regions[0]/permutations[0]/bsps[0]/bsp";

    /// A `collision_model` with one small-BSP edge row, written exactly the way
    /// `collision_import` writes it: `short_integer` fields carrying the bits of an
    /// unsigned word, so anything from 32,768 up arrives here with its sign bit set.
    fn one_edge_row() -> TagFile {
        let mut tag = TagFile::new("../definitions/halo3_mcc/collision_model.json")
            .expect("a collision_model");
        for path in ["regions", "permutations", "bsps"] {
            let full = match path {
                "regions" => path.to_owned(),
                "permutations" => format!("regions[0]/{path}"),
                _ => format!("regions[0]/permutations[0]/{path}"),
            };
            let mut root = tag.root_mut();
            let mut field = root.field_path_mut(&full).unwrap_or_else(|| panic!("{full}"));
            field.as_block_mut().expect("a block").add_element();
        }
        let mut root = tag.root_mut();
        let mut field = root
            .field_path_mut(&format!("{BSP}/edges"))
            .expect("the edges block");
        let mut edges = field.as_block_mut().expect("edges is a block");
        let row = edges.add_element();
        let mut e = edges.element_mut(row).expect("the row");
        for (name, value) in [
            ("start vertex", 40_000i32),
            ("end vertex", 33_000),
            ("forward edge", 50_000),
            ("reverse edge", -1),
            ("left surface", 32_768),
            ("right surface", 7),
        ] {
            e.field_mut(name)
                .unwrap_or_else(|| panic!("no {name} field"))
                .set(TagFieldData::ShortInteger(value as i16))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
        }
        tag
    }

    /// Winged-edge indices are unsigned words, and a reference past 32,767 is a
    /// real surface, not NONE.
    ///
    /// Read as the decoder's signed `short_integer`, `40,000` comes back as
    /// `-25,536`: the ring walk stops at its first `current < 0`, a surface past
    /// 32,767 never matches the one being walked, and a vertex past 32,767 reads as
    /// missing and exports at the origin. On a big level that silently loses
    /// collision; on the shipped corpus the collision edge rows run past 32,767 on
    /// exactly the structures whose collision was already suspect.
    #[test]
    fn a_small_bsp_edge_reference_above_the_signed_boundary_stays_an_index() {
        let tag = one_edge_row();
        let root = tag.root();
        let edges = root
            .field_path(&format!("{BSP}/edges"))
            .expect("the edges block")
            .as_block()
            .expect("edges is a block");

        let rows = read_edge_rows(&edges);

        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].start, 40_000, "start vertex read as a negative");
        assert_eq!(rows[0].end, 33_000, "end vertex read as a negative");
        assert_eq!(rows[0].forward, 50_000, "forward edge read as a negative");
        assert_eq!(rows[0].left, 32_768, "left surface read as a negative");
        assert_eq!(rows[0].right, 7, "an ordinary index has to survive too");
        assert_eq!(rows[0].reverse, -1, "NONE (0xFFFF) still means none");
    }

    /// The width decides what NONE is, whether the decoder extended the sign
    /// or not.
    #[test]
    fn none_is_all_bits_of_the_stored_width() {
        assert_eq!(stored_index(0xFFFF, 2), -1);
        assert_eq!(stored_index(-1i64 as u64, 2), -1);
        assert_eq!(stored_index(-25_536i64 as u64, 2), 40_000);
        assert_eq!(stored_index(0xFFFF, 4), 65_535);
        assert_eq!(stored_index(0xFFFF_FFFF, 4), -1);
    }

    /// Two triangles over the shared edge 0: the right one runs along it
    /// backward.
    #[test]
    fn a_ring_is_whole_or_none() {
        let edge = |start, end, forward, reverse, left, right| CollisionEdge { start, end, forward, reverse, left, right };
        let mut edges = vec![
            edge(0, 1, 1, 3, 0, 1),
            edge(1, 2, 2, -1, 0, -1),
            edge(2, 0, 0, -1, 0, -1),
            edge(0, 3, 4, -1, 1, -1),
            edge(3, 1, 0, -1, 1, -1),
        ];
        let ring = |edges: &[CollisionEdge], surface, first, limit| {
            collision_ring(surface, first, limit, |at| edge_at(edges, at))
        };
        assert_eq!(ring(&edges, 0, 0, 3), Some(vec![0, 1, 2]));
        assert_eq!(ring(&edges, 1, 0, 3), Some(vec![1, 0, 3]));
        assert_eq!(ring(&edges, 1, 0, 2), None, "not closed after two steps");
        assert_eq!(ring(&edges, 2, 0, 9), None, "no edge names surface 2");
        assert_eq!(ring(&edges, 0, -1, 9), None, "no first edge");
        // Edges 1 and 2 circle without coming back to edge 0.
        edges[2].forward = 1;
        assert_eq!(ring(&edges, 0, 0, 100), None);
        assert!(walk_surface_ring(0, 0, &edges).is_empty());
    }

    /// The other half of reading the width from the field: a `long_integer` index
    /// keeps all 32 bits, and its NONE is the long all-ones pattern. Masking
    /// everything to a word — the obvious "fix" for the case above — would truncate
    /// exactly the large BSPs that need the width.
    #[test]
    fn a_long_index_field_keeps_its_full_width_and_its_own_none() {
        let mut tag = TagFile::new("../definitions/halo3_mcc/collision_model.json")
            .expect("a collision_model");
        for full in [
            "regions".to_owned(),
            "regions[0]/permutations".to_owned(),
            "regions[0]/permutations[0]/bsps".to_owned(),
        ] {
            let mut root = tag.root_mut();
            let mut field = root
                .field_path_mut(&full)
                .unwrap_or_else(|| panic!("{full} is not a block"));
            field.as_block_mut().expect("a block").add_element();
        }
        let mut root = tag.root_mut();
        let mut field = root
            .field_path_mut(&format!("{BSP}/leaves"))
            .expect("the leaves block");
        let mut leaves = field.as_block_mut().expect("leaves is a block");
        let row = leaves.add_element();
        let mut leaf = leaves.element_mut(row).expect("the leaf");
        leaf.field_mut("first bsp2d reference")
            .expect("first bsp2d reference")
            .set(TagFieldData::LongInteger(70_000))
            .expect("a long index is settable");

        let root = tag.root();
        let leaves = root
            .field_path(&format!("{BSP}/leaves"))
            .expect("the leaves block")
            .as_block()
            .expect("leaves is a block");
        let leaf = leaves.element(0).expect("the leaf");

        assert_eq!(
            super::index_field(&leaf, "first bsp2d reference"),
            70_000,
            "a long index was truncated to a word",
        );
        // And NONE at this width.
        let mut root = tag.root_mut();
        let mut field = root
            .field_path_mut(&format!("{BSP}/leaves"))
            .expect("the leaves block");
        let mut leaves = field.as_block_mut().expect("leaves is a block");
        let mut leaf = leaves.element_mut(0).expect("the leaf");
        leaf.field_mut("first bsp2d reference")
            .expect("first bsp2d reference")
            .set(TagFieldData::LongInteger(-1))
            .expect("NONE is settable");

        let root = tag.root();
        let leaves = root
            .field_path(&format!("{BSP}/leaves"))
            .expect("the leaves block")
            .as_block()
            .expect("leaves is a block");
        assert_eq!(
            super::index_field(&leaves.element(0).expect("the leaf"), "first bsp2d reference"),
            -1,
            "NONE at long width did not read as none",
        );
    }
}
