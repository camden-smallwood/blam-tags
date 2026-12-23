//! Synthesize author-format `raw vertices` / `raw indices` blocks
//! from an xsync-hydrated render_geometry api resource.
//!
//! On Halo 4 X360 monolithic builds the per-mesh vertex / index
//! buffers live in `cache_N` and are reached via a `tgxc` pageable
//! resource — the inline `per mesh temporary[i]` blocks are empty.
//! On MCC PC builds the same buffers are written inline under
//! `per mesh temporary[i]/{raw vertices, raw indices}` and there is
//! no xsync state.
//!
//! This module bridges the two: when [`hydrate`] sees a geometry
//! struct whose api resource is xsync-backed, it decodes the GPU
//! buffers and populates the author-format blocks so downstream
//! code (`crate::jms`, etc.) walks the same shape regardless of
//! origin.

use crate::tag_files::read_plan::{ReadPlan, Reads, Want};
use crate::tag_files::tag_groups::{TagResource, TagStruct, TagStructMut};
use crate::tag_files::tag_fields::TagFieldData;
use crate::monolithic::{FixupAddress, XSyncState};
use crate::render_geometry::{
    decode_vertex_buffer, MeshVertexType, RenderGeometryResource, VertexIn,
};
use crate::TagFile;
use crate::TagOptions;
use crate::typed_enums::SchemaEnum;

/// Failure modes when populating author-format blocks from a GPU
/// resource. The hydration step never panics — every recoverable
/// shape mismatch surfaces here so callers can keep going or log.
#[derive(Debug)]
pub enum HydrateError {
    /// Resource header pointed at a buffer slice outside the cache
    /// block we received.
    OutOfRangeBuffer {
        which: &'static str,
        offset: usize,
        size: usize,
        available: usize,
    },
    /// Mesh referenced a vertex / index buffer index outside the
    /// resource's table.
    InvalidBufferIndex { kind: &'static str, index: i128, len: usize },
    /// The mesh names a vertex format `MeshVertexType` does not know.
    ///
    /// Was a panic, which is the wrong shape for a reader: this is reached
    /// from `MonolithicCache::read_tag`, so one unrecognised format in one
    /// mesh took down whatever was walking the cache. Every build spells its
    /// own enum, and a corpus this old will always have one more.
    ///
    /// Carries the buffer's stride, because that is the one measurement the
    /// layout of an undecoded format has to be worked out from, and going back
    /// for it means finding the tag again.
    UnknownVertexType { name: String, stride: u16 },
    /// A known format whose buffers do not add up — a count and stride that
    /// reach past the bytes the resource names.
    ///
    /// Also was a panic, for the same reason as [`Self::UnknownVertexType`]: a
    /// mesh whose buffers lie is a fact about that tag, and the caller is the
    /// one that knows whether a geometry it cannot read is worth failing over.
    VertexDecodeFailed {
        vertex_type: MeshVertexType,
        stride: u16,
        count: u32,
        available: usize,
        reason: String,
    },
}

impl std::fmt::Display for HydrateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutOfRangeBuffer { which, offset, size, available } => write!(
                f,
                "{which} buffer offset 0x{offset:x}+{size} exceeds {available}-byte cache slice",
            ),
            Self::InvalidBufferIndex { kind, index, len } => write!(
                f, "{kind} buffer index {index} out of range (len={len})",
            ),
            Self::UnknownVertexType { name, stride } => write!(
                f,
                "unsupported mesh vertex type {name:?} at {stride} bytes a vertex; \
                 register it in MeshVertexType and give it a decoder",
            ),
            Self::VertexDecodeFailed { vertex_type, stride, count, available, reason } => {
                write!(
                    f,
                    "{vertex_type:?} decode failed: {reason} (stride {stride}, count {count}, \
                     {available} bytes of buffer)",
                )
            }
        }
    }
}

impl std::error::Error for HydrateError {}

/// Geometry-struct paths to inspect, keyed by tag group. Mirrors the
/// table used by the vertex-type survey, but stored as
/// struct-paths (where `api resource` and `meshes` siblings live)
/// rather than mesh-block paths.
pub(crate) fn geometry_struct_paths(group_tag: u32) -> &'static [&'static str] {
    match &group_tag.to_be_bytes() {
        b"mode" | b"sbsp" | b"pmdf" | b"iimz" => &["render geometry"],
        b"impo" => &["geometry"],
        b"Lbsp" => &[
            "imported geometry",
            "shadow geometry",
            "Dynamic Light Shadow Geometry",
        ],
        b"rmla" => &["atlas geometry"],
        _ => &[],
    }
}

/// Walk every geometry-shaped struct in `tag` (set by the tag's
/// group) and, when its api resource carries a hydrated
/// [`crate::monolithic::XSyncState`], rebuild
/// `per mesh temporary[i]/{raw vertices, raw indices}` from the GPU
/// buffers in `cache_bytes`.
///
/// Returns the number of meshes hydrated across all matched
/// geometry structs.  Tags without a matching geometry struct, or
/// whose resources are MCC-native (no xsync state), return `Ok(0)`.
pub fn hydrate(tag: &mut TagFile, cache_bytes: &[u8]) -> Result<usize, HydrateError> {
    hydrate_with(tag, GeometryPayload::Block(cache_bytes))
}

/// The full cache reader already holds each hydrated resource's bytes. Its
/// primary region is the suffix after any optional bytes.
pub(crate) fn hydrate_from_resources(tag: &mut TagFile, block_size: u64) -> Result<usize, HydrateError> {
    hydrate_with(tag, GeometryPayload::Hydrated(block_size))
}

#[derive(Clone, Copy)]
enum GeometryPayload<'a> {
    Block(&'a [u8]),
    Hydrated(u64),
}

impl GeometryPayload<'_> {
    fn primary<'a>(&'a self, resource: TagResource<'a>, state: &XSyncState) -> Result<&'a [u8], HydrateError> {
        let offset = state.header.cache_location_offset as usize;
        let size = state.header.cache_location_size as usize;
        let (available, bytes) = match self {
            Self::Block(bytes) => (bytes.len(), slice_range(bytes, offset, size)),
            Self::Hydrated(block_size) => {
                let available = usize::try_from(*block_size).unwrap_or(usize::MAX);
                let primary = resource.exploded_payload().and_then(|bytes| {
                    let start = bytes.len().checked_sub(size)?;
                    bytes.get(start..)
                });
                (available, primary)
            }
        };
        bytes.filter(|_| offset.checked_add(size).is_some_and(|end| end <= available))
            .ok_or(HydrateError::OutOfRangeBuffer { which: "primary", offset, size, available })
    }
}

fn slice_range(bytes: &[u8], offset: usize, size: usize) -> Option<&[u8]> {
    bytes.get(offset..offset.checked_add(size)?)
}

fn hydrate_with(tag: &mut TagFile, payload: GeometryPayload<'_>) -> Result<usize, HydrateError> {
    let group_tag = tag.header.group_tag;
    let paths = geometry_struct_paths(group_tag);
    if paths.is_empty() {
        return Ok(0);
    }

    // Pass 1 — build a plan from an immutable walk.  Pass 2 mutates
    // the same tag, so they can't share borrows.
    let mut plans: Vec<GeometryPlan> = Vec::new();
    for path in paths {
        if let Some(plan) = build_plan(tag, path, &payload)? {
            plans.push(plan);
        }
    }
    if plans.is_empty() {
        return Ok(0);
    }

    let mut hydrated = 0;
    for plan in &plans {
        hydrated += apply_plan(tag, plan)?;
    }
    Ok(hydrated)
}

/// The field every geometry struct keeps its GPU buffers behind.
///
/// Named here rather than spelled out at each call site because the converter
/// has to recognise a left-behind resource by it, and a literal in two modules
/// is a literal that drifts.
pub const API_RESOURCE_FIELD: &str = "api resource";

/// Whether every geometry struct this tag's group declares already carries
/// author-format vertex data.
///
/// `None` when the group declares no geometry struct, so a caller can tell
/// "this tag has no geometry" apart from "this tag's geometry went missing".
///
/// The question matters to anything moving a 360 tag to PC. There the buffers
/// arrive in the pageable cache and the inline blocks are empty; [`hydrate`]
/// fills them in on read, which is the shape an MCC PC tag stores natively. A
/// tag that answers `Some(true)` therefore has its geometry in hand, and its
/// api resource is only a description of where the 360 kept its copy.
///
/// Deliberately all-or-nothing: `Lbsp` declares three geometry structs, and
/// forgiving one struct's missing resource because a *different* struct
/// hydrated is exactly the silent loss this exists to catch.
pub fn author_geometry_populated(tag: &TagFile) -> Option<bool> {
    let paths = geometry_struct_paths(tag.header.group_tag);
    if paths.is_empty() {
        return None;
    }
    let root = tag.root();
    let mut seen = false;
    let mut all = true;
    for path in paths {
        let Some(rg) = root.field_path(path).and_then(|f| f.as_struct()) else {
            continue;
        };
        seen = true;
        let populated = rg
            .field("per mesh temporary")
            .and_then(|f| f.as_block())
            .is_some_and(|pmt| {
                (0..pmt.len()).filter_map(|i| pmt.element(i)).any(|elem| {
                    elem.field("raw vertices")
                        .and_then(|f| f.as_block())
                        .is_some_and(|rv| !rv.is_empty())
                })
            });
        all &= populated;
    }
    if seen { Some(all) } else { None }
}

/// What says which buffers a mesh has and how to read them.
pub(super) struct MeshFields;

impl MeshFields {
    const VERTEX_BUFFERS: usize = 0;
    const INDEX_BUFFER: usize = 1;
    pub(super) const INDEX_KIND: usize = 2;
    pub(super) const VERTEX_TYPE: usize = 3;
}

impl Reads for MeshFields {
    const FIELDS: &'static [Want] = &[
        Want::new("vertex buffer indices"),
        Want::new("index buffer index"),
        Want::new("index buffer type"),
        Want::new("vertex type"),
    ];
}

/// Decoded geometry for one geometry struct.
struct GeometryPlan {
    path: &'static str,
    meshes: Vec<MeshPlanItem>,
}

/// Decoded geometry for one mesh.
struct MeshPlanItem {
    vertices: Vec<VertexIn>,
    indices: Vec<u32>,
    is_index32: bool,
    /// The mesh's `index buffer type`, carried so the author-format block can
    /// say how to read the indices it is about to be given.
    index_kind: Option<String>,
}

fn build_plan(
    tag: &TagFile,
    path: &'static str,
    payload: &GeometryPayload<'_>,
) -> Result<Option<GeometryPlan>, HydrateError> {
    let root = tag.root();
    let Some(rg) = root.field_path(path).and_then(|f| f.as_struct()) else {
        return Ok(None);
    };
    let Some(api_resource) = rg.field(API_RESOURCE_FIELD).and_then(|f| f.as_resource()) else {
        return Ok(None);
    };
    let Some(state) = api_resource.xsync_state() else {
        return Ok(None);
    };

    let fixed = state.apply_control_fixups();
    let root_addr = FixupAddress(state.header.root_address);
    let Some(resource) = RenderGeometryResource::parse(&fixed, root_addr) else {
        return Ok(None);
    };

    let primary = payload.primary(api_resource, state)?;

    let Some(meshes) = rg.field("meshes").and_then(|f| f.as_block()) else {
        return Ok(Some(GeometryPlan { path, meshes: Vec::new() }));
    };

    // Skinned vertex buffers store mesh-LOCAL node indices, and they are
    // written to `raw vertices` as they are, with `per mesh node map` left
    // in place. That is the MCC PC form, and every reader (the JMS, ASS and
    // preview paths) applies the node map itself. Remapping here as well
    // sent each influence through the map twice, onto the wrong bone.
    let fields = meshes.plan::<MeshFields>();
    let mut items = Vec::with_capacity(meshes.len());
    for mesh in meshes.iter() {
        items.push(decode_mesh(&mesh, &fields, &resource, primary)?);
    }

    Ok(Some(GeometryPlan { path, meshes: items }))
}

fn decode_mesh(
    mesh: &TagStruct<'_>,
    fields: &ReadPlan,
    resource: &RenderGeometryResource,
    primary: &[u8],
) -> Result<MeshPlanItem, HydrateError> {
    let option = |field| Some(mesh.planned(fields, field)?.enum_option()?.to_owned());
    let vbi0 = first_vertex_buffer(mesh, fields);
    let ibi = index_buffer(mesh, fields);

    // Mesh has no primary vertex buffer — empty mesh / instance
    // imposter / etc. Soft skip without checking vertex type.
    if vbi0 < 0 {
        return Ok(MeshPlanItem {
            vertices: Vec::new(),
            indices: Vec::new(),
            is_index32: false,
            index_kind: option(MeshFields::INDEX_KIND),
        });
    }


    let vb = resource
        .xenon_vertex_buffers
        .get(vbi0 as usize)
        .ok_or(HydrateError::InvalidBufferIndex {
            kind: "vertex",
            index: vbi0 as i128,
            len: resource.xenon_vertex_buffers.len(),
        })?;

    // Vertex type — a schema enum resolved to a decoder through the option
    // name. A name nothing knows is reported, not fatal: the caller decides
    // whether a mesh it cannot read is worth failing the whole tag over.
    // Resolved after the buffer is in hand so the report can name the stride.
    let vt_name = option(MeshFields::VERTEX_TYPE).unwrap_or_default();
    let vertex_type = MeshVertexType::from_schema_name(&vt_name).ok_or_else(|| {
        HydrateError::UnknownVertexType {
            name: vt_name.clone(),
            stride: vb.stride,
        }
    })?;
    let vbo = vb.data_address.offset() as usize;
    let vbsz = vb.data_size as usize;
    let vbytes = slice_range(primary, vbo, vbsz)
        .ok_or(HydrateError::OutOfRangeBuffer {
            which: "vertex",
            offset: vbo,
            size: vbsz,
            available: primary.len(),
        })?;
    let vertices = decode_vertices(vertex_type, vb, vbytes)?;

    let (indices, is_index32) = if ibi < 0 {
        (Vec::new(), false)
    } else {
        let ib = resource
            .xenon_index_buffers
            .get(ibi as usize)
            .ok_or(HydrateError::InvalidBufferIndex {
                kind: "index",
                index: ibi as i128,
                len: resource.xenon_index_buffers.len(),
            })?;
        let ibo = ib.data_address.offset() as usize;
        let ibsz = ib.data_size as usize;
        let ibytes = slice_range(primary, ibo, ibsz)
            .ok_or(HydrateError::OutOfRangeBuffer {
                which: "index",
                offset: ibo,
                size: ibsz,
                available: primary.len(),
            })?;
        let raw = decode_indices(ib, ibytes);
        // Pass indices through verbatim. The mesh's `index buffer
        // type` field tells the JMS exporter how to interpret them —
        // running strip→list here would double-convert when the
        // exporter also sees the strip flag.
        (raw, ib.is_index32)
    };

    Ok(MeshPlanItem {
        vertices,
        indices,
        is_index32,
        index_kind: option(MeshFields::INDEX_KIND),
    })
}

pub(super) fn decode_vertices(
    vertex_type: MeshVertexType,
    descriptor: &super::VertexBufferDescriptor,
    bytes: &[u8],
) -> Result<Vec<VertexIn>, HydrateError> {
    decode_vertex_buffer(vertex_type, descriptor.vertex_count, descriptor.stride, bytes)
        .map_err(|error| HydrateError::VertexDecodeFailed {
            vertex_type,
            stride: descriptor.stride,
            count: descriptor.vertex_count,
            available: bytes.len(),
            reason: error.to_string(),
        })
}

pub(super) fn decode_indices(descriptor: &super::IndexBufferDescriptor, bytes: &[u8]) -> Vec<u32> {
    if descriptor.is_index32 { decode_u32_be(bytes) } else { decode_u16_be(bytes) }
}

pub(super) fn index_buffer(mesh: &TagStruct<'_>, fields: &ReadPlan) -> i64 {
    mesh.planned(fields, MeshFields::INDEX_BUFFER)
        .and_then(|field| field.value()?.int_any())
        .unwrap_or(-1) as i64
}

/// The mesh's main vertex buffer; -1: none.
pub(super) fn first_vertex_buffer(mesh: &TagStruct<'_>, fields: &ReadPlan) -> i64 {
    let first = mesh
        .planned(fields, MeshFields::VERTEX_BUFFERS)
        .and_then(|field| field.as_array()?.element(0)?.read_int_any("vertex buffer index"));
    first.unwrap_or(-1) as i64
}

fn decode_u16_be(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<2>().0.iter()
        .map(|c| u16::from_be_bytes([c[0], c[1]]) as u32)
        .collect()
}

fn decode_u32_be(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>().0.iter()
        .map(|c| u32::from_be_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn apply_plan(tag: &mut TagFile, plan: &GeometryPlan) -> Result<usize, HydrateError> {
    let mut root = tag.root_mut();
    let Some(mut rg_field) = root.field_path_mut(plan.path) else {
        return Ok(0);
    };
    let Some(mut rg) = rg_field.as_struct_mut() else {
        return Ok(0);
    };
    let Some(mut pmt_field) = rg.field_mut("per mesh temporary") else {
        return Ok(0);
    };
    let Some(mut pmt) = pmt_field.as_block_mut() else {
        return Ok(0);
    };

    let mut hydrated = 0;
    for (i, item) in plan.meshes.iter().enumerate() {
        while pmt.len() <= i {
            pmt.add_element();
        }
        // The index is this block's own: it was just added, or `len` was grown to it.
        // data-invariant: the index came from `pmt` itself, a line above
        let mut pmt_elem = pmt.element_mut(i).unwrap();
        write_raw_vertices(&mut pmt_elem, &item.vertices);
        write_raw_indices(&mut pmt_elem, &item.indices, item.is_index32);
        write_index_kind(&mut pmt_elem, item.index_kind.as_deref());
        if !item.vertices.is_empty() {
            hydrated += 1;
        }
    }

    Ok(hydrated)
}

fn write_raw_vertices(pmt_elem: &mut TagStructMut<'_>, vertices: &[VertexIn]) {
    let Some(mut rv_field) = pmt_elem.field_mut("raw vertices") else { return; };
    let Some(mut rv) = rv_field.as_block_mut() else { return; };
    rv.clear();
    for v in vertices {
        let i = rv.add_element();
        // data-invariant: `i` is the index `rv.add_element()` just returned
        let mut elem = rv.element_mut(i).unwrap();
        write_vertex(&mut elem, v);
    }
}

fn write_raw_indices(pmt_elem: &mut TagStructMut<'_>, indices: &[u32], is_index32: bool) {
    let (block_name, field_name) = if is_index32 {
        ("raw indices32", "dword")
    } else {
        ("raw indices", "word")
    };
    let Some(mut ri_field) = pmt_elem.field_mut(block_name) else { return; };
    let Some(mut ri) = ri_field.as_block_mut() else { return; };
    ri.clear();
    for &idx in indices {
        let i = ri.add_element();
        // data-invariant: `i` is the index `ri.add_element()` just returned
        let mut elem = ri.element_mut(i).unwrap();
        let Some(mut f) = elem.field_mut(field_name) else { continue; };
        let value = if is_index32 {
            TagFieldData::LongInteger(idx as i32)
        } else {
            TagFieldData::ShortInteger(idx as i16)
        };
        let _ = f.set(value);
    }
}

/// Say how the indices just written are laid out.
///
/// The author-format block carries its own flag for this, separate from the
/// mesh's `index buffer type`, and a reader trusts the flag. A kit's own tags
/// set it every time -- lists on a structure BSP, strips on a render model --
/// and left at zero the indices read as strips whatever they are. A list read
/// as a strip is not a subtle fault: every triangle after the first joins the
/// wrong three vertices, and the mesh comes out as shredded as it sounds.
fn write_index_kind(pmt_elem: &mut TagStructMut<'_>, index_kind: Option<&str>) {
    let wanted = match index_kind {
        Some("triangle list") => "indices are triangle lists",
        Some("triangle strip") => "indices are triangle strips",
        Some("quad list") => "indices are quad lists",
        // `DEFAULT`, the line and fan types, or a mesh that declares nothing:
        // there is no flag that says any of those, and inventing one would be
        // worse than leaving the field as the tag had it.
        _ => return,
    };
    let Some(mut field) = pmt_elem.field_mut("flags") else { return };
    let Some(TagOptions::Flags(bits)) = field.as_ref().options() else { return };
    let Some(bit) = bits.iter().find(|bit| bit.name == wanted).map(|bit| bit.bit) else {
        return;
    };
    let replacement = match field.as_ref().value() {
        Some(TagFieldData::LongFlags { value, names }) => {
            TagFieldData::LongFlags { value: value | (1u32 << bit), names }
        }
        Some(TagFieldData::WordFlags { value, names }) => {
            TagFieldData::WordFlags { value: value | (1u16 << bit), names }
        }
        Some(TagFieldData::ByteFlags { value, names }) => {
            TagFieldData::ByteFlags { value: value | (1u8 << bit), names }
        }
        _ => return,
    };
    let _ = field.set(replacement);
}

fn write_vertex(elem: &mut TagStructMut<'_>, v: &VertexIn) {
    set_point3d(elem, "position", v.position);
    set_point3d(elem, "normal", v.normal);
    set_point3d(elem, "tangent", v.tangent);
    set_point3d(elem, "binormal", v.binormal);
    set_point2d(elem, "texcoord", v.texcoord);

    // node_indices array (4 × char/byte integer) and node_weights
    // array (4 × real). Use field_type to pick the right TagFieldData
    // variant; H3 declares the index as `char_integer` while H4
    // switched it to `byte_integer`.
    if let Some(mut idx_arr_field) = elem.field_mut("node indices")
        && let Some(mut idx_arr) = idx_arr_field.as_array_mut() {
            for k in 0..idx_arr.len() {
                let idx_value = v.nodes.get(k).copied().unwrap_or(0);
                let Some(mut row) = idx_arr.element_mut(k) else { continue; };
                set_int_first_field(&mut row, idx_value as i128);
            }
        }
    if let Some(mut wt_arr_field) = elem.field_mut("node weights")
        && let Some(mut wt_arr) = wt_arr_field.as_array_mut() {
            for k in 0..wt_arr.len() {
                let w = v.weights.get(k).copied().unwrap_or(0.0);
                let Some(mut row) = wt_arr.element_mut(k) else { continue; };
                set_real_first_field(&mut row, w);
            }
        }
}

fn set_point3d(elem: &mut TagStructMut<'_>, name: &str, v: [f32; 3]) {
    let Some(mut f) = elem.field_mut(name) else { return; };
    let _ = f.set(TagFieldData::RealPoint3d(crate::math::RealPoint3d {
        x: v[0], y: v[1], z: v[2],
    }));
}

fn set_point2d(elem: &mut TagStructMut<'_>, name: &str, v: [f32; 2]) {
    let Some(mut f) = elem.field_mut(name) else { return; };
    let _ = f.set(TagFieldData::RealPoint2d(crate::math::RealPoint2d {
        x: v[0], y: v[1],
    }));
}

/// Inner-element of a 1-field array struct (e.g. `node_indices_array`
/// → `node index`). The field name varies by schema version so we
/// just take the first field and pick a [`TagFieldData`] variant
/// matching its declared type.
fn set_int_first_field(elem: &mut TagStructMut<'_>, value: i128) {
    let field_type = match elem.as_ref().fields().next() {
        Some(f) => (f.name().to_string(), f.field_type()),
        None => return,
    };
    let (name, ft) = field_type;
    let Some(mut f) = elem.field_mut(&name) else { return; };
    let data = match ft {
        crate::TagFieldType::CharInteger => TagFieldData::CharInteger(value as i8),
        crate::TagFieldType::ByteInteger => TagFieldData::ByteInteger(value as u8),
        crate::TagFieldType::ShortInteger => TagFieldData::ShortInteger(value as i16),
        crate::TagFieldType::WordInteger => TagFieldData::WordInteger(value as u16),
        crate::TagFieldType::LongInteger => TagFieldData::LongInteger(value as i32),
        crate::TagFieldType::DwordInteger => TagFieldData::DwordInteger(value as u32),
        crate::TagFieldType::Int64Integer => TagFieldData::Int64Integer(value as i64),
        crate::TagFieldType::QwordInteger => TagFieldData::QwordInteger(value as u64),
        _ => return,
    };
    let _ = f.set(data);
}

fn set_real_first_field(elem: &mut TagStructMut<'_>, value: f32) {
    let name = match elem.as_ref().fields().next() {
        Some(f) => f.name().to_string(),
        None => return,
    };
    let Some(mut f) = elem.field_mut(&name) else { return; };
    let _ = f.set(TagFieldData::Real(value));
}
