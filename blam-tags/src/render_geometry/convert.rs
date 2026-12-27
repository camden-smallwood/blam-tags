//! How a tag's vertices become a [`RenderGeometry`].
//!
//! A [`MeshReader`] knows one form of tag. It says first how big each mesh is
//! ([`MeshPlan`]) and then writes one mesh at a time into a [`MeshWriter`];
//! [`build_render_geometry`] lays out the buffers from the plans and lets
//! several threads write into their own part of them. Meshes that name more
//! nodes than a shader takes are split there too, so no reader and no renderer
//! deals with it.
//!
//! - [`gen3_mesh_reader`]: Halo 3 to Halo 2 Anniversary.
//! - [`halo2_section_reader`]: Halo 2's sections, of models and levels.
//!
//! Both go over the tag's rows as columns (`RowReader`): what a row holds
//! and where is asked of the block once, never assumed, and never looked up by
//! name for a vertex.

use std::panic::resume_unwind;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use super::buffer::{GeometryBuffer, IndexFormat, IndexRange, VertexRange};
use super::render_geometry::{
    ExactValues, GeometryMesh, GeometryMeshFlags, GeometryMeshes, GeometryParams, GeometryPiece, MeshLighting,
    RenderGeometry, Transfer,
};
use super::vertex_layout::{LevelVertexLayout, TexcoordRounding, VertexIn, VertexStream, pack_stream, pack_vertex};
use crate::fast_hash::IntMap;
use crate::game::GameId;
use crate::geometry::{
    CompressionBounds, mesh_is_triangle_strip, mesh_vertex_type, read_compression_bounds_at_path,
};
use crate::math::{RealPlane3d, RealPoint2d, RealPoint3d};
use crate::render_model::{
    GeometryPartType, H2SectionSkin, MeshDraws, MeshFlags, MeshPartFlags, MeshParts, MeshVertexType, PrtVertexType,
    RenderGeometryFlags, RenderMeshPart, RenderMeshSubpart, RenderVertex, SortingPosition, h2_model_draws,
    mesh_rigid_node, node_index_byte, read_per_mesh_node_map, read_sorting_rows,
};
use crate::{
    Column, Flags, ReadPlan, Reads, SchemaEnum, TagBlock, TagBytes, TagDataAt, TagField, TagFieldData, TagLoadError,
    TagStruct, Want,
};

//================================================================================
// What a reader gives
//================================================================================

/// One source of meshes. `plan` is cheap and asked for all wanted meshes
/// first; `write` runs on several threads, each into its own part of one
/// buffer, and reads the mesh's rows itself.
pub trait MeshReader: Sync {
    fn mesh_count(&self) -> usize;
    /// `None`: nothing drawn. Exact counts: the bytes are laid out from them.
    fn plan(&self, mesh: usize) -> Option<MeshPlan>;
    fn write(&self, mesh: usize, out: &mut MeshWriter<'_>) -> Result<(), MeshFault>;
}

/// `Broken`: this mesh alone stays empty, with a note. `Unread`: its bytes
/// could not be read (changed, cancelled, unreadable); the whole conversion
/// ends with this error, nothing half new is kept.
#[derive(Clone, Debug, PartialEq)]
pub enum MeshFault {
    Broken(String),
    Unread(TagLoadError),
}

impl From<TagLoadError> for MeshFault {
    fn from(error: TagLoadError) -> Self {
        Self::Unread(error)
    }
}

/// A mesh before its vertices are read.
#[derive(Clone, Debug)]
pub struct MeshPlan {
    pub vertex_type: MeshVertexType,
    pub layout: LevelVertexLayout,
    pub texcoord: TexcoordRounding,
    pub lighting: MeshLighting,
    pub flags: GeometryMeshFlags,
    pub rigid_node: Option<i16>,
    pub vertices: u32,
    pub streams: Vec<VertexStream>,
    pub parts: Vec<RenderMeshPart>,
    pub subparts: Vec<RenderMeshSubpart>,
    pub subpart_lights: Vec<i32>,
    /// `parts[i]`'s nodes: palette place -> node of the model; empty: the
    /// stored numbers are the model's.
    pub node_maps: Vec<Arc<[u16]>>,
}

/// Where a [`MeshReader`] puts one mesh.
pub struct MeshWriter<'a> {
    plan: &'a MeshPlan,
    vertices: Written<'a>,
    exact: Option<ExactValues>,
    bounds: [[f32; 3]; 2],
    indices: Vec<u32>,
    draws: Option<MeshDraws>,
    keep_source: bool,
    halo2_part_lod: Vec<Option<f32>>,
}

enum Written<'a> {
    /// Straight into the mesh's place in the shared buffers.
    Packed(PackedPlace<'a>),
    /// Kept until the mesh's nodes are known: they become slots.
    Kept(Vec<VertexIn>),
}

struct PackedPlace<'a> {
    vertices: &'a mut [u8],
    streams: Vec<(VertexStream, &'a mut [u8])>,
}

/// The bounds of no vertex.
const NO_BOUNDS: [[f32; 3]; 2] = [[f32::MAX; 3], [f32::MIN; 3]];

impl<'a> MeshWriter<'a> {
    fn new(plan: &'a MeshPlan, place: Option<PackedPlace<'a>>) -> Self {
        let vertices = match place {
            Some(place) => Written::Packed(place),
            None => Written::Kept(vec![VertexIn::default(); plan.vertices as usize]),
        };
        let exact = exact_values(plan);
        Self { plan, vertices, exact, bounds: NO_BOUNDS, indices: Vec::new(), draws: None, keep_source: false, halo2_part_lod: Vec::new() }
    }

    /// Vertex `index` of the mesh. One past the plan's count is ignored.
    pub fn vertex(&mut self, index: u32, vertex: &VertexIn) {
        let at = index as usize;
        if index >= self.plan.vertices {
            return;
        }
        match &mut self.vertices {
            Written::Packed(place) => {
                if let Some(out) = element_mut(place.vertices, at, self.plan.layout.stride()) {
                    pack_vertex(self.plan.layout, &self.plan.texcoord, vertex, out);
                }
                for (stream, bytes) in &mut place.streams {
                    if let Some(out) = element_mut(bytes, at, stream.table().stride) {
                        pack_stream(*stream, vertex, out);
                    }
                }
            }
            Written::Kept(vertices) => vertices[at] = *vertex,
        }
        if let Some(exact) = &mut self.exact {
            keep_exact(&mut exact.texcoord, at, vertex.texcoord);
            keep_exact(&mut exact.lightmap_texcoord, at, vertex.lightmap_texcoord);
            keep_exact(&mut exact.normal, at, vertex.normal);
            keep_exact(&mut exact.tangent, at, vertex.tangent);
        }
        let [low, high] = &mut self.bounds;
        for axis in 0..3 {
            low[axis] = low[axis].min(vertex.position[axis]);
            high[axis] = high[axis].max(vertex.position[axis]);
        }
    }

    /// Triangle list of the whole mesh, in the tag's order.
    pub fn indices(&mut self, indices: Vec<u32>) {
        self.indices = indices;
    }

    /// Parts and subparts whose ranges are known only once the triangles are;
    /// they win over the plan's.
    fn draws(&mut self, draws: MeshDraws) {
        self.draws = Some(draws);
    }

    fn finish(self, params: &GeometryParams) -> WrittenMesh {
        let Self { plan, vertices, exact, bounds, mut indices, draws, keep_source, halo2_part_lod } = self;
        let mut draws = draws.unwrap_or_else(|| MeshDraws {
            parts: plan.parts.clone(),
            subparts: plan.subparts.clone(),
            subpart_lights: plan.subpart_lights.clone(),
        });
        keep_to_vertices(&mut indices, plan.vertices);
        draws.keep_to(indices.len());
        let mut pieces = match vertices {
            Written::Packed(_) => vec![Piece {
                vertex_count: plan.vertices,
                packed: None,
                indices: IndexRange::new(&indices),
                part_numbers: (0..draws.parts.len()).map(|part| part as u16).collect(),
                draws,
                nodes: Arc::from([]),
                exact: exact.map(Arc::new),
                source_indices: Arc::default(),
            }],
            Written::Kept(vertices) => SkinnedMesh { plan, params, vertices, indices, draws, keep_source }.pieces(),
        };
        if !halo2_part_lod.is_empty() {
            for piece in &mut pieces {
                // A bone-palette split retains the original part's scale.
                let mut scales: Vec<_> = piece.draws.parts.iter().zip(piece.part_numbers.iter())
                    .filter_map(|(part, &number)| {
                        let scale = (*halo2_part_lod.get(usize::from(number))?)?;
                        (part.index_count != 0).then_some((part.index_start, part.index_count, scale))
                    })
                    .collect();
                scales.sort_unstable_by_key(|&(start, count, _)| (start, count));
                piece.indices.halo2_part_lod = Some(scales.into());
            }
        }
        WrittenMesh { bounds, pieces, keep_source }
    }
}

/// The values packing rounds, by layout; `None` where it rounds none, or where
/// nobody samples the mesh (one with bones).
fn exact_values(plan: &MeshPlan) -> Option<ExactValues> {
    let count = plan.vertices as usize;
    match plan.layout {
        LevelVertexLayout::ReachWorld => Some(ExactValues {
            texcoord: vec![[0.0; 2]; count],
            lightmap_texcoord: match plan.streams.contains(&VertexStream::ReachLightmapUv) {
                true => vec![[0.0; 2]; count],
                false => Vec::new(),
            },
            normal: vec![[0.0; 3]; count],
            tangent: vec![[0.0; 3]; count],
        }),
        LevelVertexLayout::Halo4World => (plan.texcoord != TexcoordRounding::None)
            .then(|| ExactValues { texcoord: vec![[0.0; 2]; count], ..ExactValues::default() }),
        LevelVertexLayout::Plain
        | LevelVertexLayout::Halo1Structure
        | LevelVertexLayout::World
        | LevelVertexLayout::Skinned
        | LevelVertexLayout::ReachSkinned
        | LevelVertexLayout::Halo4Skinned => None,
    }
}

fn keep_exact<T>(values: &mut [T], at: usize, value: T) {
    if let Some(slot) = values.get_mut(at) {
        *slot = value;
    }
}

fn element_mut(bytes: &mut [u8], at: usize, stride: u32) -> Option<&mut [u8]> {
    let stride = stride as usize;
    bytes.get_mut(at * stride..(at + 1) * stride)
}

/// A triangle that names a vertex the mesh lacks becomes a point. It is not
/// left out: surface maps and light samples count triangles.
fn keep_to_vertices(indices: &mut [u32], vertices: u32) {
    for triangle in indices.chunks_mut(3) {
        if triangle.iter().any(|index| *index >= vertices) {
            triangle.fill(0);
        }
    }
}

//================================================================================
// The build
//================================================================================

struct WrittenMesh {
    bounds: [[f32; 3]; 2],
    pieces: Vec<Piece>,
    keep_source: bool,
}

/// One piece as a thread hands it over.
struct Piece {
    vertex_count: u32,
    /// `None`: the vertices are in the mesh's place already.
    packed: Option<PackedVertices>,
    /// In a buffer of its own; moves into a shared one.
    indices: IndexRange,
    draws: MeshDraws,
    part_numbers: Box<[u16]>,
    nodes: Arc<[u16]>,
    exact: Option<Arc<ExactValues>>,
    source_indices: Arc<[u32]>,
}

struct PackedVertices {
    vertices: Vec<u8>,
    streams: Vec<(VertexStream, Vec<u8>)>,
}

/// A buffer holds one kind of element, so that a range starts at a whole
/// element of it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PageKind {
    Vertices(LevelVertexLayout, u16),
    Stream(VertexStream),
    Indices(IndexFormat),
}

/// Shares buffers out, one run after the other.
#[derive(Default)]
struct Pages {
    sizes: Vec<usize>,
    /// The page of each kind that still has room.
    open: Vec<(PageKind, usize)>,
}

#[derive(Clone, Copy)]
struct Place {
    page: usize,
    start: usize,
    len: usize,
}

impl Pages {
    /// Only a single run may make a buffer bigger.
    const MOST: usize = 64 * 1024 * 1024;

    fn place(&mut self, kind: PageKind, len: usize) -> Place {
        // Placed geometry frequently replaces the mesh's lightmap UVs
        // with an instance's own row. Keep those sparse fallback streams
        // independently uploadable without fragmenting vertex/index pages.
        let most = match kind {
            PageKind::Stream(VertexStream::LightmapUv | VertexStream::ReachLightmapUv) => 256 * 1024,
            _ => Self::MOST,
        };
        self.place_with_limit(kind, len, most)
    }

    fn place_with_limit(&mut self, kind: PageKind, len: usize, most: usize) -> Place {
        let open = self.open.iter().position(|(of, _)| *of == kind);
        let page = match open.map(|at| self.open[at].1) {
            Some(page) if self.sizes[page] + len <= most => page,
            _ => {
                let page = self.sizes.len();
                self.sizes.push(0);
                match open {
                    Some(at) => self.open[at].1 = page,
                    None => self.open.push((kind, page)),
                }
                page
            }
        };
        let start = self.sizes[page];
        self.sizes[page] += len;
        Place { page, start, len }
    }
}

/// Where a mesh lies whose vertices are packed as they are read.
struct MeshPlace {
    vertices: Place,
    /// Without the constant ones.
    streams: Vec<(VertexStream, Place)>,
}

struct Job<'a> {
    mesh: usize,
    plan: &'a MeshPlan,
    place: Option<PackedPlace<'a>>,
}

/// Sizes, then vertices in parallel, then the split of meshes with too many
/// nodes. `threads` 1: none is started. The result does not depend on it.
pub fn build_render_geometry(
    reader: &dyn MeshReader,
    params: &GeometryParams,
    threads: usize,
    note: &(dyn Fn(String) + Sync),
) -> Result<RenderGeometry, TagLoadError> {
    let wanted = |mesh: usize| match &params.meshes {
        GeometryMeshes::All | GeometryMeshes::Grouped(_) => true,
        GeometryMeshes::Of(meshes) => u16::try_from(mesh).is_ok_and(|mesh| meshes.binary_search(&mesh).is_ok()),
    };
    let plans: Vec<Option<MeshPlan>> =
        (0..reader.mesh_count()).map(|mesh| if wanted(mesh) { reader.plan(mesh) } else { None }).collect();

    let groups = direct_vertex_groups(&plans, params);
    let mut pages = Pages::default();
    let places: Vec<Option<MeshPlace>> = plans
        .iter()
        .enumerate()
        .map(|(mesh, plan)| {
            let plan = plan.as_ref().filter(|plan| plan.vertices > 0 && !needs_slots(plan, params))?;
            let group = groups.get(mesh).copied().unwrap_or(0);
            let mut place = |kind, stride: u32| pages.place(kind, plan.vertices as usize * stride as usize);
            Some(MeshPlace {
                vertices: place(PageKind::Vertices(plan.layout, group), plan.layout.stride()),
                streams: varying(&plan.streams)
                    .map(|stream| (stream, place(PageKind::Stream(stream), stream.table().stride)))
                    .collect(),
            })
        })
        .collect();
    let mut bytes: Vec<Vec<u8>> = pages.sizes.iter().map(|size| vec![0; *size]).collect();
    let written = {
        let mut rest: Vec<&mut [u8]> = bytes.iter_mut().map(Vec::as_mut_slice).collect();
        let mut jobs = Vec::new();
        for (mesh, (plan, place)) in plans.iter().zip(&places).enumerate() {
            let Some(plan) = plan.as_ref().filter(|plan| plan.vertices > 0) else { continue };
            let place = place.as_ref().map(|place| PackedPlace {
                vertices: cut_off(&mut rest, place.vertices),
                streams: place.streams.iter().map(|(stream, place)| (*stream, cut_off(&mut rest, *place))).collect(),
            });
            jobs.push(Job { mesh, plan, place });
        }
        write_meshes(reader, params, jobs, threads)
    };
    if let Some(error) = written.iter().find_map(|(_, result)| match result {
        Err(MeshFault::Unread(error)) => Some(error),
        Err(MeshFault::Broken(_)) | Ok(_) => None,
    }) {
        return Err(error.clone());
    }

    let mut pieces: Vec<Option<WrittenMesh>> = plans.iter().map(|_| None).collect();
    for (mesh, result) in written {
        match result {
            Ok(written) => pieces[mesh] = Some(written),
            Err(MeshFault::Broken(why)) => note(format!("mesh {mesh}: {why}")),
            // Found above.
            Err(MeshFault::Unread(error)) => return Err(error),
        }
    }
    let direct: Vec<GeometryBuffer> = bytes.into_iter().map(GeometryBuffer::new).collect();
    Ok(assemble(plans, &places, &direct, pieces))
}

/// Avoid fragmenting a BSP that fits in one dense page. For a larger BSP,
/// cluster ownership chooses which base vertices share a page.
fn direct_vertex_groups<'a>(plans: &[Option<MeshPlan>], params: &'a GeometryParams) -> &'a [u16] {
    let GeometryMeshes::Grouped(groups) = &params.meshes else { return &[] };
    let mut remaining = Pages::MOST as u64;
    for plan in plans.iter().flatten().filter(|plan| !needs_slots(plan, params)) {
        let bytes = u64::from(plan.vertices) * u64::from(plan.layout.stride());
        let Some(left) = remaining.checked_sub(bytes) else { return groups };
        remaining = left;
    }
    &[]
}

/// Whether the vertices of a mesh hold places in its pieces' node lists.
fn needs_slots(plan: &MeshPlan, params: &GeometryParams) -> bool {
    plan.layout.is_skinned() && params.node_slots > 0
}

/// The streams with an element for each vertex.
fn varying(streams: &[VertexStream]) -> impl Iterator<Item = VertexStream> + '_ {
    streams.iter().copied().filter(|stream| !stream.is_constant())
}

/// The next `place.len` bytes of a page. Called in the order the places were
/// given out.
fn cut_off<'b>(rest: &mut [&'b mut [u8]], place: Place) -> &'b mut [u8] {
    let (cut, left) = std::mem::take(&mut rest[place.page]).split_at_mut(place.len);
    rest[place.page] = left;
    cut
}

/// What each job gave, by mesh.
///
/// The jobs are taken in mesh order and a job that was taken is finished, so
/// the first mesh that cannot be read is the same for any number of threads.
fn write_meshes(
    reader: &dyn MeshReader,
    params: &GeometryParams,
    jobs: Vec<Job<'_>>,
    threads: usize,
) -> Vec<(usize, Result<WrittenMesh, MeshFault>)> {
    let threads = threads.min(jobs.len());
    let queue = Mutex::new(jobs.into_iter());
    let stopped = AtomicBool::new(false);
    let work = || {
        let mut done = Vec::new();
        while !stopped.load(Ordering::Relaxed) {
            let job = queue.lock().unwrap_or_else(PoisonError::into_inner).next();
            let Some(Job { mesh, plan, place }) = job else { break };
            let mut out = MeshWriter::new(plan, place);
            let result = reader.write(mesh, &mut out).map(|()| out.finish(params));
            if matches!(result, Err(MeshFault::Unread(_))) {
                stopped.store(true, Ordering::Relaxed);
            }
            done.push((mesh, result));
        }
        done
    };
    if threads <= 1 {
        return work();
    }
    let mut done = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
        let mut done = Vec::new();
        for worker in workers {
            match worker.join() {
                Ok(part) => done.extend(part),
                Err(panic) => resume_unwind(panic),
            }
        }
        done
    });
    done.sort_unstable_by_key(|(mesh, _)| *mesh);
    done
}

fn assemble(
    plans: Vec<Option<MeshPlan>>,
    places: &[Option<MeshPlace>],
    direct: &[GeometryBuffer],
    mut written: Vec<Option<WrittenMesh>>,
) -> RenderGeometry {
    // What had no size before the threads were done: indices, and the
    // vertices of meshes with bones.
    let late = {
        let mut runs = Vec::new();
        for (plan, mesh) in plans.iter().zip(&mut written) {
            let (Some(plan), Some(mesh)) = (plan, mesh) else { continue };
            for piece in &mut mesh.pieces {
                if let Some(packed) = &mut piece.packed {
                    runs.push((PageKind::Vertices(plan.layout, 0), PageRun::Packed(std::mem::take(&mut packed.vertices))));
                    runs.extend(packed.streams.iter_mut().map(|(stream, bytes)| (PageKind::Stream(*stream), PageRun::Packed(std::mem::take(bytes)))));
                }
                runs.push((PageKind::Indices(piece.indices.format), PageRun::Indices(&piece.indices.buffer)));
            }
        }
        join(runs)
    };
    let mut late = late.into_iter();
    let mut next = || late.next().unwrap_or_else(|| VertexRange::from(Vec::new()));
    let mut constants: Vec<(VertexStream, VertexRange)> = Vec::new();

    let meshes = plans.into_iter().zip(places).zip(written).map(|((plan, place), written)| {
        let Some(plan) = plan else {
            return GeometryMesh {
                vertex_type: MeshVertexType::default(),
                lighting: MeshLighting::Probe,
                flags: GeometryMeshFlags::default(),
                rigid_node: None,
                bounds: NO_BOUNDS,
                pieces: Box::default(),
            };
        };
        let (bounds, pieces, keep_source) =
            written.map_or((NO_BOUNDS, Vec::new(), false), |mesh| (mesh.bounds, mesh.pieces, mesh.keep_source));
        let pieces = pieces.into_iter().map(|piece| {
            let (vertices, varying) = match (&piece.packed, place) {
                (Some(packed), _) => {
                    let vertices = next();
                    (vertices, packed.streams.iter().map(|(stream, _)| (*stream, next())).collect::<Vec<_>>())
                }
                (None, Some(place)) => (
                    range_in(direct, place.vertices),
                    place.streams.iter().map(|(stream, place)| (*stream, range_in(direct, *place))).collect(),
                ),
                (None, None) => (VertexRange::from(Vec::new()), Vec::new()),
            };
            let mut varying = varying.into_iter();
            let streams = plan
                .streams
                .iter()
                .filter_map(|stream| match stream.is_constant() {
                    true => Some((*stream, constant_stream(&mut constants, *stream))),
                    false => varying.next(),
                })
                .collect();
            GeometryPiece {
                layout: plan.layout,
                vertices,
                vertex_count: piece.vertex_count,
                indices: moved(&piece.indices, next()),
                parts: piece.draws.parts.into(),
                part_numbers: piece.part_numbers,
                subparts: piece.draws.subparts.into(),
                subpart_lights: piece.draws.subpart_lights.into(),
                nodes: piece.nodes,
                streams,
                source_vertices: keep_source.then_some(super::render_geometry::SourceVertices {
                    count: plan.vertices,
                    indices: piece.source_indices,
                }),
                exact: piece.exact,
                tree: Arc::default(),
            }
        });
        GeometryMesh {
            vertex_type: plan.vertex_type,
            lighting: plan.lighting,
            flags: plan.flags,
            rigid_node: plan.rigid_node,
            bounds,
            pieces: pieces.collect(),
        }
    });
    RenderGeometry { meshes: meshes.collect() }
}

enum PageRun<'a> {
    Packed(Vec<u8>),
    Indices(&'a GeometryBuffer),
}

impl PageRun<'_> {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Packed(bytes) => bytes,
            Self::Indices(buffer) => buffer.bytes(),
        }
    }
}

/// Keep a run that occupies its entire page in its original allocation.
/// Only pages with multiple nonempty runs need a joining buffer.
fn join(runs: Vec<(PageKind, PageRun<'_>)>) -> Vec<VertexRange> {
    let mut pages = Pages::default();
    let places: Vec<Place> = runs.iter().map(|(kind, run)| pages.place(*kind, run.bytes().len())).collect();
    let mut buffers: Vec<_> = pages.sizes.iter().map(|_| (None, Vec::new())).collect();
    for ((_, run), place) in runs.into_iter().zip(&places) {
        if place.len == 0 {
            continue;
        }
        let (whole, joined) = &mut buffers[place.page];
        let size = pages.sizes[place.page];
        if place.len == size {
            *whole = Some(match run {
                PageRun::Packed(bytes) => GeometryBuffer::new(bytes),
                PageRun::Indices(buffer) => buffer.clone(),
            });
        } else {
            if joined.is_empty() {
                joined.reserve_exact(size);
            }
            joined.extend_from_slice(run.bytes());
        }
    }
    let buffers: Vec<_> = buffers.into_iter().map(|(whole, bytes)| whole.unwrap_or_else(|| GeometryBuffer::new(bytes))).collect();
    places.into_iter().map(|place| range_in(&buffers, place)).collect()
}

fn range_in(buffers: &[GeometryBuffer], place: Place) -> VertexRange {
    VertexRange { buffer: buffers[place.page].clone(), offset: place.start as u32, len: place.len as u32 }
}

/// `indices` where their bytes lie now.
fn moved(indices: &IndexRange, to: VertexRange) -> IndexRange {
    let size = match indices.format {
        IndexFormat::U16 => 2,
        IndexFormat::U32 => 4,
    };
    IndexRange {
        buffer: to.buffer, format: indices.format, first: to.offset / size, count: indices.count,
        halo2_part_lod: indices.halo2_part_lod.clone(),
    }
}

/// The one element of a constant stream, shared by all meshes of the tag.
fn constant_stream(made: &mut Vec<(VertexStream, VertexRange)>, stream: VertexStream) -> VertexRange {
    if let Some((_, range)) = made.iter().find(|(of, _)| *of == stream) {
        return range.clone();
    }
    let mut bytes = vec![0; stream.table().stride as usize];
    pack_stream(stream, &VertexIn::default(), &mut bytes);
    let range = VertexRange::from(bytes);
    made.push((stream, range.clone()));
    range
}

//================================================================================
// Meshes with bones
//================================================================================

/// The nodes a vertex follows and by how much, `None` in an unused place.
type Influences = [Option<(u16, f32)>; 4];

struct SkinnedMesh<'a> {
    plan: &'a MeshPlan,
    params: &'a GeometryParams,
    vertices: Vec<VertexIn>,
    indices: Vec<u32>,
    draws: MeshDraws,
    keep_source: bool,
}

/// Triangles of part `part`: these positions of the mesh's indices.
#[derive(Clone, Copy)]
struct Run {
    part: usize,
    start: usize,
    end: usize,
}

/// What becomes one piece.
#[derive(Default)]
struct Group {
    slots: Slots,
    runs: Vec<Run>,
}

/// The nodes of one piece in the order its vertices name them.
#[derive(Clone, Default)]
struct Slots {
    nodes: Vec<u16>,
    /// It has vertices without weights.
    weightless: bool,
}

impl Slots {
    fn add(&mut self, influences: &Influences) {
        self.weightless |= influences.iter().all(Option::is_none);
        for (node, _) in influences.iter().flatten() {
            self.add_node(*node);
        }
    }

    fn add_node(&mut self, node: u16) {
        if !self.nodes.contains(&node) {
            self.nodes.push(node);
        }
    }

    fn joined(&self, other: &Slots) -> Slots {
        let mut joined = self.clone();
        joined.weightless |= other.weightless;
        for node in &other.nodes {
            joined.add_node(*node);
        }
        joined
    }

    fn has_own_slot(&self, params: &GeometryParams) -> bool {
        self.weightless && params.unweighted_slot
    }

    fn fit(&self, params: &GeometryParams) -> bool {
        self.nodes.len() + usize::from(self.has_own_slot(params)) <= usize::from(params.node_slots)
    }

    /// The vertex's nodes as places in this list.
    fn place(&self, influences: &Influences, params: &GeometryParams) -> ([u8; 4], [f32; 4]) {
        if influences.iter().all(Option::is_none) {
            return match params.unweighted_slot {
                true => ([self.nodes.len() as u8; 4], [1.0, 0.0, 0.0, 0.0]),
                false => ([0; 4], [0.0; 4]),
            };
        }
        let mut nodes = [0; 4];
        let mut weights = [0.0; 4];
        for (at, influence) in influences.iter().enumerate() {
            let Some((node, weight)) = influence else { continue };
            if let Some(slot) = self.nodes.iter().position(|of| of == node) {
                nodes[at] = slot as u8;
                weights[at] = *weight;
            }
        }
        (nodes, weights)
    }

    fn into_nodes(mut self, params: &GeometryParams) -> Arc<[u16]> {
        if self.has_own_slot(params) {
            self.nodes.push(u16::MAX);
        }
        self.nodes.into()
    }
}

impl SkinnedMesh<'_> {
    /// One piece if the nodes fit, with the tag's vertices as they are; else
    /// one for each group of parts, in part order.
    fn pieces(self) -> Vec<Piece> {
        let maps = self.distinct_maps();
        if maps.iter().all(|map| *map == 0) {
            let mut slots = Slots::default();
            for vertex in &self.vertices {
                slots.add(&self.influences(0, vertex));
            }
            if slots.fit(self.params) {
                return vec![self.whole(slots)];
            }
        }
        self.groups().into_iter().map(|group| self.piece(group, &maps)).collect()
    }

    /// Of each part, the first part that has the same node map.
    fn distinct_maps(&self) -> Vec<usize> {
        let map = |part: usize| self.plan.node_maps.get(part).map_or(&[][..], |map| &map[..]);
        let mut found: Vec<usize> = Vec::new();
        (0..self.draws.parts.len())
            .map(|part| match found.iter().find(|of| map(**of) == map(part)) {
                Some(of) => *of,
                None => {
                    found.push(part);
                    part
                }
            })
            .collect()
    }

    fn influences(&self, part: usize, vertex: &VertexIn) -> Influences {
        if let Some(node) = self.plan.rigid_node {
            return [Some((node.max(0) as u16, 1.0)), None, None, None];
        }
        let map = self.plan.node_maps.get(part).filter(|map| !map.is_empty());
        std::array::from_fn(|at| {
            let (stored, weight) = (vertex.nodes[at], vertex.weights[at]);
            if weight.is_nan() || weight <= 0.0 {
                return None;
            }
            let node = match map {
                Some(map) => *map.get(usize::from(stored))?,
                None => u16::from(stored),
            };
            Some((node, weight))
        })
    }

    /// The influences of the vertex at position `at` of the indices.
    fn influences_at(&self, part: usize, at: usize) -> Influences {
        self.influences(part, &self.vertices[self.indices[at] as usize])
    }

    /// Parts one after the other into a piece for as long as its nodes fit. A
    /// part that alone names too many is cut between two triangles. (One
    /// triangle has at most twelve nodes, and no game's shader takes fewer.)
    fn groups(&self) -> Vec<Group> {
        let mut groups = Vec::new();
        let mut open = Group::default();
        for (number, part) in self.draws.parts.iter().enumerate() {
            let start = part.index_start as usize;
            let end = start + part.index_count as usize / 3 * 3;
            if start == end {
                continue;
            }
            let mut slots = Slots::default();
            for at in start..end {
                slots.add(&self.influences_at(number, at));
            }
            let joined = open.slots.joined(&slots);
            if joined.fit(self.params) {
                open.slots = joined;
                open.runs.push(Run { part: number, start, end });
                continue;
            }
            if !open.runs.is_empty() {
                groups.push(std::mem::take(&mut open));
            }
            if slots.fit(self.params) {
                open = Group { slots, runs: vec![Run { part: number, start, end }] };
                continue;
            }
            let mut from = start;
            for triangle in (start..end).step_by(3) {
                let mut slots = Slots::default();
                for at in triangle..triangle + 3 {
                    slots.add(&self.influences_at(number, at));
                }
                let joined = open.slots.joined(&slots);
                if joined.fit(self.params) || triangle == from {
                    open.slots = joined;
                    continue;
                }
                open.runs.push(Run { part: number, start: from, end: triangle });
                groups.push(std::mem::take(&mut open));
                open.slots = slots;
                from = triangle;
            }
            open.runs.push(Run { part: number, start: from, end });
        }
        if !open.runs.is_empty() {
            groups.push(open);
        }
        groups
    }

    fn whole(self, slots: Slots) -> Piece {
        let packed = self.packed(&slots, self.vertices.iter().map(|vertex| (0, vertex)));
        Piece {
            vertex_count: self.vertices.len() as u32,
            packed: Some(packed),
            indices: IndexRange::new(&self.indices),
            part_numbers: (0..self.draws.parts.len()).map(|part| part as u16).collect(),
            nodes: slots.into_nodes(self.params),
            draws: self.draws,
            exact: None,
            source_indices: Arc::default(),
        }
    }

    /// The group's triangles with copies of the vertices they name. A vertex
    /// that parts with different node maps share becomes one for each map.
    fn piece(&self, group: Group, maps: &[usize]) -> Piece {
        let mut copies: IntMap<(u32, usize), u32> = IntMap::default();
        let mut order: Vec<(usize, &VertexIn)> = Vec::new();
        let mut indices = Vec::new();
        let mut draws = MeshDraws::default();
        let mut part_numbers = Vec::new();
        let mut source_indices = Vec::new();
        for run in &group.runs {
            let index_start = indices.len() as u32;
            for index in &self.indices[run.start..run.end] {
                let copy = *copies.entry((*index, maps[run.part])).or_insert_with(|| {
                    order.push((run.part, &self.vertices[*index as usize]));
                    if self.keep_source {
                        source_indices.push(*index);
                    }
                    order.len() as u32 - 1
                });
                indices.push(copy);
            }
            let part_index = draws.parts.len() as u32;
            draws.parts.push(RenderMeshPart {
                index_start,
                index_count: (run.end - run.start) as u32,
                ..self.draws.parts[run.part]
            });
            part_numbers.push(run.part as u16);
            for (number, subpart) in self.draws.subparts.iter().enumerate() {
                if subpart.part_index as usize != run.part {
                    continue;
                }
                let start = (subpart.index_start as usize).max(run.start);
                let end = (subpart.index_start as usize + subpart.index_count as usize).min(run.end);
                if start < end {
                    draws.subparts.push(RenderMeshSubpart {
                        part_index,
                        index_start: index_start + (start - run.start) as u32,
                        index_count: (end - start) as u32,
                    });
                    draws.subpart_lights.extend(self.draws.subpart_lights.get(number));
                }
            }
        }
        Piece {
            vertex_count: order.len() as u32,
            packed: Some(self.packed(&group.slots, order.iter().copied())),
            indices: IndexRange::new(&indices),
            draws,
            part_numbers: part_numbers.into(),
            nodes: group.slots.into_nodes(self.params),
            exact: None,
            source_indices: source_indices.into(),
        }
    }

    /// `vertices`: with the part whose node map they go by.
    fn packed<'v>(
        &self,
        slots: &Slots,
        vertices: impl ExactSizeIterator<Item = (usize, &'v VertexIn)>,
    ) -> PackedVertices {
        let layout = self.plan.layout;
        let mut packed = PackedVertices {
            vertices: vec![0; vertices.len() * layout.stride() as usize],
            streams: varying(&self.plan.streams)
                .map(|stream| (stream, vec![0; vertices.len() * stream.table().stride as usize]))
                .collect(),
        };
        for (at, (part, vertex)) in vertices.enumerate() {
            let (nodes, weights) = slots.place(&self.influences(part, vertex), self.params);
            let vertex = VertexIn { nodes, weights, ..*vertex };
            if let Some(out) = element_mut(&mut packed.vertices, at, layout.stride()) {
                pack_vertex(layout, &self.plan.texcoord, &vertex, out);
            }
            for (stream, bytes) in &mut packed.streams {
                if let Some(out) = element_mut(bytes, at, stream.table().stride) {
                    pack_stream(*stream, &vertex, out);
                }
            }
        }
        packed
    }
}

/// For meshes that come as `RenderVertex` (Campaign Evolved, plain look):
/// [`LevelVertexLayout::Skinned`] bytes.
pub fn skinned_bytes(vertices: &[RenderVertex]) -> Vec<u8> {
    let layout = LevelVertexLayout::Skinned;
    let stride = layout.stride() as usize;
    let mut bytes = vec![0; vertices.len() * stride];
    for (vertex, out) in vertices.iter().zip(bytes.chunks_exact_mut(stride)) {
        let vertex = VertexIn {
            position: vertex.position.to_array(),
            normal: vertex.normal.to_array(),
            texcoord: vertex.texcoord.to_array(),
            tangent: vertex.tangent.to_array(),
            binormal: vertex.binormal.to_array(),
            nodes: vertex.node_indices,
            weights: vertex.node_weights,
            ..VertexIn::default()
        };
        pack_vertex(layout, &TexcoordRounding::None, &vertex, out);
    }
    bytes
}

//================================================================================
// What a game's load does to a vertex
//================================================================================

/// What a game's load does to every raw vertex before it makes the buffers:
/// Halo 3 0x1406B6ED0 (called by the struct step 0x1406B4C90), ODST
/// 0x1407429A0, Reach 0x14080E690, Halo 4 0x14096D890, H2A 0x14096BF10. Only
/// in the conversion for drawing: tags, the editor, exports and
/// [`RenderMesh`](crate::render_model::RenderMesh) keep the stored values.
///
/// The readers call it on the stored row, before bounds are applied and before
/// [`MeshWriter::vertex`]. Not when the geometry's flag `processed` or `manual
/// resource creation` is set. The fields are the defaults of the three
/// vectors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VertexRepair {
    pub normal: [f32; 3],
    pub binormal: [f32; 3],
    pub tangent: [f32; 3],
}

impl VertexRepair {
    /// A vector shorter than this has no direction.
    const SHORTEST: f32 = 0.0001;
    /// A length off 1 by no more is left alone.
    const UNIT_SLACK: f32 = 0.0002;
    const MOST_TEXCOORD: f32 = 65_536.0;
    /// Exactly 999,999.875.
    const MOST_POSITION: f32 = f32::from_bits(0x4974_23fe);

    /// `None`: the game takes the vertices as stored. Halo 2 has no such step
    /// (its raw vertex block at 0xF2758C has no function).
    pub const fn of(game: GameId) -> Option<Self> {
        match game {
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => {
                Some(Self { normal: [0.0, 0.0, 1.0], binormal: [0.0, 1.0, 0.0], tangent: [-1.0, 0.0, 0.0] })
            }
            GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        }
    }

    /// Normal, binormal, tangent, each by itself: its squared length not
    /// finite, or its length below 0.0001: the default. Else, length off 1 by
    /// more than 0.0002: normalized. Else untouched. They are not made
    /// perpendicular.
    ///
    /// Weights: not finite is 0, each cut to 0..1, **not** scaled to sum to 1.
    /// Texcoord and lightmap texcoord: not finite is (0, 0), cut to
    /// ±65,536. Position: not finite is the origin, cut to ±999,999.875.
    pub fn apply(&self, vertex: &mut VertexIn) {
        vertex.normal = Self::direction(vertex.normal, self.normal);
        vertex.binormal = Self::direction(vertex.binormal, self.binormal);
        vertex.tangent = Self::direction(vertex.tangent, self.tangent);
        vertex.weights = vertex.weights.map(|weight| if weight.is_finite() { weight.clamp(0.0, 1.0) } else { 0.0 });
        vertex.position = Self::within(vertex.position, Self::MOST_POSITION);
        vertex.texcoord = Self::within(vertex.texcoord, Self::MOST_TEXCOORD);
        vertex.lightmap_texcoord = Self::within(vertex.lightmap_texcoord, Self::MOST_TEXCOORD);
    }

    fn direction(vector: [f32; 3], default: [f32; 3]) -> [f32; 3] {
        let [x, y, z] = vector;
        let squared = x * x + y * y + z * z;
        let length = squared.sqrt();
        if !squared.is_finite() || length < Self::SHORTEST {
            default
        } else if (length - 1.0).abs() > Self::UNIT_SLACK {
            vector.map(|component| component / length)
        } else {
            vector
        }
    }

    fn within<const N: usize>(values: [f32; N], most: f32) -> [f32; N] {
        if values.iter().all(|value| value.is_finite()) {
            values.map(|value| value.clamp(-most, most))
        } else {
            [0.0; N]
        }
    }
}

//================================================================================
// Rows of a block
//================================================================================

/// How to get rows that a skim passed over: `&|at| tags.read_data(at)`. Never
/// asked for a tag that was read whole.
pub type ReadPayload<'a> = dyn Fn(&TagDataAt) -> Result<TagBytes, TagLoadError> + Sync + 'a;

/// The rows of one block: its own, or bytes read now because a skim passed
/// them over ([`TagBlock::is_read`]).
pub(crate) struct Rows<'a> {
    block: TagBlock<'a>,
    later: Option<TagBytes>,
}

impl<'a> Rows<'a> {
    /// The rows of a tag that was read whole.
    pub(crate) fn of(block: TagBlock<'a>) -> Self {
        Self { block, later: None }
    }

    fn fetch(block: TagBlock<'a>, payload: &ReadPayload<'_>) -> Result<Self, MeshFault> {
        if block.is_read() || block.is_empty() {
            return Ok(Self::of(block));
        }
        let at = block.data_at().ok_or_else(|| MeshFault::Broken("rows without a place in their file".to_owned()))?;
        Ok(Self { block, later: Some(payload(&at)?) })
    }

    pub(crate) fn len(&self) -> usize {
        self.block.len()
    }

    fn column(&self, plan: &ReadPlan, field: usize) -> Option<Column<'_>> {
        match &self.later {
            Some(bytes) => self.block.column_over(plan, field, bytes),
            None => self.block.column(plan, field),
        }
    }

    /// `R`'s first field of every row, as an integer.
    pub(crate) fn integers<R: RowFields, T>(&self, of: impl Fn(i64) -> T) -> Result<Vec<T>, MeshFault> {
        let reader = RowReader::new::<R>(self);
        reader.check()?;
        Ok(match reader.columns.first() {
            Some(Some(column)) => (0..self.len()).map(|row| of(column.int(row))).collect(),
            _ => reader.rows().map(|row| of(row.int(0, 0))).collect(),
        })
    }
}

/// What a reader wants from a row. A reader with inline arrays starts with a
/// field of real numbers.
pub(crate) trait RowFields: Reads {
    /// Its inline arrays: field, and the bytes of all elements together. An
    /// array of another size is read element by element.
    const ARRAYS: &'static [(usize, usize)] = &[];
}

/// The rows of one block, field by field: as columns where the rows are one
/// uniform run, else through each row's element. A block that a skim passed
/// over is always such a run.
pub(crate) struct RowReader<'r> {
    rows: &'r Rows<'r>,
    plan: Arc<ReadPlan>,
    fields: &'static [Want],
    /// By field.
    columns: Vec<Option<Column<'r>>>,
    /// A column converts single numbers itself, but gives the elements of an
    /// array as they lie in the file.
    big_endian: bool,
}

impl<'r> RowReader<'r> {
    pub(crate) fn new<R: RowFields>(rows: &'r Rows<'r>) -> Self {
        Self::with_first::<R>(rows, R::FIELDS.len())
    }

    /// Columns only for the first `count` fields: a reader that does not ask
    /// for the others need not find them.
    fn with_first<R: RowFields>(rows: &'r Rows<'r>, count: usize) -> Self {
        let plan = rows.block.plan::<R>();
        let fields = &R::FIELDS[..count.min(R::FIELDS.len())];
        let mut columns: Vec<Option<Column<'r>>> =
            (0..fields.len()).map(|field| rows.column(&plan, field)).collect();
        for (field, size) in R::ARRAYS {
            if let Some(slot) = columns.get_mut(*field)
                && slot.is_some_and(|column| column.bytes(0).len() != *size)
            {
                *slot = None;
            }
        }
        let big_endian = !R::ARRAYS.is_empty()
            && columns.first().is_some_and(|column| column.is_some_and(|column| is_big_endian(&column)));
        Self { rows, plan, fields, columns, big_endian }
    }

    /// `Broken` for rows that were read later and hold a field no column was
    /// found for: they have no elements to ask instead.
    pub(crate) fn check(&self) -> Result<(), MeshFault> {
        if self.rows.later.is_none() {
            return Ok(());
        }
        let missing = self.columns.iter().enumerate().find(|(field, column)| column.is_none() && self.plan.has(*field));
        match missing {
            Some((field, _)) => Err(MeshFault::Broken(format!("no column for `{}`", self.fields[field].name))),
            None => Ok(()),
        }
    }

    pub(crate) fn row(&self, row: usize) -> Row<'_, 'r> {
        Row::Columns { reader: self, row }
    }

    pub(crate) fn rows(&self) -> impl Iterator<Item = Row<'_, 'r>> {
        (0..self.rows.len()).map(|row| self.row(row))
    }
}

/// Whether a column of real numbers lies in its file big end first. The first
/// number that reads differently both ways decides; without one it is all the
/// same.
fn is_big_endian(reals: &Column<'_>) -> bool {
    (0..reals.len())
        .find_map(|row| {
            let stored: [u8; 4] = *reals.bytes(row).first_chunk()?;
            let bits = reals.reals::<3>(row)[0].to_bits();
            (stored[0] != stored[3] || stored[1] != stored[2]).then(|| bits == u32::from_be_bytes(stored))
        })
        .unwrap_or(false)
}

/// One row; its fields go by their number in the reader. A field that the
/// layout lacks reads as zeros.
#[derive(Clone, Copy)]
pub(crate) enum Row<'v, 'a> {
    Columns { reader: &'v RowReader<'a>, row: usize },
    /// An element that is at hand by itself.
    Element { element: TagStruct<'a>, plan: &'v ReadPlan },
}

impl<'a> Row<'_, 'a> {
    fn column(self, field: usize) -> Option<(Column<'a>, usize)> {
        match self {
            Row::Columns { reader, row } => Some(((*reader.columns.get(field)?)?, row)),
            Row::Element { .. } => None,
        }
    }

    fn field(self, field: usize) -> Option<TagField<'a>> {
        match self {
            Row::Columns { reader, .. } if reader.rows.later.is_some() || !reader.plan.has(field) => None,
            Row::Columns { reader, row } => reader.rows.block.element(row)?.planned(&reader.plan, field),
            Row::Element { element, plan } => element.planned(plan, field),
        }
    }

    fn value(self, field: usize) -> Option<TagFieldData> {
        self.field(field)?.value()
    }

    /// A real, point, vector, plane or color.
    pub(crate) fn reals<const N: usize>(self, field: usize) -> [f32; N] {
        if let Some((column, row)) = self.column(field) {
            return column.reals(row);
        }
        let stored = match self.value(field) {
            Some(TagFieldData::Real(value)) => [value, 0.0, 0.0, 0.0],
            Some(TagFieldData::RealPoint2d(point)) => [point.x, point.y, 0.0, 0.0],
            Some(TagFieldData::RealVector2d(vector)) => [vector.i, vector.j, 0.0, 0.0],
            Some(TagFieldData::RealPoint3d(point)) => [point.x, point.y, point.z, 0.0],
            Some(TagFieldData::RealVector3d(vector)) => [vector.i, vector.j, vector.k, 0.0],
            Some(TagFieldData::RealRgbColor(color)) => [color.red, color.green, color.blue, 0.0],
            Some(TagFieldData::RealPlane3d(plane)) => [plane.i, plane.j, plane.k, plane.d],
            _ => [0.0; 4],
        };
        std::array::from_fn(|at| stored.get(at).copied().unwrap_or(0.0))
    }

    /// `missing`: for a field the layout lacks.
    pub(crate) fn int(self, field: usize, missing: i64) -> i64 {
        match self.column(field) {
            Some((column, row)) => column.int(row),
            None => self.value(field).and_then(|value| value.int_any()).map_or(missing, |value| value as i64),
        }
    }

    /// A count or a start. Halo 3, ODST and Halo 2 declare them signed shorts
    /// and count up to 65,535 in them; Reach and Halo 4 have long ones, where
    /// a negative one is none.
    pub(crate) fn count(self, field: usize) -> usize {
        let (value, short) = match self.column(field) {
            Some((column, row)) => (column.int(row), column.bytes(row).len() == 2),
            None => match self.value(field) {
                Some(TagFieldData::ShortInteger(value)) => (i64::from(value), true),
                Some(value) => (value.int_any().unwrap_or(0) as i64, false),
                None => (0, false),
            },
        };
        if short { usize::from(value as u16) } else { value.max(0) as usize }
    }

    /// Flags by the names of `T`, which the reader's [`Want::options`] lists in
    /// `T`'s order.
    pub(crate) fn flags<T: SchemaEnum>(self, field: usize) -> Flags<T, u32> {
        match self.column(field) {
            Some((column, row)) => {
                let bits = column.bits(row);
                let set: Vec<T> = (0..u32::BITS).filter(|bit| bits >> bit & 1 != 0).filter_map(T::from_index).collect();
                Flags::from_slice(&set)
            }
            None => Flags::resolve(self.field(field).iter().flat_map(|field| field.flag_names()).map(|(_, name)| name)),
        }
    }

    /// Up to four elements of an inline array of 32-bit numbers, as their
    /// bits; zeros after its end.
    pub(crate) fn words(self, field: usize) -> [u32; 4] {
        let (Some((column, row)), Row::Columns { reader, .. }) = (self.column(field), self) else {
            return self.array(field, |value| match *value {
                TagFieldData::Real(value) => value.to_bits(),
                TagFieldData::LongInteger(value) => value as u32,
                TagFieldData::DwordInteger(value) => value,
                _ => 0,
            });
        };
        let mut words = [0; 4];
        for (word, stored) in words.iter_mut().zip(column.bytes(row).as_chunks::<4>().0) {
            *word = if reader.big_endian { u32::from_be_bytes(*stored) } else { u32::from_le_bytes(*stored) };
        }
        words
    }

    /// An inline array of four node bytes.
    pub(crate) fn node_bytes(self, field: usize) -> [u8; 4] {
        match self.column(field) {
            Some((column, row)) => column.bytes(row).first_chunk().copied().unwrap_or_default(),
            None => self.array(field, |value| node_index_byte(value).unwrap_or(0)),
        }
    }

    fn array<T: Copy + Default>(self, field: usize, of: impl Fn(&TagFieldData) -> T) -> [T; 4] {
        let mut out = [T::default(); 4];
        if let Some(array) = self.field(field).and_then(|field| field.as_array()) {
            for (slot, element) in out.iter_mut().zip(array.iter()) {
                if let Some(value) = element.fields().next().and_then(|field| field.value()) {
                    *slot = of(&value);
                }
            }
        }
        out
    }
}

/// The one field of an index or node map row.
macro_rules! one_field {
    ($($reader:ident $name:literal)*) => {$(
        pub(crate) struct $reader;
        impl Reads for $reader {
            const FIELDS: &'static [Want] = &[Want::new($name)];
        }
        impl RowFields for $reader {}
    )*};
}
one_field! {
    WordField "word"
    DwordField "dword"
    StripIndexField "index"
    NodeIndexField "node index"
}

fn block_of<'a>(element: &TagStruct<'a>, name: &str) -> Option<TagBlock<'a>> {
    element.field(name)?.as_block()
}

//================================================================================
// Halo 3 to Halo 2 Anniversary
//================================================================================

struct Gen3VertexFields;

impl Gen3VertexFields {
    const POSITION: usize = 0;
    const TEXCOORD: usize = 1;
    const NORMAL: usize = 2;
    const BINORMAL: usize = 3;
    const TANGENT: usize = 4;
    const LIGHTMAP_TEXCOORD: usize = 5;
    const COLOR: usize = 6;
    const TEXCOORD1: usize = 7;
    /// The bones come last: a level asks for none.
    const NODE_INDICES: usize = 8;
    const NODE_WEIGHTS: usize = 9;
}

impl Reads for Gen3VertexFields {
    const FIELDS: &'static [Want] = &[
        Want::new("position"),
        Want::new("texcoord"),
        Want::new("normal"),
        Want::new("binormal"),
        Want::new("tangent"),
        Want::new("lightmap texcoord"),
        Want::new("vertex color"),
        Want::new("texcoord1"),
        Want::new("node indices"),
        Want::new("node weights"),
    ];
}

impl RowFields for Gen3VertexFields {
    const ARRAYS: &'static [(usize, usize)] = &[(Self::NODE_INDICES, 4), (Self::NODE_WEIGHTS, 16)];
}

/// `raw vertices` as stored: compressed where the mesh is, nodes by their
/// place in the mesh's node map. Halo 3 has 82 layouts of this block.
pub(crate) struct Gen3VertexRows<'r> {
    reader: RowReader<'r>,
    bones: bool,
}

impl<'r> Gen3VertexRows<'r> {
    pub(crate) fn new(rows: &'r Rows<'r>, bones: bool) -> Self {
        let count = if bones { Gen3VertexFields::FIELDS.len() } else { Gen3VertexFields::NODE_INDICES };
        Self { reader: RowReader::with_first::<Gen3VertexFields>(rows, count), bones }
    }

    /// Halo 4 and Halo 2 Anniversary.
    pub(crate) fn has_second_texcoord(&self) -> bool {
        self.reader.plan.has(Gen3VertexFields::TEXCOORD1)
    }

    pub(crate) fn vertex(&self, row: usize) -> VertexIn {
        gen3_vertex(self.reader.row(row), self.bones)
    }
}

fn gen3_vertex(row: Row<'_, '_>, bones: bool) -> VertexIn {
    let color: [f32; 3] = row.reals(Gen3VertexFields::COLOR);
    let mut vertex = VertexIn {
        position: row.reals(Gen3VertexFields::POSITION),
        normal: row.reals(Gen3VertexFields::NORMAL),
        texcoord: row.reals(Gen3VertexFields::TEXCOORD),
        tangent: row.reals(Gen3VertexFields::TANGENT),
        binormal: row.reals(Gen3VertexFields::BINORMAL),
        texcoord1: row.reals(Gen3VertexFields::TEXCOORD1),
        lightmap_texcoord: row.reals(Gen3VertexFields::LIGHTMAP_TEXCOORD),
        color,
        // Halo 4 paints the alpha of a vertex into red.
        alpha: color[0],
        ..VertexIn::default()
    };
    if bones {
        vertex.nodes = row.node_bytes(Gen3VertexFields::NODE_INDICES);
        vertex.weights = row.words(Gen3VertexFields::NODE_WEIGHTS).map(f32::from_bits);
    }
    vertex
}

/// The influences that weigh something first, in their order; zeros after
/// them.
pub(crate) fn weighted_first(vertex: &mut VertexIn) {
    let (nodes, weights) = (vertex.nodes, vertex.weights);
    vertex.nodes = [0; 4];
    vertex.weights = [0.0; 4];
    let weighted = nodes.into_iter().zip(weights).filter(|(_, weight)| *weight > 0.0);
    for (slot, (node, weight)) in weighted.enumerate() {
        vertex.nodes[slot] = node;
        vertex.weights[slot] = weight;
    }
}

/// Position and texture coordinates out of the mesh's bounds. `second`: the
/// vertex has a second set, which goes by the bounds of the first
/// (`deform.fxh` of the Halo 4 kit).
pub(crate) fn decompress(vertex: &mut VertexIn, bounds: &CompressionBounds, second: bool) {
    let [x, y, z] = vertex.position;
    vertex.position = bounds.decompress_position(RealPoint3d { x, y, z }).to_array();
    let texcoord = |[x, y]: [f32; 2]| bounds.decompress_texcoord(RealPoint2d { x, y }).to_array();
    vertex.texcoord = texcoord(vertex.texcoord);
    if second {
        vertex.texcoord1 = texcoord(vertex.texcoord1);
    }
}

/// Nodes of the model for places in the mesh's node map. An empty map: they
/// are the model's already. A place outside the map stays as it is.
pub(crate) fn through_node_map(vertex: &mut VertexIn, map: &[u8]) {
    for (node, weight) in vertex.nodes.iter_mut().zip(vertex.weights) {
        if weight > 0.0
            && let Some(mapped) = map.get(usize::from(*node))
        {
            *node = *mapped;
        }
    }
}

struct BoundsFields;

impl BoundsFields {
    const FLAGS: usize = 0;
    const POSITION_0: usize = 1;
    const POSITION_1: usize = 2;
    const TEXCOORD_0: usize = 3;
    const TEXCOORD_1: usize = 4;
}

impl Reads for BoundsFields {
    const FIELDS: &'static [Want] = &[
        Want::options("compression flags", &["compressed position", "compressed texcoord"]),
        Want::new("position bounds 0"),
        Want::new("position bounds 1"),
        Want::new("texcoord bounds 0"),
        Want::new("texcoord bounds 1"),
    ];
}

impl RowFields for BoundsFields {}

/// Which meshes have their texture coordinates rounded.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TexcoordPacking {
    /// Floats everywhere.
    AsStored,
    /// World meshes hold half floats (H4 0x140C20940, H2A 0x140C1F5D0).
    World,
    /// The rigid and skinned ones also 16-bit steps of their bounds (Reach
    /// 0x140B9EEE0).
    WorldAndBounds,
}

/// What one game does differently.
struct Gen3Rules {
    rigid: LevelVertexLayout,
    skinned: LevelVertexLayout,
    lightmap: VertexStream,
    /// Of a mesh with painted vertices; `None`: only its red counts, and that
    /// is in the vertex.
    color: Option<VertexStream>,
    /// Only the ambient transfer is drawn, cut to 0..1. Reach's client
    /// (0x1404019F0) does so; linear and quadratic are "no longer supported"
    /// in its tool.
    ambient_only: bool,
    texcoord: TexcoordPacking,
    /// Subparts name the lamp they were baked under.
    subpart_lights: bool,
}

impl Gen3Rules {
    fn of(game: GameId) -> Option<Self> {
        match game {
            GameId::Halo3 | GameId::Halo3Odst => Some(Self {
                rigid: LevelVertexLayout::World,
                skinned: LevelVertexLayout::Skinned,
                lightmap: VertexStream::LightmapUv,
                color: Some(VertexStream::VertexColor),
                ambient_only: false,
                texcoord: TexcoordPacking::AsStored,
                subpart_lights: false,
            }),
            GameId::HaloReach => Some(Self {
                rigid: LevelVertexLayout::ReachWorld,
                skinned: LevelVertexLayout::ReachSkinned,
                lightmap: VertexStream::ReachLightmapUv,
                color: Some(VertexStream::ReachVertexColor),
                ambient_only: true,
                texcoord: TexcoordPacking::WorldAndBounds,
                subpart_lights: true,
            }),
            GameId::Halo4 | GameId::Halo2Amp => Some(Self {
                rigid: LevelVertexLayout::Halo4World,
                skinned: LevelVertexLayout::Halo4Skinned,
                lightmap: VertexStream::LightmapUv,
                color: None,
                ambient_only: true,
                texcoord: TexcoordPacking::World,
                subpart_lights: false,
            }),
            GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        }
    }

    fn texcoord(&self, vertex_type: Option<MeshVertexType>, bounds: &CompressionBounds) -> TexcoordRounding {
        use MeshVertexType as V;
        match (vertex_type, self.texcoord) {
            (Some(V::World | V::FlatWorld), TexcoordPacking::World | TexcoordPacking::WorldAndBounds) => {
                TexcoordRounding::Half
            }
            (Some(V::Rigid | V::Skinned | V::FlatRigid | V::FlatSkinned), TexcoordPacking::WorldAndBounds) => {
                TexcoordRounding::Steps {
                    low: [bounds.u_min, bounds.v_min],
                    size: [bounds.u_max - bounds.u_min, bounds.v_max - bounds.v_min],
                }
            }
            _ => TexcoordRounding::None,
        }
    }
}

struct Gen3Reader<'a> {
    rules: Gen3Rules,
    layout: LevelVertexLayout,
    /// The game repairs the vertices of this tag.
    repair: Option<VertexRepair>,
    root: TagStruct<'a>,
    /// The field below `root`.
    path: String,
    geometry: TagStruct<'a>,
    /// A structure BSP's, its lightmap's or a structure design's: lightmap
    /// coordinates, always triangle lists, bounds by mesh.
    level: bool,
    facial_model: bool,
    meshes: TagBlock<'a>,
    /// Palette place -> node, by mesh. The vertices of a mesh that has one
    /// name places in it.
    node_maps: Vec<Vec<u8>>,
    bounds: OnceLock<Result<Vec<CompressionBounds>, MeshFault>>,
    sorting: OnceLock<Result<Vec<SortingPosition>, MeshFault>>,
    payload: &'a ReadPayload<'a>,
}

/// The reader of H3 to H2A for `render geometry` or `imported geometry` below
/// `root`: columns over the raw blocks, whose layout is asked of the block
/// (Halo 3 has 82), never assumed. A block that is no uniform run is read by
/// element.
///
/// A block with `is_read()` false has its `len()` but no rows:
/// `payload(&block.data_at())`, then `column_over`. `game` and
/// `params.node_slots` choose the layout; `lighting` is worked out here as at
/// [`GeometryMesh::lighting`]. `None`: another game, or no geometry there.
pub fn gen3_mesh_reader<'a>(
    root: TagStruct<'a>,
    geometry: &str,
    game: GameId,
    params: &GeometryParams,
    payload: &'a ReadPayload<'a>,
) -> Option<Box<dyn MeshReader + 'a>> {
    let rules = Gen3Rules::of(game)?;
    let tag_geometry = root.field_path(geometry)?.as_struct()?;
    let flags: Flags<RenderGeometryFlags, u32> = tag_geometry.flags_named("runtime flags").unwrap_or_default();
    let is_final = flags.test_any(&[RenderGeometryFlags::Processed, RenderGeometryFlags::ManualResourceCreation]);
    Some(Box::new(Gen3Reader {
        layout: if params.node_slots > 0 { rules.skinned } else { rules.rigid },
        rules,
        repair: VertexRepair::of(game).filter(|_| !is_final),
        root,
        path: geometry.to_owned(),
        geometry: tag_geometry,
        level: geometry == "imported geometry" || root.field("clusters").is_some() || root.field("instanced geometry instances").is_some(),
        facial_model: matches!(game, GameId::Halo4 | GameId::Halo2Amp) && geometry == "render geometry" && root.field("clusters").is_none(),
        meshes: block_of(&tag_geometry, "meshes")?,
        node_maps: read_per_mesh_node_map(&tag_geometry),
        bounds: OnceLock::new(),
        sorting: OnceLock::new(),
        payload,
    }))
}

impl<'a> Gen3Reader<'a> {
    /// `mesh`'s row of `block`, which has one for each mesh.
    fn beside(&self, block: &str, mesh: usize) -> Option<TagStruct<'a>> {
        block_of(&self.geometry, block)?.element(mesh)
    }

    fn raw(&self, mesh: usize) -> Option<TagStruct<'a>> {
        self.beside("per mesh temporary", mesh)
    }

    fn rows(&self, block: TagBlock<'a>) -> Result<Rows<'a>, MeshFault> {
        Rows::fetch(block, self.payload)
    }

    /// The bounds `mesh`'s vertices lie in. A level's meshes have one entry
    /// each, a model's share the first.
    fn bounds(&self, mesh: usize, vertex_type: Option<MeshVertexType>) -> Result<CompressionBounds, MeshFault> {
        let bounds = self.bounds.get_or_init(|| self.read_bounds()).as_ref().map_err(MeshFault::clone)?;
        let entry = if self.level { mesh } else { 0 };
        Ok(bounds.get(entry).copied().unwrap_or_default().for_vertex_type(vertex_type))
    }

    fn read_bounds(&self) -> Result<Vec<CompressionBounds>, MeshFault> {
        let Some(block) = block_of(&self.geometry, "compression info") else { return Ok(Vec::new()) };
        if block.is_read() {
            let entries = 0..block.len();
            return Ok(entries.map(|at| read_compression_bounds_at_path(&self.root, &self.path, at)).collect());
        }
        let rows = self.rows(block)?;
        let reader = RowReader::new::<BoundsFields>(&rows);
        reader.check()?;
        let bounds = reader.rows().map(|row| {
            let flags = row.column(BoundsFields::FLAGS).map(|(column, row)| column.bits(row));
            // Six numbers in a row over two points: min and max of x, of y, of z.
            let [px_min, px_max, py_min] = row.reals(BoundsFields::POSITION_0);
            let [py_max, pz_min, pz_max] = row.reals(BoundsFields::POSITION_1);
            let [u_min, u_max] = row.reals(BoundsFields::TEXCOORD_0);
            let [v_min, v_max] = row.reals(BoundsFields::TEXCOORD_1);
            CompressionBounds {
                pos_compressed: flags.is_none_or(|flags| flags & 1 != 0),
                uv_compressed: flags.is_none_or(|flags| flags & 2 != 0),
                px_min,
                px_max,
                py_min,
                py_max,
                pz_min,
                pz_max,
                u_min,
                u_max,
                v_min,
                v_max,
            }
        });
        Ok(bounds.collect())
    }

    /// Where parts lie for sorting, by `transparent sorting index`.
    fn sorting(&self) -> Result<&[SortingPosition], MeshFault> {
        self.sorting.get_or_init(|| self.read_sorting()).as_ref().map(Vec::as_slice).map_err(MeshFault::clone)
    }

    fn read_sorting(&self) -> Result<Vec<SortingPosition>, MeshFault> {
        match block_of(&self.geometry, "part sorting position") {
            Some(block) => read_sorting_rows(&self.rows(block)?),
            None => Ok(Vec::new()),
        }
    }

    /// The transfer the mesh is drawn with, and the field its terms are in.
    ///
    /// The mesh's type says which; without the field, the size of the data
    /// does. Data that does not have the terms of every vertex counts as none.
    fn transfer(&self, mesh: usize, element: &TagStruct<'a>, vertices: usize) -> Option<(Transfer, TagField<'a>)> {
        let field = self.beside("per_mesh_prt_data", mesh)?.field("mesh pca data")?;
        let size = field.data_at()?.len();
        let fits = |transfer: &Transfer| size > 0 && size == vertices * terms(*transfer) * TERM_BYTES;
        let transfer = match element.read_enum_name("PRT vertex type") {
            Some(name) => PrtVertexType::from_schema_name(&name).and_then(Transfer::of).filter(fits),
            None => [Transfer::Ambient, Transfer::Linear, Transfer::Quadratic].into_iter().find(fits),
        }?;
        (transfer == Transfer::Ambient || !self.rules.ambient_only).then_some((transfer, field))
    }

    fn lighting(
        &self,
        mesh: usize,
        element: &TagStruct<'a>,
        vertices: usize,
    ) -> (GeometryMeshFlags, Option<(Transfer, TagField<'a>)>) {
        let stored: Flags<MeshFlags, u32> = element.flags_named("mesh flags").unwrap_or_default();
        let flags = GeometryMeshFlags {
            region_sort: stored.contains(MeshFlags::UseRegionIndexForSorting),
            vertex_color: stored.contains(MeshFlags::MeshHasVertexColor),
            per_instance_lighting: stored.contains(MeshFlags::MeshHasPerInstanceLighting),
            no_lightmap: stored.contains(MeshFlags::MeshHasNoLightmap),
        };
        // A painted mesh is lit by its color, whatever else it has.
        (flags, if flags.vertex_color { None } else { self.transfer(mesh, element, vertices) })
    }

    /// `raw indices`, whose word is a signed short in every schema, or `raw
    /// indices32` of a mesh with more vertices. `strip`: the 16-bit value that
    /// starts a new strip becomes the 32-bit one.
    fn indices(&self, raw: &TagStruct<'a>, strip: bool) -> Result<Vec<u32>, MeshFault> {
        if let Some(block) = block_of(raw, "raw indices").filter(|block| !block.is_empty()) {
            return self.rows(block)?.integers::<WordField, _>(|word| match word as u32 & 0xFFFF {
                0xFFFF if strip => u32::MAX,
                index => index,
            });
        }
        match block_of(raw, "raw indices32") {
            Some(block) => self.rows(block)?.integers::<DwordField, _>(|index| index as u32),
            None => Ok(Vec::new()),
        }
    }

    fn parts(&self, element: &TagStruct<'a>) -> Result<MeshParts, MeshFault> {
        let Some(parts) = block_of(element, "parts") else { return Ok(MeshParts::default()) };
        let parts = self.rows(parts)?;
        let subparts = block_of(element, "subparts").map(|block| self.rows(block)).transpose()?;
        MeshParts::read(&parts, subparts.as_ref(), self.sorting()?)
    }
}

impl MeshReader for Gen3Reader<'_> {
    fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    fn plan(&self, mesh: usize) -> Option<MeshPlan> {
        let element = self.meshes.element(mesh)?;
        let vertices = self.raw(mesh).and_then(|raw| block_of(&raw, "raw vertices")).map_or(0, |block| block.len());
        let vertex_type = mesh_vertex_type(&element);
        // Bounds that cannot be read end the conversion when the mesh is
        // written.
        let bounds = self.bounds(mesh, vertex_type).unwrap_or_default();
        let (flags, transfer) = self.lighting(mesh, &element, vertices);
        let transfer = transfer.map(|(transfer, _)| transfer);
        let lightmap = self.level.then_some(self.rules.lightmap);
        let color = self.rules.color.filter(|_| flags.vertex_color);
        Some(MeshPlan {
            vertex_type: vertex_type.unwrap_or_default(),
            layout: self.layout,
            texcoord: self.rules.texcoord(vertex_type, &bounds),
            lighting: match transfer {
                _ if flags.vertex_color => MeshLighting::VertexColor,
                Some(transfer) => MeshLighting::Prt(transfer),
                None => MeshLighting::Probe,
            },
            flags,
            rigid_node: mesh_rigid_node(&element),
            vertices: u32::try_from(vertices).ok()?,
            streams: lightmap.into_iter().chain(transfer.map(transfer_stream)).chain(color).collect(),
            // Their ranges are known once the triangles are.
            parts: Vec::new(),
            subparts: Vec::new(),
            subpart_lights: Vec::new(),
            node_maps: Vec::new(),
        })
    }

    fn write(&self, mesh: usize, out: &mut MeshWriter<'_>) -> Result<(), MeshFault> {
        let (Some(element), Some(raw)) = (self.meshes.element(mesh), self.raw(mesh)) else { return Ok(()) };
        let Some(block) = block_of(&raw, "raw vertices") else { return Ok(()) };
        let bounds = self.bounds(mesh, mesh_vertex_type(&element))?;
        out.keep_source = self.facial_model;
        let (_, transfer) = self.lighting(mesh, &element, block.len());
        let transfer = match transfer {
            Some((transfer, field)) => Some((transfer, self.data(&field)?)),
            None => None,
        };
        // A mesh that rides one node ignores what its vertices say: their
        // places in the node map are not the node.
        let bones = self.layout.is_skinned() && mesh_rigid_node(&element).is_none();
        let node_map = self.node_maps.get(mesh).map_or(&[][..], Vec::as_slice);
        {
            let rows = self.rows(block)?;
            let vertices = Gen3VertexRows::new(&rows, bones);
            vertices.reader.check()?;
            let second = vertices.has_second_texcoord();
            for row in 0..rows.len() {
                let mut vertex = vertices.vertex(row);
                if let Some(repair) = &self.repair {
                    repair.apply(&mut vertex);
                }
                weighted_first(&mut vertex);
                decompress(&mut vertex, &bounds, second);
                through_node_map(&mut vertex, node_map);
                if let Some((transfer, data)) = &transfer {
                    vertex.prt = transfer_terms(*transfer, data, row, self.rules.ambient_only);
                }
                out.vertex(row as u32, &vertex);
            }
        }
        // A level's meshes are lists whatever they say, and the list stays as
        // it is: `structure_surface_to_triangle_mapping` counts in it.
        let strip = !self.level && mesh_is_triangle_strip(&element, &raw);
        let mut indices = self.indices(&raw, strip)?;
        let parts = self.parts(&element)?;
        let mut draws = if strip {
            let (list, draws) = parts.of_strip(&indices);
            indices = list;
            draws
        } else {
            parts.of_list(indices.len())
        };
        if !self.rules.subpart_lights {
            draws.subpart_lights = Vec::new();
        }
        out.indices(indices);
        out.draws(draws);
        Ok(())
    }
}

impl Gen3Reader<'_> {
    fn data(&self, field: &TagField<'_>) -> Result<TagBytes, MeshFault> {
        match (field.data_shared(), field.data_at()) {
            (Some(bytes), _) => Ok(bytes),
            (None, Some(at)) => Ok((self.payload)(&at)?),
            (None, None) => Ok(TagBytes::of(Vec::new())),
        }
    }
}

/// A term's red, green and blue.
const TERM_BYTES: usize = 3 * size_of::<f32>();

fn terms(transfer: Transfer) -> usize {
    match transfer {
        Transfer::Ambient => 1,
        Transfer::Linear => 4,
        Transfer::Quadratic => 9,
    }
}

fn transfer_stream(transfer: Transfer) -> VertexStream {
    match transfer {
        Transfer::Ambient => VertexStream::PrtAmbient,
        Transfer::Linear => VertexStream::PrtLinear,
        Transfer::Quadratic => VertexStream::PrtQuadratic,
    }
}

/// One vertex's terms as the shaders read them, gray. `mesh pca data` holds,
/// little end first in every file, all terms of red, then of green, then of
/// blue. `cut`: to 0..1 (Reach 0x1404019F0).
fn transfer_terms(transfer: Transfer, data: &[u8], vertex: usize, cut: bool) -> [f32; 9] {
    let count = terms(transfer);
    let reals = data.as_chunks::<4>().0;
    let stored = |at: usize| reals.get(vertex * count * 3 + at).map_or(0.0, |bytes| f32::from_le_bytes(*bytes));
    std::array::from_fn(|term| {
        if term >= count {
            return 0.0;
        }
        let gray = (stored(term) + stored(count + term) + stored(2 * count + term)) / 3.0;
        let gray = if cut { gray.clamp(0.0, 1.0) } else { gray };
        match transfer {
            // `static_prt_linear_vs` takes its four as bytes of a color.
            Transfer::Linear => (gray + 1.0) * 0.5,
            Transfer::Ambient | Transfer::Quadratic => gray,
        }
    })
}

//================================================================================
// Halo 2
//================================================================================

struct Halo2VertexFields;

impl Halo2VertexFields {
    const POSITION: usize = 0;
    const TEXCOORD: usize = 1;
    const NORMAL: usize = 2;
    const BINORMAL: usize = 3;
    const TANGENT: usize = 4;
    const LIGHTMAP_TEXCOORD: usize = 5;
    const INCIDENT: usize = 6;
    const COLOR: usize = 7;
    const COMPOUND_NODE: usize = 8;
    const USE_NEW_NODES: usize = 9;
    const NEW_NODES: usize = 10;
    const OLD_NODES: usize = 11;
    const NODE_WEIGHTS: usize = 12;
}

impl Reads for Halo2VertexFields {
    const FIELDS: &'static [Want] = &[
        Want::new("position"),
        Want::new("texcoord"),
        Want::new("normal"),
        Want::new("binormal"),
        Want::new("tangent"),
        Want::new("primary lightmap texcoord"),
        Want::new("primary lightmap incident direction"),
        Want::new("primary lightmap color"),
        Want::new("adjusted compound node index"),
        Want::new("use new node indices"),
        Want::new("node indices (NEW)"),
        Want::new("node indices (OLD)"),
        Want::new("node weights"),
    ];
}

impl RowFields for Halo2VertexFields {
    const ARRAYS: &'static [(usize, usize)] = &[(Self::NEW_NODES, 16), (Self::OLD_NODES, 16), (Self::NODE_WEIGHTS, 16)];
}

/// Halo 2's `raw vertices`, full floats without bounds.
pub(crate) fn halo2_vertex_rows<'r>(rows: &'r Rows<'r>) -> RowReader<'r> {
    RowReader::new::<Halo2VertexFields>(rows)
}

/// One Halo 2 raw vertex that is at hand as an element.
pub(crate) fn of_halo2_vertex<T>(vertex: &TagStruct<'_>, read: impl FnOnce(Row<'_, '_>) -> T) -> T {
    let plan = vertex.plan::<Halo2VertexFields>();
    read(Row::Element { element: *vertex, plan: &plan })
}

/// A Halo 2 raw vertex without its nodes, which depend on its section.
pub(crate) fn halo2_vertex(row: Row<'_, '_>) -> VertexIn {
    VertexIn {
        position: row.reals(Halo2VertexFields::POSITION),
        normal: row.reals(Halo2VertexFields::NORMAL),
        texcoord: row.reals(Halo2VertexFields::TEXCOORD),
        tangent: row.reals(Halo2VertexFields::TANGENT),
        binormal: row.reals(Halo2VertexFields::BINORMAL),
        lightmap_texcoord: row.reals(Halo2VertexFields::LIGHTMAP_TEXCOORD),
        color: row.reals(Halo2VertexFields::COLOR),
        incident: row.reals(Halo2VertexFields::INCIDENT),
        ..VertexIn::default()
    }
}

/// A Halo 2 raw vertex's `(node, weight)` pairs as stored, by the rule
/// tool.exe bakes into the vertex buffer
/// (`geometry_postprocess_get_point_skinning`, 2003 H2 tool): `adjusted
/// compound node index` other than -1 wins at full weight; otherwise `node
/// indices (NEW)`, or `(OLD)` when `use new node indices` is 0, with `node
/// weights`. Every halo2_mcc vertex sets `use new`, and 59 of 1,264,614 carry
/// a compound index. Unused ones are negative or weigh nothing.
pub(crate) fn halo2_influences(row: Row<'_, '_>) -> [(i32, f32); 4] {
    let compound = row.int(Halo2VertexFields::COMPOUND_NODE, -1);
    if compound != -1 {
        let unused = (-1, 0.0);
        return [(compound as i32, 1.0), unused, unused, unused];
    }
    let is_new = row.int(Halo2VertexFields::USE_NEW_NODES, 1) != 0;
    let nodes = row.words(if is_new { Halo2VertexFields::NEW_NODES } else { Halo2VertexFields::OLD_NODES });
    let weights = row.words(Halo2VertexFields::NODE_WEIGHTS);
    std::array::from_fn(|at| (nodes[at] as i32, f32::from_bits(weights[at])))
}

/// Weights as Halo 2's vertex buffers hold them: bytes, `weight * 255` rounded
/// to the nearest whole number, ties to even (0xA94610). The shaders take the
/// first as what the others leave of 1 and never read the stored one
/// (`lightmap_dynamic`), so it is made here and nothing is divided.
fn halo2_weights(weights: [f32; 4]) -> [f32; 4] {
    let [_, b, c, d] = weights.map(|weight| (weight * 255.0).round_ties_even().clamp(0.0, 255.0) as i32);
    let first = (255 - b - c - d).max(0);
    [first, b, c, d].map(|byte| byte as f32 / 255.0)
}

/// A skinned section's vertex as Halo 2's vertex buffer holds it: its stored
/// slots in their order, a NONE index as the section's first node
/// ([`H2SectionSkin::slots`], Halo 2 MCC Sapien 0x61B0F0), the weights as
/// [`halo2_weights`] makes them.
pub(crate) fn halo2_skin(vertex: &mut VertexIn, skin: &H2SectionSkin, stored: [(i32, f32); 4]) {
    let slots = skin.slots(stored);
    vertex.nodes = slots.map(|(node, _)| u8::try_from(node).unwrap_or(0));
    vertex.weights = halo2_weights(slots.map(|(_, weight)| weight));
}

/// The per-vertex color of a light, `value * 255` cut to a byte (0x61A900).
fn halo2_light_color(color: [f32; 3]) -> [f32; 3] {
    color.map(|value| (value * 255.0).floor().clamp(0.0, 255.0) / 255.0)
}

/// One element of the section list.
struct Halo2Section<'a> {
    /// The struct with `raw vertices`; `None`: the section has none.
    body: Option<TagStruct<'a>>,
    /// How a model's section follows the skeleton; `None`: a level's section.
    skin: Option<H2SectionSkin>,
    section_half_diagonal: Option<f32>,
}

struct Halo2Reader<'a> {
    sections: Vec<Halo2Section<'a>>,
    layout: LevelVertexLayout,
}

/// Halo 2 sections of `mode` and `sbsp`: five field places once a block,
/// influences in a fixed array.
///
/// An element with `section data` (`mode`'s `sections`) is a model's: its
/// parts are strips or lists and its vertices follow the section's nodes. Any
/// other is the section struct itself, as a cluster, an instance definition
/// and a lightmap have it: always triangle lists, in their own order.
/// [`LevelVertexLayout::World`] adds the light of the vertices beside them.
pub fn halo2_section_reader<'a>(sections: Vec<TagStruct<'a>>, layout: LevelVertexLayout) -> Box<dyn MeshReader + 'a> {
    halo2_section_reader_with_info(sections.into_iter().map(|section| (section, None)).collect(), layout)
}

/// Supply the outer section info when it lives apart from the geometry.
pub fn halo2_section_reader_with_info<'a>(
    sections: Vec<(TagStruct<'a>, Option<TagStruct<'a>>)>,
    layout: LevelVertexLayout,
) -> Box<dyn MeshReader + 'a> {
    let sections = sections
        .into_iter()
        .map(|(section, info)| {
            let info = info.or_else(|| section.descend("section info"));
            let section_half_diagonal = info.and_then(halo2_compression_half_diagonal);
            match section.field("section data") {
                Some(data) => Halo2Section {
                    body: data.as_block().and_then(|block| block.element(0)?.field("section")?.as_struct()),
                    skin: Some(H2SectionSkin::read(&section)),
                    section_half_diagonal,
                },
                None => Halo2Section { body: Some(section), skin: None, section_half_diagonal },
            }
        })
        .collect();
    Box::new(Halo2Reader { sections, layout })
}

impl<'a> Halo2Reader<'a> {
    fn vertices(&self, mesh: usize) -> Option<(&Halo2Section<'a>, TagStruct<'a>, TagBlock<'a>)> {
        let section = self.sections.get(mesh)?;
        let body = section.body?;
        Some((section, body, block_of(&body, "raw vertices")?))
    }
}

impl MeshReader for Halo2Reader<'_> {
    fn mesh_count(&self) -> usize {
        self.sections.len()
    }

    fn plan(&self, mesh: usize) -> Option<MeshPlan> {
        let (section, _, vertices) = self.vertices(mesh)?;
        Some(MeshPlan {
            vertex_type: MeshVertexType::World,
            layout: self.layout,
            texcoord: TexcoordRounding::None,
            lighting: MeshLighting::Probe,
            flags: GeometryMeshFlags::default(),
            rigid_node: match &section.skin {
                Some(skin) => skin.whole_node(),
                // A level has no skeleton; as a model it stands still.
                None => self.layout.is_skinned().then_some(0),
            },
            vertices: u32::try_from(vertices.len()).ok()?,
            streams: match self.layout {
                LevelVertexLayout::World => vec![VertexStream::Halo2Light, VertexStream::Halo2Bones],
                LevelVertexLayout::Plain
                | LevelVertexLayout::Halo1Structure
                | LevelVertexLayout::ReachWorld
                | LevelVertexLayout::Halo4World
                | LevelVertexLayout::Skinned
                | LevelVertexLayout::ReachSkinned
                | LevelVertexLayout::Halo4Skinned => Vec::new(),
            },
            // Which triangles they keep is known once those are read.
            parts: Vec::new(),
            subparts: Vec::new(),
            subpart_lights: Vec::new(),
            node_maps: Vec::new(),
        })
    }

    fn write(&self, mesh: usize, out: &mut MeshWriter<'_>) -> Result<(), MeshFault> {
        let Some((section, body, block)) = self.vertices(mesh) else { return Ok(()) };
        if !block.is_read() {
            return Err(MeshFault::Broken("its vertices were passed over".to_owned()));
        }
        // Baked scenery buckets address the render model's original section
        // vertices, including when bone palette splitting duplicates them.
        out.keep_source = section.skin.is_some() && self.layout.is_skinned();
        let rows = Rows::of(block);
        let vertices = halo2_vertex_rows(&rows);
        let skin = section.skin.as_ref().filter(|skin| self.layout.is_skinned() && skin.whole_node().is_none());
        let mut lod_vertices = Vec::with_capacity(rows.len());
        for (number, row) in vertices.rows().enumerate() {
            let mut vertex = halo2_vertex(row);
            let [x, y, z] = vertex.position;
            let [u, v] = vertex.texcoord;
            lod_vertices.push([x, y, z, u, v]);
            vertex.color = halo2_light_color(vertex.color);
            if let Some(skin) = skin {
                halo2_skin(&mut vertex, skin, halo2_influences(row));
            }
            out.vertex(number as u32, &vertex);
        }
        let indices = match block_of(&body, "strip indices") {
            Some(block) => Rows::of(block).integers::<StripIndexField, _>(|index| index as u16)?,
            None => Vec::new(),
        };
        let section_half_diagonal = section.section_half_diagonal.unwrap_or_else(|| {
            let extent = halo2_lod_extent(lod_vertices.iter().copied());
            halo2_half_diagonal([extent[0], extent[1], extent[2]])
        });
        out.halo2_part_lod = body.elements("parts").iter().map(|part| {
            let start = usize::from(part.read_int_any("strip start index").unwrap_or(0) as u16);
            let count = usize::from(part.read_int_any("strip length").unwrap_or(0) as u16);
            let span = indices.get(start..start + count)?;
            halo2_part_lod_scale(&lod_vertices, span, section_half_diagonal)
        }).collect();
        let (indices, draws) = match section.skin {
            Some(_) => h2_model_draws(&body, &indices),
            None => halo2_level_draws(&body, &indices, rows.len()),
        };
        out.indices(indices);
        out.draws(draws);
        Ok(())
    }
}

fn halo2_compression_half_diagonal(info: TagStruct<'_>) -> Option<f32> {
    // In the Halo 2 schema this block has no field name.
    let bounds = info.fields().filter_map(|field| field.as_block())
        .filter_map(|block| block.element(0))
        .find(|bounds| bounds.field("position bounds x").is_some())?;
    let extent = ["position bounds x", "position bounds y", "position bounds z"].map(|axis| {
        let range = bounds.read_real_bounds(axis);
        range.upper - range.lower
    });
    Some(halo2_half_diagonal(extent))
}

/// The load step `0x619270` uses the uncompressed positions and base UVs
/// addressed by the authored index span, before strip expansion or splitting.
fn halo2_part_lod_scale(vertices: &[[f32; 5]], span: &[u16], section_half_diagonal: f32) -> Option<f32> {
    let mut points = span.iter().filter_map(|&index| vertices.get(usize::from(index)).copied()).peekable();
    points.peek()?;
    let [x, y, z, u, v] = halo2_lod_extent(points);
    let part_half_diagonal = halo2_half_diagonal([x, y, z]);
    let uv_diagonal = (u * u + v * v).sqrt().clamp(0.0001, 1.0);
    Some((part_half_diagonal / section_half_diagonal).clamp(0.2, 1.0) / uv_diagonal)
}

fn halo2_lod_extent(points: impl Iterator<Item = [f32; 5]>) -> [f32; 5] {
    let mut low = [f32::INFINITY; 5];
    let mut high = [f32::NEG_INFINITY; 5];
    for point in points {
        for axis in 0..5 {
            low[axis] = low[axis].min(point[axis]);
            high[axis] = high[axis].max(point[axis]);
        }
    }
    std::array::from_fn(|axis| (high[axis] - low[axis]).max(0.0))
}

fn halo2_half_diagonal([x, y, z]: [f32; 3]) -> f32 {
    ((x * x + y * y + z * z).sqrt() * 0.5).clamp(0.0001, 100.0)
}

/// The triangles of a level section and its parts. Every part is a triangle
/// list, whatever its flag says. A triangle that names a vertex the section
/// lacks is left out whole.
fn halo2_level_draws(section: &TagStruct<'_>, stored: &[u16], vertices: usize) -> (Vec<u32>, MeshDraws) {
    let mut indices = Vec::with_capacity(stored.len());
    let mut draws = MeshDraws::default();
    let subparts = block_of(section, "subparts");
    let word = |element: &TagStruct<'_>, name: &str| usize::from(element.read_int_any(name).unwrap_or(0) as u16);
    for (number, part) in block_of(section, "parts").iter().flat_map(|parts| parts.iter()).enumerate() {
        let start = word(&part, "strip start index").min(stored.len());
        let end = (start + word(&part, "strip length")).min(stored.len());
        let index_start = indices.len() as u32;
        for triangle in stored[start..end].as_chunks::<3>().0 {
            if triangle.iter().all(|index| usize::from(*index) < vertices) {
                indices.extend(triangle.map(u32::from));
            }
        }
        let index_count = indices.len() as u32 - index_start;
        // Subparts count in the section's indices: they still fit where the
        // part kept every one of its own.
        if start < end && index_count as usize == end - start {
            let first = part.read_int_any("first subpart index").unwrap_or(0).max(0) as usize;
            let count = part.read_int_any("subpart count").unwrap_or(0).max(0) as usize;
            for at in first..first + count {
                let Some(subpart) = subparts.and_then(|block| block.element(at)) else { break };
                let from = word(&subpart, "indices_start_index");
                let length = word(&subpart, "indices_length");
                if from >= start && from + length <= end {
                    draws.subparts.push(RenderMeshSubpart {
                        part_index: number as u32,
                        index_start: index_start + (from - start) as u32,
                        index_count: length as u32,
                    });
                }
            }
        }
        let is_list = part.field("flags").and_then(|flags| flags.flag("override triangle list"));
        draws.parts.push(RenderMeshPart {
            material_index: part.read_int_any("material").unwrap_or(0).max(0) as u16,
            index_start,
            index_count,
            part_type: GeometryPartType::from_raw(part.read_int_any("type").unwrap_or(0) as i8),
            sort_position: Some(SortingPosition {
                plane: RealPlane3d::default(),
                position: part.read_point3d("position"),
                radius: 0.0,
                node_indices: [0; 4],
                node_weights: [0.0; 3],
            }),
            flags: MeshPartFlags {
                override_triangle_list: is_list.is_some_and(|flag| flag.is_set()),
                ..MeshPartFlags::default()
            },
        });
    }
    (indices, draws)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Meshes made by hand.
    struct Meshes(Vec<TestMesh>);

    struct TestMesh {
        plan: MeshPlan,
        vertices: Vec<VertexIn>,
        indices: Vec<u32>,
        fault: Option<MeshFault>,
        keep_source: bool,
    }

    impl MeshReader for Meshes {
        fn mesh_count(&self) -> usize {
            self.0.len()
        }

        fn plan(&self, mesh: usize) -> Option<MeshPlan> {
            Some(self.0[mesh].plan.clone())
        }

        fn write(&self, mesh: usize, out: &mut MeshWriter<'_>) -> Result<(), MeshFault> {
            let mesh = &self.0[mesh];
            out.keep_source = mesh.keep_source;
            for (at, vertex) in mesh.vertices.iter().enumerate() {
                out.vertex(at as u32, vertex);
            }
            out.indices(mesh.indices.clone());
            mesh.fault.clone().map_or(Ok(()), Err)
        }
    }

    fn part(index_start: u32, index_count: u32) -> RenderMeshPart {
        RenderMeshPart {
            material_index: 0,
            index_start,
            index_count,
            part_type: GeometryPartType::OpaqueShadowCasting,
            sort_position: None,
            flags: MeshPartFlags::default(),
        }
    }

    /// `triangles` triangles in a row, all in one part, every vertex on
    /// `node_of` its number.
    fn mesh(layout: LevelVertexLayout, triangles: u32, node_of: impl Fn(u32) -> u8) -> TestMesh {
        let vertices: Vec<VertexIn> = (0..triangles + 2)
            .map(|at| VertexIn {
                position: [at as f32, (at % 2) as f32, 0.0],
                normal: [0.0, 0.0, 1.0],
                texcoord: [at as f32 * 0.1, 0.3],
                tangent: [1.0, 0.0, 0.0],
                binormal: [0.0, 1.0, 0.0],
                lightmap_texcoord: [0.25, 0.75],
                nodes: [node_of(at), 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
                ..VertexIn::default()
            })
            .collect();
        TestMesh {
            plan: MeshPlan {
                vertex_type: MeshVertexType::Skinned,
                layout,
                texcoord: TexcoordRounding::None,
                lighting: MeshLighting::Probe,
                flags: GeometryMeshFlags::default(),
                rigid_node: None,
                vertices: vertices.len() as u32,
                streams: vec![VertexStream::LightmapUv],
                parts: vec![part(0, triangles * 3)],
                subparts: Vec::new(),
                subpart_lights: Vec::new(),
                node_maps: Vec::new(),
            },
            indices: (0..triangles).flat_map(|at| [at, at + 1, at + 2]).collect(),
            vertices,
            fault: None,
            keep_source: false,
        }
    }

    fn build(meshes: &Meshes, params: &GeometryParams, threads: usize) -> (RenderGeometry, Vec<String>) {
        let notes = Mutex::new(Vec::new());
        let geometry = build_render_geometry(meshes, params, threads, &|text| notes.lock().unwrap().push(text)).unwrap();
        (geometry, notes.into_inner().unwrap())
    }

    /// Everything of a geometry but the names of its buffers.
    fn content(geometry: &RenderGeometry) -> Vec<String> {
        let mut out = Vec::new();
        for mesh in &geometry.meshes {
            out.push(format!("{:?} {:?}", mesh.lighting, mesh.bounds));
            for piece in &mesh.pieces {
                let ranges: Vec<_> = piece.parts.iter().map(|part| (part.index_start, part.index_count)).collect();
                out.push(format!("{:?} {ranges:?} {:?} {:?}", piece.part_numbers, piece.subparts, piece.nodes));
                out.push(format!("{:?} {:?}", piece.vertices.bytes(), piece.indices.iter().collect::<Vec<_>>()));
                out.extend(piece.streams.iter().map(|(stream, range)| format!("{stream:?} {:?}", range.bytes())));
            }
        }
        out
    }

    #[test]
    fn any_number_of_threads_gives_the_same_bytes() {
        use LevelVertexLayout as L;
        for layout in [L::Plain, L::World, L::ReachWorld, L::Halo4World, L::Skinned, L::ReachSkinned, L::Halo4Skinned] {
            let meshes = Meshes((1..9).map(|triangles| mesh(layout, triangles, |at| at as u8)).collect());
            let params = GeometryParams::model(6, false);
            let (one, _) = build(&meshes, &params, 1);
            let (four, _) = build(&meshes, &params, 4);
            assert_eq!(content(&one), content(&four), "{layout:?}");
            for (made, asked) in one.meshes.iter().zip(&meshes.0) {
                let vertices: u32 = made.pieces.iter().map(|piece| piece.vertex_count).sum();
                assert!(vertices >= asked.plan.vertices, "{layout:?}");
                for piece in &made.pieces {
                    assert_eq!(piece.vertices.len, piece.vertex_count * layout.stride());
                }
            }
        }
    }

    #[test]
    fn a_small_mesh_has_the_bytes_of_its_layout() {
        use LevelVertexLayout as L;
        let reals = |values: &[f32]| values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>();
        let shorts = |values: [u16; 4]| values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>();
        let vertex = VertexIn {
            position: [1.0, 2.0, 3.0],
            normal: [0.0, 0.0, 1.0],
            texcoord: [0.5, 0.25],
            tangent: [1.0, 0.0, 0.0],
            binormal: [0.0, 1.0, 0.0],
            texcoord1: [0.75, 0.125],
            color: [4.0, 5.0, 6.0],
            alpha: 0.5,
            nodes: [9, 4, 0, 0],
            weights: [0.6, 0.4, 0.0, 0.0],
            ..VertexIn::default()
        };
        let world = reals(&[1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 0.5, 0.25, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let reach = [
            reals(&[1.0, 2.0, 3.0, 1.0]),
            shorts([0, 0, 32_767, 0]),
            reals(&[0.5, 0.25]),
            shorts([32_767, 0, 0, 0]),
        ]
        .concat();
        let halo4 = reals(&[
            1.0, 2.0, 3.0, 0.5, 0.0, 0.0, 1.0, 1.0, 0.5, 0.25, 0.75, 0.125, 1.0, 0.0, 0.0, 1.0,
        ]);
        // The places 0 and 1 in the piece's node list, as half floats.
        let bones = [shorts([0, 0x3C00, 0, 0]), reals(&[0.6, 0.4, 0.0, 0.0])].concat();
        let expected = [
            (L::Plain, reals(&[1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 0.5, 0.25])),
            (
                L::Halo1Structure,
                reals(&[
                    1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.25, 4.0, 5.0, 6.0,
                ]),
            ),
            (L::World, world.clone()),
            (L::ReachWorld, reach.clone()),
            (L::Halo4World, halo4.clone()),
            (L::Skinned, [world, bones.clone()].concat()),
            (L::ReachSkinned, [reach, bones.clone()].concat()),
            (L::Halo4Skinned, [halo4, bones].concat()),
        ];
        for (layout, bytes) in expected {
            let mut test = mesh(layout, 1, |_| 0);
            test.vertices = vec![vertex; 3];
            let (geometry, _) = build(&Meshes(vec![test]), &GeometryParams::model(70, false), 1);
            let piece = &geometry.meshes[0].pieces[0];
            assert_eq!(piece.vertices.bytes(), bytes.repeat(3), "{layout:?}");
            assert_eq!(piece.nodes[..], if layout.is_skinned() { vec![9, 4] } else { Vec::new() }, "{layout:?}");
        }
    }

    #[test]
    fn sparse_uvs_split_without_fragmenting_the_vertex_page() {
        let mut pages = Pages::default();
        let kind = PageKind::Vertices(LevelVertexLayout::Halo4World, 0);
        let a = pages.place(kind, 2 << 20);
        let b = pages.place(kind, 2 << 20);
        assert_eq!(a.page, b.page);
        for stream in [VertexStream::LightmapUv, VertexStream::ReachLightmapUv] {
            let kind = PageKind::Stream(stream);
            let stride = stream.table().stride as usize;
            let first = pages.place(kind, (256 << 10) / stride * stride);
            let second = pages.place(kind, stride);
            assert_ne!(first.page, second.page);
            assert_eq!(second.start, 0);
        }
    }

    #[test]
    fn split_pages_keep_whole_runs_and_separate_element_types() {
        let mut pages = Pages::default();
        let short = PageKind::Indices(IndexFormat::U16);
        let long = PageKind::Indices(IndexFormat::U32);
        let a = pages.place_with_limit(short, 8, 16);
        let b = pages.place_with_limit(long, 12, 16);
        let c = pages.place_with_limit(short, 8, 16);
        assert_eq!(a.page, c.page);
        assert_eq!(c.start, 8);
        assert_ne!(b.page, c.page);
        let big = pages.place_with_limit(short, 20, 16);
        let next = pages.place_with_limit(short, 4, 16);
        assert_ne!(big.page, c.page);
        assert_ne!(big.page, next.page);
        assert_eq!((big.start, big.len, next.start), (0, 20, 0));
        assert_eq!(pages.sizes, [16, 12, 20, 4]);
    }

    #[test]
    fn whole_pages_reuse_the_original_index_and_packed_allocations() {
        let indices = GeometryBuffer::new(vec![1, 2, 3, 4]);
        let packed = vec![5, 6, 7, 8];
        let original = packed.as_ptr();
        let kind = PageKind::Indices(IndexFormat::U16);
        let runs = join(vec![
            (kind, PageRun::Packed(Vec::new())),
            (kind, PageRun::Indices(&indices)),
            (PageKind::Indices(IndexFormat::U32), PageRun::Packed(packed)),
        ]);
        assert!(runs[0].bytes().is_empty());
        assert_eq!(runs[1].buffer.id(), indices.id());
        assert_eq!(runs[2].bytes().as_ptr(), original);
        let runs = join(vec![(kind, PageRun::Indices(&indices)), (kind, PageRun::Packed(vec![9; 4]))]);
        assert_eq!(runs[0].buffer.id(), runs[1].buffer.id());
        assert_eq!(runs[0].bytes(), indices.bytes());
        assert_eq!(runs[1].bytes(), [9; 4]);
    }

    #[test]
    fn meshes_lie_one_after_the_other_in_shared_buffers() {
        let meshes = Meshes(vec![mesh(LevelVertexLayout::World, 1, |_| 0), mesh(LevelVertexLayout::World, 2, |_| 0)]);
        let (geometry, _) = build(&meshes, &GeometryParams::level(), 1);
        let [first, second] = [&geometry.meshes[0].pieces[0], &geometry.meshes[1].pieces[0]];
        assert_eq!(first.vertices.buffer.id(), second.vertices.buffer.id());
        assert_eq!(second.vertices.offset, 3 * LevelVertexLayout::World.stride());
        assert_eq!(first.indices.buffer.id(), second.indices.buffer.id());
        // Three 16-bit indices are padded to eight bytes.
        assert_eq!(second.indices.first, 4);
        assert_eq!(second.indices.iter().collect::<Vec<_>>(), [0, 1, 2, 1, 2, 3]);
        assert_eq!(second.view().position(3), [3.0, 1.0, 0.0]);
        assert_eq!(second.view().lightmap_texcoord(3), [0.25, 0.75]);
        assert!(second.nodes.is_empty());
    }

    #[test]
    fn vertex_groups_change_only_the_base_pages_of_large_geometry() {
        let layout = LevelVertexLayout::Plain;
        let mut meshes = Meshes((1..=3).map(|triangles| mesh(layout, triangles, |_| 0)).collect());
        meshes.0.push(mesh(LevelVertexLayout::World, 1, |_| 0));
        let params = GeometryParams { meshes: GeometryMeshes::Grouped(Arc::from([1, 2, 1, 1])), ..GeometryParams::level() };
        let (small, _) = build(&meshes, &params, 1);
        let small_piece = |index: usize| &small.meshes[index].pieces[0];
        assert_eq!(small_piece(0).vertices.buffer.id(), small_piece(1).vertices.buffer.id());

        // Make the planned base geometry exceed a single page without generating
        // extra triangle or lightmap UV data.
        let mut padding = mesh(layout, 1, |_| 0);
        padding.plan.vertices = Pages::MOST as u32 / layout.stride();
        padding.plan.streams.clear();
        meshes.0.push(padding);
        let (large, _) = build(&meshes, &params, 3);
        let large_piece = |index: usize| &large.meshes[index].pieces[0];
        let [first, second, third, other_layout, shared] = [0, 1, 2, 3, 4].map(large_piece);
        assert_eq!(first.vertices.buffer.id(), third.vertices.buffer.id());
        assert_ne!(first.vertices.buffer.id(), second.vertices.buffer.id());
        assert_ne!(first.vertices.buffer.id(), other_layout.vertices.buffer.id());
        assert_ne!(first.vertices.buffer.id(), shared.vertices.buffer.id());
        assert_eq!(second.vertices.offset, 0);
        assert_eq!(third.vertices.offset, first.vertices.len);
        assert_eq!(first.indices.buffer.id(), second.indices.buffer.id());
        assert_eq!(
            first.stream(VertexStream::LightmapUv).unwrap().buffer.id(),
            second.stream(VertexStream::LightmapUv).unwrap().buffer.id(),
        );
        for index in 0..4 {
            let (small, large) = (small_piece(index), large_piece(index));
            assert_eq!(small.vertices.bytes(), large.vertices.bytes());
            assert_eq!(small.indices.first, large.indices.first);
            assert!(small.indices.iter().eq(large.indices.iter()));
            assert_eq!(small.parts[0].index_start, large.parts[0].index_start);
            assert_eq!(small.parts[0].index_count, large.parts[0].index_count);
        }
    }

    #[test]
    fn one_full_page_of_base_vertices_still_shares_backing() {
        let mut plan = mesh(LevelVertexLayout::Plain, 1, |_| 0).plan;
        plan.vertices = Pages::MOST as u32 / plan.layout.stride();
        let params = GeometryParams { meshes: GeometryMeshes::Grouped(Arc::from([1])), ..GeometryParams::level() };
        assert!(direct_vertex_groups(&[Some(plan.clone())], &params).is_empty());
        plan.vertices += 1;
        assert_eq!(direct_vertex_groups(&[Some(plan)], &params), [1]);
    }

    #[test]
    fn a_broken_mesh_stays_empty_and_the_others_do_not() {
        let mut meshes = Meshes((0..3).map(|_| mesh(LevelVertexLayout::World, 1, |_| 0)).collect());
        meshes.0[1].fault = Some(MeshFault::Broken("torn".to_owned()));
        let (geometry, notes) = build(&meshes, &GeometryParams::level(), 2);
        assert_eq!(notes, ["mesh 1: torn"]);
        assert_eq!(geometry.meshes.iter().map(|mesh| mesh.pieces.len()).collect::<Vec<_>>(), [1, 0, 1]);
    }

    #[test]
    fn a_mesh_that_cannot_be_read_ends_the_conversion() {
        let mut meshes = Meshes((0..3).map(|_| mesh(LevelVertexLayout::World, 1, |_| 0)).collect());
        meshes.0[0].fault = Some(MeshFault::Broken("torn".to_owned()));
        meshes.0[2].fault = Some(MeshFault::Unread(TagLoadError::Cancelled));
        for threads in [1, 3] {
            let result = build_render_geometry(&meshes, &GeometryParams::level(), threads, &|_| {});
            assert_eq!(result.err(), Some(TagLoadError::Cancelled));
        }
    }

    #[test]
    fn only_the_meshes_asked_for_are_read() {
        let meshes = Meshes((0..3).map(|_| mesh(LevelVertexLayout::World, 1, |_| 0)).collect());
        let params = GeometryParams { meshes: GeometryMeshes::Of(Arc::from([1])), ..GeometryParams::level() };
        let (geometry, _) = build(&meshes, &params, 1);
        assert_eq!(geometry.meshes.iter().map(|mesh| mesh.pieces.len()).collect::<Vec<_>>(), [0, 1, 0]);
    }

    #[test]
    fn a_triangle_with_a_missing_vertex_becomes_a_point() {
        let mut meshes = Meshes(vec![mesh(LevelVertexLayout::World, 2, |_| 0)]);
        meshes.0[0].indices = vec![0, 1, 9, 1, 2, 3];
        let (geometry, _) = build(&meshes, &GeometryParams::level(), 1);
        assert_eq!(geometry.meshes[0].pieces[0].indices.iter().collect::<Vec<_>>(), [0, 0, 0, 1, 2, 3]);
    }

    type DrawnCorner = ([f32; 3], Vec<(u16, f32)>);

    /// The corners of every triangle in drawing order, with the node each
    /// follows.
    fn drawn(mesh: &GeometryMesh) -> Vec<DrawnCorner> {
        let corners = mesh.pieces.iter().flat_map(|piece| {
            let view = piece.view();
            piece.indices.iter().map(move |index| (view.position(index), view.influences(index).collect()))
        });
        corners.collect()
    }

    #[test]
    fn a_mesh_with_too_many_nodes_is_split_in_order() {
        // Ten triangles over twelve nodes; a piece takes five.
        let mut input = mesh(LevelVertexLayout::Skinned, 10, |at| at as u8);
        let links = crate::render_model::CePartLinks { previous: -1, next: 3 };
        input.plan.parts[0].flags.ce_links = links;
        let meshes = Meshes(vec![input]);
        let (whole, _) = build(&meshes, &GeometryParams::model(12, false), 1);
        let (split, _) = build(&meshes, &GeometryParams::model(5, false), 1);
        assert_eq!(whole.meshes[0].pieces.len(), 1);
        assert!(split.meshes[0].pieces.len() > 1);
        assert_eq!(drawn(&whole.meshes[0]), drawn(&split.meshes[0]));
        for piece in &split.meshes[0].pieces {
            assert!(piece.nodes.len() <= 5);
            assert_eq!(&piece.part_numbers[..], [0]);
            assert_eq!(piece.parts[0].flags.ce_links, links);
            assert_eq!((piece.parts[0].index_start, piece.parts[0].index_count), (0, piece.indices.count));
        }
        assert_eq!(whole.meshes[0].bounds, split.meshes[0].bounds);
    }

    #[test]
    fn halo2_lod_scale_follows_a_part_through_palette_splits_and_index_buffer_repacking() {
        let input = mesh(LevelVertexLayout::Skinned, 10, |at| at as u8);
        let mut writer = MeshWriter::new(&input.plan, None);
        for (at, vertex) in input.vertices.iter().enumerate() {
            writer.vertex(at as u32, vertex);
        }
        writer.indices(input.indices);
        writer.halo2_part_lod = vec![Some(0.5)];
        let written = writer.finish(&GeometryParams::model(5, false));
        assert!(written.pieces.len() > 1);
        for piece in written.pieces {
            let part = &piece.draws.parts[0];
            let range = moved(&piece.indices, VertexRange::from(piece.indices.buffer.clone()));
            assert_eq!(range.halo2_part_lod_scale(part.index_start, part.index_count), Some(0.5));
        }
    }

    #[test]
    fn whole_parts_share_a_piece_while_their_nodes_fit() {
        let mut test = mesh(LevelVertexLayout::Skinned, 3, |at| at as u8);
        test.plan.parts = vec![part(0, 3), part(3, 3), part(6, 3)];
        let subpart = |part_index| RenderMeshSubpart { part_index, index_start: part_index * 3, index_count: 3 };
        test.plan.subparts = (0..3).map(subpart).collect();
        test.plan.subpart_lights = vec![0x0001_0007, -1, 0xFFBE_EF02_u32 as i32];
        let (geometry, _) = build(&Meshes(vec![test]), &GeometryParams::model(4, false), 1);
        let [first, second] = &geometry.meshes[0].pieces[..] else { panic!("two pieces") };
        assert_eq!((&first.part_numbers[..], &second.part_numbers[..]), (&[0, 1][..], &[2][..]));
        assert_eq!((&first.nodes[..], &second.nodes[..]), (&[0, 1, 2, 3][..], &[2, 3, 4][..]));
        assert_eq!(&*first.subpart_lights, &[0x0001_0007, -1]);
        assert_eq!(&*second.subpart_lights, &[0xFFBE_EF02_u32 as i32]);
        assert_eq!(second.subparts[0], RenderMeshSubpart { part_index: 0, index_start: 0, index_count: 3 });
    }

    #[test]
    fn parts_are_skinned_through_their_own_node_maps() {
        // Both parts use all four vertices, each by its own map.
        let mut test = mesh(LevelVertexLayout::Skinned, 2, |at| (at % 2) as u8);
        test.indices = vec![0, 1, 2, 1, 2, 3];
        test.plan.parts = vec![part(0, 3), part(3, 3)];
        test.plan.node_maps = vec![Arc::from([5, 6]), Arc::from([8, 9])];
        let (geometry, _) = build(&Meshes(vec![test]), &GeometryParams::model(44, false), 1);
        let nodes: Vec<u16> = drawn(&geometry.meshes[0]).into_iter().map(|(_, influences)| influences[0].0).collect();
        assert_eq!(nodes, [5, 6, 5, 9, 8, 9]);
        assert_eq!(geometry.meshes[0].pieces.len(), 1);
        assert_eq!(geometry.meshes[0].pieces[0].vertex_count, 6);
    }

    #[test]
    fn halo4_palette_splits_preserve_the_original_vertex_on_both_sides() {
        let mut input = mesh(LevelVertexLayout::Halo4Skinned, 2, |at| (at % 2) as u8);
        input.indices = vec![0, 1, 2, 1, 2, 3];
        input.plan.parts = vec![part(0, 3), part(3, 3)];
        input.plan.node_maps = vec![[5, 6].into(), [8, 9].into()];
        input.keep_source = true;
        let meshes = Meshes(vec![input]);
        for (slots, piece_count) in [(2, 2), (4, 1)] {
            let (geometry, _) = build(&meshes, &GeometryParams::model(slots, false), 1);
            let pieces = &geometry.meshes[0].pieces;
            assert_eq!(pieces.len(), piece_count);
            let originals: Vec<_> = pieces.iter().flat_map(|piece| {
                let source = piece.source_vertices.as_ref().unwrap();
                assert_eq!(source.count, 4);
                piece.indices.iter().map(move |corner| source.original(corner as usize).unwrap())
            }).collect();
            assert_eq!(originals, [0, 1, 2, 1, 2, 3]);
        }
    }

    /// The transfer stream follows the vertices through a palette split: each
    /// corner of each piece reads the nine terms of the vertex it was copied
    /// from, 36 bytes a vertex, a vertex shared by both pieces in each.
    #[test]
    fn the_prt_stream_follows_the_copies() {
        let mut input = mesh(LevelVertexLayout::Halo4Skinned, 2, |at| (at % 2) as u8);
        for (at, vertex) in input.vertices.iter_mut().enumerate() {
            vertex.prt = std::array::from_fn(|term| (at * 10 + term) as f32);
        }
        input.plan.streams.push(VertexStream::PrtQuadratic);
        input.indices = vec![0, 1, 2, 1, 2, 3];
        input.plan.parts = vec![part(0, 3), part(3, 3)];
        input.plan.node_maps = vec![[5, 6].into(), [8, 9].into()];
        input.keep_source = true;
        let (geometry, _) = build(&Meshes(vec![input]), &GeometryParams::model(2, false), 1);
        let pieces = &geometry.meshes[0].pieces;
        assert_eq!(pieces.len(), 2, "split by the palette");
        let mut corners = 0;
        for piece in pieces.iter() {
            let source = piece.source_vertices.as_ref().expect("the piece keeps its sources");
            let (_, range) = piece.streams.iter().find(|(stream, _)| *stream == VertexStream::PrtQuadratic).expect("the transfer stream");
            let bytes = range.bytes();
            for corner in piece.indices.iter() {
                let corner = corner as usize;
                let original = source.original(corner).expect("a copied vertex");
                let terms: Vec<f32> = bytes[corner * 36..corner * 36 + 36].as_chunks::<4>().0.iter().map(|real| f32::from_le_bytes(*real)).collect();
                let wanted: Vec<f32> = (0..9).map(|term| (original * 10 + term) as f32).collect();
                assert_eq!(terms, wanted, "corner {corner} is vertex {original}");
                corners += 1;
            }
        }
        assert_eq!(corners, 6);
    }

    #[test]
    fn a_rigid_mesh_follows_its_node_whatever_its_vertices_say() {
        let mut test = mesh(LevelVertexLayout::Skinned, 2, |at| at as u8);
        test.plan.rigid_node = Some(31);
        let (geometry, _) = build(&Meshes(vec![test]), &GeometryParams::model(70, true), 1);
        let piece = &geometry.meshes[0].pieces[0];
        assert_eq!(&piece.nodes[..], [31]);
        assert_eq!(piece.view().influences(3).collect::<Vec<_>>(), [(31, 1.0)]);
    }

    #[test]
    fn vertices_without_weights_get_a_slot_only_where_there_are_some() {
        let weightless = |own_slot| {
            let mut test = mesh(LevelVertexLayout::Halo4Skinned, 1, |at| at as u8);
            test.vertices[1].weights = [0.0; 4];
            let params = GeometryParams::model(70, own_slot);
            let (geometry, _) = build(&Meshes(vec![test, mesh(LevelVertexLayout::Halo4Skinned, 1, |_| 4)]), &params, 1);
            let nodes = |mesh: usize| geometry.meshes[mesh].pieces[0].nodes.to_vec();
            assert!(geometry.meshes[0].pieces[0].view().influences(1).next().is_none());
            [nodes(0), nodes(1)]
        };
        assert_eq!(weightless(true), [vec![0, 2, u16::MAX], vec![4]]);
        assert_eq!(weightless(false), [vec![0, 2], vec![4]]);
    }

    #[test]
    fn constant_streams_are_one_element_for_all_meshes() {
        let mut meshes = Meshes((0..2).map(|_| mesh(LevelVertexLayout::World, 1, |_| 0)).collect());
        for mesh in &mut meshes.0 {
            mesh.plan.streams = vec![VertexStream::Halo2Light, VertexStream::Halo2Bones];
        }
        let (geometry, _) = build(&meshes, &GeometryParams::level(), 1);
        let bones = |mesh: usize| geometry.meshes[mesh].pieces[0].stream(VertexStream::Halo2Bones).unwrap();
        assert_eq!(bones(0).buffer.id(), bones(1).buffer.id());
        assert_eq!(bones(0).len, 32);
        assert_eq!(geometry.meshes[0].pieces[0].streams[0].0, VertexStream::Halo2Light);
    }

    #[test]
    fn rounded_layouts_keep_the_tags_values() {
        let mut test = mesh(LevelVertexLayout::ReachWorld, 1, |_| 0);
        test.plan.texcoord = TexcoordRounding::Half;
        test.plan.streams = vec![VertexStream::ReachLightmapUv];
        test.vertices[1].normal = [0.6, 0.0, 0.8];
        test.vertices[1].lightmap_texcoord = [0.123_456, 0.654_321];
        let (geometry, _) = build(&Meshes(vec![test]), &GeometryParams::level(), 1);
        let view = geometry.meshes[0].pieces[0].view();
        assert_eq!(view.normal(1), [0.6, 0.0, 0.8]);
        assert_eq!(view.texcoord(1), [0.1, 0.3]);
        assert_eq!(view.lightmap_texcoord(1), [0.123_456, 0.654_321]);
    }

    #[test]
    fn a_vertex_is_repaired_as_the_game_does() {
        let repair = VertexRepair::of(GameId::Halo3).unwrap();
        let mut vertex = VertexIn {
            position: [1.0, 2_000_000.0, -3.0],
            normal: [0.0, 0.0, 1.0001],
            binormal: [0.0; 3],
            tangent: [f32::NAN, 0.0, 1.0],
            texcoord: [75_288.0, 0.5],
            lightmap_texcoord: [f32::INFINITY, 0.5],
            weights: [1.2, -0.1, f32::NAN, 0.25],
            ..VertexIn::default()
        };
        repair.apply(&mut vertex);
        assert_eq!(vertex.position, [1.0, f32::from_bits(0x4974_23fe), -3.0]);
        assert_eq!(vertex.normal, [0.0, 0.0, 1.0001], "near enough to 1");
        assert_eq!(vertex.binormal, [0.0, 1.0, 0.0]);
        assert_eq!(vertex.tangent, [-1.0, 0.0, 0.0]);
        assert_eq!(vertex.texcoord, [65_536.0, 0.5]);
        assert_eq!(vertex.lightmap_texcoord, [0.0; 2]);
        assert_eq!(vertex.weights, [1.0, 0.0, 0.0, 0.25]);

        vertex.normal = [0.0, 0.0, 1.001];
        repair.apply(&mut vertex);
        assert_eq!(vertex.normal, [0.0, 0.0, 1.0]);
    }

    #[test]
    fn halo2_weights_are_bytes_and_the_first_is_the_rest() {
        assert_eq!(halo2_weights([1.0, 0.0, 0.0, 0.0]), [1.0, 0.0, 0.0, 0.0]);
        // 63.75 and 31.875 round to 64 and 32, whatever the first one says.
        assert_eq!(halo2_weights([0.5, 0.25, 0.125, 0.0]), [159.0, 64.0, 32.0, 0.0].map(|byte| byte / 255.0));
        // 127.5 goes to the even byte.
        assert_eq!(halo2_weights([0.5, 0.5, 0.0, 0.0]), [127.0, 128.0, 0.0, 0.0].map(|byte| byte / 255.0));
        assert_eq!(halo2_light_color([1.0, 0.999, -1.0]), [1.0, 254.0 / 255.0, 0.0]);
    }

    #[test]
    fn halo2_shader_lod_uses_the_authored_part_span_and_base_uv_bounds() {
        let vertices = [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [3.0, 4.0, 0.0, 0.3, 0.4],
            [6.0, 8.0, 0.0, 2.0, 2.0],
        ];
        let [x, y, z, ..] = halo2_lod_extent(vertices.into_iter());
        let section = halo2_half_diagonal([x, y, z]);
        assert_eq!(section, 5.0);
        assert_eq!(halo2_part_lod_scale(&vertices, &[0, 1, u16::MAX, 1], section), Some(1.0));
        assert_eq!(halo2_part_lod_scale(&vertices, &[0, 2], section), Some(1.0));
        assert_eq!(halo2_part_lod_scale(&vertices, &[0, 1], 10.0), Some(0.5));
        let degenerate = halo2_part_lod_scale(&vertices, &[1, 1], section).unwrap();
        assert!((degenerate - 2000.0).abs() < 0.001);
        assert_eq!(halo2_part_lod_scale(&vertices, &[], section), None);
        assert_eq!(halo2_half_diagonal([1000.0, 0.0, 0.0]), 100.0);
    }

    #[test]
    fn transfer_terms_are_the_mean_of_the_channels() {
        let bytes = |values: &[f32]| values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>();
        // Two vertices of one term each.
        let ambient = bytes(&[0.1, 0.2, 0.3, 1.0, 2.0, 3.0]);
        assert_eq!(transfer_terms(Transfer::Ambient, &ambient, 1, false)[0], 2.0);
        assert_eq!(transfer_terms(Transfer::Ambient, &ambient, 1, true)[0], 1.0);
        // Four terms of red, of green, of blue.
        let linear = bytes(&[0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.0]);
        assert_eq!(transfer_terms(Transfer::Linear, &linear, 0, false), [0.5, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn weightless_influences_go_behind_the_others() {
        let mut vertex =
            VertexIn { nodes: [4, 5, 6, 7], weights: [0.0, 0.75, 0.0, 0.25], ..VertexIn::default() };
        weighted_first(&mut vertex);
        assert_eq!((vertex.nodes, vertex.weights), ([5, 7, 0, 0], [0.75, 0.25, 0.0, 0.0]));
        through_node_map(&mut vertex, &[9, 8, 7, 6, 5, 40]);
        assert_eq!(vertex.nodes, [40, 7, 0, 0], "7 is outside the map");
    }

    /// A vertex read through its block's columns is the one its element holds,
    /// also where the schema types the node bytes otherwise.
    #[test]
    fn columns_give_what_the_elements_hold() {
        use crate::TagFile;
        for game in ["halo3_mcc", "halo4_mcc"] {
            let node = |node: u8| match game {
                "halo3_mcc" => TagFieldData::CharInteger(node as i8),
                _ => TagFieldData::ByteInteger(node),
            };
            let mut tag = TagFile::new(crate::test_kits::definition(&format!("{game}/render_model.json"))).expect("a tag");
            {
                let mut root = tag.root_mut();
                let mut meshes = root.field_path_mut("render geometry/per mesh temporary").expect("the block");
                let mut meshes = meshes.as_block_mut().expect("a block");
                meshes.add_element();
                let mut mesh = meshes.element_mut(0).expect("the mesh");
                let mut vertices = mesh.field_mut("raw vertices").expect("the vertices");
                let mut vertices = vertices.as_block_mut().expect("a block");
                for number in 0..3u8 {
                    vertices.add_element();
                    let mut vertex = vertices.element_mut(usize::from(number)).expect("the vertex");
                    let at = f32::from(number);
                    for (name, value) in [("position", 1.5), ("normal", 2.5), ("tangent", 3.5), ("vertex color", 4.5)] {
                        let point = RealPoint3d { x: at, y: value, z: -value };
                        vertex.field_mut(name).expect(name).set(TagFieldData::RealPoint3d(point)).expect(name);
                    }
                    let texcoord = TagFieldData::RealPoint2d(RealPoint2d { x: at, y: 0.25 });
                    vertex.field_mut("texcoord").expect("texcoord").set(texcoord).expect("texcoord");
                    for place in 0..4u8 {
                        let weight = TagFieldData::Real(at + f32::from(place) * 0.25);
                        for (array, name, value) in
                            [("node indices", "node index", node(200 + place)), ("node weights", "node weight", weight)]
                        {
                            let mut array = vertex.field_mut(array).expect(array);
                            let mut array = array.as_array_mut().expect("an array");
                            let mut element = array.element_mut(usize::from(place)).expect("the element");
                            element.field_mut(name).expect(name).set(value).expect(name);
                        }
                    }
                }
            }
            let root = tag.root();
            let block = root.field_path("render geometry/per mesh temporary[0]/raw vertices").and_then(|field| field.as_block());
            let block = block.expect("the vertices");
            let rows = Rows::of(block);
            let vertices = Gen3VertexRows::new(&rows, true);
            assert!(vertices.reader.columns[..Gen3VertexFields::TEXCOORD1].iter().all(Option::is_some), "{game}");
            assert_eq!(vertices.has_second_texcoord(), game == "halo4_mcc");
            let plan = block.plan::<Gen3VertexFields>();
            for (row, element) in block.iter().enumerate() {
                let vertex = vertices.vertex(row);
                let of_element = gen3_vertex(Row::Element { element, plan: &plan }, true);
                assert_eq!(format!("{vertex:?}"), format!("{of_element:?}"), "{game}");
                assert_eq!(vertex.position, [row as f32, 1.5, -1.5]);
                assert_eq!(vertex.nodes, [200, 201, 202, 203]);
                assert_eq!(vertex.weights[1], row as f32 + 0.25);
            }
        }
    }

    /// Every mesh of some kit models against the parser the exporters use:
    /// the same triangles, and the same vertices where the game repairs none.
    #[test]
    fn kit_models_read_as_the_exporters_read_them() {
        use crate::render_model::RenderModel;
        let models: [(GameId, &[&str]); 3] = [
            (GameId::Halo3, &["objects/characters/masterchief/masterchief.render_model"]),
            (GameId::HaloReach, &["objects/characters/elite/elite.render_model"]),
            (GameId::Halo4, &["objects/characters/storm_masterchief/storm_masterchief.render_model"]),
        ];
        for (game, files) in models {
            let Some(tags) = crate::test_kits::game_kit_tags(game) else { continue };
            for file in files {
                let path = tags.join(file);
                if !path.is_file() {
                    eprintln!("skipping: no {}", path.display());
                    continue;
                }
                let tag = crate::TagFile::read(&path).expect("tag");
                let expected = RenderModel::derive_render_meshes(&tag).expect("meshes");
                let payload = |_: &TagDataAt| -> Result<TagBytes, TagLoadError> { panic!("the tag was read whole") };
                let params = GeometryParams::model(255, false);
                let reader = gen3_mesh_reader(tag.root(), "render geometry", game, &params, &payload).expect("geometry");
                let geometry = build_render_geometry(&*reader, &params, 4, &|text| panic!("{text}")).expect("built");
                assert_eq!(geometry.meshes.len(), expected.len());
                for (made, expected) in geometry.meshes.iter().zip(&expected) {
                    if expected.vertices.is_empty() {
                        assert!(made.pieces.is_empty());
                        continue;
                    }
                    let [piece] = &made.pieces[..] else { panic!("{file}: one piece holds 255 nodes") };
                    assert_eq!(piece.indices.iter().collect::<Vec<_>>(), expected.indices, "{file}");
                    let ranges = |parts: &[RenderMeshPart]| -> Vec<_> {
                        parts.iter().map(|part| (part.material_index, part.index_start, part.index_count)).collect()
                    };
                    assert_eq!(ranges(&piece.parts), ranges(&expected.parts), "{file}");
                    assert_eq!(piece.subparts[..], expected.subparts[..], "{file}");
                    for (at, vertex) in expected.vertices.iter().enumerate() {
                        let view = piece.view();
                        assert_eq!(view.position(at as u32), vertex.position.to_array(), "{file}");
                        // Bytes hold no weight as small as this.
                        if vertex.node_weights[0] > 0.0 && vertex.node_weights[0] < 0.01 {
                            continue;
                        }
                        let node = view.influences(at as u32).next().map(|(node, _)| node);
                        let weighted = vertex.node_weights[0] > 0.0;
                        assert_eq!(node, weighted.then_some(u16::from(vertex.node_indices[0])), "{file}");
                    }
                }
            }
        }
    }
}
