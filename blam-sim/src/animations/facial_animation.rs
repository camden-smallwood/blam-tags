//! Halo 4 and H2A MCC PCA facial animation (`pca_animation`). A clip supplies a row of
//! signed coefficients per animation frame. Each coefficient weights a shape
//! containing one position/tension and normal/stretch delta per mesh vertex.
//! The renderer applies these in original vertex order, before skinning.
//! H2A `0x14062A7A0` resolves the model; `0x14062A8F0` packs declaration 49
//! from 40-byte vertices and copies coefficients in frame-major order.

use std::collections::{BTreeMap, HashMap};
use std::mem::size_of;
use std::sync::Arc;

use blam_tags::{TagKey, TagLoadError, TagStruct};
use blam_tags::math::floating_point_tools::{f32_to_half, half_to_f32};

use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

const RESOURCES_GENERATED: i64 = 2;
const MAX_TRACK_WEIGHTS: usize = 32;
const SHAPES_PER_PASS: usize = 16;
const PACKED_VERTEX_BYTES: usize = 16;
const PACKED_DECLARATION: i64 = 49;

/// Resolve a render mesh's PCA row. A valid clone uses its source mesh
/// (`0x140C7B240` reads the `clone index` at mesh +108); otherwise use its own.
pub fn facial_mesh_row<'a>(
    pca: &TagStruct<'a>,
    mesh_index: usize,
    clone_index: Option<usize>,
    mesh_count: usize,
) -> Option<TagStruct<'a>> {
    let index = clone_index.filter(|&index| index < mesh_count).unwrap_or(mesh_index);
    if index >= mesh_count {
        return None;
    }
    pca.field("mesh data")?.as_block()?.iter().find(|mesh| mesh.index("render mesh index") == Some(index))
}

/// A coefficient and its shape index in the vertex buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FacialWeight {
    pub shape: usize,
    pub weight: f32,
}

/// One mesh's facial track for a named animation.
#[derive(Debug)]
pub struct FacialTrack {
    first_shape: usize,
    frame_count: usize,
    coefficients_per_frame: usize,
    coefficients: Vec<f32>,
}

impl FacialTrack {
    /// Resolve a clip from its resolved graph owner's PCA tag. The caller must
    /// already have matched that tag's `RenderModel` to the current model.
    ///
    /// A saved authoring tag carries one `Coefficients` blob per frame. For a
    /// generated tag, accept the resolved coefficient resource's **data
    /// payload** or use its inline `Coefficients` data when available.
    pub fn read(pca: &TagStruct<'_>, mesh: &TagStruct<'_>, clip: &str, resource: Option<&[u8]>) -> Option<Self> {
        if clip.is_empty() {
            return None;
        }
        let animations = mesh.field("animations")?.as_block()?;
        let animation = animations.iter().find(|animation| animation.string_id("Name") == clip)?;
        Self::read_row(pca, &animation, resource)
    }

    fn read_row(pca: &TagStruct<'_>, animation: &TagStruct<'_>, resource: Option<&[u8]>) -> Option<Self> {
        let frame_count = animation.index("Count").filter(|&count| count != 0)?;
        let coefficients_per_frame = animation.index("PCA coefficient Count").filter(|&count| count != 0)?;
        let first_shape = animation.index("PCA Shape Offset")?;
        let row_size = coefficients_per_frame.checked_mul(4)?;
        let data_size = frame_count.checked_mul(row_size)?;
        let mut coefficients = Vec::new();

        if pca.int("pcaFlags") & RESOURCES_GENERATED != 0 {
            let data = match resource {
                Some(data) => data,
                None => coefficient_payload(animation, data_size)?,
            };
            read_coefficients(data.get(..data_size)?, &mut coefficients)?;
        } else {
            let first_frame = animation.index("Offset")?;
            let end_frame = first_frame.checked_add(frame_count)?;
            let frames = pca.field("frame data")?.as_block()?;
            if end_frame > frames.len() {
                return None;
            }
            for frame in first_frame..end_frame {
                let data = frames.element(frame)?.field("Coefficients")?.as_data()?;
                read_coefficients(data.get(..row_size)?, &mut coefficients)?;
            }
        }
        first_shape.checked_add(coefficients_per_frame)?;
        Some(Self { first_shape, frame_count, coefficients_per_frame, coefficients })
    }

    /// Sample an isolated clip into Sapien's shape order. `frame` is the
    /// graph's (already advanced) floating-point frame; `wrap_end` controls
    /// whether the high endpoint of the final frame is frame zero.
    /// The layer weight is split before the native per-endpoint epsilon test.
    /// An empty result means neither endpoint was submitted.
    pub fn sample(&self, frame: f32, layer_weight: f32, wrap_end: bool) -> Vec<FacialWeight> {
        if !frame.is_finite() || frame < 0.0 || !layer_weight.is_finite() {
            return Vec::new();
        }
        let whole = frame.floor();
        let last = self.frame_count - 1;
        let low = (whole as usize).min(last);
        let mut fraction = frame - whole;
        let high = if low < last {
            low + 1
        } else if wrap_end {
            0
        } else {
            fraction = 0.0;
            last
        };

        let low_weight = (1.0 - fraction) * layer_weight;
        let high_weight = fraction * layer_weight;
        self.sample_frames(low, low_weight, high, high_weight)
    }

    /// Sample a directly selected frame (`0x1406A22F0`), clamped to this
    /// track's endpoints without interpolation or wrapping.
    pub fn sample_indexed(&self, frame: i32, layer_weight: f32) -> Vec<FacialWeight> {
        if !layer_weight.is_finite() {
            return Vec::new();
        }
        let frame = (frame.max(0) as usize).min(self.frame_count - 1);
        self.sample_frames(frame, layer_weight, frame, 0.0)
    }

    /// The endpoints already selected by the animation clock, including
    /// nonzero loop targets and interpolation across the wrap.
    pub fn sample_between(&self, low: u16, high: u16, share: f32, layer_weight: f32) -> Vec<FacialWeight> {
        if !share.is_finite() || !layer_weight.is_finite() {
            return Vec::new();
        }
        let last = self.frame_count - 1;
        let low = usize::from(low).min(last);
        let high = usize::from(high).min(last);
        if low == high {
            return self.sample_frames(low, layer_weight, low, 0.0);
        }
        let share = share.clamp(0.0, 1.0);
        self.sample_frames(low, (1.0 - share) * layer_weight, high, share * layer_weight)
    }

    fn sample_frames(&self, low: usize, low_weight: f32, high: usize, high_weight: f32) -> Vec<FacialWeight> {
        let use_low = low_weight.abs() >= 0.0001;
        let use_high = high_weight.abs() >= 0.0001;
        if !use_low && !use_high {
            return Vec::new();
        }

        let low = low * self.coefficients_per_frame;
        let high = high * self.coefficients_per_frame;
        (0..self.coefficients_per_frame.min(MAX_TRACK_WEIGHTS))
            .map(|coefficient| {
                let mut weight = 0.0;
                if use_low {
                    weight = self.coefficients[low + coefficient] * low_weight;
                }
                if use_high {
                    weight += self.coefficients[high + coefficient] * high_weight;
                }
                FacialWeight { shape: self.first_shape + coefficient, weight }
            })
            .collect()
    }
}

fn coefficient_payload<'a>(animation: &TagStruct<'a>, expected: usize) -> Option<&'a [u8]> {
    let resource = animation.field("CoefficientResource")?.as_resource()?;
    if let Some(coefficients) = resource.as_struct().and_then(|root| root.field("Coefficients")).and_then(|data| data.as_data())
        && coefficients.len() >= expected
    {
        return Some(coefficients);
    }
    // An exploded resource can carry its bytes in tgdt rather than tgda.
    // Accept the whole coefficient payload, not the control header.
    let payload = resource.exploded_payload()?;
    let data = if resource.xsync_state().is_some() {
        payload
    } else {
        payload.get(resource.definition().struct_definition().size()..)?
    };
    (data.len() == expected).then_some(data)
}

/// One versioned PCA tag, baked once. Render-mesh indices are resolved against
/// its own RenderModel; a caller must match that model before using a track.
#[derive(Debug)]
pub(crate) struct FacialModel {
    pub(crate) render: TagKey,
    meshes: BTreeMap<usize, RenderFacialMesh>,
}

#[derive(Debug)]
struct RenderFacialMesh {
    source: Arc<FacialMesh>,
    position_scale: [f32; 3],
}

#[derive(Debug)]
struct FacialMesh {
    shapes: Arc<FacialShapes>,
    tracks: HashMap<String, Arc<FacialTrack>>,
}

/// Prepared tracks for one resolved animation. Safe to sample on any thread;
/// no graph, store, or tag handle is needed.
#[derive(Debug)]
pub struct FacialClip {
    meshes: Box<[FacialClipMesh]>,
}

#[derive(Debug)]
struct FacialClipMesh {
    mesh_index: usize,
    shapes: Arc<FacialShapes>,
    track: Arc<FacialTrack>,
    position_scale: [f32; 3],
}

/// A morph stream for the active render mesh in original vertex order.
#[derive(Debug, Clone)]
pub struct FacialSample {
    pub mesh_index: usize,
    pub shapes: Arc<FacialShapes>,
    pub weights: Vec<FacialWeight>,
    /// Scale for an already-decompressed base position. If applying the
    /// morph before decompression, pass `[1.0; 3]` to `FacialMorph::apply`.
    pub position_scale: [f32; 3],
}

impl FacialSample {
    /// Resolve one original vertex before skinning. Geometry supplies the
    /// original vertex index and the position-decompression scale at apply.
    pub fn morph(&self, original_vertex: usize) -> Option<FacialMorph> {
        self.shapes.morph(original_vertex, &self.weights)
    }
}

impl PartialEq for FacialSample {
    fn eq(&self, other: &Self) -> bool {
        self.mesh_index == other.mesh_index && Arc::ptr_eq(&self.shapes, &other.shapes)
            && self.weights == other.weights && self.position_scale == other.position_scale
    }
}

pub(crate) fn combine_samples(standing: &mut Vec<FacialSample>, submitted: Vec<FacialSample>) {
    for sample in submitted {
        match standing.binary_search_by_key(&sample.mesh_index, |row| row.mesh_index) {
            Err(index) => standing.insert(index, sample),
            Ok(index) => {
                let kept = &mut standing[index];
                // Halo 4 Sapien 0x14063D690 resets a mesh's blend set when
                // a layer selects a different PCA tag.
                if !Arc::ptr_eq(&kept.shapes, &sample.shapes) {
                    *kept = sample;
                    continue;
                }
                for added in sample.weights {
                    if let Some(weight) = kept.weights.iter_mut().find(|weight| weight.shape == added.shape) {
                        weight.weight += added.weight;
                    } else if kept.weights.len() < MAX_TRACK_WEIGHTS {
                        kept.weights.push(added);
                    }
                }
            }
        }
    }
}

/// The meshes of a render model that an animation graph has facial tracks for.
/// No clip of the graph moves the face of another mesh.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FacialMeshes {
    pub render: TagKey,
    /// Ascending.
    pub meshes: Arc<[usize]>,
}

impl FacialMeshes {
    pub fn contains(&self, mesh: usize) -> bool {
        self.meshes.binary_search(&mesh).is_ok()
    }
}

impl FacialModel {
    pub(crate) fn mesh_indices(&self) -> impl Iterator<Item = usize> {
        self.meshes.keys().copied()
    }

    pub(crate) fn clip(&self, name: &str) -> Option<Arc<FacialClip>> {
        let meshes: Box<[_]> = self.meshes.iter().filter_map(|(&mesh_index, mesh)| {
            Some(FacialClipMesh {
                mesh_index, shapes: Arc::clone(&mesh.source.shapes),
                track: Arc::clone(mesh.source.tracks.get(name)?),
                position_scale: mesh.position_scale,
            })
        }).collect();
        (!meshes.is_empty()).then(|| Arc::new(FacialClip { meshes }))
    }
}

impl FacialClip {
    pub fn sample(&self, frame: f32, weight: f32, wrap_end: bool) -> Vec<FacialSample> {
        self.reduce(|track| track.sample(frame, weight, wrap_end))
    }

    pub fn sample_indexed(&self, frame: i32, weight: f32) -> Vec<FacialSample> {
        self.reduce(|track| track.sample_indexed(frame, weight))
    }

    pub(crate) fn sample_between(&self, frames: (u16, u16, f32), weight: f32) -> Vec<FacialSample> {
        self.reduce(|track| track.sample_between(frames.0, frames.1, frames.2, weight))
    }

    fn reduce(&self, sample: impl Fn(&FacialTrack) -> Vec<FacialWeight>) -> Vec<FacialSample> {
        self.meshes.iter().filter_map(|mesh| {
            let weights = sample(&mesh.track);
            (!weights.is_empty()).then(|| FacialSample {
                mesh_index: mesh.mesh_index, shapes: Arc::clone(&mesh.shapes), weights, position_scale: mesh.position_scale,
            })
        }).collect()
    }
}

impl RuntimeTag for FacialModel {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let render = root.reference("RenderModel").filter(|tag| tag.group == u32::from_be_bytes(*b"mode")).ok_or(TagLoadError::NoReference)?;
        let model = cx.tag(render)?;
        let render = crate::tag_files::Tags::key(cx, render)?;
        let model = model.root();
        let geometry = model.descend("render geometry").ok_or_else(|| TagLoadError::NotUsable {
            file: render.name.as_str().to_owned(), why: "the PCA render model has no geometry".into(),
        })?;
        let render_meshes = geometry.field("meshes").and_then(|field| field.as_block()).ok_or(TagLoadError::NoReference)?;
        let generated = root.int("pcaFlags") & RESOURCES_GENERATED != 0;
        let buffers = if generated { PackedBuffers::read(&root) } else { None };
        let bounds = blam_tags::geometry::read_compression_bounds(&model);
        let mut source = HashMap::new();
        let mut meshes = BTreeMap::new();
        for (mesh_index, mesh) in render_meshes.iter().enumerate() {
            // `pca mesh index` is a runtime ordinal into PCA Mesh Indices,
            // rebuilt by 0x140969AA0. It is not a render-mesh index.
            let clone_index = mesh.index("clone index").filter(|&index| index < render_meshes.len());
            let selected = clone_index.unwrap_or(mesh_index);
            let row = source.entry(selected).or_insert_with(|| {
                let row = facial_mesh_row(&root, mesh_index, clone_index, render_meshes.len())?;
                let shapes = if generated {
                    let index = row.index("vertex buffer index")?;
                    FacialShapes::from_packed(&row, buffers.as_ref()?.vertices(index)?)?
                } else {
                    FacialShapes::from_imported(&row)?
                };
                let mut tracks = HashMap::new();
                for animation in row.elements("animations") {
                    let name = animation.string_id("Name");
                    if name.is_empty() || tracks.contains_key(name) {
                        continue;
                    }
                    if let Some(track) = FacialTrack::read_row(&root, &animation, None)
                        && track.first_shape + track.coefficients_per_frame <= shapes.shape_count()
                    {
                        tracks.insert(name.to_owned(), Arc::new(track));
                    }
                }
                (!tracks.is_empty()).then(|| Arc::new(FacialMesh { shapes: Arc::new(shapes), tracks }))
            });
            if let Some(row) = row {
                let bounds = bounds.for_mesh(&mesh);
                let position_scale = if bounds.pos_compressed {
                    [bounds.px_max - bounds.px_min, bounds.py_max - bounds.py_min, bounds.pz_max - bounds.pz_min]
                } else {
                    [1.0; 3]
                };
                meshes.insert(mesh_index, RenderFacialMesh { source: Arc::clone(row), position_scale });
            }
        }
        if generated && buffers.is_none() {
            cx.note("PCA api resource does not expose a valid PC vertex payload");
        }
        Ok(Self { render, meshes })
    }

    fn heap_bytes(&self) -> usize {
        let mut seen = std::collections::HashSet::new();
        self.meshes.values().map(|mesh| &mesh.source).filter(|mesh| seen.insert(Arc::as_ptr(mesh))).map(|mesh| {
            size_of::<FacialMesh>() + mesh.shapes.records.capacity() * size_of::<[u16; 8]>()
                + mesh.tracks.iter().map(|(name, track)| name.capacity() + track.coefficients.capacity() * size_of::<f32>()).sum::<usize>()
        }).sum()
    }
}

struct PackedBuffers<'a> {
    data: &'a [u8],
    ranges: Vec<Option<std::ops::Range<usize>>>,
}

impl<'a> PackedBuffers<'a> {
    fn read(pca: &TagStruct<'a>) -> Option<Self> {
        let resource = pca.field("api resource")?.as_resource()?;
        let root = resource.as_struct()?;
        let pc = root.field("pc vertex buffers")?.as_block()?;
        // A mixed resource needs the backend's per-buffer addresses. The
        // PC-only exploded payload can be split from its descriptor sizes.
        if ["pc index buffers", "xenon vertex buffers", "xenon index buffers"].iter().any(|name| {
            root.field(name).and_then(|field| field.as_block()).is_some_and(|block| !block.is_empty())
        }) {
            return None;
        }
        let data = resource.exploded_payload()?.get(resource.definition().struct_definition().size()..)?;
        let mut start = 0usize;
        let mut ranges = Vec::with_capacity(pc.len());
        for buffer in pc.iter() {
            let stride = buffer.index("stride")?;
            let count = buffer.index("count")?;
            let end = start.checked_add(stride.checked_mul(count)?)?;
            data.get(start..end)?;
            let facial = buffer.int("declaration type") == PACKED_DECLARATION && stride == PACKED_VERTEX_BYTES && count != 0;
            ranges.push(facial.then_some(start..end));
            start = end;
        }
        (start == data.len()).then_some(Self { data, ranges })
    }

    fn vertices(&self, index: usize) -> Option<&[u8]> {
        self.data.get(self.ranges.get(index)?.clone()?)
    }
}

fn read_coefficients(bytes: &[u8], coefficients: &mut Vec<f32>) -> Option<()> {
    for &bytes in bytes.as_chunks::<4>().0 {
        let coefficient = f32::from_le_bytes(bytes);
        if !coefficient.is_finite() {
            return None;
        }
        coefficients.push(coefficient);
    }
    Some(())
}

/// One mesh's packed PCA shapes in shape-major order.
#[derive(Debug)]
pub struct FacialShapes {
    vertices_per_shape: usize,
    scale: [f32; 8],
    offset: [f32; 8],
    records: Vec<[u16; 8]>,
}

impl FacialShapes {
    /// Reproduce Sapien's authoring-tag bake for one PCA mesh row. It computes
    /// a shared range for all shape vertices, then packs declaration 49.
    pub fn from_imported(mesh: &TagStruct<'_>) -> Option<Self> {
        let vertices_per_shape = mesh.index("vertices per shape").filter(|&count| count != 0)?;
        let raw = mesh.field("raw blendshape verts")?.as_block()?;
        if raw.is_empty() || raw.len() % vertices_per_shape != 0 {
            return None;
        }

        let mut offset = [f32::MAX; 8];
        let mut max = [-f32::MAX; 8];
        for vertex in raw.iter() {
            for (component, value) in raw_vertex(&vertex).into_iter().enumerate() {
                if !value.is_finite() {
                    return None;
                }
                offset[component] = offset[component].min(value);
                max[component] = max[component].max(value);
            }
        }
        let scale = std::array::from_fn(|i| max[i] - offset[i]);
        let records = raw
            .iter()
            .map(|vertex| {
                let values = raw_vertex(&vertex);
                std::array::from_fn(|i| {
                    // MCC's max-with-zero also maps a constant channel's
                    // 0 / 0 to zero. Its offset carries the channel's value.
                    let unit = if scale[i] == 0.0 { 0.0 } else { ((values[i] - offset[i]) / scale[i]).clamp(0.0, 1.0) };
                    (unit * 65535.0).floor() as u16
                })
            })
            .collect();
        Some(Self { vertices_per_shape, scale, offset, records })
    }

    /// Read declaration-49 bytes from the selected PC vertex resource. Pass
    /// only the bytes of this row's `vertex buffer index`, without a header.
    pub fn from_packed(mesh: &TagStruct<'_>, vertices: &[u8]) -> Option<Self> {
        let vertices_per_shape = mesh.index("vertices per shape").filter(|&count| count != 0)?;
        let (vertices, tail) = vertices.as_chunks::<PACKED_VERTEX_BYTES>();
        if vertices.is_empty() || !tail.is_empty() || !vertices.len().is_multiple_of(vertices_per_shape) {
            return None;
        }
        let record = |bytes: &[u8; PACKED_VERTEX_BYTES]| std::array::from_fn(|i| u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]));
        let scale = mesh_channels(mesh, "position scale", "tension scale", "normal scale", "stretch scale");
        let offset = mesh_channels(mesh, "position offset", "tension offset", "normal offset", "stretch offset");
        let records = vertices.iter().map(record).collect();
        Some(Self { vertices_per_shape, scale, offset, records })
    }

    pub fn vertices_per_shape(&self) -> usize {
        self.vertices_per_shape
    }

    pub fn shape_count(&self) -> usize {
        self.records.len() / self.vertices_per_shape
    }

    /// Generate the D3D11 morph stream for an original mesh vertex. Weights
    /// are consumed in draw order, skipping zeros, with a binary16 round
    /// trip after each pass of up to 16 nonzero contributions.
    pub fn morph(&self, vertex: usize, weights: &[FacialWeight]) -> Option<FacialMorph> {
        if vertex >= self.vertices_per_shape {
            return None;
        }
        let mut accumulated = [0.0; 8];
        let mut pass_count = 0;
        for entry in weights.iter().filter(|entry| entry.weight != 0.0) {
            let index = entry.shape.checked_mul(self.vertices_per_shape)?.checked_add(vertex)?;
            let record = self.records.get(index)?;
            for (i, value) in accumulated.iter_mut().enumerate() {
                let unit = f32::from(record[i]) / 65535.0;
                let delta = unit * self.scale[i] + self.offset[i];
                *value += delta * entry.weight;
            }
            pass_count += 1;
            if pass_count == SHAPES_PER_PASS {
                accumulated = accumulated.map(round_to_half);
                pass_count = 0;
            }
        }
        let [x, y, z, tension, i, j, k, stretch] = accumulated.map(round_to_half);
        Some(FacialMorph { position: [x, y, z], normal: [i, j, k], tension, stretch })
    }
}

fn round_to_half(value: f32) -> f32 {
    half_to_f32(f32_to_half(value))
}

fn raw_vertex(vertex: &TagStruct<'_>) -> [f32; 8] {
    let [x, y, z] = vertex.read_vec3("position").to_array();
    let [i, j, k] = vertex.read_vec3("normal").to_array();
    let [red, _, blue, _] = vertex.argb("tension and ambient occlusion");
    [x, y, z, blue, i, j, k, red]
}

fn mesh_channels(mesh: &TagStruct<'_>, position: &str, tension: &str, normal: &str, stretch: &str) -> [f32; 8] {
    let [x, y, z] = mesh.read_vec3(position).to_array();
    let [i, j, k] = mesh.read_vec3(normal).to_array();
    [x, y, z, mesh.real(tension), i, j, k, mesh.real(stretch)]
}

/// D3D11 `POSITION1` / `NORMAL1` output, before it is added to the base mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FacialMorph {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub tension: f32,
    pub stretch: f32,
}

impl FacialMorph {
    /// Apply to object-space vertices before skinning and return the vertex
    /// color produced by the blendshape deformer. Pass the mesh's position
    /// decompression scale when the base position is already decompressed, or
    /// `[1.0; 3]` when applying in vertex-shader input space.
    pub fn apply(
        self,
        position: &mut [f32; 3],
        normal: &mut [f32; 3],
        tangent: &mut [f32; 3],
        position_scale: [f32; 3],
    ) -> [f32; 4] {
        for axis in 0..3 {
            position[axis] += self.position[axis] * position_scale[axis];
            normal[axis] += self.normal[axis];
        }
        let normal_squared = normal.iter().map(|n| n * n).sum::<f32>();
        if normal_squared > 0.0 {
            let projection = normal.iter().zip(tangent.iter()).map(|(n, t)| n * t).sum::<f32>() / normal_squared;
            for axis in 0..3 {
                tangent[axis] -= normal[axis] * projection;
            }
        }
        [1.0 - self.tension, 1.0, 1.0 - self.stretch, 1.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_mcc_layouts_bind_the_signed_frame_to_declaration_49() {
        use blam_tags::{TagFieldData, TagFile};
        use blam_tags::game::GameId;

        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let path = blam_tags::test_kits::definitions_root().join(game.as_str()).join("pca_animation.json");
            let mut tag = TagFile::new(path).unwrap();
            for block in ["mesh data", "mesh data[0]/animations", "frame data"] {
                tag.root_mut().field_path_mut(block).unwrap().as_block_mut().unwrap().add_element();
            }
            for field in ["vertices per shape", "animations[0]/Count", "animations[0]/PCA coefficient Count"] {
                tag.root_mut().field_path_mut(&format!("mesh data[0]/{field}")).unwrap().set(TagFieldData::LongInteger(1)).unwrap();
            }
            tag.root_mut().field_path_mut("frame data[0]/Coefficients").unwrap()
                .set(TagFieldData::Data((-0.5f32).to_le_bytes().to_vec())).unwrap();
            tag.root_mut().field_path_mut("mesh data[0]/stretch scale").unwrap().set(TagFieldData::Real(2.0)).unwrap();
            let root = tag.root();
            let mesh = facial_mesh_row(&root, 0, None, 1).unwrap();
            let track = FacialTrack::read_row(&root, &mesh.elements("animations")[0], None).unwrap();
            let mut bytes = [0; PACKED_VERTEX_BYTES];
            bytes[14..].copy_from_slice(&u16::MAX.to_le_bytes());
            let shapes = FacialShapes::from_packed(&mesh, &bytes).unwrap();
            let morph = shapes.morph(0, &track.sample_indexed(0, 1.0)).unwrap();
            assert_eq!(morph.stretch, -1.0, "{game:?}");
            assert!(FacialShapes::from_packed(&mesh, &bytes[..15]).is_none());
        }
    }

    #[test]
    fn kit_halo4_imported_tracks_drive_the_resolved_mesh() {
        let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::Halo4) else { return };
        let name = r"cinematics\cin_m083_encryption_a\objects\cin_m083_encryption_a_000\male_scientist02";
        let face = kit.tags().runtime::<FacialModel>((b"pcaa", name), &()).expect("cinematic facial model");
        assert!(!face.meshes.is_empty(), "the imported tracks must match at least one render mesh");
        let mut moved = false;
        for mesh in face.meshes.values() {
            let source = &mesh.source;
            assert!(source.shapes.vertices_per_shape() > 0);
            for track in source.tracks.values() {
                let Some(weights) = (0..track.frame_count).map(|i| track.sample_indexed(i as i32, 1.0)).find(|w| !w.is_empty()) else {
                    continue;
                };
                assert!(weights.iter().all(|w| w.shape < source.shapes.shape_count() && w.weight.is_finite()));
                for vertex in 0..source.shapes.vertices_per_shape() {
                    let delta = source.shapes.morph(vertex, &weights).expect("a vertex in the matched shape");
                    assert!(delta.position.into_iter().chain(delta.normal).all(f32::is_finite));
                    moved |= delta.position != [0.0; 3];
                }
            }
        }
        assert!(moved, "the sampled tracks should move vertices before skinning");
    }

    #[test]
    fn endpoints_are_thresholded_before_weighting_signed_coefficients() {
        let track = FacialTrack { first_shape: 7, frame_count: 2, coefficients_per_frame: 1, coefficients: vec![2.0, -4.0] };
        assert!(track.sample(0.5, 0.00015, false).is_empty());
        assert_eq!(track.sample_indexed(100, 0.5), [FacialWeight { shape: 7, weight: -2.0 }]);
        assert_eq!(track.sample(1.5, 1.0, true), [FacialWeight { shape: 7, weight: -1.0 }]);
        assert_eq!(track.sample(1.5, 1.0, false), [FacialWeight { shape: 7, weight: -4.0 }]);
        assert_eq!(track.sample_between(1, 0, 0.5, 1.0), track.sample(1.5, 1.0, true));
    }

    #[test]
    fn a_layer_shares_the_mesh_budget_but_a_different_pca_resource_resets_it() {
        let shapes = || Arc::new(FacialShapes { vertices_per_shape: 1, scale: [0.0; 8], offset: [0.0; 8], records: vec![[0; 8]; 64] });
        let first = shapes();
        let sample = |shapes: &Arc<FacialShapes>, indices: std::ops::Range<usize>| FacialSample {
            mesh_index: 4,
            shapes: Arc::clone(shapes),
            weights: indices.map(|shape| FacialWeight { shape, weight: 0.5 }).collect(),
            position_scale: [1.0; 3],
        };
        let mut samples = vec![sample(&first, 10..40)];
        combine_samples(&mut samples, vec![sample(&first, 38..44)]);
        assert_eq!(samples[0].weights.len(), 32);
        assert_eq!(samples[0].weights[28], FacialWeight { shape: 38, weight: 1.0 });
        let other = shapes();
        combine_samples(&mut samples, vec![sample(&other, 61..62)]);
        assert!(Arc::ptr_eq(&samples[0].shapes, &other));
        assert_eq!(samples[0].weights, [FacialWeight { shape: 61, weight: 0.5 }]);
    }
}
