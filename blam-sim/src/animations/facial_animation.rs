//! Halo 4 MCC PCA facial animation (`pca_animation`). A clip supplies a row of
//! signed coefficients per animation frame. Each coefficient weights a shape
//! containing one position/tension and normal/stretch delta per mesh vertex.
//! The renderer applies these in original vertex order, before skinning.

use blam_tags::TagStruct;
use blam_tags::math::floating_point_tools::{f32_to_half, half_to_f32};

const RESOURCES_GENERATED: i64 = 2;
const MAX_TRACK_WEIGHTS: usize = 32;
const SHAPES_PER_PASS: usize = 16;
const PACKED_VERTEX_BYTES: usize = 16;

/// Resolve a render mesh's PCA row. Use a valid `pca mesh index` override in
/// preference to the actual render mesh index (`0x140C7B240`).
pub fn facial_mesh_row<'a>(
    pca: &TagStruct<'a>,
    mesh_index: usize,
    pca_mesh_index: Option<usize>,
    mesh_count: usize,
) -> Option<TagStruct<'a>> {
    let index = pca_mesh_index.filter(|&index| index < mesh_count).unwrap_or(mesh_index);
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
        let frame_count = animation.index("Count").filter(|&count| count != 0)?;
        let coefficients_per_frame = animation.index("PCA coefficient Count").filter(|&count| count != 0)?;
        let first_shape = animation.index("PCA Shape Offset")?;
        let row_size = coefficients_per_frame.checked_mul(4)?;
        let data_size = frame_count.checked_mul(row_size)?;
        let mut coefficients = Vec::new();

        if pca.int("pcaFlags") & RESOURCES_GENERATED != 0 {
            let data = match resource {
                Some(data) => data,
                None => animation.field("CoefficientResource")?.as_resource()?.as_struct()?.field("Coefficients")?.as_data()?,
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

fn read_coefficients(bytes: &[u8], coefficients: &mut Vec<f32>) -> Option<()> {
    for bytes in bytes.chunks_exact(4) {
        let coefficient = f32::from_le_bytes(bytes.try_into().ok()?);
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
                    let unit = ((values[i] - offset[i]) / scale[i]).max(0.0).min(1.0);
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
        let count = vertices.len() / PACKED_VERTEX_BYTES;
        if count == 0 || vertices.len() % PACKED_VERTEX_BYTES != 0 || count % vertices_per_shape != 0 {
            return None;
        }
        let record = |bytes: &[u8]| std::array::from_fn(|i| u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]));
        let scale = mesh_channels(mesh, "position scale", "tension scale", "normal scale", "stretch scale");
        let offset = mesh_channels(mesh, "position offset", "tension offset", "normal offset", "stretch offset");
        let records = vertices.chunks_exact(PACKED_VERTEX_BYTES).map(record).collect();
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
