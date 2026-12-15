//! A loaded render model's parts (Ares `models/render_models.cpp`): which
//! per-vertex stream a model carries beside its vertices, and the order its
//! meshes are drawn in; appending geometry to a loaded model (where an
//! append's indices count from, and what each append does once the vertices
//! no longer fit a 32-bit index); and the per-vertex streams beside the
//! model's vertices, such as a game's PRT coefficients, kept parallel to the
//! vertices as overlays, cloth and attached objects add to them. No Ares
//! counterpart for the appends and streams: the game's geometry is built by
//! the tools.

use blam_tags::RenderModel;
use crate::models::models::{LoadedRenderModel, RenderModelVertex};

/// How many nodes a skinned model may have: its skinning palette's length,
/// three vec4 rows per node. A node index is a byte, so 256 covers every
/// skeleton any graph can address (`model_constants.h`'s
/// `MAXIMUM_NODES_PER_MODEL` is 255; Reach's halsey alone has 163 nodes,
/// and a budget of 96 refused her animations). 768 vec4 rows sit well
/// inside desktop uniform limits, whose practical floor is 1024 vec4. A
/// model with more nodes is not skinned; a collision or physics part bound
/// to a node past it is left out.
pub const SKINNING_NODE_LIMIT: usize = 256;

/// Which stream: what a pipeline asks for when it draws by one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VertexStreamKind {
    /// The dx9 `Prt` layer's clusters and weights.
    Dx9Prt,
    /// The gen3 shaders' baked coefficients.
    Gen3Prt,
    /// Halo 2's decorators' and Halo CE's detail objects' placements, for
    /// their vertex shaders.
    Decorator,
}

/// The meshes a loaded model holds, in the order its vertices lie: by region and
/// permutation, which is not the tag's. Anything parallel to the vertices has
/// to walk this too. Each is a region, permutation and mesh index.
pub fn mesh_order(
    model: &RenderModel,
    mesh_count: usize,
) -> Vec<(usize, usize, usize)> {
    let mut order = Vec::new();
    for (region_index, region) in model.regions.iter().enumerate() {
        for (permutation_index, permutation) in region.permutations.iter().enumerate() {
            // NONE, whatever its count says: a permutation with no geometry.
            let Ok(first_mesh) = usize::try_from(permutation.mesh_index) else {
                continue;
            };
            let count = permutation.mesh_count.max(0) as usize;
            for mesh_index in first_mesh..first_mesh.saturating_add(count) {
                if mesh_index < mesh_count {
                    order.push((region_index, permutation_index, mesh_index));
                }
            }
        }
    }
    order
}

// Per-vertex streams.


/// A stream a game's models carry beside their vertices.
pub trait VertexStream: Sync {
    fn kind(&self) -> VertexStreamKind;

    /// Whether `preview` carries it.
    fn present(&self, preview: &LoadedRenderModel) -> bool;

    /// Stay parallel to `count` added vertices that have none of it.
    fn pad(&self, preview: &mut LoadedRenderModel, count: usize);

    /// Take on an attached object's own for its `count` vertices, or pad.
    fn append_attached(
        &self,
        preview: &mut LoadedRenderModel,
        _attached: &LoadedRenderModel,
        count: usize,
    ) {
        self.pad(preview, count);
    }
}

// Appending geometry.

/// What an append does when the preview's vertices, with its own, outgrow a
/// `u32` index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Overflow {
    /// Nothing is appended once the vertex count, or the count with the
    /// append's own, no longer fits a `u32` index. Indices are plain sums from
    /// the base, which cannot pass it.
    RefusesAppend,
    /// As `RefusesAppend`, and each index is also summed checked, so a triangle
    /// with one that would pass `u32::MAX` is left out.
    DropsTriangle,
}

/// The first vertex an append's indices count from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VertexBase {
    first: u32,
}

impl VertexBase {
    /// The base for appending `adding` vertices after `existing`, or `None`
    /// when `rule` refuses the append.
    pub fn of(
        existing: usize,
        adding: usize,
        rule: Overflow,
    ) -> Option<Self> {
        match rule {
            Overflow::RefusesAppend | Overflow::DropsTriangle => {
                let first = u32::try_from(existing).ok()?;
                if adding
                    .checked_add(existing)
                    .is_none_or(|count| count > u32::MAX as usize)
                {
                    return None;
                }
                Some(Self { first })
            }
        }
    }

    /// The append's `index`th vertex: a plain sum, for `RefusesAppend`, whose
    /// base and count fit.
    pub fn offset(self, index: u32) -> u32 {
        self.first + index
    }

    /// The append's `index`th vertex, or `None` past `u32::MAX`, for
    /// `DropsTriangle`.
    pub fn checked_offset(self, index: u32) -> Option<u32> {
        self.first.checked_add(index)
    }
}

/// Append `vertices` to `preview`, growing its bounds over each, and return
/// where their indices count from; `None`, and nothing appended, when `rule`
/// refuses them.
pub fn push_vertices(
    preview: &mut LoadedRenderModel,
    vertices: impl ExactSizeIterator<Item = RenderModelVertex>,
    rule: Overflow,
) -> Option<VertexBase> {
    let base = VertexBase::of(preview.vertices.len(), vertices.len(), rule)?;
    preview.vertices.reserve(vertices.len());
    for vertex in vertices {
        expand_preview_bounds_local(&mut preview.bounds_min, &mut preview.bounds_max, vertex.position);
        preview.vertices.push(vertex);
    }
    Some(base)
}

/// A part's indices: `count` of them from `start`, cut at the end of
/// `indices`; none when it starts past the end.
pub fn part_indices(indices: &[u32], start: usize, count: usize) -> &[u32] {
    let end = start.saturating_add(count).min(indices.len());
    indices.get(start..end).unwrap_or_default()
}

/// The whole triangles of `indices` whose corners all name one of
/// `vertex_count` vertices: a triangle naming one the mesh lacks is left
/// out whole, so those after it keep their corners, and a trailing index or
/// two that make no triangle are left out.
pub fn valid_triangles(
    indices: &[u32],
    vertex_count: usize,
) -> impl Iterator<Item = [u32; 3]> + '_ {
    indices
        .as_chunks::<3>()
        .0
        .iter()
        .filter(move |corners| corners.iter().all(|&index| (index as usize) < vertex_count))
        .copied()
}

/// A preview with nothing in it yet: bounds every append can only shrink
/// onto what it adds.
pub fn empty_preview() -> LoadedRenderModel {
    LoadedRenderModel {
        bounds_min: [f32::INFINITY; 3],
        bounds_max: [f32::NEG_INFINITY; 3],
        ..Default::default()
    }
}

/// Bounds no append reached, still infinite, made a point at the origin.
pub fn zero_unreached_bounds(preview: &mut LoadedRenderModel) {
    if !preview.bounds_min.iter().all(|bound| bound.is_finite()) {
        preview.bounds_min = [0.0; 3];
        preview.bounds_max = [0.0; 3];
    }
}

pub fn expand_preview_bounds_local(
    min: &mut [f32; 3],
    max: &mut [f32; 3],
    point: [f32; 3],
) {
    for axis in 0..3 {
        min[axis] = min[axis].min(point[axis]);
        max[axis] = max[axis].max(point[axis]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MOST: usize = u32::MAX as usize;

    #[test]
    fn an_append_that_fits_counts_from_the_vertices_before_it() {
        assert_eq!(
            VertexBase::of(5, 1, Overflow::RefusesAppend).map(|base| base.offset(4)),
            Some(9)
        );
    }

    #[test]
    fn a_refused_append_is_one_whose_vertices_no_longer_fit() {
        for rule in [Overflow::RefusesAppend, Overflow::DropsTriangle] {
            assert_eq!(
                VertexBase::of(MOST - 4, 4, rule).map(|base| base.offset(0)),
                Some(u32::MAX - 4),
                "{rule:?}: exactly fits"
            );
            assert_eq!(
                VertexBase::of(MOST - 4, 5, rule),
                None,
                "{rule:?}: one too many"
            );
            assert_eq!(
                VertexBase::of(MOST + 1, 0, rule),
                None,
                "{rule:?}: the base itself too far"
            );
            assert_eq!(
                VertexBase::of(1, usize::MAX, rule),
                None,
                "{rule:?}: the count overflows"
            );
        }
    }

    #[test]
    fn appended_vertices_grow_the_bounds_and_count_from_those_before() {
        let mut preview = empty_preview();
        let at = |position| RenderModelVertex { position, ..Default::default() };
        let first = push_vertices(&mut preview, [at([1.0, 2.0, 3.0])].into_iter(), Overflow::RefusesAppend);
        assert_eq!(first.map(|base| base.offset(0)), Some(0));
        let second = push_vertices(&mut preview, [at([-1.0, 5.0, 0.0])].into_iter(), Overflow::DropsTriangle);
        assert_eq!(second.map(|base| base.offset(0)), Some(1));
        assert_eq!(preview.vertices.len(), 2);
        assert_eq!((preview.bounds_min, preview.bounds_max), ([-1.0, 2.0, 0.0], [1.0, 5.0, 3.0]));
    }

    #[test]
    fn a_part_is_cut_at_the_end_and_keeps_only_whole_valid_triangles() {
        let indices = [0, 1, 2, 0, 9, 1, 2, 1, 0, 1];
        assert_eq!(part_indices(&indices, 3, 100), &indices[3..]);
        assert!(part_indices(&indices, 20, 3).is_empty(), "starts past the end");
        assert_eq!(part_indices(&indices, usize::MAX, 3), &[] as &[u32]);
        let kept: Vec<_> = valid_triangles(&indices, 3).collect();
        assert_eq!(kept, [[0, 1, 2], [2, 1, 0]], "the one naming 9 and the trailing index go");
    }

    #[test]
    fn a_checked_index_past_32_bits_is_none() {
        let base = VertexBase {
            first: u32::MAX - 1,
        };
        assert_eq!(base.checked_offset(1), Some(u32::MAX));
        assert_eq!(base.checked_offset(2), None);
        assert_eq!(base.offset(1), u32::MAX);
    }
}

/// Whether the game's colour passes draw `part`. Halo 3's
/// `part_is_renderable` (halo3.dll 0x18069EB90; Ares
/// `render/render_mesh.cpp:414-423`) refuses a lightmap-only part (the
/// invisible surfaces baked only to feed the lightmapper), and a part whose
/// render method is NONE or names no shader. It is the only part-type test on
/// the structure, object and instance paths, so the not-drawn and
/// shadow-only types still draw.
pub fn part_draws(
    part: &blam_tags::render_model::RenderMeshPart,
    materials: &[crate::models::models::RenderModelMaterial],
) -> bool {
    part.part_type != blam_tags::render_model::GeometryPartType::LightmapOnly
        && materials
            .get(usize::from(part.material_index))
            .is_some_and(|material| !material.shader_path.trim().is_empty())
}

/// The gen3 shaders' baked PRT coefficients, beside the model's vertices.
pub struct Gen3PrtStream;

impl VertexStream for Gen3PrtStream {
    fn kind(&self) -> VertexStreamKind {
        VertexStreamKind::Gen3Prt
    }

    fn present(&self, preview: &LoadedRenderModel) -> bool {
        preview.gen3.prt.is_some()
    }

    fn pad(&self, preview: &mut LoadedRenderModel, count: usize) {
        if let Some(prt) = preview.gen3.prt.as_mut() {
            prt.pad(count);
        }
    }

    /// An attached object's own coefficients where it has them for every
    /// vertex; else padding.
    fn append_attached(
        &self,
        preview: &mut LoadedRenderModel,
        attached: &LoadedRenderModel,
        count: usize,
    ) {
        if let Some(prt) = preview.gen3.prt.as_mut() {
            match attached
                .gen3
                .prt
                .as_ref()
                .filter(|own| own.vertices.len() == count)
            {
                Some(own) => prt.append(own),
                None => prt.pad(count),
            }
        }
    }
}

/// The streams the games' models carry beside their vertices, in the order
/// the slot uploads them.
pub fn vertex_streams() -> [&'static dyn VertexStream; 3] {
    [
        &crate::models::render_models_dx9::H2PrtStream,
        &Gen3PrtStream,
        &crate::models::render_models_dx9::DecoratorStream,
    ]
}

/// Whether `preview` carries the stream of `kind`.
pub fn has_vertex_stream(
    preview: &LoadedRenderModel,
    kind: VertexStreamKind,
) -> bool {
    vertex_streams()
        .iter()
        .any(|stream| stream.kind() == kind && stream.present(preview))
}

/// Keep every stream parallel to `count` added vertices that have none.
pub fn pad_vertex_streams(
    preview: &mut LoadedRenderModel,
    count: usize,
) {
    for stream in vertex_streams() {
        stream.pad(preview, count);
    }
}
