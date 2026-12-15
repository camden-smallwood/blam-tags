//! A loaded render model's parts (Ares `models/render_models.cpp`): which
//! per-vertex stream a model carries beside its vertices, and the order its
//! meshes are drawn in.

use blam_tags::RenderModel;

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
