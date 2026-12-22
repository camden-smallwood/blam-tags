//! What a load builds: meshes, their instances and materials as plain data.
//! Only a load and the building of an edit push into it; what draws reads
//! `RenderWorld`, which the finished scene is split into.

use blam_tags::math::real_math::Aabb;

use crate::render::render_instance::Instance;
use crate::render::render_mesh::MeshEntry;
use crate::render_methods::render_method_submit::MaterialEntry;

/// Mesh `i` is `MeshId(i)`, material `i` is `MaterialId(i)`, instance `i` is
/// slot `i`.
#[derive(Default)]
pub struct Scene {
    pub meshes: Vec<MeshEntry>,
    pub instances: Vec<Instance>,
    pub materials: Vec<MaterialEntry>,
    pub bounds: Aabb,
}
