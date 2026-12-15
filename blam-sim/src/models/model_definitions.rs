//! What a `.model` names beside its render model (Ares `models/model_definitions.h`):
//! the stand-ins drawn in its place, its LOD render model and imposter.

/// A stand-in a `.model` names: its path, and why it could not be drawn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StandIn {
    pub path: String,
    /// What went wrong reading it (most often a file that is not there);
    /// `None` once its geometry is in the preview.
    pub missing: Option<String>,
    /// Its vertices and triangles, which the model's own counts leave out.
    pub vertices: usize,
    pub triangles: usize,
}
