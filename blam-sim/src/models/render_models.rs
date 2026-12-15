//! A loaded render model's parts (Ares `models/render_models.cpp`): which
//! per-vertex stream a model carries beside its vertices.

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
