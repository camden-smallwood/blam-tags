//! A render model's markers and skeleton nodes as an object carries them:
//! what attachments, effects and animation place things by (Ares
//! `models/render_model_definitions`).

#[derive(Debug, Clone, Default)]
pub struct RenderModelPreviewMarker {
    pub name: String,
    pub node_index: i16,
    pub position: [f32; 3],
    pub axes: [[f32; 3]; 3],
    pub scale: f32,
    /// The region and permutation it belongs to, if it belongs to only one:
    /// `render_model_get_markers_by_group_index` skips it under any other.
    pub only_under: Option<(String, String)>,
}

/// One skeleton node, carried so animation playback can run forward
/// kinematics and skinning without going back to the tag. Parent-before-child
/// order (the tag's own), which the FK pass relies on.
#[derive(Debug, Clone, Default)]
pub struct RenderModelPreviewNode {
    pub name: String,
    pub parent: i16,
    /// Parent-local bind pose.
    pub bind_rotation: [f32; 4],
    pub bind_translation: [f32; 3],
    /// Inverse of the accumulated bind-pose world transform, as three rows of
    /// an affine matrix — what turns a bind-space vertex into node-local
    /// space before the animated world transform takes it back out.
    pub inverse_bind: [[f32; 4]; 3],
}

/// A render model's region and the permutations it has.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RenderModelPreviewRegion {
    pub name: String,
    pub permutations: Vec<String>,
}

/// Which permutation of a region is shown, and whether the region is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRegionSelection {
    pub enabled: bool,
    pub permutation: String,
}

/// Whether a marker that belongs only under `only` (its region and
/// permutation) is shown by `selections`.
pub fn marker_active(
    only: &(String, String),
    selections: &std::collections::HashMap<String, ModelRegionSelection>,
) -> bool {
    let selection = selections.get(&only.0);
    selection.is_some_and(|selection| selection.enabled && selection.permutation == only.1)
}
