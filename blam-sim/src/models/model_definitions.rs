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

// A model's stand-in: the simpler model a game swaps in at a distance, as
// Halo 3's and ODST's `lod_render_model`, drawn in the render model's place
// on its own layer.

use crate::models::models::{LoadedRenderModel, ModelErrorPoint, ModelErrorShape, RenderModelLayer};
use crate::models::render_models::render_model_geometry;
use crate::models::render_models_merge::merge_model_append;
use crate::tag_files::tag_loader::TagLoader;
use blam_tags::TagFile;

/// Append the LOD render model `model_tag` names to `preview` on the LOD
/// Model layer, its nodes matched to the model's by name so it takes the
/// model's pose. `None` when the game's `.model` has no such field; one
/// that names none is `missing`, so its choice shows, greyed out.
pub fn append_lod_model(
    model_tag: &TagFile,
    reader: Option<&TagLoader>,
    preview: &mut LoadedRenderModel,
) -> Option<StandIn> {
    model_tag.root().field("lod_render_model")?;
    let path = model_tag
        .root()
        .read_tag_ref_with_group("lod_render_model")
        .map(|(_, path)| path.trim().to_owned())
        .unwrap_or_default();
    if path.is_empty() {
        return Some(StandIn {
            path,
            missing: Some("This model names no LOD model.".to_owned()),
            vertices: 0,
            triangles: 0,
        });
    }
    let mut found = StandIn {
        path,
        missing: None,
        vertices: 0,
        triangles: 0,
    };
    match read_stand_in(reader, &found.path) {
        Ok(stand_in) => {
            found.vertices = stand_in.vertices.len();
            found.triangles = stand_in.indices.len() / 3;
            append_stand_in(preview, stand_in, RenderModelLayer::LodModel);
        }
        Err(error) => found.missing = Some(error),
    }
    Some(found)
}

fn read_stand_in(reader: Option<&TagLoader>, path: &str) -> Result<LoadedRenderModel, String> {
    let reader = reader.ok_or("The LOD model needs a loaded editing kit.")?;
    let tag = reader
        .load(path, "render_model", *b"mode")
        .map_err(|error| format!("Could not load {path}.render_model: {error}"))?;
    let stand_in = render_model_geometry(&tag, reader.game())?;
    if stand_in.batches.is_empty() {
        return Err(format!("{path}.render_model has no previewable draw batches."));
    }
    Ok(stand_in)
}

/// Add `stand_in`'s geometry to `preview` on `layer`. Its vertices bind to
/// the model's nodes of the same names, so it moves with the model's
/// animation; a node the model lacks binds to the root.
pub fn append_stand_in(
    preview: &mut LoadedRenderModel,
    mut stand_in: LoadedRenderModel,
    layer: RenderModelLayer,
) {
    let node_of: Vec<f32> = stand_in
        .nodes
        .iter()
        .map(|node| {
            preview
                .nodes
                .iter()
                .position(|own| own.name.eq_ignore_ascii_case(&node.name))
                .unwrap_or(0) as f32
        })
        .collect();
    for vertex in &mut stand_in.vertices {
        for index in &mut vertex.node_indices {
            *index = node_of.get(*index as usize).copied().unwrap_or(0.0);
        }
    }
    for batch in &mut stand_in.batches {
        batch.layer = layer;
    }
    // Its import errors show with it, not with the model, skinned by the
    // model's nodes of the same names as its vertices are. -1 stays none.
    let remap = |point: &mut ModelErrorPoint| {
        for index in &mut point.node_indices {
            if let Ok(own) = usize::try_from(*index) {
                *index = node_of.get(own).map_or(0, |&node| node as i16);
            }
        }
    };
    for error in &mut stand_in.errors {
        error.layer = layer;
        match &mut error.shape {
            ModelErrorShape::Point(point) | ModelErrorShape::Vector { point, .. } => remap(point),
            ModelErrorShape::Polyline(points) | ModelErrorShape::Face(points) => {
                points.iter_mut().for_each(remap);
            }
        }
    }
    merge_model_append(preview, &stand_in);
}

