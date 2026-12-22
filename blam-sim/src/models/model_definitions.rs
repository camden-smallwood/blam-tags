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


/// The rest pose a `.model` supplies to its collision and physics geometry,
/// as JMS nodes in centimetres; and, on Campaign Evolved, the `skeleton
/// model` it came from, which an extracted file is reoriented onto.
pub struct ModelSkeleton {
    nodes: Vec<blam_tags::JmsNode>,
    campaign_evolved: Option<std::sync::Arc<TagFile>>,
}

impl ModelSkeleton {
    /// Its nodes, in world space.
    pub fn nodes(&self) -> &[blam_tags::JmsNode] {
        &self.nodes
    }

    /// Campaign Evolved's `skeleton model`, when the pose came from one.
    pub fn campaign_evolved(&self) -> Option<&TagFile> {
        self.campaign_evolved.as_deref()
    }
}

/// The skeleton of the model that owns the collision or physics tag at
/// `reference` (its own reference path, no extension), read through
/// `tags`. Collision and physics geometry is stored bone-local, and neither
/// tag carries its own bone transforms — those live in the `render_model`
/// (or, on Campaign Evolved, the `skeleton model`) that the owning `.model`
/// names. Extracting one of those tags on its own therefore had nothing to
/// compose against: every bone came out at the origin and every hull and
/// shape piled up on top of it, which is what a rigged model looks like
/// collapsed to 0,0,0.
///
/// A standalone tag names no skeleton, so the owner is found by the tag's own
/// path: `objects/…/flood_tank.collision_model` belongs to
/// `objects/…/flood_tank.model`. Measured across the 2,486 collision and physics
/// tags in the Halo 3 tag set, that names a render_model one of the tag's real
/// owners uses in 2,479 cases; the 7 remaining have no `.model` beside them and
/// fall through to the render_model at the same path. Anything still unresolved
/// returns `None` and the export degrades to the old unposed output rather than
/// to a wrong pose.
pub fn owning_model_skeleton(tags: &crate::tag_files::tag_loader::TagReread, reference: &str) -> Option<ModelSkeleton> {
    if let Ok(model) = tags.load(reference, "model", *b"hlmt")
        && let Some(skeleton) = model_skeleton(tags, &model)
    {
        return Some(skeleton);
    }
    // No `.model` beside the tag (or it named no usable skeleton) — a render
    // tag at the same path is the next-best owner. Halo CE has no hlmt wrapper
    // and calls that tag `gbxmodel`; later engines call it `render_model`.
    let render = tags
        .load(reference, "render_model", *b"mode")
        .or_else(|_| tags.load(reference, "gbxmodel", *b"mod2"))
        .ok()?;
    Some(ModelSkeleton {
        nodes: blam_tags::jms::render_model_skeleton(&render).ok()?,
        campaign_evolved: None,
    })
}

/// The rest pose a `.model` supplies to its collision and physics geometry:
/// the render_model's bind pose, or the `skeleton model` on Campaign Evolved,
/// which ships no render_model at all. Read through `tags`.
pub fn model_skeleton(tags: &crate::tag_files::tag_loader::TagReread, model: &TagFile) -> Option<ModelSkeleton> {
    let root = model.root();
    if let Some(reference) = blam_tags::paths::tag_ref_path(&root, "render model")
        && let Ok(render) = tags.load(&reference, "render_model", *b"mode")
        && let Ok(nodes) = blam_tags::jms::render_model_skeleton(&render)
    {
        return Some(ModelSkeleton { nodes, campaign_evolved: None });
    }
    let reference = blam_tags::paths::tag_ref_path(&root, "skeleton model")?;
    let skeleton = tags.load(&reference, "skeleton_model", *b"skel").ok()?;
    // Deliberately the raw rest pose: an extracted file is reoriented after
    // its geometry is placed (`JmsFile::reorient_for_campaign_evolved`).
    let nodes = blam_tags::JmsFile::skeleton_rest_pose(&skeleton).ok()?;
    Some(ModelSkeleton { nodes, campaign_evolved: Some(skeleton) })
}

/// A `.model` (`model_tag`) loaded through `loader`: the render model it
/// names (`render_tag`, at `render_path`) at `detail_level`, its LOD render
/// model and imposter, the hologram and shield shaders it lays over that,
/// and its variants and their instance groups, by `rules`. What its
/// variants attach is the host's to add.
///
/// The collision and physics overlays are not built here: walking the
/// collision BSP and tessellating the physics shapes is slow, and a toggle
/// would rebuild the merge each time
/// ([`crate::geometry::derived_geometry::model_overlays`] builds them once,
/// after the load).
pub fn model_object(
    model_tag: &TagFile,
    render_tag: &TagFile,
    render_path: &str,
    loader: Option<&TagLoader>,
    rules: &crate::game::game_rules::LoadRules,
    detail_level: Option<usize>,
) -> Result<crate::models::models::LoadedObject, String> {
    use crate::models::models::{read_model_variants, read_variant_instances};
    let game = loader.and_then(TagLoader::game);
    let mut model = crate::models::render_models::render_model_geometry_at(render_tag, game, detail_level)?;
    if model.batches.is_empty() {
        return Err("Referenced render_model has no previewable draw batches.".to_owned());
    }
    model.lod_model = append_lod_model(model_tag, loader, &mut model);
    model.imposter = crate::models::imposter_models_reach::append_imposter(model_tag, loader, &mut model);
    crate::models::model_definitions_halo2::add_overlay_shaders(model_tag, &mut model);
    model.h2.region_sort_orders = crate::models::model_definitions_halo2::region_sort_orders(model_tag);
    model.instances.variants = read_variant_instances(model_tag, &model.instances.names, rules.none_instance_takes_all);
    Ok(crate::models::models::LoadedObject::new(render_path.to_owned(), model, read_model_variants(model_tag)))
}
