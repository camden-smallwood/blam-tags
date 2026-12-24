//! What the load step of a `.model` does with its `imposter model` in Reach
//! (0x140603190), Halo 4 (0x1406BAB60) and Halo 2 Anniversary: an imposter
//! whose regions, permutations or meshes are not those of the render model is
//! dropped, and one that stays takes its brightness from the model.

use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags_definitions::runtime::TagReference;

use crate::models::imposter_models_reach::read_imposter;
use crate::models::render_model_markers::RenderModelPreviewNode;
use crate::objects::object_definitions::{FarModel, FarModelKind, ModelRegion, ObjectModel};
use crate::tag_files::runtime_tag::BuildContext;

/// The imposter of the `.model` `model_tag`, whose render model is `model`.
/// `None` where it names none, where it did not load, which is noted, and where
/// it does not fit.
pub(super) fn read_far_imposter(cx: &BuildContext<'_>, model_tag: &TagStruct<'_>, model: &ObjectModel) -> Option<FarModel> {
    let at = model_tag.reference("imposter model")?;
    let impo = cx.noted(cx.tag(at))?;
    let root = impo.root();
    if !fits(&imposter_meshes(&root), &model.regions) {
        cx.note(out_of_step(at.name));
        return None;
    }
    let tag = TagReference { group: Some(at.group), path: at.name.to_owned() };
    let mut geometry = match read_imposter(&tag, &impo) {
        Ok(geometry) => geometry,
        Err(why) => {
            cx.note(format!("{}.imposter_model: {why}", tag.path));
            return None;
        }
    };
    geometry.brightness = model_tag.real("imposter brightness adjustment") + 1.0;
    let far = ObjectModel {
        render_model: tag,
        // Its own regions are called `region_00` and so on; in number and in
        // meshes they are the model's.
        regions: model.regions.clone(),
        nodes: imposter_nodes(&root, &model.nodes).into(),
        compression_bounds: Some(geometry.bounds),
        game: model.game,
        ..ObjectModel::default()
    };
    Some(FarModel { model: Arc::new(far), kind: FarModelKind::Imposter(Arc::new(geometry)) })
}

/// Why the imposter `path` is left out: the game drops it.
fn out_of_step(path: &str) -> String {
    format!(
        "{path}.imposter_model: its regions, permutations or meshes no longer line up with the render model's, so the game \
         unloads it. It needs generating again."
    )
}

/// The mesh of each permutation of each region of an `imposter_model`.
fn imposter_meshes(impo: &TagStruct<'_>) -> Vec<Vec<i16>> {
    let mesh = |permutation: &TagStruct<'_>| i16::try_from(permutation.int_or("mesh index", -1)).unwrap_or(-1);
    impo.elements("regions").iter().map(|region| region.elements("permutations").iter().map(mesh).collect()).collect()
}

/// Whether an imposter's `meshes` lie as those of the render model.
fn fits(meshes: &[Vec<i16>], regions: &[ModelRegion]) -> bool {
    meshes.len() == regions.len()
        && meshes.iter().zip(regions).all(|(own, region)| {
            own.len() == region.permutations.len()
                && own.iter().zip(&region.permutations).all(|(mesh, permutation)| permutation.sections.first() == Some(mesh))
        })
}

/// The nodes an imposter's vertices name: one for each of its `node maps`, the
/// model's node of that name. A node keeps its parent only where that is among
/// them; the object's own pose moves them, by name.
fn imposter_nodes(impo: &TagStruct<'_>, nodes: &[RenderModelPreviewNode]) -> Vec<RenderModelPreviewNode> {
    let of_model = |map: &TagStruct<'_>| {
        let name = map.string_id("name");
        nodes.iter().position(|node| node.name.eq_ignore_ascii_case(name)).or_else(|| map.index("base node index")).unwrap_or(0)
    };
    let mapped: Vec<usize> = impo.elements("node maps").iter().map(of_model).collect();
    let taken = |index: &usize| {
        let node = nodes.get(*index).cloned().unwrap_or_default();
        let parent = usize::try_from(node.parent).ok().and_then(|parent| mapped.iter().position(|own| *own == parent));
        RenderModelPreviewNode { parent: parent.and_then(|parent| i16::try_from(parent).ok()).unwrap_or(-1), ..node }
    };
    mapped.iter().map(taken).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::object_definitions::ModelPermutation;

    /// As many regions and permutations as the render model, each with the
    /// same mesh; anything else and the model has no imposter.
    #[test]
    fn an_imposter_has_the_models_meshes() {
        let region = |meshes: &[i16]| ModelRegion {
            permutations: meshes.iter().map(|mesh| ModelPermutation { sections: vec![*mesh], ..ModelPermutation::default() }).collect(),
            ..ModelRegion::default()
        };
        let model = [region(&[0, 1]), region(&[2])];
        assert!(fits(&[vec![0, 1], vec![2]], &model));
        assert!(!fits(&[vec![0, 1]], &model), "a region less");
        assert!(!fits(&[vec![0], vec![2]], &model), "a permutation less");
        assert!(!fits(&[vec![0, 3], vec![2]], &model), "another mesh");
    }

    /// An imposter that is left out says so, and what to do.
    #[test]
    fn an_imposter_out_of_step_with_its_model_says_why() {
        let note = out_of_step("objects\\vehicles\\covenant\\banshee\\banshee");
        assert!(note.starts_with("objects\\vehicles\\covenant\\banshee\\banshee.imposter_model: "), "{note}");
        assert!(note.contains("generating again"), "{note}");
    }
}
