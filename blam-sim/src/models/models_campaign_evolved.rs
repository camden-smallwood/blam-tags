//! Halo: Campaign Evolved's models: a `.model` names a `skeleton model`
//! rather than a render model; its geometry is the Unreal meshes its mesh
//! synchronization assets reach (blam-tags `iostore::world::model_meshes`),
//! rebuilt as the cross-game `RenderModel` for a load, or fused into a JMS for
//! the export.

use std::collections::BTreeSet;

use blam_tags::iostore::world::model_meshes::{CevModelMeshes, cev_mesh_parts, resolve_ce_model_meshes};
use blam_tags::iostore::world::packages::CevMount;
use blam_tags::tag_file_backends::{TagEntry, TagSource};
use blam_tags::{RenderModel, TagFile};

use crate::models::models::{LoadedRenderModel, ModelVariant, read_model_variants};
use crate::models::render_models::{PartRule, PartSort, plain_model};
use crate::tag_files::Tags;

/// Every `(region, permutation)` pair (lowercased) any of a model's variants
/// may take, in any of its states: the meshes a load needs at least.
fn variant_permutations(variants: &[ModelVariant]) -> BTreeSet<(String, String)> {
    let mut needed = BTreeSet::new();
    for region in variants.iter().flat_map(|variant| &variant.regions) {
        let states = region.choices.iter().flat_map(|choice| choice.states.iter().map(|(permutation, _)| permutation));
        for permutation in region.choices.iter().map(|choice| &choice.permutation).chain(states).flatten() {
            needed.insert((region.name.to_ascii_lowercase(), permutation.to_ascii_lowercase()));
        }
    }
    needed
}

/// A Campaign Evolved model's skeleton and Unreal meshes, at least those its
/// `.model`'s variants may take.
fn resolve_model_meshes(
    model_tag: &TagFile,
    entry: &TagEntry,
    source: &TagSource,
    mount: CevMount<'_>,
    skel_ref: &str,
    high_detail: bool,
) -> Result<CevModelMeshes, String> {
    let needed = variant_permutations(&read_model_variants(model_tag));
    resolve_ce_model_meshes(entry, source, mount, skel_ref, needed, high_detail)
}

/// The plain mesh of the Campaign Evolved `.model` at `entry` of `source`, for
/// [`with_foreign_model`](crate::tag_files::object_load::with_foreign_model).
/// `None` when `model_tag` is no such model ([`is_campaign_evolved_model`]) or
/// `source` has no Unreal containers. A mesh that would not read is noted in
/// the report of `tags`.
pub fn load_campaign_evolved(
    model_tag: &TagFile,
    entry: &TagEntry,
    source: &TagSource,
    high_detail: bool,
    tags: &Tags,
) -> Result<Option<LoadedRenderModel>, String> {
    let Some(mount) = CevMount::of(source) else {
        return Ok(None);
    };
    // Classic hlmt references a `render model`; CE references a `skeleton model`.
    let Some(skeleton) = model_tag.root().reference("skeleton model").filter(|_| is_campaign_evolved_model(model_tag))
    else {
        return Ok(None);
    };
    // The meshes are found by the source alone. Asked of the kit too, the
    // skeleton is among the tags this model is made of, so an edit of it is
    // followed.
    tags.tag(skeleton).map_err(|error| error.to_string())?;
    let CevModelMeshes { skel, mut meshes, .. } =
        resolve_model_meshes(model_tag, entry, source, mount, skeleton.name, high_detail)?;
    for note in cev_skipped_notes(std::mem::take(&mut meshes.skipped)) {
        tags.note(note);
    }
    let (parts, static_parts, world_parts) = cev_mesh_parts(&meshes);
    let (render_model, render_meshes) = RenderModel::from_ue_meshes(&parts, &static_parts, &world_parts, &skel)
        .map_err(|error| error.to_string())?;
    // The reconstruction carries no part types or render-method indices of
    // its own, so every part it built draws.
    let model = plain_model(&render_model, &render_meshes, PartRule::Every, &PartSort::Authored);
    if model.batches.is_empty() {
        return Err("Reconstructed CE model has no previewable geometry.".to_owned());
    }
    Ok(Some(LoadedRenderModel { game: tags.game(), ..model }))
}

/// The meshes a Campaign Evolved model could not read, as the notes the
/// preview and the export list beside what they show.
pub fn cev_skipped_notes(skipped: Vec<String>) -> impl Iterator<Item = String> {
    skipped
        .into_iter()
        .map(|why| format!("an Unreal mesh that would not read: {why}"))
}

/// Build a full-resolution JMS for a Campaign Evolved `hlmt` model by fusing
/// its Unreal render geometry (skeletal + **Nanite** static pieces) onto the
/// classic `skeleton_model` rig. Resolves the meshes as the load does
/// ([`resolve_ce_model_meshes`]) but at full Nanite detail, and emits JMS —
/// the render-geometry half of model extraction (CE keeps render geometry in
/// Unreal, so there's no `render_model` tag to walk). Also returns a note for
/// each mesh that would not read, which the JMS is therefore without.
pub fn campaign_evolved_render_jms(
    model_tag: &TagFile,
    entry: &TagEntry,
    source: &TagSource,
    skel_ref: &str,
) -> Result<(blam_tags::jms::JmsFile, Vec<String>), String> {
    let Some(mount) = CevMount::of(source) else {
        return Err("CE render extraction requires an IoStore container source.".to_owned());
    };
    let CevModelMeshes { skel, mut meshes, .. } =
        resolve_model_meshes(model_tag, entry, source, mount, skel_ref, true)?;
    let skipped = std::mem::take(&mut meshes.skipped);
    let (parts, static_parts, world_parts) = cev_mesh_parts(&meshes);
    // The composite writes each vertex's texture coordinates as `(u, 1 - v)`,
    // the same convention Chimp's standalone converters use.
    let jms = blam_tags::jms::JmsFile::from_ue_meshes(&parts, &static_parts, &world_parts, &skel)
        .map_err(|e| e.to_string())?;
    Ok((jms, cev_skipped_notes(skipped).collect()))
}

/// A Campaign Evolved `.model`: one that names a skeleton model.
pub fn is_campaign_evolved_model(tag: &TagFile) -> bool {
    tag.header.group_tag.to_be_bytes() == *b"hlmt"
        && tag.root().reference("skeleton model").is_some_and(|skeleton| !skeleton.name.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::models::{VariantChoice, VariantRegion};

    /// Every permutation a variant may take is loaded, a damaged state's too.
    #[test]
    fn a_load_needs_every_choice_and_state_of_every_variant() {
        let choice = |permutation: Option<&str>, states: &[&str]| VariantChoice {
            permutation: permutation.map(str::to_owned),
            probability: 1.0,
            states: states.iter().map(|state| (Some((*state).to_owned()), 0.0)).collect(),
        };
        let region = |name: &str, choices| VariantRegion { name: name.to_owned(), choices, sort: 0.0 };
        let variant = |regions| ModelVariant { regions, ..ModelVariant::default() };
        let variants = [
            variant(vec![region("Hull", vec![choice(Some("Base"), &["Damaged"]), choice(Some("snow"), &[])])]),
            variant(vec![region("wing", vec![choice(None, &[])])]),
        ];
        let needed = variant_permutations(&variants);
        let pair = |permutation: &str| ("hull".to_owned(), permutation.to_owned());
        assert_eq!(needed, BTreeSet::from([pair("base"), pair("damaged"), pair("snow")]));
    }

    /// A mesh that cannot be read becomes a note the preview and the export
    /// show, naming it, rather than vanishing.
    #[test]
    fn an_unreadable_mesh_becomes_a_note_naming_it() {
        let missing = "/Game/A/SK_Missing: no mounted container provides it".to_owned();
        let notes: Vec<String> = cev_skipped_notes(vec![missing.clone()]).collect();
        assert_eq!(notes.len(), 1);
        assert!(notes[0].contains(&missing));
    }
}
