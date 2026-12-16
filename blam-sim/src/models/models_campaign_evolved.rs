//! Halo: Campaign Evolved's models: a `.model` names a `skeleton model`
//! rather than a render model; its geometry is the Unreal meshes its mesh
//! synchronization assets reach (blam-tags `iostore::world::model_meshes`),
//! rebuilt as the cross-game `RenderModel` for a load, or fused into a JMS for
//! the export (moved from Baboon's model_preview/campaign_evolved/export).

use std::collections::BTreeSet;

use blam_tags::iostore::world::model_meshes::{CevModelMeshes, cev_mesh_parts, resolve_ce_model_meshes};
use blam_tags::iostore::world::packages::CevMount;
use blam_tags::tag_file_backends::{TagEntry, TagSource};
use blam_tags::{RenderModel, TagFile};

use crate::models::models::{LoadedObject, ModelVariant, read_model_variants};
use crate::models::render_models::{PartRule, PartSort, render_model_to_loaded};

/// Every `(region, permutation)` pair (lowercased) any of a model's variants
/// activates: the meshes a load needs at least.
fn variant_permutations(variants: &[ModelVariant]) -> BTreeSet<(String, String)> {
    let mut needed = BTreeSet::new();
    for v in variants {
        for (region, perm) in &v.regions {
            if !perm.is_empty() {
                needed.insert((region.to_ascii_lowercase(), perm.to_ascii_lowercase()));
            }
        }
    }
    needed
}

/// A Campaign Evolved model's skeleton and Unreal meshes, with the hlmt
/// variants (region→permutation) that chose which permutations load.
fn resolve_model_meshes(
    model_tag: &TagFile,
    entry: &TagEntry,
    source: &TagSource,
    mount: CevMount<'_>,
    skel_ref: &str,
    high_detail: bool,
) -> Result<(CevModelMeshes, Vec<ModelVariant>), String> {
    let variants = read_model_variants(model_tag);
    let needed = variant_permutations(&variants);
    let meshes = resolve_ce_model_meshes(entry, source, mount, skel_ref, needed, high_detail)?;
    Ok((meshes, variants))
}

/// Halo: Campaign Evolved model load. Returns `None` when this isn't a CE
/// model (caller falls through to the classic render_model path); `Some(_)`
/// once we've recognized a CE `.model` (hlmt with a `skeleton model` ref
/// inside an IoStore container set), whether or not resolution succeeds.
pub fn load_campaign_evolved(
    model_tag: &TagFile,
    entry: &TagEntry,
    source: &TagSource,
    high_detail: bool,
) -> Option<Result<LoadedObject, String>> {
    let mount = CevMount::of(source)?;
    // Classic hlmt references a `render model`; CE references a `skeleton model`.
    if !is_campaign_evolved_model(model_tag) {
        return None;
    }
    let (_group, skel_ref) = model_tag.root().read_tag_ref_with_group("skeleton model")?;
    Some(build_campaign_evolved(
        model_tag,
        entry,
        source,
        mount,
        &skel_ref,
        high_detail,
    ))
}

fn build_campaign_evolved(
    model_tag: &TagFile,
    entry: &TagEntry,
    source: &TagSource,
    mount: CevMount<'_>,
    skel_ref: &str,
    high_detail: bool,
) -> Result<LoadedObject, String> {
    let (
        CevModelMeshes {
            skel,
            mut meshes,
            render_path,
        },
        variants,
    ) = resolve_model_meshes(model_tag, entry, source, mount, skel_ref, high_detail)?;
    let skipped = std::mem::take(&mut meshes.skipped);
    let (parts, static_parts, world_parts) = cev_mesh_parts(&meshes);

    // 5. Reconstruct the cross-game RenderModel and run the standard pipeline.
    let (render_model, render_meshes) =
        RenderModel::from_ue_meshes(&parts, &static_parts, &world_parts, &skel)
            .map_err(|e| e.to_string())?;
    // The reconstruction carries no part types or render-method indices of
    // its own, so every part it built draws.
    let preview = render_model_to_loaded(
        &render_model,
        &render_meshes,
        PartRule::Every,
        &PartSort::Authored,
    );
    if preview.batches.is_empty() {
        return Err("Reconstructed CE model has no previewable geometry.".to_owned());
    }
    let mut object = LoadedObject::new(render_path, preview, variants);
    object.notes.extend(cev_skipped_notes(skipped));
    Ok(object)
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
    let (CevModelMeshes { skel, mut meshes, .. }, _variants) =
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
        && tag
            .root()
            .read_tag_ref_with_group("skeleton model")
            .map(|(_, reference)| !reference.trim().is_empty())
            .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    /// A mesh that cannot be read becomes a note the preview and the export
    /// show, naming it, rather than vanishing.
    #[test]
    fn an_unreadable_mesh_becomes_a_note_naming_it() {
        let missing = "/Game/A/SK_Missing: no mounted container provides it".to_owned();
        let notes: Vec<String> = super::cev_skipped_notes(vec![missing.clone()]).collect();
        assert_eq!(notes.len(), 1);
        assert!(notes[0].contains(&missing));
    }
}
