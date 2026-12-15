//! A `model` tag's variants (Ares `models/model_definitions.h`,
//! `s_model_variant`): creating one, or replacing a variant's regions, each
//! region with the one permutation it names.

use crate::TagFile;
use crate::tag_files::tag_group_editing::{
    FieldInputParser, TagEditError, add_block_element, clear_block, ensure_block_element_exists, set_field_from_input,
    with_new_element,
};

/// An edit to a model's `variants[]`.
#[derive(Clone, Debug)]
pub enum ModelVariantOp {
    /// A new variant named `name` with these regions.
    Create { name: String, regions: Vec<ModelVariantRegionChoice> },
    /// Replace the regions of variant `variant_index`.
    Update { variant_index: usize, regions: Vec<ModelVariantRegionChoice> },
}

/// A region of a variant and the permutation it uses, by name.
#[derive(Clone, Debug)]
pub struct ModelVariantRegionChoice {
    pub region_name: String,
    pub permutation_name: String,
}

/// Apply `op`, with names parsed by `parser`. A create that fails removes its
/// new variant; an update clears the variant's regions before rebuilding
/// them, so one that fails part-way leaves the tag changed. Returns the
/// status line.
pub fn apply_model_variant_op(
    tag: &mut TagFile,
    op: &ModelVariantOp,
    parser: &dyn FieldInputParser,
) -> Result<String, TagEditError> {
    match op {
        ModelVariantOp::Create { name, regions } => with_new_element(tag, "variants", |tag, index| {
            set_field_from_input(tag, &format!("variants[{index}]/name"), name, parser)?;
            write_model_variant_regions(tag, index, regions, parser)?;
            Ok(format!("Created model variant '{name}'"))
        }),
        ModelVariantOp::Update { variant_index, regions } => {
            ensure_block_element_exists(tag, "variants", *variant_index)?;
            write_model_variant_regions(tag, *variant_index, regions, parser)?;
            Ok(format!("Updated model variant {}", variant_index))
        }
    }
}

fn write_model_variant_regions(
    tag: &mut TagFile,
    variant_index: usize,
    regions: &[ModelVariantRegionChoice],
    parser: &dyn FieldInputParser,
) -> Result<(), TagEditError> {
    let regions_path = format!("variants[{variant_index}]/regions");
    clear_block(tag, &regions_path)?;
    for region in regions {
        let region_index = add_block_element(tag, &regions_path)?;
        set_field_from_input(tag, &format!("{regions_path}[{region_index}]/region name"), &region.region_name, parser)?;
        let permutations_path = format!("{regions_path}[{region_index}]/permutations");
        let permutation_index = add_block_element(tag, &permutations_path)?;
        set_field_from_input(
            tag,
            &format!("{permutations_path}[{permutation_index}]/permutation name"),
            &region.permutation_name,
            parser,
        )?;
    }
    Ok(())
}
