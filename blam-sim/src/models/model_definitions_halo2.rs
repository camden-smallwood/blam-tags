//! What a Halo 2 `.model` says beside its render model (Ares
//! `models/model_definitions.h`): the shaders it draws again over it, and
//! how its variants order their regions among the transparents.

use crate::models::models::{LoadedRenderModel, RenderModelMaterial};
use crate::render::render_layers_dx9::Dx9Layer;
use crate::tag_files::tag_fields::elements;
use blam_tags::{TagFile, TagStruct};
use std::collections::HashMap;

/// How much farther than its sort point each region's parts are taken to
/// lie, by region name, for the regions a variant gives a `sort order`.
pub type RegionSortOrders = HashMap<String, f32>;

/// Each variant's [`RegionSortOrders`], in the tag's order; none for another
/// game's `.model`, which sorts its regions by their index.
///
/// The game takes the stored option, not the number in its label: `(option -
/// 5) * 0.001` for any but `no sorting` (Sapien 0x82C500, from the order
/// tag_test 0x6C16A0 copies out of the object's variant), so `0 (same as
/// model)`, the sixth, still lies a thousandth farther.
pub fn region_sort_orders(model_tag: &TagFile) -> Vec<RegionSortOrders> {
    if blam_tags::game::Game::of(model_tag) != blam_tags::game::Game::Halo2 {
        return Vec::new();
    }
    let Some(variants) = model_tag.root().field("variants").and_then(|field| field.as_block()) else {
        return Vec::new();
    };
    (0..variants.len()).map(|index| variants.element(index).map(variant_sort_orders).unwrap_or_default()).collect()
}

/// One variant's [`RegionSortOrders`].
fn variant_sort_orders(variant: TagStruct<'_>) -> RegionSortOrders {
    elements(variant, "regions")
        .into_iter()
        .filter_map(|region| {
            let order = region.read_int_any("sort order").filter(|&order| order > 0)?;
            Some((region.read_string_id("region name")?, (order - 5) as f32 * 0.001))
        })
        .collect()
}

/// The shaders a `.model` lays over its render model: its hologram shader
/// and its shield shaders, each drawn again over every section.
pub fn add_overlay_shaders(
    model_tag: &TagFile,
    preview: &mut LoadedRenderModel,
) {
    // `sub_6C18F0`: while the model's `hologram control function` is above
    // nothing, `render_hologram_group` draws it again with its hologram shader
    // over every section. That shader's bloom passes join the frame's bloom.
    let shader_group = u32::from_be_bytes(*b"shad");
    let reference = model_tag
        .root()
        .field("hologram shader")
        .and_then(|field| field.value());
    if let Some(blam_tags::TagFieldData::TagReference(reference)) = reference
        && let Some((group, shader_path)) = reference.group_tag_and_name
        && group == shader_group
        && !shader_path.is_empty()
    {
        let control = model_tag
            .root()
            .read_string_id("hologram control function")
            .filter(|name| !name.is_empty());
        if let Some(control) = control {
            preview.h2.hologram_control = Some(control);
            preview.materials.push(RenderModelMaterial {
                shader_path,
                shader_group,
                ce: Default::default(),
                h2: crate::render_methods::render_method_definitions_halo2::H2MaterialLook {
                    shield: Some(Dx9Layer::HologramBloom),
                    decorator: None,
                },
                object: 0,
                surface: String::new(),
            });
        }
    }
    // `sub_6C18F0` lays its shield shaders over it the same way.
    let damage = model_tag
        .root()
        .field("new damage info")
        .and_then(|field| field.as_block());
    if let Some(damage) = damage.and_then(|block| block.element(0)) {
        let shaders = [
            ("shield damaged shader", Dx9Layer::ShieldDamaged),
            ("overshield shader", Dx9Layer::Overshield),
        ];
        for (name, layer) in shaders {
            let Some(shader_path) = damage
                .read_tag_ref_path(name)
                .filter(|path| !path.is_empty())
            else {
                continue;
            };
            preview.materials.push(RenderModelMaterial {
                shader_path,
                shader_group,
                ce: Default::default(),
                h2: crate::render_methods::render_method_definitions_halo2::H2MaterialLook {
                    shield: Some(layer),
                    decorator: None,
                },
                object: 0,
                surface: String::new(),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::{StringIdData, TagFieldData};

    /// Every option of `sort order` as the game reads it: by its place in
    /// the list, `no sorting` leaving the region where its parts sort.
    #[test]
    fn a_variants_sort_orders_move_its_regions() {
        let schema = blam_tags::test_kits::definition("halo2_mcc/model.json");
        let mut tag = TagFile::new(schema).unwrap();
        {
            let mut root = tag.root_mut();
            let mut variants = root.field_mut("variants").unwrap();
            let mut variants = variants.as_block_mut().unwrap();
            let variant = variants.add_element();
            let mut variant = variants.element_mut(variant).unwrap();
            let mut regions = variant.field_mut("regions").unwrap();
            let mut regions = regions.as_block_mut().unwrap();
            for (name, order) in [
                ("unsorted", "no sorting"),
                ("closest", "-5 (closest)"),
                ("before", "-1"),
                ("same", "0 (same as model)"),
                ("farthest", "5 (farthest)"),
            ] {
                let region = regions.add_element();
                let mut region = regions.element_mut(region).unwrap();
                let name = TagFieldData::StringId(StringIdData { string: name.to_owned() });
                region.field_mut("region name").unwrap().set(name).unwrap();
                region.field_mut("sort order").unwrap().set_option(order).unwrap();
            }
        }
        let variant = tag.root().field("variants").unwrap().as_block().unwrap().element(0).unwrap();
        let expected: RegionSortOrders = [("closest", -4.0), ("before", 0.0), ("same", 1.0), ("farthest", 6.0)]
            .into_iter()
            .map(|(name, thousandths)| (name.to_owned(), thousandths * 0.001))
            .collect();
        assert_eq!(variant_sort_orders(variant), expected);
    }
}
