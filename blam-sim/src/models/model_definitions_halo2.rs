//! What a Halo 2 `.model` says beside its render model (Ares
//! `models/model_definitions.h`): the shaders it is drawn again with, and how
//! its variants order their regions among the transparents.

use blam_tags::TagStruct;
use blam_tags_definitions::runtime::TagReference;

/// How much farther than its sort point the parts of a variant's `region` are
/// taken to lie.
///
/// The game takes the stored option, not the number in its label: `(option -
/// 5) * 0.001` for any but `no sorting` (Sapien 0x82C500, from the order
/// tag_test 0x6C16A0 copies out of the object's variant), so `0 (same as
/// model)`, the sixth, still lies a thousandth farther.
pub fn region_sort_distance(region: &TagStruct<'_>) -> f32 {
    match region.int("sort order") {
        option if option > 0 => (option - 5) as f32 * 0.001,
        _ => 0.0,
    }
}

/// Why a `.model` is drawn again with a shader of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayKind {
    /// `hologram shader`, while its control function is above 0.
    Hologram,
    /// `shield damaged shader`, while the shield has just taken damage.
    ShieldDamaged,
    /// `overshield shader`, while the shield is above full.
    Overshield,
}

/// A shader a `.model` is drawn again with over every section, from no part of
/// its render model. It draws in the layers of its own passes: MCC Sapien
/// submits the model once more with it (`0x672760`), and that submission sorts
/// with every other.
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayShader {
    pub kind: OverlayKind,
    pub shader: TagReference,
    /// The object function it is drawn by, while that is above 0. `None` for
    /// the shield's two, which the object's damage drives.
    pub control: Option<String>,
}

/// The overlay shaders of a `.model`, in the order the game submits them (MCC
/// Sapien `0x672760`). A hologram shader without a `hologram control function`
/// is never drawn.
pub fn read_overlay_shaders(model: &TagStruct<'_>) -> Vec<OverlayShader> {
    let shader = |holder: &TagStruct<'_>, field: &str| {
        let reference = holder.reference(field)?;
        (reference.group == u32::from_be_bytes(*b"shad"))
            .then(|| TagReference { group: Some(reference.group), path: reference.name.to_owned() })
    };
    let mut overlays = Vec::new();
    let control = model.string_id("hologram control function");
    if let Some(shader) = shader(model, "hologram shader")
        && !control.is_empty()
    {
        overlays.push(OverlayShader { kind: OverlayKind::Hologram, shader, control: Some(control.to_owned()) });
    }
    if let Some(damage) = model.elements("new damage info").first() {
        let shields = [("shield damaged shader", OverlayKind::ShieldDamaged), ("overshield shader", OverlayKind::Overshield)];
        overlays.extend(shields.into_iter().filter_map(|(field, kind)| {
            Some(OverlayShader { kind, shader: shader(damage, field)?, control: None })
        }));
    }
    overlays
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::TagFile;

    /// Every option of `sort order` as the game reads it: by its place in
    /// the list, `no sorting` leaving the region where its parts sort.
    #[test]
    fn a_variants_sort_orders_move_its_regions() {
        let schema = blam_tags::test_kits::definition("halo2_mcc/model.json");
        let mut tag = TagFile::new(schema).unwrap();
        let orders = [
            ("no sorting", 0.0),
            ("-5 (closest)", -4.0),
            ("-1", 0.0),
            ("0 (same as model)", 1.0),
            ("5 (farthest)", 6.0),
        ];
        {
            let mut root = tag.root_mut();
            let mut variants = root.field_mut("variants").unwrap();
            let mut variants = variants.as_block_mut().unwrap();
            let variant = variants.add_element();
            let mut variant = variants.element_mut(variant).unwrap();
            let mut regions = variant.field_mut("regions").unwrap();
            let mut regions = regions.as_block_mut().unwrap();
            for (order, _) in orders {
                let region = regions.add_element();
                let mut region = regions.element_mut(region).unwrap();
                region.field_mut("sort order").unwrap().set_option(order).unwrap();
            }
        }
        let regions = tag.root().elements("variants")[0].elements("regions");
        let distances: Vec<f32> = regions.iter().map(region_sort_distance).collect();
        assert_eq!(distances, orders.map(|(_, thousandths)| thousandths * 0.001));
    }
}
