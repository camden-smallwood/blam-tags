//! What a Halo CE level reads of an object definition (Ares
//! `objects/object_definitions.h`): the region permutation an object's
//! variant picks (`object_choose_random_region_permutations`), its change
//! colours, its definition's model, functions, inputs, modifier shader,
//! attachments, animation graph and bounding offset, and its functions at
//! rest as the scenario places it.

use std::collections::HashMap;
use std::sync::Arc;

use crate::objects::object_attachments_halo1::{Halo1Attachment, halo1_attachments_read, halo1_device_power};
use crate::objects::object_functions::object_functions_halo1::{
    CeObjectFunctionState, CeObjectFunctions, read_ce_modifier_shader, read_ce_object_functions,
};
use crate::objects::object_placement::CreatedObject;
use crate::scenario::scenario::Placement;
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::tag_fields::object_reference;

/// The number a permutation name ends in (`-<n>`), if any.
fn permutation_number(name: &str) -> Option<i32> {
    let (_, digits) = name.rsplit_once('-')?;
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) { digits.parse().ok() } else { None }
}

/// The permutation a region draws for an object of `variant`
/// (`object_choose_random_region_permutations` MCC `0x8068A0`, 2-ce §1.4):
/// with a variant above 0, the permutations named `-<variant>`, else those
/// with no number; without one, every permutation. The game draws among
/// several on the global random seed; this takes the first.
pub fn ce_region_permutation<S: AsRef<str>>(permutations: &[S], variant: Option<i32>) -> Option<&str> {
    let names = || permutations.iter().map(<S as AsRef<str>>::as_ref);
    match variant.filter(|v| *v > 0) {
        Some(v) => names().find(|name| permutation_number(name) == Some(v)).or_else(|| names().find(|name| permutation_number(name).is_none())).or_else(|| names().next()),
        None => names().next(),
    }
}

/// An object's change colours: the placement's (`active change colors`
/// bits set, white where clear), else white.
pub fn change_colors(placement: &Placement) -> [[f32; 3]; 4] {
    placement.change_colors.map_or([[1.0; 3]; 4], |colors| colors.map(|c| [c.red, c.green, c.blue]))
}

/// What a level reads of an object definition, once.
#[derive(Default)]
pub struct DefinitionFacts {
    pub model: Option<String>,
    pub functions: Option<CeObjectFunctions>,
    pub input_names: [Option<String>; 4],
    pub modifier: Option<(u32, String)>,
    pub attachments: Vec<Halo1Attachment>,
    /// Its `animation graph` (model_animations path).
    pub animation_graph: Option<String>,
    /// Its `bounding offset` (a point in node 0).
    pub bounding_offset: [f32; 3],
}

/// The `A in`…`D in` names of an object definition, its parent structs'
/// replaced by the type's (as `read_ce_object_functions` reads its inputs).
pub fn input_names(tag: &blam_tags::TagFile) -> [Option<String>; 4] {
    let mut chain = vec![tag.root()];
    while chain.len() < 6 {
        let last = chain[chain.len() - 1];
        if last.field("functions").is_some() {
            break;
        }
        match last.fields_all().find_map(|field| field.as_struct()) {
            Some(inner) => chain.push(inner),
            None => break,
        }
    }
    let mut names: [Option<String>; 4] = Default::default();
    for level in chain.iter().rev() {
        for (slot, field) in ["A in", "B in", "C in", "D in"].iter().enumerate() {
            if let Some(option) = level.read_enum_name(field).filter(|option| option != "none") {
                names[slot] = Some(option);
            }
        }
    }
    names
}

pub fn definition_facts(tag: &blam_tags::TagFile) -> DefinitionFacts {
    DefinitionFacts {
        model: object_reference(tag, "model").filter(|path| !path.is_empty()),
        functions: read_ce_object_functions(tag),
        input_names: input_names(tag),
        modifier: read_ce_modifier_shader(tag),
        attachments: crate::geometry::geometry_sampling::object_struct(tag.root(), 0).map(|o| halo1_attachments_read(&o)).unwrap_or_default(),
        animation_graph: object_reference(tag, "animation graph").filter(|path| !path.is_empty()),
        bounding_offset: crate::geometry::geometry_sampling::object_struct(tag.root(), 0)
            .map(|o| o.read_point3d("bounding offset"))
            .map_or([0.0; 3], |p| [p.x, p.y, p.z]),
    }
}

/// An object's functions at rest (`CeObjectFunctionState`): the type's
/// resting inputs, a device's `power` and `position` as the scenario places
/// it (`device_add_scenario_information` MCC `0x51C6E0`), its clock 57 ticks
/// a datum on (`object_compute_function_values`; the level object's index
/// stands in for its datum).
pub fn function_state(facts: &DefinitionFacts, level: &Level, placement: &Placement, object: &CreatedObject, index: usize, integrated_lights_on: bool) -> Option<Arc<CeObjectFunctionState>> {
    let functions = facts.functions.clone()?;
    let mut inputs = functions.inputs_for(&HashMap::new(), (0, 0));
    let power = halo1_device_power(&level.scenario, placement);
    for (slot, name) in facts.input_names.iter().enumerate() {
        match name.as_deref() {
            Some("power") => inputs[slot] = power.unwrap_or(inputs[slot]),
            Some("position") => inputs[slot] = object.device_position.unwrap_or(inputs[slot]),
            Some("integrated light power" | "integrated light toggle") if integrated_lights_on => inputs[slot] = 1.0,
            _ => {}
        }
    }
    let clock_offset = 57.0 * index as f32 / crate::game::game_time::TICKS_PER_SECOND;
    Some(Arc::new(CeObjectFunctionState { functions, inputs, clock_offset }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A placement's `desired permutation` picks each region's `-<n>`
    /// permutation, else one with no number.
    #[test]
    fn a_variant_picks_the_permutation_named_by_its_number() {
        let names = ["base", "base-1", "base-7", "damaged-12"];
        assert_eq!(ce_region_permutation(&names, Some(7)), Some("base-7"));
        assert_eq!(ce_region_permutation(&names, Some(12)), Some("damaged-12"));
        assert_eq!(ce_region_permutation(&names, Some(3)), Some("base"), "no -3: one with no number");
        assert_eq!(ce_region_permutation(&names, Some(0)), Some("base"), "no variant: the first");
        assert_eq!(ce_region_permutation(&names, None), Some("base"));
        // The control: a number in the middle of a name is no number.
        assert_eq!(permutation_number("arm-2b"), None);
        assert_eq!(permutation_number("head-07"), Some(7));
        assert_eq!(ce_region_permutation(&["x-1", "x-2"], Some(5)), Some("x-1"), "nothing fits: the first");
        let empty: [&str; 0] = [];
        assert_eq!(ce_region_permutation(&empty, Some(1)), None);
    }
}
