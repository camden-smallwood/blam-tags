//! What only Halo CE does with an object's definition: a variant is a number
//! that the permutations' names end in, not a tag's record
//! (`object_choose_random_region_permutations`); the collision model says which
//! regions go with the shield; and an object's type decides whether it casts a
//! shadow.

use std::sync::Arc;

use blam_tags::TagStruct;

use crate::math::random_math::Random;
use crate::objects::object_definitions::{LightmapShadowMode, ObjectModel, ObjectShadow};
use crate::objects::object_placement::ObjectType;

/// A permutation of this number or above is only ever asked for by number
/// (Sapien 0x4A8AD0).
const FIRST_ASKED_FOR: i32 = 100;

/// The number a permutation's name ends in after its last `-`, 0 with none
/// (`gbxmodel_postprocess`, 0x59FBB2 to 0x59FBD9).
fn permutation_number(name: &str) -> i32 {
    match name.rsplit_once('-') {
        Some((_, digits)) if digits.bytes().all(|digit| digit.is_ascii_digit()) => digits.parse().unwrap_or(0),
        _ => 0,
    }
}

/// What each region draws of an object whose `desired permutation` is `number`,
/// 0 or less for none (Sapien 0x4A8C30). Without a number the regions are drawn
/// once, and then again by the first number that came out, so that they agree.
pub(super) fn region_permutations(model: &ObjectModel, number: i32, mut random: Option<Random>) -> Arc<[Option<u16>]> {
    let drawn = draw(model, number, &mut random);
    if number > 0 {
        return drawn.into();
    }
    let chosen = model.regions.iter().zip(&drawn).filter_map(|(region, drawn)| region.permutations.get(usize::from((*drawn)?)));
    let agreed = chosen.map(|permutation| permutation_number(&permutation.name)).find(|number| *number != 0);
    match agreed {
        Some(agreed) => draw(model, agreed, &mut random).into(),
        None => drawn.into(),
    }
}

/// One permutation of each region, evenly among those that fit `number`: those
/// it names, else those without a number. Without one, all that may be chosen
/// at random. Nothing fits: the first. Without `random` the first that fits.
fn draw(model: &ObjectModel, number: i32, random: &mut Option<Random>) -> Vec<Option<u16>> {
    let mut out = Vec::with_capacity(model.regions.len());
    for (at, region) in (0u16..).zip(&model.regions) {
        let fitting = |fits: &dyn Fn(u16, i32) -> bool| -> Vec<u16> {
            let numbered = (0u16..).zip(&region.permutations).map(|(index, permutation)| (index, permutation_number(&permutation.name)));
            numbered.filter(|(index, own)| fits(*index, *own)).map(|(index, _)| index).collect()
        };
        let fits = if number > 0 {
            let named = fitting(&|_, own| own == number);
            if named.is_empty() { fitting(&|_, own| own == 0) } else { named }
        } else {
            fitting(&|index, own| own < FIRST_ASKED_FOR && !model.not_random.contains(&(at, index)))
        };
        let pick = random.as_mut().map_or(0, |random| random.index(fits.len()));
        out.push(fits.get(pick).copied().or_else(|| (!region.permutations.is_empty()).then_some(0)));
    }
    out
}

/// The permutations of the gbxmodel `root` that are flagged `cannot be chosen
/// randomly`: region and permutation.
pub(super) fn never_random(root: &TagStruct<'_>) -> Vec<(u16, u16)> {
    let mut out = Vec::new();
    for (region, element) in (0u16..).zip(root.elements("regions")) {
        for (index, permutation) in (0u16..).zip(element.elements("permutations")) {
            if permutation.has_flag("flags", "cannot be chosen randomly") {
                out.push((region, index));
            }
        }
    }
    out
}

/// The regions of `model` that `disappear when shield is off` by the collision
/// model `collision`, and have something else to draw then (0x5AF400).
pub(super) fn shield_regions(collision: &TagStruct<'_>, model: &ObjectModel) -> Vec<u16> {
    let regions = collision.elements("regions");
    let mut out = Vec::new();
    for (index, region) in (0u16..).zip(&model.regions) {
        let own = regions.iter().find(|own| own.string_id("name").eq_ignore_ascii_case(&region.name));
        if region.permutations.len() > 1 && own.is_some_and(|own| own.has_flag("flags", "disappears when shield is off")) {
            out.push(index);
        }
    }
    out
}

/// Halo CE has no shadow mode. An object without a shadow is one whose tag says
/// so, a piece of scenery, a device or a placed equipment; `cast shadow by
/// default` gives it one all the same.
pub(super) fn shadow(object: &TagStruct<'_>, kind: ObjectType) -> ObjectShadow {
    let without = object.has_flag("flags", "does not cast shadow")
        || matches!(
            kind,
            ObjectType::Scenery
                | ObjectType::SoundScenery
                | ObjectType::Machine
                | ObjectType::Control
                | ObjectType::LightFixture
                | ObjectType::Equipment
        );
    let casts = !without || object.has_flag("flags", "cast shadow by default");
    ObjectShadow { mode: LightmapShadowMode::Always, does_not_cast: !casts, caster: None }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::object_definitions::{ModelPermutation, ModelRegion};

    fn model(regions: &[&[&str]]) -> ObjectModel {
        let permutation = |name: &&str| ModelPermutation { name: (*name).to_owned(), sections: Vec::new() };
        let region = |names: &&[&str]| ModelRegion { name: String::new(), permutations: names.iter().map(permutation).collect() };
        ObjectModel { regions: regions.iter().map(region).collect(), ..ObjectModel::default() }
    }

    fn first(names: &[&str], number: i32) -> Option<u16> {
        region_permutations(&model(&[names]), number, None)[0]
    }

    /// A placement's `desired permutation` takes each region's `-<n>`
    /// permutation, else one without a number.
    #[test]
    fn a_number_takes_the_permutation_named_by_it() {
        let names = ["base", "base-1", "base-7", "damaged-12"];
        assert_eq!(first(&names, 7), Some(2));
        assert_eq!(first(&names, 12), Some(3));
        assert_eq!(first(&names, 3), Some(0), "no -3: one without a number");
        assert_eq!(first(&names, 0), Some(0), "no number: the first");
        assert_eq!(first(&["x-1", "x-2"], 5), Some(0), "nothing fits: the first");
        assert_eq!(first(&[], 1), None);
        assert_eq!(permutation_number("head-07"), 7);
        assert_eq!(permutation_number("arm-2b"), 0, "letters after the number: none");
        assert_eq!(permutation_number("~primary-blur"), 0);
    }

    /// Without a number every permutation below 100 comes out, those flagged
    /// `cannot be chosen randomly` never.
    #[test]
    fn a_random_permutation_is_one_that_may_be_chosen() {
        let mut boulder = model(&[&["base", "round", "flat", "base-100", "broken"]]);
        boulder.not_random = vec![(0, 4)];
        let mut seen = [false; 5];
        for seed in 0..200 {
            let drawn = region_permutations(&boulder, 0, Some(Random::seeded(&[seed])))[0];
            seen[usize::from(drawn.expect("the region has permutations"))] = true;
        }
        assert_eq!(seen, [true, true, true, false, false]);
    }

    /// The first number that comes out holds for all regions.
    #[test]
    fn the_regions_of_a_unit_agree() {
        let marine = model(&[&["head-1", "head-2", "head-3"], &["arm-3", "arm-2", "arm-1"]]);
        for seed in 0..50 {
            let drawn = region_permutations(&marine, -1, Some(Random::seeded(&[seed])));
            let [Some(head), Some(arm)] = drawn[..] else { panic!("both regions draw") };
            assert_eq!(head + arm, 2, "seed {seed}");
        }
    }
}
