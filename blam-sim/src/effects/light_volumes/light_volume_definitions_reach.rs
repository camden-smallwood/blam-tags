//! Reach's light volume level of detail, which Halo 4 has too, and its
//! precompiled profiles.

use blam_tags::TagStruct;

use super::light_volume_definitions::MOST_PROFILES;
use super::light_volume_properties::{Gen3VolumeProperty, VolumeProperties};
use crate::effects::particles::rules::POSTPROCESS_EPSILON as EPSILON;

/// Reach's postprocess (tool 0x140DD0FA0): an `LOD out distance` of none
/// is this far.
const DEFAULT_LOD_OUT: f32 = 20.0;

/// Reach's `LOD in distance` and the rest, as `postprocess` (tool
/// 0x140DD0FA0) leaves them, for `calc_lod_amount`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistanceVolumeLod {
    pub near: f32,
    pub feather_in: f32,
    pub inverse_in: f32,
    pub far: f32,
    pub feather_out: f32,
    pub inverse_out: f32,
    /// `lod always 1.0`, which with `lod enabled` draws nothing.
    pub always_one: bool,
}

impl DistanceVolumeLod {
    /// With `lod enabled` only; the inverses are the postprocess's, which a
    /// tag on disk holds 0 for.
    pub(super) fn read(element: TagStruct<'_>) -> Option<Self> {
        if !element.has_flag("flags", "lod enabled") {
            return None;
        }
        let near = [element.real("LOD in distance"), element.real("LOD feather in delta")];
        let far = [element.real("LOD out distance"), element.real("LOD feather out delta")];
        Some(Self::postprocessed(near, far, element.has_flag("flags", "lod always 1.0")))
    }

    /// `postprocess` (reach-tool `light_volume_definitions.cpp` l.175–195):
    /// an out distance of none is 20, an in distance at least epsilon, and
    /// each inverse over a feather of at least epsilon.
    fn postprocessed([near, feather_in]: [f32; 2], [far, feather_out]: [f32; 2], always_one: bool) -> Self {
        Self {
            near: near.max(EPSILON),
            feather_in,
            inverse_in: feather_in.max(EPSILON).recip(),
            far: if far.abs() < EPSILON {
                DEFAULT_LOD_OUT
            } else {
                far
            },
            feather_out,
            inverse_out: feather_out.max(EPSILON).recip(),
            always_one,
        }
    }
}

/// `c_light_volume_definition::calc_lod_amount` (the 360's 0x82EC77D0, MCC
/// sub_14029B0D0) at `distance` from the eye. `lod same in splitscreen`
/// only skips `x_distance_lod_scale`, which is 1 for one view \[inferred\].
pub(super) fn lod_amount(lod: Option<&DistanceVolumeLod>, distance: f32) -> f32 {
    let Some(lod) = lod else {
        return 1.0;
    };
    // Sic: with `lod enabled`, `always 1.0` comes out 0, in both builds.
    if lod.always_one || distance <= lod.near || distance >= lod.far {
        return 0.0;
    }
    if distance < lod.near + lod.feather_in {
        (distance - lod.near) * lod.inverse_in
    } else if distance > lod.far - lod.feather_out {
        (lod.far - distance) * lod.inverse_out
    } else {
        1.0
    }
}

/// Reach's `max profile count` (tool 0x140DD0FA0): the most profiles the
/// two per-volume settings can make, 0 to 128, a NaN none.
fn max_profile_count(density: &Gen3VolumeProperty, length: &Gen3VolumeProperty) -> usize {
    let most = (density.range_most() * length.range_most()).max(0.0);
    // `max(0.0)` above turns a NaN product into 0, so the comparison is total.
    if most >= MOST_PROFILES as f32 {
        MOST_PROFILES as usize
    } else {
        most as i64 as usize
    }
}

/// `postprocess_build_precompiled_verts_if_needed` (tool 0x140DD2080, the
/// 360's 0x82EC6E58): how many rows a volume bakes. Unless `disable
/// precompiled profiles`, one that `force precompile profiles` or whose eight
/// properties read nothing but the profile's place bakes as many as it can
/// make. Asked before the postprocess narrows the inputs.
pub(super) fn precompiled_rows(element: TagStruct<'_>, properties: &VolumeProperties) -> Option<usize> {
    let flagged = |wanted: &str| element.has_flag("flags", wanted);
    let profile_only = || !properties.all().iter().any(|property| property.reads_more_than_its_place());
    if flagged("disable precompiled profiles") || !(flagged("force precompile profiles") || profile_only()) {
        return None;
    }
    Some(max_profile_count(&properties.density, &properties.length)).filter(|most| *most != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Between its feathers all of it, over them a share, past them nothing;
    /// `lod always 1.0` is nothing at any distance.
    #[test]
    fn the_amount_follows_the_eye() {
        let lod = DistanceVolumeLod::postprocessed([1.0, 2.0], [0.0, 5.0], false);
        assert_eq!(lod.far, DEFAULT_LOD_OUT);
        for (distance, amount) in [(1.0, 0.0), (2.0, 0.5), (10.0, 1.0), (17.5, 0.5), (20.0, 0.0)] {
            assert!((lod_amount(Some(&lod), distance) - amount).abs() < 1e-6, "{distance}");
        }
        assert_eq!(lod_amount(Some(&DistanceVolumeLod { always_one: true, ..lod }), 10.0), 0.0);
        assert_eq!(lod_amount(None, 1e6), 1.0);
    }

    /// The postprocess (tool 0x140DD0FA0, reach-tool `light_volume_definitions.cpp`
    /// l.175-194): an in distance under epsilon becomes epsilon, each inverse is
    /// over a feather of at least epsilon, and a given out distance stays.
    #[test]
    fn reachs_postprocess_fills_in_lod_distances_and_inverses() {
        let lod = DistanceVolumeLod::postprocessed([0.0, 0.0], [0.0, 10.0], false);
        assert_eq!(lod.near, EPSILON);
        assert_eq!(lod.inverse_in, EPSILON.recip());
        assert_eq!(lod.inverse_out, 0.1);
        assert_eq!(lod.feather_in, 0.0, "the feather itself is kept as given");
        assert_eq!(DistanceVolumeLod::postprocessed([5.0, 2.0], [15.0, 10.0], false).far, 15.0);
        assert_eq!(DistanceVolumeLod::postprocessed([5.0, 2.0], [15.0, 10.0], false).near, 5.0);
    }

    /// `max profile count`: density's most times length's most, 0 for a
    /// negative or NaN product, held to 128.
    #[test]
    fn the_max_profile_count_is_the_most_the_two_can_make() {
        use super::super::light_volume_properties::Gen3VolumeInput;
        use super::super::light_volume_properties::tests::{fixed, reading};
        assert_eq!(max_profile_count(&fixed(2.0), &fixed(3.5)), 7);
        assert_eq!(max_profile_count(&reading(Gen3VolumeInput::Age, 1.0, 4.0), &fixed(3.0)), 12, "a curve's high end");
        assert_eq!(max_profile_count(&fixed(100.0), &fixed(100.0)), MOST_PROFILES as usize);
        assert_eq!(max_profile_count(&fixed(-1.0), &fixed(3.0)), 0);
        assert_eq!(max_profile_count(&fixed(f32::NAN), &fixed(3.0)), 0);
    }

    /// `postprocess_build_precompiled_verts_if_needed` (tool 0x140DD2080): a
    /// volume bakes when its properties read only the profile's place, or when
    /// forced, never when disabled, and not when it can make no profile.
    #[test]
    fn a_reach_volume_reading_only_its_place_precompiles_up_to_its_max() {
        use blam_tags::TagFile;

        use super::super::light_volume_properties::Gen3VolumeInput;
        use super::super::light_volume_properties::tests::{fixed, reading};

        let element_with = |flags: &[&str]| {
            let mut tag =
                TagFile::new(blam_tags::test_kits::definitions_root().join("haloreach_mcc/light_volume_system.json")).unwrap();
            tag.root_mut().field_path_mut("light_volumes").unwrap().as_block_mut().unwrap().add_element();
            for flag in flags {
                let mut root = tag.root_mut();
                let mut field = root.field_path_mut("light_volumes[0]/flags").unwrap();
                field.flag_mut(flag).unwrap_or_else(|| panic!("no {flag}")).set(true).unwrap();
            }
            tag
        };
        let place = reading(Gen3VolumeInput::Percentile, 0.0, 1.0);
        let properties = |density: f32, alpha: Gen3VolumeProperty| VolumeProperties {
            length: fixed(4.0),
            offset: fixed(0.0),
            density: fixed(density),
            profile_length: fixed(1.0),
            thickness: place.clone(),
            color: place.clone(),
            alpha,
            intensity: place.clone(),
        };
        let rows = |flags: &[&str], properties: &VolumeProperties| {
            let tag = element_with(flags);
            let element = tag.root().elements("light_volumes")[0];
            precompiled_rows(element, properties)
        };
        let only_place = properties(1.0, place.clone());
        assert_eq!(rows(&[], &only_place), Some(4));
        assert_eq!(rows(&[], &properties(0.0, place.clone())), None, "no rows to bake");
        assert_eq!(rows(&["disable precompiled profiles"], &only_place), None);
        let live = properties(1.0, reading(Gen3VolumeInput::Age, 0.0, 1.0));
        assert_eq!(rows(&[], &live), None, "the alpha reads the age");
        assert_eq!(rows(&["force precompile profiles"], &live), Some(4));
        assert_eq!(rows(&["force precompile profiles", "disable precompiled profiles"], &live), None);
    }
}
