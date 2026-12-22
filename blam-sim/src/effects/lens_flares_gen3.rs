//! The reflections of the lens flares of Halo 3, ODST, Reach, Halo 4 and Halo 2
//! Anniversary's multiplayer: read by field name, as the kits hold several
//! layouts, and finished as each game's load finishes them ([`FlareRules`]).
//! What they draw is [`lens_flares_halo4`](crate::effects::lens_flares_halo4)'s.
//!
//! Halo 3 keeps two systems in one tag. Its load (0x1405C7D10) turns a
//! reflection with bounds into one for the legacy system, which ODST has alone;
//! Reach and Halo 4 have curves only.

use std::sync::Arc;

use blam_tags::{TagFunction, TagReferenceAt, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::effects::lens_flares::{
    FlareBounds, FlareCurve, FlarePass, FlareReflection, FlareRules, PictureOf, ReflectionColor, ReflectionFlags, SMALLEST,
};
use crate::math::function_definitions::tag_function_at;

/// The curves one reflection draws by.
struct ReflectionCurves {
    radius: FlareCurve,
    scale: [FlareCurve; 2],
    brightness: FlareCurve,
    /// They are the tag's bounds: Halo 3's legacy pass and ODST's draw them.
    by_bounds: bool,
}

impl ReflectionCurves {
    /// None for a reflection that lacks a curve its game reads.
    fn read(reflection: &TagStruct<'_>, rules: &FlareRules) -> Option<Self> {
        let radius = reflection.bounds("radius");
        let brightness = reflection.bounds("brightness");
        let any_set = radius.iter().chain(&brightness).any(|bound| *bound != 0.0);
        let brightness = match rules.bounds {
            FlareBounds::Only => Some(FlareCurve::Fraction(brightness)),
            // The upgrade clamps each bound, not the value between them.
            FlareBounds::BeforeCurves if any_set => Some(FlareCurve::Bounds(brightness.map(|bound| bound.clamp(0.0, 1.0)))),
            FlareBounds::BeforeCurves | FlareBounds::Unread => None,
        };
        if let Some(brightness) = brightness {
            return Some(Self { radius: FlareCurve::Bounds(radius), scale: [FlareCurve::WHOLE, FlareCurve::WHOLE], brightness, by_bounds: true });
        }
        let curve = |name: &str| reflection_function(reflection, name).map(FlareCurve::Function);
        let stretch = |name: &str| if rules.stretch_curves { curve(name) } else { Some(FlareCurve::WHOLE) };
        Some(Self {
            radius: curve("radius curve")?,
            scale: [stretch("scale curve X")?, stretch("scale curve Y")?],
            brightness: curve("brightness curve")?,
            by_bounds: false,
        })
    }
}

/// The function of a reflection's curve `name`.
fn reflection_function(reflection: &TagStruct<'_>, name: &str) -> Option<Arc<TagFunction>> {
    tag_function_at(&reflection.descend(name)?, "function").map(Arc::new)
}

fn read_flags(reflection: &TagStruct<'_>, rules: &FlareRules) -> ReflectionFlags {
    let set = |option: &str| reflection.has_flag("flags", option);
    let placed = |option: &str| rules.placement_flags && set(option);
    ReflectionFlags {
        rotate_from_center: set("rotate from center of screen"),
        radius_by_distance: set("radius scaled by distance"),
        radius_by_occlusion: set("radius scaled by occlusion factor"),
        ignore_light_color: set("ignore external color"),
        lock_x: placed("lock to flare X"),
        lock_y: placed("lock to flare Y"),
        proximity_input: placed("proximity to center as function input"),
        mirror: placed("mirror across flare"),
        flip_u: placed("flip U coordinate"),
        flip_v: placed("flip V coordinate"),
        ..ReflectionFlags::default()
    }
}

/// The power of a reflection's hot center as the load leaves it (Halo 3
/// 0x1405C7D10, Reach 0x14064EA60).
fn tint_power(stored: f32, version: i64, rules: &FlareRules) -> f32 {
    if rules.upgrades_unversioned && version != 0 {
        return stored;
    }
    let power = rules.default_tint_power.filter(|_| stored <= SMALLEST).unwrap_or(stored);
    if rules.upgrades_unversioned { power + 1.0 } else { power }
}

/// The reflections of the flare in `root` whose map is `bitmap`, and which of
/// them its square is as large as (`None`: one that was left out).
///
/// A reflection without a curve its game reads, or without a picture, draws
/// nothing and is left out.
pub(crate) fn read_reflections(
    root: &TagStruct<'_>,
    rules: &FlareRules,
    bitmap: Option<TagReferenceAt<'_>>,
    picture_of: &PictureOf<'_>,
) -> (Vec<FlareReflection>, Option<u16>) {
    let mut reflections = Vec::new();
    // Each tag reflection's place among those kept, so the tag's occlusion
    // index still names the reflection it meant once some are left out.
    let mut kept: Vec<Option<u16>> = Vec::new();
    for reflection in root.elements("reflections") {
        if !rules.every_reflection && !kept.is_empty() {
            break;
        }
        // Gone before the occlusion index is read (Halo 3 0x1405C8070, Halo 4
        // 0x1406E91A0).
        if rules.drops_disabled && reflection.has_flag("flags", "disabled for debugging") {
            continue;
        }
        let read = read_reflection(&reflection, rules, bitmap, picture_of);
        kept.push(read.as_ref().map(|_| reflections.len() as u16));
        reflections.extend(read);
    }
    let tested = kept_reflection(&kept, root.int("occlusion reflection index"));
    (reflections, tested)
}

fn read_reflection(
    reflection: &TagStruct<'_>,
    rules: &FlareRules,
    bitmap: Option<TagReferenceAt<'_>>,
    picture_of: &PictureOf<'_>,
) -> Option<FlareReflection> {
    let own_map = rules.bitmap_override.and_then(|field| reflection.reference(field));
    let curves = ReflectionCurves::read(reflection, rules)?;
    let (image, aspect) = picture_of(own_map.or(bitmap)?, reflection.int("bitmap index") as u16)?;
    let mut flags = read_flags(reflection, rules);
    flags.proximity_input &= !curves.by_bounds;
    let asks_for_legacy = rules.bounds == FlareBounds::BeforeCurves && reflection.has_flag("flags", "use legacy H3 flares system");
    Some(FlareReflection {
        flags,
        pass: if asks_for_legacy || curves.by_bounds { FlarePass::Legacy } else { rules.pass },
        bitmap: own_map.map(|at| TagReference { group: Some(at.group), path: at.name.to_owned() }),
        image: Some(image),
        aspect,
        position: reflection.real("axis offset"),
        offset_bounds: reflection.bounds("offset bounds"),
        rotation_offset: reflection.real("rotation offset").to_radians(),
        radius: curves.radius,
        scale: curves.scale,
        brightness: curves.brightness,
        color: reflection_function(reflection, "color curve")
            .map_or_else(|| ReflectionColor::Constant(reflection.rgb("color")), ReflectionColor::Curve),
        modulation: reflection.real("modulation factor"),
        tint_power: tint_power(reflection.real("tint power"), reflection.int("version"), rules),
    })
}

/// The kept reflection the tag's index names: a negative index, or a game
/// without the field, the first; one past the end the last; none for one that
/// was left out.
fn kept_reflection(kept: &[Option<u16>], index: i64) -> Option<u16> {
    match kept.get(usize::try_from(index.max(0)).unwrap_or(usize::MAX)) {
        Some(place) => *place,
        None => kept.iter().rev().flatten().next().copied(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::lens_flares::{LensFlareDefinition, OcclusionSize};
    use crate::tag_files::test_kits;
    use blam_tags::game::GameId;

    /// The tag's occlusion index still names its reflection once an earlier one
    /// is left out, names none when its own was, and past the end the last.
    #[test]
    fn the_occlusion_index_follows_its_reflection_past_those_left_out() {
        let kept = [None, Some(0), Some(1)];
        assert_eq!([2, 0, -3, 7].map(|index| kept_reflection(&kept, index)), [Some(1), None, None, Some(1)]);
        assert_eq!(kept_reflection(&[], 0), None);
    }

    /// Halo 3 and ODST give a missing power 4; Reach only to a reflection from
    /// before its `version`, whose every power is one more after it.
    #[test]
    fn a_missing_tint_power_is_made_up_by_the_load() {
        assert_eq!([0.0, 10.0].map(|power| tint_power(power, 0, &FlareRules::HALO3)), [4.0, 10.0]);
        assert_eq!([0.0, 10.0].map(|power| tint_power(power, 0, &FlareRules::REACH)), [5.0, 11.0]);
        assert_eq!([0.0, 10.0].map(|power| tint_power(power, 1, &FlareRules::REACH)), [0.0, 10.0]);
        assert_eq!([0.0, 10.0].map(|power| tint_power(power, 0, &FlareRules::HALO4)), [0.0, 10.0]);
    }

    fn kit_flare(game: GameId, path: &str) -> Option<Arc<LensFlareDefinition>> {
        let kit = test_kits::kit(game)?;
        let flare = kit.tags().runtime::<LensFlareDefinition>((b"lens", path), &());
        Some(flare.unwrap_or_else(|error| panic!("{path}: {error}")))
    }

    /// REACH-B26: stored without a power and from before the version, the
    /// Scorpion's headlight draws at 5.
    #[test]
    fn reachs_scorpion_headlight_has_the_upgraded_power() {
        let Some(flare) = kit_flare(GameId::HaloReach, r"objects\vehicles\human\scorpion\fx\running\headlight") else { return };
        assert!(flare.reflections.iter().any(|reflection| reflection.tint_power == 5.0), "{:?}", flare.reflections);
    }

    /// H4-B30: one of its three reflections is switched off.
    #[test]
    fn halo_4_drops_the_reflections_its_author_switched_off() {
        let path = r"levels\dlc\ff155_breach\fx\lensflares\parts\bre_dig_int_floor_flare_glow";
        let Some(flare) = kit_flare(GameId::Halo4, path) else { return };
        assert_eq!(flare.reflections.len(), 2);
        assert!(matches!(flare.occlusion.size, OcclusionSize::Reflection(Some(at)) if at < 2), "{:?}", flare.occlusion);
    }
}
