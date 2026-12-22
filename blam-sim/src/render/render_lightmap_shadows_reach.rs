//! Which of Reach's objects cast a shadow map of their own, and with which
//! bias. Choice, camera and box of the map are the same as in Halo 3
//! ([`render_lightmap_shadows`](crate::render::render_lightmap_shadows)).

use std::f32::consts::PI;

use blam_tags::TagStruct;

use crate::objects::object_placement::ObjectType;
use crate::render::render_lightmap_shadows::ShadowCasterRules;

/// What the load step of the `model` tag puts in for a `shadow slope scale
/// bias` of 0 (X `0x831E9CF8`, reach_tag_test `0x140283E60`): a share of the
/// whole depth, and radians. The slope is never 0 after it, so the caster's
/// draw (X `0x82735130`) always takes the model's own pair.
const DEFAULT_BIAS: [f32; 2] = [0.002, 1.414];

impl ShadowCasterRules {
    /// The rules of a Reach object that hangs on nothing. `object`, `model`:
    /// root structs of the two tags. `None`: it casts no map.
    ///
    /// By `render_object_has_lightmap_shadow` (haloreach.dll `0x18046F9C4`, at
    /// `0x18046FA76`; X `0x827501C0`): `default` casts for bipeds and vehicles
    /// alone, where Halo 3 has weapons too; `never` for nothing; `always` and
    /// `blur` for all but equipment, projectiles and sound scenery.
    pub fn reach(kind: ObjectType, object: &TagStruct<'_>, model: Option<&TagStruct<'_>>) -> Option<Self> {
        let holder = object.holder_of("lightmap shadow mode")?;
        let casts = match &*holder.option("lightmap shadow mode") {
            "never" => false,
            "always" | "blur" => !matches!(kind, ObjectType::Equipment | ObjectType::Projectile | ObjectType::SoundScenery),
            _ => matches!(kind, ObjectType::Biped | ObjectType::Vehicle),
        };
        (casts && !holder.has_flag("flags", "does not cast shadow")).then(|| Self { blob: false, bias: model.map_or(DEFAULT_BIAS, model_bias) })
    }
}

/// Constant and slope of a `model` tag. The slope stands there in degrees, 81
/// in most models, which is 1.414 radians.
fn model_bias(model: &TagStruct<'_>) -> [f32; 2] {
    let slope = model.real("shadow slope scale bias");
    if slope == 0.0 { DEFAULT_BIAS } else { [model.real("shadow depth compare bias"), slope * (PI / 180.0)] }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::{TagFieldData, TagFile};

    fn tag(group: &str) -> TagFile {
        TagFile::new(blam_tags::test_kits::definition(&format!("haloreach_mcc/{group}.json"))).expect("a definition")
    }

    /// A slope of 0 takes the pair, whatever the depth bias says; a set one is
    /// turned to radians and takes the tag's depth bias, 0 too.
    #[test]
    fn a_slope_of_zero_takes_the_default_pair() {
        let mut model = tag("model");
        let set = |model: &mut TagFile, name: &str, value: f32| {
            let mut root = model.root_mut();
            let mut field = root.field_path_mut(name).expect("the model's field");
            field.set(TagFieldData::Real(value)).expect("a real");
        };
        set(&mut model, "shadow slope scale bias", 0.0);
        set(&mut model, "shadow depth compare bias", 0.5);
        assert_eq!(model_bias(&model.root()), DEFAULT_BIAS);
        set(&mut model, "shadow slope scale bias", 81.0);
        set(&mut model, "shadow depth compare bias", 0.0);
        let [constant, slope] = model_bias(&model.root());
        assert_eq!(constant, 0.0);
        assert!((slope - 1.413_7).abs() < 1e-4, "{slope}");
    }

    /// An untouched definition is in mode `default`.
    #[test]
    fn by_default_bipeds_and_vehicles_cast() {
        let casts = |kind, group: &str| ShadowCasterRules::reach(kind, &tag(group).root(), None).is_some();
        assert!(casts(ObjectType::Biped, "biped"));
        assert!(casts(ObjectType::Vehicle, "vehicle"));
        assert!(!casts(ObjectType::Weapon, "weapon"));
        assert!(!casts(ObjectType::Scenery, "scenery"));
    }
}
