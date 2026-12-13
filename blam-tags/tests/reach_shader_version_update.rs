//! Reach's `shader` version update on the kit's own tags. `BLAM_TEST_HREK`
//! to the kit's root.

mod common;

use blam_tags::render_method::{
    RenderMethod, RenderMethodDefinition, RenderMethodParameterType, SHADER_VERSION,
};
use blam_tags::TagFile;

struct Kit {
    tags: std::path::PathBuf,
    definition: RenderMethodDefinition,
}

impl Kit {
    fn open() -> Option<Self> {
        let kit = common::kit("BLAM_TEST_HREK")?;
        let tags = kit.tags();
        let definition = TagFile::read(tags.join("shaders/shader.render_method_definition")).unwrap();
        Some(Self { definition: RenderMethodDefinition::from_tag(&definition).unwrap(), tags })
    }

    fn shader(&self, path: &str) -> RenderMethod {
        RenderMethod::from_tag(&TagFile::read(self.tags.join(path)).unwrap()).unwrap()
    }

    /// The name of the `misc` option `shader` has chosen, as the definition
    /// lists it; `None` when it is unset (-1).
    fn misc(&self, shader: &RenderMethod) -> Option<&str> {
        let index = self.definition.categories.iter().position(|c| c.category_name == "misc").unwrap();
        let option = usize::try_from(shader.options[index]).ok()?;
        let options = &self.definition.categories[index].options;
        Some(&options.get(option).unwrap_or_else(|| panic!("misc option {option} of {}", options.len())).option_name)
    }
}

fn value(shader: &RenderMethod, name: &str) -> Option<f32> {
    let parameter = shader.parameters.iter().find(|p| {
        p.parameter_name == name && p.parameter_type.map(|t| t.get()) == Some(RenderMethodParameterType::Real)
    })?;
    Some(match parameter.animated_parameters.first().and_then(|a| a.function.as_ref()) {
        Some(function) => function.evaluate(0.0, 0.0),
        None => parameter.real_parameter,
    })
}

/// The Spartan helmets and their template are version 6 with `misc`
/// `rotating_bitmaps_super_slow`, which the update turns off (`default`); the
/// Scorpion's wheels are version 9, rotating on purpose, and keep it.
#[test]
fn old_misc_options_turn_off_and_current_ones_stay() {
    let Some(kit) = Kit::open() else {
        eprintln!("skipping: BLAM_TEST_HREK is not set");
        return;
    };
    for path in [
        "objects/characters/spartans/shaders/spartan_helmets/spartan_helmet_default.shader",
        "objects/characters/spartans/shaders/templates/spartan_armor_template.shader",
    ] {
        let mut shader = kit.shader(path);
        assert_eq!((shader.version, kit.misc(&shader)), (6, Some("rotating_bitmaps_super_slow")), "{path} as authored");
        shader.version_update(&kit.definition);
        assert_eq!((shader.version, kit.misc(&shader)), (SHADER_VERSION, Some("default")), "{path} updated");
    }
    let mut wheels = kit.shader("objects/vehicles/human/scorpion/shaders/scorpion_wheels_left.shader");
    assert_eq!((wheels.version, kit.misc(&wheels)), (9, Some("rotating_bitmaps_super_slow")));
    let before = format!("{:?}", wheels.options);
    wheels.version_update(&kit.definition);
    assert_eq!(format!("{:?}", wheels.options), before, "a current tag is left alone");
}

/// Version 2: `specular_coefficient` is folded into the three contributions
/// and left at 1.
#[test]
fn the_specular_coefficient_moves_into_the_contributions() {
    let Some(kit) = Kit::open() else {
        return;
    };
    let path = "levels/reference/lighting_reference/shaders/light_cool.shader";
    let mut shader = kit.shader(path);
    assert_eq!(shader.version, 2);
    let coefficient = value(&shader, "specular_coefficient").expect("a coefficient to fold");
    let analytical_before = value(&shader, "analytical_specular_contribution");
    let area_before = value(&shader, "area_specular_contribution");
    // Version 3 adds `analytical_roughness` from `roughness`, and only a
    // shader below version 3 runs that step.
    let roughness = value(&shader, "roughness");
    assert!(value(&shader, "analytical_roughness").is_none(), "the step that adds it has nothing to do");
    shader.version_update(&kit.definition);
    assert_eq!(shader.version, SHADER_VERSION);
    assert!((value(&shader, "specular_coefficient").unwrap() - 1.0).abs() < 1e-5);
    let after = value(&shader, "analytical_specular_contribution").unwrap();
    let expected = analytical_before.unwrap_or(0.5) * coefficient;
    assert!((after - expected).abs() < 1e-4, "analytical {after} vs {expected}");
    // Area then loses a factor of pi at version 4.
    let area = value(&shader, "area_specular_contribution").unwrap();
    let expected = area_before.unwrap_or(0.5) * coefficient / std::f32::consts::PI;
    assert!((area - expected).abs() < 1e-4, "area {area} vs {expected}");
    assert!(value(&shader, "environment_map_specular_contribution").is_some());
    match roughness {
        Some(roughness) => {
            let added = value(&shader, "analytical_roughness").expect("version 3 adds it from roughness");
            assert!((added - roughness).abs() < 1e-5, "analytical roughness {added} vs roughness {roughness}");
        }
        None => assert!(value(&shader, "analytical_roughness").is_none(), "added with no roughness to copy"),
    }
}

/// Version 4: the area specular contribution is divided by pi.
#[test]
fn area_specular_loses_pi() {
    let Some(kit) = Kit::open() else {
        return;
    };
    let mut shader = kit.shader("levels/reference/material_samples/shaders/building/brushed_aluminum_2lobe.shader");
    assert_eq!(shader.version, 4);
    let before = value(&shader, "area_specular_contribution").unwrap();
    let roughness_before = value(&shader, "analytical_roughness");
    shader.version_update(&kit.definition);
    let after = value(&shader, "area_specular_contribution").unwrap();
    assert!((after - before / std::f32::consts::PI).abs() < 1e-5, "{before} -> {after}");
    // Version 3's step does not run on a version 4 shader.
    assert_eq!(value(&shader, "analytical_roughness"), roughness_before, "a later step touched analytical roughness");
}

/// Every step from version 0 runs on the kit's oldest shader, pinned to what
/// an HREK run measured: the version alone is set at the end whatever ran, so
/// the test checks what the steps leave behind.
///
/// `engineer_eyes` is version 0 with `cook_torrance`, `misc` `default`, a
/// roughness of 0 and no `env_roughness_scale`. The update keeps every option
/// and every authored value, and adds exactly three parameters:
/// `specular_color_by_angle`, `environment_map_specular_contribution` (0) and
/// `analytical_roughness` (version 3, from the roughness: 0, with the
/// function version 8 gives it). With no `env_roughness_scale` there is no
/// `env_roughness_offset` to derive.
#[test]
fn the_oldest_shader_comes_up_to_date() {
    let Some(kit) = Kit::open() else {
        return;
    };
    let mut shader = kit.shader("objects/characters/engineer/shaders/engineer_eyes.shader");
    assert_eq!(shader.version, 0);
    let options_before = shader.options.clone();
    let names = |shader: &RenderMethod| -> Vec<String> {
        shader.parameters.iter().map(|p| p.parameter_name.clone()).collect()
    };
    let mut expected_names = names(&shader);
    assert_eq!(value(&shader, "roughness"), Some(0.0));
    assert!(value(&shader, "env_roughness_scale").is_none());

    shader.version_update(&kit.definition);
    assert_eq!(shader.version, SHADER_VERSION);

    // Versions 0 and 6-7 rewrite options only for other choices than these.
    assert_eq!(shader.options, options_before, "the options are unchanged");
    let category = |name: &str| -> Option<&str> {
        let index = kit.definition.categories.iter().position(|c| c.category_name == name).unwrap();
        let option = usize::try_from(shader.options[index]).ok()?;
        Some(kit.definition.categories[index].options[option].option_name.as_str())
    };
    assert_eq!(category("material_model"), Some("cook_torrance"));
    assert_eq!(kit.misc(&shader), Some("default"));

    // The added parameters, in the order the steps append them.
    expected_names.extend(
        ["specular_color_by_angle", "environment_map_specular_contribution", "analytical_roughness"].map(String::from),
    );
    assert_eq!(names(&shader), expected_names);

    // Authored values the steps must leave as they were.
    for (name, authored) in [
        ("specular_coefficient", 1.0),
        ("analytical_specular_contribution", 2.0),
        ("area_specular_contribution", 0.0),
        ("self_illum_intensity", 0.4),
    ] {
        let after = value(&shader, name).unwrap_or_else(|| panic!("{name} is gone"));
        assert!((after - authored).abs() < 1e-5, "{name}: {after}, authored {authored}");
    }
    // What the steps add.
    assert_eq!(value(&shader, "environment_map_specular_contribution"), Some(0.0));
    assert_eq!(value(&shader, "analytical_roughness"), Some(0.0), "version 3 copies the roughness");
    let analytical = shader.parameters.iter().find(|p| p.parameter_name == "analytical_roughness").unwrap();
    assert!(!analytical.animated_parameters.is_empty(), "version 8 gives analytical_roughness a function");
    assert!(value(&shader, "env_roughness_offset").is_none(), "no env_roughness_scale, so no offset");
}

/// The constant color a parameter's first function holds, as ARGB.
fn constant_color(shader: &RenderMethod, name: &str) -> Option<u32> {
    let parameter = shader.parameters.iter().find(|p| {
        p.parameter_name == name && p.parameter_type.map(|t| t.get()) == Some(RenderMethodParameterType::Color)
    })?;
    let function = parameter.animated_parameters.first()?.function.as_ref()?;
    Some(function.as_blob()?.header().colors()[0])
}

/// REACH-MISSING (forge_halo's far sea): Reach's load postprocess
/// (`sub_140B32C00` → `sub_140B33B60(method, 1)`, MCC Reach Sapien) splits
/// `specular_color_by_angle` into the parts the pixel shader reads.
/// `forge_halo_terrain_water` holds only the by-angle function (graph two
/// colors: black, then ARGB 0xFF050608 in slot 3; exponent 5), so it draws
/// with `specular_tint` black and `fresnel_color` (5, 6, 8)/255, not the
/// option defaults (white, mid grey). The control: a cook-torrance shader
/// without `specular_color_by_angle` is left as it is.
#[test]
fn specular_color_by_angle_splits_into_the_tints() {
    let Some(kit) = Kit::open() else {
        eprintln!("skipping: BLAM_TEST_HREK is not set");
        return;
    };
    let mut water = kit.shader("levels/multi/forge_halo/shaders/forge_halo_terrain_water.shader");
    water.version_update(&kit.definition);
    assert_eq!((constant_color(&water, "specular_tint"), constant_color(&water, "fresnel_color")), (None, None), "as authored");
    water.specular_color_by_angle_to_components(&kit.definition);
    assert_eq!(constant_color(&water, "specular_tint"), Some(0xFF00_0000), "color 0, the normal direction");
    assert_eq!(constant_color(&water, "fresnel_color"), Some(0xFF05_0608), "color 1, slot 3, the glancing direction");
    assert_eq!(value(&water, "fresnel_curve_steepness"), Some(5.0), "the exponent");
    let mut again = water.clone();
    again.specular_color_by_angle_to_components(&kit.definition);
    assert_eq!(format!("{:?}", again.parameters), format!("{:?}", water.parameters), "running it twice changes nothing");
    let mut plain = kit.shader("shaders/invalid.shader");
    plain.version_update(&kit.definition);
    let before = format!("{:?}", plain.parameters);
    plain.specular_color_by_angle_to_components(&kit.definition);
    assert_eq!(format!("{:?}", plain.parameters), before, "control: no by-angle function, nothing changes");
}
