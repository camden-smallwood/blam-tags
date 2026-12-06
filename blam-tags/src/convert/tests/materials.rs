//! Tests of materials: render-method slots, default materials and parameter seeding.

use super::*;

/// How many of the kit's particles the conversion sweep covers. The layout
/// is schema-derived and so identical for every one of them; the corpus is
/// there for the *values* — a tag whose references do not survive, or one
/// the walk trips over. Bounded because the point is reached long before
/// Reach's 1,160th particle.
const SWEPT_PARTICLES: usize = 256;

/// A Reach particle converts into Halo 4 with its render method described,
/// from the definitions alone.
///
/// The generated-layout path is the one under test, so the template index is
/// deliberately withheld: with a kit template the layout comes from a
/// game-authored tag and the schema import never runs. Without one it does,
/// and until the template fold it produced a `shader_particle_struct_definition`
/// of 52 bytes — no `definition`, no `options`, no `parameters`, no
/// `postprocess` — which is the tag Bonobo refused to open.
///
/// References are asserted alongside the struct because the two failed
/// together: the render method's `definition` and `reference` are tag
/// references *inside* the bytes the old importer charged to a `tmpl`
/// custom, so a hole meant a particle that named nothing. No shipped Halo 4
/// particle has zero references.
///
/// Ignored by default — it needs loose Halo Reach tags.
///
/// Run with:
///   BLAM_TEST_HREK=~/Halo/haloreach_mcc cargo test a_reach_particle_converts -- --ignored
#[test]
#[ignore = "requires the Halo Reach editing kit; set BLAM_TEST_HREK to its root"]
fn a_reach_particle_converts_into_halo_4_with_its_render_method_described() {
    let Some(tags) = kit_tags("BLAM_TEST_HREK") else { return };
    let root = tags.display();
    let mut particles: Vec<PathBuf> = walk_files(&tags)
        .into_iter()
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("particle")))
        .collect();
    particles.sort();
    particles.truncate(SWEPT_PARTICLES);
    assert!(!particles.is_empty(), "no particles under {root}");

    let mut converted = 0usize;
    for path in &particles {
        let Ok(source) = crate::TagFile::read(path) else { continue };
        let mut source_references = Vec::new();
        collect_reference_values(source.root(), "", &mut source_references);

        let draft = analyze(
            &source,
            "haloreach_mcc",
            "halo4_mcc",
            &locate_definitions_root(),
            None,
            &ConversionOptions::default(),
        )
        .unwrap_or_else(|e| panic!("convert {}: {e}", path.display()));
        // No template index was offered, so the generated path is what is
        // under test; that holds by construction and needs no assertion.

        let definitions = draft.tag.definitions();
        let shader = definitions
            .root_struct()
            .fields()
            .find(|field| field.name() == "actual shader?")
            .and_then(|field| field.as_struct())
            .unwrap_or_else(|| panic!("{}: no `actual shader?` struct", path.display()));
        assert_eq!(shader.name(), "shader_particle_struct_definition");
        assert_eq!(shader.size(), 152, "{}: the render method's base is missing", path.display());
        let names: Vec<String> = shader.fields().map(|f| f.name().to_owned()).collect();
        for expected in ["definition", "options", "parameters", "postprocess"] {
            assert!(
                names.iter().any(|n| n == expected),
                "{}: no {expected:?} in {names:?}",
                path.display()
            );
        }

        if !source_references.is_empty() {
            let mut references = Vec::new();
            collect_reference_values(draft.tag.root(), "", &mut references);
            assert!(
                !references.is_empty(),
                "{}: names nothing after conversion; {} references went in",
                path.display(),
                source_references.len()
            );
        }
        converted += 1;
    }
    assert!(converted > 0, "nothing converted");
    eprintln!("converted {converted} of {} Reach particles", particles.len());
}

/// A big-endian tag into its own profile goes through the routed entry
/// point the same way it goes through the direct one, instead of being
/// told to choose a different profile.
/// A seeded material parameter takes its type from the source's own
/// `parameter type` by name, not from which value fields its block
/// declares: every render-method parameter has a `real` field, so the old
/// inference typed an int or bool input as real.
#[test]
fn a_seeded_parameter_keeps_the_type_its_source_declared() {
    let with_type = |name: &str| {
        vec![
            ("parameter type".to_owned(), TagFieldData::LongEnum { value: 3, name: Some(name.to_owned()) }),
            ("real".to_owned(), TagFieldData::Real(0.0)),
            ("int/bool".to_owned(), TagFieldData::Real(0.0)),
        ]
    };
    assert_eq!(inferred_parameter_type(&with_type("int")).as_deref(), Some("int"));
    assert_eq!(inferred_parameter_type(&with_type("bool")).as_deref(), Some("bool"));
    assert_eq!(inferred_parameter_type(&with_type("argb color")).as_deref(), Some("color"));
    // With no declared type, the values are all there is to go on.
    let untyped = vec![("real".to_owned(), TagFieldData::Real(0.0))];
    assert_eq!(inferred_parameter_type(&untyped).as_deref(), Some("real"));
}

/// An option is written by its name, resolved against the field's own
/// list, so `int` lands on whatever index the target profile gives it.
#[test]
fn a_parameter_type_is_written_by_option_name() {
    let mut tag = TagFile::new(locate_definitions_root().join("halo4_mcc/material.json"))
        .expect("Halo 4 material schema");
    let mut root = tag.root_mut();
    let mut field = root.field_mut("material parameters").expect("material parameters");
    let mut block = field.as_block_mut().expect("a block");
    let index = block.add_element();
    let mut element = block.element_mut(index).expect("the new element");
    set_named_enum_option(&mut element, "parameter type", "color");
    let options = element.as_ref().field("parameter type").and_then(|field| field.options());
    let Some(TagOptions::Enum { names, current }) = options else { panic!("parameter type is an enum") };
    let current = current.expect("a stored option") as usize;
    assert_eq!(names[current], "color");
    // A name the field does not have leaves it alone.
    set_named_enum_option(&mut element, "parameter type", "no such kind");
    let unchanged = element.as_ref().field("parameter type").and_then(|field| field.options());
    assert!(matches!(unchanged, Some(TagOptions::Enum { current: Some(value), .. }) if value as usize == current));
}

/// A short Reach render method is padded to what Halo 4's rmdf requires.
///
/// Reported as `smoke_fiery_large.particle` converting but not opening in
/// Halo 4's mod tools. A render method's `options` block holds one entry per
/// category of the `render_method_definition` it points at, so its length is
/// dictated by the destination, not by the source. Reach tolerates a short
/// one — 30 of 400 shipped Reach particles carry 9 where their own rmdf
/// declares 10 — and Halo 4 does not: all 900 shipped Halo 4 particles carry
/// exactly 10. A faithful copy of one of those 30 is therefore a tag Halo 4
/// cannot open.
///
/// The premise is asserted, not assumed: the source must be short. A kit
/// that ships no short particle gets one made from a full particle with its
/// last option dropped, so the test never passes on a tag that needed no
/// padding.
///
/// Self-skips without the kits.
#[test]
fn a_short_reach_render_method_is_padded_for_halo_4() {
    let (Some(reach), Some(h4)) = (
        kit_tags("BLAM_TEST_HREK"),
        kit_tags("BLAM_TEST_H4EK"),
    ) else {
        eprintln!("skipping: needs HREK and H4EK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = u32::from_be_bytes(*b"prt3");
    let options_of = |tag: &TagFile| -> Option<usize> {
        tag.root()
            .fields()
            .find_map(|field| field.as_struct().filter(|v| is_render_method_struct(*v)))
            .and_then(|value| {
                value
                    .fields()
                    .find(|field| clean_field_key(field.name()) == "options")
                    .and_then(|field| field.as_block())
                    .map(|block| block.len())
            })
    };

    let groups = GameTagIndex::load(&definitions, "halo4_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h4, &groups);
    // What Halo 4 requires, taken from its own shipped tags rather than
    // hard-coded: the number is a property of the kit's rmdf.
    let required = tags_with_extension(&h4, "particle")
        .into_iter()
        .take(20)
        .find_map(|path| TagFile::read(&path).ok().and_then(|tag| options_of(&tag)));
    let Some(required) = required else {
        eprintln!("skipping: no readable H4EK particle");
        return;
    };

    let short = tags_with_extension(&reach, "particle")
        .into_iter()
        .take(400)
        .find_map(|path| {
            let tag =
                read_tag_for_conversion(&path, Some("haloreach_mcc"), Some(&definitions), group_tag)
                    .ok()?;
            options_of(&tag)
                .filter(|count| *count < required)
                .map(|count| (path, tag, count))
        });
    // A kit that ships no short particle (one HREK install carries 10 in
    // all 1,160) is not a reason to skip: drop the last option from a full
    // one, which is the shape the report was about, so the padding is
    // still exercised.
    let (path, source, source_options) = short.unwrap_or_else(|| {
        let path = tags_with_extension(&reach, "particle")
            .into_iter()
            .next()
            .expect("HREK has a particle");
        let mut tag =
            read_tag_for_conversion(&path, Some("haloreach_mcc"), Some(&definitions), group_tag)
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        let (method_name, options_name) = {
            let root = tag.root();
            let method = root
                .fields()
                .find(|field| field.as_struct().is_some_and(is_render_method_struct))
                .expect("a Reach particle holds a render method");
            let options = method
                .as_struct()
                .and_then(|value| value.fields().find(|field| clean_field_key(field.name()) == "options"))
                .expect("a render method has options");
            (method.name().to_owned(), options.name().to_owned())
        };
        {
            let mut root = tag.root_mut();
            let mut method_field = root.field_mut(&method_name).expect("render method field");
            let mut method = method_field.as_struct_mut().expect("render method struct");
            let mut options_field = method.field_mut(&options_name).expect("options field");
            let mut options = options_field.as_block_mut().expect("options block");
            assert_eq!(options.len(), required, "the premise: a full particle to shorten");
            options.delete_element(required - 1).expect("drop the last option");
        }
        let count = options_of(&tag).expect("options after the cut");
        (path, tag, count)
    });
    assert!(source_options < required, "the source must be short of {required}");

    let draft = analyze(
        &source,
        "haloreach_mcc",
        "halo4_mcc",
        &definitions,
        Some(&templates),
        &ConversionOptions::default(),
    )
    .unwrap_or_else(|error| panic!("{}: {error}", path.display()));

    assert_eq!(
        options_of(&draft.tag),
        Some(required),
        "{}: {source_options} options in, and Halo 4 needs {required}",
        path.display()
    );
    // Padding silently would hide that the source had no opinion about those
    // slots, which is the thing an author needs to know.
    assert!(
        draft
            .report
            .issues
            .iter()
            .any(|issue| issue.message.contains("render-method options")),
        "{}: the padding should be reported",
        path.display()
    );
    // And a source that was already the right length is left alone.
    let full = tags_with_extension(&reach, "particle")
        .into_iter()
        .take(400)
        .find_map(|path| {
            let tag =
                read_tag_for_conversion(&path, Some("haloreach_mcc"), Some(&definitions), group_tag)
                    .ok()?;
            options_of(&tag).filter(|count| *count == required).map(|_| tag)
        });
    if let Some(full) = full {
        let draft = analyze(
            &full,
            "haloreach_mcc",
            "halo4_mcc",
            &definitions,
            Some(&templates),
            &ConversionOptions::default(),
        )
        .unwrap();
        assert_eq!(options_of(&draft.tag), Some(required));
        assert!(
            !draft
                .report
                .issues
                .iter()
                .any(|issue| issue.message.contains("render-method options")),
            "a full-length source needs no padding and should not be reported as padded"
        );
    }
    eprintln!(
        "{}: {source_options} -> {required} render-method options",
        path.display()
    );
}

/// A particle converted into Halo 4 arrives with a material to draw with.
///
/// Halo 4 puts a `material` beside the render method and Reach has no such
/// thing, so the reference lands null. That opens — 7 of 900 shipped Halo 4
/// particles are the same — but the particle has no material, so the default
/// is a starting point the author can redirect, and it is reported as one.
///
/// Also checks the pieces that make the default *safe*: it is only applied
/// where the conversion left nothing, and it names a tag the kit ships.
///
/// Self-skips without the kits.
#[test]
fn a_particle_converted_into_halo_4_gets_a_default_material() {
    let (Some(reach), Some(h4)) = (
        kit_tags("BLAM_TEST_HREK"),
        kit_tags("BLAM_TEST_H4EK"),
    ) else {
        eprintln!("skipping: needs HREK and H4EK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = u32::from_be_bytes(*b"prt3");
    let material_shader = |tag: &TagFile| -> Option<(u32, String)> {
        tag.root()
            .fields()
            .find_map(|field| field.as_struct().filter(|v| is_material_struct(*v)))
            .and_then(|value| {
                value
                    .fields()
                    .find(|inner| clean_field_key(inner.name()) == "material shader")
                    .and_then(|inner| match inner.value() {
                        Some(TagFieldData::TagReference(reference)) => {
                            reference.group_tag_and_name
                        }
                        _ => None,
                    })
            })
    };

    let Some(source_path) = tags_with_extension(&reach, "particle").into_iter().next() else {
        eprintln!("skipping: HREK ships no particle");
        return;
    };
    // An installed-but-empty kit is a real state - a user clearing theirs to
    // test an empty-kit import - and it is not this test's subject.
    if !h4
        .join("shaders/material_shaders/fx/particle_base.material_shader")
        .is_file()
    {
        eprintln!("skipping: H4EK ships no material shaders");
        return;
    }
    let source =
        read_tag_for_conversion(&source_path, Some("haloreach_mcc"), Some(&definitions), group_tag)
            .unwrap();
    // The premise: Reach has nothing of the sort to carry.
    assert!(
        material_shader(&source).is_none(),
        "{}: Reach is not expected to declare a material",
        source_path.display()
    );

    let groups = GameTagIndex::load(&definitions, "halo4_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h4, &groups);
    let draft = analyze(
        &source,
        "haloreach_mcc",
        "halo4_mcc",
        &definitions,
        Some(&templates),
        &ConversionOptions::default(),
    )
    .unwrap_or_else(|error| panic!("{}: {error}", source_path.display()));

    let (group, path) = material_shader(&draft.tag)
        .unwrap_or_else(|| panic!("{}: no material shader", source_path.display()));
    assert_eq!(format_group_tag(group), "mats");
    assert_eq!(path, r"shaders\material_shaders\fx\particle_base");
    // A default that names a tag the kit does not ship is worse than none.
    // Checked against the path the converter wrote, not the one the skip
    // guard above already proved exists.
    let written = h4.join(format!("{}.material_shader", path.replace('\\', "/")));
    assert!(written.is_file(), "the default names a tag H4EK does not ship: {}", written.display());
    assert!(
        draft
            .report
            .issues
            .iter()
            .any(|issue| issue.message.contains("particle_base")),
        "the default should be reported as a starting point"
    );

    // Untouched where the source already answered: converting a Halo 4
    // particle to H2A must keep its own material rather than overwrite it.
    let Some(h4_source) = tags_with_extension(&h4, "particle").into_iter().find_map(|path| {
        let tag = TagFile::read(&path).ok()?;
        let (_, name) = material_shader(&tag)?;
        (!name.is_empty() && !name.contains("particle_base")).then_some((path, tag, name))
    }) else {
        eprintln!("note: no H4EK particle with a non-default material to check against");
        return;
    };
    let (h4_path, h4_tag, original) = h4_source;
    if let Some(h2a) = kit_tags("BLAM_TEST_H2AMPEK") {
        let groups = GameTagIndex::load(&definitions, "halo2amp_mcc").unwrap();
        let templates = NativeTemplateIndex::build(&h2a, &groups);
        let draft = analyze(
            &h4_tag,
            "halo4_mcc",
            "halo2amp_mcc",
            &definitions,
            Some(&templates),
            &ConversionOptions::default(),
        )
        .unwrap_or_else(|error| panic!("{}: {error}", h4_path.display()));
        assert_eq!(
            material_shader(&draft.tag).map(|(_, name)| name),
            Some(original),
            "{}: a source that supplied a material must keep it",
            h4_path.display()
        );
    }
}

/// The material gets the inputs the render method came with.
///
/// Halo 4 keeps two parameter blocks side by side and fills both in shipped
/// content — 3,429 of H4EK's 3,916 particles populate the material one — but
/// only the material block feeds the material shader the tag draws with. A
/// conversion used to fill the render method's block faithfully and leave
/// the material's empty, so a ported particle named `particle_base` and gave
/// it nothing: the texture sat in the deprecated half while the half that
/// draws fell back to the shader's defaults.
///
/// Asserts the texture specifically, not just a count, because carrying the
/// scalars and dropping the bitmap would look like success and render
/// nothing.
///
/// Self-skips without the kits.
#[test]
fn a_ported_particle_gives_its_material_the_texture_it_came_with() {
    let (Some(reach), Some(h4)) = (
        kit_tags("BLAM_TEST_HREK"),
        kit_tags("BLAM_TEST_H4EK"),
    ) else {
        eprintln!("skipping: needs HREK and H4EK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = crate::parse_group_tag("prt3").expect("prt3 is a group tag");
    let groups = GameTagIndex::load(&definitions, "halo4_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h4, &groups);

    // The bitmap a parameter block carries, keyed by parameter name.
    let bitmaps = |tag: &TagFile, slot: &str, block: &str| -> HashMap<String, String> {
        tag.root()
            .fields()
            .find(|field| clean_field_key(field.name()) == slot)
            .and_then(|field| field.as_struct())
            .map(|value| parameter_elements(value, block))
            .unwrap_or_default()
            .into_iter()
            .filter_map(|(name, fields)| {
                fields.into_iter().find_map(|(key, data)| match data {
                    TagFieldData::TagReference(reference) if key == "bitmap" => reference
                        .group_tag_and_name
                        .map(|(_, path)| (name.clone(), path)),
                    _ => None,
                })
            })
            .filter(|(_, path)| !path.is_empty())
            .collect()
    };

    let mut checked = 0usize;
    // Samples whose premise held but which the converter refused. A
    // refusal is the code under test failing, so it is kept, not skipped.
    let mut refused = Vec::new();
    for path in tags_with_extension(&reach, "particle").into_iter().take(60) {
        let Ok(source) =
            read_tag_for_conversion(&path, Some("haloreach_mcc"), Some(&definitions), group_tag)
        else {
            continue;
        };
        // The premise: the source names a base map on the render method.
        let Some(texture) = bitmaps(&source, "actual shader?", "parameters")
            .into_iter()
            .find(|(name, _)| squashed_parameter_name(name) == "basemap")
            .map(|(_, path)| path)
        else {
            continue;
        };
        let draft = match analyze(
            &source,
            "haloreach_mcc",
            "halo4_mcc",
            &definitions,
            Some(&templates),
            &ConversionOptions::default(),
        ) {
            Ok(draft) => draft,
            Err(error) => {
                refused.push(format!("{}: {error}", path.display()));
                continue;
            }
        };
        let material = bitmaps(&draft.tag, "actual material?", "material parameters");
        assert_eq!(
            material.get("basemap").map(String::as_str),
            Some(texture.as_str()),
            "{}: the material should draw with the source's own base map; it has {material:?}",
            path.display()
        );
        checked += 1;
        break;
    }
    assert!(
        checked > 0 || refused.is_empty(),
        "every sampled particle that names a base map was refused: {refused:#?}"
    );
    if checked == 0 {
        eprintln!("skipping: no HREK particle in the sample names a base map");
    }
}

/// A conversion with no target kit at all still gives the material its texture.
///
/// This is the case a user actually hit: an empty Halo 4 editing kit, so no
/// kit tag to seed from and nothing to read a material shader's inputs out
/// of, and the material arrived with no inputs. The reviewed table in
/// [`DEFAULT_MATERIAL_PARAMETERS`] answers for the materials this converter
/// assigns itself, and the parameter's type is inferred from the value rather
/// than read from the kit.
///
/// Deliberately passes `None` for the templates: needing only the *source*
/// kit is the point of the test.
#[test]
fn a_conversion_with_no_target_kit_still_seeds_the_material() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK") else {
        eprintln!("skipping: needs HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = crate::parse_group_tag("prt3").expect("prt3 is a group tag");

    let bitmaps = |tag: &TagFile, slot: &str, block: &str| -> HashMap<String, String> {
        tag.root()
            .fields()
            .find(|field| clean_field_key(field.name()) == slot)
            .and_then(|field| field.as_struct())
            .map(|value| parameter_elements(value, block))
            .unwrap_or_default()
            .into_iter()
            .filter_map(|(name, fields)| {
                fields.into_iter().find_map(|(key, data)| match data {
                    TagFieldData::TagReference(reference) if key == "bitmap" => reference
                        .group_tag_and_name
                        .map(|(_, path)| (name.clone(), path)),
                    _ => None,
                })
            })
            .filter(|(_, path)| !path.is_empty())
            .collect()
    };

    let mut checked = 0usize;
    // A sample whose premise held but which the converter refused is the
    // conversion under test failing: kept, so a converter that refuses them
    // all fails here rather than skips.
    let mut refused = Vec::new();
    for path in tags_with_extension(&reach, "particle").into_iter().take(60) {
        let Ok(source) =
            read_tag_for_conversion(&path, Some("haloreach_mcc"), Some(&definitions), group_tag)
        else {
            continue;
        };
        let Some(texture) = bitmaps(&source, "actual shader?", "parameters")
            .into_iter()
            .find(|(name, _)| squashed_parameter_name(name) == "basemap")
            .map(|(_, path)| path)
        else {
            continue;
        };
        let draft = match analyze(
            &source,
            "haloreach_mcc",
            "halo4_mcc",
            &definitions,
            None,
            &ConversionOptions::default(),
        ) {
            Ok(draft) => draft,
            Err(error) => {
                refused.push(format!("{}: {error}", path.display()));
                continue;
            }
        };
        // The no-kit path: with no template index there is no template.
        let material = bitmaps(&draft.tag, "actual material?", "material parameters");
        assert_eq!(
            material.get("basemap").map(String::as_str),
            Some(texture.as_str()),
            "{}: with no kit the material still has to carry the source's base map; \
             it has {material:?}",
            path.display()
        );
        checked += 1;
        break;
    }
    assert!(
        checked > 0 || refused.is_empty(),
        "every sampled particle that names a base map was refused: {refused:#?}"
    );
    if checked == 0 {
        eprintln!("skipping: no HREK particle in the sample names a base map");
    }
}

/// No converted fx tag reaches Halo 4 with a material and no material shader.
///
/// A converted Reach `decal_system` read fine in the mod tools and **crashed
/// the game** the moment the decal was triggered: `#0 is not a valid
/// material_postprocess_block index in [#0, #0)`. Nothing in the schema
/// indexes that block — it is the renderer building a material's postprocess
/// from its material shader and finding none, because `decal_system` had no
/// entry in [`DEFAULT_MATERIALS`] and Reach has no material to carry over.
///
/// Checks every group in the table plus the texture, since a decal whose
/// material draws with the shader's placeholder is only half-ported. Halo 4's
/// own `impact.decal_system` is the ported Reach decal of that name and is
/// what this is measured against: `decals\base`, and the source's `base_map`
/// bitmap arriving as `color_map`.
///
/// Self-skips without the kits.
#[test]
fn a_converted_fx_tag_never_arrives_with_a_material_and_no_shader() {
    let (Some(reach), Some(h4)) = (
        kit_tags("BLAM_TEST_HREK"),
        kit_tags("BLAM_TEST_H4EK"),
    ) else {
        eprintln!("skipping: needs HREK and H4EK");
        return;
    };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "halo4_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h4, &groups);

    // Every material in the tag, as (shader path, parameter names).
    fn materials(value: TagStruct<'_>, out: &mut Vec<(String, Vec<String>)>) {
        if is_material_struct(value) {
            let shader = value
                .fields()
                .find(|field| clean_field_key(field.name()) == "material shader")
                .and_then(|field| match field.value() {
                    Some(TagFieldData::TagReference(reference)) => {
                        reference.group_tag_and_name.map(|(_, path)| path)
                    }
                    _ => None,
                })
                .unwrap_or_default();
            let names = parameter_elements(value, "material parameters")
                .into_iter()
                .map(|(name, _)| name)
                .collect();
            out.push((shader, names));
        }
        for field in value.fields() {
            if let Some(child) = field.as_struct() {
                materials(child, out);
            }
            if let Some(block) = field.as_block() {
                for index in 0..block.len() {
                    if let Some(element) = block.element(index) {
                        materials(element, out);
                    }
                }
            }
        }
    }

    for (group, fourcc) in [
        ("decal_system", "decs"),
        ("particle", "prt3"),
        ("light_volume_system", "ltvl"),
    ] {
        let Some(group_tag) = crate::parse_group_tag(fourcc) else {
            continue;
        };
        let mut checked = 0usize;
        // A refusal is the conversion under test failing: kept, so a
        // converter that refuses the whole group fails here rather than
        // printing a skip.
        let mut refused = Vec::new();
        // Not a fixed sample: most Reach decals refuse on a parameter Halo 4's
        // decal material does not declare, so the first that converts is
        // searched for.
        for path in tags_with_extension(&reach, group) {
            let Ok(source) = read_tag_for_conversion(
                &path,
                Some("haloreach_mcc"),
                Some(&definitions),
                group_tag,
            ) else {
                continue;
            };
            let draft = match analyze(
                &source,
                "haloreach_mcc",
                "halo4_mcc",
                &definitions,
                Some(&templates),
                &ConversionOptions::default(),
            ) {
                Ok(draft) => draft,
                Err(error) if refused_for_an_undeclared_material_parameter(&error) => continue,
                Err(error) => {
                    refused.push(format!("{}: {error}", path.display()));
                    continue;
                }
            };
            let mut found = Vec::new();
            materials(draft.tag.root(), &mut found);
            if found.is_empty() {
                continue;
            }
            for (shader, names) in &found {
                assert!(
                    !shader.is_empty(),
                    "{group} {}: a material arrived with no material shader, which crashes \
                     Halo 4 when the effect plays",
                    path.display()
                );
                // A decal's texture has to reach the material as well: the
                // target revision has no render method to fall back on.
                if group == "decal_system" {
                    assert!(
                        names.iter().any(|name| name == "color_map"),
                        "{}: the decal's material has {names:?}, so it draws with \
                         {shader}'s placeholder instead of the source's own bitmap",
                        path.display()
                    );
                }
            }
            checked += 1;
            break;
        }
        assert!(
            checked > 0 || refused.is_empty(),
            "no sampled {group} converted with a material, and these were refused: {refused:#?}"
        );
        if checked == 0 {
            eprintln!("skipping {group}: no HREK {group} in the sample carries a material");
        }
    }
}

/// A material the source already parameterised is left alone.
///
/// Seeding fills a blank. A Halo 4 tag converted to H2A arrives with its
/// material parameters intact, and re-seeding them from the render method
/// would overwrite an author's work with a guess.
///
/// Self-skips without the kits.
#[test]
fn seeding_does_not_touch_a_material_that_already_has_parameters() {
    let (Some(h4), Some(h2a)) = (
        kit_tags("BLAM_TEST_H4EK"),
        kit_tags("BLAM_TEST_H2AMPEK"),
    ) else {
        eprintln!("skipping: needs H4EK and H2AMPEK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = crate::parse_group_tag("prt3").expect("prt3 is a group tag");
    let groups = GameTagIndex::load(&definitions, "halo2amp_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h2a, &groups);

    let names = |tag: &TagFile| -> Vec<String> {
        tag.root()
            .fields()
            .find(|field| clean_field_key(field.name()) == "actual material?")
            .and_then(|field| field.as_struct())
            .map(|value| parameter_elements(value, "material parameters"))
            .unwrap_or_default()
            .into_iter()
            .map(|(name, _)| name)
            .collect()
    };

    let mut checked = 0usize;
    // A sample whose premise held but which the converter refused is the
    // conversion under test failing: kept, so a converter that refuses them
    // all fails here rather than skips.
    let mut refused = Vec::new();
    for path in tags_with_extension(&h4, "particle").into_iter().take(200) {
        let Ok(source) =
            read_tag_for_conversion(&path, Some("halo4_mcc"), Some(&definitions), group_tag)
        else {
            continue;
        };
        let before = names(&source);
        if before.is_empty() {
            continue;
        }
        let draft = match analyze(
            &source,
            "halo4_mcc",
            "halo2amp_mcc",
            &definitions,
            Some(&templates),
            &ConversionOptions::default(),
        ) {
            Ok(draft) => draft,
            Err(error) => {
                refused.push(format!("{}: {error}", path.display()));
                continue;
            }
        };
        assert_eq!(
            names(&draft.tag),
            before,
            "{}: an already-parameterised material was rewritten",
            path.display()
        );
        checked += 1;
        break;
    }
    assert!(
        checked > 0 || refused.is_empty(),
        "every sampled particle that carries material parameters was refused: {refused:#?}"
    );
    if checked == 0 {
        eprintln!("skipping: no H4EK particle in the sample carries material parameters");
    }
}

/// A converted Reach particle keeps a render-method definition even when the
/// source cannot supply one.
///
/// A Reach particle with an empty `rmdf` reference crashes the mod tools, and
/// nothing in the Reach schema protects that field: the whole render method
/// lives in a `tmpl` hole, so no fx schema declares `definition` and neither the
/// `*` nor the `!` annotation applies. It survives because a kit-authored
/// template supplies it and the reset now leaves a render method's own
/// definition alone.
///
/// The source's reference is deliberately cleared first. Halo 3 usually carries
/// the same `shaders\particle` value, which would make this pass whether or not
/// the fallback works — so the test removes it and checks the template still
/// fills the gap.
#[test]
fn a_converted_reach_particle_keeps_a_render_method_definition() {
    let (Some(h3), Some(reach)) = (
        kit_tags("BLAM_TEST_H3EK"),
        kit_tags("BLAM_TEST_HREK"),
    ) else {
        eprintln!("skipping: needs H3EK and HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let source_index = GameTagIndex::load(&definitions, "halo3_mcc").unwrap();
    let target_index = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let Some(&group_tag) =
        chain_sweep::extension_to_group_tag(&source_index).get("particle")
    else {
        eprintln!("skipping: halo3_mcc declares no particle");
        return;
    };
    let templates = NativeTemplateIndex::build(&reach, &target_index);
    let found = chain_sweep::first_tag_by_extension(&h3);
    let Some(path) = found.get("particle") else {
        eprintln!("skipping: H3EK ships no .particle");
        return;
    };
    let Ok(mut source) = read_tag_for_conversion(
        path,
        Some("halo3_mcc"),
        Some(definitions.as_path()),
        group_tag,
    ) else {
        eprintln!("skipping: {} is unreadable", path.display());
        return;
    };

    // Clear the source's own render-method definition, so only the template
    // can account for a value in the output.
    let mut cleared = false;
    let located = struct_at_path(source.root(), "actual shader?").and_then(|shader| {
        let definition = shader.fields().position(|field| {
            field.field_type() == TagFieldType::TagReference
                && clean_field_key(field.name()) == "definition"
        })?;
        let outer = field_ordinal_by_key(source.root(), "actual shader?")?;
        is_render_method_struct(shader).then_some((outer, definition))
    });
    if let Some((outer, definition)) = located
        && let Some(mut outer_field) = source.root_mut().field_at_mut(outer)
        && let Some(mut shader) = outer_field.as_struct_mut()
        && let Some(mut field) = shader.field_at_mut(definition)
    {
        field
            .set(TagFieldData::TagReference(TagReferenceData {
                group_tag_and_name: None,
            }))
            .unwrap();
        cleared = true;
    }
    assert!(
        cleared,
        "could not clear the source definition; the sample changed and this test no longer proves the fallback"
    );

    let draft = analyze(
        &source,
        "halo3_mcc",
        "haloreach_mcc",
        &definitions,
        Some(&templates),
        &ConversionOptions::default(),
    )
    .expect("halo3 -> reach particle converts");
    let shader = struct_at_path(draft.tag.root(), "actual shader?")
        .expect("the converted particle has an `actual shader?` struct");
    let definition = shader
        .fields()
        .find(|field| clean_field_key(field.name()) == "definition")
        .and_then(|field| match field.value() {
            Some(TagFieldData::TagReference(reference)) => reference.group_tag_and_name,
            _ => None,
        });
    let (group, name) = definition
        .expect("the converted particle kept a render-method definition reference");
    assert_eq!(format_group_tag(group), "rmdf");
    assert!(!name.is_empty(), "the render-method reference points at nothing");
}

/// What does a converted Reach particle actually hold where the render method
/// should be?
///
/// A shipped Reach particle expands the render method inline inside
/// `actual shader?` with a `definition` reference to a render_method_definition
/// tag, and a particle without one crashes the mod tools. Halo 3 cannot supply
/// that value. Print the native template and the converted output side by side
/// rather than trusting an earlier note about which fields survive.
#[test]
#[ignore = "diagnostic; needs the editing kits"]
fn report_the_converted_reach_particle_render_method() {
    let (Some(h3), Some(reach)) = (
        kit_tags("BLAM_TEST_H3EK"),
        kit_tags("BLAM_TEST_HREK"),
    ) else {
        eprintln!("skipping: needs H3EK and HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let source_index = GameTagIndex::load(&definitions, "halo3_mcc").unwrap();
    let target_index = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let Some(&group_tag) =
        chain_sweep::extension_to_group_tag(&source_index).get("particle")
    else {
        return;
    };
    let templates = NativeTemplateIndex::build(&reach, &target_index);
    let dump = |label: &str, value: TagStruct<'_>| {
        eprintln!("-- {label}");
        for field in value.fields() {
            if field.name().is_empty() {
                eprintln!("      (unnamed {:?})", field.field_type());
                continue;
            }
            let extra = match field.value() {
                Some(TagFieldData::TagReference(reference)) => match reference.group_tag_and_name {
                    Some((group, name)) => format!(" -> {} {name:?}", format_group_tag(group)),
                    None => " -> (empty)".to_owned(),
                },
                _ => String::new(),
            };
            eprintln!("      {:?} {:?}{extra}", field.name(), field.field_type());
        }
    };
    let native = chain_sweep::first_tag_by_extension(&reach);
    if let Some(path) = native.get("particle")
        && let Ok(tag) = TagFile::read(path)
    {
        eprintln!("== native HREK {}", path.display());
        if let Some(shader) = struct_at_path(tag.root(), "actual shader?") {
            dump("native actual shader?", shader);
        } else {
            eprintln!("   no `actual shader?` struct at the root");
            for field in tag.root().fields() {
                if field.as_struct().is_some() {
                    eprintln!("      root struct field {:?}", field.name());
                }
            }
        }
    }
    let found = chain_sweep::first_tag_by_extension(&h3);
    let Some(path) = found.get("particle") else { return };
    let Ok(source) = crate::convert::read_tag_for_conversion(
        path,
        Some("halo3_mcc"),
        Some(definitions.as_path()),
        group_tag,
    ) else {
        return;
    };
    eprintln!("== converted from {}", path.display());
    match analyze(
        &source,
        "halo3_mcc",
        "haloreach_mcc",
        &definitions,
        Some(&templates),
        &ConversionOptions::default(),
    ) {
        Ok(draft) => {
            eprintln!("   template: {:?}", draft.native_layout_template);
            if let Some(shader) = struct_at_path(draft.tag.root(), "actual shader?") {
                dump("converted actual shader?", shader);
            } else {
                eprintln!("   converted tag has no `actual shader?` struct");
            }
        }
        Err(error) => eprintln!("   refused: {error}"),
    }
}

/// A Reach `.shader` becomes a Halo 4 `.material`, carrying its parameters.
///
/// Halo 4 still declares a `shader` group but ships none — 0 `.shader` against
/// 7,140 `.material` in H4EK — so a shader-to-shader conversion produced a class
/// the game never loads. Three things had to line up, and each failed silently
/// on its own: the group alias has to outrank the same-name `shader` group, the
/// reparent has to lift Reach's `render_method` body onto the flat `material`
/// root, and the reparent must *not* apply in reverse.
#[test]
fn every_reach_shader_family_group_converts_into_a_halo4_material() {
    let (Some(reach), Some(h4)) = (
        kit_tags("BLAM_TEST_HREK"),
        kit_tags("BLAM_TEST_H4EK"),
    ) else {
        eprintln!("skipping: needs HREK and H4EK");
        return;
    };
    let definitions = locate_definitions_root();
    let index = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let by_ext = chain_sweep::extension_to_group_tag(&index);
    // The whole family, not just `shader`: H4EK ships 0 of every one of these
    // against 7,140 `.material`, so each needed the same three rules.
    // Every member HREK actually ships. Enumerated from the kits, not guessed:
    // Reach declares 19 shader-family groups and H4EK/H2AMPEK ship zero of all
    // 19, so the whole family is vestigial there. The seven this list started
    // with missed five that ship real content, and the sweep caught them.
    const FAMILY: &[&str] = &[
        "shader",
        "shader_terrain",
        "shader_custom",
        "shader_water",
        "shader_halogram",
        "shader_foliage",
        "shader_decal",
        "shader_glass",
        "shader_screen",
        "shader_fur",
        "shader_fur_stencil",
        "shader_mux",
    ];
    let mut checked = 0usize;
    let mut animated = 0usize;
    for group in FAMILY {
    let Some(&group_tag) = by_ext.get(*group) else {
        continue;
    };
    for path in tags_with_extension(&reach, group).iter().take(30) {
        let Ok(source) = read_tag_for_conversion(
            path,
            Some("haloreach_mcc"),
            Some(definitions.as_path()),
            group_tag,
        ) else {
            continue;
        };
        // A shader with authored parameters is the one that proves anything.
        let parameters = struct_at_path(source.root(), "render_method")
            .and_then(|render_method| field_by_key(render_method, "parameters"))
            .and_then(|field| field.as_block())
            .map(|block| block.len())
            .unwrap_or(0);
        if parameters == 0 {
            continue;
        }
        let draft = match analyze_with_kit(
            &source,
            "haloreach_mcc",
            "halo4_mcc",
            &definitions,
            Some(h4.as_path()),
        ) {
            Ok(draft) => draft,
            Err(error) => panic!("{} refused: {error}", path.display()),
        };
        assert_eq!(
            draft.target_extension, "material",
            "{} must land as a material, not a shader Halo 4 never loads",
            path.display()
        );
        let landed = field_by_key(draft.tag.root(), "material parameters")
            .and_then(|field| field.as_block())
            .map(|block| block.len())
            .unwrap_or(0);
        assert_eq!(
            landed,
            parameters,
            "{} had {parameters} render-method parameters but {landed} arrived",
            path.display()
        );
        // Each parameter's animated functions arrive as the material
        // parameter's function parameters, curve for curve and kind for kind
        // (Halo 4 calls the texture-transform axes u/v, not x/y).
        let functions = |parameters: Option<TagStruct<'_>>, outer: &str, inner: &str| -> Vec<(Option<String>, Option<Vec<u8>>)> {
            let Some(block) = parameters.and_then(|value| field_by_key(value, outer)).and_then(|field| field.as_block()) else {
                return Vec::new();
            };
            (0..block.len())
                .filter_map(|index| block.element(index))
                .filter_map(|element| field_by_key(element, inner).and_then(|field| field.as_block()))
                .flat_map(|functions| {
                    (0..functions.len()).filter_map(move |index| functions.element(index)).map(|function| {
                        let kind = field_by_key(function, "type").and_then(|field| match field.value() {
                            Some(TagFieldData::LongEnum { name, .. }) => name,
                            _ => None,
                        });
                        let curve = struct_at_path(function, "function")
                            .and_then(|mapping| field_by_key(mapping, "data"))
                            .and_then(|field| match field.value() {
                                Some(TagFieldData::Data(bytes)) => Some(bytes),
                                _ => None,
                            });
                        (kind, curve)
                    })
                })
                .collect()
        };
        let carried = functions(struct_at_path(source.root(), "render_method"), "parameters", "animated parameters");
        let arrived = functions(Some(draft.tag.root()), "material parameters", "function parameters");
        let axes = |kind: &Option<String>| {
            kind.as_deref().map(|name| {
                name.replace("scale x", "scale u")
                    .replace("scale y", "scale v")
                    .replace("translation x", "offset u")
                    .replace("translation y", "offset v")
            })
        };
        assert_eq!(
            arrived.iter().map(|(kind, curve)| (kind.clone(), curve.clone())).collect::<Vec<_>>(),
            carried.iter().map(|(kind, curve)| (axes(kind), curve.clone())).collect::<Vec<_>>(),
            "{}: the animated parameter functions carry into the material",
            path.display()
        );
        animated += carried.len();
        checked += 1;
        break;
    }
    }
    assert!(
        checked >= 6,
        "only {checked} of the shader family converted with parameters intact"
    );
    // A sample with no animated parameter at all would make the check above
    // agree vacuously.
    assert!(animated > 0, "no sampled shader carried an animated parameter");
    eprintln!("{checked} shader-family group(s) converted, {animated} animated parameter function(s) carried");
}

/// A converted effect's seeded material carries its render method's animated
/// functions, and a function with nowhere to go still refuses the tag.
///
/// Halo 4's `light_volume_system` and `decal_system` hold only a material, so a
/// Reach render-method parameter's `animated parameters` used to be a data blob
/// left behind (81 of the first 150 HREK light volumes refused over one). A
/// parameter the material shader declares now gets them as its `function
/// parameters`, curve for curve. One it does not declare has no home in Halo
/// 4 at all, and its curve still refuses rather than vanishing.
///
/// Most light volumes now refuse for a different reason: `base_map`, which
/// `light_volume_smooth` does not declare, is a static value with no home,
/// and that refuses too. Reaching that refusal means the payload check
/// passed, so no curve was left behind; the curves are compared on the ones
/// that convert.
///
/// Self-skips without the kits.
#[test]
fn a_seeded_material_parameter_carries_its_animated_functions() {
    let (Some(reach), Some(h4)) = (kit_tags("BLAM_TEST_HREK"), kit_tags("BLAM_TEST_H4EK")) else {
        eprintln!("skipping: needs HREK and H4EK");
        return;
    };
    let definitions = locate_definitions_root();
    let index = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let by_ext = chain_sweep::extension_to_group_tag(&index);
    let groups = GameTagIndex::load(&definitions, "halo4_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h4, &groups);
    // Every animated function's curve in a tag, under whichever block names it.
    fn curves(value: TagStruct<'_>, block: &str, out: &mut Vec<Vec<u8>>) {
        for field in value.fields() {
            if let Some(child) = field.as_struct() {
                curves(child, block, out);
            }
            let Some(elements) = field.as_block() else { continue };
            let here = clean_field_key(field.name()) == block;
            for element in elements.iter() {
                if here
                    && let Some(Some(TagFieldData::Data(bytes))) =
                        struct_at_path(element, "function").and_then(|m| field_by_key(m, "data")).map(|f| f.value())
                {
                    out.push(bytes);
                }
                curves(element, block, out);
            }
        }
    }
    let convert = |extension: &str, path: &Path| {
        let source =
            read_tag_for_conversion(path, Some("haloreach_mcc"), Some(&definitions), by_ext[extension]).ok()?;
        let result =
            analyze(&source, "haloreach_mcc", "halo4_mcc", &definitions, Some(&templates), &ConversionOptions::default());
        Some((source, result))
    };

    let mut carried = 0usize;
    let mut parameter_refusals = 0usize;
    for path in tags_with_extension(&reach, "light_volume_system").iter().take(150) {
        let Some((source, result)) = convert("light_volume_system", path) else { continue };
        let mut before = Vec::new();
        curves(source.root(), "animated parameters", &mut before);
        if before.is_empty() {
            continue;
        }
        // A light volume whose `base_map` (which `light_volume_smooth` does
        // not declare) has nowhere to go refuses for that; what must not
        // refuse it is a carried function's curve.
        let draft = match result {
            Ok(draft) => draft,
            Err(error) if error.contains(STATIC_PARAMETER_REFUSAL) => {
                parameter_refusals += 1;
                continue;
            }
            Err(error) => panic!("{} refused: {error}", path.display()),
        };
        let mut after = Vec::new();
        curves(draft.tag.root(), "function parameters", &mut after);
        for curve in &after {
            assert!(before.contains(curve), "{}: a carried curve is the source's own", path.display());
        }
        assert!(
            draft.report.issues.iter().all(|issue| !issue.path.contains("animated parameters")
                || issue.kind != ConversionIssueKind::Unsupported),
            "{}: a carried function is not reported lost",
            path.display()
        );
        carried += after.len();
    }
    assert!(carried > 0, "no sampled light volume carried an animated function");

    // The disagreeing case: an animated function on a parameter Halo 4's decal
    // material does not declare.
    let refused = tags_with_extension(&reach, "decal_system").iter().take(150).find_map(|path| {
        let (_, result) = convert("decal_system", path)?;
        result.err().filter(|error| error.contains("animated parameters"))
    });
    assert!(refused.is_some(), "an animated function with no home in the material still refuses");
    eprintln!("{carried} animated function(s) carried into light-volume materials; {parameter_refusals} refused on an undeclared parameter");
}

/// A static value on a parameter the target material does not declare refuses
/// the tag, as an animated function on one does.
///
/// Halo 4's `decal_system` keeps only a material, and `decals\base` declares
/// only `color_map`, so a Reach decal's `palette` or `alpha_map` has nowhere
/// to go. The animated case already refused through its curve; a plain value
/// was dropped with only an unsupported line. Sampled from decals with no
/// animated function at all, so the refusal can only be the static one: each
/// either has every parameter seeded or refuses naming the parameter.
///
/// Self-skips without the kits.
#[test]
fn a_static_value_on_an_undeclared_material_parameter_refuses() {
    let (Some(reach), Some(h4)) = (kit_tags("BLAM_TEST_HREK"), kit_tags("BLAM_TEST_H4EK")) else {
        eprintln!("skipping: needs HREK and H4EK");
        return;
    };
    let definitions = locate_definitions_root();
    let index = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let by_ext = chain_sweep::extension_to_group_tag(&index);
    let groups = GameTagIndex::load(&definitions, "halo4_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h4, &groups);
    // How many render-method parameters, and how many animated functions, a
    // decal's entries carry.
    let counts = |root: TagStruct<'_>| -> (usize, usize) {
        let Some(decals) = field_by_key(root, "decals").and_then(|field| field.as_block()) else {
            return (0, 0);
        };
        let mut counts = (0, 0);
        for decal in decals.iter() {
            let Some(parameters) = struct_at_path(decal, "actual shader?")
                .and_then(|shader| field_by_key(shader, "parameters"))
                .and_then(|field| field.as_block())
            else {
                continue;
            };
            counts.0 += parameters.len();
            for parameter in parameters.iter() {
                counts.1 += field_by_key(parameter, "animated parameters")
                    .and_then(|field| field.as_block())
                    .map_or(0, |block| block.len());
            }
        }
        counts
    };
    let (mut refused, mut converted) = (0usize, 0usize);
    for path in tags_with_extension(&reach, "decal_system").iter().take(150) {
        let Ok(source) =
            read_tag_for_conversion(path, Some("haloreach_mcc"), Some(&definitions), by_ext["decal_system"])
        else {
            continue;
        };
        let (parameters, animated) = counts(source.root());
        if parameters == 0 || animated > 0 {
            continue;
        }
        match analyze(&source, "haloreach_mcc", "halo4_mcc", &definitions, Some(&templates), &ConversionOptions::default()) {
            Err(error) => {
                assert!(
                    error.contains(STATIC_PARAMETER_REFUSAL) && error.contains(" at decals["),
                    "{}: refused for something else: {error}",
                    path.display()
                );
                refused += 1;
            }
            Ok(draft) => {
                // Converted only because nothing was left behind: every
                // parameter landed in the material.
                let seeded = field_by_key(draft.tag.root(), "decals")
                    .and_then(|field| field.as_block())
                    .map_or(0, |decals| {
                        decals
                            .iter()
                            .filter_map(|decal| {
                                decal.fields().find_map(|field| field.as_struct().filter(|value| is_material_struct(*value)))
                            })
                            .filter_map(|material| field_by_key(material, "material parameters").and_then(|field| field.as_block()))
                            .map(|block| block.len())
                            .sum()
                    });
                assert_eq!(seeded, parameters, "{}: converted with a parameter left behind", path.display());
                converted += 1;
            }
        }
    }
    assert!(refused > 0, "no sampled decal refused on a static undeclared parameter");
    eprintln!("{refused} static-only decal(s) refused, {converted} converted with every parameter seeded");
}
