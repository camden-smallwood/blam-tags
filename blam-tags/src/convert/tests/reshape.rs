//! Tests of the layout reshapes: melee, looping sounds, lens flares, vehicle physics.

use super::*;

/// A flat Halo 2 vehicle's `flags` already go to Halo 3's root `flags`, so
/// they must not also be converted into the ghost physics block's one-bit
/// `flags`, where every vehicle bit reads as lost.
#[test]
fn a_flat_halo_2_vehicles_flags_stay_out_of_its_physics_block() {
    let definitions = locate_definitions_root();
    let mut source = TagFile::new_classic(
        definitions.join("halo2_mcc/vehicle.json"),
        crate::tag_files::tag_files_dx9::ClassicEngine::Halo2V4,
    )
    .expect("a new Halo 2 vehicle");
    {
        let mut root = source.root_mut();
        let mut kind = root.field_mut("type").expect("type");
        let Some(TagOptions::Enum { names, .. }) = kind.as_ref().options() else {
            panic!("type is an enum");
        };
        let scout = names.iter().position(|name| *name == "alien scout").expect("an alien scout option");
        kind.set(TagFieldData::ShortEnum { value: scout as i16, name: None }).expect("set type");
        let mut flags = root.field_mut("flags").expect("flags");
        let mut value = flags.as_ref().value().expect("a flags value");
        assert!(value.set_flag_bit(0, true), "flags is a flags field");
        flags.set(value).expect("set flags");
    }
    let draft = analyze_with_kit(&source, "halo2_mcc", "halo3_mcc", &definitions, None)
        .expect("a Halo 2 vehicle converts to Halo 3");
    let stray: Vec<_> = draft
        .report
        .issues
        .iter()
        .filter(|issue| issue.path.starts_with("physics types/") && issue.path.ends_with("/flags"))
        .map(|issue| format!("{}: {}", issue.path, issue.message))
        .collect();
    assert!(stray.is_empty(), "{stray:?}");
}

fn set_struct_reference(
    structure: &mut TagStructMut<'_>,
    key: &str,
    group_tag: u32,
    path: &str,
) {
    let ordinal = field_ordinal_by_key(structure.as_ref(), key).unwrap();
    structure
        .field_at_mut(ordinal)
        .unwrap()
        .set(TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((group_tag, path.to_owned())),
        }))
        .unwrap();
}

#[test]
fn halo3_melee_hit_references_map_to_unique_reach_block_entries() {
    let definitions = locate_definitions_root();
    let mut source = TagFile::new(definitions.join("halo3_mcc/weapon.json")).unwrap();
    let melee_ordinal = field_ordinal_by_key(source.root(), "melee damage parameters").unwrap();
    let mut root = source.root_mut();
    let mut melee_field = root.field_at_mut(melee_ordinal).unwrap();
    let mut melee = melee_field.as_struct_mut().unwrap();
    let damage_group = u32::from_be_bytes(*b"jpt!");
    for (prefix, damage) in [
        ("1st hit", "objects\\weapons\\damage_effects\\strike_melee"),
        ("2nd hit", "objects\\weapons\\damage_effects\\strike_melee"),
        ("3rd hit", "objects\\weapons\\damage_effects\\smash_melee"),
    ] {
        set_struct_reference(
            &mut melee,
            &format!("{prefix} melee damage"),
            damage_group,
            damage,
        );
        set_struct_reference(
            &mut melee,
            &format!("{prefix} melee response"),
            damage_group,
            "globals\\trigger_melee",
        );
    }

    let draft =
        analyze_with_kit(&source, "halo3_mcc", "haloreach_mcc", &definitions, None).unwrap();
    let melee_block = draft
        .tag
        .root()
        .fields()
        .find(|field| clean_field_key(field.name()) == "melee damage parameters")
        .and_then(|field| field.as_block())
        .unwrap();
    assert_eq!(melee_block.len(), 2);
    let mut references = Vec::new();
    collect_reference_values(draft.tag.root(), "", &mut references);
    for path in [
        "objects\\weapons\\damage_effects\\strike_melee",
        "globals\\trigger_melee",
        "objects\\weapons\\damage_effects\\smash_melee",
    ] {
        assert!(
            references
                .iter()
                .any(|reference| reference.tag_path == path)
        );
    }
}

#[test]
fn halo3_effect_looping_sound_maps_into_reach_block() {
    let definitions = locate_definitions_root();
    let mut source = TagFile::new(definitions.join("halo3_mcc/effect.json")).unwrap();
    let mut root = source.root_mut();
    set_struct_reference(
        &mut root,
        "looping sound",
        u32::from_be_bytes(*b"lsnd"),
        "sound\\visual_fx\\fire_large\\fire_large",
    );
    for (key, value) in [("location", 3), ("bind scale to event", 2)] {
        let ordinal = field_ordinal_by_key(root.as_ref(), key).unwrap();
        root.field_at_mut(ordinal)
            .unwrap()
            .set(TagFieldData::CharBlockIndex(value))
            .unwrap();
    }

    let draft =
        analyze_with_kit(&source, "halo3_mcc", "haloreach_mcc", &definitions, None).unwrap();
    let looping = field_by_key(draft.tag.root(), "looping sounds")
        .and_then(|field| field.as_block())
        .unwrap();
    assert_eq!(looping.len(), 1);
    let element = looping.element(0).unwrap();
    assert!(matches!(
        field_by_key(element, "looping sound").and_then(|field| field.value()),
        Some(TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((group, ref path)),
        })) if group == u32::from_be_bytes(*b"lsnd")
            && path == "sound\\visual_fx\\fire_large\\fire_large"
    ));
    assert!(matches!(
        field_by_key(element, "location").and_then(|field| field.value()),
        Some(TagFieldData::ShortBlockIndex(3))
    ));
    assert!(matches!(
        field_by_key(element, "bind scale to event").and_then(|field| field.value()),
        Some(TagFieldData::ShortBlockIndex(2))
    ));
}

#[test]
fn halo3_lens_flare_occlusion_enum_maps_to_reach_scale() {
    let definitions = locate_definitions_root();
    let mut source = TagFile::new(definitions.join("halo3_mcc/lens_flare.json")).unwrap();
    let mut root = source.root_mut();
    let ordinal = field_ordinal_by_key(root.as_ref(), "occlusion inner radius scale").unwrap();
    root.field_at_mut(ordinal)
        .unwrap()
        .set(TagFieldData::ShortEnum {
            value: 3,
            name: Some("1/8".to_owned()),
        })
        .unwrap();

    let draft =
        analyze_with_kit(&source, "halo3_mcc", "haloreach_mcc", &definitions, None).unwrap();
    assert!(matches!(
        field_by_key(draft.tag.root(), "occlusion inner radius scale")
            .and_then(|field| field.value()),
        Some(TagFieldData::Real(value)) if value == 0.125
    ));
}

/// A real Halo 2 vehicle's physics values land in Halo 3's per-type block.
///
/// Halo 2 keeps them flat on the root with a `type` enum; Halo 3 moved them
/// into `physics types/type-<name>`. Before the routing existed every one of
/// them was dropped, so a converted warthog or banshee had zero speed. This
/// pins the whole path on a kit-authored tag: the block gets chosen from the
/// enum, gains exactly one element, and carries the source's numbers.
#[test]
fn a_real_halo2_vehicles_speed_reaches_halo3s_physics_block() {
    let (Some(h2), Some(h3)) = (
        kit_tags("BLAM_TEST_H2EK"),
        kit_tags("BLAM_TEST_H3EK"),
    ) else {
        eprintln!("skipping: needs both H2EK and H3EK");
        return;
    };
    let definitions = locate_definitions_root();
    let source_index = GameTagIndex::load(&definitions, "halo2_mcc").unwrap();
    let group_tag = *chain_sweep::extension_to_group_tag(&source_index)
        .get("vehicle")
        .expect("halo2_mcc defines vehicle");

    // Any vehicle whose forward speed is authored will do; take the first so
    // the test does not depend on one tag surviving a kit update.
    let mut checked = 0usize;
    // Refusals are kept so a failure says why no vehicle converted.
    let mut refused = Vec::new();
    for path in tags_with_extension(&h2, "vehicle").iter().take(40) {
        let Ok(source) = read_tag_for_conversion(
            path,
            Some("halo2_mcc"),
            Some(definitions.as_path()),
            group_tag,
        ) else {
            continue;
        };
        let Some((speed, _)) = find_real_by_key(source.root(), "maximum forward speed") else {
            continue;
        };
        if speed == 0.0 {
            continue;
        }
        let draft = match analyze_with_kit(
            &source,
            "halo2_mcc",
            "halo3_mcc",
            &definitions,
            Some(h3.as_path()),
        ) {
            Ok(draft) => draft,
            Err(error) => {
                refused.push(format!("{}: {error}", path.display()));
                continue;
            }
        };
        // The value must be reachable under `physics types`, not merely
        // present somewhere in the tag.
        let types = struct_at_path(draft.tag.root(), "physics types")
            .expect("halo3_mcc vehicle has a physics types struct");
        // Exactly one block holds anything, and it is the one the source's
        // `type` names: `alien scout` lands in `type-alien_scout`.
        let source_type = source
            .root()
            .field("type")
            .and_then(|field| match field.value() {
                Some(TagFieldData::CharEnum { name, .. } | TagFieldData::ShortEnum { name, .. } | TagFieldData::LongEnum { name, .. }) => name,
                _ => None,
            })
            .expect("a Halo 2 vehicle names its type");
        let wanted = format!("type-{}", source_type.trim().to_ascii_lowercase().replace(' ', "_"));
        let filled: Vec<(String, crate::TagBlock<'_>)> = types
            .fields()
            .filter_map(|field| Some((clean_field_key(field.name()), field.as_block()?)))
            .filter(|(_, block)| !block.is_empty())
            .collect();
        assert_eq!(filled.len(), 1, "{}: exactly one physics block is filled", path.display());
        let (filled_name, populated) = &filled[0];
        assert_eq!(filled_name, &wanted, "{}: the filled block is not the source's type", path.display());
        let populated = *populated;
        assert_eq!(populated.len(), 1, "only one physics block element is defined");
        let element = populated.iter().next().expect("the block has an element");
        // Not every type can hold a speed: Halo 3's `human_tank_block` and
        // `human_jeep_block` carry differentials and an engine struct instead,
        // so a Halo 2 tank's `maximum forward speed` has no destination and is
        // reported as unmatched rather than forced somewhere wrong. Keep
        // looking for a type that does have the field.
        let Some((landed, _)) = find_real_by_key(element, "maximum forward speed") else {
            continue;
        };
        assert_eq!(
            landed, speed,
            "{} forward speed changed on the way into Halo 3",
            path.display()
        );
        checked += 1;
        break;
    }
    assert_eq!(
        checked, 1,
        "no Halo 2 vehicle with an authored forward speed was converted; refused: {refused:#?}"
    );
}

/// A target field a reshape fills is not also counted as left at defaults.
///
/// Reach's `looping sounds` block has no Halo 3 namesake, so the matcher leaves
/// it unpaired and counts it; the effect reshape fills it from H3's flat
/// `looping sound`. The same struct pair walked under another group name skips
/// that reshape (it is the effect group's), so the two walks differ by exactly
/// that one field. Before reparents named what they filled, they did not
/// differ at all.
#[test]
fn a_field_a_reshape_fills_is_not_counted_as_defaulted() {
    let definitions = locate_definitions_root();
    let source = TagFile::new(definitions.join("halo3_mcc/effect.json")).unwrap();
    let defaulted = |group: &str| {
        let mut target = TagFile::new(definitions.join("haloreach_mcc/effect.json")).unwrap();
        let mut count = 0;
        with_bare_context(group, "halo3_mcc", "haloreach_mcc", |context| {
            convert_struct(source.root(), target.root_mut(), "", true, context);
            count = context.report.defaulted_target();
        });
        count
    };
    let reshaped = defaulted("effect");
    let not_reshaped = defaulted("not_an_effect");
    assert_eq!(not_reshaped, reshaped + 1, "effect walk {reshaped}, other walk {not_reshaped}");
}

/// A Halo 2 string list into Halo 3: the languages both games have keep their
/// own text, and the ones only Halo 3 has are written with no text (-1), as
/// tool writes them. The walk alone left those offsets at 0, which is the
/// first entry's English text, so every line read as that one in Mexican
/// Spanish, both Chinese scripts and Polish.
#[test]
fn a_halo_2_string_lists_languages_carry_by_name_and_the_new_ones_hold_no_text() {
    use blam_tags_core::string_list::{StringEntry, read_string_list, write_string_list};
    let definitions = locate_definitions_root();
    let mut source = TagFile::new_classic(
        definitions.join("halo2_mcc/multilingual_unicode_string_list.json"),
        crate::tag_files::tag_files_dx9::ClassicEngine::Halo2V4,
    )
    .expect("a new Halo 2 string list");
    let mut list = read_string_list(&source).expect("a Halo 2 string list");
    let at = |name: &str| list.languages.iter().position(|language| language.name == name).unwrap();
    let (english, german, chinese) = (at("English"), at("German"), at("Chinese"));
    for (id, text) in [("first", "One"), ("second", "Two")] {
        let mut texts = vec![None; list.languages.len()];
        texts[english] = Some(text.to_owned());
        texts[german] = Some(format!("{text} (de)"));
        texts[chinese] = Some(format!("{text} (zh)"));
        list.entries.push(StringEntry { id: Some(id.to_owned()), texts });
    }
    write_string_list(&mut source, &list).expect("write the Halo 2 list");

    let draft = analyze_with_kit(&source, "halo2_mcc", "halo3_mcc", &definitions, None)
        .expect("a Halo 2 string list converts to Halo 3");
    let converted = read_string_list(&draft.tag).expect("a Halo 3 string list");
    let text = |entry: usize, name: &str| {
        let at = converted.languages.iter().position(|language| language.name == name).unwrap();
        converted.entries[entry].texts[at].clone()
    };
    assert_eq!(converted.entries.len(), 2);
    assert_eq!(text(1, "English").as_deref(), Some("Two"));
    assert_eq!(text(1, "German").as_deref(), Some("Two (de)"));
    for only_halo3 in ["Spanish (Latin America)", "Chinese (Traditional)", "Chinese (Simplified)", "Polish"] {
        assert_eq!(text(1, only_halo3), None, "{only_halo3}");
    }
    // Halo 2's one Chinese has no namesake, and saying so is the report's job.
    assert!(
        draft.report.issues.iter().any(|issue| issue.message.contains("no Chinese language")),
        "{:?}",
        draft.report.issues.iter().map(|issue| &issue.message).collect::<Vec<_>>()
    );
    // And it is what tool would write: rewriting it changes nothing.
    let mut rewritten = draft.tag.clone();
    write_string_list(&mut rewritten, &converted).unwrap();
    assert_eq!(rewritten.write_to_bytes().unwrap(), draft.tag.write_to_bytes().unwrap());
}
