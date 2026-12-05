//! Tests of the struct walk's reparents.

use super::*;

#[test]
fn light_values_reparent_into_halo4_midnight_parameters() {
    let definitions = locate_definitions_root();
    let mut source = TagFile::new(definitions.join("halo3_mcc/light.json")).unwrap();
    let ordinal = source
        .root()
        .fields()
        .enumerate()
        .find(|(_, field)| clean_field_key(field.name()) == "destroy light after")
        .map(|(ordinal, _)| ordinal)
        .unwrap();
    source
        .root_mut()
        .field_at_mut(ordinal)
        .unwrap()
        .set(TagFieldData::Real(7.5))
        .unwrap();

    let draft =
        analyze_conversion(&source, "halo3_mcc", "halo4_mcc", &definitions, None).unwrap();
    let midnight = draft
        .tag
        .root()
        .fields()
        .find(|field| clean_field_key(field.name()) == "midnight_light_parameters")
        .and_then(|field| field.as_struct())
        .unwrap();
    assert!(matches!(
        midnight
            .fields()
            .find(|field| clean_field_key(field.name()) == "destroy light after")
            .and_then(|field| field.value()),
        Some(TagFieldData::Real(value)) if value == 7.5
    ));
}

#[test]
fn halo3_reverb_values_reparent_into_reach_settings() {
    let definitions = locate_definitions_root();
    let mut source =
        TagFile::new(definitions.join("halo3_mcc/sound_environment.json")).unwrap();
    let ordinal = source
        .root()
        .fields()
        .enumerate()
        .find(|(_, field)| clean_field_key(field.name()) == "room intensity")
        .map(|(ordinal, _)| ordinal)
        .unwrap();
    source
        .root_mut()
        .field_at_mut(ordinal)
        .unwrap()
        .set(TagFieldData::Real(-4.25))
        .unwrap();

    let draft =
        analyze_conversion(&source, "halo3_mcc", "haloreach_mcc", &definitions, None).unwrap();
    let reverb = draft
        .tag
        .root()
        .fields()
        .find(|field| clean_field_key(field.name()) == "reverb settings")
        .and_then(|field| field.as_struct())
        .unwrap();
    assert!(reverb.fields().any(|field| {
        clean_field_key(field.name()) == "room intensity"
            && matches!(field.value(), Some(TagFieldData::Real(value)) if value == -4.25)
    }));
}
