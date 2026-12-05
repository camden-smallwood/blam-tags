use crate::convert::*;

fn reach_scenario() -> (PathBuf, SchemaFieldAliases, TagFile) {
    let path = locate_definitions_root().join("haloreach_mcc").join("scenario.json");
    let aliases = SchemaFieldAliases::load(&path).expect("aliases load");
    let tag = TagFile::new(&path).expect("scenario builds");
    (path, aliases, tag)
}

/// Reach's root `effect scenery` placement block is plain; an unrelated
/// split-resource struct marks a reference of the same name `*`. The mark
/// belongs to that struct's field only.
#[test]
fn a_mark_on_one_structs_field_does_not_mark_a_same_named_field_elsewhere() {
    let (path, aliases, tag) = reach_scenario();
    let root = struct_definition_key(tag.root().definition());
    assert!(!aliases.is_editor_owned(&root, "effect scenery"));

    let value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let (name, structure) = value["structs"]
        .as_object()
        .unwrap()
        .iter()
        .find(|(_, structure)| {
            structure["fields"].as_array().is_some_and(|fields| {
                fields.iter().any(|field| {
                    field["name"].as_str().is_some_and(|n| n.starts_with("effect scenery*"))
                })
            })
        })
        .expect("a struct marks `effect scenery*`");
    let guid = parse_schema_guid(structure["guid"].as_str().unwrap()).unwrap();
    assert!(aliases.is_editor_owned(&schema_struct_key(guid, name), "effect scenery"));
    // A struct the schemas do not declare falls back to the group's marks.
    assert!(aliases.is_editor_owned(&StructKey::Name("not a declared struct".to_owned()), "effect scenery"));
}

/// A template's managed *block* is another tag's contents, so the reset
/// clears it even though the name is marked; only leaf values survive.
#[test]
fn a_managed_block_in_the_template_is_cleared_by_the_reset() {
    let (_, aliases, mut tag) = reach_scenario();
    {
        let mut root = tag.root_mut();
        let mut field = root.field_mut("zone set pvs").expect("zone set pvs");
        field.as_block_mut().expect("a block").add_element();
    }
    reset_tag_to_defaults(&mut tag, Some(&aliases)).expect("resets");
    let pvs = tag.root().field("zone set pvs").and_then(|f| f.as_block()).expect("block");
    assert_eq!(pvs.len(), 0, "the template's PVS survived the reset");
}
