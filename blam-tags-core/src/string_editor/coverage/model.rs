//! Model variant and attachment lookups: the menus follow the edited tag's
//! own references (inherited through unit/item/object) and, for a model's
//! attachments, each child object's, never the root model's or the first
//! child's.

use std::collections::HashMap;
use std::sync::Arc;

use super::{add, game_definitions, KitSource};
use crate::tag_files::tag_fields::{StringIdData, TagFieldData, TagReferenceData};
use crate::game::GameId;
use crate::string_editor::{Context, StringEditors, TagSource};
use crate::{TagFile, TagFieldType};

/// Fill `block` with one element per row, naming each by `label` (and its
/// parent by `parent`).
fn add_names(tag: &mut TagFile, block: &str, label: &str, parent: Option<&str>, rows: &[(&str, &str)]) {
    let mut root = tag.root_mut();
    let mut field = root.field_path_mut(block).expect("the block");
    let mut block = field.as_block_mut().expect("a block");
    for (index, (name, parent_name)) in rows.iter().enumerate() {
        block.add_element();
        let mut element = block.element_mut(index).expect("the element");
        let mut field = element.field_path_mut(label).expect("the label");
        let id = StringIdData { string: (*name).to_owned() };
        let value = if field.as_ref().field_type() == TagFieldType::OldStringId { TagFieldData::OldStringId(id) } else { TagFieldData::StringId(id) };
        field.set(value).unwrap();
        if let Some(parent) = parent {
            element
                .field_path_mut(parent)
                .expect("the parent")
                .set(TagFieldData::StringId(StringIdData { string: (*parent_name).to_owned() }))
                .unwrap();
        }
    }
}

fn set_ref(tag: &mut TagFile, path: &str, group: u32, target: &str) {
    tag.root_mut()
        .field_path_mut(path)
        .unwrap_or_else(|| panic!("no {path}"))
        .set(TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some((group, target.to_owned())) }))
        .unwrap();
}

/// Both root and nested color-permutation fields use the edited object's
/// referenced model, including through inherited unit/object and item/object.
#[test]
fn model_variant_lookups_follow_inherited_model_references() {
    struct ModelSource(Arc<TagFile>);
    impl TagSource for ModelSource {
        fn tag(&self, group: u32, path: &str) -> Option<Arc<TagFile>> {
            (group == self.0.group().tag && path == "objects\\test\\model").then(|| self.0.clone())
        }
    }
    for game in [GameId::Halo2, GameId::Halo2Amp, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::CampaignEvolved] {
        let root = game_definitions(game);
        let editors = StringEditors::load(&root).unwrap();
        let mut model = TagFile::new(root.join("model.json")).unwrap();
        add_names(&mut model, "variants", "name", None, &[("default", ""), ("armored", "")]);
        let source = ModelSource(Arc::new(model));
        for (group, prefix) in [("object", ""), ("biped", "unit/object/"), ("vehicle", "unit/object/"), ("weapon", "item/object/"), ("scenery", "object/")] {
            let mut tag = TagFile::new(root.join(format!("{group}.json"))).unwrap();
            add(&mut tag, &format!("{prefix}change colors"));
            add(&mut tag, &format!("{prefix}change colors[0]/initial permutations"));
            for path in [format!("{prefix}default model variant"), format!("{prefix}change colors[0]/initial permutations[0]/variant name")] {
                set_ref(&mut tag, &format!("{prefix}model"), source.0.group().tag, "");
                let editor = editors.editor_at(tag.root(), &path).unwrap_or_else(|| panic!("{game:?} {group} {path}"));
                assert_eq!(editor, "default_model_variant");
                let menu = editors.menu(editor, &Context { tag: &tag, tag_path: "objects\\test\\object", field_path: &path }, &source);
                assert!(menu.items.is_empty(), "an empty reference must not guess a model");
                assert!(menu.accepts("unresolved"));
                set_ref(&mut tag, &format!("{prefix}model"), source.0.group().tag, "objects\\test\\model");
                let menu = editors.menu(editor, &Context { tag: &tag, tag_path: "objects\\test\\object", field_path: &path }, &source);
                assert_eq!(menu.picks(), ["default", "armored"], "{game:?} {group} {path}");
                assert!(menu.accepts("ARMORED"));
                assert!(menu.accepts(""), "empty means any model variant");
                assert!(!menu.accepts("missing_variant"));
                set_ref(&mut tag, &format!("{prefix}model"), source.0.group().tag, "objects\\missing");
                let menu = editors.menu(editor, &Context { tag: &tag, tag_path: "objects\\test\\object", field_path: &path }, &source);
                assert!(menu.items.is_empty());
                assert!(menu.accepts("unresolved"), "missing models cannot validate a name");
            }
        }
    }
}

/// Distinct parents, children, variants and object indices catch accidental
/// use of the root model or the first attachment for a nested field.
#[test]
fn model_attachment_lookups_follow_parent_and_each_child() {
    struct Source(HashMap<(u32, String), Arc<TagFile>>);
    impl TagSource for Source {
        fn tag(&self, group: u32, path: &str) -> Option<Arc<TagFile>> {
            self.0.get(&(group, path.to_owned())).cloned()
        }
    }
    for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp, GameId::CampaignEvolved] {
        let root = game_definitions(game);
        let editors = StringEditors::load(&root).unwrap();
        let new = |group: &str| TagFile::new(root.join(format!("{group}.json"))).unwrap();
        let mut source = Source(HashMap::new());
        let has_render_model = root.join("render_model.json").exists();
        if has_render_model {
            let mut parent_render = new("render_model");
            add_names(&mut parent_render, "marker groups", "name", None, &[("parent_only", ""), ("head", ""), ("head_top", "")]);
            source.0.insert((parent_render.group().tag, "parent_render".into()), Arc::new(parent_render));
        }
        for (child, group, model_field, markers, variants) in [
            ("a", "biped", "unit/object/model", vec![("child_only", ""), ("attach", "")], vec![("default", ""), ("pilot", "")]),
            ("b", "scenery", "object/model", vec![("other_child", "")], vec![("damaged", "")]),
        ] {
            let render = has_render_model.then(|| {
                let mut render = new("render_model");
                add_names(&mut render, "marker groups", "name", None, &markers);
                render
            });
            let mut model = new("model");
            add_names(&mut model, "variants", "name", None, &variants);
            if let Some(render) = &render {
                set_ref(&mut model, "render model", render.group().tag, &format!("render_{child}"));
            }
            let mut object = new(group);
            set_ref(&mut object, model_field, model.group().tag, &format!("model_{child}"));
            if let Some(render) = render {
                source.0.insert((render.group().tag, format!("render_{child}")), Arc::new(render));
            }
            source.0.insert((model.group().tag, format!("model_{child}")), Arc::new(model));
            source.0.insert((object.group().tag, format!("object_{child}")), Arc::new(object));
        }
        let mut tag = new("model");
        if has_render_model {
            set_ref(&mut tag, "render model", u32::from_be_bytes(*b"mode"), "parent_render");
        }
        add_names(&mut tag, "variants", "name", None, &[("parent_default", ""), ("parent_pilot", "")]);
        for i in 0..2 {
            let path = format!("variants[{i}]/objects");
            add(&mut tag, &path);
            add(&mut tag, &path);
            for (j, child) in if i == 0 { [(0, "a"), (1, "b")] } else { [(0, "b"), (1, "a")] } {
                let group = new(if child == "a" { "biped" } else { "scenery" }).group().tag;
                set_ref(&mut tag, &format!("{path}[{j}]/child object"), group, &format!("object_{child}"));
            }
        }
        let bytes = tag.write_to_bytes().unwrap();
        for tag in [tag, TagFile::read_from_bytes(&bytes).unwrap()] {
            for i in 0..2 {
                for j in 0..2 {
                    let child_a = i == j;
                    for field in ["parent marker", "child marker", "child variant name"] {
                        // Campaign Evolved has no render-model tag/schema.
                        if !has_render_model && field != "child variant name" {
                            continue;
                        }
                        let path = format!("variants[{i}]/objects[{j}]/{field}");
                        if tag.root().field_path(&path).is_none() {
                            assert!(game == GameId::Halo2 && field == "child variant name");
                            continue;
                        }
                        let editor = editors.editor_at(tag.root(), &path).expect("attachment field has a picker");
                        let ctx = Context { tag: &tag, tag_path: "parent", field_path: &path };
                        let menu = editors.menu(editor, &ctx, &source);
                        let expected = match (field, child_a) {
                            ("parent marker", _) => vec!["head", "head_top", "parent_only"],
                            ("child marker", true) => vec!["attach", "child_only"],
                            ("child marker", false) => vec!["other_child"],
                            (_, true) => vec!["default", "pilot"],
                            (_, false) => vec!["damaged"],
                        };
                        assert_eq!(menu.picks(), expected, "{game:?} {path}");
                        assert!(menu.accepts(""), "optional marker/variant may be empty");
                        if field == "child variant name" {
                            assert!(menu.accepts(&expected[0].to_uppercase()));
                            assert!(!menu.accepts("parent_default"), "must validate against the child model");
                        }
                        assert!(
                            editors.menu(editor, &ctx, &Source(HashMap::new())).items.is_empty(),
                            "missing references must not guess marker/variant names"
                        );
                    }
                }
            }
        }
    }
}

/// The Halo 3 kit's marine and multiplayer Master Chief: the attachment
/// menus read the child objects their models actually place.
#[test]
fn installed_h3_model_attachment_lookups_follow_actual_child_objects() {
    let Some(source) = KitSource::new(GameId::Halo3) else { return };
    let editors = StringEditors::load(game_definitions(GameId::Halo3)).unwrap();
    for (path, prefix, parent, child, variant) in [
        ("objects/characters/marine/marine", "variants[2]/objects[0]", "head", "", ""),
        ("objects/characters/masterchief/mp_masterchief/mp_masterchief", "variants[0]/objects[0]", "backpack", "backpack", "backpack"),
    ] {
        let tag = source.tag(u32::from_be_bytes(*b"hlmt"), path).unwrap_or_else(|| panic!("{path}"));
        for (field, expected) in [("parent marker", parent), ("child marker", child), ("child variant name", variant)] {
            let field_path = format!("{prefix}/{field}");
            let editor = editors.editor_at(tag.root(), &field_path).unwrap();
            let menu = editors.menu(editor, &Context { tag: &tag, tag_path: path, field_path: &field_path }, &source);
            if field != "child variant name" || !expected.is_empty() {
                assert!(!menu.picks().is_empty(), "{path} {field_path}: {:?}", menu.note);
            }
            assert!(menu.accepts(expected), "{path} {field_path}: missing {expected}");
            if !expected.is_empty() {
                assert!(menu.picks().contains(&expected));
            }
            eprintln!("{path} {field}: {} choices, includes {expected:?}", menu.picks().len());
        }
    }
}
