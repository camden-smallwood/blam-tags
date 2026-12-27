//! The objects of the 1999 Halo CE ("Speartest").
//!
//! An object is a tag of its own, `obje`, and names its model, its animation
//! graph and its type: a `unit`, `item`, `scen`, `stru` or `plac` tag. A unit
//! and an item name a tag more, which says what kind it is. None of them names
//! the object, and several objects can share one.

use blam_tags::math::RealPoint3d;
use blam_tags::math::real_math::Aabb;
use blam_tags::render_model::RenderModel;
use blam_tags::{TagKey, TagLoadError, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use super::object_definitions::{AttachmentPolicy, ObjectAttachment, SpeartestAttachment};
use super::object_functions::FunctionName;
use super::object_placement::ObjectType;
use crate::effects::lens_flares_speartest::{AttachedLight, Rhythm, reference_under_heading, references_under_headings};
use crate::tag_files::Tags;
use crate::tag_files::object_load::not_usable;
use crate::tag_files::runtime_tag::BuildContext;

const OBJECT: u32 = u32::from_be_bytes(*b"obje");
const EFFECT: u32 = u32::from_be_bytes(*b"effe");
const CONTRAIL: u32 = u32::from_be_bytes(*b"cont");
const PARTICLE_SYSTEM: u32 = u32::from_be_bytes(*b"pctl");

/// The groups an object is made of besides its own.
pub fn is_part_group(group: u32) -> bool {
    matches!(&group.to_be_bytes(), b"unit" | b"bipd" | b"vehi" | b"item" | b"weap" | b"eqip" | b"proj" | b"scen" | b"stru" | b"plac")
}

/// What `object`, the root of an `obje` tag, is. A type that does not load
/// tells what it can by its group.
pub(super) fn kind(cx: &BuildContext<'_>, object: &TagStruct<'_>) -> Result<ObjectType, TagLoadError> {
    let Some(first) = object.reference("type") else { return Ok(ObjectType::Placeholder) };
    let second = match &first.group.to_be_bytes() {
        b"unit" | b"item" => match cx.tag(first) {
            Ok(tag) => tag.root().reference("reference").map(|at| at.group.to_be_bytes()),
            Err(error @ (TagLoadError::Cancelled | TagLoadError::Changed { .. })) => return Err(error),
            Err(error) => {
                cx.note(error.to_string());
                None
            }
        },
        _ => None,
    };
    Ok(match (&first.group.to_be_bytes(), second.as_ref()) {
        (b"unit", Some(b"vehi")) => ObjectType::Vehicle,
        (b"unit", _) => ObjectType::Biped,
        (b"item", Some(b"weap")) => ObjectType::Weapon,
        (b"item", Some(b"proj")) => ObjectType::Projectile,
        (b"item", _) => ObjectType::Equipment,
        (b"scen", _) => ObjectType::Scenery,
        _ => ObjectType::Placeholder,
    })
}

/// Says what of `object` is not shown.
pub(super) fn note_unread(cx: &BuildContext<'_>, object: &TagStruct<'_>) {
    let attachments = object.elements("attachments");
    let sounds = attachments.iter().filter(|attachment| names_a_tag(attachment, "sound")).count();
    if sounds > 0 {
        cx.note(format!("{}: its attached sounds ({sounds}) are not played for this game", cx.key().name));
    }
}

fn names_a_tag(of: &TagStruct<'_>, field: &str) -> bool {
    reference_under_heading(of, field).is_some()
}

/// The lights and the effects in `object`'s attachments.
pub(super) fn read_attachments(object: &TagStruct<'_>) -> Vec<ObjectAttachment> {
    let mut found = Vec::new();
    for (index, attachment) in (0u16..).zip(object.elements("attachments")) {
        let hung = |tag, marker, as_| ObjectAttachment {
            index,
            tag,
            marker,
            primary_scale: FunctionName::NONE,
            secondary_scale: FunctionName::NONE,
            change_color: None,
            force_on: false,
            policy: AttachmentPolicy::default(),
            speartest: Some(as_),
        };
        if let Some(light) = reference_under_heading(&attachment, "light") {
            let marker = attachment.read_string("light marker name").unwrap_or_default();
            found.push(hung(light, marker, SpeartestAttachment::Light(AttachedLight::read(&attachment))));
        }
        // The game starts a repeated effect on the object and not on the
        // attachment's marker (0x44AED0); its own locations name theirs.
        for effect in references_under_headings(&attachment, "effect") {
            let rhythm = Rhythm::read(&attachment);
            match effect.group {
                Some(EFFECT) => found.push(hung(effect, String::new(), SpeartestAttachment::Effect(rhythm))),
                Some(CONTRAIL | PARTICLE_SYSTEM) => {
                    let marker = attachment.read_string("marker name").unwrap_or_default();
                    let scale = ["minimum scale", "maximum scale"].map(|name| attachment.real(name));
                    found.push(hung(effect, marker, SpeartestAttachment::Scaled { rhythm, scale }));
                }
                _ => {}
            }
        }
    }
    found
}

/// The box of the vertices of a `mode` tag, which stores none.
pub(super) fn geometry_bounds(cx: &BuildContext<'_>) -> Result<Option<Aabb>, TagLoadError> {
    let raw = cx.own_raw()?;
    // One that cannot be read says so where it is drawn.
    let meshes = RenderModel::derive_render_meshes(&raw).unwrap_or_default();
    let bounds = meshes.iter().flat_map(|mesh| mesh.vertices.iter()).fold(Aabb::EMPTY, |bounds, vertex| {
        let RealPoint3d { x, y, z } = vertex.position;
        bounds.with_point([x, y, z])
    });
    Ok((!bounds.is_empty()).then_some(bounds))
}

/// The object to show for `key`, a tag an object is made of: the one with its
/// name, where that is made of it. Every other object says itself what it is
/// made of, and is opened by its own tag.
pub(crate) fn object_of_part(key: &TagKey, tags: &Tags) -> Result<TagReference, TagLoadError> {
    let object = TagReference { group: Some(OBJECT), path: key.name.to_string() };
    let is_made_of = || -> Result<bool, TagLoadError> {
        let own = tags.tag(&object)?;
        let Some(first) = own.root().reference("type") else { return Ok(false) };
        if tags.key(first)? == *key {
            return Ok(true);
        }
        let part = tags.tag(first)?;
        let second = part.root().reference("reference").map(|second| tags.key(second)).transpose()?;
        Ok(second.is_some_and(|second| second == *key))
    };
    match is_made_of() {
        Ok(true) => Ok(object),
        Err(error @ (TagLoadError::Cancelled | TagLoadError::Changed { .. })) => Err(error),
        _ => Err(not_usable(key, "this tag names no model, and no object of its name uses it; open the object that does (in the objects folder)", tags)),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use blam_tags::animation::AnimationType;
    use blam_tags::game::GameId;

    use super::*;
    use crate::animations::model_animations::ClipRef;
    use crate::objects::object_placement::ObjectIndex;
    use crate::objects::object_rest_pose::{RestBase, rest_animation};
    use crate::objects::placed_state::PlacedState;
    use crate::tag_files::object_load::{ObjectLoadSettings, load_object};
    use crate::tag_files::test_kits::{kit, kit_root};

    fn names(folder: &str) -> Vec<String> {
        let Some(root) = kit_root(GameId::HaloCeSpeartest) else { return Vec::new() };
        let Ok(files) = std::fs::read_dir(root.join(folder)) else { return Vec::new() };
        let mut names: Vec<_> = files.map(|file| file.expect("a file").file_name().into_string().expect("a name")).collect();
        names.retain(|name| !name.starts_with('.'));
        names.sort();
        names
    }

    fn reference(group: [u8; 4], name: &str) -> TagReference {
        TagReference { group: Some(u32::from_be_bytes(group)), path: name.to_owned() }
    }

    /// Every object of the kit opens as what it is made of says, as large as
    /// its model, and every animation of its graph gives a pose of its nodes.
    #[test]
    fn every_kit_object_opens_and_moves() {
        let Some(kit) = kit(GameId::HaloCeSpeartest) else { return };
        let tags = kit.tags();
        let mut kinds = BTreeMap::<String, usize>::new();
        let (mut clips, mut still, mut idle, mut wrong) = (0, 0, Vec::new(), Vec::new());
        // How near the first frames are to the model's own turns, as read and
        // the other way round.
        let mut likeness = [0.0f64; 2];
        for name in names("objects") {
            let loaded = match load_object(&reference(*b"obje", &name), &ObjectLoadSettings::default(), &tags) {
                Ok(loaded) => loaded,
                Err(error) => {
                    wrong.push(format!("{name}: {error}"));
                    continue;
                }
            };
            let definition = loaded.objects.definition_of(ObjectIndex(0)).expect("the object's definition");
            *kinds.entry(format!("{:?}", definition.kind)).or_default() += 1;
            let Some(model) = &definition.model else { continue };
            assert_eq!(definition.cull_bounds.radius > 0.0, model.compression_bounds.is_some(), "{name}'s size");
            let Some(chain) = &loaded.chain else {
                still += 1;
                continue;
            };
            if let RestBase::Idle(clip) = rest_animation(definition, Some(chain), PlacedState::default()).base {
                idle.push(format!("{name}: {}", chain.clip(clip).name));
            }
            for clip in 0..chain.graphs[0].clips.len() as u16 {
                let clip = ClipRef { graph: 0, clip };
                match loaded.clips.load(chain, clip) {
                    Ok(pose) => {
                        assert_eq!(usize::from(pose.nodes), model.nodes.len(), "{name}");
                        clips += 1;
                        if chain.clip(clip).kind != AnimationType::Base {
                            continue;
                        }
                        for (local, node) in pose.transforms.iter().zip(model.nodes.iter()) {
                            let [i, j, k, w] = node.bind_rotation;
                            let turn = local.rotation;
                            let part = turn.i * i + turn.j * j + turn.k * k;
                            for (sum, sign) in likeness.iter_mut().zip([1.0, -1.0]) {
                                *sum += f64::from((turn.w * w + sign * part).abs());
                            }
                        }
                    }
                    Err(error) => wrong.push(format!("{name}: {error}")),
                }
            }
        }
        eprintln!("{kinds:?}; {clips} clips, {still} objects without a graph; as read {}, turned round {}", likeness[0], likeness[1]);
        eprintln!("at rest: {idle:#?}");
        assert!(wrong.is_empty(), "{wrong:#?}");
        assert!(clips > 0 && !idle.is_empty());
        assert!(likeness[0] > likeness[1] * 1.05, "the animations are the wrong way round");
    }

    /// A model opened alone has the animations of its name.
    #[test]
    fn a_kit_model_has_the_animations_of_its_name() {
        let Some(kit) = kit(GameId::HaloCeSpeartest) else { return };
        let tags = kit.tags();
        let models = names("models");
        let mut found = 0;
        for name in names("models.animations").iter().filter(|name| models.contains(name)) {
            let Ok(loaded) = load_object(&reference(*b"mode", name), &ObjectLoadSettings::default(), &tags) else { continue };
            let chain = loaded.chain.as_ref().unwrap_or_else(|| panic!("{name} has no animations"));
            assert_eq!(loaded.entries.len(), chain.graphs[0].clips.len(), "{name}");
            for clip in 0..chain.graphs[0].clips.len() as u16 {
                let pose = loaded.clips.load(chain, ClipRef { graph: 0, clip }).unwrap_or_else(|error| panic!("{name}: {error}"));
                assert_eq!(usize::from(pose.nodes), loaded.mesh.as_ref().expect("its mesh").nodes.len(), "{name}");
            }
            found += 1;
        }
        eprintln!("{found} models with animations");
        assert!(found > 0);
    }

    /// The tags an object is made of open the object of their name, and one
    /// that no such object uses says what to open.
    #[test]
    fn a_part_opens_the_object_of_its_name() {
        let Some(kit) = kit(GameId::HaloCeSpeartest) else { return };
        let tags = kit.tags();
        let (mut opened, mut refused) = (0, Vec::new());
        for (folder, group) in [
            ("units", *b"unit"), ("units.bipeds", *b"bipd"), ("units.vehicles", *b"vehi"), ("items", *b"item"), ("items.weapons", *b"weap"),
            ("items.equipment", *b"eqip"), ("items.projectiles", *b"proj"), ("scenery", *b"scen"), ("structures", *b"stru"),
        ] {
            for name in names(folder) {
                match load_object(&reference(group, &name), &ObjectLoadSettings::default(), &tags) {
                    Ok(loaded) => {
                        let definition = loaded.objects.definition_of(ObjectIndex(0)).expect("the object's definition");
                        assert_eq!(definition.tag, reference(*b"obje", &name));
                        opened += 1;
                    }
                    Err(error) => {
                        assert!(error.to_string().contains("no object of its name"), "{error}");
                        refused.push(format!("{folder}\\{name}"));
                    }
                }
            }
        }
        eprintln!("{opened} open their object; not: {refused:?}");
        assert!(opened > 0);
    }
}
