//! The tags of the 1999 Halo CE tools (`haloce_speartest`): the file form that
//! no other game shares, and the models and animations read out of it.
//!
//! The tests over real tags need `BLAM_TEST_SPEARTEST`, a folder of group
//! folders (`models`, `models.animations`, ...) holding one tag a file.

mod common;

use std::path::{Path, PathBuf};

use blam_tags::extract::animation::{ce_defaults, ce_skeleton, speartest_model};
use blam_tags::extract::geometry::{render_jms_files, RenderJms};
use blam_tags::extract::{ExtractError, TagResolver};
use blam_tags::animation::classic::CeAnimations;
use blam_tags::animation::AnimationType;
use blam_tags::tag_files::tag_files_dx9::ClassicEngine;
use blam_tags::{JmsFile, TagFieldData, TagFile, TagReferenceData};
use common::synthetic;

const GAME: &str = "haloce_speartest";

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("blam_tags_speartest_{test}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn reference(group: [u8; 4], name: &str) -> TagFieldData {
    TagFieldData::TagReference(TagReferenceData {
        group_tag_and_name: Some((u32::from_be_bytes(group), name.to_owned())),
    })
}

/// A tag is known by the name in its header, so saving one under another file
/// name renames it, and what it refers to survives the save.
#[test]
fn a_saved_tag_takes_its_files_name() {
    let dir = scratch("name");
    let mut tag = synthetic::new_tag(GAME, "objects");
    assert_eq!(tag.classic_engine(), Some(ClassicEngine::HaloCeSpeartest));
    tag.root_mut().field_mut("model").unwrap().set(reference(*b"mode", "assault rifle")).unwrap();
    for name in ["assault rifle", "plasma rifle"] {
        tag.write_atomic(dir.join(name)).unwrap();
        let read = synthetic::read_back(GAME, "objects", &std::fs::read(dir.join(name)).unwrap()).unwrap();
        assert_eq!(read.speartest_name().as_deref(), Some(name));
        assert_eq!(read.root().read_tag_ref_path("model").as_deref(), Some("assault rifle"));
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// The header holds the body's size and, for an object, the group its `type`
/// names; both follow an edit.
#[test]
fn the_header_follows_an_edit() {
    let mut tag = synthetic::new_tag(GAME, "objects");
    tag.root_mut().field_mut("type").unwrap().set(reference(*b"item", "crate")).unwrap();
    let before = tag.write_to_bytes().unwrap();
    assert_eq!(&before[52..56], b"item");
    let mut tag = synthetic::read_back(GAME, "objects", &before).unwrap();
    tag.root_mut().field_mut("type").unwrap().set(reference(*b"unit", "crate")).unwrap();
    tag.root_mut().field_mut("widgets").unwrap().as_block_mut().unwrap().add_element();
    let after = tag.write_to_bytes().unwrap();
    assert_eq!(&after[52..56], b"unit");
    assert!(after.len() > before.len());
    assert_eq!(after[48..52], (after.len() as u32 - 64).to_be_bytes());
}

/// A name has 32 bytes with its terminator, in the header and in a reference.
/// A longer one is refused, and the file it would have replaced is kept.
#[test]
fn a_name_too_long_to_store_is_refused() {
    let dir = scratch("long");
    let fits = "a".repeat(31);
    let long = "a".repeat(32);
    let mut tag = synthetic::new_tag(GAME, "objects");
    tag.write_atomic(dir.join(&fits)).unwrap();
    assert!(tag.write_atomic(dir.join(&long)).is_err());
    assert!(!dir.join(&long).exists());

    let before = std::fs::read(dir.join(&fits)).unwrap();
    tag.root_mut().field_mut("model").unwrap().set(reference(*b"mode", &fits)).unwrap();
    assert!(tag.write_to_bytes().is_ok());
    tag.root_mut().field_mut("model").unwrap().set(reference(*b"mode", &long)).unwrap();
    assert!(tag.write_to_bytes().is_err());
    assert!(tag.write_atomic(dir.join(&fits)).is_err());
    assert_eq!(std::fs::read(dir.join(&fits)).unwrap(), before);
    std::fs::remove_dir_all(dir).unwrap();
}

/// Every tag file of `group` (or of all of them) in the kit, and its group.
fn kit_tags(group: Option<&str>) -> Option<(PathBuf, Vec<(PathBuf, String)>)> {
    let Some(kit) = std::env::var_os("BLAM_TEST_SPEARTEST").map(PathBuf::from) else {
        eprintln!("skipped: no BLAM_TEST_SPEARTEST");
        return None;
    };
    let mut tags = Vec::new();
    for (_, name) in synthetic::groups(GAME) {
        if group.is_some_and(|group| group != name) {
            continue;
        }
        let Ok(files) = std::fs::read_dir(kit.join(&name)) else { continue };
        tags.extend(files.map(|file| (file.unwrap().path(), name.clone())));
    }
    assert!(!tags.is_empty(), "no tags in {}", kit.display());
    tags.sort();
    Some((kit, tags))
}

fn read(path: &Path, group: &str) -> TagFile {
    synthetic::read_back(GAME, group, &std::fs::read(path).unwrap())
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

#[test]
fn every_kit_tag_round_trips() {
    let Some((_, tags)) = kit_tags(None) else { return };
    let mut wrong = Vec::new();
    for (path, group) in &tags {
        let tag = read(path, group);
        assert_eq!(tag.speartest_name().as_deref(), path.file_name().and_then(|name| name.to_str()));
        if tag.write_to_bytes().unwrap() != std::fs::read(path).unwrap() {
            wrong.push(path.display().to_string());
        }
    }
    assert!(wrong.is_empty(), "{} of {} differ:\n{}", wrong.len(), tags.len(), wrong.join("\n"));
}

struct Kit(PathBuf);

impl TagResolver for Kit {
    fn resolve(&self, reference: &str, group: &str, _: u32) -> Result<TagFile, ExtractError> {
        let bytes = std::fs::read(self.0.join(group).join(reference))?;
        synthetic::read_back(GAME, group, &bytes).map_err(ExtractError::resolve)
    }
}

/// How many values a JMS up to 8200 has, by what the 1999 tool and MCC's read:
/// a region on each vertex (8197) or on each triangle and marker (8198), an
/// integer after each vertex (8199), a radius after each marker (8200).
fn old_jms_values(jms: &JmsFile, version: u16) -> usize {
    let from = |first: u16| usize::from(version >= first);
    let node = 3 + 4 + 3;
    let marker = 2 + 4 + 3 + from(8198) + from(8200);
    let vertex = 1 + 3 + 3 + 2 + 2 + usize::from(version == 8197) + from(8199);
    let triangle = 1 + 3 + from(8198);
    2 + 6
        + jms.nodes.len() * node
        + jms.materials.len() * 2
        + jms.markers.len() * marker
        + jms.regions.len()
        + jms.vertices.len() * vertex
        + jms.triangles.len() * triangle
}

/// Every model's JMS, at each version, holds what was read: as many triangles
/// as the 1999 form, wound with its normals, each vertex's weights whole.
#[test]
fn every_kit_model_becomes_a_jms() {
    let Some((_, tags)) = kit_tags(Some("models")) else { return };
    let (mut with, mut against) = (0, 0);
    for (path, group) in &tags {
        let at = path.display();
        let tag = read(path, group);
        let files = render_jms_files(&tag, 8198).unwrap_or_else(|error| panic!("{at}: {error}")).files;
        let triangles: usize = files.iter().map(|file| file.jms.triangles.len()).sum();
        for RenderJms { jms, .. } in &files {
            for vertex in &jms.vertices {
                let whole: f32 = vertex.node_sets.iter().map(|(_, weight)| weight).sum();
                assert!((whole - 1.0).abs() < 1e-5, "{at}: weights add up to {whole}");
                assert!(vertex.node_sets.iter().all(|&(node, _)| (node as usize) < jms.nodes.len()), "{at}: node");
            }
            for triangle in &jms.triangles {
                let [a, b, c] = triangle.v.map(|v| &jms.vertices[v as usize]);
                let face = (b.position - a.position).cross(c.position - a.position);
                if face.dot(a.normal) >= 0.0 { with += 1 } else { against += 1 }
            }
        }
        for version in [8197, 8198, 8199, 8200, 8210, 8213] {
            let files = render_jms_files(&tag, version).unwrap().files;
            assert_eq!(files.iter().map(|file| file.jms.triangles.len()).sum::<usize>(), triangles, "{at}: {version}");
            for RenderJms { jms, .. } in &files {
                let mut text = Vec::new();
                jms.write(&mut text, version).unwrap();
                if version <= 8200 {
                    let text = String::from_utf8(text).unwrap();
                    let values = text.split(['\n', '\r', '\t']).filter(|value| !value.is_empty()).count();
                    assert_eq!(values, old_jms_values(jms, version), "{at}: {version}");
                    continue;
                }
                let (parsed, read) = JmsFile::parse_bytes(&text).unwrap_or_else(|error| panic!("{at} {version}: {error}"));
                assert_eq!(read, version);
                assert_eq!(parsed.vertices.len(), jms.vertices.len(), "{at}: {version}");
                assert_eq!(parsed.triangles.len(), jms.triangles.len(), "{at}: {version}");
            }
        }
    }
    assert!(against * 50 <= with, "{against} triangles wound against {with}");
}

/// An animation's still nodes stand where its model's do, turned the same way:
/// what a wrong rotation convention or component order would break.
#[test]
fn every_kit_animation_poses_its_model() {
    let Some((kit, tags)) = kit_tags(Some("models.animations")) else { return };
    let kit = Kit(kit);
    let (mut turned, mut same, mut inverse) = (0, 0.0, 0.0);
    for (path, group) in &tags {
        let tag = read(path, group);
        let animations = CeAnimations::new(&tag);
        let model = speartest_model(&tag, &kit);
        let skeleton = ce_skeleton(&animations, &tag, model.as_ref());
        if skeleton.is_empty() {
            continue;
        }
        let rest = ce_defaults(&skeleton, &tag, model.as_ref());
        // An overlay's frames are changes to a pose, not poses.
        for animation in animations.iter().filter(|animation| animation.kind() != AnimationType::Overlay) {
            let pose = animation.decode().pose(&skeleton, Some(&rest));
            for (posed, rest) in pose.frames.first().into_iter().flatten().zip(&rest) {
                let dot = |a: blam_tags::math::RealQuaternion, b: blam_tags::math::RealQuaternion| {
                    (a.i * b.i + a.j * b.j + a.k * b.k + a.w * b.w).abs()
                };
                // Only a turned node tells a rotation from its inverse.
                if rest.rotation.w.abs() < 0.95 {
                    turned += 1;
                    same += dot(posed.rotation, rest.rotation);
                    inverse += dot(posed.rotation, rest.rotation.conjugate());
                }
            }
        }
    }
    let (same, inverse) = (same / turned as f32, inverse / turned as f32);
    assert!(turned > 100 && same > 0.9 && inverse < 0.7, "{turned} nodes agree {same}, with the inverse {inverse}");
}
