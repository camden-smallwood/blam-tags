use super::*;
use crate::iostore::container::header::EIoContainerHeaderVersion;
use crate::iostore::object::export::read_export;
use crate::iostore::object::value::PropValue;
use crate::iostore::package::builder::read_payloads;
use crate::iostore::package::ue_types::EIoStoreTocVersion;
use crate::iostore::object::usmap::Usmap;
use crate::iostore::container::writer::{write_new_tag_container, NewPackage, WrapperOrigin};
use crate::iostore::IoStoreArchive;
use std::io::Cursor;
use std::path::PathBuf;

const CV: EIoStoreTocVersion = EIoStoreTocVersion::ReplaceIoChunkHashWithIoHash;
const HV: EIoContainerHeaderVersion = EIoContainerHeaderVersion::SoftPackageReferences;

/// Whether a biped wrapper's block carries both bindings a new tag must not
/// inherit: an `AssetReference` and a non-empty `CookedAssetsReferencedByTag`.
fn carries_both_bindings(header: &FZenPackageHeader, bytes: &[u8], usmap: &Usmap) -> bool {
    let Ok(payloads) = read_payloads(header, bytes) else { return false };
    let (Some(payload), Some(entry)) = (payloads.first(), header.export_map.first()) else {
        return false;
    };
    let names = header.name_map.copy_raw_names();
    let Ok(export) = read_export(payload, &names, usmap, "BlamBipedTagDataAsset", entry.object_flags)
    else {
        return false;
    };
    let Some(block) = export.properties() else { return false };
    block.get("AssetReference").is_some()
        && has_non_empty_dependency_list(block)
}

/// Whether `CookedAssetsReferencedByTag` is present with at least one entry.
fn has_non_empty_dependency_list(block: &crate::iostore::object::value::PropertyBlock) -> bool {
    match block.get("CookedAssetsReferencedByTag").map(PropValue::unwrapped) {
        Some(PropValue::Array(items)) | Some(PropValue::Set(items)) => !items.is_empty(),
        Some(_) => true,
        None => false,
    }
}

/// A new tag built from a donor template must not inherit the donor's
/// bindings.
///
/// This was a real defect and a silent one: creating a new biped cloned some
/// other biped's wrapper verbatim, so the new tag presented as *that* biped's
/// actor and declared that biped's dependencies, with nothing on screen or in
/// the file to say so. The check is that the donor's `AssetReference`,
/// `CookedAssetsReferencedByTag` and package imports are gone, and that a
/// requested one takes its place. The donor is required to carry all
/// three, since a donor lacking one would pass that check whatever the
/// writer did.
///
///   BLAM_TEST_CE_PAKS=... cargo test --features iostore new_package_corpus -- --ignored --nocapture
#[test]
#[ignore = "requires a Campaign Evolved install; set BLAM_TEST_CE_PAKS"]
fn a_new_tag_does_not_inherit_its_donors_bindings() {
    let root = std::env::var("BLAM_TEST_CE_PAKS").expect("set BLAM_TEST_CE_PAKS");
    let mut utocs: Vec<PathBuf> = std::fs::read_dir(&root)
        .expect("read paks dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("utoc")))
        .filter(|p| !p.file_name().is_some_and(|n| n.eq_ignore_ascii_case("global.utoc")))
        .collect();
    utocs.sort_by(|a, b| crate::iostore::world::compare_mount_paths(a, b));
    let usmap = Usmap::meteorite().expect("bundled usmap");

    // A donor that actually has something to inherit.
    let mut donor = None;
    'outer: for utoc in &utocs {
        let Ok(archive) = IoStoreArchive::open(utoc) else { continue };
        for entry in archive.entries() {
            let lower = entry.path.to_ascii_lowercase().replace('\\', "/");
            if !lower.ends_with("-biped.uasset") || !lower.contains("/content/tags/") {
                continue;
            }
            let Ok(bytes) = archive.read(&entry.path) else { continue };
            let Ok(header) =
                FZenPackageHeader::deserialize(&mut Cursor::new(&bytes[..]), None, CV, HV, None)
            else {
                continue;
            };
            if header.imported_packages.is_empty() {
                continue;
            }
            // The assertions below are that the donor's `AssetReference`
            // and `CookedAssetsReferencedByTag` are gone; a donor without
            // them would pass those whatever the writer did.
            if !carries_both_bindings(&header, &bytes, &usmap) {
                continue;
            }
            let ubulk = entry.path.replace(".uasset", ".ubulk");
            let Ok(tag) = archive.read(&ubulk) else { continue };
            donor = Some((bytes, tag, header));
            break 'outer;
        }
    }
    let (template, tag_bytes, donor_header) =
        donor.expect("a biped donor with imports, an AssetReference and a dependency list");
    assert!(
        carries_both_bindings(&donor_header, &template, &usmap),
        "the donor cannot disagree with a writer that copies it verbatim"
    );
    let donor_packages = donor_header.imported_package_names;
    assert!(!donor_packages.is_empty());
    println!("donor imports: {donor_packages:?}");

    const NEW_PKG: &str = "/Game/Tags/objects/characters/test/probe_new-biped";
    const WANTED: &str = "/Game/_Prototypes/Blueprints/BP_EmptyActor";

    for (label, wanted) in [("unset", None), ("chosen", Some(WANTED))] {
        let dir = std::env::temp_dir()
            .join(format!("blam-newtag-{}-{label}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let out = dir.join("probe-WinGDK_P.utoc");
        // Through `NewPackage` rather than `write_new_tag_container`, so the
        // "chosen" case actually sets a binding instead of asserting nothing.
        crate::iostore::container::writer::write_mod_container_ex(
            &[],
            &[NewPackage {
                template_uasset: &template,
                tag_bytes: &tag_bytes,
                new_package_path: NEW_PKG,
                redirect_from: None,
                asset_reference: wanted.map(|package| ImportTarget {
                    package: package.to_owned(),
                    object_hash: public_export_hash(&format!(
                        "{}_C",
                        package.rsplit('/').next().unwrap()
                    )),
                }),
                // A donated template, which is what makes stripping right.
                origin: WrapperOrigin::Template,
            }],
            &out,
        )
        .expect("write new tag container");

        // Read the wrapper back out of the container it was written into.
        let modded = IoStoreArchive::open(&out).expect("open the new container");
        let id = crate::iostore::container::writer::make_chunk_id(
            FPackageId::from_name(NEW_PKG).0,
            0,
            crate::iostore::CHUNK_TYPE_EXPORT_BUNDLE,
        );
        let index = modded.find_chunk(&id).expect("the container carries the wrapper");
        let bytes = modded.read_chunk(index).expect("read the wrapper");

        let header =
            FZenPackageHeader::deserialize(&mut Cursor::new(&bytes[..]), None, CV, HV, None)
                .expect("the new wrapper parses");
        println!("{label}: imports now {:?}", header.imported_package_names);

        // The donor's packages must be gone from the declaration entirely,
        // not merely unreferenced.
        for donor_pkg in &donor_packages {
            if wanted == Some(donor_pkg.as_str()) {
                continue;
            }
            assert!(
                !header.imported_package_names.contains(donor_pkg),
                "{label}: the new tag still declares the donor's import {donor_pkg}"
            );
        }

        let payloads = read_payloads(&header, &bytes).expect("payloads");
        let names = header.name_map.copy_raw_names();
        let export = read_export(
            &payloads[0],
            &names,
            &usmap,
            "BlamBipedTagDataAsset",
            header.export_map[0].object_flags,
        )
        .expect("the new wrapper decodes");
        let block = export.properties().expect("a block");
        let reference = block.get("AssetReference").map(PropValue::unwrapped);
        match wanted {
            None => assert!(
                reference.is_none(),
                "{label}: the new tag inherited an AssetReference"
            ),
            Some(package) => {
                // Resolve it the way the game would, through the import map.
                let Some(PropValue::Object(i)) = reference else {
                    panic!("{label}: the requested AssetReference was not set");
                };
                let slot = import_slot_of(*i).expect("an import");
                let slots = read_import_slots(&header).expect("slots");
                let ImportSlot::Package(target) = &slots[slot] else {
                    panic!("{label}: AssetReference does not name a package import");
                };
                assert_eq!(target.package, package, "{label}: wrong target");
                assert_eq!(
                    header.imported_package_names,
                    vec![package.to_owned()],
                    "{label}: the new tag should declare exactly the chosen package"
                );
            }
        }
        assert!(
            block.get("CookedAssetsReferencedByTag").is_none(),
            "{label}: the new tag inherited the donor's dependency list"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// A copy keeps the bindings of the tag it was copied from.
///
/// The mirror of the test above, and the pair is the point: seeded from an
/// unrelated donor, a new tag must *not* inherit its bindings; copied, it
/// must keep them, because there the donor is the original. One
/// [`WrapperOrigin`] decides which.
///
/// A `model` donor, because that is the case that failed loudly. Stripping
/// rebuilds the import map from the script slots alone, on the premise that
/// every package import served `AssetReference` or
/// `CookedAssetsReferencedByTag`. `BlamModelTagDataAsset` has a third such
/// property -- `ModelRegionStringTable`, on 364 of the shipped models -- so
/// stripping orphaned it and the writer refused to ship the dangling
/// reference. Copying a character's model could not be exported at all.
///
///   BLAM_TEST_CE_PAKS=... cargo test --features iostore a_copied_tag -- --ignored --nocapture
#[test]
#[ignore = "requires a Campaign Evolved install; set BLAM_TEST_CE_PAKS"]
fn a_copied_tag_keeps_its_own_bindings() {
    let archives = open_shipped_archives();
    let usmap = Usmap::meteorite().expect("bundled usmap");

    // A model that carries a region table: the shape that could not be copied.
    let mut donor = None;
    'outer: for archive in &archives {
        for entry in archive.entries() {
            let lower = entry.path.to_ascii_lowercase().replace('\\', "/");
            if !lower.ends_with("-model.uasset") || !lower.contains("/content/tags/") {
                continue;
            }
            let Ok(bytes) = archive.read(&entry.path) else { continue };
            let Ok(header) =
                FZenPackageHeader::deserialize(&mut Cursor::new(&bytes[..]), None, CV, HV, None)
            else {
                continue;
            };
            let Ok(payloads) = read_payloads(&header, &bytes) else { continue };
            let names = header.name_map.copy_raw_names();
            let Ok(export) = read_export(
                &payloads[0],
                &names,
                &usmap,
                "BlamModelTagDataAsset",
                header.export_map[0].object_flags,
            ) else {
                continue;
            };
            // The dependency list is compared too, so a donor without one
            // would compare absent with absent whatever the writer did.
            let usable = export.properties().is_some_and(|b| {
                b.get("ModelRegionStringTable").is_some() && has_non_empty_dependency_list(b)
            });
            if !usable {
                continue;
            }
            let ubulk = entry.path.trim_end_matches(".uasset").to_owned() + ".ubulk";
            let Ok(tag) = archive.read(&ubulk) else { continue };
            donor = Some((bytes, tag, header, export));
            break 'outer;
        }
    }
    let (template, tag_bytes, donor_header, donor_export) =
        donor.expect("a model donor carrying a ModelRegionStringTable and a dependency list");
    assert!(
        donor_export.properties().is_some_and(has_non_empty_dependency_list),
        "the donor cannot disagree with a writer that drops its dependency list"
    );

    // What the donor names, resolved through its own import map, so the copy
    // can be compared against a package path rather than an index that both
    // sides could get wrong in the same way.
    let donor_block = donor_export.properties().expect("a block");
    let donor_target = {
        let Some(PropValue::Object(i)) =
            donor_block.get("ModelRegionStringTable").map(PropValue::unwrapped)
        else {
            panic!("the donor's ModelRegionStringTable is not an object");
        };
        let slots = read_import_slots(&donor_header).expect("donor slots");
        let ImportSlot::Package(target) =
            &slots[import_slot_of(*i).expect("an import")]
        else {
            panic!("the donor's region table is not a package import");
        };
        target.package.clone()
    };
    println!("donor region table -> {donor_target}");

    const NEW_PKG: &str = "/Game/Tags/objects/characters/test/probe_copy-model";
    let dir = std::env::temp_dir().join(format!("blam-copytag-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let out = dir.join("probe-WinGDK_P.utoc");

    let package = |origin| NewPackage {
        template_uasset: &template,
        tag_bytes: &tag_bytes,
        new_package_path: NEW_PKG,
        redirect_from: None,
        asset_reference: None,
        origin,
    };

    // The control that disagrees: as a donated template this is exactly the
    // refusal users hit, so a copy passing means the origin was read, not
    // that the guard stopped applying.
    let stripped = crate::iostore::container::writer::write_mod_container_ex(
        &[],
        &[package(WrapperOrigin::Template)],
        &dir.join("as-template.utoc"),
    );
    assert!(
        stripped.is_err(),
        "a model donated as a template should still be refused; the control proves \
         this donor is one the strip path cannot handle"
    );
    println!("as a template: {}", stripped.unwrap_err());

    crate::iostore::container::writer::write_mod_container_ex(
        &[],
        &[package(WrapperOrigin::Copy)],
        &out,
    )
    .expect("a copy writes");

    // Read the copy back out of the container.
    let modded = IoStoreArchive::open(&out).expect("open the new container");
    let id = crate::iostore::container::writer::make_chunk_id(
        FPackageId::from_name(NEW_PKG).0,
        0,
        crate::iostore::CHUNK_TYPE_EXPORT_BUNDLE,
    );
    let index = modded.find_chunk(&id).expect("the container carries the wrapper");
    let bytes = modded.read_chunk(index).expect("read the wrapper");
    let header =
        FZenPackageHeader::deserialize(&mut Cursor::new(&bytes[..]), None, CV, HV, None)
            .expect("the copy's wrapper parses");

    let payloads = read_payloads(&header, &bytes).expect("payloads");
    let names = header.name_map.copy_raw_names();
    let export = read_export(
        &payloads[0],
        &names,
        &usmap,
        "BlamModelTagDataAsset",
        header.export_map[0].object_flags,
    )
    .expect("the copy's wrapper decodes");
    let block = export.properties().expect("a block");

    // The binding survives, and resolves to the same asset the original
    // named -- referencing the shipped asset rather than duplicating it,
    // which is what the shipped data does too: 364 models share 118 tables.
    let Some(PropValue::Object(i)) =
        block.get("ModelRegionStringTable").map(PropValue::unwrapped)
    else {
        panic!("the copy lost its ModelRegionStringTable");
    };
    let slots = read_import_slots(&header).expect("slots");
    let ImportSlot::Package(target) = &slots[import_slot_of(*i).expect("an import")] else {
        panic!("the copy's region table is not a package import");
    };
    assert_eq!(
        target.package, donor_target,
        "the copy should name the same region table the original did"
    );
    assert!(
        header.imported_package_names.contains(&donor_target),
        "the copy should declare the region table it references"
    );

    // The dependency list carries over too: a copy depends on what the
    // original depended on.
    assert_eq!(
        block.get("CookedAssetsReferencedByTag").is_some(),
        donor_block.get("CookedAssetsReferencedByTag").is_some(),
        "a copy should keep the original's dependency list"
    );

    // Identity is still retargeted -- a copy is a different tag.
    assert_eq!(header.package_name(), NEW_PKG);
    assert_ne!(
        header.package_name(),
        donor_header.package_name(),
        "the copy must not keep the original's package identity"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Open every top-level `.utoc` under `BLAM_TEST_CE_PAKS`, in the order the game
/// mounts them (patch version, then chunk number), not by file name.
fn open_shipped_archives() -> Vec<IoStoreArchive> {
    let root = std::env::var("BLAM_TEST_CE_PAKS").expect("set BLAM_TEST_CE_PAKS");
    let mut utocs: Vec<PathBuf> = std::fs::read_dir(&root)
        .expect("read paks dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("utoc")))
        .filter(|p| !p.file_name().is_some_and(|n| n.eq_ignore_ascii_case("global.utoc")))
        .collect();
    utocs.sort_by(|a, b| crate::iostore::world::compare_mount_paths(a, b));
    utocs.iter().filter_map(|p| IoStoreArchive::open(p).ok()).collect()
}

/// The first shipped wrapper of a group whose tags carry no properties at
/// all, which is what makes its export body transferable to any group.
///
/// The emptiness is checked, not assumed from the group: the retarget
/// tests rely on the donor's body carrying nothing.
fn bare_donor(archives: &[IoStoreArchive], usmap: &Usmap) -> (Vec<u8>, Vec<u8>) {
    for archive in archives {
        for entry in archive.entries() {
            let lower = entry.path.to_ascii_lowercase().replace('\\', "/");
            if !lower.ends_with("-collision_model.uasset") || !lower.contains("/content/tags/") {
                continue;
            }
            let Ok(bytes) = archive.read(&entry.path) else { continue };
            let Ok(header) =
                FZenPackageHeader::deserialize(&mut Cursor::new(&bytes[..]), None, CV, HV, None)
            else {
                continue;
            };
            let Ok(payloads) = read_payloads(&header, &bytes) else { continue };
            let (Some(payload), Some(export)) = (payloads.first(), header.export_map.first())
            else {
                continue;
            };
            let names = header.name_map.copy_raw_names();
            let empty = read_export(
                payload,
                &names,
                usmap,
                "BlamCollisionModelTagDataAsset",
                export.object_flags,
            )
            .ok()
            .and_then(|export| export.properties().map(|block| block.entries.is_empty()));
            if empty != Some(true) {
                continue;
            }
            let Ok(tag) = archive.read(&entry.path.replace(".uasset", ".ubulk")) else {
                continue;
            };
            return (bytes, tag);
        }
    }
    panic!("no collision_model donor with an empty property block in the shipped paks");
}

/// A group the game ships no tag of can still be authored.
///
/// `cinematic_scene` is the reported case: 38 of the 139 defined groups have
/// no shipped instance, so there is no same-group wrapper to donate and the
/// tag could not be created at all. The wrapper is instead retargeted onto a
/// bare donor, and this asserts the identity, class and imports came from
/// the destination rather than the donor. The flags are checked here
/// too, but `cinematic_scene` and the `collision_model` donor share them,
/// so the case that can tell destination from donor is
/// `a_retarget_onto_a_generated_group_takes_that_groups_flags`.
///
///   BLAM_TEST_CE_PAKS=... cargo test --features iostore new_package_corpus -- --ignored --nocapture
#[test]
#[ignore = "requires a Campaign Evolved install; set BLAM_TEST_CE_PAKS"]
fn a_group_with_no_shipped_tag_can_still_be_created() {
    let archives = open_shipped_archives();
    let usmap = Usmap::meteorite().expect("bundled usmap");
    let (template, tag_bytes) = bare_donor(&archives, &usmap);

    const NEW_PKG: &str = "/Game/Tags/objects/test/probe_new-cinematic_scene";
    let dir = std::env::temp_dir().join(format!("blam-newgroup-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let out = dir.join("probe-WinGDK_P.utoc");
    write_new_tag_container(
        &template,
        &tag_bytes,
        NEW_PKG,
        None,
        WrapperOrigin::Template,
        &out,
    )
    .expect("a group with no shipped tag must still build");

    let modded = IoStoreArchive::open(&out).expect("open the new container");
    let id = crate::iostore::container::writer::make_chunk_id(
        FPackageId::from_name(NEW_PKG).0,
        0,
        crate::iostore::CHUNK_TYPE_EXPORT_BUNDLE,
    );
    let index = modded.find_chunk(&id).expect("the container carries the wrapper");
    let bytes = modded.read_chunk(index).expect("read the wrapper");
    let header = FZenPackageHeader::deserialize(&mut Cursor::new(&bytes[..]), None, CV, HV, None)
        .expect("the new wrapper parses");

    // Identity and class both come from the destination path, not the donor.
    let class = FPackageObjectIndex::create_script_import(&tag_wrapper_class_path(
        "cinematic_scene",
    ));
    let cdo =
        FPackageObjectIndex::create_script_import(&tag_wrapper_cdo_path("cinematic_scene"));
    let module = FPackageObjectIndex::create_script_import(TAG_WRAPPER_MODULE_PATH);
    assert_eq!(header.export_map[0].class_index, class, "class is still the donor's");
    assert_eq!(header.export_map[0].template_index, cdo, "CDO is still the donor's");
    assert_eq!(
        header.export_map[0].public_export_hash,
        public_export_hash("probe_new-cinematic_scene")
    );
    let (object_flags, package_flags) = tag_package_flags("cinematic_scene");
    assert_eq!(header.export_map[0].object_flags, object_flags);
    assert_eq!(header.summary.package_flags, package_flags);

    let script: Vec<FPackageObjectIndex> = read_import_slots(&header)
        .expect("slots")
        .into_iter()
        .filter_map(|slot| match slot {
            ImportSlot::Script(index) => Some(index),
            _ => None,
        })
        .collect();
    assert_eq!(script, vec![class, cdo, module], "script imports name the wrong class");
    assert!(
        header.imported_package_names.is_empty(),
        "a fresh tag declares no package imports"
    );

    // And the donor's empty body survives the retarget, decoding under the
    // class it now claims (the class itself is pinned above).
    let payloads = read_payloads(&header, &bytes).expect("payloads");
    let names = header.name_map.copy_raw_names();
    let export = read_export(
        &payloads[0],
        &names,
        &usmap,
        "BlamCinematicSceneTagDataAsset",
        header.export_map[0].object_flags,
    )
    .expect("the new wrapper decodes as its own class");
    assert!(
        export.properties().expect("a block").entries.is_empty(),
        "a fresh tag's wrapper carries no properties"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Retargeting the bare donor onto one of the cook-generated groups takes
/// that group's flags, which differ from the donor's own: the disagreeing
/// case the `cinematic_scene` retarget cannot be, since its flags and the
/// donor's are the same pair.
///
///   BLAM_TEST_CE_PAKS=... cargo test --features iostore new_package_corpus -- --ignored --nocapture
#[test]
#[ignore = "requires a Campaign Evolved install; set BLAM_TEST_CE_PAKS"]
fn a_retarget_onto_a_generated_group_takes_that_groups_flags() {
    let archives = open_shipped_archives();
    let usmap = Usmap::meteorite().expect("bundled usmap");
    let (template, tag_bytes) = bare_donor(&archives, &usmap);
    let donor = FZenPackageHeader::deserialize(&mut Cursor::new(&template[..]), None, CV, HV, None)
        .expect("the donor parses");

    let wanted = tag_package_flags("structure_seams");
    assert_ne!(
        wanted,
        tag_package_flags("collision_model"),
        "the destination's flags must differ from the donor group's for this to test anything"
    );

    const NEW_PKG: &str = "/Game/Tags/objects/test/probe_new-structure_seams";
    let dir = std::env::temp_dir().join(format!("blam-newgenerated-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let out = dir.join("probe-WinGDK_P.utoc");
    write_new_tag_container(&template, &tag_bytes, NEW_PKG, None, WrapperOrigin::Template, &out)
        .expect("a retarget onto a generated group builds");

    let modded = IoStoreArchive::open(&out).expect("open the new container");
    let id = crate::iostore::container::writer::make_chunk_id(
        FPackageId::from_name(NEW_PKG).0,
        0,
        crate::iostore::CHUNK_TYPE_EXPORT_BUNDLE,
    );
    let index = modded.find_chunk(&id).expect("the container carries the wrapper");
    let bytes = modded.read_chunk(index).expect("read the wrapper");
    let header = FZenPackageHeader::deserialize(&mut Cursor::new(&bytes[..]), None, CV, HV, None)
        .expect("the new wrapper parses");

    assert_eq!(header.export_map[0].object_flags, wanted.0, "object flags are not the destination's");
    assert_eq!(header.summary.package_flags, wanted.1, "package flags are not the destination's");
    assert_ne!(header.export_map[0].object_flags, donor.export_map[0].object_flags, "object flags are still the donor's");
    assert_ne!(header.summary.package_flags, donor.summary.package_flags, "package flags are still the donor's");
    assert_eq!(
        header.export_map[0].class_index,
        FPackageObjectIndex::create_script_import(&tag_wrapper_class_path("structure_seams")),
        "class is still the donor's"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// What generation the game's own tag blobs claim.
///
/// A created tag has to carry the same one: the simulation reads the blob,
/// not the wrapper, so a tag whose header says something the game does not
/// expect is a tag that only ever works inside an editor. `TagFile::new`
/// leaves all three at zero, which is exactly the value nothing shipped has.
///
/// Reads the fixed 64-byte header directly rather than parsing the tag:
/// `pad[36] | build_version | build_number | version | group_tag |
/// group_version | checksum | signature`, little-endian, so the `BLAM`
/// signature reads as `MALB` in the raw bytes.
///
///   BLAM_TEST_CE_PAKS=... cargo test --features iostore new_package_corpus -- --ignored --nocapture
#[test]
#[ignore = "requires a Campaign Evolved install; set BLAM_TEST_CE_PAKS"]
fn the_shipped_tag_header_generation() {
    let archives = open_shipped_archives();
    let mut census: std::collections::BTreeMap<(i32, i32, u32), usize> = Default::default();
    let mut by_group: std::collections::BTreeMap<(i32, i32, u32), Vec<String>> =
        Default::default();
    let mut total = 0usize;
    for archive in &archives {
        for entry in archive.entries() {
            let lower = entry.path.to_ascii_lowercase().replace('\\', "/");
            if !lower.ends_with(".ubulk") || !lower.contains("/content/tags/") {
                continue;
            }
            let Ok(bytes) = archive.read(&entry.path) else { continue };
            if bytes.len() < 64 || &bytes[60..64] != b"MALB" {
                continue;
            }
            let key = (
                crate::io::slice::i32_at(&bytes, 36, crate::io::Endian::Le).unwrap(),
                crate::io::slice::i32_at(&bytes, 40, crate::io::Endian::Le).unwrap(),
                crate::io::slice::u32_at(&bytes, 44, crate::io::Endian::Le).unwrap(),
            );
            *census.entry(key).or_default() += 1;
            let group = lower
                .strip_suffix(".ubulk")
                .and_then(|s| s.rsplit('/').next())
                .and_then(|stem| stem.rsplit_once('-').map(|(_, g)| g.to_owned()))
                .unwrap_or_default();
            let seen = by_group.entry(key).or_default();
            if !seen.contains(&group) {
                seen.push(group);
            }
            total += 1;
        }
    }
    println!("read {total} shipped tag blobs");
    for (key, count) in &census {
        let (build_version, build_number, version) = *key;
        let groups = &by_group[key];
        println!(
            "build_version={build_version} build_number={build_number} \
             version={version} ({version:#010x}) -> {count} tags, {} groups{}",
            groups.len(),
            if groups.len() <= 6 {
                format!(" {groups:?}")
            } else {
                String::new()
            }
        );
    }
    // The recorded measurement is `crate::convert::CAMPAIGN_EVOLVED_GENERATION`
    // (convert/mod.rs), whose doc points back here: one generation, on all
    // 12,289 blobs across all 101 shipped groups.
    let expected = crate::convert::CAMPAIGN_EVOLVED_GENERATION;
    assert_eq!(
        census.keys().copied().collect::<Vec<_>>(),
        [expected],
        "the shipped blobs no longer carry one generation"
    );
    assert_eq!(total, 12_289, "expected the whole tag corpus");
    assert_eq!(by_group[&expected].len(), 101, "expected every shipped group");
}

/// The derivations are checked against the 101 groups that *do* ship, which
/// is the only ground truth available for the 38 that do not.
///
/// The derivation functions must reproduce each shipped group's own class,
/// CDO and flag pair exactly as the cooker wrote them (the writer's
/// retargeting is checked separately).
///
///   BLAM_TEST_CE_PAKS=... cargo test --features iostore new_package_corpus -- --ignored --nocapture
#[test]
#[ignore = "requires a Campaign Evolved install; set BLAM_TEST_CE_PAKS"]
fn the_group_derivations_match_every_shipped_group() {
    let archives = open_shipped_archives();
    let mut checked = 0usize;
    let mut seen: std::collections::BTreeSet<String> = Default::default();
    for archive in &archives {
        for entry in archive.entries() {
            let lower = entry.path.to_ascii_lowercase().replace('\\', "/");
            if !lower.ends_with(".uasset") || !lower.contains("/content/tags/") {
                continue;
            }
            let Some(stem) = lower.strip_suffix(".uasset").and_then(|s| s.rsplit('/').next())
            else {
                continue;
            };
            let Some((_, group)) = stem.rsplit_once('-') else { continue };
            if seen.contains(group) {
                continue;
            }
            let Ok(bytes) = archive.read(&entry.path) else { continue };
            let Ok(header) =
                FZenPackageHeader::deserialize(&mut Cursor::new(&bytes[..]), None, CV, HV, None)
            else {
                continue;
            };
            // Counted only once a header parses, so a group whose first
            // package fails is tried again with its next one.
            seen.insert(group.to_owned());
            let Some(export) = header.export_map.first() else { continue };
            assert_eq!(
                export.class_index,
                FPackageObjectIndex::create_script_import(&tag_wrapper_class_path(group)),
                "class derivation is wrong for {group}"
            );
            assert_eq!(
                export.template_index,
                FPackageObjectIndex::create_script_import(&tag_wrapper_cdo_path(group)),
                "CDO derivation is wrong for {group}"
            );
            let (object_flags, package_flags) = tag_package_flags(group);
            assert_eq!(
                header.summary.package_flags, package_flags,
                "package flags are wrong for {group}"
            );
            // `sound` and `ai_mission_dialogue` ship `0x3`, dropping
            // `RF_Transactional`, which is inert in a cooked build.
            let ships_without_transactional = matches!(group, "sound" | "ai_mission_dialogue");
            assert!(
                export.object_flags == object_flags
                    || (ships_without_transactional && export.object_flags == 0x3),
                "object flags are wrong for {group}: {:#x}",
                export.object_flags
            );
            checked += 1;
        }
    }
    println!("checked {checked} groups");
    assert_eq!(checked, seen.len(), "every group seen was checked");
    assert!(checked >= 90, "expected ~101 shipped groups, saw {checked}");
}
