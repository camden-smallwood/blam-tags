use super::*;
use crate::iostore::container::header::EIoContainerHeaderVersion;
use crate::iostore::object::edit::set_object_property;
use crate::iostore::object::export::{read_export, write_export, Export};
use crate::iostore::object::value::PropValue;
use crate::iostore::package::builder::{read_payloads, write_package};
use crate::iostore::package::ue_types::EIoStoreTocVersion;
use crate::iostore::object::usmap::Usmap;
use crate::iostore::IoStoreArchive;
use std::io::Cursor;
use std::path::PathBuf;

const CV: EIoStoreTocVersion = EIoStoreTocVersion::ReplaceIoChunkHashWithIoHash;
const HV: EIoContainerHeaderVersion = EIoContainerHeaderVersion::SoftPackageReferences;

fn class_for(group: &str) -> String {
    format!("Blam{}TagDataAsset", super::tag_wrapper_class_stem(group))
}

/// Repoint `AssetReference` on every shipped tag that has one, rebuild the
/// package, and read it back from the rebuilt bytes.
///
/// Two things are checked, and the second is the one that catches real
/// damage: the new target must come back, **and every other property must
/// be untouched**. An edit that lands while corrupting its neighbours
/// passes any check that only looks at what it meant to change, and
/// rebuilding import arrays is exactly where that goes wrong.
///
/// The no-op control runs first: repointing at the value already there must
/// reproduce the original package **byte for byte**. Without it, "the edit
/// read back" would be equally true of a rebuild that quietly rewrote half
/// the header.
///
///   BLAM_TEST_CE_PAKS=/path/to/Meteorite/Content/Paks \
///     cargo test --features iostore imports::edit_corpus -- --ignored --nocapture
#[test]
#[ignore = "requires a Campaign Evolved install; set BLAM_TEST_CE_PAKS"]
fn repointing_an_asset_reference_survives_a_rebuild() {
    let root = std::env::var("BLAM_TEST_CE_PAKS").expect("set BLAM_TEST_CE_PAKS to the game's Content/Paks");
    let mut utocs: Vec<PathBuf> = std::fs::read_dir(&root)
        .expect("read paks dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("utoc")))
        .filter(|p| !p.file_name().is_some_and(|n| n.eq_ignore_ascii_case("global.utoc")))
        .collect();
    utocs.sort_by(|a, b| crate::iostore::world::compare_mount_paths(a, b));
    let usmap = Usmap::meteorite().expect("bundled usmap");
    const NEW_TARGET: &str = "/Game/_Prototypes/Blueprints/BP_EmptyActor";

    let (mut with_ref, mut noop_identical, mut edited, mut verified, mut neighbours_ok) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut failures: Vec<String> = Vec::new();
    // Packages that fail to open, read, parse or decode are counted and
    // must be none: skipping them silently shrank the denominator instead
    // of failing the gate. The legitimate filters (not a tag, no group
    // suffix, a class the usmap lacks, no import-backed `AssetReference`)
    // stay filters.
    let mut skipped: std::collections::BTreeMap<&str, Vec<String>> = Default::default();
    let mut skip = |kind: &'static str, what: String| skipped.entry(kind).or_default().push(what);

    for utoc in &utocs {
        let archive = match IoStoreArchive::open(utoc) {
            Ok(archive) => archive,
            Err(error) => {
                skip("unopenable containers", format!("{}: {error:#}", utoc.display()));
                continue;
            }
        };
        for entry in archive.entries() {
            let lower = entry.path.to_ascii_lowercase().replace('\\', "/");
            if !lower.ends_with(".uasset") || !lower.contains("/content/tags/") {
                continue;
            }
            let stem = lower.trim_end_matches(".uasset");
            let Some((_, group)) = stem.rsplit('/').next().and_then(|f| f.rsplit_once('-'))
            else {
                continue;
            };
            let class = class_for(group);
            if usmap.get(&class).is_none() {
                continue;
            }
            let bytes = match archive.read(&entry.path) {
                Ok(bytes) => bytes,
                Err(error) => {
                    skip("unreadable entries", format!("{}: {error:#}", entry.path));
                    continue;
                }
            };
            let header = match FZenPackageHeader::deserialize(
                &mut Cursor::new(&bytes[..]),
                None,
                CV,
                HV,
                None,
            ) {
                Ok(header) => header,
                Err(error) => {
                    skip("unparsable headers", format!("{}: {error:#}", entry.path));
                    continue;
                }
            };
            let payloads = match read_payloads(&header, &bytes) {
                Ok(payloads) => payloads,
                Err(error) => {
                    skip("unpayloadable packages", format!("{}: {error:#}", entry.path));
                    continue;
                }
            };
            let (Some(payload), Some(export_entry)) =
                (payloads.first(), header.export_map.first())
            else {
                skip("packages with no export", entry.path.clone());
                continue;
            };
            let names = header.name_map.copy_raw_names();
            let export =
                match read_export(payload, &names, &usmap, &class, export_entry.object_flags) {
                    Ok(export) => export,
                    Err(error) => {
                        skip("undecodable exports", format!("{}: {error:#}", entry.path));
                        continue;
                    }
                };
            let Some(block) = export.properties() else {
                skip("exports with no property block", entry.path.clone());
                continue;
            };
            let Some(PropValue::Object(current)) =
                block.get("AssetReference").map(PropValue::unwrapped)
            else {
                continue;
            };
            let Some(slot) = import_slot_of(*current) else { continue };
            let slots = read_import_slots(&header).expect("slots");
            let ImportSlot::Package(original) = slots[slot].clone() else { continue };
            with_ref += 1;

            // Control: repoint at what is already there.
            let rebuilt_noop = rebuild(&header, &payloads, &export, &class, &usmap, original);
            if rebuilt_noop.as_deref() == Some(&bytes[..]) {
                noop_identical += 1;
            } else if failures.len() < 8 {
                failures.push(format!("{}: no-op rebuild differed", entry.path));
            }

            // The real edit: point it somewhere else entirely.
            let target = ImportTarget {
                package: NEW_TARGET.to_owned(),
                object_hash: public_export_hash("BP_EmptyActor_C"),
            };
            let Some(new_bytes) =
                rebuild(&header, &payloads, &export, &class, &usmap, target)
            else {
                if failures.len() < 8 {
                    failures.push(format!("{}: edited rebuild failed", entry.path));
                }
                continue;
            };
            edited += 1;

            // Read it back from the rebuilt bytes, not from what we wrote.
            let Ok(back_header) = FZenPackageHeader::deserialize(
                &mut Cursor::new(&new_bytes[..]),
                None,
                CV,
                HV,
                None,
            ) else {
                failures.push(format!("{}: rebuilt package did not parse", entry.path));
                continue;
            };
            let back_payloads = read_payloads(&back_header, &new_bytes).expect("payloads");
            let back_names = back_header.name_map.copy_raw_names();
            let back = read_export(
                &back_payloads[0],
                &back_names,
                &usmap,
                &class,
                back_header.export_map[0].object_flags,
            )
            .expect("re-read export");
            let back_block = back.properties().expect("block");

            let resolved = match back_block.get("AssetReference").map(PropValue::unwrapped) {
                Some(PropValue::Object(i)) => import_slot_of(*i)
                    .and_then(|s| read_import_slots(&back_header).ok()?.get(s).cloned())
                    .and_then(|s| match s {
                        ImportSlot::Package(t) => Some(t.package),
                        _ => None,
                    }),
                _ => None,
            };
            if resolved.as_deref() == Some(NEW_TARGET) {
                verified += 1;
            } else if failures.len() < 8 {
                failures.push(format!("{}: read back {resolved:?}", entry.path));
            }

            // Neighbours: every other property must be value-identical, and
            // every other import must still name the same package.
            let others_same = block
                .entries
                .iter()
                .zip(&back_block.entries)
                .all(|(a, b)| {
                    a.name == b.name
                        && (&*a.name == "AssetReference" || a.value.semantic_eq(&b.value))
                })
                && block.entries.len() == back_block.entries.len();
            // Every import slot but the one `AssetReference` now names
            // must be the slot it was, at the same position.
            let edited_slot = match back_block.get("AssetReference").map(PropValue::unwrapped) {
                Some(PropValue::Object(i)) => import_slot_of(*i),
                _ => None,
            };
            let imports_same = match (read_import_slots(&header), read_import_slots(&back_header)) {
                (Ok(before), Ok(after)) => before
                    .iter()
                    .enumerate()
                    .all(|(i, slot)| Some(i) == edited_slot || after.get(i) == Some(slot)),
                _ => false,
            };
            if others_same && imports_same {
                neighbours_ok += 1;
            } else if failures.len() < 8 {
                failures.push(format!("{}: neighbouring properties or imports changed", entry.path));
            }
        }
    }

    println!("tags with AssetReference  {with_ref}");
    println!("no-op rebuild identical   {noop_identical}");
    println!("edited + rebuilt          {edited}");
    println!("new target read back      {verified}");
    println!("neighbours unchanged      {neighbours_ok}");
    for f in &failures {
        println!("FAIL {f}");
    }
    for (kind, what) in &skipped {
        println!("{kind:<26}{}", what.len());
        for one in what.iter().take(5) {
            println!("  {one}");
        }
    }
    assert!(skipped.is_empty(), "some tag packages were skipped: {:?}", skipped.keys().collect::<Vec<_>>());
    assert!(with_ref > 0, "no tag carried an AssetReference");
    assert_eq!(noop_identical, with_ref, "a no-op rebuild was not byte-identical");
    assert_eq!(verified, with_ref, "an edit did not read back");
    assert_eq!(neighbours_ok, with_ref, "an edit disturbed its neighbours");
}

/// The whole chain: repoint a real tag's `AssetReference`, ship it in a mod
/// container, and read it back out of that container.
///
/// The corpus gate above stops at the rebuilt package bytes. This is the
/// step that has its own trap: an override container carries **no directory
/// index**, so reading it back by path returns `NotFound` and the edit looks
/// lost. Chunk ids are the only handle, and the base container is where they
/// come from.
///
///   BLAM_TEST_CE_PAKS=... cargo test --features iostore imports::edit_corpus -- --ignored --nocapture
#[test]
#[ignore = "requires a Campaign Evolved install; set BLAM_TEST_CE_PAKS"]
fn a_repointed_reference_survives_a_mod_container() {
    use crate::iostore::container::writer::{write_mod_container_full, TagOverride};

    let root = std::env::var("BLAM_TEST_CE_PAKS").expect("set BLAM_TEST_CE_PAKS to the game's Content/Paks");
    let mut utocs: Vec<PathBuf> = std::fs::read_dir(&root)
        .expect("read paks dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("utoc")))
        .filter(|p| !p.file_name().is_some_and(|n| n.eq_ignore_ascii_case("global.utoc")))
        .collect();
    utocs.sort_by(|a, b| crate::iostore::world::compare_mount_paths(a, b));
    let usmap = Usmap::meteorite().expect("bundled usmap");
    const NEW_TARGET: &str = "/Game/_Prototypes/Blueprints/BP_EmptyActor";

    // The first tag carrying an AssetReference, whatever it is.
    let mut picked = None;
    'outer: for utoc in &utocs {
        let Ok(archive) = IoStoreArchive::open(utoc) else { continue };
        for entry in archive.entries() {
            let lower = entry.path.to_ascii_lowercase().replace('\\', "/");
            if !lower.ends_with(".uasset") || !lower.contains("/content/tags/") {
                continue;
            }
            let Some((_, group)) = lower
                .trim_end_matches(".uasset")
                .rsplit('/')
                .next()
                .and_then(|f| f.rsplit_once('-'))
            else {
                continue;
            };
            let class = class_for(group);
            if usmap.get(&class).is_none() {
                continue;
            }
            let ubulk = entry.path.replace(".uasset", ".ubulk");
            if !archive.contains(&ubulk) {
                continue;
            }
            let Ok(bytes) = archive.read(&entry.path) else { continue };
            let Ok(header) =
                FZenPackageHeader::deserialize(&mut Cursor::new(&bytes[..]), None, CV, HV, None)
            else {
                continue;
            };
            let Ok(payloads) = read_payloads(&header, &bytes) else { continue };
            let Some(export_entry) = header.export_map.first() else { continue };
            let names = header.name_map.copy_raw_names();
            let Ok(export) = read_export(
                &payloads[0],
                &names,
                &usmap,
                &class,
                export_entry.object_flags,
            ) else {
                continue;
            };
            let has_ref = export
                .properties()
                .and_then(|b| b.get("AssetReference"))
                .is_some();
            if has_ref {
                picked = Some((utoc.clone(), entry.path.clone(), ubulk, class, header, payloads, export));
                break 'outer;
            }
        }
    }
    let (utoc, uasset_path, ubulk_path, class, header, payloads, export) =
        picked.expect("no tag with an AssetReference");

    let target = ImportTarget {
        package: NEW_TARGET.to_owned(),
        object_hash: public_export_hash("BP_EmptyActor_C"),
    };
    let rebuilt = rebuild(&header, &payloads, &export, &class, &usmap, target)
        .expect("rebuild the wrapper");

    let archive = IoStoreArchive::open(&utoc).expect("reopen base");
    let tag_bytes = archive.read(&ubulk_path).expect("read tag body");
    let dir = std::env::temp_dir().join(format!("blam-wrapper-mod-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let out = dir.join("wrappertest-WinGDK_P.utoc");
    write_mod_container_full(
        &[TagOverride {
            archive: &archive,
            ubulk_path: &ubulk_path,
            tag_bytes: &tag_bytes,
            uasset_bytes: Some(&rebuilt),
        }],
        &[],
        &out,
    )
    .expect("write mod container");

    // Read it back BY CHUNK ID: an override container ships no directory
    // index, so every path lookup in it fails.
    let modded = IoStoreArchive::open(&out).expect("open the mod");
    let id = archive.chunk_id_for(&uasset_path).expect("base chunk id");
    let index = modded.find_chunk(&id).expect("the mod carries the .uasset chunk");
    let back_bytes = modded.read_chunk(index).expect("read the chunk back");

    let back_header =
        FZenPackageHeader::deserialize(&mut Cursor::new(&back_bytes[..]), None, CV, HV, None)
            .expect("parse the shipped wrapper");
    let back_payloads = read_payloads(&back_header, &back_bytes).expect("payloads");
    let back_names = back_header.name_map.copy_raw_names();
    let back = read_export(
        &back_payloads[0],
        &back_names,
        &usmap,
        &class,
        back_header.export_map[0].object_flags,
    )
    .expect("decode the shipped wrapper");
    let slots = read_import_slots(&back_header).expect("slots");
    let resolved = match back.properties().and_then(|b| b.get("AssetReference")).map(PropValue::unwrapped) {
        Some(PropValue::Object(i)) => import_slot_of(*i)
            .and_then(|s| slots.get(s))
            .and_then(|s| match s {
                ImportSlot::Package(t) => Some(t.package.clone()),
                _ => None,
            }),
        _ => None,
    };
    println!("{ubulk_path}\n  AssetReference -> {resolved:?}");
    assert_eq!(resolved.as_deref(), Some(NEW_TARGET));

    let _ = std::fs::remove_dir_all(&dir);
}

/// Apply one `AssetReference` change and put the package back together.
fn rebuild(
    header: &FZenPackageHeader,
    payloads: &[Vec<u8>],
    export: &Export,
    class: &str,
    usmap: &Usmap,
    target: ImportTarget,
) -> Option<Vec<u8>> {
    let mut header = header.clone();
    let mut export = export.clone();
    let block = export.properties_mut()?;
    set_object_property(&mut header, block, "AssetReference", target, class, usmap).ok()?;
    let payload = write_export(class, &export, usmap).ok()?;
    let mut payloads = payloads.to_vec();
    payloads[0] = payload;
    write_package(&header, &payloads, HV).ok().map(|(bytes, _)| bytes)
}
