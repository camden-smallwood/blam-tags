use super::*;
use crate::iostore::container::header::EIoContainerHeaderVersion;
use crate::iostore::package::ue_types::EIoStoreTocVersion;
use crate::iostore::IoStoreArchive;
use std::io::Cursor;
use std::path::PathBuf;

const CV: EIoStoreTocVersion = EIoStoreTocVersion::ReplaceIoChunkHashWithIoHash;
const HV: EIoContainerHeaderVersion = EIoContainerHeaderVersion::SoftPackageReferences;

/// Reading the import map into targets and writing it straight back must
/// reproduce all four arrays, byte for byte, on every shipped tag package.
///
/// This is the control the edit path rests on. `write_import_slots`
/// rederives ordering and deduplication from rules rather than copying what
/// was there, so an edit that changes one target rebuilds *everything* — and
/// if the rules were even slightly wrong, the damage would land on packages
/// the user never edited a reference in. Proving the no-op case reproduces
/// the cook exactly is what separates "rebuilt" from "rearranged".
///
///   BLAM_TEST_CE_PAKS=/path/to/Meteorite/Content/Paks \
///     cargo test --features iostore imports::corpus -- --ignored --nocapture
#[test]
#[ignore = "requires a Campaign Evolved install; set BLAM_TEST_CE_PAKS"]
fn rederiving_the_import_arrays_reproduces_every_shipped_tag() {
    let Ok(root) = std::env::var("BLAM_TEST_CE_PAKS") else {
        panic!("set BLAM_TEST_CE_PAKS to the game's Content/Paks");
    };
    let mut utocs: Vec<PathBuf> = std::fs::read_dir(&root)
        .expect("read paks dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("utoc")))
        .filter(|p| !p.file_name().is_some_and(|n| n.eq_ignore_ascii_case("global.utoc")))
        .collect();
    utocs.sort_by(|a, b| crate::iostore::world::compare_mount_paths(a, b));

    let (mut total, mut with_imports, mut identical) = (0usize, 0usize, 0usize);
    let mut mismatches: Vec<String> = Vec::new();
    // A package that cannot be opened, read or parsed is a failure, not a
    // smaller denominator: skipping it silently let a parser change that
    // broke all but one package pass.
    let (mut unopenable, mut unreadable, mut unparsable) =
        (Vec::<String>::new(), Vec::<String>::new(), Vec::<String>::new());

    for utoc in &utocs {
        let archive = match IoStoreArchive::open(utoc) {
            Ok(archive) => archive,
            Err(error) => {
                unopenable.push(format!("{}: {error:#}", utoc.display()));
                continue;
            }
        };
        for entry in archive.entries() {
            let lower = entry.path.to_ascii_lowercase().replace('\\', "/");
            if !lower.ends_with(".uasset") || !lower.contains("/content/tags/") {
                continue;
            }
            let bytes = match archive.read(&entry.path) {
                Ok(bytes) => bytes,
                Err(error) => {
                    unreadable.push(format!("{}: {error:#}", entry.path));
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
                    unparsable.push(format!("{}: {error:#}", entry.path));
                    continue;
                }
            };
            total += 1;
            if !header.imported_packages.is_empty() {
                with_imports += 1;
            }

            let slots = read_import_slots(&header).expect("resolve import slots");
            let mut rebuilt = header.clone();
            write_import_slots(&mut rebuilt, &slots).expect("rewrite import slots");

            if rebuilt.import_map == header.import_map
                && rebuilt.imported_packages == header.imported_packages
                && rebuilt.imported_package_names == header.imported_package_names
                && rebuilt.imported_public_export_hashes == header.imported_public_export_hashes
            {
                identical += 1;
            } else if mismatches.len() < 10 {
                mismatches.push(format!(
                    "{}\n  map {} -> {}\n  pkgs {:?} -> {:?}\n  hashes {:?} -> {:?}",
                    entry.path,
                    header.import_map.len(),
                    rebuilt.import_map.len(),
                    header.imported_package_names,
                    rebuilt.imported_package_names,
                    header.imported_public_export_hashes,
                    rebuilt.imported_public_export_hashes,
                ));
            }
        }
    }

    println!("tag packages          {total}");
    println!("with package imports  {with_imports}");
    println!("arrays reproduced     {identical}");
    for m in &mismatches {
        println!("MISMATCH {m}");
    }
    for (what, failures) in [
        ("unopenable containers", &unopenable),
        ("unreadable entries", &unreadable),
        ("unparsable headers", &unparsable),
    ] {
        println!("{what:<22}{}", failures.len());
        for failure in failures.iter().take(5) {
            println!("  {failure}");
        }
    }
    assert!(unopenable.is_empty(), "{} containers did not open", unopenable.len());
    assert!(unreadable.is_empty(), "{} tag packages could not be read", unreadable.len());
    assert!(unparsable.is_empty(), "{} tag headers did not parse", unparsable.len());
    // The shipped corpus size recorded with `tag_package_flags`.
    assert_eq!(total, 12_291, "expected every shipped tag package");
    assert_eq!(identical, total, "some packages did not rebuild identically");
}
