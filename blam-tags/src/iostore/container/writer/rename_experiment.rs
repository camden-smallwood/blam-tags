use super::*;
use crate::iostore::IoStoreArchive;
use crate::iostore::container::header::FIoContainerHeader;
use crate::iostore::package::ue_types::FPackageId;
use crate::iostore::package::zen::FZenPackageHeader;
use std::collections::HashSet;
use std::io::Cursor;
use std::path::PathBuf;
use super::in_place::{InPlacePackageRename, rename_package_in_place_with};
use super::in_place::rename::split_package_path;

fn utocs_under(root: &str) -> Vec<PathBuf> {
    let mut utocs: Vec<PathBuf> = std::fs::read_dir(root)
        .expect("read the paks directory")
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("utoc"))
        })
        .filter(|path| {
            !path
                .file_name()
                .is_some_and(|name| name.eq_ignore_ascii_case("global.utoc"))
        })
        .collect();
    utocs.sort();
    utocs
}

fn header_of(bytes: &[u8]) -> Option<FZenPackageHeader> {
    use crate::iostore::compat::{CE_CONTAINER_HEADER_VERSION, CE_TOC_VERSION};
    FZenPackageHeader::deserialize(
        &mut Cursor::new(bytes),
        None,
        CE_TOC_VERSION,
        CE_CONTAINER_HEADER_VERSION,
        None,
    )
    .ok()
}

/// Which tag packages nothing imports, and which pak each one is in.
///
/// Read-only, and gated on `BLAM_TEST_CE_PAKS` like every other corpus control,
/// because it only reads. It exists so the experiment does not have to take
/// whatever candidate happens to sort first: that is in the largest pak, and
/// restoring a 37 GB pak to undo a one-package edit is a bad trade. Pick a
/// candidate in a small pak and pass it as `BLAM_TEST_CE_RENAME_PACKAGE`.
///
/// The count is also the answer to a real design question — how much of the
/// corpus a zero-referrer restriction would leave usable.
///
///   BLAM_TEST_CE_PAKS=/path/to/Meteorite/Content/Paks \
///     cargo test --release --features iostore rename_experiment \
///       -- --ignored --nocapture report_packages
#[test]
#[ignore = "requires a Campaign Evolved install; set BLAM_TEST_CE_PAKS"]
fn report_packages_nothing_imports() {
    let root = std::env::var("BLAM_TEST_CE_PAKS").expect("set BLAM_TEST_CE_PAKS to the game's Content/Paks");
    let utocs = utocs_under(&root);
    assert!(!utocs.is_empty(), "no pakchunk .utoc found under {root}");

    // Referrer count plus one example referrer's pak, per imported package.
    // Counts rather than lists, because the corpus has 122k packages and
    // keeping every edge would cost far more than the question is worth.
    let mut imported: std::collections::HashMap<String, (usize, String)> =
        std::collections::HashMap::new();
    let mut tags: Vec<(String, String)> = Vec::new();
    let mut assets: Vec<(String, String)> = Vec::new();
    for utoc in &utocs {
        let Ok(archive) = IoStoreArchive::open(utoc) else {
            continue;
        };
        let label = utoc
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        for entry in archive.entries() {
            let lower = entry.path.to_ascii_lowercase().replace('\\', "/");
            if !lower.ends_with(".uasset") {
                continue;
            }
            let Ok(bytes) = archive.read(&entry.path) else {
                continue;
            };
            let Some(header) = header_of(&bytes) else {
                continue;
            };
            for import in &header.imported_package_names {
                let slot = imported
                    .entry(import.to_ascii_lowercase())
                    .or_insert((0, label.clone()));
                slot.0 += 1;
            }
            if lower.contains("/content/tags/") {
                tags.push((label.clone(), header.package_name()));
            } else {
                // Everything that is not a tag: meshes, textures, materials,
                // Wwise events. These are what the *runtime* dereferences
                // through the import path, which a tag wrapper may never do
                // -- Campaign Evolved reads tag data through its own layer
                // and reaches the cooked asset directly. A rename experiment
                // on a tag can therefore pass while proving nothing.
                assets.push((label.clone(), header.package_name()));
            }
        }
    }

    let mut by_pak: std::collections::BTreeMap<&str, Vec<&str>> =
        std::collections::BTreeMap::new();
    // Exactly one referrer is what experiments B and C need: with more than
    // one, a partial failure cannot be told from a partial success.
    let mut single: Vec<(&str, &str, &str)> = Vec::new();
    for (label, name) in &tags {
        match imported.get(&name.to_ascii_lowercase()) {
            None => by_pak.entry(label).or_default().push(name),
            Some((1, referrer)) => single.push((label, name, referrer)),
            Some(_) => {}
        }
    }
    let free: usize = by_pak.values().map(Vec::len).sum();
    let gb_of = |label: &str| {
        std::fs::metadata(
            std::path::Path::new(&root)
                .join(label)
                .with_extension("ucas"),
        )
        .map(|meta| meta.len() as f64 / 1024.0 / 1024.0 / 1024.0)
        .unwrap_or(0.0)
    };

    println!("\ntag packages               {}", tags.len());
    println!("with no importer at all    {free}");
    println!("with exactly one importer  {}\n", single.len());
    for (label, names) in &by_pak {
        println!(
            "{label:<28} {:>5} unimported  {:>6.2} GB ucas  e.g. {}",
            names.len(),
            gb_of(label),
            names[0]
        );
    }

    // Sorted so the cheapest pak to restore comes first, and same-pak
    // referrers before cross-pak ones -- B is the experiment to run before
    // C, because B failing makes C moot.
    println!("\nsingle-importer candidates, cheapest pak first:");
    single.sort_by(|a, b| {
        // Same pak before cross-pak, then cheapest to restore first. The
        // tuple compares a label against a label; comparing the package
        // name against it instead silently sorts by nothing at all.
        (a.0 != a.2).cmp(&(b.0 != b.2)).then(
            gb_of(a.0)
                .partial_cmp(&gb_of(b.0))
                .unwrap_or(std::cmp::Ordering::Equal),
        )
    });
    // Both kinds, cheapest of each, rather than the cheapest overall: the
    // two are different experiments and the cost of running them differs by
    // two orders of magnitude, so the choice is the caller's to make.
    for (scope, cross) in [
        ("B, referrer in the same pak", false),
        ("C, referrer elsewhere", true),
    ] {
        println!("\n  experiment {scope}:");
        let mut shown = 0;
        for (label, name, _) in single.iter().filter(|(l, _, r)| (l != r) == cross) {
            println!("  {:>6.2} GB  {label:<26} {name}", gb_of(label));
            shown += 1;
            if shown == 5 {
                break;
            }
        }
        if shown == 0 {
            println!("  (none)");
        }
    }
    // Non-tag assets with exactly one referrer, in the cheapest paks. These
    // are the only subjects that can actually falsify the redirect question:
    // a mesh or texture that a single material or level imports is on the
    // runtime's import path, so withholding the redirect has to break
    // something visible. A test that cannot break anything cannot prove
    // anything either.
    let mut single_assets: Vec<(&str, &str, &str)> = assets
        .iter()
        .filter_map(
            |(label, name)| match imported.get(&name.to_ascii_lowercase()) {
                Some((1, referrer)) => Some((label.as_str(), name.as_str(), referrer.as_str())),
                _ => None,
            },
        )
        .collect();
    single_assets.sort_by(|a, b| {
        gb_of(a.0)
            .partial_cmp(&gb_of(b.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    println!(
        "\nnon-tag packages {}, of which {} have exactly one importer",
        assets.len(),
        single_assets.len()
    );
    println!("cheapest paks first:");
    for (label, name, referrer) in single_assets.iter().take(20) {
        println!(
            "  {:>6.2} GB  {label:<26} {name}\n              imported by {referrer}",
            gb_of(label)
        );
    }
    // A named slice of the corpus, for picking a subject by what it *is*
    // rather than by how cheap its pak is. Referrer counts here are UE
    // imports only -- a tag is also reached through Halo's own reference
    // path, which no count in this report can see, so a zero here does not
    // mean nothing points at it.
    if let Ok(filter) = std::env::var("BLAM_TEST_CE_RENAME_FILTER") {
        let filter = filter.to_ascii_lowercase();
        let mut matched: Vec<(&str, &str, usize)> = tags
            .iter()
            .filter(|(_, name)| name.to_ascii_lowercase().contains(&filter))
            .map(|(label, name)| {
                let count = imported
                    .get(&name.to_ascii_lowercase())
                    .map_or(0, |(count, _)| *count);
                (label.as_str(), name.as_str(), count)
            })
            .collect();
        matched.sort_by_key(|(_, name, _)| *name);
        println!("\n{} tags matching {filter:?}:", matched.len());
        for (label, name, count) in matched.iter().take(40) {
            println!("  {count:>3} importers  {label:<26} {name}");
        }
    }

    assert!(!tags.is_empty(), "no tag package was found under BLAM_TEST_CE_PAKS");
}

/// Move one package inside a copied install, and print what to watch for.
///
/// Which experiment this is depends on what you point it at.
///
/// **A — control.** No `BLAM_TEST_CE_RENAME_PACKAGE`; a tag nothing imports is chosen
/// for you. This isolates the container surgery from the redirect question
/// entirely: if the level still loads, the TOC rewrite, the tombstones and
/// the store re-registration are all sound. If A fails, the redirect was
/// never the problem and the rest of the plan is moot.
///
/// **B and C.** Name a package that something imports. One referrer in the
/// same pak is B; one in a different pak is C. B passing and C failing is
/// the signature of per-container redirect scoping, and it is the outcome
/// most likely to slip past casual testing.
///
/// The decisive observable is not "does it look right" — it is the game's
/// own log. `LogStreaming` names the `FPackageId` in hex when a package
/// import fails to resolve, so the old id printed below is what to search
/// `Meteorite/Saved/Logs/*.log` for after loading a level.
///
///   BLAM_TEST_CE_RENAME_EXPERIMENT=/path/to/a/COPY/of/Content/Paks \
///     cargo test --release --features iostore rename_experiment \
///       -- --ignored --nocapture
#[test]
#[ignore = "writes to a copied Campaign Evolved install; set BLAM_TEST_CE_RENAME_EXPERIMENT"]
fn move_one_package_in_a_copied_install() {
    let root = std::env::var("BLAM_TEST_CE_RENAME_EXPERIMENT")
        .expect("set BLAM_TEST_CE_RENAME_EXPERIMENT to a COPY of the game's Content/Paks");
    // The negative control, and the only thing that makes a positive result
    // mean anything. If the referrer still resolves with no redirect
    // installed, then whatever kept it working was never the redirect, and
    // a passing run with one proves nothing about it.
    let redirect = std::env::var("BLAM_TEST_CE_RENAME_REDIRECT").as_deref() != Ok("0");
    // The other gated tests read; this one writes. Pointing it at the
    // install every other test measures would corrupt the baseline every
    // later answer is compared against.
    if let Ok(live) = std::env::var("BLAM_TEST_CE_PAKS") {
        let same = std::fs::canonicalize(&root)
            .ok()
            .zip(std::fs::canonicalize(&live).ok())
            .is_some_and(|(a, b)| a == b);
        assert!(
            !same,
            "BLAM_TEST_CE_RENAME_EXPERIMENT points at the same directory as BLAM_TEST_CE_PAKS.\n\
             Copy the Paks folder first — this test rewrites a .utoc in place."
        );
    }

    let utocs = utocs_under(&root);
    assert!(!utocs.is_empty(), "no pakchunk .utoc found under {root}");

    // One pass over every package, collecting what each one imports. Cheaper
    // than asking "who imports X?" per candidate, and it answers that for
    // every package at once.
    let mut imported: HashSet<String> = HashSet::new();
    let mut referrers_of_target: Vec<(String, String)> = Vec::new();
    let mut tags: Vec<(usize, String)> = Vec::new();
    let mut found: Option<(usize, String)> = None;
    let wanted = std::env::var("BLAM_TEST_CE_RENAME_PACKAGE").ok();
    let wanted_lower = wanted.as_ref().map(|name| name.to_ascii_lowercase());

    for (index, utoc) in utocs.iter().enumerate() {
        let Ok(archive) = IoStoreArchive::open(utoc) else {
            continue;
        };
        let label = utoc
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        for entry in archive.entries() {
            let lower = entry.path.to_ascii_lowercase().replace('\\', "/");
            if !lower.ends_with(".uasset") {
                continue;
            }
            let Ok(bytes) = archive.read(&entry.path) else {
                continue;
            };
            let Some(header) = header_of(&bytes) else {
                continue;
            };
            let name = header.package_name();
            // Located during the same pass that reads it, rather than by a
            // second search afterwards. A named package and a reported
            // candidate then agree by construction — a separate lookup can
            // disagree with the scan about where a package is, and the
            // failure looks like "not in any container" when it is right
            // there.
            if wanted_lower.as_deref() == Some(name.to_ascii_lowercase().as_str()) {
                found = Some((index, name.clone()));
            }
            for import in &header.imported_package_names {
                let import = import.to_ascii_lowercase();
                if wanted_lower.as_deref() == Some(import.as_str()) {
                    referrers_of_target.push((name.clone(), label.clone()));
                }
                imported.insert(import);
            }
            if wanted.is_none() && lower.contains("/content/tags/") {
                tags.push((index, name));
            }
        }
    }

    let (container, package) = match wanted {
        Some(package) => found.unwrap_or_else(|| {
            panic!("no package under {root} is named {package}");
        }),
        None => {
            let free: Vec<&(usize, String)> = tags
                .iter()
                .filter(|(_, name)| !imported.contains(&name.to_ascii_lowercase()))
                .collect();
            println!(
                "{} of {} tag packages have no importer at all",
                free.len(),
                tags.len()
            );
            let chosen = free
                .first()
                .expect("no tag package is free of importers; name one with BLAM_TEST_CE_RENAME_PACKAGE");
            (chosen.0, chosen.1.clone())
        }
    };

    let (parent, leaf) = split_package_path(&package);
    let destination = format!("{parent}/baboonmoved-{leaf}");
    let old_id = FPackageId::from_name(&package);
    let new_id = FPackageId::from_name(&destination);
    let utoc = &utocs[container];

    println!("\n--- experiment ---");
    println!("container   {}", utoc.display());
    println!("from        {package}");
    println!("to          {destination}");
    println!("old id      0x{:016X}", old_id.0);
    println!("new id      0x{:016X}", new_id.0);
    println!(
        "redirect    {}",
        if redirect {
            "installed"
        } else {
            "NONE - negative control"
        }
    );
    println!("referrers   {}", referrers_of_target.len());
    for (referrer, label) in &referrers_of_target {
        let elsewhere = if label
            == &utoc
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default()
        {
            "same pak"
        } else {
            "OTHER PAK — this is experiment C"
        };
        println!("            {referrer}  [{label}, {elsewhere}]");
    }

    let archive = IoStoreArchive::open(utoc).expect("open the container to write");
    rename_package_in_place_with(
        &archive,
        utoc,
        &InPlacePackageRename {
            old_package_path: &package,
            new_package_path: &destination,
            replacement_export_bundle: None,
            replacement_bulk_data: None,
            minimum_appended_index: None,
            redirect,
        },
    )
    .expect("the rename itself");
    drop(archive);

    // Reopening proves only that the write is well-formed. It says nothing
    // about the runtime, which is the entire point of the experiment.
    let reopened = IoStoreArchive::open(utoc).expect("reopen after the rename");
    assert!(
        reopened
            .find_chunk(&make_chunk_id(new_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA))
            .is_some(),
        "the package is at its new id"
    );
    assert!(
        reopened
            .find_chunk(&make_chunk_id(old_id.0, 0, CHUNK_TYPE_EXPORT_BUNDLE_DATA))
            .is_none(),
        "and no longer at the old one"
    );

    // Prove the redirect is in the container before any conclusion is drawn
    // about whether the engine honours it. A negative in-game result means
    // two completely different things depending on this, and the cheaper
    // explanation -- that nothing was written -- has to be eliminated first.
    if redirect {
        let header_index = (0..reopened.chunk_count())
            .find(|slot| {
                reopened
                    .chunk_id(*slot)
                    .is_ok_and(|id| id.chunk_type() == CHUNK_TYPE_CONTAINER_HEADER)
            })
            .expect("the container has a header chunk");
        let header = FIoContainerHeader::deserialize(
            &mut Cursor::new(reopened.read_chunk(header_index).expect("read header")),
            None,
        )
        .expect("the container header parses");
        match header.lookup_package_redirect(old_id) {
            Some(target) if target == new_id => {
                println!("redirect verified in container: old -> new")
            }
            Some(other) => panic!("redirect points at 0x{:016X}, not the new id", other.0),
            None => panic!("no redirect was written for 0x{:016X}", old_id.0),
        }
    }

    println!("\nwritten. now run the copied install and load a level, then:");
    println!("  grep -i {:016x} Meteorite/Saved/Logs/*.log", old_id.0);
    println!(
        "a hit is the runtime failing to resolve the old id — the redirect did not apply."
    );
    println!("no hit, and the asset renders: the redirect resolved imports.");
}
