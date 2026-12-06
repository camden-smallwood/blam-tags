//! A package's imports as *targets* rather than as indices.
//!
//! A Zen package names an imported object with an `FPackageObjectIndex` of kind
//! `PackageImport`, which carries two indices: one into `imported_packages`
//! (parallel to `imported_package_names`) and one into
//! `imported_public_export_hashes`. Neither says what the import *is* — the
//! answer is spread across three arrays, and every one of them is order- and
//! index-sensitive.
//!
//! That shape is fine to read and hostile to edit. Repointing a reference at a
//! different package means changing an id, a name, a hash, and possibly the
//! position of all three, because `imported_packages` is sorted by id. Doing it
//! by hand on the arrays is how an editor silently produces a package whose
//! import indices no longer mean what its payload thinks they mean.
//!
//! So: read the import map into resolved [`ImportSlot`]s, change the one you
//! want, and write the slots back. [`write_import_slots`] rederives the import
//! map and those three arrays from the slot list.
//!
//! **Slot order is preserved, and that is the point.** An export payload holds
//! `FPackageIndex` values that are positions in the import map, so keeping
//! those positions fixed means an edit never has to rewrite the payload — only
//! the arrays behind the slots move. (Synthesizing a package *from scratch* is
//! the harder problem, because there the slot order is the cooker's linker
//! order and is not reproducible; that is a different job from editing one.)

use anyhow::{bail, Result};

use super::cityhash::lower_utf16_cityhash;
use super::ue_types::{
    FPackageId, FPackageImportReference, FPackageObjectIndex, FPackageObjectIndexType,
};
use super::zen::{EObjectFlags, FZenPackageHeader};

/// An imported object, named rather than indexed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportTarget {
    /// The full package path, e.g. `/Game/Characters/Elite/BP_Elite`.
    pub package: String,
    /// The imported object's public export hash — see [`public_export_hash`].
    pub object_hash: u64,
}

/// One entry of a package's import map.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportSlot {
    /// A native object from a `/Script/...` module, identified by a hash of its
    /// object path. Carried through unchanged: nothing about it depends on the
    /// package's own arrays.
    Script(FPackageObjectIndex),
    /// An object in another package.
    Package(ImportTarget),
    /// The null slot. Cooked tag packages carry one per imported package.
    Null,
}

/// The hash a public export is addressed by: CityHash64 of the lowercased
/// UTF-16LE *package-relative path* (`outer/inner`, no leading slash), per
/// `FPackageStoreOptimizer::ProcessExports` (PackageStoreOptimizer.cpp). For a
/// top-level export, which is what a tag wrapper's main export is, that path
/// is just its object name; a nested export's includes its outers. Only public
/// exports have one: a non-public export stores 0.
///
/// The same function produces an `FPackageId` from a package name — the two are
/// different namespaces computed identically, which is why they are easy to
/// swap by accident.
pub fn public_export_hash(relative_path: &str) -> u64 {
    lower_utf16_cityhash(relative_path)
}

/// The public export hash export `export_index` would have if it were named
/// `object_name`: [`public_export_hash`] of its package-relative path, its
/// outers' names joined by `/` before `object_name`. Taking the name lets an
/// editor ask what a rename would produce before applying it.
///
/// `None` when the outer chain leaves the export map (an outer that is not an
/// export of this package), names an entry the name map cannot render, or
/// loops. Whether the export is public at all is the caller's question: a
/// non-public export stores 0, whatever its path.
pub fn public_export_hash_of(
    header: &FZenPackageHeader,
    export_index: usize,
    object_name: &str,
) -> Option<u64> {
    let mut path = object_name.to_owned();
    let mut outer = header.export_map.get(export_index)?.outer_index;
    // Each step moves to a different export, so a chain longer than the map
    // can only be a loop.
    for _ in 0..header.export_map.len() {
        if outer.is_null() {
            return Some(public_export_hash(&path));
        }
        if outer.kind() != FPackageObjectIndexType::Export {
            return None;
        }
        let ex = header.export_map.get(outer.raw_index() as usize)?;
        let name = header.name_map.try_get(ex.object_name)?;
        path = format!("{name}/{path}");
        outer = ex.outer_index;
    }
    None
}

/// Resolve a package's import map into named targets.
pub fn read_import_slots(header: &FZenPackageHeader) -> Result<Vec<ImportSlot>> {
    header
        .import_map
        .iter()
        .enumerate()
        .map(|(i, entry)| match entry.kind() {
            FPackageObjectIndexType::Null => Ok(ImportSlot::Null),
            FPackageObjectIndexType::ScriptImport => Ok(ImportSlot::Script(*entry)),
            FPackageObjectIndexType::Export => {
                bail!("import map slot {i} is an Export index, which cannot be resolved")
            }
            FPackageObjectIndexType::PackageImport => {
                let reference = entry
                    .package_import()
                    .ok_or_else(|| anyhow::anyhow!("import map slot {i} is not a package import"))?;
                let package = header
                    .imported_package_names
                    .get(reference.imported_package_index as usize)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "import map slot {i} names package {} of {}",
                            reference.imported_package_index,
                            header.imported_package_names.len()
                        )
                    })?
                    .clone();
                let object_hash = *header
                    .imported_public_export_hashes
                    .get(reference.imported_public_export_hash_index as usize)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "import map slot {i} names hash {} of {}",
                            reference.imported_public_export_hash_index,
                            header.imported_public_export_hashes.len()
                        )
                    })?;
                Ok(ImportSlot::Package(ImportTarget { package, object_hash }))
            }
        })
        .collect()
}

/// Rebuild `import_map`, `imported_packages`, `imported_package_names` and
/// `imported_public_export_hashes` from `slots`, and retarget every export that
/// names one of them.
///
/// The rules are the cook's own, and were measured over every shipped tag
/// package: `imported_packages` ascends by `FPackageId`, each
/// `imported_package_names[i]` is the name hashing to `imported_packages[i]`,
/// and `imported_public_export_hashes` holds one entry per unique
/// `(package index, hash)` pair in import-map first-use order.
///
/// Those two arrays are what an export's `class`, `super`, `template` and `outer`
/// index into when the reference is a package import: the payload is the pair
/// `(imported_package_index, imported_public_export_hash_index)`, not a slot number.
/// So rebuilding them has to rewrite the export map with them. Appending a package
/// that sorts before an existing one moves every later package's index underneath
/// the exports that name it, and a retarget can drop a hash entry, leaving a
/// Blueprint-class export describing another class -- or an index past the end, which
/// is no class at all. `header.import_map` was already rebuilt here, so the slots
/// stayed consistent; it was the export map that was left behind.
///
/// Deduping the hashes by hash alone is wrong — two packages can export objects
/// whose names collide, and merging them costs eight bytes and points one
/// package's import at another's export.
pub fn write_import_slots(header: &mut FZenPackageHeader, slots: &[ImportSlot]) -> Result<()> {
    // Packages first: the id ordering decides every `imported_package_index`,
    // so it has to be settled before any slot can be numbered.
    let mut packages: Vec<(FPackageId, String)> = Vec::new();
    for slot in slots {
        if let ImportSlot::Package(target) = slot {
            let id = FPackageId::from_name(&target.package);
            if !packages.iter().any(|(existing, _)| *existing == id) {
                packages.push((id, target.package.clone()));
            }
        }
    }
    packages.sort_by_key(|(id, _)| *id);

    let index_of = |package: &str| -> Result<u32> {
        let id = FPackageId::from_name(package);
        packages
            .iter()
            .position(|(existing, _)| *existing == id)
            .map(|i| i as u32)
            .ok_or_else(|| anyhow::anyhow!("package {package} was not collected"))
    };

    let mut hashes: Vec<u64> = Vec::new();
    let mut pairs: Vec<(u32, u64)> = Vec::new();
    let mut import_map = Vec::with_capacity(slots.len());
    for slot in slots {
        import_map.push(match slot {
            ImportSlot::Null => FPackageObjectIndex::create_null(),
            ImportSlot::Script(index) => *index,
            ImportSlot::Package(target) => {
                let package_index = index_of(&target.package)?;
                let key = (package_index, target.object_hash);
                let hash_index = match pairs.iter().position(|existing| *existing == key) {
                    Some(i) => i as u32,
                    None => {
                        pairs.push(key);
                        hashes.push(target.object_hash);
                        (hashes.len() - 1) as u32
                    }
                };
                FPackageObjectIndex::create_package_import(FPackageImportReference {
                    imported_package_index: package_index,
                    imported_public_export_hash_index: hash_index,
                })
            }
        });
    }

    // The export map, against the numbering this is about to install. Done before
    // anything is assigned, so a refused retarget leaves the header exactly as it
    // was rather than half-rebuilt.
    let old_names = std::mem::take(&mut header.imported_package_names);
    let old_hashes = std::mem::take(&mut header.imported_public_export_hashes);
    let resolve = |name: &str, hash: u64| -> Option<(u32, u32)> {
        let id = FPackageId::from_name(name);
        let package_index = packages.iter().position(|(existing, _)| *existing == id)? as u32;
        pairs
            .iter()
            .position(|(existing, existing_hash)| {
                *existing == package_index && *existing_hash == hash
            })
            .map(|index| (package_index, index as u32))
    };
    let named_pair = |reference: &FPackageImportReference| -> Option<(String, u64)> {
        let name = old_names.get(reference.imported_package_index as usize)?.clone();
        let hash = *old_hashes.get(reference.imported_public_export_hash_index as usize)?;
        Some((name, hash))
    };
    let mut exports = header.export_map.clone();
    for (number, export) in exports.iter_mut().enumerate() {
        for (what, index) in [
            ("outer", &mut export.outer_index),
            ("class", &mut export.class_index),
            ("super", &mut export.super_index),
            ("template", &mut export.template_index),
        ] {
            let Some(reference) = index.package_import() else {
                continue;
            };
            // A reference that cannot be read against the arrays it was written
            // with was already broken before this call, and rewriting it here would
            // only hide that. Leave it for the reader to report.
            let Some((name, hash)) = named_pair(&reference) else {
                continue;
            };
            match resolve(&name, hash) {
                Some((package_index, hash_index)) => {
                    *index = FPackageObjectIndex::create_package_import(FPackageImportReference {
                        imported_package_index: package_index,
                        imported_public_export_hash_index: hash_index,
                    });
                }
                // The slot that carried it is gone -- retargeted to Null, or to
                // another package. An export naming a pair the file no longer lists
                // would not fail until somebody reopened it and found the class had
                // changed or vanished, so the edit is refused here instead.
                None => {
                    header.imported_package_names = old_names;
                    header.imported_public_export_hashes = old_hashes;
                    return Err(anyhow::anyhow!(
                        "export {number} names {what} {name}, which the new import list                          no longer imports"
                    ));
                }
            }
        }
    }
    header.export_map = exports;

    header.import_map = import_map;
    header.imported_packages = packages.iter().map(|(id, _)| *id).collect();
    header.imported_package_names = packages.into_iter().map(|(_, name)| name).collect();
    header.imported_public_export_hashes = hashes;
    Ok(())
}

/// The `FPackageIndex` an export property uses to name import slot `slot`.
///
/// Imports are negative and one-based, so slot 0 is `-1`. Getting this wrong
/// reads as an off-by-one that still resolves — to the neighbouring import.
pub fn import_package_index(slot: usize) -> i32 {
    -(slot as i32) - 1
}

/// The import slot an export property's `FPackageIndex` names, or `None` when
/// it names an export or nothing.
pub fn import_slot_of(package_index: i32) -> Option<usize> {
    // `!x` is `-x - 1` without the overflow `i32::MIN` would hit.
    (package_index < 0).then_some((!package_index) as usize)
}

/// The wrapper class the cook gives a tag of `group_longname`.
///
/// `biped` → `/Script/BlamSynchronization.BlamBipedTagDataAsset`. All 101
/// shipped groups follow this mechanically. It is a *candidate*: a caller with
/// the package in hand should hash it and check
/// `FPackageObjectIndex::create_script_import(..) == export.class_index` rather
/// than trust the name, because decoding against a wrong class does not error —
/// it produces plausible values.
pub fn tag_wrapper_class_path(group_longname: &str) -> String {
    format!(
        "{TAG_WRAPPER_MODULE_PATH}.Blam{}TagDataAsset",
        tag_wrapper_class_stem(group_longname)
    )
}

/// The class-default object of [`tag_wrapper_class_path`] — every tag export's
/// `template_index`.
///
/// The `Default__` prefix goes on the *object* name, not the module path, so
/// this is not a prefix of the class path and cannot be derived by string
/// concatenation from it.
pub fn tag_wrapper_cdo_path(group_longname: &str) -> String {
    format!(
        "{TAG_WRAPPER_MODULE_PATH}.Default__Blam{}TagDataAsset",
        tag_wrapper_class_stem(group_longname)
    )
}

/// The module package every tag wrapper imports alongside its class and CDO.
/// Those three are the entire script-import set of a shipped tag — 12,290 of
/// 12,291, the exception being `player_model_customization_globals` at five.
pub const TAG_WRAPPER_MODULE_PATH: &str = "/Script/BlamSynchronization";

/// `frame_event_list` → `FrameEventList`. Shared by the class and its CDO so
/// the two spellings cannot drift apart.
fn tag_wrapper_class_stem(group_longname: &str) -> String {
    let mut pascal = String::with_capacity(group_longname.len());
    for word in group_longname.split('_').filter(|w| !w.is_empty()) {
        let mut chars = word.chars();
        if let Some(first) = chars.next() {
            pascal.extend(first.to_uppercase());
            pascal.push_str(&chars.as_str().to_ascii_lowercase());
        }
    }
    pascal
}

/// The groups the cook emits as `_Generated_` level content, which carry
/// `PKG_CookGenerated` and drop `RF_Standalone`/`RF_Transactional`.
///
/// All 312 of them live in per-level paks, never `pakchunk0`.
const GENERATED_GROUPS: &[&str] = &[
    "scenario",
    "scenario_structure_bsp",
    "scenario_structure_lighting_info",
    "structure_design",
    "structure_seams",
];

/// The `EPackageFlags` bits a tag wrapper carries (ObjectMacros.h); its
/// object flags are [`EObjectFlags`](super::zen::EObjectFlags).
pub(crate) const PKG_COOKED: u32 = 0x200;
pub(crate) const PKG_UNVERSIONED_PROPERTIES: u32 = 0x2000;
pub(crate) const PKG_COOK_GENERATED: u32 = 0x0800_0000;
pub(crate) const PKG_FILTER_EDITOR_ONLY: u32 = 0x8000_0000;

/// `(object_flags, package_flags)` for a tag wrapper of `group_longname`.
///
/// Measured over all 12,291 shipped tag packages: `0xb`/`0x80002200` for every
/// group except the five in `GENERATED_GROUPS`. 2,563 `sound` and one
/// `ai_mission_dialogue` ship `0x3` instead, dropping `RF_Transactional`, which
/// is inert in a cooked build — so the majority value is used for them too.
pub fn tag_package_flags(group_longname: &str) -> (u32, u32) {
    // Case-insensitive, as `tag_wrapper_class_stem` is: the class and flags of
    // one wrapper must come from the same reading of its group.
    if GENERATED_GROUPS.iter().any(|group| group.eq_ignore_ascii_case(group_longname)) {
        (
            EObjectFlags::PUBLIC.bits(),
            PKG_FILTER_EDITOR_ONLY | PKG_COOK_GENERATED | PKG_UNVERSIONED_PROPERTIES | PKG_COOKED,
        )
    } else {
        (
            (EObjectFlags::PUBLIC | EObjectFlags::STANDALONE | EObjectFlags::TRANSACTIONAL).bits(),
            PKG_FILTER_EDITOR_ONLY | PKG_UNVERSIONED_PROPERTIES | PKG_COOKED,
        )
    }
}

/// Split a cooked tag package path into `(halo-relative path, group long name)`.
///
/// `/Game/Tags/objects/characters/elite/elite-biped` →
/// `("objects/characters/elite/elite", "biped")`. Splits on the **last** hyphen:
/// tag names contain hyphens, group long names do not contain slashes.
pub fn split_tag_package(package: &str) -> Option<(&str, &str)> {
    // Package names compare case-insensitively, so any spelling of the prefix
    // names the same folder.
    const PREFIX: &str = "/Game/Tags/";
    let rest = package
        .get(..PREFIX.len())
        .filter(|head| head.eq_ignore_ascii_case(PREFIX))
        .map(|_| &package[PREFIX.len()..])?;
    let (path, group) = rest.rsplit_once('-')?;
    if path.is_empty() || group.is_empty() || group.contains('/') {
        return None;
    }
    Some((path, group))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every public export in a real package hashes back to the value the
    /// cooker stored, and a nested export's hash covers its outers' names.
    #[test]
    fn a_public_export_hash_is_of_the_package_relative_path() {
        use crate::iostore::container::header::EIoContainerHeaderVersion;
        use crate::iostore::package::ue_types::EIoStoreTocVersion;
        let package = include_bytes!("../../../../tests/fixtures/ce/multi-export.uasset");
        let mut header = FZenPackageHeader::deserialize(
            &mut std::io::Cursor::new(&package[..]),
            None,
            EIoStoreTocVersion::ReplaceIoChunkHashWithIoHash,
            EIoContainerHeaderVersion::SoftPackageReferences,
            None,
        )
        .expect("parse fixture package");
        let mut checked = 0;
        for (i, export) in header.export_map.iter().enumerate() {
            if export.public_export_hash == 0 {
                continue;
            }
            let name = header.name_map.try_get(export.object_name).expect("export name");
            assert_eq!(
                public_export_hash_of(&header, i, &name),
                Some(export.public_export_hash),
                "export {i} ({name})"
            );
            checked += 1;
        }
        assert!(checked > 0, "the fixture has no public export to check");

        // Nest export 1 under export 0: its path gains the outer's name.
        assert!(header.export_map.len() >= 2, "the fixture has fewer than two exports");
        header.export_map[0].outer_index = FPackageObjectIndex::create_null();
        header.export_map[1].outer_index = FPackageObjectIndex::create_export(0);
        let outer = header.name_map.try_get(header.export_map[0].object_name).expect("name").into_owned();
        assert_eq!(
            public_export_hash_of(&header, 1, "Inner"),
            Some(public_export_hash(&format!("{outer}/Inner")))
        );
        // A loop through the export map has no path.
        header.export_map[0].outer_index = FPackageObjectIndex::create_export(1);
        assert_eq!(public_export_hash_of(&header, 1, "Inner"), None);
    }

    #[test]
    fn a_tag_package_prefix_in_any_letter_case_still_splits() {
        assert_eq!(split_tag_package("/Game/tags/a/b-biped"), Some(("a/b", "biped")));
        assert_eq!(split_tag_package("/GAME/TAGS/a/b-biped"), Some(("a/b", "biped")));
        assert_eq!(split_tag_package("/Game/Other/a/b-biped"), None);
    }

    #[test]
    fn the_most_negative_package_index_names_the_last_import_slot_without_overflowing() {
        assert_eq!(import_slot_of(-1), Some(0));
        assert_eq!(import_slot_of(i32::MIN), Some(i32::MAX as usize));
        assert_eq!(import_slot_of(0), None);
        assert_eq!(import_slot_of(3), None);
    }

    /// The rules `write_import_slots` keeps, checked without game files: one
    /// package entry per id, sorted by id; one hash entry per `(package, hash)`
    /// pair, not per hash; and a read of the result gives the slots back.
    #[test]
    fn import_slots_dedupe_by_package_and_by_package_hash_pair_and_read_back() {
        let hash = public_export_hash("Thing");
        let target = |package: &str| {
            ImportSlot::Package(ImportTarget { package: package.to_owned(), object_hash: hash })
        };
        let slots = vec![
            target("/Game/Tags/Zulu/Thing-weapon"),
            target("/Game/Tags/Alpha/Thing-weapon"),
            target("/Game/Tags/Zulu/Thing-weapon"),
            ImportSlot::Null,
        ];
        let mut header = FZenPackageHeader::default();
        write_import_slots(&mut header, &slots).unwrap();

        assert_eq!(header.imported_package_names.len(), 2, "one entry per package");
        let ids: Vec<FPackageId> =
            header.imported_package_names.iter().map(|name| FPackageId::from_name(name)).collect();
        assert!(ids.windows(2).all(|w| w[0] < w[1]), "sorted by package id");
        // Two packages exporting the same hash are two entries; the repeat of
        // one of them reuses its entry.
        assert_eq!(header.imported_public_export_hashes, [hash, hash]);
        assert_eq!(read_import_slots(&header).unwrap(), slots);
    }

    #[test]
    fn import_indices_are_negative_and_one_based() {
        assert_eq!(import_package_index(0), -1);
        assert_eq!(import_slot_of(-1), Some(0));
        assert_eq!(import_slot_of(-4), Some(3));
        assert_eq!(import_slot_of(0), None);
        assert_eq!(import_slot_of(3), None);
    }

    /// Rebuilding the import arrays moves what the export map's references mean, so
    /// it has to move the references too: a `PackageImport` payload is a
    /// `(package index, hash index)` pair into the very arrays being rewritten, and
    /// an export's class, super, template or outer is how a Blueprint class is named
    /// at all (the audit's WP12a-S2-01).
    #[test]
    fn rebuilding_the_imports_retargets_the_exports_that_name_them() {
        use crate::iostore::package::zen::{
            EExportFilterFlags, FExportMapEntry,
        };

        /// What an import index actually names, resolved through the header's own
        /// arrays -- order-independent, which is the point: the rebuild is allowed to
        /// sort the packages however the cook sorts them.
        fn named(
            header: &FZenPackageHeader,
            index: crate::iostore::package::ue_types::FPackageObjectIndex,
        ) -> Option<(String, u64)> {
            let reference = index.package_import()?;
            let package = header
                .imported_package_names
                .get(reference.imported_package_index as usize)?
                .clone();
            let hash = *header
                .imported_public_export_hashes
                .get(reference.imported_public_export_hash_index as usize)?;
            Some((package, hash))
        }

        let alpha = public_export_hash("/Game/Tags/Alpha/Thing-weapon");
        let zulu = public_export_hash("/Game/Tags/Zulu/Thing-weapon");
        let target = |package: &str, hash: u64| {
            ImportSlot::Package(ImportTarget {
                package: package.to_owned(),
                object_hash: hash,
            })
        };
        let mut header = FZenPackageHeader::default();
        write_import_slots(
            &mut header,
            &[target("/Game/Tags/Zulu", zulu), target("/Game/Tags/Alpha", alpha)],
        )
        .unwrap();

        let mut export = FExportMapEntry {
            cooked_serial_offset: 0,
            cooked_serial_size: 8,
            object_name: Default::default(),
            outer_index: FPackageObjectIndex::create_null(),
            class_index: FPackageObjectIndex::create_null(),
            super_index: FPackageObjectIndex::create_null(),
            template_index: FPackageObjectIndex::create_null(),
            public_export_hash: 0,
            object_flags: 0,
            filter_flags: EExportFilterFlags::None,
            padding: [0; 3],
        };
        // The export names Alpha's wrapper class, held as whatever slot index the
        // first rebuild produced.
        export.class_index = *header
            .import_map
            .iter()
            .find(|index| {
                named(&header, **index).as_ref() == Some(&("/Game/Tags/Alpha".to_owned(), alpha))
            })
            .unwrap();
        export.outer_index = export.class_index;
        header.export_map.push(export);
        let class = named(&header, header.export_map[0].class_index).unwrap();
        assert_eq!(class.0, "/Game/Tags/Alpha", "the fixture names Alpha");

        // Append a package that sorts before the two already there. Every later
        // package index moves by one; the hash array can move too.
        let bravo = public_export_hash("/Game/Tags/Bravo/Thing-weapon");
        write_import_slots(
            &mut header,
            &[
                target("/Game/Tags/Bravo", bravo),
                target("/Game/Tags/Zulu", zulu),
                target("/Game/Tags/Alpha", alpha),
            ],
        )
        .unwrap();
        assert_eq!(
            named(&header, header.export_map[0].class_index),
            Some(class.clone()),
            "the export still names {} as its class, and its outer with it",
            class.0
        );
        assert_eq!(
            named(&header, header.export_map[0].outer_index),
            Some(class.clone()),
            "outer is the same kind of reference and moved the same way"
        );

        // Retargeting the slot the export names away from it is refused: the file
        // would go out naming a pair it no longer imports, and the damage only shows
        // when somebody reopens it.
        let refused = write_import_slots(
            &mut header,
            &[
                target("/Game/Tags/Bravo", bravo),
                target("/Game/Tags/Zulu", zulu),
                ImportSlot::Null,
            ],
        );
        assert!(
            refused.is_err(),
            "dropping the import an export names as its class was accepted: {refused:?}"
        );
        assert_eq!(
            named(&header, header.export_map[0].class_index),
            Some(class),
            "and the refused rebuild left the header as it was"
        );
    }


    /// The hash is over the *object* name, and a package path is a different
    /// namespace that happens to hash the same way. Pinned to values read out
    /// of shipped tags so a change to the hash is caught here.
    #[test]
    fn the_public_export_hash_is_cityhash_of_the_lowercased_name() {
        assert_eq!(public_export_hash("jackal-model"), 0x9595babddd1ed22f);
        assert_eq!(public_export_hash("plasma_pistol-weapon"), 0x368e3d0b13dcbb23);
        // Case-insensitive, which is what makes the two spellings of
        // `sq_grunt_major_pp_2` one identity.
        assert_eq!(public_export_hash("JACKAL-MODEL"), public_export_hash("jackal-model"));
    }

    /// The CDO is the class path with `Default__` on the *object* name. Pinned
    /// on a group the game ships no tag of, which is the case that needs these
    /// derived rather than read off a donor.
    #[test]
    fn the_cdo_path_prefixes_the_object_name_not_the_module() {
        assert_eq!(
            tag_wrapper_class_path("cinematic_scene"),
            "/Script/BlamSynchronization.BlamCinematicSceneTagDataAsset"
        );
        assert_eq!(
            tag_wrapper_cdo_path("cinematic_scene"),
            "/Script/BlamSynchronization.Default__BlamCinematicSceneTagDataAsset"
        );
        assert_eq!(
            tag_wrapper_cdo_path("biped"),
            "/Script/BlamSynchronization.Default__BlamBipedTagDataAsset"
        );
    }

    /// Only the five `_Generated_` groups carry `PKG_CookGenerated`. Getting
    /// this backwards is invisible in the editor and only shows up in-game.
    #[test]
    fn only_the_generated_groups_get_the_cook_generated_flags() {
        for group in GENERATED_GROUPS {
            assert_eq!(tag_package_flags(group), (0x1, 0x8800_2200), "{group}");
        }
        for group in ["cinematic_scene", "biped", "collision_model", "sound", "model"] {
            assert_eq!(tag_package_flags(group), (0xb, 0x8000_2200), "{group}");
        }
        // A group in another letter case is the same group, as the class stem
        // already treats it.
        let mixed = GENERATED_GROUPS[0].to_ascii_uppercase();
        assert_eq!(tag_package_flags(&mixed), (0x1, 0x8800_2200), "{mixed}");
    }
}

#[cfg(test)]
mod corpus;

#[cfg(test)]
mod edit_corpus;

#[cfg(test)]
mod new_package_corpus;
