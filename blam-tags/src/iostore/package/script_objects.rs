//! The global container's **script object** table — the authoritative map from
//! an `FPackageObjectIndex` script-import hash back to the engine object it
//! names (`/Script/Engine.StaticMeshComponent`, …).
//!
//! Cooked packages refer to engine classes only by a 64-bit hash of the
//! object's path, so nothing in a package says what class an export *is*.
//! Reversing that hash by guessing candidate paths (e.g. from a UHT header
//! dump) only ever resolves the classes someone thought to try. The shipped
//! `global.utoc` carries the real table: every script object the game can load,
//! with its name, its outer, and its own global index.
//!
//! Layout of the `ScriptObjects` chunk (`EIoChunkType` 5, an otherwise all-zero
//! chunk id): a global `FNameMap` name batch, then a `TArray` of
//! `FScriptObjectEntry` — `FMappedName object_name`, and the `global_index`,
//! `outer_index` and `cdo_class_index` as `FPackageObjectIndex`es.

use crate::io::limits::Depth;
use std::collections::HashMap;
use std::io::Cursor;
use std::path::Path;

use anyhow::{bail, Context, Result};

use super::name_map::{EMappedNameType, FMappedName, FNameMap};
use super::ser::{read_array, Readable, ReadExt};
use super::ue_types::FPackageObjectIndex;
use crate::iostore::IoStoreArchive;

/// `EIoChunkType::ScriptObjects`.
const CHUNK_TYPE_SCRIPT_OBJECTS: u8 = crate::iostore::EIoChunkType::ScriptObjects as u8;

#[derive(Debug, Clone, Copy)]
pub struct ScriptObjectEntry {
    pub object_name: FMappedName,
    pub global_index: FPackageObjectIndex,
    pub outer_index: FPackageObjectIndex,
    pub cdo_class_index: FPackageObjectIndex,
}

/// The decoded table, with paths resolved for lookup by script-import hash.
#[derive(Debug, Clone, Default)]
pub struct ScriptObjects {
    entries: Vec<ScriptObjectEntry>,
    /// Script-import hash → fully qualified object path.
    by_hash: HashMap<u64, String>,
}

impl ScriptObjects {
    /// Read and resolve the table from a container that carries it (normally
    /// `global.utoc`).
    pub fn load(utoc: impl AsRef<Path>) -> Result<Self> {
        let archive = IoStoreArchive::open(utoc.as_ref())
            .with_context(|| format!("opening {}", utoc.as_ref().display()))?;
        // The script-object chunk's id is zero except for its type byte.
        let mut id = [0u8; 12];
        id[11] = CHUNK_TYPE_SCRIPT_OBJECTS;
        let index = archive
            .find_chunk(&crate::iostore::FIoChunkId(id))
            .context("container has no ScriptObjects chunk")?;
        Self::parse(&archive.read_chunk(index)?)
    }

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut cur = Cursor::new(bytes);
        let names = FNameMap::deserialize(&mut cur, EMappedNameType::Global)
            .context("global name map")?;
        let count: i32 = cur.de()?;
        if !(0..=10_000_000).contains(&count) {
            bail!("implausible script object count {count}");
        }
        // `read_array` grows as entries actually arrive rather than reserving
        // the declared count up front.
        let entries = read_array(count as usize, &mut cur, |cur| {
            Ok(ScriptObjectEntry {
                object_name: FMappedName::de(cur)?,
                global_index: FPackageObjectIndex::de(cur)?,
                outer_index: FPackageObjectIndex::de(cur)?,
                cdo_class_index: FPackageObjectIndex::de(cur)?,
            })
        })?;

        // Index by global index so outers can be walked, then build each
        // object's full path.
        let by_index: HashMap<u64, usize> = entries
            .iter()
            .enumerate()
            .map(|(i, e)| (e.global_index.raw_index(), i))
            .collect();
        let mut by_hash = HashMap::with_capacity(entries.len());
        for entry in &entries {
            if let Some(path) = resolve_path(entry, &entries, &by_index, &names, OUTER_CHAIN_TOP) {
                by_hash.insert(entry.global_index.raw_index(), path);
            }
        }
        Ok(Self { entries, by_hash })
    }

    /// The object path for a script-import hash, e.g.
    /// `/Script/Engine.StaticMeshComponent`.
    pub fn resolve(&self, hash: u64) -> Option<&str> {
        self.by_hash.get(&hash).map(String::as_str)
    }

    /// The resolved paths by script-object hash, consuming the table.
    pub(crate) fn into_paths(self) -> HashMap<u64, String> {
        self.by_hash
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[ScriptObjectEntry] {
        &self.entries
    }

    /// How many resolved paths hash back to the index they were read from.
    ///
    /// The hash is computed from the path itself, so recomputing it is a
    /// self-check on the names and outer chains. It cannot check separators:
    /// the hash folds `:` and `.` to the same character first.
    pub fn verified_count(&self) -> usize {
        self.by_hash
            .iter()
            .filter(|(hash, path)| {
                FPackageObjectIndex::create_script_import(path).raw_index() == **hash
            })
            .count()
    }
}

/// How far [`resolve_path`] follows an outer chain: real ones are a few
/// levels long, and a chain past this is a cycle or corrupt.
const OUTER_CHAIN_TOP: Depth = Depth::new(16);

/// Build `outer.name` / `outer:name` by walking the outer chain to its package.
fn resolve_path(
    entry: &ScriptObjectEntry,
    entries: &[ScriptObjectEntry],
    by_index: &HashMap<u64, usize>,
    names: &FNameMap,
    depth: Depth,
) -> Option<String> {
    let name = names.get(entry.object_name).into_owned();
    let Some(outer) = by_index.get(&entry.outer_index.raw_index()) else {
        // No outer: this is a root, i.e. the `/Script/Module` package itself.
        return Some(name);
    };
    let outer_entry = entries.get(*outer)?;
    let parent = resolve_path(outer_entry, entries, by_index, names, depth.enter("script object outer").ok()?)?;
    // `UObjectBaseUtility::GetPathName`: `:` only when the outer is not a
    // package but the outer's outer is, so a package's children and anything
    // two or more levels below them take `.`, and only the level between
    // takes `:` (`/Script/M.Default__X:Comp.Sub`).
    let is_package = |entry: &ScriptObjectEntry| !by_index.contains_key(&entry.outer_index.raw_index());
    let separator = if is_package(outer_entry) {
        '.'
    } else if by_index
        .get(&outer_entry.outer_index.raw_index())
        .and_then(|&grand| entries.get(grand))
        .is_some_and(is_package)
    {
        ':'
    } else {
        '.'
    };
    Some(format!("{parent}{separator}{name}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iostore::package::name_map::EMappedNameType;

    #[test]
    fn only_the_level_below_a_packages_children_takes_a_colon() {
        let names = FNameMap::create_from_names(
            EMappedNameType::Global,
            ["/Script/M", "Default__X", "Comp", "Sub"].map(String::from).to_vec(),
        );
        let index = |i: u64| FPackageObjectIndex::create_from_raw(i + 1);
        let entry = |name: u32, outer: Option<u64>, global: u64| ScriptObjectEntry {
            object_name: FMappedName::create(name, EMappedNameType::Global, 0),
            global_index: index(global),
            outer_index: outer.map_or_else(FPackageObjectIndex::create_null, index),
            cdo_class_index: FPackageObjectIndex::create_null(),
        };
        let entries = vec![entry(0, None, 0), entry(1, Some(0), 1), entry(2, Some(1), 2), entry(3, Some(2), 3)];
        let by_index: HashMap<u64, usize> =
            entries.iter().enumerate().map(|(i, e)| (e.global_index.raw_index(), i)).collect();
        let path = resolve_path(&entries[3], &entries, &by_index, &names, OUTER_CHAIN_TOP);
        assert_eq!(path.as_deref(), Some("/Script/M.Default__X:Comp.Sub"));
    }
}
