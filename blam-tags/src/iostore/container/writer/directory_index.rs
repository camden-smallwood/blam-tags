//! Serializing a container's directory index.

use crate::iostore::{Entry, IoStoreError, Result};
use crate::iostore::package::ser::{decode_fstring, encode_fstring};
use std::collections::{BTreeMap, BTreeSet};

struct DirectoryNode {
    name: Option<String>,
    children: BTreeMap<String, usize>,
    files: BTreeMap<String, u32>,
}

pub(super) fn serialize_directory_index(original: &[u8], entries: &[Entry]) -> Result<Vec<u8>> {
    if original.is_empty() {
        return Err(IoStoreError::Truncated("missing source directory index"));
    }
    let mut cursor = 0usize;
    let mount = decode_fstring(original, &mut cursor).map_err(IoStoreError::Truncated)?;
    let mount_encoded = original
        .get(..cursor)
        .ok_or(IoStoreError::Truncated("directory index mount point"))?
        .to_vec();
    let mount_prefix = crate::iostore::clean_mount(&mount);
    let mut nodes = vec![DirectoryNode {
        name: None,
        children: BTreeMap::new(),
        files: BTreeMap::new(),
    }];

    for entry in entries {
        let relative = if mount_prefix.is_empty() {
            entry.path.as_str()
        } else {
            entry
                .path
                .strip_prefix(&mount_prefix)
                .and_then(|rest| rest.strip_prefix('/'))
                .ok_or(IoStoreError::Package(
                    "destination path does not match directory mount point",
                ))?
        };
        let parts: Vec<&str> = relative.split('/').collect();
        if parts.is_empty() || parts.iter().any(|part| part.is_empty()) {
            return Err(IoStoreError::Package(
                "directory index contains an empty path",
            ));
        }
        let mut node_index = 0usize;
        for (part_index, part) in parts.iter().enumerate() {
            let last = part_index + 1 == parts.len();
            let pushed_index = nodes.len();
            // node_index is the root or a node pushed below.
            let node = nodes.get_mut(node_index).ok_or(IoStoreError::Package("directory index node missing"))?;
            if last {
                if node.children.contains_key(*part) {
                    return Err(IoStoreError::Package(
                        "directory index has a file/directory name collision",
                    ));
                }
                if node
                    .files
                    .insert((*part).to_string(), entry.chunk_index)
                    .is_some()
                {
                    return Err(IoStoreError::Package(
                        "directory index contains a duplicate path",
                    ));
                }
            } else {
                if node.files.contains_key(*part) {
                    return Err(IoStoreError::Package(
                        "directory index has a file/directory name collision",
                    ));
                }
                let next = if let Some(next) = node.children.get(*part) {
                    *next
                } else {
                    let next = pushed_index;
                    node.children.insert((*part).to_string(), next);
                    nodes.push(DirectoryNode {
                        name: Some((*part).to_string()),
                        children: BTreeMap::new(),
                        files: BTreeMap::new(),
                    });
                    next
                };
                node_index = next;
            }
        }
    }

    let mut string_set = BTreeSet::new();
    for node in &nodes {
        if let Some(name) = &node.name {
            string_set.insert(name.clone());
        }
        string_set.extend(node.files.keys().cloned());
    }
    let strings: Vec<String> = string_set.into_iter().collect();
    let string_indices: BTreeMap<String, u32> = strings
        .iter()
        .enumerate()
        .map(|(index, value)| (value.clone(), index as u32))
        .collect();

    const INVALID: u32 = u32::MAX;
    let mut directories = vec![[INVALID; 4]; nodes.len()];
    for (directory, node) in directories.iter_mut().zip(&nodes) {
        if let Some(name) = &node.name {
            directory[0] = *string_indices
                .get(name)
                .ok_or(IoStoreError::Truncated("directory name string missing"))?;
        }
        if let Some(&first) = node.children.values().next() {
            directory[1] = first as u32;
        }
    }
    // Each child's next sibling; every child index is a node pushed above.
    for node in &nodes {
        let children: Vec<usize> = node.children.values().copied().collect();
        for pair in children.windows(2) {
            if let [child, sibling] = *pair
                && let Some(directory) = directories.get_mut(child)
            {
                directory[2] = sibling as u32;
            }
        }
    }

    let mut files: Vec<[u32; 3]> = Vec::with_capacity(entries.len());
    for (directory, node) in directories.iter_mut().zip(&nodes) {
        let mut first_file = INVALID;
        let mut previous_file = None;
        for (name, chunk_index) in &node.files {
            let current = u32::try_from(files.len())
                .map_err(|e| IoStoreError::package_because("directory file count exceeds TOC format", e))?;
            let name_index = *string_indices
                .get(name)
                .ok_or(IoStoreError::Truncated("file name string missing"))?;
            // The previous file of this directory is the last one pushed.
            if previous_file.is_some() {
                if let Some(previous) = files.last_mut() {
                    previous[1] = current;
                }
            } else {
                first_file = current;
            }
            files.push([name_index, INVALID, *chunk_index]);
            previous_file = Some(current);
        }
        directory[3] = first_file;
    }

    let directory_count = u32::try_from(directories.len())
        .map_err(|e| IoStoreError::package_because("directory count exceeds TOC format", e))?;
    let file_count = u32::try_from(files.len())
        .map_err(|e| IoStoreError::package_because("directory file count exceeds TOC format", e))?;
    let string_count = u32::try_from(strings.len())
        .map_err(|e| IoStoreError::package_because("directory string count exceeds TOC format", e))?;
    let mut out = Vec::new();
    out.extend_from_slice(&mount_encoded);
    out.extend_from_slice(&directory_count.to_le_bytes());
    for directory in directories {
        for field in directory {
            out.extend_from_slice(&field.to_le_bytes());
        }
    }
    out.extend_from_slice(&file_count.to_le_bytes());
    for file in files {
        for field in file {
            out.extend_from_slice(&field.to_le_bytes());
        }
    }
    out.extend_from_slice(&string_count.to_le_bytes());
    for string in strings {
        out.extend_from_slice(&encode_fstring(&string).map_err(IoStoreError::Package)?);
    }
    Ok(out)
}
