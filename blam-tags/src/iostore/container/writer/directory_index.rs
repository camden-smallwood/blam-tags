//! Serializing a container's directory index.

use crate::iostore::{Entry, IoStoreError, Result};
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
    let mount = read_directory_fstring(original, &mut cursor)?;
    let mount_encoded = original[..cursor].to_vec();
    let mount_prefix = clean_mount_for_writer(&mount);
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
            if last {
                if nodes[node_index].children.contains_key(*part) {
                    return Err(IoStoreError::Package(
                        "directory index has a file/directory name collision",
                    ));
                }
                if nodes[node_index]
                    .files
                    .insert((*part).to_string(), entry.chunk_index)
                    .is_some()
                {
                    return Err(IoStoreError::Package(
                        "directory index contains a duplicate path",
                    ));
                }
            } else {
                if nodes[node_index].files.contains_key(*part) {
                    return Err(IoStoreError::Package(
                        "directory index has a file/directory name collision",
                    ));
                }
                let next = if let Some(next) = nodes[node_index].children.get(*part) {
                    *next
                } else {
                    let next = nodes.len();
                    nodes.push(DirectoryNode {
                        name: Some((*part).to_string()),
                        children: BTreeMap::new(),
                        files: BTreeMap::new(),
                    });
                    nodes[node_index].children.insert((*part).to_string(), next);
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
    for (index, node) in nodes.iter().enumerate() {
        if let Some(name) = &node.name {
            directories[index][0] = *string_indices
                .get(name)
                .ok_or(IoStoreError::Truncated("directory name string missing"))?;
        }
        let children: Vec<usize> = node.children.values().copied().collect();
        if let Some(first) = children.first() {
            directories[index][1] = *first as u32;
            for pair in children.windows(2) {
                directories[pair[0]][2] = pair[1] as u32;
            }
        }
    }

    let mut files: Vec<[u32; 3]> = Vec::with_capacity(entries.len());
    for (directory_index, node) in nodes.iter().enumerate() {
        let mut first_file = INVALID;
        let mut previous_file = None;
        for (name, chunk_index) in &node.files {
            let current = u32::try_from(files.len())
                .map_err(|e| IoStoreError::package_because("directory file count exceeds TOC format", e))?;
            let name_index = *string_indices
                .get(name)
                .ok_or(IoStoreError::Truncated("file name string missing"))?;
            files.push([name_index, INVALID, *chunk_index]);
            if let Some(previous) = previous_file {
                files[previous as usize][1] = current;
            } else {
                first_file = current;
            }
            previous_file = Some(current);
        }
        directories[directory_index][3] = first_file;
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
        out.extend_from_slice(&encode_directory_fstring(&string)?);
    }
    Ok(out)
}

fn read_directory_fstring(bytes: &[u8], cursor: &mut usize) -> Result<String> {
    let length_bytes = bytes
        .get(*cursor..*cursor + 4)
        .ok_or(IoStoreError::Truncated("directory FString length"))?;
    let length = i32::from_le_bytes(length_bytes.try_into().unwrap());
    *cursor += 4;
    if length == 0 {
        return Ok(String::new());
    }
    if length > 0 {
        let count = length as usize;
        let raw = bytes
            .get(*cursor..*cursor + count)
            .ok_or(IoStoreError::Truncated("directory FString bytes"))?;
        *cursor += count;
        return Ok(String::from_utf8_lossy(
            raw.split(|byte| *byte == 0).next().unwrap_or_default(),
        )
        .into_owned());
    }
    let count = length
        .checked_neg()
        .ok_or(IoStoreError::Truncated("directory FString length overflow"))?
        as usize;
    let byte_count = count
        .checked_mul(2)
        .ok_or(IoStoreError::Truncated("directory FString size overflow"))?;
    let raw = bytes
        .get(*cursor..*cursor + byte_count)
        .ok_or(IoStoreError::Truncated("directory UTF-16 FString bytes"))?;
    *cursor += byte_count;
    let units: Vec<u16> = raw
        .as_chunks::<2>().0.iter()
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect();
    Ok(String::from_utf16_lossy(&units)
        .trim_end_matches('\0')
        .to_string())
}

pub(super) fn encode_directory_fstring(value: &str) -> Result<Vec<u8>> {
    if value.is_ascii() {
        let bytes = value.as_bytes();
        let length = i32::try_from(bytes.len() + 1)
            .map_err(|e| IoStoreError::package_because("directory string is too long", e))?;
        let mut out = Vec::with_capacity(4 + bytes.len() + 1);
        out.extend_from_slice(&length.to_le_bytes());
        out.extend_from_slice(bytes);
        out.push(0);
        return Ok(out);
    }
    let units: Vec<u16> = value.encode_utf16().chain(std::iter::once(0)).collect();
    let length = i32::try_from(units.len())
        .map_err(|e| IoStoreError::package_because("directory string is too long", e))?;
    let mut out = Vec::with_capacity(4 + units.len() * 2);
    out.extend_from_slice(&(-length).to_le_bytes());
    for unit in units {
        out.extend_from_slice(&unit.to_le_bytes());
    }
    Ok(out)
}

fn clean_mount_for_writer(mount: &str) -> String {
    let mut value = mount;
    loop {
        if let Some(rest) = value.strip_prefix("../") {
            value = rest;
        } else if let Some(rest) = value.strip_prefix('/') {
            value = rest;
        } else {
            break;
        }
    }
    value.trim_end_matches('/').to_string()
}
