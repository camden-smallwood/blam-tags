//! Extracted Halo 5 (`ucsh`) tags using the shared JSON layout and data tree.
//! Native metadata is retained by TagContainer, like classic tag headers.
//! Module/cache readers and presentation do not belong to this adapter.
use crate::tag_files::tag_data::{
    MAX_BLOCK_NESTING, TagBlockData, TagStructData, TagSubChunkContent, TagSubChunkEntry,
};
use crate::tag_files::single_tag_file::{TagContainer, file_bytes};
use crate::io::slice::{bytes_at, i32_at, range, table_end, u16_at, u32_at, u64_at};
use crate::tag_files::single_tag_file_layout::SingleTagFileLayoutIdentifier;
use crate::tag_files::tag_group_stream_runtime::TagStream;
use crate::tag_files::tag_payload::{TagBytes, TagFileInput, TagPayload};
use crate::{Endian, TagFieldData, TagFieldType, TagFile, TagFileHeader, TagLayout, TagStruct};
use anyhow::{Context, Result, bail, ensure};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

/// The `ucsh` versions read as Halo 5, by [`NativeTag::parse`] and
/// [`looks_like_halo5`] alike.
const SUPPORTED_VERSIONS: [u32; 2] = [23, 27];

/// Extracted Halo 5 tags are little-endian throughout.
const LE: Endian = Endian::Le;

/// The path a reference reads as when its tag id is not in the file's
/// reference table, so no path can be named for it: `<unresolved tag 0x…>`
/// with the id. An id of 0 reads this way too; only `u32::MAX` is none.
pub fn unresolved_reference_path(id: u32) -> String {
    format!("<unresolved tag 0x{id:08X}>")
}

/// The tag id of a reference that reads as an [`unresolved_reference_path`],
/// or `None` for a reference that names a path.
pub fn unresolved_reference_id(path: &str) -> Option<u32> {
    let hex = path.strip_prefix("<unresolved tag 0x")?.strip_suffix('>')?;
    if hex.len() != 8 {
        return None;
    }
    u32::from_str_radix(hex, 16).ok()
}

/// One read of a native tag against its layout: the layout, and which native blocks a
/// layout block has taken so far (each may be taken once).
struct Walk<'l> {
    layout: &'l TagLayout,
    claimed: Vec<bool>,
}

/// Where a struct's bytes start in the native file: which data block, and how
/// far into it. With a field's offset it is the key the relocation tables use,
/// so the reader and the save find a field's native side the same way and
/// nothing has to be remembered between them.
#[derive(Clone, Copy)]
struct NativePlace {
    block: usize,
    base: usize,
}

#[derive(Clone, Debug)]
struct DataBlock {
    size: usize,
    section: usize,
    offset: usize,
    address: usize,
}
#[derive(Clone, Debug)]
struct Structure {
    guid: [u8; 16],
    kind: u16,
    target: i32,
    host: i32,
    offset: usize,
}
#[derive(Clone, Debug)]
struct TagReference {
    group: u32,
    path: String,
    global_id: u32,
    asset_id: u64,
}
/// Original native bytes and relocation tables, retained for lossless saving.
///
/// Never changed once the tag is decoded; a [`TagFile`] holds it shared.
#[derive(Clone, Debug)]
pub struct NativeTag {
    /// The whole file. The tag's big payloads point into it.
    bytes: TagBytes,
    version: u32,
    blocks: Vec<DataBlock>,
    structures: Vec<Structure>,
    root_block: usize,
    strings: HashMap<u32, String>,
    references: HashMap<usize, TagReference>,
    data_targets: HashMap<usize, usize>,
    /// Where each tag block's elements live, keyed by the native data block
    /// holding the block field and the field's offset in it. Built once so a
    /// block field finds its target without scanning every structure.
    block_targets: HashMap<(i32, usize), usize>,
}
impl NativeTag {
    /// The whole native file, which the tag's big payloads share.
    pub(crate) fn file(&self) -> &TagBytes {
        &self.bytes
    }
    /// The heap memory the tables hold, counted as [`crate::TagHeapSize`]
    /// describes: allocated capacities, hash maps by their capacity in
    /// entries. Without the bytes of [`Self::file`], as they are shared.
    pub(crate) fn heap_size(&self) -> usize {
        use std::mem::size_of;
        fn map_bytes<K, V>(map: &HashMap<K, V>) -> usize {
            map.capacity() * (size_of::<K>() + size_of::<V>())
        }
        self.blocks.capacity() * size_of::<DataBlock>()
            + self.structures.capacity() * size_of::<Structure>()
            + map_bytes(&self.strings)
            + self.strings.values().map(String::capacity).sum::<usize>()
            + map_bytes(&self.references)
            + self.references.values().map(|reference| reference.path.capacity()).sum::<usize>()
            + map_bytes(&self.data_targets)
            + map_bytes(&self.block_targets)
    }
    fn parse(bytes: TagBytes, root_size: usize) -> Result<Self> {
        ensure!(
            bytes.get(..4) == Some(b"ucsh"),
            "not an extracted Halo 5 ucsh tag"
        );
        ensure!(bytes.len() >= 80, "truncated Halo 5 tag header");
        let version = u32_at(&bytes, 4, LE)?;
        ensure!(
            SUPPORTED_VERSIONS.contains(&version),
            "unsupported Halo 5 tag version {version}"
        );
        let header_size = count(&bytes, 60)?;
        range(0, header_size, bytes.len())?;
        let data_size = count(&bytes, 64)?;
        let resource_size = count(&bytes, 68)?;
        range(
            header_size,
            data_size
                .checked_add(resource_size)
                .context("tag size overflow")?,
            bytes.len(),
        )?;
        let deps = count(&bytes, 28)?;
        let db_count = count(&bytes, 32)?;
        let st_count = count(&bytes, 36)?;
        let mut cursor = table_end(80, deps, 24, header_size)?;
        let db_end = table_end(cursor, db_count, 16, header_size)?;
        let mut blocks = Vec::with_capacity(db_count);
        for offset in (cursor..db_end).step_by(16) {
            let section = usize::from(u16_at(&bytes, offset + 6, LE)?);
            ensure!(section <= 2, "unsupported tag data section {section}");
            blocks.push(DataBlock {
                size: count(&bytes, offset)?,
                section,
                offset: usize::try_from(u64_at(&bytes, offset + 8, LE)?)?,
                address: 0,
            });
        }
        // The resource section starts where the header's data-section size
        // says the data section ends, not where its blocks' sizes add up to:
        // padding between or after the data blocks would otherwise move every
        // resource block's address short of its bytes.
        let data_start = header_size;
        let resource_start = header_size
            .checked_add(data_size)
            .context("section address overflow")?;
        for block in &mut blocks {
            let (base, section_size) = match block.section {
                0 => (0, bytes.len()),
                1 => (data_start, data_size),
                _ => (resource_start, resource_size),
            };
            block.address = base
                .checked_add(block.offset)
                .context("block address overflow")?;
            range(block.address, block.size, bytes.len())?;
            // A block must also lie within its own section.
            ensure!(
                block.offset.checked_add(block.size).is_some_and(|end| end <= section_size),
                "a section {} data block ends past its section",
                block.section
            );
        }
        cursor = db_end;
        let st_end = table_end(cursor, st_count, 32, header_size)?;
        let mut structures = Vec::with_capacity(st_count);
        for offset in (cursor..st_end).step_by(32) {
            let target = i32_at(&bytes, offset + 20, LE)?;
            let host = i32_at(&bytes, offset + 24, LE)?;
            ensure!(
                target >= -1 && (target == -1 || (target as usize) < blocks.len()),
                "invalid structure target {target}"
            );
            ensure!(
                host >= -1 && (host == -1 || (host as usize) < blocks.len()),
                "invalid structure host {host}"
            );
            structures.push(Structure {
                guid: bytes_at::<16>(&bytes, offset)?,
                kind: u16_at(&bytes, offset + 16, LE)?,
                target,
                host,
                offset: count(&bytes, offset + 28)?,
            });
        }
        let reference_start = table_end(st_end, count(&bytes, 40)?, 20, header_size)?;
        let mut data_targets = HashMap::new();
        for at in (st_end..reference_start).step_by(20) {
            let target = i32_at(&bytes, at + 8, LE)?;
            if target == -1 {
                continue;
            }
            ensure!(
                target >= 0 && (target as usize) < blocks.len(),
                "invalid data target"
            );
            let host = blocks
                .get(count(&bytes, at + 12)?)
                .context("invalid data host")?;
            let offset = count(&bytes, at + 16)?;
            range(offset, 0, host.size)?;
            let address = host
                .address
                .checked_add(offset)
                .context("data field address overflow")?;
            data_targets.insert(address, target as usize);
        }
        let reference_end = table_end(reference_start, count(&bytes, 44)?, 16, header_size)?;
        cursor = reference_end;
        cursor = table_end(cursor, count(&bytes, 48)?, 8, header_size)?;
        let str_end = table_end(cursor, count(&bytes, 52)?, 1, header_size)?;
        let mut strings = HashMap::new();
        strings.insert(0, String::new());
        let string_data = &bytes[cursor..str_end];
        let string_at = |offset: i32| -> Option<String> {
            let offset = usize::try_from(offset).ok()?;
            let tail = string_data.get(offset..)?;
            let end = tail.iter().position(|b| *b == 0)?;
            std::str::from_utf8(&tail[..end]).ok().map(str::to_owned)
        };
        let mut references = HashMap::new();
        for at in (reference_start..reference_end).step_by(16) {
            let dependency = i32_at(&bytes, at + 12, LE)?;
            if dependency == -1 {
                continue;
            }
            ensure!(
                dependency >= 0 && (dependency as usize) < deps,
                "invalid reference dependency"
            );
            let host = count(&bytes, at)?;
            let host = blocks.get(host).context("invalid reference host")?;
            let offset = count(&bytes, at + 4)?;
            range(offset, 32, host.size)?;
            let address = host
                .address
                .checked_add(offset)
                .context("reference address overflow")?;
            let dependency = 80 + dependency as usize * 24;
            let dependency_name = i32_at(&bytes, dependency + 4, LE)?;
            let path = string_at(i32_at(&bytes, at + 8, LE)?)
                .filter(|path| !path.is_empty())
                .or_else(|| string_at(dependency_name));
            if let Some(path) = path.filter(|path| !path.is_empty()) {
                references.insert(
                    address,
                    TagReference {
                        group: u32_at(&bytes, dependency, LE)?,
                        path,
                        global_id: u32_at(&bytes, dependency + 16, LE)?,
                        asset_id: u64_at(&bytes, dependency + 8, LE)?,
                    },
                );
            }
        }
        for text in bytes[cursor..str_end]
            .split(|&b| b == 0)
            .filter(|s| !s.is_empty())
        {
            if let Ok(text) = std::str::from_utf8(text) {
                strings
                    .entry(murmur3(text.as_bytes()))
                    .or_insert_with(|| text.to_owned());
            }
        }
        let mains: Vec<_> = structures
            .iter()
            .filter(|s| s.kind == 0 && s.target >= 0)
            .collect();
        ensure!(
            mains.len() == 1,
            "expected one main tag structure, found {}",
            mains.len()
        );
        let root_block = mains[0].target as usize;
        ensure!(
            blocks[root_block].section == 1,
            "main tag structure is outside tag data"
        );
        ensure!(
            blocks[root_block].size == root_size,
            "layout size mismatch: JSON describes {} bytes, tag root has {}; editing refused",
            root_size,
            blocks[root_block].size
        );
        let mut block_targets = HashMap::new();
        for s in structures.iter().filter(|s| s.kind == 1) {
            if let Ok(target) = usize::try_from(s.target) {
                // The first entry wins, as the linear scan this replaces did.
                block_targets.entry((s.host, s.offset)).or_insert(target);
            }
        }
        Ok(Self {
            bytes,
            version,
            blocks,
            structures,
            root_block,
            strings,
            references,
            data_targets,
            block_targets,
        })
    }

    /// Where in the file the field at `offset` in the struct at `place` is.
    fn address(&self, place: NativePlace, offset: usize) -> usize {
        self.blocks[place.block].address + place.base + offset
    }

    /// The native block that holds the elements of the block field there.
    fn block_target(&self, place: NativePlace, offset: usize) -> Option<usize> {
        self.block_targets.get(&(place.block as i32, place.base + offset)).copied()
    }

    /// The string id at `address`: its text, or its value where the file has
    /// no text for it.
    fn string_text(&self, address: usize) -> Result<Cow<'_, str>> {
        let id = u32_at(&self.bytes, address, LE)?;
        Ok(match self.strings.get(&id) {
            Some(text) => Cow::Borrowed(text.as_str()),
            None => Cow::Owned(format!("0x{id:08X}")),
        })
    }

    /// The tag reference at `address`: group and path, `None` for none.
    fn reference(&self, address: usize) -> Result<Option<(u32, Cow<'_, str>)>> {
        let id = u32_at(&self.bytes, address + 12, LE)?;
        if id == u32::MAX {
            return Ok(None);
        }
        let group = u32_at(&self.bytes, address + 24, LE)?;
        let asset = u64_at(&self.bytes, address + 16, LE)?;
        let Some(r) = self.references.get(&address) else {
            return Ok(Some((group, Cow::Owned(unresolved_reference_path(id)))));
        };
        ensure!(
            r.global_id == id && r.asset_id == asset && r.group == group,
            "reference metadata mismatch"
        );
        Ok(Some((group, Cow::Borrowed(r.path.as_str()))))
    }

    /// The `count` elements, at least one, of the native block `target`.
    fn block(
        &self,
        walk: &mut Walk<'_>,
        index: u32,
        target: Option<usize>,
        count: usize,
        depth: u32,
    ) -> Result<TagBlockData> {
        let layout = walk.layout;
        ensure!(
            depth <= MAX_BLOCK_NESTING,
            "blocks nest more than {MAX_BLOCK_NESTING} deep"
        );
        let si = layout.block_layouts[index as usize].struct_index;
        let size = layout.struct_layouts[si as usize].size;
        let target = target.context("nonempty block has no relocation target")?;
        let b = &self.blocks[target];
        ensure!(
            b.section == 1 && count.checked_mul(size) == Some(b.size),
            "block JSON layout does not match native data"
        );
        // A zero-size element costs nothing on disk, so its data block does
        // not bound the count. Hold each element to at least one byte of
        // what is left of the input, as the MCC reader does, so a corrupt
        // count cannot build billions of elements.
        ensure!(
            size > 0 || count <= self.bytes.len().saturating_sub(b.address),
            "block of {count} zero-size elements is larger than the tag"
        );
        // Each data block holds one block's elements, as each block's
        // bytes are its own in an MCC tag; a second claim is a cycle or
        // a shared target that would decode the same elements again.
        ensure!(
            !std::mem::replace(&mut walk.claimed[target], true),
            "native data block {target} is read by more than one tag block"
        );
        let mut raw = TagPayload::of_file(&self.bytes, range(b.address, b.size, self.bytes.len())?);
        let mut elements = Vec::new();
        for i in 0..count {
            let place = NativePlace { block: target, base: i * size };
            elements.push(self.structure(walk, si, place, &mut raw, depth)?);
        }
        Ok(TagBlockData {
            block_index: index,
            flags: 0,
            raw_data: raw,
            endian: Endian::Le,
            elements: elements.into(),
            classic: None,
        })
    }
    /// The struct at `place`. `raw` is all of that native block's bytes, as the
    /// tag will hold them; it changes only where a reference's group goes.
    fn structure(
        &self,
        walk: &mut Walk<'_>,
        si: u32,
        place: NativePlace,
        raw: &mut TagPayload,
        depth: u32,
    ) -> Result<TagStructData> {
        let layout = walk.layout;
        let first = layout.struct_layouts[si as usize].first_field_index as usize;
        let mut sub_chunks = Vec::new();
        for (ordinal, f) in layout.fields[first..]
            .iter()
            .take_while(|f| f.field_type != TagFieldType::Terminator)
            .enumerate()
        {
            let off = f.offset as usize;
            let address = self.address(place, off);
            let content = match f.field_type {
                TagFieldType::Struct => {
                    let len = layout.struct_layouts[f.definition as usize].size;
                    let base = range(place.base + off, len, raw.len())?.start;
                    Some(TagSubChunkContent::Struct(self.structure(
                        walk,
                        f.definition,
                        NativePlace { base, ..place },
                        raw,
                        depth,
                    )?))
                }
                TagFieldType::Array => {
                    let array = &layout.array_layouts[f.definition as usize];
                    let size = layout.struct_layouts[array.struct_index as usize].size;
                    let mut elements = Vec::new();
                    for i in 0..array.count as usize {
                        let base = range(place.base + off + i * size, size, raw.len())?.start;
                        elements.push(self.structure(
                            walk,
                            array.struct_index,
                            NativePlace { base, ..place },
                            raw,
                            depth,
                        )?);
                    }
                    Some(TagSubChunkContent::Array(elements.into()))
                }
                TagFieldType::Block => {
                    let n = count(&self.bytes, address + 16)?;
                    Some(if n == 0 {
                        TagSubChunkContent::EmptyBlock { block_index: f.definition, flags: 0 }
                    } else {
                        let target = self.block_target(place, off);
                        TagSubChunkContent::Block(Arc::new(self.block(walk, f.definition, target, n, depth + 1)?))
                    })
                }
                TagFieldType::Data => {
                    let len = count(&self.bytes, address + 24)?;
                    let start = if len == 0 {
                        0
                    } else {
                        let target = *self
                            .data_targets
                            .get(&address)
                            .context("missing data relocation")?;
                        // The save writes each data field back over its native
                        // block, so two fields (or a field and a tag block)
                        // sharing one would have the later write undo an edit
                        // to the earlier one. Claim it, as a tag block does.
                        ensure!(
                            !std::mem::replace(&mut walk.claimed[target], true),
                            "native data block {target} is read by more than one field"
                        );
                        let b = &self.blocks[target];
                        range(0, len, b.size)?;
                        b.address
                    };
                    Some(TagSubChunkContent::Data(TagPayload::of_file(
                        &self.bytes,
                        range(start, len, self.bytes.len())?,
                    )))
                }
                TagFieldType::TagReference => {
                    let mut data = Vec::new();
                    if let Some((group, name)) = self.reference(address)? {
                        data.extend(group.to_le_bytes());
                        data.extend(name.as_bytes());
                        data.push(0);
                        let at = range(place.base + off, 4, raw.len())?;
                        raw.to_mut()[at].copy_from_slice(&group.to_le_bytes());
                    }
                    Some(TagSubChunkContent::TagReference(data))
                }
                TagFieldType::StringId => {
                    Some(TagSubChunkContent::StringId(self.string_text(address)?.into_owned().into_bytes()))
                }
                TagFieldType::OldStringId => {
                    Some(TagSubChunkContent::OldStringId(self.string_text(address)?.into_owned().into_bytes()))
                }
                // Decoded with no sub-chunk: the payload is not walked. The
                // save compares the native handle to tell an edit apart.
                TagFieldType::PageableResource => {
                    range(place.base + off, layout.field_types[f.type_index as usize].size as usize, raw.len())?;
                    None
                }
                _ => None,
            };
            if let Some(content) = content {
                sub_chunks.push(TagSubChunkEntry {
                    field_index: Some((first + ordinal) as u32),
                    content,
                });
            }
        }
        Ok(TagStructData {
            struct_index: si,
            classic_struct_header: None,
            sub_chunks: sub_chunks.into(),
        })
    }
    pub(crate) fn write(&self, tag: &TagFile) -> std::io::Result<Vec<u8>> {
        let mut output = self.bytes.to_vec();
        self.patch(tag.root(), self.root_place(), Some(output.as_mut_slice()))
            .map_err(std::io::Error::other)?;
        Ok(output)
    }
    /// What [`Self::write`] would refuse, found by the same walk without
    /// copying or patching the native bytes.
    pub(crate) fn check(&self, tag: &TagFile) -> std::io::Result<()> {
        self.patch(tag.root(), self.root_place(), None).map_err(std::io::Error::other)
    }
    fn root_place(&self) -> NativePlace {
        NativePlace { block: self.root_block, base: 0 }
    }
    /// Write the fields of `value`, whose native side is at `place`, over
    /// `output`, or with `None` only check that they can be. `output` is always
    /// a copy of the native bytes, so their length bounds every region.
    ///
    /// The walk is the reader's: it goes by the native counts and relocations,
    /// and descends into a block only once the tag has as many elements as they
    /// say. Whatever the native tables describe must be as it was read.
    fn patch(&self, value: TagStruct<'_>, place: NativePlace, mut output: Option<&mut [u8]>) -> Result<()> {
        let native_size = self.blocks[place.block].size;
        for f in value.fields_all() {
            let off = f.definition().offset() as usize;
            let address = self.address(place, off);
            match f.field_type() {
                TagFieldType::Struct => {
                    if let Some(child) = f.as_struct() {
                        let place = NativePlace { base: place.base + off, ..place };
                        self.patch(child, place, output.as_deref_mut())?;
                    }
                }
                TagFieldType::Array => {
                    if let Some(array) = f.as_array() {
                        for (i, child) in array.iter().enumerate() {
                            let place = NativePlace { base: place.base + off + i * child.size(), ..place };
                            self.patch(child, place, output.as_deref_mut())?;
                        }
                    }
                }
                TagFieldType::Block => {
                    let n = count(&self.bytes, address + 16)?;
                    let block = f.as_block().context("block type changed")?;
                    ensure!(
                        block.len() == n,
                        "Halo 5 block resizing requires rebuilding native relocations"
                    );
                    if n == 0 {
                        continue;
                    }
                    let target =
                        self.block_target(place, off).context("nonempty block has no relocation target")?;
                    let size = self.blocks[target].size / n;
                    for (i, child) in block.iter().enumerate() {
                        let place = NativePlace { block: target, base: i * size };
                        self.patch(child, place, output.as_deref_mut())?;
                    }
                }
                TagFieldType::Data => {
                    let len = count(&self.bytes, address + 24)?;
                    let data = f.as_data().context("data type changed")?;
                    ensure!(
                        data.len() == len,
                        "Halo 5 data resizing requires rebuilding native relocations"
                    );
                    if len == 0 {
                        continue;
                    }
                    let target = *self.data_targets.get(&address).context("missing data relocation")?;
                    let region = range(self.blocks[target].address, len, self.bytes.len())?;
                    if let Some(output) = output.as_deref_mut() {
                        output[region].copy_from_slice(data);
                    }
                }
                TagFieldType::TagReference => {
                    let Some(TagFieldData::TagReference(r)) = f.value() else {
                        bail!("reference type changed")
                    };
                    let held = r.group_tag_and_name.as_ref().map(|(group, name)| (*group, name.as_str()));
                    let native = self.reference(address)?;
                    ensure!(
                        held == native.as_ref().map(|(group, name)| (*group, &**name)),
                        "Halo 5 reference reassignment requires rebuilding dependency metadata"
                    );
                }
                TagFieldType::StringId | TagFieldType::OldStringId => {
                    let text = match f.value() {
                        Some(TagFieldData::StringId(s) | TagFieldData::OldStringId(s)) => s.string,
                        _ => bail!("string-id type changed"),
                    };
                    ensure!(
                        text == self.string_text(address)?,
                        "Halo 5 string-id changes require rebuilding the string table"
                    );
                }
                // `init_resource`, `clear_resource` and `copy_resource_from`
                // add a sub-chunk, and a copy also overwrites the inline
                // handle; neither reaches the native payload, which lies
                // behind relocations this save cannot rebuild, so either would
                // be dropped silently.
                TagFieldType::PageableResource => {
                    let width = f.definition().wire_width() as usize;
                    let native = &self.bytes[range(address, width, self.bytes.len())?];
                    let inline = &value.raw()[range(off, width, value.raw().len())?];
                    ensure!(
                        f.as_resource().is_none() && inline == native,
                        "Halo 5 resource edits require rebuilding native relocations"
                    );
                }
                _ => {
                    let width = f.definition().wire_width() as usize;
                    if width > 0 {
                        ensure!(range(place.base + off, width, native_size).is_ok(), "field width changed");
                        let region = range(address, width, self.bytes.len())?;
                        let source = &value.raw()[range(off, width, value.raw().len())?];
                        if let Some(output) = output.as_deref_mut() {
                            output[region].copy_from_slice(source);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Decode a native tag with an external layout, as `read_classic_tag_file` does.
///
/// `layout` may be owned or shared ([`TagLayout::from_json_shared`]): a Halo 5
/// tag never writes its layout, so the cached build serves as it is.
///
/// Copies `bytes` once; a caller that owns them as a `Vec` saves that copy with
/// [`read_halo5_tag_file_vec`].
pub fn read_halo5_tag_file<L: Into<Arc<TagLayout>>>(
    bytes: &[u8],
    layout: L,
    group_tag: u32,
) -> Result<TagFile> {
    read_halo5_tag_file_vec(bytes.to_vec(), layout, group_tag)
}

/// [`read_halo5_tag_file`] of bytes it can keep: the tag holds its native file
/// anyway, and its big payloads stay where they are in it.
pub fn read_halo5_tag_file_vec<L: Into<Arc<TagLayout>>>(
    bytes: Vec<u8>,
    layout: L,
    group_tag: u32,
) -> Result<TagFile> {
    read_halo5_tag_file_input(bytes.into(), layout, group_tag)
}

/// [`read_halo5_tag_file`] using an existing shared native file.
pub fn read_halo5_tag_file_shared<L: Into<Arc<TagLayout>>>(
    bytes: Arc<Vec<u8>>,
    layout: L,
    group_tag: u32,
) -> Result<TagFile> {
    read_halo5_tag_file_input(bytes.into(), layout, group_tag)
}

#[doc(hidden)]
pub fn read_halo5_tag_file_input<L: Into<Arc<TagLayout>>>(
    bytes: TagFileInput,
    layout: L,
    group_tag: u32,
) -> Result<TagFile> {
    let layout = layout.into();
    let root = layout.header.tag_group_block_index;
    let root_size =
        layout.struct_layouts[layout.block_layouts[root as usize].struct_index as usize].size;
    let native = NativeTag::parse(file_bytes(bytes)?, root_size)?;
    let root_guid =
        layout.struct_layouts[layout.block_layouts[root as usize].struct_index as usize].guid;
    let native_guid = native
        .structures
        .iter()
        .find(|s| s.kind == 0 && s.target == native.root_block as i32)
        .context("missing root structure")?
        .guid;
    ensure!(
        native_guid == root_guid,
        "Halo 5 root GUID does not match the supplied definitions"
    );
    let mut walk = Walk { layout: &layout, claimed: vec![false; native.blocks.len()] };
    let data = native.block(&mut walk, root, Some(native.root_block), 1, 0)?;
    Ok(TagFile::from_parts(
        TagFileHeader {
            pad: [0; 36],
            build_version: 0,
            build_number: 0,
            version: native.version,
            group_tag,
            group_version: 0,
            checksum: 0,
            signature: u32::from_be_bytes(*b"BLAM"),
        },
        TagContainer::Halo5(Arc::new(native)),
        Endian::Le,
        TagStream { layout, identifier: SingleTagFileLayoutIdentifier::default(), data },
    ))
}

/// Header-only detection; Infinite's newer ucsh versions are not Halo 5.
pub fn looks_like_halo5(bytes: &[u8]) -> bool {
    bytes.get(..4) == Some(b"ucsh")
        && crate::io::slice::u32_at(bytes, 4, crate::io::Endian::Le)
            .is_ok_and(|version| SUPPORTED_VERSIONS.contains(&version))
}
fn count(data: &[u8], offset: usize) -> Result<usize> {
    usize::try_from(i32_at(data, offset, LE)?).context("negative table count")
}

// Halo's string-id hash (MurmurHash3 x86, seed 0).
fn murmur3(bytes: &[u8]) -> u32 {
    let mix = |mut k: u32| {
        k = k.wrapping_mul(0xcc9e2d51);
        k = k.rotate_left(15);
        k.wrapping_mul(0x1b873593)
    };
    let mut h = 0u32;
    let (chunks, remainder) = bytes.as_chunks::<4>();
    for c in chunks {
        h ^= mix(u32::from_le_bytes(*c));
        h = h.rotate_left(13).wrapping_mul(5).wrapping_add(0xe6546b64);
    }
    let mut tail = 0u32;
    for (i, &b) in remainder.iter().enumerate() {
        tail |= u32::from(b) << (8 * i)
    }
    if !remainder.is_empty() {
        h ^= mix(tail)
    }
    h ^= bytes.len() as u32;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85ebca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2ae35);
    h ^ (h >> 16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    fn definitions() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../definitions/halo5_guardians")
    }
    /// An unresolved reference's path gives its id back, id 0 included; a
    /// path that only looks like one does not.
    #[test]
    fn an_unresolved_reference_path_gives_its_id_back() {
        for id in [0, 1, 0xDEAD_BEEF, u32::MAX - 1] {
            assert_eq!(unresolved_reference_id(&unresolved_reference_path(id)), Some(id));
        }
        assert_eq!(unresolved_reference_path(0), "<unresolved tag 0x00000000>");
        for path in ["", "objects\\shader", "<unresolved tag 0x0>", "<unresolved tag 0x0000000G>", "<unresolved tag 0x00000000"] {
            assert_eq!(unresolved_reference_id(path), None, "{path}");
        }
    }

    /// A Halo 5 tag answers "no dependency-list stream", as a classic tag
    /// does, rather than failing on the `BLAM` header it does not have.
    #[test]
    fn a_halo5_tag_has_no_dependency_list_rather_than_an_error() {
        let mut bytes = vec![0u8; 128];
        bytes[..4].copy_from_slice(b"ucsh");
        bytes[4..8].copy_from_slice(&27u32.to_le_bytes());
        assert!(looks_like_halo5(&bytes));
        let dir = crate::test_kits::TempDir::new("blam-tags-halo5-dependencies");
        let path = dir.join("dependencies.tag");
        std::fs::write(&path, &bytes).unwrap();
        let read = crate::TagFile::read_dependency_references(&path);
        assert!(matches!(read, Ok(None)), "{read:?}");
    }

    fn native_bytes(layout: &TagLayout) -> Vec<u8> {
        let root = &layout.struct_layouts[layout.block_layouts
            [layout.header.tag_group_block_index as usize]
            .struct_index as usize];
        let mut bytes = vec![0u8; 128 + root.size];
        bytes[..4].copy_from_slice(b"ucsh");
        for (offset, value) in [
            (4, 27u32),
            (32, 1),
            (36, 1),
            (60, 128),
            (64, root.size as u32),
            (80, root.size as u32),
            (120, u32::MAX),
        ] {
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes[86] = 1;
        bytes[96..112].copy_from_slice(&root.guid);
        bytes
    }
    /// A tag whose root's first two block fields hold elements, in one
    /// native data block both point at, or in a data block each.
    fn two_root_blocks(shared: bool) -> (Vec<u8>, TagLayout, u32) {
        for entry in std::fs::read_dir(definitions()).unwrap() {
            let path = entry.unwrap().path();
            if path.file_name().unwrap() == "_meta.json" {
                continue;
            }
            let (layout, meta) = TagLayout::from_json_with_meta(&path).unwrap();
            let root = &layout.struct_layouts[layout.block_layouts
                [layout.header.tag_group_block_index as usize]
                .struct_index as usize];
            let blocks: Vec<(usize, usize)> = layout.fields[root.first_field_index as usize..]
                .iter()
                .take_while(|f| f.field_type != TagFieldType::Terminator)
                .filter(|f| f.field_type == TagFieldType::Block)
                .map(|f| {
                    let element = layout.block_layouts[f.definition as usize].struct_index;
                    (
                        f.offset as usize,
                        layout.struct_layouts[element as usize].size,
                    )
                })
                .filter(|&(_, size)| size > 0)
                .take(2)
                .collect();
            let [(first, a), (second, b)] = blocks[..] else {
                continue;
            };
            // Shared: a*b bytes read as b elements of a and a elements of b.
            let (sizes, fields) = if shared {
                (vec![root.size, a * b], [(first, 1, b), (second, 1, a)])
            } else {
                (vec![root.size, a, b], [(first, 1, 1), (second, 2, 1)])
            };
            let header = 80 + 16 * sizes.len() + 32 * (1 + fields.len());
            let mut bytes = vec![0u8; header + sizes.iter().sum::<usize>()];
            fn put(bytes: &mut [u8], at: usize, value: u32) {
                bytes[at..at + 4].copy_from_slice(&value.to_le_bytes())
            }
            put(&mut bytes, 0, u32::from_le_bytes(*b"ucsh"));
            put(&mut bytes, 4, 27);
            put(&mut bytes, 32, sizes.len() as u32);
            put(&mut bytes, 36, 1 + fields.len() as u32);
            put(&mut bytes, 60, header as u32);
            put(&mut bytes, 64, sizes.iter().sum::<usize>() as u32);
            let mut section_offset = 0;
            for (i, size) in sizes.iter().enumerate() {
                put(&mut bytes, 80 + 16 * i, *size as u32);
                bytes[80 + 16 * i + 6] = 1;
                bytes[80 + 16 * i + 8..80 + 16 * i + 16]
                    .copy_from_slice(&(section_offset as u64).to_le_bytes());
                section_offset += size;
            }
            let structures = 80 + 16 * sizes.len();
            bytes[structures..structures + 16].copy_from_slice(&root.guid);
            put(&mut bytes, structures + 24, u32::MAX);
            for (i, (offset, target, count)) in fields.into_iter().enumerate() {
                let at = structures + 32 * (1 + i);
                bytes[at + 16] = 1;
                put(&mut bytes, at + 20, target);
                put(&mut bytes, at + 28, offset as u32);
                put(&mut bytes, header + offset + 16, count as u32);
            }
            return (bytes, layout, meta.tag);
        }
        panic!("no group's root has two block fields with elements");
    }
    #[test]
    fn a_native_data_block_is_read_by_one_tag_block() {
        let (bytes, layout, group) = two_root_blocks(false);
        let tag = read_halo5_tag_file(&bytes, layout, group).unwrap();
        assert_eq!(tag.write_to_bytes().unwrap(), bytes);
        let (bytes, layout, group) = two_root_blocks(true);
        let error = read_halo5_tag_file(&bytes, layout, group).unwrap_err();
        assert!(
            error.to_string().contains("more than one tag block"),
            "{error}"
        );
    }
    /// A bitmap whose root's first two data fields hold `len` zero bytes each,
    /// in one native data block both point at, or in a data block each.
    fn two_root_data_fields(shared: bool, len: usize) -> (Vec<u8>, TagLayout, u32) {
        let (layout, meta) =
            TagLayout::from_json_with_meta(definitions().join("bitmap.json")).unwrap();
        let root = &layout.struct_layouts[layout.block_layouts
            [layout.header.tag_group_block_index as usize]
            .struct_index as usize];
        let data: Vec<usize> = layout.fields[root.first_field_index as usize..]
            .iter()
            .take_while(|f| f.field_type != TagFieldType::Terminator)
            .filter(|f| f.field_type == TagFieldType::Data)
            .map(|f| f.offset as usize)
            .take(2)
            .collect();
        let [first, second] = data[..] else {
            panic!("bitmap's root has two data fields");
        };
        let (sizes, targets) = if shared {
            (vec![root.size, len], [1u32, 1])
        } else {
            (vec![root.size, len, len], [1u32, 2])
        };
        let header = 80 + 16 * sizes.len() + 32 + 20 * 2;
        let mut bytes = vec![0u8; header + sizes.iter().sum::<usize>()];
        fn put(bytes: &mut [u8], at: usize, value: u32) {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes())
        }
        put(&mut bytes, 0, u32::from_le_bytes(*b"ucsh"));
        put(&mut bytes, 4, 27);
        put(&mut bytes, 32, sizes.len() as u32);
        put(&mut bytes, 36, 1);
        put(&mut bytes, 40, 2);
        put(&mut bytes, 60, header as u32);
        put(&mut bytes, 64, sizes.iter().sum::<usize>() as u32);
        let mut section_offset = 0;
        for (i, size) in sizes.iter().enumerate() {
            put(&mut bytes, 80 + 16 * i, *size as u32);
            bytes[80 + 16 * i + 6] = 1;
            bytes[80 + 16 * i + 8..80 + 16 * i + 16]
                .copy_from_slice(&(section_offset as u64).to_le_bytes());
            section_offset += size;
        }
        let structures = 80 + 16 * sizes.len();
        bytes[structures..structures + 16].copy_from_slice(&root.guid);
        put(&mut bytes, structures + 24, u32::MAX);
        let relocations = structures + 32;
        for (i, (offset, target)) in [first, second].into_iter().zip(targets).enumerate() {
            let at = relocations + 20 * i;
            put(&mut bytes, at + 8, target);
            put(&mut bytes, at + 12, 0);
            put(&mut bytes, at + 16, offset as u32);
            put(&mut bytes, header + offset + 24, len as u32);
        }
        (bytes, layout, meta.tag)
    }
    /// A resource-section block sits after the whole data section the header
    /// declares, padding included, not after the sum of the data blocks.
    #[test]
    fn a_resource_block_is_found_past_a_padded_data_section() {
        let (layout, meta) =
            TagLayout::from_json_with_meta(definitions().join("bitmap.json")).unwrap();
        let root = &layout.struct_layouts[layout.block_layouts
            [layout.header.tag_group_block_index as usize]
            .struct_index as usize];
        let data_offset = layout.fields[root.first_field_index as usize..]
            .iter()
            .take_while(|f| f.field_type != TagFieldType::Terminator)
            .find(|f| f.field_type == TagFieldType::Data)
            .map(|f| f.offset as usize)
            .expect("bitmap's root has a data field");
        const PADDING: usize = 8;
        let header = 80 + 16 * 2 + 32 + 20;
        let data_size = root.size + PADDING;
        let mut bytes = vec![0u8; header + data_size + 8];
        fn put(bytes: &mut [u8], at: usize, value: u32) {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes())
        }
        put(&mut bytes, 0, u32::from_le_bytes(*b"ucsh"));
        put(&mut bytes, 4, 27);
        put(&mut bytes, 32, 2);
        put(&mut bytes, 36, 1);
        put(&mut bytes, 40, 1);
        put(&mut bytes, 60, header as u32);
        put(&mut bytes, 64, data_size as u32);
        put(&mut bytes, 68, 8);
        // The root in the data section, the payload alone in the resource one.
        put(&mut bytes, 80, root.size as u32);
        bytes[86] = 1;
        put(&mut bytes, 96, 8);
        bytes[102] = 2;
        let structures = 80 + 16 * 2;
        bytes[structures..structures + 16].copy_from_slice(&root.guid);
        put(&mut bytes, structures + 24, u32::MAX);
        let relocation = structures + 32;
        put(&mut bytes, relocation + 8, 1);
        put(&mut bytes, relocation + 12, 0);
        put(&mut bytes, relocation + 16, data_offset as u32);
        put(&mut bytes, header + data_offset + 24, 8);
        bytes[header + data_size..].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);

        let tag = read_halo5_tag_file(&bytes, layout, meta.tag).unwrap();
        let payload = tag
            .root()
            .fields()
            .find(|field| field.field_type() == TagFieldType::Data)
            .and_then(|field| field.as_data().map(<[u8]>::to_vec));
        assert_eq!(payload.as_deref(), Some(&[1u8, 2, 3, 4, 5, 6, 7, 8][..]));
    }

    /// A Halo 5 bitmap with one element in `bitmaps`, whose
    /// `bitmap resource handle` is read with no payload walked.
    fn bitmap_with_one_image() -> (Vec<u8>, TagLayout, u32) {
        let (layout, meta) =
            TagLayout::from_json_with_meta(definitions().join("bitmap.json")).unwrap();
        let root = &layout.struct_layouts[layout.block_layouts
            [layout.header.tag_group_block_index as usize]
            .struct_index as usize];
        let field = layout.fields[root.first_field_index as usize..]
            .iter()
            .take_while(|f| f.field_type != TagFieldType::Terminator)
            .find(|f| {
                f.field_type == TagFieldType::Block
                    && crate::clean_field_name(layout.get_string(f.name_offset).unwrap_or("")) == "bitmaps"
            })
            .expect("bitmap's root has a bitmaps block");
        let offset = field.offset as usize;
        let element = layout.struct_layouts
            [layout.block_layouts[field.definition as usize].struct_index as usize]
            .size;
        let sizes = [root.size, element];
        let header = 80 + 16 * sizes.len() + 32 * 2;
        let mut bytes = vec![0u8; header + sizes.iter().sum::<usize>()];
        fn put(bytes: &mut [u8], at: usize, value: u32) {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes())
        }
        put(&mut bytes, 0, u32::from_le_bytes(*b"ucsh"));
        put(&mut bytes, 4, 27);
        put(&mut bytes, 32, sizes.len() as u32);
        put(&mut bytes, 36, 2);
        put(&mut bytes, 60, header as u32);
        put(&mut bytes, 64, sizes.iter().sum::<usize>() as u32);
        let mut section_offset = 0;
        for (i, size) in sizes.iter().enumerate() {
            put(&mut bytes, 80 + 16 * i, *size as u32);
            bytes[80 + 16 * i + 6] = 1;
            bytes[80 + 16 * i + 8..80 + 16 * i + 16]
                .copy_from_slice(&(section_offset as u64).to_le_bytes());
            section_offset += size;
        }
        let structures = 80 + 16 * sizes.len();
        bytes[structures..structures + 16].copy_from_slice(&root.guid);
        put(&mut bytes, structures + 24, u32::MAX);
        let at = structures + 32;
        bytes[at + 16] = 1;
        put(&mut bytes, at + 20, 1);
        put(&mut bytes, at + 28, offset as u32);
        put(&mut bytes, header + offset + 16, 1);
        (bytes, layout, meta.tag)
    }

    /// A clone of a Halo 5 tag holds the original's native file rather than
    /// a copy of it, and writes the same bytes.
    #[test]
    fn a_cloned_halo5_tag_shares_its_native_file() {
        let (bytes, layout, group) = bitmap_with_one_image();
        let tag = read_halo5_tag_file(&bytes, layout, group).unwrap();
        assert!(tag.check_writable().is_ok(), "an untouched Halo 5 tag writes");
        let copy = tag.clone();
        let (TagContainer::Halo5(original), TagContainer::Halo5(cloned)) = (&tag.container, &copy.container) else {
            panic!("a Halo 5 tag has a Halo 5 container");
        };
        assert!(Arc::ptr_eq(original, cloned), "the clone copied the native file");
        assert_eq!(copy.write_to_bytes().unwrap(), bytes);
    }

    /// An edit inside a block's element lands in that element's native block
    /// and nowhere else, and one that needs new relocations is refused.
    #[test]
    fn an_edit_in_a_block_is_written_to_its_native_block() {
        let (bytes, layout, group) = bitmap_with_one_image();
        let mut tag = read_halo5_tag_file(&bytes, layout.clone(), group).unwrap();
        let (path, offset) = tag
            .root()
            .field("bitmaps")
            .and_then(|field| field.as_block())
            .and_then(|block| block.element(0))
            .expect("one image")
            .fields()
            .find(|field| field.type_name() == "short integer")
            .map(|field| (format!("bitmaps[0]/{}", field.clean_name()), field.definition().offset() as usize))
            .expect("an image has a short integer");
        tag.root_mut().field_path_mut(&path).unwrap().set(TagFieldData::ShortInteger(0x1234)).unwrap();
        let TagContainer::Halo5(native) = &tag.container else { panic!("a Halo 5 container") };
        let at = native.blocks[1].address + offset;
        let mut expected = bytes.clone();
        expected[at..at + 2].copy_from_slice(&0x1234u16.to_le_bytes());
        assert_eq!(tag.write_to_bytes().unwrap(), expected, "{path}");

        tag.root_mut().field_path_mut("bitmaps").unwrap().as_block_mut().unwrap().add_element();
        let error = tag.write_to_bytes().expect_err("the block grew");
        assert!(error.to_string().contains("block resizing"), "{error}");
        // A block that was empty in the file is held to that as well.
        let mut tag = read_halo5_tag_file(&bytes, layout, group).unwrap();
        tag.root_mut().field_path_mut("sequences").unwrap().as_block_mut().unwrap().add_element();
        assert!(tag.check_writable().is_err(), "an empty block gained an element");
    }

    /// A pageable resource added to a Halo 5 tag has nowhere to go in the
    /// native file, so the save refuses it rather than writing the tag
    /// without it; an untouched one still round-trips.
    #[test]
    fn a_halo5_resource_edit_is_refused_on_save() {
        let (bytes, layout, group) = bitmap_with_one_image();
        let mut tag = read_halo5_tag_file(&bytes, layout, group).unwrap();
        assert_eq!(tag.write_to_bytes().unwrap(), bytes, "an untouched resource round-trips");
        {
            let mut root = tag.root_mut();
            let mut field = root.field_mut("bitmaps").expect("bitmaps");
            let mut block = field.as_block_mut().expect("a block");
            let mut element = block.element_mut(0).expect("one image");
            let mut handle = element.field_mut("bitmap resource handle").expect("the resource");
            handle.init_resource().expect("a resource can be created in memory");
        }
        let Err(error) = tag.write_to_bytes() else {
            panic!("a Halo 5 resource edit was written without its payload");
        };
        assert!(error.to_string().contains("resource"), "{error}");
        let checked = tag.check_writable().expect_err("the check refuses what the save refuses");
        assert_eq!(checked.to_string(), error.to_string());
    }

    #[test]
    fn a_native_data_block_is_read_by_one_data_field() {
        let (bytes, layout, group) = two_root_data_fields(false, 8);
        let tag = read_halo5_tag_file(&bytes, layout, group).unwrap();
        assert_eq!(tag.write_to_bytes().unwrap(), bytes);
        let (bytes, layout, group) = two_root_data_fields(true, 8);
        let error = read_halo5_tag_file(&bytes, layout, group).unwrap_err();
        assert!(
            error.to_string().contains("more than one field"),
            "{error}"
        );
    }
    /// A big payload stays in the native file's bytes, and an edit to it is
    /// written over its own native block without touching that file.
    #[test]
    fn a_big_payload_is_shared_with_the_native_file_until_it_is_edited() {
        const LEN: usize = 20_000;
        let (bytes, layout, group) = two_root_data_fields(false, LEN);
        let shared_file = Arc::new(bytes.clone());
        let mut tag = read_halo5_tag_file_shared(Arc::clone(&shared_file), layout, group).unwrap();
        let TagContainer::Halo5(native) = &tag.container else { panic!("a native tag") };
        assert_eq!(native.file().as_ptr(), shared_file.as_ptr(), "the native file was copied");
        let shared = tag.main_stream().data.elements[0]
            .sub_chunks
            .iter()
            .filter(|entry| matches!(&entry.content, TagSubChunkContent::Data(data) if data.shared().is_some()))
            .count();
        assert_eq!(shared, 2);
        assert_eq!(tag.write_to_bytes().unwrap(), bytes);

        let copy = tag.clone();
        let name = tag
            .root()
            .fields()
            .find(|field| field.field_type() == TagFieldType::Data)
            .map(|field| field.clean_name().to_string())
            .expect("the root has data");
        tag.root_mut().field_path_mut(&name).unwrap().set(TagFieldData::Data(vec![9; LEN])).unwrap();
        // The two payloads are the last two blocks of the file, in field order.
        let mut expected = bytes.clone();
        let first = expected.len() - 2 * LEN;
        expected[first..first + LEN].fill(9);
        assert_eq!(tag.write_to_bytes().unwrap(), expected);
        assert_eq!(copy.write_to_bytes().unwrap(), bytes, "the edit reached the clone");
    }
    #[test]
    fn fixed_arrays_edit_through_the_shared_api_and_wrong_root_layout_is_refused() {
        let (layout, meta) = TagLayout::from_json_with_meta(
            definitions().join("multilingual_unicode_string_list.json"),
        )
        .unwrap();
        let original = native_bytes(&layout);
        let mut tag = read_halo5_tag_file(&original, layout.clone(), meta.tag).unwrap();
        let array_field = tag
            .root()
            .fields()
            .find(|f| f.as_array().is_some())
            .unwrap();
        let element = array_field.as_array().unwrap().iter().nth(1).unwrap();
        let scalar = element
            .fields()
            .find(|f| f.type_name() == "short integer")
            .unwrap();
        let path = crate::TagFieldPath::default()
            .with_field(&array_field)
            .with_index(1)
            .with_field(&scalar)
            .to_string();
        tag.root_mut()
            .field_path_mut(&path)
            .unwrap()
            .set(TagFieldData::ShortInteger(7))
            .unwrap();
        let saved = tag.write_to_bytes().unwrap();
        assert_ne!(saved, original);
        let reopened = read_halo5_tag_file(&saved, layout.clone(), meta.tag).unwrap();
        assert!(matches!(
            reopened.root().field_path(&path).unwrap().value(),
            Some(TagFieldData::ShortInteger(7))
        ));
        let mut wrong_guid = original;
        wrong_guid[96] ^= 1;
        assert!(read_halo5_tag_file(&wrong_guid, layout, meta.tag).is_err());
    }
    #[test]
    fn all_json_definitions_use_the_shared_layout_importer() {
        let mut count = 0;
        for entry in std::fs::read_dir(definitions()).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|x| x == "json")
                && path.file_name().unwrap() != "_meta.json"
            {
                let (layout, meta) = TagLayout::from_json_with_meta(&path)
                    .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                let bytes = native_bytes(&layout);
                let tag = read_halo5_tag_file(&bytes, layout, meta.tag)
                    .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                assert_eq!(tag.write_to_bytes().unwrap(), bytes, "{}", path.display());
                count += 1;
            }
        }
        // Every group the dump lists, so a missing file fails here.
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(definitions().join("_meta.json")).unwrap())
                .unwrap();
        assert_eq!(count, meta["tag_index"].as_object().unwrap().len());
    }
    #[test]
    fn header_detection_rejects_other_ucsh_generations_and_truncation() {
        assert!(!looks_like_halo5(b"ucsh"));
        for version in [23u32, 27, 53] {
            let bytes = [b"ucsh".as_slice(), version.to_le_bytes().as_slice()].concat();
            assert_eq!(looks_like_halo5(&bytes), version != 53);
            for length in 0..bytes.len() {
                assert!(!looks_like_halo5(&bytes[..length]), "{version} cut to {length}");
            }
            let layout = TagLayout::from_json(definitions().join("biped.json")).unwrap();
            assert!(read_halo5_tag_file(&bytes, layout, u32::from_be_bytes(*b"bipd")).is_err());
        }
    }
    #[test]
    #[ignore = "requires an extracted Halo 5 tag dump; set HALO5_TEST_DUMP"]
    fn xbox_character_tag_groups_roundtrip_with_executable_definitions() {
        let Some(root) = std::env::var_os("HALO5_TEST_DUMP") else {
            eprintln!("skipping: set HALO5_TEST_DUMP to an extracted Halo 5 tag dump");
            return;
        };
        let root = PathBuf::from(root).join("tag_dump/objects/characters/grunt_mecha");
        let mut count = 0;
        for entry in std::fs::read_dir(root).unwrap() {
            let path = entry.unwrap().path();
            if !path.is_file() {
                continue;
            }
            let Some(extension) = path.extension().and_then(|s| s.to_str()) else {
                continue;
            };
            let schema = definitions().join(format!("{extension}.json"));
            if !schema.is_file() {
                continue;
            }
            let (layout, meta) = TagLayout::from_json_with_meta(schema).unwrap();
            let original = std::fs::read(&path).unwrap();
            let tag = read_halo5_tag_file(&original, layout, meta.tag)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            assert_eq!(
                tag.write_to_bytes().unwrap(),
                original,
                "{}",
                path.display()
            );
            count += 1;
        }
        assert!(count >= 8, "too few real tag groups: {count}");
    }
    #[test]
    #[ignore = "requires an extracted Halo 5 tag dump; set HALO5_TEST_DUMP"]
    fn xbox_biped_shared_fields_native_roundtrip_and_atomic_edit() {
        let Some(root) = std::env::var_os("HALO5_TEST_DUMP") else {
            eprintln!("skipping: set HALO5_TEST_DUMP to an extracted Halo 5 tag dump");
            return;
        };
        let path =
            PathBuf::from(root).join("tag_dump/objects/characters/grunt_mecha/grunt_mecha.biped");
        let bytes = std::fs::read(path).unwrap();
        let (layout, meta) =
            TagLayout::from_json_with_meta(definitions().join("biped.json")).unwrap();
        let mut tag = read_halo5_tag_file(&bytes, layout, meta.tag).unwrap();
        assert_eq!(tag.write_to_bytes().unwrap(), bytes);
        let TagContainer::Halo5(native) = &tag.container else {
            panic!()
        };
        let mut functions = 0;
        let mut references = 0;
        let mut candidate = None;
        fn visit(
            value: TagStruct<'_>,
            prefix: &str,
            place: NativePlace,
            native: &NativeTag,
            functions: &mut usize,
            references: &mut usize,
            candidate: &mut Option<(String, usize)>,
        ) {
            for f in value.fields_all() {
                let path = prefix
                    .parse::<crate::TagFieldPath>()
                    .unwrap()
                    .with_field(&f)
                    .to_string();
                let offset = f.definition().offset() as usize;
                if f.is_function_data() && !f.as_data().unwrap().is_empty() {
                    assert!(f.as_function().is_some(), "{path}");
                    *functions += 1;
                }
                if let Some(TagFieldData::TagReference(r)) = f.value()
                    && r.group_tag_and_name.is_some() {
                        *references += 1;
                    }
                if path.contains("[0]") && f.type_name() == "real" && !path.contains("up/down") {
                    *candidate = Some((path.clone(), native.address(place, offset)));
                }
                if let Some(child) = f.as_struct() {
                    let place = NativePlace { base: place.base + offset, ..place };
                    visit(child, &path, place, native, functions, references, candidate);
                } else if let Some(block) = f.as_block().filter(|block| !block.is_empty()) {
                    let target = native.block_target(place, offset).unwrap();
                    for (i, child) in block.iter().enumerate() {
                        let place = NativePlace { block: target, base: i * child.size() };
                        visit(child, &format!("{path}[{i}]"), place, native, functions, references, candidate);
                    }
                }
            }
        }
        visit(
            tag.root(),
            "",
            native.root_place(),
            native,
            &mut functions,
            &mut references,
            &mut candidate,
        );
        assert!(functions >= 14, "{functions} functions");
        assert!(references > 0);
        let (path, offset) = candidate.expect("nested scalar");
        tag.root_mut()
            .field_path_mut(&path)
            .unwrap()
            .set(TagFieldData::Real(2.5))
            .unwrap();
        let mut expected = bytes;
        expected[offset..offset + 4].copy_from_slice(&2.5f32.to_le_bytes());
        assert_eq!(tag.write_to_bytes().unwrap(), expected);
        let dir = crate::test_kits::TempDir::new("halo5-rewrite");
        let output = dir.join("rewrite.biped");
        tag.write_atomic(&output).unwrap();
        assert_eq!(std::fs::read(&output).unwrap(), expected);
        let snapshot = tag.write_to_bytes().unwrap();
        assert_eq!(
            read_halo5_tag_file(&snapshot, tag.main_stream().layout.clone(), meta.tag)
                .unwrap()
                .write_to_bytes()
                .unwrap(),
            snapshot
        );
        let mut rejected =
            read_halo5_tag_file(&snapshot, tag.main_stream().layout.clone(), meta.tag).unwrap();
        let block_path = rejected
            .root()
            .fields()
            .find(|f| f.as_block().is_some())
            .map(|f| crate::TagFieldPath::default().with_field(&f).to_string())
            .unwrap();
        rejected
            .root_mut()
            .field_path_mut(&block_path)
            .unwrap()
            .as_block_mut()
            .unwrap()
            .add_element();
        let protected = dir.join("protected.biped");
        std::fs::write(&protected, &snapshot).unwrap();
        assert!(rejected.write_atomic(&protected).is_err());
        assert_eq!(std::fs::read(&protected).unwrap(), snapshot);
    }
}
