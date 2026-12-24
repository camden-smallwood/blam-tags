//! A tag read for looking around in it, without its big payloads.
//!
//! Most readers of a big tag want a few hundred values of it: a bitmap's
//! header, an animation graph's list of clips, the parts of a BSP. The bytes
//! are elsewhere, in runs of megabytes (pixels, clips, vertex rows), and are
//! wanted one piece at a time, later, or never. [`TagSkim`] is everything but
//! those runs. In their stead a reader takes a note of where they are
//! ([`TagDataAt`]), which holds no tag and can be kept in a runtime form, and
//! asks the store for the bytes when it needs them ([`TagStore::read_data`]).
//!
//! - [`TagView::skim`] reads one. A store says what it read by a
//!   [`SkimmedFile`].
//! - [`TagField::data_at`] and [`TagBlock::data_at`] give the notes.
//! - [`TagField::data_shared`] gives the bytes themselves of a tag that has
//!   them.

use std::collections::HashMap;
use std::io::{Read, Seek};
use std::ops::Range;
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, OnceLock};

use crate::error::TagReadError;
use crate::tag_files::old_names::OldNames;
use crate::tag_files::read_plan::{Column, ReadPlan};
use crate::tag_files::single_tag_file::{TagContainer, TagFile};
use crate::tag_files::tag_data::{
    TagBlockData, TagBlockElements, TagResourceChunk, TagStructData, TagSubChunkContent,
    holds_only_plain_values,
};
use crate::tag_files::tag_group_layout::TagLayout;
use crate::tag_files::tag_group_stream_runtime::TagStream;
use crate::tag_files::tag_groups::tag_instances::{TagStore, TagView};
use crate::tag_files::tag_groups::{TagBlock, TagField, TagStruct};
use crate::tag_files::tag_key::{StoreId, TagHandle, TagKey, TagVersion};
use crate::tag_files::tag_load_error::TagLoadError;
use crate::tag_files::tag_payload::{TagBytes, TagPayload};
use crate::tag_files::TagFileName;

/// A tag read for looking around in it: everything but its big payloads.
///
/// A payload is a data field, or an element block whose rows hold only
/// fixed-size values, of more than [`Self::PAYLOAD`] bytes. (A resource keeps
/// its big bytes in the data fields of its header struct.) A block with a tag
/// reference, a string id, a data field or a block in its rows is never a
/// payload, however big: every reference, string id and block length of the
/// tag can be read from a skim. Neither is any block of a bitmap.
///
/// It cannot be saved, edited, or given to something that wants a
/// [`TagFile`], and it is never put in the raw table. A block that was passed
/// over has its length and no rows ([`TagBlock::is_read`]).
///
/// Loose files of Halo 3 and later and package members are read with seeks past
/// the payloads. Halo CE and Halo 2 files are read once and only the payloads
/// are not copied. An open document and a tag that is in the raw table anyway:
/// nothing is skipped, and `is_read` is true everywhere.
#[derive(Clone)]
pub struct TagSkim(Arc<Skim>);

struct Skim {
    key: TagKey,
    origin: TagOrigin,
}

impl TagSkim {
    /// A data field or a block of plain rows of more bytes is passed over.
    pub const PAYLOAD: usize = 64 * 1024;

    /// What a store read of `tag` at `version`.
    fn of_file(tag: &TagFileName, key: TagKey, version: TagVersion, file: SkimmedFile, direct: bool) -> Self {
        let home = Arc::new(Home { store: key.store, tag: tag.clone(), version });
        Self(Arc::new(Skim { key, origin: TagOrigin { home, tag: file.tag, in_file: file.in_file, direct, paths: OnceLock::new() } }))
    }

    /// A tag that is read already.
    fn of_handle(tag: &TagFileName, handle: TagHandle) -> Self {
        Self::of_file(tag, handle.key, handle.version, SkimmedFile::whole(handle.tag), false)
    }

    pub fn key(&self) -> &TagKey {
        &self.0.key
    }

    pub fn version(&self) -> &TagVersion {
        &self.0.origin.home.version
    }

    pub fn root(&self) -> TagStruct<'_> {
        TagStruct { origin: Some(&self.0.origin), ..self.0.origin.tag.root() }
    }
}

/// What a store read for a skim
/// ([`TagFilesBackend::skim_from_backend`](crate::tag_files::TagFilesBackend::skim_from_backend)).
pub struct SkimmedFile {
    tag: Arc<TagFile>,
    /// Its payloads know their place in the file, whether read or not.
    in_file: bool,
}

impl SkimmedFile {
    /// A tag that was read whole: nothing is passed over.
    pub fn whole(tag: Arc<TagFile>) -> Self {
        Self { tag, in_file: false }
    }

    /// A tag file that had to be read from its first byte to its last (Halo CE,
    /// Halo 2), parsed from the one buffer with its bytes
    /// ([`TagBytes`]). Its big payloads are passed over and its small ones
    /// copied, so nothing holds the buffer afterwards.
    ///
    /// The buffer must be the whole file: the places are counted from its first
    /// byte, and the store's
    /// [`read_range`](crate::tag_files::TagFilesBackend::read_range) counts
    /// from there too.
    pub fn without_payloads(mut tag: TagFile) -> Self {
        let rows_pass = passes_over_rows(tag.header.group_tag);
        let stream = tag.main_stream_mut();
        leave_block(&stream.layout, &mut stream.data, rows_pass);
        Self { tag: Arc::new(tag), in_file: true }
    }

    /// Read a self-describing tag file (Halo 3 and later), seeking past its big
    /// payloads. Side streams are not looked at.
    ///
    /// `input` is the tag file and nothing else; places count from its first
    /// byte, as the store's
    /// [`read_range`](crate::tag_files::TagFilesBackend::read_range) does.
    pub fn read(mut input: impl Read + Seek) -> Result<Self, TagReadError> {
        let (header, endian, stream) = TagStream::skim(&mut input)?;
        Ok(Self { tag: Arc::new(TagFile::from_parts(header, TagContainer::Mcc, endian, stream)), in_file: true })
    }

    /// See [`TagFile::use_old_names`]. A tag from
    /// [`load_from_backend`](crate::tag_files::TagFilesBackend::load_from_backend)
    /// has them already.
    pub fn use_old_names(&mut self, names: &Arc<OldNames>) {
        Arc::make_mut(&mut self.tag).use_old_names(names);
    }
}

/// Whether a skim of a tag of `group_tag` passes over big blocks of plain rows.
/// Not of a bitmap: its pixels are data fields, and its blocks say what the
/// images and sprites are, however many (03b_newmombasa's second lightmap has
/// 585 images, 67,860 bytes of rows).
pub(in crate::tag_files) fn passes_over_rows(group_tag: u32) -> bool {
    group_tag != u32::from_be_bytes(*b"bitm")
}

/// Take a block's payloads, and those of everything below it, out of the
/// file's buffer.
fn leave_block(layout: &TagLayout, block: &mut TagBlockData, rows_pass: bool) {
    // Halo 2 keeps string ids and references in the row; such a block is read.
    let plain = rows_pass
        && block.raw_data.len() > TagSkim::PAYLOAD
        && block.elements.first().is_some_and(|row| holds_only_plain_values(layout, row.struct_index as usize));
    leave_payload(&mut block.raw_data, plain);
    if let Some(trailing) = block.classic.as_mut().and_then(|classic| classic.trailing.as_mut()) {
        leave_payload(trailing, true);
    }
    for element in block.elements.stored_mut() {
        leave_struct(layout, element, rows_pass);
    }
}

fn leave_struct(layout: &TagLayout, element: &mut TagStructData, rows_pass: bool) {
    for entry in &mut element.sub_chunks {
        match &mut entry.content {
            TagSubChunkContent::Struct(nested) => leave_struct(layout, nested, rows_pass),
            TagSubChunkContent::Array(elements) => {
                elements.iter_mut().for_each(|element| leave_struct(layout, element, rows_pass));
            }
            TagSubChunkContent::Block(block) => leave_block(layout, Arc::make_mut(block), rows_pass),
            TagSubChunkContent::Data(payload) => leave_payload(payload, true),
            TagSubChunkContent::Resource(resource) => match &mut **resource {
                TagResourceChunk::Exploded { exploded, struct_data, .. } => {
                    leave_payload(exploded, false);
                    leave_struct(layout, struct_data, rows_pass);
                }
                TagResourceChunk::Xsync { payload, .. } => leave_payload(payload, false),
                TagResourceChunk::Null => {}
            },
            TagSubChunkContent::EmptyBlock { .. }
            | TagSubChunkContent::TagReference(_)
            | TagSubChunkContent::StringId(_)
            | TagSubChunkContent::OldStringId(_)
            | TagSubChunkContent::ApiInterop(_)
            | TagSubChunkContent::EmptyPlaceholder => {}
        }
    }
}

/// Pass over a payload that is still in the file's buffer, or copy it out if it
/// is small or `may_pass` is false.
fn leave_payload(payload: &mut TagPayload, may_pass: bool) {
    let TagPayload::Shared(bytes) = payload else { return };
    *payload = if may_pass && bytes.len() > TagSkim::PAYLOAD {
        TagPayload::Passed { at: bytes.at(), len: bytes.len() as u32 }
    } else {
        TagPayload::Shared(TagBytes::placed(bytes.to_vec(), bytes.at()))
    };
}

/// The tag that the views under [`TagSkim::root`] were taken from: what a
/// [`TagDataAt`] of one of them is made of.
pub(in crate::tag_files) struct TagOrigin {
    home: Arc<Home>,
    tag: Arc<TagFile>,
    /// See [`SkimmedFile`]'s.
    in_file: bool,
    direct: bool,
    /// The way to each payload that is too long to be noted by its bytes, by
    /// the address of the payload in `tag`, which holds it in place.
    paths: OnceLock<HashMap<usize, PayloadPath>>,
}

impl std::fmt::Debug for TagOrigin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TagOrigin").field("home", &self.home).finish_non_exhaustive()
    }
}

impl TagOrigin {
    /// Where `payload`, one of this tag's, is found again.
    fn place_of(&self, payload: &TagPayload) -> Option<Place> {
        // Of a tag without a version nothing could be found again later.
        if is_short(payload) || !self.home.version.is_known() {
            return self.held(payload);
        }
        // A whole tag's buffer may predate a save; only trust offsets in
        // a skim made from the version actually on disk.
        let in_file = match payload {
            _ if !self.in_file => None,
            TagPayload::Passed { at, .. } => Some(*at),
            TagPayload::Shared(bytes) => Some(bytes.at()),
            TagPayload::Own(_) => None,
        };
        if self.direct && in_file.is_some() {
            return Some(Place::InTag { home: Arc::clone(&self.home), path: None, in_file });
        }
        let paths = self.paths.get_or_init(|| {
            let mut paths = HashMap::new();
            if let Some(root) = root_element(&self.tag) {
                let mut note = |path: &[Step], payload: &TagPayload| {
                    if !is_short(payload) {
                        paths.insert(address(payload), PayloadPath::from(path));
                    }
                };
                each_payload(root, &mut Vec::new(), &mut note);
            }
            paths
        });
        let Some(path) = paths.get(&address(payload)) else {
            return self.held(payload);
        };
        Some(Place::InTag { home: Arc::clone(&self.home), path: Some(Arc::clone(path)), in_file })
    }

    fn held(&self, payload: &TagPayload) -> Option<Place> {
        Some(Place::Held { home: Some(Arc::clone(&self.home)), bytes: payload_bytes(payload)? })
    }
}

/// Whether the bytes themselves are the cheapest note of where they are.
fn is_short(payload: &TagPayload) -> bool {
    matches!(payload, TagPayload::Own(bytes) if bytes.len() <= TagPayload::SHARE_FROM)
}

fn address(payload: &TagPayload) -> usize {
    std::ptr::from_ref(payload) as usize
}

/// The bytes of a payload that is read.
fn payload_bytes(payload: &TagPayload) -> Option<TagBytes> {
    match payload {
        TagPayload::Own(bytes) => Some(TagBytes::of(bytes.clone())),
        TagPayload::Shared(bytes) => Some(bytes.clone()),
        TagPayload::Passed { .. } => None,
    }
}

/// One step from a struct towards a payload below it: the field, and the row of
/// it for a block or an array. The last step's field has the payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Step {
    field: u32,
    row: u32,
}

type PayloadPath = Arc<[Step]>;

fn root_element(tag: &TagFile) -> Option<&TagStructData> {
    tag.main_stream().data.elements.first()
}

/// Visit every payload below `element` with the way to it from there.
fn each_payload(element: &TagStructData, path: &mut Vec<Step>, visit: &mut dyn FnMut(&[Step], &TagPayload)) {
    fn rows(elements: &[TagStructData], path: &mut Vec<Step>, visit: &mut dyn FnMut(&[Step], &TagPayload)) {
        for (row, element) in elements.iter().enumerate() {
            if let Some(step) = path.last_mut() {
                step.row = row as u32;
            }
            each_payload(element, path, visit);
        }
    }

    for entry in &element.sub_chunks {
        let Some(field) = entry.field_index else { continue };
        path.push(Step { field, row: 0 });
        match &entry.content {
            TagSubChunkContent::Struct(nested) => each_payload(nested, path, visit),
            TagSubChunkContent::Array(elements) => rows(elements, path, visit),
            TagSubChunkContent::Block(block) => {
                visit(path, &block.raw_data);
                // The rows of a uniform block hold none.
                if let TagBlockElements::Tree(elements) = &block.elements {
                    rows(elements, path, visit);
                }
            }
            TagSubChunkContent::Data(payload) => visit(path, payload),
            TagSubChunkContent::Resource(resource) => match &**resource {
                TagResourceChunk::Exploded { exploded, struct_data, .. } => {
                    visit(path, exploded);
                    each_payload(struct_data, path, visit);
                }
                TagResourceChunk::Xsync { payload, .. } => visit(path, payload),
                TagResourceChunk::Null => {}
            },
            TagSubChunkContent::EmptyBlock { .. }
            | TagSubChunkContent::TagReference(_)
            | TagSubChunkContent::StringId(_)
            | TagSubChunkContent::OldStringId(_)
            | TagSubChunkContent::ApiInterop(_)
            | TagSubChunkContent::EmptyPlaceholder => {}
        }
        path.pop();
    }
}

/// The payload `path` leads to from `element`: the same one in every reading of
/// the same version of the tag.
fn payload_at<'t>(element: &'t TagStructData, path: &[Step]) -> Option<&'t TagPayload> {
    let (step, rest) = path.split_first()?;
    let entry = element.sub_chunks.iter().find(|entry| entry.field_index == Some(step.field))?;
    match &entry.content {
        TagSubChunkContent::Struct(nested) => payload_at(nested, rest),
        TagSubChunkContent::Array(elements) => payload_at(elements.get(step.row as usize)?, rest),
        TagSubChunkContent::Block(block) if rest.is_empty() => Some(&block.raw_data),
        TagSubChunkContent::Block(block) => payload_at(block.elements.get(step.row as usize)?, rest),
        TagSubChunkContent::Data(payload) => rest.is_empty().then_some(payload),
        TagSubChunkContent::Resource(resource) => match &**resource {
            TagResourceChunk::Exploded { exploded, .. } if rest.is_empty() => Some(exploded),
            TagResourceChunk::Exploded { struct_data, .. } => payload_at(struct_data, rest),
            TagResourceChunk::Xsync { payload, .. } => rest.is_empty().then_some(payload),
            TagResourceChunk::Null => None,
        },
        TagSubChunkContent::EmptyBlock { .. }
        | TagSubChunkContent::TagReference(_)
        | TagSubChunkContent::StringId(_)
        | TagSubChunkContent::OldStringId(_)
        | TagSubChunkContent::ApiInterop(_)
        | TagSubChunkContent::EmptyPlaceholder => None,
    }
}

/// Which tag, and which state of it.
#[derive(Debug)]
struct Home {
    store: StoreId,
    tag: TagFileName,
    version: TagVersion,
}

/// Where a payload is: cheap to clone, holds no tag, may be kept in a runtime
/// form. [`TagStore::read_data`] gives the bytes for as long as the tag is
/// still the version they were found in.
///
/// A payload of a few kilobytes, and one of a tag that came from no store, is
/// noted by its bytes.
#[derive(Clone, Debug)]
pub struct TagDataAt {
    place: Place,
    /// Which bytes of the payload.
    range: Range<usize>,
}

#[derive(Clone, Debug)]
enum Place {
    /// The bytes themselves, as they were in `home`; `None` for a tag that came
    /// from no store.
    Held { home: Option<Arc<Home>>, bytes: TagBytes },
    InTag {
        home: Arc<Home>,
        path: Option<PayloadPath>,
        /// Where in the tag's file the payload starts, if its bytes can be read
        /// from there.
        in_file: Option<u64>,
    },
}

impl TagDataAt {
    fn of(payload: &TagPayload, origin: Option<&TagOrigin>) -> Option<Self> {
        if payload.is_empty() {
            return None;
        }
        let place = match origin {
            Some(origin) => origin.place_of(payload)?,
            None => Place::Held { home: None, bytes: payload_bytes(payload)? },
        };
        Some(Self { place, range: 0..payload.len() })
    }

    pub fn len(&self) -> usize {
        self.range.len()
    }

    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }

    /// The tag it is in, to name it in a message. `None` for a tag that came
    /// from no store.
    pub fn tag(&self) -> Option<&TagFileName> {
        match &self.place {
            Place::Held { home, .. } => home.as_deref().map(|home| &home.tag),
            Place::InTag { home, .. } => Some(&home.tag),
        }
    }

    /// A part of it (one mip, one clip). What `range` asks for past the end is
    /// not in it: the length tells.
    pub fn part(&self, range: Range<usize>) -> TagDataAt {
        let end = range.end.min(self.len());
        let start = range.start.min(end);
        TagDataAt { place: self.place.clone(), range: self.range.start + start..self.range.start + end }
    }
}

impl TagField<'_> {
    /// The place of this data field's bytes, or of a resource's
    /// ([`TagResource::exploded_payload`](crate::tag_files::tag_groups::TagResource::exploded_payload)).
    /// `None`: another field, or an empty one.
    pub fn data_at(&self) -> Option<TagDataAt> {
        TagDataAt::of(field_payload(self)?, self.origin)
    }

    /// The bytes without copying them, when they are read: `None` on a payload
    /// that a skim passed over, for which [`Self::data_at`] is the way. (Up to
    /// 16 KB a tag has bytes of its own; those are copied.)
    pub fn data_shared(&self) -> Option<TagBytes> {
        payload_bytes(field_payload(self)?)
    }
}

fn field_payload<'t>(field: &TagField<'t>) -> Option<&'t TagPayload> {
    match field.sub_chunk()? {
        TagSubChunkContent::Data(payload) => Some(payload),
        TagSubChunkContent::Resource(resource) => match &**resource {
            TagResourceChunk::Exploded { exploded, .. } => Some(exploded),
            TagResourceChunk::Xsync { payload, .. } => Some(payload),
            TagResourceChunk::Null => None,
        },
        TagSubChunkContent::Struct(_)
        | TagSubChunkContent::Block(_)
        | TagSubChunkContent::EmptyBlock { .. }
        | TagSubChunkContent::Array(_)
        | TagSubChunkContent::TagReference(_)
        | TagSubChunkContent::StringId(_)
        | TagSubChunkContent::OldStringId(_)
        | TagSubChunkContent::ApiInterop(_)
        | TagSubChunkContent::EmptyPlaceholder => None,
    }
}

impl TagBlock<'_> {
    /// The place of the rows' bytes, one row after the other. `None` for a
    /// block without rows.
    pub fn data_at(&self) -> Option<TagDataAt> {
        TagDataAt::of(&self.block_data?.raw_data, self.origin)
    }

    /// False: a payload that a skim passed over. [`Self::len`] is right all the
    /// same; the rows read as empty.
    pub fn is_read(&self) -> bool {
        self.block_data.is_none_or(|block| block.raw_data.is_read())
    }

    /// [`Self::column`] over the rows' bytes read later with
    /// [`Self::data_at`].
    pub fn column_over<'b>(&self, plan: &ReadPlan, field: usize, bytes: &'b [u8]) -> Option<Column<'b>> {
        let block = self.block_data?;
        Column::over(self.layout, block, bytes, plan, field)
    }
}

impl TagView {
    /// Look around in a tag without reading its big payloads. Pins and records
    /// the version like [`Self::load`].
    pub fn skim(&self, tag: &TagFileName) -> Result<TagSkim, TagLoadError> {
        if self.is_cancelled() {
            return Err(TagLoadError::Cancelled);
        }
        if tag.name.is_empty() {
            return Err(TagLoadError::NoReference);
        }
        let version = self.version(tag);
        let key = TagKey::of(self.store().id(), tag);
        if let Some(error) = self.read_failure(&key) {
            return Err(error);
        }
        let whole = match version {
            TagVersion::Missing => return Err(TagLoadError::not_found(tag)),
            TagVersion::Document { .. } => true,
            // A disk that gives no version: a payload read later could be
            // another state's, so all of the tag is read now.
            TagVersion::File(_) | TagVersion::Packed(_) => !version.is_known(),
        };
        if whole {
            return Ok(TagSkim::of_handle(tag, self.load(tag)?));
        }
        if let Some(handle) = self.held(tag) {
            return Ok(TagSkim::of_handle(tag, handle));
        }
        let backend = self.store().backend();
        let read = match std::panic::catch_unwind(AssertUnwindSafe(|| backend.skim_from_backend(tag))) {
            Ok(result) => result.map_err(|error| TagLoadError::of_store(tag, &error)),
            Err(panic) => Err(TagLoadError::of_panic(tag, &*panic)),
        };
        if self.is_cancelled() {
            return Err(TagLoadError::Cancelled);
        }
        // Asked after the read: a file that was replaced meanwhile may have
        // given parts of both. If it is another one, that also explains why it
        // could not be read.
        if !backend.tag_version(tag).same(&version) {
            return Err(TagLoadError::changed(tag));
        }
        let file = read.map_err(|error| self.record_read_failure(&key, tag, &version, error))?;
        if let Some(error) = self.read_failure(&key) {
            return Err(error);
        }
        Ok(TagSkim::of_file(tag, key, version, file, backend.supports_direct_ranges()))
    }
}

impl TagStore {
    /// The bytes, if the tag is still the version they were found in; else
    /// `Err(Changed)`: the holder is about to be told and rebuilt, so it keeps
    /// what it has. The version is checked before and after the read. Any
    /// thread, also long after the job ended.
    pub fn read_data(&self, at: &TagDataAt) -> Result<TagBytes, TagLoadError> {
        match &at.place {
            Place::Held { home, bytes } => {
                if let Some(home) = home {
                    self.check_unchanged(home)?;
                }
                let bytes = bytes.part(at.range.clone());
                Ok(bytes.map_or_else(|| TagBytes::of(Vec::new()), TagBytes::detached))
            }
            Place::InTag { home, path, in_file } => {
                self.check_unchanged(home)?;
                let bytes = self.read_payload(home, path.as_deref(), *in_file, at.range.clone());
                self.check_unchanged(home)?;
                let bytes = bytes?;
                if bytes.len() != at.len() {
                    return Err(TagLoadError::changed(&home.tag));
                }
                Ok(bytes)
            }
        }
    }

    fn check_unchanged(&self, home: &Home) -> Result<(), TagLoadError> {
        if self.id() == home.store && (!home.version.is_known() || self.version(&home.tag).same(&home.version)) {
            Ok(())
        } else {
            Err(TagLoadError::changed(&home.tag))
        }
    }

    /// `range` of the payload that `path` leads to, from the tag's file where
    /// the store reads parts of files, else out of the tag.
    fn read_payload(
        &self,
        home: &Home,
        path: Option<&[Step]>,
        in_file: Option<u64>,
        range: Range<usize>,
    ) -> Result<TagBytes, TagLoadError> {
        let changed = || TagLoadError::changed(&home.tag);
        let start = match in_file {
            Some(start) => start,
            // The tag was whole when the place was noted. It is still at hand,
            // or a look around in its file says where the payload is.
            None => {
                let path = path.ok_or_else(changed)?;
                let skim = self.view().skim(&home.tag)?;
                if !skim.version().same(&home.version) {
                    return Err(changed());
                }
                let payload = root_element(&skim.0.origin.tag).and_then(|root| payload_at(root, path));
                let payload = payload.ok_or_else(changed)?;
                match payload {
                    TagPayload::Passed { at, .. } => *at,
                    read => return part_of(read, range).ok_or_else(changed),
                }
            }
        };
        let wanted = start + range.start as u64..start + range.end as u64;
        if let Some(read) = self.backend().read_range(&home.tag, &home.version, wanted) {
            return read.map_err(|error| TagLoadError::of_store(&home.tag, &error));
        }
        let path = path.ok_or_else(changed)?;
        let handle = self.view().load_as(&home.tag, &home.version)?;
        root_element(&handle.tag)
            .and_then(|root| payload_at(root, path))
            .and_then(|payload| part_of(payload, range))
            .ok_or_else(changed)
    }
}

/// `range` of a payload that is read, without the rest of its buffer.
fn part_of(payload: &TagPayload, range: Range<usize>) -> Option<TagBytes> {
    match payload.shared() {
        Some(bytes) => bytes.part(range).map(TagBytes::detached),
        None => payload.as_slice().get(range).map(|bytes| TagBytes::of(bytes.to_vec())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::Endian;
    use crate::tag_files::tag_fields::TagFieldData;

    /// Every payload of `tag`, with the way to it.
    fn payloads(tag: &TagFile) -> Vec<(Vec<Step>, TagPayload)> {
        let mut found = Vec::new();
        let root = root_element(tag).expect("a root element");
        each_payload(root, &mut Vec::new(), &mut |path, payload| found.push((path.to_vec(), payload.clone())));
        found
    }

    /// Whatever a skim of `bytes` passes over is where it says, and is found by
    /// the same way in the tag that was read whole. Gives how many it passed
    /// over.
    fn check(bytes: &[u8]) -> usize {
        let skim = SkimmedFile::read(std::io::Cursor::new(bytes)).expect("the file is skimmed");
        let whole = TagFile::read_from_bytes(bytes).expect("the file is read");
        let left = SkimmedFile::without_payloads(whole.clone());

        let root = root_element(&whole).expect("a root element");
        let of_skim = payloads(&skim.tag);
        assert_eq!(of_skim.len(), payloads(&whole).len());
        for (path, payload) in &of_skim {
            let read = payload_at(root, path).expect("the same way");
            assert_eq!(payload.len(), read.len());
            match payload {
                TagPayload::Passed { at, len } => {
                    let at = *at as usize;
                    assert!(*len as usize > TagSkim::PAYLOAD);
                    assert_eq!(&bytes[at..at + *len as usize], read.as_slice());
                }
                TagPayload::Own(_) | TagPayload::Shared(_) => assert_eq!(payload.as_slice(), read.as_slice()),
            }
        }

        let passed = |tag: &TagFile| {
            let payloads = payloads(tag);
            payloads.iter().filter(|(_, payload)| !payload.is_read()).count()
        };
        assert_eq!(passed(&skim.tag), passed(&left.tag), "read from the whole file or around the payloads");
        passed(&skim.tag)
    }

    #[test]
    fn direct_loose_ranges_need_no_tree_of_fallback_paths() {
        let schema = crate::test_kits::definition("halo3_mcc/bitmap.json");
        let mut tag = TagFile::new(&schema).unwrap();
        tag.root_mut().field_mut("processed pixel data").unwrap()
            .set(TagFieldData::Data(vec![42; TagSkim::PAYLOAD + 1])).unwrap();
        let name = TagFileName::new(u32::from_be_bytes(*b"bitm"), "bitmap", "example");
        let key = TagKey::of(crate::StoreId::of(&schema, None, None), &name);
        let bytes = tag.write_to_bytes().unwrap();
        let version = TagVersion::File(crate::tag_files::tag_files_sync::TagFileStamp::of_file(&schema).unwrap());
        for direct in [false, true] {
            let file = SkimmedFile::read(std::io::Cursor::new(&bytes)).unwrap();
            let skim = TagSkim::of_file(&name, key.clone(), version.clone(), file, direct);
            let data = skim.root().field("processed pixel data").unwrap().data_at().unwrap();
            let Place::InTag { path, in_file: Some(offset), .. } = data.place else { panic!("expected file range") };
            assert_eq!(path.is_none(), direct);
            assert_eq!(skim.0.origin.paths.get().is_none(), direct);
            assert_eq!(bytes[offset as usize], 42);
        }
    }

    #[test]
    fn a_skim_passes_over_the_data_of_a_bitmap_and_reads_the_rest() {
        let mut tag =
            TagFile::new(crate::test_kits::definition("halo3_mcc/bitmap.json")).expect("the Halo 3 bitmap schema");
        let ramp = |len: usize| TagFieldData::Data((0..len).map(|i| (i / 3) as u8).collect());
        let mut root = tag.root_mut();
        for (field, len) in [
            ("source data", TagSkim::PAYLOAD),
            ("processed pixel data", TagSkim::PAYLOAD + 1),
            ("xenon processed pixel data", 40),
        ] {
            root.field_path_mut(field).expect("the field").set(ramp(len)).expect("the data is set");
        }
        root.field_path_mut("bitmaps").expect("the field").as_block_mut().expect("a block").add_element();
        assert_eq!(check(&tag.write_to_bytes().expect("the tag writes")), 1);
    }

    /// The images of a bitmap are rows of numbers alone, and enough of them are
    /// more bytes than a payload may have.
    #[test]
    fn a_skim_reads_every_image_of_a_bitmap() {
        let mut tag =
            TagFile::new(crate::test_kits::definition("halo3_mcc/bitmap.json")).expect("the Halo 3 bitmap schema");
        let mut root = tag.root_mut();
        root.field_path_mut("processed pixel data").expect("the field")
            .set(TagFieldData::Data(vec![7; TagSkim::PAYLOAD + 1])).expect("the data is set");
        let mut field = root.field_path_mut("bitmaps").expect("the field");
        let mut images = field.as_block_mut().expect("a block");
        for _ in 0..3000 {
            images.add_element();
        }
        let bytes = tag.write_to_bytes().expect("the tag writes");
        assert_eq!(check(&bytes), 1, "the pixels alone");
        let skim = SkimmedFile::read(std::io::Cursor::new(&bytes)).expect("the file is skimmed");
        let images = skim.tag.root().field_path("bitmaps").and_then(|field| field.as_block()).expect("a block");
        let row = images.block_data.expect("the rows").raw_data.len() / images.len();
        assert!(images.is_read() && images.len() * row > TagSkim::PAYLOAD, "{} rows of {row}", images.len());
    }

    /// A block without elements of the root, whose rows are plain or not, gets
    /// `rows` of them.
    fn structure_with_rows(plain: bool, rows: usize) -> Vec<u8> {
        let mut tag = TagFile::new(crate::test_kits::definition("halo3_mcc/scenario_structure_bsp.json"))
            .expect("the Halo 3 bsp schema");
        let stream = tag.main_stream_mut();
        let layout = Arc::clone(&stream.layout);
        let struct_of = |block_index: u32| layout.block_layouts[block_index as usize].struct_index as usize;
        let content = stream.data.elements[0]
            .sub_chunks
            .iter_mut()
            .map(|entry| &mut entry.content)
            .find(|content| {
                let TagSubChunkContent::EmptyBlock { block_index, .. } = content else { return false };
                let index = struct_of(*block_index);
                holds_only_plain_values(&layout, index) == plain && layout.struct_layouts[index].size >= 4
            })
            .expect("a block of that kind");
        let TagSubChunkContent::EmptyBlock { block_index, flags } = *content else { unreachable!("found as one") };
        let index = struct_of(block_index);
        let size = layout.struct_layouts[index].size;
        *content = TagSubChunkContent::Block(Arc::new(TagBlockData {
            block_index,
            flags,
            raw_data: TagPayload::Own((0..rows * size).map(|i| (i / 5) as u8).collect()),
            endian: Endian::Le,
            elements: TagBlockElements::repeat(TagStructData::new_default(&layout, index, Endian::Le), rows),
            classic: None,
        }));
        tag.write_to_bytes().expect("the tag writes")
    }

    #[test]
    fn a_skim_passes_over_plain_rows_and_reads_rows_with_more_in_them() {
        assert_eq!(check(&structure_with_rows(true, TagSkim::PAYLOAD)), 1);
        assert_eq!(check(&structure_with_rows(false, TagSkim::PAYLOAD / 4)), 0);
    }

    #[test]
    fn a_place_is_cut_to_what_there_is() {
        let at = TagDataAt { place: Place::Held { home: None, bytes: TagBytes::of(vec![0; 10]) }, range: 0..10 };
        let part = at.part(4..8);
        assert_eq!((part.len(), part.part(1..3).range), (4, 5..7));
        assert_eq!((at.part(8..20).len(), part.part(9..12).len()), (2, 0));
    }
}
