//! The bytes a tag's tree carries: the contents of data fields, of resources
//! and of blocks.
//!
//! Most of a big tag is a few long runs of bytes (vertex rows, pixels, clips).
//! A tag is read from one buffer that holds the whole file, and the long runs
//! stay where they are: the tree points into the buffer ([`TagBytes`]) and
//! copies only what is short, so that a few bytes never keep a file alive. An
//! edit copies the run it writes to, once, and leaves every other tag that
//! points at the same buffer as it was.

use std::ops::{Deref, Range};
use std::sync::Arc;

/// Shared bytes, read as `[u8]`: a whole buffer or a part of one. Cloning is
/// one count.
///
/// A part keeps the whole buffer alive, which for a payload taken out of a tag
/// may be the file the tag was read from; [`Self::detached`] lets go of it.
///
/// Start and length are 32 bits, which keeps the entries of a tag's tree at 48
/// bytes. No tag file reaches 4 GB; one that does is refused where it is read
/// ([`TagStream::read`](crate::tag_files::tag_group_stream_runtime::TagStream::read)).
#[derive(Clone)]
pub struct TagBytes {
    buffer: Arc<Buffer>,
    start: u32,
    len: u32,
}

enum Buffer {
    Owned {
        bytes: Vec<u8>,
        /// Nonzero only for a payload read by itself at this file offset.
        at: u64,
    },
    Shared(Arc<Vec<u8>>),
}

impl Buffer {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Owned { bytes, .. } => bytes,
            Self::Shared(bytes) => bytes,
        }
    }

    fn into_vec(self) -> Vec<u8> {
        match self {
            Self::Owned { bytes, .. } => bytes,
            Self::Shared(bytes) => Arc::unwrap_or_clone(bytes),
        }
    }
}

/// The buffer of a complete file, before the reader checks its size and
/// starts taking slices. The source backend can dispatch either input
/// ownership through the same format and layout selection.
#[doc(hidden)]
pub struct TagFileInput(Buffer);

impl From<Vec<u8>> for TagFileInput {
    fn from(bytes: Vec<u8>) -> Self {
        Self(Buffer::Owned { bytes, at: 0 })
    }
}

impl From<Arc<Vec<u8>>> for TagFileInput {
    fn from(bytes: Arc<Vec<u8>>) -> Self {
        Self(Buffer::Shared(bytes))
    }
}

impl AsRef<[u8]> for TagFileInput {
    fn as_ref(&self) -> &[u8] {
        self.0.bytes()
    }
}

impl TagFileInput {
    pub(crate) fn into_bytes(self) -> TagBytes {
        TagBytes::from_buffer(self.0)
    }
}

impl TagBytes {
    /// The bytes, taken over without a copy. More than 4 GB of them are cut
    /// off at 4 GB.
    pub fn of(bytes: Vec<u8>) -> Self {
        Self::placed(bytes, 0)
    }

    /// Move an independently read range into an owned consumer. A shared
    /// buffer or a slice of a whole tag must only expose the selected bytes.
    pub fn into_vec(self) -> Vec<u8> {
        if self.start == 0 && self.len as usize == self.buffer.bytes().len() {
            return match Arc::try_unwrap(self.buffer) {
                Ok(buffer) => buffer.into_vec(),
                Err(shared) => shared.bytes().to_vec(),
            };
        }
        self.to_vec()
    }

    /// Bytes that lie at `at` in their tag's file.
    pub(crate) fn placed(bytes: Vec<u8>, at: u64) -> Self {
        Self::from_buffer(Buffer::Owned { bytes, at })
    }

    fn from_buffer(buffer: Buffer) -> Self {
        let len = u32::try_from(buffer.bytes().len()).unwrap_or(u32::MAX);
        Self { buffer: Arc::new(buffer), start: 0, len }
    }

    /// A part of these bytes, sharing their buffer. `None` when `range` is not
    /// within them.
    pub fn part(&self, range: Range<usize>) -> Option<TagBytes> {
        if range.start > range.end || range.end > self.len() {
            return None;
        }
        // Both fit: they are within `len`, and `start + len` was within a
        // buffer cut at `u32::MAX`.
        Some(Self {
            buffer: Arc::clone(&self.buffer),
            start: self.start + range.start as u32,
            len: (range.end - range.start) as u32,
        })
    }

    /// The same bytes without the rest of their buffer: copied out when they
    /// are less than half of it, else as they are. For whoever keeps a small
    /// part for long.
    pub fn detached(self) -> TagBytes {
        if self.len() < self.buffer.bytes().len() / 2 {
            return Self::placed(self.to_vec(), self.at());
        }
        self
    }

    /// Where the first byte lies in the tag's file.
    pub(crate) fn at(&self) -> u64 {
        let base = match self.buffer.as_ref() {
            Buffer::Owned { at, .. } => *at,
            Buffer::Shared(_) => 0,
        };
        base + u64::from(self.start)
    }

    /// The buffer these bytes are part of, for counting it once: its address
    /// and the bytes it takes.
    pub(crate) fn buffer(&self) -> (usize, usize) {
        match self.buffer.as_ref() {
            Buffer::Owned { bytes, .. } => (Arc::as_ptr(&self.buffer) as usize, size_of::<Buffer>() + bytes.capacity()),
            Buffer::Shared(bytes) => (
                Arc::as_ptr(bytes) as usize,
                size_of::<Buffer>() + size_of::<Vec<u8>>() + bytes.capacity(),
            ),
        }
    }
}

impl Deref for TagBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        let start = self.start as usize;
        &self.buffer.bytes()[start..start + self.len as usize]
    }
}

impl AsRef<[u8]> for TagBytes {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl std::fmt::Debug for TagBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TagBytes({} bytes)", self.len)
    }
}

/// One run of bytes in a tag's tree
/// ([`TagSubChunkContent::Data`](crate::tag_files::tag_data::TagSubChunkContent::Data)
/// and its like). Whoever only reads a tag gets the bytes as slices from
/// [`crate::tag_files::tag_groups`]; this is for those that build a tree.
#[derive(Clone, Debug)]
pub enum TagPayload {
    /// Bytes of its own: short ones, and whatever was made or edited here.
    Own(Vec<u8>),
    /// Where the tag's file has them.
    Shared(TagBytes),
    /// Only in the tree of a skim
    /// ([`TagSkim`](crate::tag_files::tag_skim::TagSkim)): `len` bytes at `at`
    /// in the tag's file, which were not read. Reads as empty; the length is
    /// right.
    Passed { at: u64, len: u32 },
}

impl TagPayload {
    /// Shorter payloads are copied out of the file's bytes.
    pub const SHARE_FROM: usize = 16 * 1024;

    /// The bytes `range` of `file`. A range that is not within the file gives
    /// no bytes; the readers check it before.
    pub fn of_file(file: &TagBytes, range: Range<usize>) -> Self {
        let Some(part) = file.part(range) else {
            return Self::default();
        };
        if part.len() < Self::SHARE_FROM { Self::Own(part.to_vec()) } else { Self::Shared(part) }
    }

    /// The bytes the payload has in the file, read or not.
    pub fn len(&self) -> usize {
        match self {
            Self::Own(bytes) => bytes.len(),
            Self::Shared(bytes) => bytes.len(),
            Self::Passed { len, .. } => *len as usize,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the bytes are here. False only for a payload that a skim passed
    /// over.
    pub fn is_read(&self) -> bool {
        !matches!(self, Self::Passed { .. })
    }

    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Own(bytes) => bytes,
            Self::Shared(bytes) => bytes,
            Self::Passed { .. } => &[],
        }
    }

    /// The bytes to write to, copied out of the file's first if that is where
    /// they are. A skim's tree is never written to; a payload it passed over
    /// would come out empty.
    pub fn to_mut(&mut self) -> &mut Vec<u8> {
        if !matches!(self, Self::Own(_)) {
            *self = Self::Own(self.as_slice().to_vec());
        }
        match self {
            Self::Own(bytes) => bytes,
            Self::Shared(_) | Self::Passed { .. } => unreachable!("made its own above"),
        }
    }

    /// The bytes without a copy, when they are the file's.
    pub fn shared(&self) -> Option<TagBytes> {
        match self {
            Self::Shared(bytes) => Some(bytes.clone()),
            Self::Own(_) | Self::Passed { .. } => None,
        }
    }
}

impl Default for TagPayload {
    fn default() -> Self {
        Self::Own(Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(len: usize) -> TagBytes {
        TagBytes::of((0..len).map(|i| i as u8).collect())
    }

    #[test]
    fn owned_ranges_move_but_shared_slices_stay_independent() {
        let bytes = vec![1, 2, 3, 4];
        let pointer = bytes.as_ptr();
        let moved = TagBytes::placed(bytes, 512).into_vec();
        assert_eq!(pointer, moved.as_ptr());
        let original = TagBytes::of(moved);
        assert_eq!(original.clone().into_vec(), [1, 2, 3, 4]);
        let part = original.part(1..3).unwrap();
        drop(original);
        assert_eq!(part.into_vec(), [2, 3]);
    }

    #[test]
    fn a_part_is_a_part_of_the_part_it_came_from() {
        let part = file(100).part(10..50).expect("within");
        assert_eq!(part.len(), 40);
        let inner = part.part(5..8).expect("within");
        assert_eq!(&*inner, [15, 16, 17]);
        assert_eq!(inner.at(), 15);
        assert!(part.part(5..41).is_none(), "past the part, though within the buffer");
        assert!(part.part(40..40).expect("empty at the end").is_empty());
    }

    #[test]
    fn a_small_part_lets_the_buffer_go_and_keeps_its_place() {
        let whole = file(100);
        let small = whole.part(10..20).expect("within").detached();
        assert_ne!(small.buffer().0, whole.buffer().0);
        assert_eq!((&*small, small.at()), (&whole[10..20], 10));
        let most = whole.part(10..90).expect("within").detached();
        assert_eq!(most.buffer().0, whole.buffer().0, "most of the buffer: nothing to win");
    }

    #[test]
    fn an_edit_copies_the_payload_and_leaves_the_file_alone() {
        let whole = file(3 * TagPayload::SHARE_FROM);
        let mut payload = TagPayload::of_file(&whole, 7..7 + TagPayload::SHARE_FROM);
        let other = payload.clone();
        assert!(payload.shared().is_some());
        payload.to_mut()[0] = 200;
        assert!(payload.shared().is_none());
        assert_eq!((payload.as_slice()[0], other.as_slice()[0], whole[7]), (200, 7, 7));
        assert!(TagPayload::of_file(&whole, 0..TagPayload::SHARE_FROM - 1).shared().is_none(), "short: copied");
    }

    #[test]
    fn a_payload_passed_over_has_its_length_and_no_bytes() {
        let passed = TagPayload::Passed { at: 9, len: 70_000 };
        assert_eq!((passed.len(), passed.as_slice().len(), passed.is_read()), (70_000, 0, false));
    }
}
