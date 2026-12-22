//! What a tag file looked like when it was read, and whether it still looks
//! that way: the tools' `tag_files_sync` (reach-tool_faux
//! `tag_files_sync_pc.h`: a loaded tag is marked when its file's checksum or
//! read-only state changes; the store's `tag_file_checksum` and
//! `tag_file_get_last_modification_date` slots, `tag_files.h:28`).
//!
//! A tag read once and kept (the instance table, an editor's open document)
//! would otherwise miss a file replaced behind it (Explorer, Tool, another
//! editor) until a save rolled it back. The check compares against what was
//! read rather than asking whether the file is newer: an Explorer copy keeps
//! the original modified time, so a replacement can look older than the tag
//! it replaced.

use std::fs::Metadata;
use std::hash::Hasher;
use std::io::ErrorKind;
use std::path::Path;
use std::time::SystemTime;

/// A tag file as it was when it was read (or written).
///
/// The default is the empty stamp ([`Self::unknown`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TagFileStamp {
    size: u64,
    modified: Option<SystemTime>,
    /// A hash of the bytes, when they were to hand. A file whose size or time
    /// moved but whose bytes did not (a touch, a copy of the same file over
    /// itself) is then not a change. A stamp by metadata alone counts any
    /// later change to it.
    hash: Option<u64>,
}

/// What a file is now, against a [`TagFileStamp`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TagFileCheck {
    /// Looks as it did.
    Same,
    /// The metadata moved but the bytes are the same: keep the document and
    /// remember the file as it is now, so the next check is quick.
    Restamped(TagFileStamp),
    /// The bytes are different. Holds the file as it is now, so a user who
    /// keeps their own edits can take it as the version they are replacing.
    Changed(TagFileStamp),
    /// Nothing is at the path.
    Missing,
    /// The file is there but could not be read (locked mid-write, say).
    /// Nothing is decided; the next check looks again.
    Unreadable(String),
}

impl TagFileStamp {
    /// The file as `metadata` describes it, holding `bytes`. Take the
    /// metadata before reading: if the file changes in between, the bytes are
    /// the newer ones and the next check finds the same bytes again.
    pub fn of(metadata: &Metadata, bytes: &[u8]) -> Self {
        Self { size: metadata.len(), modified: metadata.modified().ok(), hash: Some(hash_bytes(bytes)) }
    }

    /// The empty stamp: what a disk that did not answer says about a file. It
    /// has neither a hash nor a time, so it is the same content as nothing
    /// ([`Self::same_content`]), itself included.
    pub const fn unknown() -> Self {
        Self { size: 0, modified: None, hash: None }
    }

    /// The file at `path` by its metadata alone.
    pub fn of_file(path: &Path) -> std::io::Result<Self> {
        let metadata = std::fs::metadata(path)?;
        Ok(Self { size: metadata.len(), modified: metadata.modified().ok(), hash: None })
    }

    /// The file's size in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Whether both stand for the same bytes: by the hashes where both are
    /// known, else by the size and a known modified time.
    pub fn same_content(&self, other: &Self) -> bool {
        self.size == other.size
            && match (self.hash, other.hash) {
                (Some(own), Some(others)) => own == others,
                (Some(_), None) | (None, Some(_)) | (None, None) => {
                    self.modified.is_some() && self.modified == other.modified
                }
            }
    }

    /// Whether the file at `path` holds the bytes this was taken of, by
    /// reading them: its size and time are not trusted. `false` without a
    /// hash to compare, and for a file that cannot be read.
    pub(crate) fn holds_bytes_of(&self, path: &Path) -> bool {
        self.hash.is_some_and(|hash| {
            std::fs::metadata(path).is_ok_and(|metadata| metadata.len() == self.size)
                && std::fs::read(path).is_ok_and(|bytes| hash_bytes(&bytes) == hash)
        })
    }

    /// This stamp for a file found to hold the same bytes, with the time the
    /// file has now.
    pub(crate) fn at_time_of(&self, now: &Self) -> Self {
        Self { modified: now.modified, ..*self }
    }

    fn same_metadata(&self, metadata: &Metadata) -> bool {
        self.modified.is_some() && self.size == metadata.len() && self.modified == metadata.modified().ok()
    }

    /// Whether the file at `path` still matches. Reads the file only when its
    /// metadata moved and there is a hash to compare.
    pub fn check(&self, path: &Path) -> TagFileCheck {
        let metadata = match std::fs::metadata(path) {
            Ok(metadata) if metadata.is_file() => metadata,
            Ok(_) => return TagFileCheck::Missing,
            Err(error) if error.kind() == ErrorKind::NotFound => return TagFileCheck::Missing,
            Err(error) => return TagFileCheck::Unreadable(error.to_string()),
        };
        if self.same_metadata(&metadata) {
            return TagFileCheck::Same;
        }
        let Some(hash) = self.hash else {
            return TagFileCheck::Changed(Self { size: metadata.len(), modified: metadata.modified().ok(), hash: None });
        };
        match std::fs::read(path) {
            Ok(bytes) if hash_bytes(&bytes) == hash => TagFileCheck::Restamped(Self::of(&metadata, &bytes)),
            Ok(bytes) => TagFileCheck::Changed(Self::of(&metadata, &bytes)),
            Err(error) if error.kind() == ErrorKind::NotFound => TagFileCheck::Missing,
            Err(error) => TagFileCheck::Unreadable(error.to_string()),
        }
    }
}

/// Stable within one run, which is all a stamp needs: stamps never outlive
/// the process.
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    hasher.write(bytes);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::Duration;

    fn stamp_of(path: &Path) -> TagFileStamp {
        let metadata = fs::metadata(path).unwrap();
        TagFileStamp::of(&metadata, &fs::read(path).unwrap())
    }

    fn set_modified(path: &Path, time: SystemTime) {
        fs::File::options().write(true).open(path).unwrap().set_modified(time).unwrap();
    }

    #[test]
    fn an_untouched_file_is_the_same() {
        let dir = crate::test_kits::TempDir::new("disk-stamp-same");
        let path = dir.join("a.tag");
        fs::write(&path, b"one").unwrap();
        assert_eq!(stamp_of(&path).check(&path), TagFileCheck::Same);
    }

    /// An Explorer copy keeps the source's modified time, so the replacement
    /// can be older than the tag it replaced. It is still a change.
    #[test]
    fn a_replacement_with_an_older_time_is_a_change() {
        let dir = crate::test_kits::TempDir::new("disk-stamp-older");
        let path = dir.join("a.tag");
        fs::write(&path, b"one").unwrap();
        let stamp = stamp_of(&path);
        fs::write(&path, b"two").unwrap();
        set_modified(&path, SystemTime::now() - Duration::from_secs(86_400 * 365));
        let TagFileCheck::Changed(now) = stamp.check(&path) else {
            panic!("a replacement is a change");
        };
        assert_eq!(now.check(&path), TagFileCheck::Same, "the change carries the file as it is now");
    }

    #[test]
    fn a_touched_file_with_the_same_bytes_is_restamped_not_changed() {
        let dir = crate::test_kits::TempDir::new("disk-stamp-touch");
        let path = dir.join("a.tag");
        fs::write(&path, b"one").unwrap();
        let stamp = stamp_of(&path);
        set_modified(&path, SystemTime::now() + Duration::from_secs(60));
        let TagFileCheck::Restamped(fresh) = stamp.check(&path) else {
            panic!("the same bytes under a new time should restamp");
        };
        assert_eq!(fresh.check(&path), TagFileCheck::Same);
    }

    /// By the bytes when both were read, by size and time else; the empty
    /// stamp is the same as nothing.
    #[test]
    fn stamps_are_the_same_by_hash_or_by_time() {
        let dir = crate::test_kits::TempDir::new("disk-stamp-same-content");
        let path = dir.join("a.tag");
        fs::write(&path, b"one").unwrap();
        let read = stamp_of(&path);
        assert!(read.same_content(&TagFileStamp::of_file(&path).unwrap()), "one time, one size");
        set_modified(&path, SystemTime::now() + Duration::from_secs(60));
        assert!(read.same_content(&stamp_of(&path)), "the same bytes under another time");
        assert!(!read.same_content(&TagFileStamp::of_file(&path).unwrap()), "another time and no hash to ask");
        assert!(read.holds_bytes_of(&path));
        fs::write(&path, b"two").unwrap();
        assert!(!read.same_content(&stamp_of(&path)));
        assert!(!read.holds_bytes_of(&path));
        assert!(!TagFileStamp::unknown().same_content(&TagFileStamp::unknown()));
    }

    #[test]
    fn a_deleted_file_is_missing() {
        let dir = crate::test_kits::TempDir::new("disk-stamp-missing");
        let path = dir.join("a.tag");
        fs::write(&path, b"one").unwrap();
        let stamp = stamp_of(&path);
        fs::remove_file(&path).unwrap();
        assert_eq!(stamp.check(&path), TagFileCheck::Missing);
    }

    /// Where only the metadata is known, a later write of the same size is
    /// still caught by its time.
    #[test]
    fn a_stamp_without_a_hash_counts_any_metadata_change() {
        let dir = crate::test_kits::TempDir::new("disk-stamp-saved");
        let path = dir.join("a.tag");
        fs::write(&path, b"one").unwrap();
        let stamp = TagFileStamp::of_file(&path).unwrap();
        assert_eq!(stamp.check(&path), TagFileCheck::Same);
        set_modified(&path, SystemTime::now() + Duration::from_secs(60));
        assert!(matches!(stamp.check(&path), TagFileCheck::Changed(_)));
    }
}
