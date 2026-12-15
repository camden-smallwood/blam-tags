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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

    /// The file at `path` with the hash of its bytes, read back: what a save
    /// just wrote. A saved tag stamped by metadata alone took every later
    /// touch that kept its bytes for a change, and reloaded the clean tag,
    /// undo history and all.
    pub fn of_written(path: &Path) -> std::io::Result<Self> {
        let metadata = std::fs::metadata(path)?;
        let bytes = std::fs::read(path)?;
        Ok(Self::of(&metadata, &bytes))
    }

    /// The file at `path` by its metadata alone.
    pub fn of_file(path: &Path) -> std::io::Result<Self> {
        let metadata = std::fs::metadata(path)?;
        Ok(Self { size: metadata.len(), modified: metadata.modified().ok(), hash: None })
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

    /// A saved file touched with the same bytes is restamped, as a freshly
    /// read one is.
    #[test]
    fn a_saved_file_touched_with_the_same_bytes_is_restamped() {
        let dir = crate::test_kits::TempDir::new("disk-stamp-saved-touch");
        let path = dir.join("a.tag");
        fs::write(&path, b"one").unwrap();
        let stamp = TagFileStamp::of_written(&path).unwrap();
        set_modified(&path, SystemTime::now() + Duration::from_secs(60));
        assert!(matches!(stamp.check(&path), TagFileCheck::Restamped(_)), "{:?}", stamp.check(&path));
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

    /// After a save only the metadata is known, so a later write of the same
    /// size is still caught by its time.
    #[test]
    fn a_saved_stamp_counts_any_metadata_change() {
        let dir = crate::test_kits::TempDir::new("disk-stamp-saved");
        let path = dir.join("a.tag");
        fs::write(&path, b"one").unwrap();
        let stamp = TagFileStamp::of_file(&path).unwrap();
        assert_eq!(stamp.check(&path), TagFileCheck::Same);
        set_modified(&path, SystemTime::now() + Duration::from_secs(60));
        assert!(matches!(stamp.check(&path), TagFileCheck::Changed(_)));
    }
}
