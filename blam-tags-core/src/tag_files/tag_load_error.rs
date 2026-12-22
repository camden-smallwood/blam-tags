//! Why a tag was not given, in the words the user reads.

use std::any::Any;
use std::sync::Arc;

use crate::tag_files::{TagFileName, TagFilesError};

/// Why a tag was not given. Its text is what the user reads:
/// `failed to load objects\x\y.weapon: <why>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TagLoadError {
    /// The reference field is empty. Not a problem; callers usually skip it
    /// without a note.
    NoReference,
    /// The game has no group of this name or code.
    UnknownGroup(String),
    /// `file`: `name.extension`, `\` between folders.
    NotFound { file: String },
    /// Open, read or parse failed.
    Unreadable { file: String, why: Arc<str> },
    /// The tag was read, and the asked runtime form cannot be made from it.
    NotUsable { file: String, why: Arc<str> },
    /// The tag is no longer the version asked for
    /// ([`TagView`](crate::tag_files::tag_groups::tag_instances::TagView)).
    Changed { file: String },
    /// Two runtime forms ask for each other. A mistake in our code, reported
    /// instead of a hang.
    Cyclic { file: String },
    /// The job was cancelled. Give up quietly, no note.
    Cancelled,
}

impl TagLoadError {
    /// What a store said of `tag`. The text holds the whole chain of causes,
    /// each after a `: `.
    pub(in crate::tag_files) fn of_store(tag: &TagFileName, error: &TagFilesError) -> Self {
        let file = file_text(tag);
        match error {
            TagFilesError::NotFound(_) => Self::NotFound { file },
            TagFilesError::Unreadable(_) => {
                let mut why = error.to_string();
                let mut cause = std::error::Error::source(error);
                while let Some(next) = cause {
                    why.push_str(": ");
                    why.push_str(&next.to_string());
                    cause = next.source();
                }
                Self::Unreadable { file, why: why.into() }
            }
        }
    }

    /// A panic inside the reading of `tag`, by what it carried.
    pub(in crate::tag_files) fn of_panic(tag: &TagFileName, panic: &(dyn Any + Send)) -> Self {
        let said = panic
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("no message");
        Self::Unreadable { file: file_text(tag), why: format!("the reader panicked: {said}").into() }
    }

    pub(in crate::tag_files) fn not_found(tag: &TagFileName) -> Self {
        Self::NotFound { file: file_text(tag) }
    }

    pub(in crate::tag_files) fn changed(tag: &TagFileName) -> Self {
        Self::Changed { file: file_text(tag) }
    }
}

/// `tag` as the texts name it: `name.extension`, `\` between folders, in the
/// reference's letter case.
pub(in crate::tag_files) fn file_text(tag: &TagFileName) -> String {
    format!("{}.{}", tag.name.replace('/', "\\"), tag.group_name)
}

impl std::fmt::Display for TagLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TagLoadError::NoReference => f.write_str("the tag reference is empty"),
            TagLoadError::UnknownGroup(group) => write!(f, "no tag group `{group}`"),
            TagLoadError::NotFound { file } => write!(f, "failed to load {file}: no such tag"),
            TagLoadError::Unreadable { file, why } | TagLoadError::NotUsable { file, why } => {
                write!(f, "failed to load {file}: {why}")
            }
            TagLoadError::Changed { file } => write!(f, "failed to load {file}: the tag changed meanwhile"),
            TagLoadError::Cyclic { file } => write!(f, "failed to load {file}: it needs itself"),
            TagLoadError::Cancelled => f.write_str("the load was cancelled"),
        }
    }
}

impl std::error::Error for TagLoadError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failure_names_the_tag_and_the_whole_reason() {
        let tag = TagFileName::new(u32::from_be_bytes(*b"weap"), "weapon", "Objects/X");
        assert_eq!(TagLoadError::not_found(&tag).to_string(), r"failed to load Objects\X.weapon: no such tag");
        let store = TagFilesError::Unreadable("bad header".into());
        assert_eq!(
            TagLoadError::of_store(&tag, &store).to_string(),
            r"failed to load Objects\X.weapon: bad header"
        );
        let panic: Box<dyn Any + Send> = Box::new("out of range".to_owned());
        assert_eq!(
            TagLoadError::of_panic(&tag, &*panic).to_string(),
            r"failed to load Objects\X.weapon: the reader panicked: out of range"
        );
    }
}
