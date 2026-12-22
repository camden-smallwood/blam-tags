//! The picture an effect draws with, by name.

use blam_tags_definitions::runtime::TagReference;

/// One picture of a `bitmap` tag. `None` in an `Option<TagImage>`: the
/// reference is empty, and what draws it draws nothing (or the game's default,
/// where the game has one); a `bitmap` that is named but missing stays `Some`,
/// so that whoever loads it can say so.
#[derive(Debug, Clone, PartialEq)]
pub struct TagImage {
    pub bitmap: TagReference,
    /// Which of the tag's `bitmaps`.
    pub image: u32,
}
