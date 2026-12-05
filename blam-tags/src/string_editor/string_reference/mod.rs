//! A resolved string-reference list: separate existence from lookup availability.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StringReferenceSource {
    pub group_tag: u32,
    /// Tag path without an extension, suitable for a reference/Open action.
    pub path: String,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StringReferenceEntry {
    pub id: String,
    /// Preview language text, if present. Its absence does not invalidate the ID.
    pub preview: Option<String>,
}
/// One source's contiguous entries, retaining previews for IDs shared by lists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StringReferenceGroup {
    pub source: StringReferenceSource,
    pub entries: std::ops::Range<usize>,
    pub unavailable: Option<String>,
}
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StringReferenceList {
    pub source: Option<StringReferenceSource>,
    pub entries: Vec<StringReferenceEntry>,
    /// Present for a collection of lists. Order follows the configured references;
    /// entries are sorted within each source, and duplicate IDs retain each preview.
    pub groups: Vec<StringReferenceGroup>,
    /// None means lookup succeeded, including when the source list is empty.
    pub unavailable: Option<String>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StringReferenceValidation {
    Valid,
    Missing,
    Unavailable,
}
impl StringReferenceList {
    pub fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            unavailable: Some(reason.into()),
            ..Default::default()
        }
    }
    /// Compare exact stored IDs. Blank is the unset value. A failed lookup is
    /// never evidence that a nonempty ID is missing; a known empty list is.
    pub fn validate(&self, id: &str) -> StringReferenceValidation {
        if id.is_empty() || self.entries.iter().any(|entry| entry.id == id) {
            StringReferenceValidation::Valid
        } else if self.unavailable.is_some() {
            StringReferenceValidation::Unavailable
        } else {
            StringReferenceValidation::Missing
        }
    }
}

#[cfg(test)]
mod tests;
