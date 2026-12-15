//! What every feature reader is handed: the tag reader, the object's tag,
//! its markers and where they are placed.

use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::tag_files::tag_loader::TagLoader;
use blam_tags::TagFile;

/// What a feature reader reads an object with: the kit (`reader`, a
/// [`TagLoader`] unless the host reads through its own), the object's tag,
/// the owner its features hang on, its markers and where `frame` places
/// each, and the name an attached object goes by (none for the loaded
/// object itself).
pub struct LoadCx<'a, F, R: ?Sized = TagLoader> {
    pub reader: &'a R,
    pub object: &'a TagFile,
    pub owner: u8,
    pub markers: &'a [RenderModelPreviewMarker],
    pub frame: &'a F,
    pub name: Option<&'a str>,
}

impl<F, R: ?Sized> Clone for LoadCx<'_, F, R> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<F, R: ?Sized> Copy for LoadCx<'_, F, R> {}

impl<'a, F, R: ?Sized> LoadCx<'a, F, R> {
    /// The loaded object's own: its features hang on owner 0 and go by no
    /// name.
    pub fn own(reader: &'a R, object: &'a TagFile, markers: &'a [RenderModelPreviewMarker], frame: &'a F) -> Self {
        Self { reader, object, owner: 0, markers, frame, name: None }
    }

    /// `found` renamed after this object when it is attached (see
    /// [`named`](crate::objects::object_attachments::named)).
    pub fn named<T, I>(&self, found: I) -> impl Iterator<Item = T> + use<'a, T, F, I, R>
    where
        T: crate::objects::object_attachments::Attached,
        I: IntoIterator<Item = T>,
    {
        crate::objects::object_attachments::named(found, self.name)
    }
}
