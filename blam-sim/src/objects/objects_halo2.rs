//! A Halo 2 object's own features when it is opened (`object_new`'s
//! attachments and widgets, as Halo 2 makes them): what hangs on it, read as
//! an attached object's are ([`read_h2_attached_features`]).

use crate::models::models::{LoadedObject, LoadedRenderModel};
use crate::objects::object_attachments_halo2::read_h2_attached_features;
use crate::objects::objects::{ObjectLoad, ObjectReader};
use crate::tag_files::object_load::load_cx::LoadCx;
use crate::tag_files::object_load::load_guard::feature_into;
use blam_tags::TagFile;
use std::sync::Arc;

/// A Halo 2 object's own flares, lights, antennas, particles, light volumes,
/// contrails, liquids, cloth and extension weapons, at its markers as their
/// nodes place them ([`own_marker_frame`](crate::objects::object_markers::own_marker_frame)).
pub fn read_h2_object_features<R>(reader: &R, model_tag: &TagFile, preview: &mut LoadedRenderModel)
where
    R: ObjectReader + ?Sized,
{
    let markers = std::mem::take(&mut preview.markers);
    let frame = crate::objects::object_markers::own_marker_frame;
    let cx = LoadCx::own(reader, model_tag, &markers, &frame);
    read_h2_attached_features(&cx, preview);
    preview.markers = markers;
}

impl<R: ObjectReader + ?Sized> ObjectLoad<'_, R> {
    /// A Halo 2 object's change colors and functions, then its own features
    /// ([`read_h2_object_features`]), each noted if its reader crashes.
    pub fn read_h2_features(&self, loaded: &mut LoadedObject, notes: &mut Vec<String>) {
        self.read_colors_and_functions(loaded, notes);
        let preview = Arc::make_mut(&mut loaded.model);
        feature_into(notes, "its lights and effects", preview, |preview| {
            read_h2_object_features(self.reader, self.object, preview);
        });
    }
}
