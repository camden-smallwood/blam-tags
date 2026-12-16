//! A Reach object's own features when it is opened (`object_new`'s
//! attachments and widgets, as Reach makes them): its shield, camo, shadow
//! caster and IK markers, then what hangs on it, read as an attached
//! object's are ([`read_reach_attached_features`]).

use crate::models::models::{LoadedObject, LoadedRenderModel};
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::objects::object_attachments_reach::read_reach_attached_features;
use crate::objects::object_markers::own_marker_frame_on;
use crate::objects::objects::{ObjectLoad, ObjectReader, OwnMarkerFrame, own_load_start};
use crate::tag_files::object_load::load_cx::LoadCx;
use crate::tag_files::object_load::load_guard::feature_into;
use crate::tag_files::tag_loader::TagLoader;
use blam_tags::TagFile;
use std::borrow::Borrow;
use std::sync::Arc;

/// A Reach object's own shield, camo, shadow caster and IK markers, then
/// what hangs on it: its lights, flares, light volumes, effects, antennas
/// and cloth ([`read_reach_attached_features`]); `model` is its `.model`.
pub fn read_reach_object_features<R>(reader: &R, model_tag: &TagFile, model: &TagFile, preview: &mut LoadedRenderModel)
where
    R: Borrow<TagLoader> + ?Sized,
{
    let loader: &TagLoader = reader.borrow();
    // Game Shaders' alone (`TagLoader::game_shaders`).
    if loader.game_shaders() {
        preview.reach.shield = crate::render::render_shield_reach::read_reach_shield(loader, model);
        preview.reach.camo = crate::render::render_active_camo_reach::ReachCamo::read(loader).map(Arc::new);
        preview.reach.shadow_caster =
            crate::render::render_lightmap_shadows_reach::reach_shadow_caster(model_tag, model);
    }
    let (markers, center) = own_load_start(preview);
    // Its own markers carry their nodes' binds, which a `use parent position
    // but world orientation` effect part is laid out by (WP19-a-S4-03).
    let nodes = preview.nodes.clone();
    let frame = |marker: &RenderModelPreviewMarker| own_marker_frame_on(marker, &nodes);
    let frame: OwnMarkerFrame<'_> = &frame;
    let cx = LoadCx::own(reader, model_tag, &markers, &frame);
    read_reach_attached_features(&cx, center, preview);
}

impl<R: ObjectReader + ?Sized> ObjectLoad<'_, R> {
    /// A Reach object's change colors and functions, then its own features
    /// ([`read_reach_object_features`]), each noted if its reader crashes.
    /// Its attachments, lights and effects read differently from Halo 3's;
    /// what its shaders read does not.
    pub fn read_reach_features(&self, loaded: &mut LoadedObject, notes: &mut Vec<String>) {
        self.read_colors_and_functions(loaded, notes);
        let preview = Arc::make_mut(&mut loaded.model);
        feature_into(notes, "its flares and lights", preview, |preview| {
            read_reach_object_features(self.reader, self.object, self.model, preview);
        });
    }
}
