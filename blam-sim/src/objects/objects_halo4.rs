//! A Halo 4 object's own features when it is opened: its bounds, change
//! colour count, camo, shield, shadow caster and IK markers, then what hangs
//! on it, read as an attached object's are ([`read_h4_attached_features`]).

use crate::effects::tracers_halo4::TracerMaterialResolve;
use crate::models::models::{LoadedObject, LoadedRenderModel};
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::objects::object_attachments_halo4::read_h4_attached_features;
use crate::objects::object_markers::own_marker_frame;
use crate::objects::objects::{ObjectLoad, ObjectReader, own_load_start};
use crate::tag_files::object_load::load_cx::LoadCx;
use crate::tag_files::object_load::load_guard::feature_into;
use crate::tag_files::tag_fields::{elements, object_block};
use crate::tag_files::tag_loader::TagLoader;
use blam_tags::TagFile;
use std::borrow::Borrow;
use std::sync::Arc;

/// A Halo 4 object's `bounding offset` and `bounding radius`
/// (`object_compute_bounding_sphere_recursive`, X360 0x84A489C0, reads both).
pub fn read_h4_bounding_sphere(object: &TagFile) -> Option<([f32; 3], f32)> {
    let holder = object_block(object, "bounding radius")?;
    let radius = holder.read_real("bounding radius")?;
    let offset = match holder.field("bounding offset").and_then(|field| field.value()) {
        Some(blam_tags::TagFieldData::RealPoint3d(point)) => [point.x, point.y, point.z],
        _ => [0.0; 3],
    };
    (radius > 0.0).then_some((offset, radius))
}

/// How many of a Halo 4 object's change colours reach its materials:
/// `render_object_update_change_colors` (X360 0x82A80E18) packs the first
/// four the object has (`object_get_change_color` answers for each index
/// below the block's count).
pub fn read_h4_change_color_count(object: &TagFile) -> u8 {
    let holder = object_block(object, "change colors");
    let count = holder.map_or(0, |holder| elements(holder, "change colors").len());
    count.min(4) as u8
}

/// Halo 4's object reads: its bounds, change color count, camo, shield and
/// shadow caster (Game Shaders' alone), its IK markers, then its antennas,
/// cloth and the rest of what hangs on it, noted if that reader crashes.
/// `model` is its `.model`; `tracer_material` the host's tracer material
/// resolve.
pub fn read_h4_object_features<R>(
    reader: &R,
    model_tag: &TagFile,
    model: &TagFile,
    preview: &mut LoadedRenderModel,
    notes: &mut Vec<String>,
    tracer_material: &TracerMaterialResolve<'_>,
) where
    R: Borrow<TagLoader> + ?Sized,
{
    let loader: &TagLoader = reader.borrow();
    // Game Shaders' alone (`TagLoader::game_shaders`).
    if loader.game_shaders() {
        preview.h4.bounding_sphere = read_h4_bounding_sphere(model_tag);
        preview.h4.change_color_count = read_h4_change_color_count(model_tag);
        preview.h4.camo = crate::render::render_active_camo_halo4::H4Camo::read(loader).map(Arc::new);
        preview.h4.shield = crate::render::render_shield_halo4::read_h4_shield(loader, model);
        preview.h4.shadow_caster = crate::render::render_lightmap_shadows_halo4::h4_shadow_caster(model_tag);
    }
    // The unit's markers its IK sets and chains place.
    let (markers, center) = own_load_start(preview);
    let frame = |marker: &RenderModelPreviewMarker| own_marker_frame(marker);
    feature_into(notes, "its antennas and cloth", preview, |preview| {
        let cx = LoadCx::own(reader, model_tag, &markers, &frame);
        read_h4_attached_features(&cx, center, preview, tracer_material);
    });
}

impl<R: ObjectReader + ?Sized> ObjectLoad<'_, R> {
    /// A Halo 4 object's change colors and functions (its functions and
    /// switches feed its materials'), then its own features
    /// ([`read_h4_object_features`]).
    pub fn read_h4_features(&self, loaded: &mut LoadedObject, notes: &mut Vec<String>, tracer_material: &TracerMaterialResolve<'_>) {
        self.read_colors_and_functions(loaded, notes);
        let preview = Arc::make_mut(&mut loaded.model);
        read_h4_object_features(self.reader, self.object, self.model, preview, notes, tracer_material);
    }
}
