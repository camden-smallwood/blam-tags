//! An object's own features when it is opened (Ares `objects/objects.cpp`,
//! `object_new`'s attachments and widgets): what hangs on it, read as an
//! attached object's are, and what only the opened object brings.

use crate::models::models::LoadedRenderModel;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::models::render_models::expand_preview_bounds_local;
use crate::objects::object_markers::{MarkerFrame, own_marker_frame_on};
use crate::tag_files::object_load::load_cx::LoadCx;
use crate::tag_files::tag_loader::TagLoader;
use blam_tags::TagFile;
use std::borrow::Borrow;
use std::sync::Arc;

/// Where an opened object's own markers are placed: on their nodes' binds.
pub type OwnMarkerFrame<'a> = &'a dyn Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize);

/// A Halo 3 or ODST object's own shield, lights, flares, light volumes,
/// particles, strips, screen effects, antennas, cloth, extension weapons and
/// leaves; `model` is its `.model`. Without Game Shaders, its cloth alone
/// ([`TagLoader::game_shaders`]). `extension_weapons` reads the unit's
/// `extension of parent` weapons at its markers, by each weapon's own game
/// (the host's object loader, which knows every game's readers).
pub fn read_h3_object_features<R>(
    reader: &R,
    model_tag: &TagFile,
    model: &TagFile,
    preview: &mut LoadedRenderModel,
    extension_weapons: impl FnOnce(&LoadCx<'_, OwnMarkerFrame<'_>, R>, &mut LoadedRenderModel),
) where
    R: Borrow<TagLoader> + ?Sized,
{
    let loader: &TagLoader = reader.borrow();
    // Its own markers carry their nodes' binds, which a `use parent position
    // but world orientation` effect part is laid out by: Halo 3's
    // `effect_get_node_matrix` (Ares `effects.cpp:6588`) puts the location's
    // node-local frame on the node's origin with no turn and scale 1.
    let nodes = preview.nodes.clone();
    let frame = |marker: &RenderModelPreviewMarker| own_marker_frame_on(marker, &nodes);
    let frame: OwnMarkerFrame<'_> = &frame;
    let markers = preview.markers.clone();
    let cx = LoadCx::own(reader, model_tag, &markers, &frame);
    // Kept first: the shared reader turns VISR on with it, as do the
    // extension weapons and any later attachment, whose screen effects read
    // VISR with the object's class.
    if loader.game_shaders() {
        preview.h3.vision_class = Some(crate::render::render_hud_camera_view_odst::vision_class(model_tag));
    }
    // What hangs on any Halo 3 object, read as an attached one is, under no
    // name and on owner 0 (WP16b-06). The game has no fixed order between an
    // object's own contrails and those its particles carry -- the transparency
    // renderer sorts by layer and depth (Ares `render_transparents.cpp`
    // 582-680) -- so the shared reader keeps creation order: own strips first.
    crate::objects::object_attachments::read_h3_attached_features(&cx, preview);
    // Without Game Shaders, its cloth alone, which the shared reader read.
    if !loader.game_shaders() {
        return;
    }
    // Its shield by the `.model` it opened with, which the shared reader
    // finds only through an object's `model` reference.
    preview.h3.shield = model
        .root()
        .read_tag_ref_path("shield impact parameter override")
        .filter(|path| !path.is_empty())
        .and_then(|path| crate::render::render_shield_reach::read_shield_settings(loader, &path));
    preview.h3.object_shields = vec![crate::render_methods::render_method_types::Gen3ObjectShield::read(
        0,
        model_tag.header.group_tag.to_be_bytes(),
        Some(model.root()),
        preview.h3.shield.clone(),
        crate::render_methods::render_method_types::Gen3BoundSphere::read(model_tag, &frame),
    )];
    extension_weapons(&cx, preview);
    // After the extension weapons, whose screen effects join the object's:
    // `screen_effect_sample` (ODST tag_test 0x14059A6D0) sums every live
    // screen effect at the camera whatever made it, and VISR and the suck
    // draw from that sum with settings from the globals. VISR is read for
    // every object whose globals have a vision mode (ODST's; Halo 3's have
    // none), as the View menu's VISR toggle turns it on without an effect.
    if preview.h3.vision.is_none() {
        preview.h3.vision =
            crate::render::render_hud_camera_view_odst::read_h3_vision(loader, model_tag).map(Arc::new);
    }
    if preview.gen3.screen_effects.iter().any(|effect| effect.sucks()) {
        preview.h3.motion_blur = crate::render::render_hud_camera_view_odst::read_h3_motion_blur(loader);
    }
    let middle = crate::camera::orbiting_camera::model_center(preview);
    let leaves = crate::effects::leaves_halo3::read_h3_leaves(loader, model_tag, &markers, middle);
    // Framed by a null model alone, the eye sits among the leaves and
    // one passing the lens fills the view.
    for corner in leaves.iter().flat_map(|system| system.emission_corners()) {
        expand_preview_bounds_local(&mut preview.bounds_min, &mut preview.bounds_max, corner);
    }
    preview.h3.leaves = leaves.into_iter().map(Arc::new).collect();
}
