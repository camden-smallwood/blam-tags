//! A Halo CE `.detail_object_collection` opened on its own, on the wgpu
//! object view: the GL preview's patch drawn as a level draws its detail
//! objects (`detail_objects::ce_place_detail_instances`: the kit's
//! `detail_object_type0/1.vsh` and `eff_normal_tint_alpha_blend.psh`,
//! translated, blended over the frame).
//!
//! - **The collection**: read from its tag as the level's assembly reads a
//!   palette entry (`detail_collection_read`): its `collection type`, sprite
//!   plate, and each type's sequence, fades, size and its sequence's first
//!   frame and frame count in the plate.
//! - **Instances**: the preview's patch, each as a baked instance of layer
//!   0: `data` the type (high nibble) and frame (low), its colour to bytes,
//!   its cell `floor(position / 8)`.
//! - **What draws**: every instance of the shown types. [differs from the
//!   level: the game draws only the 27 cells about the camera; the GL
//!   preview drew the whole patch, as here.]
//! - **The frame**: clear to the background, then the detail objects'
//!   stage onto it.

use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::scenario::scenario_level_assembly_halo1::{Halo1DetailCollection, Halo1DetailType};
use blam_sim::structures::detail_object_definitions_halo1::{DetailType, HaloCeCollection};
use blam_sim::structures::detail_object_tool_handler_halo1::scatter_halo_ce;
use blam_sim::structures::structure_detail_objects_halo1::DetailObjectInstance;
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::{LoadCx, LoadError};
use crate::render::render_scene_sink::SceneSink;
use super::level::{CeDetailObjects, build_instances};

/// The collection as the level's assembly holds a palette entry, from its
/// tag at `path` and the GL preview's read of it (`plate`'s sequences).
fn assembly_collection(tag: &blam_tags::TagFile, path: &str, collection: &HaloCeCollection, fade: bool) -> Halo1DetailCollection {
    let root = tag.root();
    let sprite_plate = root.read_tag_ref_path("sprite plate").map(|p| p.trim().to_owned()).filter(|p| !p.is_empty()).map(|path| TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path });
    let counts: Vec<usize> = collection.plate.sequences.iter().map(Vec::len).collect();
    let types = collection
        .types
        .iter()
        .map(|kind| Halo1DetailType {
            name: kind.name.clone(),
            sequence_index: i16::try_from(kind.sequence).unwrap_or(0),
            near_fade_distance: fades(kind, fade).0,
            far_fade_distance: fades(kind, fade).1,
            size: kind.size,
            minimum_color: kind.colors[0],
            maximum_color: kind.colors[1],
            first_frame: counts.iter().take(kind.sequence).sum(),
            frame_count: counts.get(kind.sequence).copied().unwrap_or(0),
        })
        .collect();
    let screen_facing = root.read_enum_option("collection type").is_none_or(|name| name.eq_ignore_ascii_case("screen-facing"));
    Halo1DetailCollection { tag: TagReference { group: Some(u32::from_be_bytes(*b"dobc")), path: path.to_owned() }, screen_facing, sprite_plate, types }
}

/// A type's near and far fade as the material reads them: the type's own
/// with the Distance card's fade on; off, none (equal distances, which
/// `detail_material` writes as whole: `c19 + type` = (1, 0)), as the GL
/// preview's `type_data` holds it whole.
fn fades(kind: &DetailType, fade: bool) -> (f32, f32) {
    if fade { (kind.near_fade, kind.far_fade) } else { (0.0, 0.0) }
}

pub(super) fn build_patch(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<CeDetailObjects>, LoadError> {
    let Some(object) = cx.object else { return Ok(None) };
    let Some(root) = object.objects.get(ObjectIndex(0)) else { return Ok(None) };
    let Some(path) = root.name.as_deref() else { return Ok(None) };
    let address = (b"dobc", path);
    if !cx.tags.exists(address) {
        return Ok(None);
    }
    let Some(tag) = cx.tags.noted(cx.tags.tag(address)) else { return Ok(None) };
    let Some(collection) = cx.tags.noted(cx.tags.runtime::<HaloCeCollection>(address, &())) else { return Ok(None) };
    let palette = assembly_collection(&tag, path, &collection, cx.decorators.fade);
    let instances: Vec<_> = scatter_halo_ce(&collection, *cx.decorators).into_iter()
        .filter(|instance| instance.type_index < 16)
        .map(|instance| DetailObjectInstance {
            position: instance.position,
            layer: 0,
            data: ((instance.type_index as u8) << 4) | (instance.frame % 16) as u8,
            color: instance.color.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8),
            cell: instance.position.map(|c| (c / 8.0).floor() as i16),
        })
        .collect();
    build_instances(cx, sink, &|layer| (layer == 0).then_some(&palette), instances.iter(), true)
}

