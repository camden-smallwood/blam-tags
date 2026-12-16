//! An object, `.model` or geometry tag loaded as the level and object views
//! draw it: a tag that is its own geometry by the engine's
//! ([`load_geometry_tag`]), a Halo CE object by [`load_ce_object`], any later
//! object through the `.model` it names (its game's features, the weapons
//! its unit holds, what its variants attach), and a `.model` through the
//! render model it names.
//!
//! The host's default ([`crate::host::RenderHost::load_object`]); a host
//! with its own documents and settings loads them its own way, dispatching
//! by game through the same readers ([`read_object_features`],
//! [`read_attached_features`], [`read_extension_weapon_features`],
//! [`read_model_features`]).

use std::any::Any;
use std::borrow::Borrow;
use std::sync::Arc;

use blam_sim::game::game_rules::LoadRules;
use blam_sim::models::models::{LoadedObject, LoadedRenderModel};
use blam_sim::models::render_model_markers::RenderModelPreviewMarker;
use blam_sim::objects::object_markers::MarkerFrame;
use blam_sim::objects::objects::{HeldWeapons, ObjectLoad, ObjectReader};
use blam_sim::objects::objects_halo1::{CeObjectLoad, load_ce_object};
use blam_sim::tag_files::object_load::load_cx::LoadCx;
use blam_sim::tag_files::object_load::{ObjectLoadName, ObjectLoadOptions, load_geometry_tag};
use blam_sim::tag_files::tag_fields::{object_default_variant, object_reference};
use blam_sim::tag_files::tag_loader::TagLoader;
use blam_tags::TagFile;
use blam_tags::game::{Game, GameId};
use blam_tags::tag_file_backends::{TagEntry, TagEntryLocation, TagSource};
use blam_tags::text::TagNameIndex;

use crate::host::{HostObject, ObjectLoadSettings, RenderLoader as _};

/// An object [`load_object`] loaded, as the renderer holds it.
pub struct EngineObject {
    object: LoadedObject,
    geometry_id: u64,
}

impl HostObject for EngineObject {
    fn object(&self) -> &LoadedObject {
        &self.object
    }

    fn geometry_id(&self) -> u64 {
        self.geometry_id
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// What the engine's object readers read through with no host: a loader
/// [`crate::host::loader_for`] made, its game's load rules, and the
/// per-game readers of what an attached object brings.
pub struct ObjectLoader(pub TagLoader);

impl Borrow<TagLoader> for ObjectLoader {
    fn borrow(&self) -> &TagLoader {
        &self.0
    }
}

impl ObjectReader for ObjectLoader {
    fn load_rules(&self) -> &LoadRules {
        LoadRules::of_game(self.0.source().game())
    }

    fn read_attached_features<F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize)>(
        cx: &LoadCx<'_, F, Self>,
        attached: &LoadedRenderModel,
        preview: &mut LoadedRenderModel,
    ) {
        read_attached_features(cx, attached, preview);
    }

    fn read_extension_weapon_features<F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize)>(
        cx: &LoadCx<'_, F, Self>,
        preview: &mut LoadedRenderModel,
    ) {
        read_extension_weapon_features(cx, preview);
    }
}

/// `tag` (listed as `entry`) loaded from `source` as `settings` say, with a
/// fresh load identity from the host's counter.
pub fn load_host_object(
    tag: &TagFile,
    entry: &TagEntry,
    names: &TagNameIndex,
    source: &TagSource,
    settings: &ObjectLoadSettings,
) -> Result<Arc<dyn HostObject>, String> {
    let object = load_object(tag, entry, names, source, settings)?;
    Ok(Arc::new(EngineObject { object, geometry_id: crate::host::host().next_geometry_id() }))
}

/// `tag` (listed as `entry`) loaded from `source` as `settings` say (module
/// doc): one load, one loader, whose notes join the object's.
pub fn load_object(
    tag: &TagFile,
    entry: &TagEntry,
    names: &TagNameIndex,
    source: &TagSource,
    settings: &ObjectLoadSettings,
) -> Result<LoadedObject, String> {
    let mut loader = crate::host::loader_for(source, settings.game_shaders);
    crate::host::set_kit_root(&mut loader, settings.kit_root.clone());
    let reader = ObjectLoader(loader);
    let mut object = load_tag(tag, entry, names, &reader, settings)?;
    object.set_game_of(tag, source.game());
    read_model_features(&reader.0, &mut object);
    // What readers with no notes of their own left out (`TagLoader::note`).
    object.take_notes_of(&reader.0);
    Ok(object)
}

/// The load of `tag` by its group (module doc).
fn load_tag(
    tag: &TagFile,
    entry: &TagEntry,
    names: &TagNameIndex,
    reader: &ObjectLoader,
    settings: &ObjectLoadSettings,
) -> Result<LoadedObject, String> {
    let source = reader.0.source();
    let reference = blam_tags::paths::reference_path_without_group_extension(&entry.display_path, entry.group_tag, names);
    let stored_reference = || stored_reference_path(source, entry);
    let name = ObjectLoadName { path: &entry.display_path, reference: &reference, stored_reference: &stored_reference };
    if let Some(result) = load_geometry_tag(tag, &name, Some(&reader.0), &ObjectLoadOptions::default()) {
        return result;
    }
    let object = is_object_family_group(tag.header.group_tag, source);
    if object && Game::of(tag) == Game::Halo1 {
        let load = CeObjectLoad { detail_level: None, weapon: None, equippable: None, picks: None };
        return load_ce_object(&reader.0, tag, &load);
    }
    if object {
        return load_object_tag(tag, entry, names, reader, settings);
    }
    load_model(tag, entry, names, reader)
}

/// A later object: the `.model` it names loaded as itself, then its own
/// features, what its unit holds and what its variants attach (the
/// engine's `ObjectLoad`).
fn load_object_tag(
    tag: &TagFile,
    entry: &TagEntry,
    names: &TagNameIndex,
    reader: &ObjectLoader,
    settings: &ObjectLoadSettings,
) -> Result<LoadedObject, String> {
    let source = reader.0.source();
    let reference = object_reference(tag, "model").ok_or("This object references no model.")?;
    let model = crate::host::host()
        .read_tag(source, &reference, "model", *b"hlmt")
        .map_err(|error| format!("Could not load {reference}.model: {error}"))?;
    let mut object = load_tag(&model, entry, names, reader, settings)?;
    object.default_variant = object_default_variant(tag);
    let mut notes = std::mem::take(&mut object.notes);
    let load = ObjectLoad { reader, object: tag, model: &model };
    read_object_features(&load, &mut object, &mut notes);
    if reader.load_rules().unit_weapons {
        load.attach_unit_weapons(&mut object, &mut notes, &HeldWeapons::default());
        load.attach_variant_children(&mut object, &mut notes, settings.variant_children.as_deref());
    }
    object.notes = notes;
    Ok(object)
}

/// A `.model`: the render model it names, the hologram and shield shaders
/// it lays over that, its variants' instances, and, when the `.model`
/// itself is the tag loaded, what its variants attach.
fn load_model(model_tag: &TagFile, entry: &TagEntry, names: &TagNameIndex, reader: &ObjectLoader) -> Result<LoadedObject, String> {
    let source = reader.0.source();
    let Some((group_tag, rel_path)) = model_tag.root().read_tag_ref_with_group("render model") else {
        return Err("This model tag has no render model reference.".to_owned());
    };
    if rel_path.trim().is_empty() {
        return Err("This model tag has an empty render model reference.".to_owned());
    }
    if source.loose_root().is_none() {
        return Err("Render model preview requires a loaded loose-folder editing kit.".to_owned());
    }
    let extension =
        names.name_for(group_tag).or_else(|| blam_tags::paths::group_tag_to_extension(group_tag)).unwrap_or("render_model");
    let mut normalized = rel_path;
    if let Some(stripped) = normalized.strip_suffix(&format!(".{extension}")) {
        normalized = stripped.to_owned();
    }
    let render_tag =
        crate::host::host().read_tag(source, &normalized, extension, group_tag.to_be_bytes()).map_err(|error| error.to_string())?;
    let rules = reader.load_rules();
    let mut object =
        blam_sim::models::model_definitions::model_object(model_tag, &render_tag, &normalized, Some(&reader.0), rules, None)?;
    // The `.model` loaded itself lists what its variants attach. An object
    // reaches here for its `.model` and attaches them once it has read its own.
    if rules.unit_weapons && entry.group_tag == u32::from_be_bytes(*b"hlmt") {
        let load = ObjectLoad { reader, object: model_tag, model: model_tag };
        let mut notes = std::mem::take(&mut object.notes);
        load.attach_variant_children(&mut object, &mut notes, None);
        object.notes = notes;
    }
    Ok(object)
}

/// Whether a group is a kind of object, by the ancestry in its game's
/// definitions (`source`'s own, else the host's); with no game, any game's
/// word is taken.
fn is_object_family_group(group_tag: u32, source: &TagSource) -> bool {
    let object = u32::from_be_bytes(*b"obje");
    let definitions = source.definitions_root().map(std::path::Path::to_path_buf).unwrap_or_else(|| crate::host::host().definitions_root());
    let is_a = |game: GameId| blam_tags::tag_files::tag_group_table::TagGroupTable::for_definitions(&definitions, game).is_a(group_tag, object);
    match source.game() {
        Some(game) => is_a(game),
        None => GameId::ALL.iter().any(|game| is_a(*game)),
    }
}

/// `entry`'s own reference path where it is stored: a monolithic tag's
/// name, or a loose file's path under its source's tags folder without its
/// group's extension.
fn stored_reference_path(source: &TagSource, entry: &TagEntry) -> Option<String> {
    let extension = entry.group_name.as_deref().or_else(|| blam_tags::paths::group_tag_to_extension(entry.group_tag))?;
    match &entry.location {
        TagEntryLocation::Monolithic { name, .. } if !name.is_empty() => Some(name.clone()),
        TagEntryLocation::LooseFile(path) => {
            let relative = blam_tags::paths::relative_tag_path(path.strip_prefix(source.loose_root()?).ok()?);
            let reference = relative.strip_suffix(&format!(".{extension}")).unwrap_or(&relative);
            (!reference.is_empty()).then(|| reference.to_owned())
        }
        _ => None,
    }
}

/// The object's change colors, functions and its game's own features, each
/// noted if its reader crashes, by the kit's game.
pub fn read_object_features<R: ObjectReader>(object: &ObjectLoad<'_, R>, loaded: &mut LoadedObject, notes: &mut Vec<String>) {
    let loader: &TagLoader = object.reader.borrow();
    match loader.source().game() {
        Some(GameId::Halo3 | GameId::Halo3Odst) => object.read_h3_features(loaded, notes),
        Some(GameId::HaloReach) => object.read_reach_features(loaded, notes),
        Some(GameId::Halo4 | GameId::Halo2Amp) => {
            let tracer_material = crate::gpu_particle::tracer_gpu_halo4::h4_tracer_material(loader);
            object.read_h4_features(loaded, notes, &tracer_material);
        }
        Some(GameId::Halo2) => object.read_h2_features(loaded, notes),
        _ => {}
    }
}

/// An attached object's own features, by its game's readers: Halo 4's and
/// Reach's own (`Game::of` calls them `Halo3` too, and they read their
/// attachments, lights and held weapons differently), the Halo 3 family's
/// with the unit's extension weapons, or Halo 2's.
pub fn read_attached_features<F, R>(cx: &LoadCx<'_, F, R>, attached: &LoadedRenderModel, preview: &mut LoadedRenderModel)
where
    F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
    R: ObjectReader,
{
    let loader: &TagLoader = cx.reader.borrow();
    let center = || blam_sim::camera::orbiting_camera::model_center(attached);
    match loader.source().game() {
        Some(GameId::Halo4 | GameId::Halo2Amp) => {
            let tracer_material = crate::gpu_particle::tracer_gpu_halo4::h4_tracer_material(loader);
            blam_sim::objects::object_attachments_halo4::read_h4_attached_features(cx, center(), preview, &tracer_material);
        }
        Some(GameId::HaloReach) => {
            blam_sim::objects::object_attachments_reach::read_reach_attached_features(cx, center(), preview);
        }
        _ if Game::of(cx.object) == Game::Halo3 => {
            blam_sim::objects::object_attachments::read_h3_attached_features(cx, preview);
            blam_sim::objects::objects::read_extension_weapons(cx, preview);
        }
        _ => blam_sim::objects::object_attachments_halo2::read_h2_attached_features(cx, preview),
    }
}

/// What a unit's `extension of parent` weapon, `cx`'s object, plays at the
/// unit's markers, by the weapon's own generation: the Halo 3 family's
/// attached features, or Halo 2's effects.
pub fn read_extension_weapon_features<F, R>(cx: &LoadCx<'_, F, R>, preview: &mut LoadedRenderModel)
where
    F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
    R: ObjectReader,
{
    if Game::of(cx.object) == Game::Halo3 {
        blam_sim::objects::object_attachments::read_h3_attached_features(cx, preview);
    } else {
        blam_sim::objects::object_attachments_halo2::read_h2_extension_weapon_features(cx, preview);
    }
}

/// What a model's game reads of its own once its load is built: Halo 4's
/// colour grading, for Game Shaders.
pub fn read_model_features(reader: &TagLoader, object: &mut LoadedObject) {
    if reader.game_shaders() && matches!(reader.source().game(), Some(GameId::Halo4 | GameId::Halo2Amp)) {
        // Just built: no other handle shares it, so this does not copy.
        Arc::make_mut(&mut object.model).h4.color_grading = blam_sim::render::camera_fx_settings_halo4::read_h4_color_grading(reader);
    }
}

/// `entry`'s tag, read through the host by its stored reference path.
pub fn read_entry_tag(source: &TagSource, entry: &TagEntry) -> Result<TagFile, String> {
    let extension = entry
        .group_name
        .as_deref()
        .or_else(|| blam_tags::paths::group_tag_to_extension(entry.group_tag))
        .ok_or_else(|| format!("{}: no extension for its group", entry.display_path))?;
    let reference = stored_reference_path(source, entry).ok_or_else(|| format!("{}: not stored where it can be read", entry.display_path))?;
    crate::host::host().read_tag(source, &reference, extension, entry.group_tag.to_be_bytes()).map_err(|error| error.to_string())
}

/// The `.model` a later object (`tag`) names, or `tag` itself: a `.model`,
/// a Halo CE object, or a tag that is no object.
pub fn object_model_tag(source: &TagSource, tag: TagFile) -> Result<TagFile, String> {
    if !is_object_family_group(tag.header.group_tag, source) || Game::of(&tag) == Game::Halo1 {
        return Ok(tag);
    }
    let reference = object_reference(&tag, "model").ok_or("This object references no model.")?;
    crate::host::host()
        .read_tag(source, &reference, "model", *b"hlmt")
        .map_err(|error| format!("Could not load {reference}.model: {error}"))
}

/// The animations the object or `.model` listed as `entry` plays
/// ([`blam_sim::animations::model_animations`]): a Halo CE object's from its
/// `model_animations`, any other's through its `.model`'s graph chain.
pub fn list_model_animations(source: &TagSource, entry: &TagEntry) -> Result<Vec<blam_sim::animations::animation_playback::PreviewAnimationEntry>, String> {
    use blam_sim::animations::model_animations;
    let read = |path: &str, extension: &str, group: [u8; 4]| crate::host::host().read_tag(source, path, extension, group);
    let tag = read_entry_tag(source, entry)?;
    if Game::of(&tag) == Game::Halo1 {
        return model_animations::list_ce_animations(&read, &tag);
    }
    model_animations::list_model_animations(&read, &object_model_tag(source, tag)?)
}

/// Animation `index` of the object or `.model` listed as `entry`, decoded
/// with `layers` held over it.
pub fn decode_held_animation(
    source: &TagSource,
    entry: &TagEntry,
    index: usize,
    layers: &[blam_sim::units::unit_animation::PoseLayer],
) -> Result<blam_sim::animations::animation_pose::DecodedAnimationPose, String> {
    use blam_sim::animations::model_animations;
    let read = |path: &str, extension: &str, group: [u8; 4]| crate::host::host().read_tag(source, path, extension, group);
    let tag = read_entry_tag(source, entry)?;
    if Game::of(&tag) == Game::Halo1 {
        return model_animations::decode_ce_animation(&read, &tag, index);
    }
    model_animations::decode_held_animation(&read, &object_model_tag(source, tag)?, index, layers)
}

/// `overlays` (animation index, ratio) laid at rest over the default pose of
/// the object or `.model` listed as `entry`.
pub fn decode_overlays_at_rest(
    source: &TagSource,
    entry: &TagEntry,
    overlays: &[(usize, f32)],
) -> Result<blam_sim::animations::animation_pose::DecodedAnimationPose, String> {
    use blam_sim::animations::model_animations::{self, RestOverlay};
    let read = |path: &str, extension: &str, group: [u8; 4]| crate::host::host().read_tag(source, path, extension, group);
    let model = object_model_tag(source, read_entry_tag(source, entry)?)?;
    let overlays: Vec<RestOverlay> = overlays.iter().map(|&(animation_index, ratio)| RestOverlay { animation_index, ratio }).collect();
    model_animations::decode_overlays_at_rest(&read, &model, &overlays)
}

/// Frame `frame` of overlay animation `index` of the object or `.model`
/// listed as `entry` laid over `frames` (nodes named by `skeleton_names`).
pub fn lay_overlay_frame(
    source: &TagSource,
    entry: &TagEntry,
    index: usize,
    frame: usize,
    skeleton_names: &[String],
    frames: &mut [Vec<blam_sim::animations::animation_pose::PreviewNodeTransform>],
) -> Result<(), String> {
    let read = |path: &str, extension: &str, group: [u8; 4]| crate::host::host().read_tag(source, path, extension, group);
    let model = object_model_tag(source, read_entry_tag(source, entry)?)?;
    blam_sim::animations::model_animations::lay_overlay_frame(&read, &model, index, frame, skeleton_names, frames)
}
