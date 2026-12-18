//! One object or model tag loaded into what the simulation and a renderer
//! read of it (Ares `tag_files/tag_files.cpp`'s `tag_load` is the nearest:
//! no Ares function loads a tag as something to draw): a tag that is its own
//! geometry, by its group ([`load_geometry_tag`]); the game it loads as
//! ([`game_of`]); what every feature reader is handed ([`load_cx`]) and the
//! guards that keep a crashing reader from costing the rest ([`load_guard`]);
//! and an object, `.model` or geometry tag loaded whole ([`load_object`]),
//! its game's feature readers dispatched by game, and its animations listed
//! and decoded by its entry.

pub mod load_cx;
pub mod load_guard;

use blam_tags::TagFile;
use blam_tags::game::{Game, GameId};

use crate::decorators::decorator_placement_reach::Layout;
use crate::decorators::decorator_set_patch::{
    DECORATOR_SET_GROUP, DETAIL_OBJECT_COLLECTION_GROUP, HALO_2_DECORATOR_SET_GROUP,
};
use blam_tags::tag_file_backends::{TagEntry, TagEntryLocation, TagSource};
use blam_tags::text::TagNameIndex;

use crate::models::models::{LoadedObject, LoadedRenderModel};
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::objects::object_markers::MarkerFrame;
use crate::tag_files::object_load::load_cx::LoadCx;
use crate::tag_files::tag_fields::{object_default_variant, object_reference};
use crate::tag_files::tag_loader::TagLoader;
use crate::tag_files::tag_reads::TagReads;

/// The tag a load opens, by its names: as shown, as another tag names it,
/// and (asked only by what needs it) as stored, which finds its owner.
pub struct ObjectLoadName<'a> {
    /// The tag's path as shown, with its group's extension.
    pub path: &'a str,
    /// Its path as another tag's reference names it: no group extension.
    pub reference: &'a str,
    /// Its own reference path where it is stored, which a collision or
    /// physics tag's owning `.model` is found beside; `None` when it can't
    /// be told.
    pub stored_reference: &'a dyn Fn() -> Option<String>,
}

/// What a load is asked to show of a tag drawn as its own geometry.
#[derive(Debug, Clone, Copy, Default)]
pub struct ObjectLoadOptions<'a> {
    /// The level of detail a Halo CE or Halo 2 render model draws; `None`
    /// for its highest.
    pub detail_level: Option<usize>,
    /// How a decorator set opened alone is laid out.
    pub decorator_layout: Layout,
    /// A scenario's structure BSPs to compose, by index.
    pub scenario_selection: &'a [usize],
}

/// A tag that is its own geometry, loaded by its group through `loader`: a
/// particle model, a render model or gbxmodel, an imposter model, a
/// decorator set (any game's) or a Halo CE detail object collection, a
/// collision or physics model (posed on its owning `.model`'s skeleton), a
/// structure BSP, or a scenario (the BSPs selected). `None` for any other
/// tag: an object, a `.model`, or a tag no load draws, which the host
/// loads.
pub fn load_geometry_tag(
    tag: &TagFile,
    name: &ObjectLoadName<'_>,
    loader: Option<&TagLoader>,
    options: &ObjectLoadOptions<'_>,
) -> Option<Result<LoadedObject, String>> {
    use crate::decorators::decorator_set_patch::{
        decorator_set_object, detail_object_collection_object, halo_2_decorator_set_object,
    };
    use crate::geometry::derived_geometry::{collision_or_physics_object, structure_bsp_object};
    if blam_tags::is_particle_model_group(tag.header.group_tag) {
        return Some(crate::models::render_models::particle_model_object(tag, name.path));
    }
    let group = tag.header.group_tag.to_be_bytes();
    let layout = options.decorator_layout;
    Some(match &group {
        b"mode" | b"mod2" => crate::models::render_models::render_model_object(
            tag,
            name.path,
            loader.and_then(TagLoader::game),
            options.detail_level,
        ),
        b"impo" => crate::models::imposter_models_reach::imposter_model_object(tag, name.path),
        &DECORATOR_SET_GROUP => decorator_set_object(tag, name.path, name.reference, loader, layout),
        &DETAIL_OBJECT_COLLECTION_GROUP => {
            detail_object_collection_object(tag, name.path, name.reference, loader, layout)
        }
        &HALO_2_DECORATOR_SET_GROUP => halo_2_decorator_set_object(tag, name.path, loader, layout),
        b"coll" | b"phmo" => {
            let skeleton = loader.and_then(|loader| {
                crate::models::model_definitions::owning_model_skeleton(&loader.reread(), &(name.stored_reference)()?)
            });
            collision_or_physics_object(tag, name.path, skeleton.as_ref())
        }
        b"sbsp" => structure_bsp_object(tag, name.path),
        b"scnr" => crate::scenario::scenario::scenario_object(tag, name.path, loader, options.scenario_selection),
        _ => return None,
    })
}

/// The game a tag is loaded as: Halo CE's and Halo 2's by their tags'
/// generation, the Halo 3 family's by the kit (`kit_game`), which
/// [`Game::of`] cannot tell apart.
pub fn game_of(generation: Game, kit_game: Option<GameId>) -> Option<GameId> {
    match generation {
        Game::Halo1 => Some(GameId::HaloCe),
        Game::Halo2 => Some(GameId::Halo2),
        Game::Halo3 => kit_game,
    }
}

impl LoadedObject {
    /// Set the game and generation `tag` loads as ([`game_of`], `kit_game`
    /// the kit's).
    pub fn set_game_of(&mut self, tag: &TagFile, kit_game: Option<GameId>) {
        let generation = Game::of(tag);
        // Just built: no other handle shares it, so this does not copy.
        let model = std::sync::Arc::make_mut(&mut self.model);
        model.game = game_of(generation, kit_game);
        model.generation = Some(generation);
    }

    /// Take what `loader`'s readers with no notes of their own left out
    /// ([`TagLoader::note`]) into the notes, once each.
    pub fn take_notes_of(&mut self, loader: &TagLoader) {
        for note in loader.take_notes() {
            if !self.notes.contains(&note) {
                self.notes.push(note);
            }
        }
    }
}

/// How an object loads for the level and object views. The default is a
/// load of everything, Game Shaders' share too (as the object view's own
/// default load).
#[derive(Debug, Clone)]
pub struct ObjectLoadSettings {
    /// Whether what only Game Shaders draws is read.
    pub game_shaders: bool,
    /// The editing kit's root folder, where its shader sources live.
    pub kit_root: Option<std::path::PathBuf>,
    /// Halo 2: attach only this variant's children (an object placed in a
    /// level); `None` attaches every variant's.
    pub variant_children: Option<String>,
}

impl Default for ObjectLoadSettings {
    fn default() -> Self {
        Self { game_shaders: true, kit_root: None, variant_children: None }
    }
}

/// What the object readers read through: a load's [`TagLoader`], its game's
/// load rules, and the per-game readers of what an attached object brings.
pub struct ObjectLoader(pub TagLoader);

impl std::borrow::Borrow<TagLoader> for ObjectLoader {
    fn borrow(&self) -> &TagLoader {
        &self.0
    }
}

impl crate::objects::objects::ObjectReader for ObjectLoader {
    fn load_rules(&self) -> &crate::game::game_rules::LoadRules {
        crate::game::game_rules::LoadRules::of_game(self.0.game())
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

/// `tag` (listed as `entry`) loaded from `source` through `loader` as
/// `settings` say: a tag that is its own geometry by its group
/// ([`load_geometry_tag`]), a Halo CE object
/// ([`crate::objects::objects_halo1::load_ce_object`]), any later object
/// through the `.model` it names (its game's features, the weapons its unit
/// holds, what its variants attach), and a `.model` through the render model
/// it names. One load, one loader, whose notes join the object's; `reads`
/// reads what the load names beyond its loader.
pub fn load_object<T: TagReads + ?Sized>(
    reads: &T,
    loader: TagLoader,
    tag: &TagFile,
    entry: &TagEntry,
    names: &TagNameIndex,
    source: &TagSource,
    settings: &ObjectLoadSettings,
) -> Result<LoadedObject, String> {
    let reader = ObjectLoader(loader);
    let mut object = load_tag(reads, tag, entry, names, source, &reader, settings)?;
    object.set_game_of(tag, source.game());
    read_model_features(&reader.0, &mut object);
    // What readers with no notes of their own left out (`TagLoader::note`).
    object.take_notes_of(&reader.0);
    Ok(object)
}

/// The load of `tag` by its group ([`load_object`]).
fn load_tag<T: TagReads + ?Sized>(
    reads: &T,
    tag: &TagFile,
    entry: &TagEntry,
    names: &TagNameIndex,
    source: &TagSource,
    reader: &ObjectLoader,
    settings: &ObjectLoadSettings,
) -> Result<LoadedObject, String> {
    let reference = blam_tags::paths::reference_path_without_group_extension(&entry.display_path, entry.group_tag, names);
    let stored_reference = || stored_reference_path(source, entry);
    let name = ObjectLoadName { path: &entry.display_path, reference: &reference, stored_reference: &stored_reference };
    if let Some(result) = load_geometry_tag(tag, &name, Some(&reader.0), &ObjectLoadOptions::default()) {
        return result;
    }
    let object = is_object_family_group(reads, tag.header.group_tag, source);
    if object && Game::of(tag) == Game::Halo1 {
        let load = crate::objects::objects_halo1::CeObjectLoad { detail_level: None, weapon: None, equippable: None, picks: None };
        return crate::objects::objects_halo1::load_ce_object(&reader.0, tag, &load);
    }
    if object {
        return load_object_tag(reads, tag, entry, names, source, reader, settings);
    }
    load_model(reads, tag, entry, names, source, reader)
}

/// A later object: the `.model` it names loaded as itself, then its own
/// features, what its unit holds and what its variants attach (the
/// engine's `ObjectLoad`).
fn load_object_tag<T: TagReads + ?Sized>(
    reads: &T,
    tag: &TagFile,
    entry: &TagEntry,
    names: &TagNameIndex,
    source: &TagSource,
    reader: &ObjectLoader,
    settings: &ObjectLoadSettings,
) -> Result<LoadedObject, String> {
    use crate::objects::objects::{HeldWeapons, ObjectLoad, ObjectReader as _};
    let reference = object_reference(tag, "model").ok_or("This object references no model.")?;
    let model = reads
        .read_tag(source, &reference, "model", *b"hlmt")
        .map_err(|error| format!("Could not load {reference}.model: {error}"))?;
    let mut object = load_tag(reads, &model, entry, names, source, reader, settings)?;
    object.default_variant = object_default_variant(tag);
    let mut notes = std::mem::take(&mut object.notes);
    let load = ObjectLoad { reader, object: tag, model: &model };
    read_object_features(&load, &mut object, &mut notes);
    if reader.load_rules().unit_weapons {
        // The variant it is made as: the placement's, else its default
        // (`""`), as its variant children are chosen.
        load.attach_unit_weapons(&mut object, &mut notes, &HeldWeapons::default(), settings.variant_children.as_deref().unwrap_or_default());
        load.attach_variant_children(&mut object, &mut notes, settings.variant_children.as_deref());
    }
    object.notes = notes;
    Ok(object)
}

/// A `.model`: the render model it names, the hologram and shield shaders
/// it lays over that, its variants' instances, and, when the `.model`
/// itself is the tag loaded, what its variants attach.
fn load_model<T: TagReads + ?Sized>(
    reads: &T,
    model_tag: &TagFile,
    entry: &TagEntry,
    names: &TagNameIndex,
    source: &TagSource,
    reader: &ObjectLoader,
) -> Result<LoadedObject, String> {
    use crate::objects::objects::{ObjectLoad, ObjectReader as _};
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
    let render_tag = reads.read_tag(source, &normalized, extension, group_tag.to_be_bytes()).map_err(|error| error.to_string())?;
    let rules = reader.load_rules();
    let mut object = crate::models::model_definitions::model_object(model_tag, &render_tag, &normalized, Some(&reader.0), rules, None)?;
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
/// definitions (`source`'s own, else `reads`'); with no game, any game's
/// word is taken.
pub fn is_object_family_group<T: TagReads + ?Sized>(reads: &T, group_tag: u32, source: &TagSource) -> bool {
    let object = u32::from_be_bytes(*b"obje");
    let definitions = source.definitions_root().map(std::path::Path::to_path_buf).unwrap_or_else(|| reads.definitions_root());
    let is_a = |game: GameId| blam_tags::tag_files::tag_group_table::TagGroupTable::for_definitions(&definitions, game).is_a(group_tag, object);
    match source.game() {
        Some(game) => is_a(game),
        None => GameId::ALL.iter().any(|game| is_a(*game)),
    }
}

/// `entry`'s own reference path where it is stored: a monolithic tag's
/// name, or a loose file's path under its source's tags folder without its
/// group's extension.
pub fn stored_reference_path(source: &TagSource, entry: &TagEntry) -> Option<String> {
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
/// noted if its reader crashes, by the kit's game. Halo 4's tracers resolve
/// their materials through the loader's rules
/// ([`SimRules::tracer_material`](crate::game::game_rules::SimRules::tracer_material)).
pub fn read_object_features<R: crate::objects::objects::ObjectReader>(
    object: &crate::objects::objects::ObjectLoad<'_, R>,
    loaded: &mut LoadedObject,
    notes: &mut Vec<String>,
) {
    let loader: &TagLoader = std::borrow::Borrow::borrow(object.reader);
    match loader.game() {
        Some(GameId::Halo3 | GameId::Halo3Odst) => object.read_h3_features(loaded, notes),
        Some(GameId::HaloReach) => object.read_reach_features(loaded, notes),
        Some(GameId::Halo4 | GameId::Halo2Amp) => {
            let tracer_material = tracer_material(loader);
            object.read_h4_features(loaded, notes, &tracer_material);
        }
        Some(GameId::Halo2) => object.read_h2_features(loaded, notes),
        _ => {}
    }
}

/// The resolve of a Halo 4 tracer's `actual material` by `loader`'s rules
/// ([`SimRules::tracer_material`](crate::game::game_rules::SimRules::tracer_material)).
pub fn tracer_material(
    loader: &TagLoader,
) -> impl Fn(&blam_tags::material::Material) -> Result<Box<dyn crate::tag_files::extension::Extension>, String> + '_ {
    move |material| match loader.rules().tracer_material {
        Some(read) => read(loader, material),
        None => Err("no renderer resolves tracer materials in this load".to_owned()),
    }
}

/// An attached object's own features, by its game's readers: Halo 4's and
/// Reach's own (`Game::of` calls them `Halo3` too, and they read their
/// attachments, lights and held weapons differently), the Halo 3 family's
/// with the unit's extension weapons, or Halo 2's.
pub fn read_attached_features<F, R>(cx: &LoadCx<'_, F, R>, attached: &LoadedRenderModel, preview: &mut LoadedRenderModel)
where
    F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
    R: crate::objects::objects::ObjectReader,
{
    let loader: &TagLoader = std::borrow::Borrow::borrow(cx.reader);
    let center = || crate::camera::orbiting_camera::model_center(attached);
    match loader.game() {
        Some(GameId::Halo4 | GameId::Halo2Amp) => {
            let tracer_material = tracer_material(loader);
            crate::objects::object_attachments_halo4::read_h4_attached_features(cx, center(), preview, &tracer_material);
        }
        Some(GameId::HaloReach) => {
            crate::objects::object_attachments_reach::read_reach_attached_features(cx, center(), preview);
        }
        _ if Game::of(cx.object) == Game::Halo3 => {
            crate::objects::object_attachments::read_h3_attached_features(cx, preview);
            crate::objects::objects::read_extension_weapons(cx, preview);
        }
        _ => crate::objects::object_attachments_halo2::read_h2_attached_features(cx, preview),
    }
}

/// What a unit's `extension of parent` weapon, `cx`'s object, plays at the
/// unit's markers, by the weapon's own generation: the Halo 3 family's
/// attached features, or Halo 2's effects.
pub fn read_extension_weapon_features<F, R>(cx: &LoadCx<'_, F, R>, preview: &mut LoadedRenderModel)
where
    F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
    R: crate::objects::objects::ObjectReader,
{
    if Game::of(cx.object) == Game::Halo3 {
        crate::objects::object_attachments::read_h3_attached_features(cx, preview);
    } else {
        crate::objects::object_attachments_halo2::read_h2_extension_weapon_features(cx, preview);
    }
}

/// What a model's game reads of its own once its load is built: Halo 4's
/// colour grading, for Game Shaders.
pub fn read_model_features(reader: &TagLoader, object: &mut LoadedObject) {
    if reader.game_shaders() && matches!(reader.game(), Some(GameId::Halo4 | GameId::Halo2Amp)) {
        // Just built: no other handle shares it, so this does not copy.
        std::sync::Arc::make_mut(&mut object.model).h4.color_grading = crate::render::camera_fx_settings_halo4::read_h4_color_grading(reader);
    }
}

/// `entry`'s tag, read through `reads` by its stored reference path.
pub fn read_entry_tag<T: TagReads + ?Sized>(reads: &T, source: &TagSource, entry: &TagEntry) -> Result<TagFile, String> {
    let extension = entry
        .group_name
        .as_deref()
        .or_else(|| blam_tags::paths::group_tag_to_extension(entry.group_tag))
        .ok_or_else(|| format!("{}: no extension for its group", entry.display_path))?;
    let reference = stored_reference_path(source, entry).ok_or_else(|| format!("{}: not stored where it can be read", entry.display_path))?;
    reads.read_tag(source, &reference, extension, entry.group_tag.to_be_bytes()).map_err(|error| error.to_string())
}

/// The `.model` a later object (`tag`) names, or `tag` itself: a `.model`,
/// a Halo CE object, or a tag that is no object.
pub fn object_model_tag<T: TagReads + ?Sized>(reads: &T, source: &TagSource, tag: TagFile) -> Result<TagFile, String> {
    if !is_object_family_group(reads, tag.header.group_tag, source) || Game::of(&tag) == Game::Halo1 {
        return Ok(tag);
    }
    let reference = object_reference(&tag, "model").ok_or("This object references no model.")?;
    reads
        .read_tag(source, &reference, "model", *b"hlmt")
        .map_err(|error| format!("Could not load {reference}.model: {error}"))
}

/// The animations the object or `.model` listed as `entry` plays
/// ([`crate::animations::model_animations`]): a Halo CE object's from its
/// `model_animations`, any other's through its `.model`'s graph chain.
pub fn list_model_animations<T: TagReads + ?Sized>(
    reads: &T,
    source: &TagSource,
    entry: &TagEntry,
) -> Result<Vec<crate::animations::animation_playback::PreviewAnimationEntry>, String> {
    use crate::animations::model_animations;
    let read = |path: &str, extension: &str, group: [u8; 4]| reads.read_tag(source, path, extension, group);
    let tag = read_entry_tag(reads, source, entry)?;
    if Game::of(&tag) == Game::Halo1 {
        return model_animations::list_ce_animations(&read, &tag);
    }
    model_animations::list_model_animations(&read, &object_model_tag(reads, source, tag)?)
}

/// Animation `index` of the object or `.model` listed as `entry`, decoded
/// with `layers` held over it.
pub fn decode_held_animation<T: TagReads + ?Sized>(
    reads: &T,
    source: &TagSource,
    entry: &TagEntry,
    index: usize,
    layers: &[crate::units::unit_animation::PoseLayer],
) -> Result<crate::animations::animation_pose::DecodedAnimationPose, String> {
    use crate::animations::model_animations;
    let read = |path: &str, extension: &str, group: [u8; 4]| reads.read_tag(source, path, extension, group);
    let tag = read_entry_tag(reads, source, entry)?;
    if Game::of(&tag) == Game::Halo1 {
        return model_animations::decode_ce_animation(&read, &tag, index);
    }
    model_animations::decode_held_animation(&read, &object_model_tag(reads, source, tag)?, index, layers)
}

/// `overlays` (animation index, ratio) laid at rest over the default pose of
/// the object or `.model` listed as `entry`.
pub fn decode_overlays_at_rest<T: TagReads + ?Sized>(
    reads: &T,
    source: &TagSource,
    entry: &TagEntry,
    overlays: &[(usize, f32)],
) -> Result<crate::animations::animation_pose::DecodedAnimationPose, String> {
    use crate::animations::model_animations::{self, RestOverlay};
    let read = |path: &str, extension: &str, group: [u8; 4]| reads.read_tag(source, path, extension, group);
    let model = object_model_tag(reads, source, read_entry_tag(reads, source, entry)?)?;
    let overlays: Vec<RestOverlay> = overlays.iter().map(|&(animation_index, ratio)| RestOverlay { animation_index, ratio }).collect();
    model_animations::decode_overlays_at_rest(&read, &model, &overlays)
}

/// Frame `frame` of overlay animation `index` of the object or `.model`
/// listed as `entry` laid over `frames` (nodes named by `skeleton_names`).
pub fn lay_overlay_frame<T: TagReads + ?Sized>(
    reads: &T,
    source: &TagSource,
    entry: &TagEntry,
    index: usize,
    frame: usize,
    skeleton_names: &[String],
    frames: &mut [Vec<crate::animations::animation_pose::PreviewNodeTransform>],
) -> Result<(), String> {
    let read = |path: &str, extension: &str, group: [u8; 4]| reads.read_tag(source, path, extension, group);
    let model = object_model_tag(reads, source, read_entry_tag(reads, source, entry)?)?;
    crate::animations::model_animations::lay_overlay_frame(&read, &model, index, frame, skeleton_names, frames)
}

/// An object a host loaded ([`ObjectHost::load_object`]): what the load
/// produced, and the identity of this load (what running effects and
/// function inputs belong to). The host's own record of it is reached by
/// [`Self::as_any`].
pub trait HostObject: Send + Sync {
    fn object(&self) -> &LoadedObject;
    fn geometry_id(&self) -> u64;
    fn as_any(&self) -> &dyn std::any::Any;
}

/// What a load of a level's objects asks of its host beyond its tag reads:
/// a loader over a source, and an object loaded as the host's object view
/// loads one.
pub trait ObjectHost: TagReads {
    /// A loader over `source`, Game Shaders as `game_shaders` says.
    fn loader(&self, source: &TagSource, game_shaders: bool) -> TagLoader;

    /// The object `tag` (listed as `entry`) loaded as the host loads it.
    fn load_object(
        &self,
        tag: &TagFile,
        entry: &TagEntry,
        names: &TagNameIndex,
        source: &TagSource,
        settings: &ObjectLoadSettings,
    ) -> Result<std::sync::Arc<dyn HostObject>, String>;
}

/// An object [`SourceHost`] loaded.
pub struct SourceObject {
    pub object: LoadedObject,
    pub geometry_id: u64,
}

impl HostObject for SourceObject {
    fn object(&self) -> &LoadedObject {
        &self.object
    }

    fn geometry_id(&self) -> u64 {
        self.geometry_id
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// No host and no renderer: each source's own store, its game's simulation
/// rules, the engine's object load ([`load_object`]).
pub struct SourceHost;

impl TagReads for SourceHost {}

impl ObjectHost for SourceHost {
    fn loader(&self, source: &TagSource, game_shaders: bool) -> TagLoader {
        crate::tag_files::tag_reads::source_loader(source, crate::game::game_rules::SimRules::of_game(source.game()), game_shaders)
    }

    fn load_object(
        &self,
        tag: &TagFile,
        entry: &TagEntry,
        names: &TagNameIndex,
        source: &TagSource,
        settings: &ObjectLoadSettings,
    ) -> Result<std::sync::Arc<dyn HostObject>, String> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let object = load_object(self, self.loader(source, settings.game_shaders), tag, entry, names, source, settings)?;
        Ok(std::sync::Arc::new(SourceObject { object, geometry_id: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) }))
    }
}
