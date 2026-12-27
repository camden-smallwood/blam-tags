//! One tag opened on its own, as what the simulation and a renderer read of it
//! (Ares `tag_files/tag_files.cpp`'s `tag_load` is the nearest: no Ares
//! function loads a tag as something to draw).
//!
//! An object or a `.model` becomes the objects of a small level
//! ([`load_object`]): the opened one, what its variant attaches and what its
//! hands hold. A tag that is geometry of its own becomes one object with a
//! model or a mesh, and [`load_geometry_tag`] gives that mesh alone. Nothing of
//! a decoded tag is kept here: definitions, models, graphs and geometry are the
//! kit's shared forms, so another pick reads only what no pick had before.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use blam_tags::game::{Game, GameId};
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::Aabb;
use blam_tags::tag_file_backends::TagSource;
use blam_tags::tag_files::tag_group_table::TagGroupTable;
use blam_tags::{TagFile, TagKey, TagLoadError, is_particle_model_group};
use blam_tags_definitions::runtime::TagReference;

use crate::animations::clip_poses::ObjectClips;
use crate::geometry::derived_geometry::{collision_or_physics_object, structure_bsp_geometry};
use crate::geometry::derived_geometry::structure_bsp::structure_bsp_object_from_raw;
use crate::models::imposter_models_reach::imposter_model_geometry;
use crate::models::models::{LoadedObject, LoadedRenderModel, RenderModelInstances, RenderModelLayer, VariantRoll};
use crate::models::render_models::{game_of, particle_model_geometry, render_model_geometry, tag_stem};
use crate::objects::object_attachments::{CarriedThings, carried};
use crate::objects::object_definitions::{ModelPermutation, ModelRegion, ObjectDefinition, ObjectModel, ObjectRole, no_model_reason};
use crate::objects::object_placement::{LevelObjects, MadeObject, ObjectIndex, ObjectOrigin, ObjectPicks, opened_object};
use crate::objects::object_definitions_speartest::{is_part_group, object_of_part};
use crate::tag_files::{TagKit, Tags};
use crate::units::units::{UnitHolds, kit_equippables};

/// How a tag is opened.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ObjectLoadSettings {
    /// Off: no shader, effect, light, flare, particle or bitmap tag is read
    /// ([`LoadedObject::carried`] is empty).
    pub game_shaders: bool,
    pub picks: ObjectPicks,
}

/// The only loader of an opened object, for a worker thread. What is left out,
/// and why, is noted in the report of `tags`.
///
/// Opened are objects of every kind, a `.model`, a render model, a particle
/// model, an imposter, a collision or physics model and a structure BSP.
/// Growth stands on a patch of ground of its own
/// ([`decorator_set_patch`](crate::decorators::decorator_set_patch)), and a
/// scenario is a level: neither is opened here.
pub fn load_object(tag: &TagReference, settings: &ObjectLoadSettings, tags: &Tags) -> Result<LoadedObject, TagLoadError> {
    let key = tags.key(tag)?;
    if tags.game() == Some(GameId::HaloCeSpeartest) && is_part_group(key.group) {
        return load_object(&object_of_part(&key, tags)?, settings, tags);
    }
    if is_object_family_group(tags, key.group) || key.group == u32::from_be_bytes(*b"hlmt") {
        let (definition, objects, carried) = opened(tag, settings, tags)?;
        return Ok(with_animations(&definition, objects, carried, tags));
    }
    match &key.group.to_be_bytes() {
        b"mode" | b"mod2" => render_model_object(tag, &key, settings.picks.detail_level, tags),
        b"coll" | b"phmo" => {
            // Held, so that the reader finds it parsed; a file that is not
            // there says so itself.
            let _raw = tags.raw(tag)?;
            or_not_usable(collision_or_physics_object(tag, tags), &key, tags)
        }
        b"sbsp" => {
            let raw = tags.raw(tag)?;
            or_not_usable(structure_bsp_object_from_raw(tag, &raw, tags), &key, tags)
        }
        _ => match load_geometry_tag(tag, settings.picks.detail_level, tags) {
            Some(mesh) => Ok(LoadedObject::of_mesh(&key, mesh?)),
            None => Err(not_usable(&key, "nothing in it can be shown as an object", tags)),
        },
    }
}

/// The same object with another variant, other weapons or other equipment. What
/// depends on the opened definition alone (animations, how it holds things, the
/// collision and physics meshes) is taken over from `loaded`; definitions and
/// models both have are the same `Arc`s.
pub fn load_held(loaded: &LoadedObject, settings: &ObjectLoadSettings, tags: &Tags) -> Result<LoadedObject, TagLoadError> {
    if let Some(source) = &loaded.render_mesh_source {
        let detail_level = settings.picks.detail_level;
        if let Some(levels) = loaded.mesh.as_ref().and_then(|mesh| mesh.detail_levels.as_ref()) {
            let requested = detail_level.filter(|&level| level < levels.labels.len());
            let shown = requested.or_else(|| levels.available.iter().rposition(|&available| available));
            if shown == Some(levels.shown) {
                return Ok(loaded.clone());
            }
        }
        return render_model_object(source, &tags.key(source)?, detail_level, tags);
    }
    let Some(known) = loaded.objects.definition_of(ObjectIndex(0)) else {
        // A tag that is geometry of its own: there is nothing to pick.
        return Ok(loaded.clone());
    };
    let (definition, objects, carried) = opened(&known.tag, settings, tags)?;
    if !Arc::ptr_eq(known, &definition) {
        // The tag, or one it is made of, has changed since.
        return Ok(with_animations(&definition, objects, carried, tags));
    }
    let mut held = LoadedObject { objects: Arc::new(objects), carried: Arc::new(carried), mesh: None, ..loaded.clone() };
    if let Some(mesh) = &loaded.mesh {
        place_mesh(&mut held, Arc::clone(mesh));
    }
    Ok(held)
}

/// The definition of `tag`, its objects as `settings` pick them, and what they
/// carry.
fn opened(
    tag: &TagReference,
    settings: &ObjectLoadSettings,
    tags: &Tags,
) -> Result<(Arc<ObjectDefinition>, LevelObjects, CarriedThings), TagLoadError> {
    let definition = tags.runtime::<ObjectDefinition>(tag, &())?;
    // Nothing of its own to draw: the page says why.
    if definition.model.is_none()
        && let Some(why) = no_model_reason(tags, tag, definition.game)
    {
        tags.note(format!("{}: {why}", tag.path));
    }
    let objects = or_not_usable(opened_object(tag, &settings.picks, tags), &tags.key(tag)?, tags)?;
    // Without game shaders the sheets alone: they are drawn either way.
    let carried = if settings.game_shaders { carried(&objects, tags) } else { CarriedThings::cloths_of(&objects) };
    if tags.is_cancelled() {
        return Err(TagLoadError::Cancelled);
    }
    Ok((definition, objects, carried))
}

/// `objects` with what the root, of `definition`, can play and hold. No clip is
/// decoded.
fn with_animations(definition: &ObjectDefinition, objects: LevelObjects, carried: CarriedThings, tags: &Tags) -> LoadedObject {
    let clips = ObjectClips::new(tags);
    let chain = clips.chain(definition);
    let unit = match &definition.role {
        ObjectRole::Unit(unit) => Some(unit),
        ObjectRole::Plain
        | ObjectRole::Weapon(_)
        | ObjectRole::Equipment(_)
        | ObjectRole::Device(_)
        | ObjectRole::Projectile(_)
        | ObjectRole::Crate(_) => None,
    };
    let holds = unit.and(chain.as_ref()).map(|chain| Arc::new(UnitHolds::read(definition, chain, &kit_equippables(tags))));
    let entries = chain.as_ref().map(|chain| chain.entries()).unwrap_or_default();
    LoadedObject {
        objects: Arc::new(objects),
        carried: Arc::new(carried),
        clips,
        chain,
        entries: entries.into(),
        holds,
        jeep: unit.and_then(|unit| unit.jeep.clone()),
        mesh: None,
        render_mesh_source: None,
        helpers: Arc::default(),
        error_reports: Arc::default(),
    }
}

/// Gives an opened object the mesh of its `.model` that no tag holds (Campaign
/// Evolved's Unreal meshes): it becomes [`LoadedObject::mesh`]. The root draws
/// what its variant picks of the mesh's own regions and is as large as the mesh.
pub fn with_foreign_model(object: &mut LoadedObject, model: LoadedRenderModel) {
    place_mesh(object, Arc::new(model));
}

fn place_mesh(object: &mut LoadedObject, mesh: Arc<LoadedRenderModel>) {
    let objects = Arc::make_mut(&mut object.objects);
    let definition = objects.definition_of(ObjectIndex(0)).cloned();
    if let Some(root) = objects.objects.first_mut() {
        let regions = mesh.regions.iter().map(|region| ModelRegion {
            name: region.name.clone(),
            permutations: region.permutations.iter().map(|name| ModelPermutation { name: name.clone(), sections: Vec::new() }).collect(),
        });
        let regions = ObjectModel { regions: regions.collect(), ..ObjectModel::default() };
        let variant = definition.as_deref().and_then(|definition| definition.variant(&root.variant));
        root.permutations = regions.region_permutations(variant, root.roll);
        root.sphere = bounds_of(&mesh).sphere().transformed(&root.transform);
    }
    object.mesh = Some(mesh);
}

/// A render model or `gbxmodel` opened alone: one object that draws the first
/// permutation of each region.
fn render_model_object(
    tag: &TagReference,
    key: &TagKey,
    detail_level: Option<usize>,
    tags: &Tags,
) -> Result<LoadedObject, TagLoadError> {
    let raw = tags.raw(tag)?;
    let game = game_of(&raw, tags.game());
    if matches!(game, Some(GameId::HaloCe | GameId::Halo2 | GameId::HaloCeSpeartest)) {
        let mesh = render_model_geometry(tag, detail_level, tags)?;
        let mut opened = LoadedObject::mesh_with_tags(key, mesh, tags);
        opened.render_mesh_source = Some(tag.clone());
        if game == Some(GameId::HaloCeSpeartest) {
            opened.chain = opened.clips.namesake_chain(tag);
            opened.entries = opened.chain.as_ref().map(|chain| chain.entries()).unwrap_or_default().into();
        }
        return Ok(opened);
    }
    let model = tags.runtime::<ObjectModel>(tag, &())?;
    let bounds = match model.compression_bounds {
        Some(bounds) => bounds,
        None => bounds_of(&render_model_geometry(tag, None, tags)?),
    };
    let mut objects = lone_object(key, game, tags);
    if let Some(root) = objects.objects.first_mut() {
        root.model = Some(0);
        // No variant, and so none of the render model's instances
        // (`model_select_initial_instances`).
        root.permutations = model.region_permutations(None, VariantRoll::Likeliest);
        root.sphere = bounds.sphere();
    }
    objects.models = vec![model];
    Ok(bare(objects, None, tags))
}

impl LoadedObject {
    /// An object made of a model alone, called by `key`: one root that carries,
    /// plays and holds nothing, whose [`LoadedObject::mesh`] is `model`, drawn
    /// with the first permutation of each region.
    pub fn of_mesh(key: &TagKey, model: LoadedRenderModel) -> Self {
        // Nothing can be read from this kit.
        let kit = TagKit::of_source(&TagSource::SingleFile { path: PathBuf::new() }, Path::new(""));
        Self::mesh_with_tags(key, model, &kit.tags())
    }

    pub(crate) fn mesh_with_tags(key: &TagKey, model: LoadedRenderModel, tags: &Tags) -> Self {
        let mut objects = lone_object(key, model.game, tags);
        if let Some(root) = objects.objects.first_mut() {
            root.permutations = model.regions.iter().map(|region| (!region.permutations.is_empty()).then_some(0)).collect();
            root.sphere = bounds_of(&model).sphere();
        }
        bare(objects, Some(Arc::new(model)), tags)
    }
}

/// One opened object at the origin without a definition or a model.
fn lone_object(key: &TagKey, game: Option<GameId>, tags: &Tags) -> LevelObjects {
    let mut objects = LevelObjects::default();
    if let Some(game) = game {
        objects.game = game;
    }
    let made = MadeObject {
        definition: TagReference::default(),
        variant: String::new(),
        transform: IDENTITY_TRANSFORM,
    };
    objects.add_made(&[made], None, tags);
    if let Some(root) = objects.objects.first_mut() {
        root.origin = ObjectOrigin::Opened;
        root.roll = VariantRoll::Likeliest;
        root.name = Some(key.name.as_str().to_owned());
    }
    objects
}

/// `objects` that carry, play and hold nothing.
fn bare(objects: LevelObjects, mesh: Option<Arc<LoadedRenderModel>>, tags: &Tags) -> LoadedObject {
    LoadedObject {
        objects: Arc::new(objects),
        carried: Arc::default(),
        clips: ObjectClips::new(tags),
        chain: None,
        entries: Arc::from(Vec::new()),
        holds: None,
        jeep: None,
        mesh,
        render_mesh_source: None,
        helpers: Arc::default(),
        error_reports: Arc::default(),
    }
}

fn bounds_of(model: &LoadedRenderModel) -> Aabb {
    Aabb { min: model.bounds_min, max: model.bounds_max }
}

/// The one plain mesh of a tag that is geometry of its own: a render model or
/// `gbxmodel` at `detail_level` (`None`: its highest), a particle model, an
/// imposter, a collision or physics model, a structure BSP. `None` for every
/// other tag.
pub fn load_geometry_tag(
    tag: &TagReference,
    detail_level: Option<usize>,
    tags: &Tags,
) -> Option<Result<LoadedRenderModel, TagLoadError>> {
    let key = match tags.key(tag) {
        Ok(key) => key,
        Err(error) => return Some(Err(error)),
    };
    let from = |file: &TagFile, mesh: Result<LoadedRenderModel, String>| {
        let of_game = |mesh| LoadedRenderModel { game: game_of(file, tags.game()), generation: Some(Game::of(file)), ..mesh };
        or_not_usable(mesh, &key, tags).map(of_game)
    };
    if is_particle_model_group(key.group) {
        // A reference is without the extension that the stem is cut before.
        let stem = tag_stem(&format!("{}.particle_model", tag.path));
        return Some(tags.tag(tag).and_then(|file| from(&file, particle_model_geometry(&file, &stem))));
    }
    Some(match &key.group.to_be_bytes() {
        b"mode" | b"mod2" => render_model_geometry(tag, detail_level, tags),
        b"impo" => tags.tag(tag).and_then(|file| from(&file, imposter_model_geometry(tag, &file))),
        b"sbsp" => tags.raw(tag).and_then(|file| from(&file, structure_bsp_geometry(tag, false, tags))),
        b"coll" | b"phmo" => tags.raw(tag).and_then(|file| {
            let object = collision_or_physics_object(tag, tags);
            from(&file, object.map(|object| object.mesh.map(Arc::unwrap_or_clone).unwrap_or_default()))
        }),
        _ => return None,
    })
}

/// Whether `group` is a kind of object in its game's group table. Without a
/// game, any game's word is taken.
pub fn is_object_family_group(tags: &Tags, group: u32) -> bool {
    match tags.game() {
        Some(_) => tags.group_is_a(group, b"obje"),
        None => {
            let definitions = tags.kit().definitions_root();
            let object = u32::from_be_bytes(*b"obje");
            GameId::ALL.iter().any(|&game| TagGroupTable::for_definitions(definitions, game).is_a(group, object))
        }
    }
}

/// The error of a tag that loads and holds nothing to show.
pub(crate) fn not_usable(key: &TagKey, why: impl Into<Arc<str>>, tags: &Tags) -> TagLoadError {
    let name = key.name.as_str();
    let file = match tags.group_name(key.group) {
        Some(extension) => format!("{name}.{extension}"),
        None => name.to_owned(),
    };
    TagLoadError::NotUsable { file, why: why.into() }
}

/// `result` of a reader that says in words why it gave nothing.
fn or_not_usable<T>(result: Result<T, String>, key: &TagKey, tags: &Tags) -> Result<T, TagLoadError> {
    result.map_err(|why| if tags.is_cancelled() { TagLoadError::Cancelled } else { not_usable(key, why, tags) })
}

/// Which kinds of batches [`visible_batches`] gives, a bit each. Error reports
/// are no batches: who draws [`LoadedRenderModel::errors`] asks for `ERRORS`
/// itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerMask(pub u32);

impl LayerMask {
    pub const RENDER: Self = Self(1);
    pub const COLLISION: Self = Self(1 << 1);
    pub const PHYSICS: Self = Self(1 << 2);
    pub const ERRORS: Self = Self(1 << 3);

    fn has(self, layer: RenderModelLayer) -> bool {
        let of_layer = match layer {
            RenderModelLayer::Render | RenderModelLayer::LodModel | RenderModelLayer::Imposter => Self::RENDER,
            RenderModelLayer::Collision => Self::COLLISION,
            RenderModelLayer::Physics => Self::PHYSICS,
        };
        self.0 & of_layer.0 != 0
    }
}

/// The batches of `model` that an object with these `permutations` draws, by
/// index, ascending. `permutations`: one entry a region of the model, `None`
/// for a region that draws nothing; a region past them draws its first.
/// `instances`: the instance placements the variant's group chose, of which the
/// drawn permutations allow some (`model_compute_instance_bitfield_visible`).
///
/// Collision, physics and stand-ins share the render model's choice by region
/// and permutation name. Where their names differ (a Halo CE `gbxmodel` calls
/// its monitor's permutations `monitor` and `lightning-100`, the collision
/// model has only `__base`), the region's first permutation of that layer is
/// drawn instead of none.
pub fn visible_batches(model: &LoadedRenderModel, permutations: &[Option<u16>], instances: u128, layers: LayerMask) -> Vec<u32> {
    // The permutation name that each region draws; a hidden one is not in it.
    let mut picked: HashMap<&str, &str> = HashMap::new();
    for (index, region) in model.regions.iter().enumerate() {
        let choice = permutations.get(index).copied().unwrap_or(Some(0));
        if let Some(name) = choice.and_then(|choice| region.permutations.get(usize::from(choice))) {
            picked.entry(&region.name).or_insert(name);
        }
    }
    let placed = model.instances.visible(instances, picked.iter().map(|(&region, &permutation)| (region, permutation)));

    // What a layer beside the render geometry draws of each region.
    let mut beside: HashMap<(u8, &str), &str> = HashMap::new();
    for batch in model.batches.iter().filter(|batch| batch.layer != RenderModelLayer::Render) {
        let (region, permutation) = (batch.region_name.as_str(), batch.permutation_name.as_str());
        let drawn = beside.entry((batch.layer as u8, region)).or_insert(permutation);
        if picked.get(region) == Some(&permutation) {
            *drawn = permutation;
        }
    }

    let draws = |index: u32| {
        let batch = &model.batches[index as usize];
        if !layers.has(batch.layer) {
            return false;
        }
        if let Some(&placement) = model.instances.batches.get(&(index as usize)) {
            return RenderModelInstances::has(placed, placement);
        }
        let region = batch.region_name.as_str();
        let Some(pick) = picked.get(region) else { return false };
        *beside.get(&(batch.layer as u8, region)).unwrap_or(pick) == batch.permutation_name
    };
    (0..model.batches.len() as u32).filter(|&index| draws(index)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::models::RenderModelBatch;
    use crate::models::render_model_markers::RenderModelPreviewRegion;

    const EVERYTHING: LayerMask = LayerMask(u32::MAX);

    fn region(name: &str, permutations: &[&str]) -> RenderModelPreviewRegion {
        RenderModelPreviewRegion { name: name.to_owned(), permutations: permutations.iter().map(|&name| name.to_owned()).collect() }
    }

    fn batch(layer: RenderModelLayer, region: &str, permutation: &str) -> RenderModelBatch {
        RenderModelBatch { layer, region_name: region.to_owned(), permutation_name: permutation.to_owned(), ..Default::default() }
    }

    #[test]
    fn a_region_draws_the_permutation_picked_for_it() {
        let render = |region, permutation| batch(RenderModelLayer::Render, region, permutation);
        let model = LoadedRenderModel {
            regions: vec![region("hull", &["base", "damaged"]), region("gun", &["base"])],
            batches: vec![render("hull", "base"), render("hull", "damaged"), render("gun", "base"), render("hull", "base")],
            ..Default::default()
        };
        let visible = |permutations: &[Option<u16>]| visible_batches(&model, permutations, 0, EVERYTHING);
        assert_eq!(visible(&[Some(0), Some(0)]), [0, 2, 3]);
        assert_eq!(visible(&[Some(1), None]), [1]);
        assert_eq!(visible(&[Some(1)]), [1, 2], "a region without a choice draws its first");
        assert!(visible(&[Some(7), None]).is_empty(), "no such permutation");
        assert!(visible_batches(&model, &[], 0, LayerMask::COLLISION).is_empty());
    }

    #[test]
    fn a_layer_without_the_picked_permutation_draws_its_first() {
        let collision = |region, permutation| batch(RenderModelLayer::Collision, region, permutation);
        let physics = |region, permutation| batch(RenderModelLayer::Physics, region, permutation);
        let model = LoadedRenderModel {
            regions: vec![region("body", &["monitor", "lightning-100"]), region("eye", &["base"])],
            batches: vec![
                collision("body", "__base"),
                collision("body", "__broken"),
                physics("body", "monitor"),
                physics("body", "lightning-100"),
                collision("eye", "base"),
            ],
            ..Default::default()
        };
        assert_eq!(visible_batches(&model, &[Some(1), Some(0)], 0, EVERYTHING), [0, 3, 4]);
        assert_eq!(visible_batches(&model, &[Some(0), Some(0)], 0, LayerMask::PHYSICS), [2]);
        assert_eq!(visible_batches(&model, &[None, Some(0)], 0, EVERYTHING), [4], "a hidden region hides its shapes");
    }

    /// The instances drawn are those the variant's group chose and a drawn
    /// permutation allows; a hidden region's mask allows none.
    #[test]
    fn the_drawn_permutations_masks_allow_the_variants_instances() {
        let mut model = LoadedRenderModel {
            regions: vec![region("hull", &["base", "damaged"]), region("gun", &["base"])],
            batches: vec![RenderModelBatch::default(); 4],
            ..Default::default()
        };
        model.instances.batches = (0..4).map(|index| (index, index)).collect();
        let hull = model.instances.masks.entry("hull".to_owned()).or_default();
        hull.insert("base".to_owned(), 0b0011);
        hull.insert("damaged".to_owned(), 0b0100);
        model.instances.masks.entry("gun".to_owned()).or_default().insert("base".to_owned(), 0b1000);
        let visible = |permutations: &[Option<u16>], chosen| visible_batches(&model, permutations, chosen, LayerMask::RENDER);
        assert_eq!(visible(&[Some(0), None], 0b1111), [0, 1]);
        assert_eq!(visible(&[Some(0), Some(0)], 0b1111), [0, 1, 3]);
        assert_eq!(visible(&[Some(1), Some(0)], 0b1101), [2, 3]);
        assert!(visible(&[Some(0), Some(0)], 0).is_empty(), "no variant chooses none");
    }

    #[test]
    fn a_mesh_alone_is_one_root_that_draws_the_first_of_each_region() -> Result<(), TagLoadError> {
        let kit = TagKit::of_source(&TagSource::SingleFile { path: PathBuf::new() }, Path::new(""));
        let key = kit.tags().key((b"mode", "a\\mesh"))?;
        let model = LoadedRenderModel {
            game: Some(GameId::Halo2),
            regions: vec![region("hull", &["base", "damaged"]), region("nothing", &[])],
            bounds_min: [-1.0, -2.0, -2.0],
            bounds_max: [3.0, 2.0, 2.0],
            ..Default::default()
        };
        let object = LoadedObject::of_mesh(&key, model);
        assert_eq!(object.objects.game, GameId::Halo2);
        let [root] = object.objects.objects.as_slice() else { panic!("one object") };
        assert_eq!(root.origin, ObjectOrigin::Opened);
        assert_eq!(*root.permutations, [Some(0), None]);
        assert_eq!((root.sphere.center, root.sphere.radius), ([1.0, 0.0, 0.0], 12f32.sqrt()));
        assert!(object.mesh.is_some() && object.chain.is_none() && object.entries.is_empty());
        Ok(())
    }

    #[test]
    fn standalone_classic_models_draw_the_detail_level_requested() -> Result<(), TagLoadError> {
        for (game, group, path) in [
            (GameId::HaloCe, b"mod2", "characters\\cyborg\\cyborg"),
            (GameId::Halo2, b"mode", "objects\\characters\\brute\\brute"),
        ] {
            let Some(kit) = crate::tag_files::test_kits::kit(game) else { continue };
            let tags = kit.tags();
            if !tags.exists((group, path)) {
                continue;
            }
            let tag = TagReference { group: Some(u32::from_be_bytes(*group)), path: path.to_owned() };
            let mut settings = ObjectLoadSettings::default();
            let opened = load_object(&tag, &settings, &tags)?;
            let highest = opened.mesh.as_ref().expect("standalone mesh");
            let levels = highest.detail_levels.as_ref().expect("classic detail levels");
            let lowest = levels.available.iter().position(|&available| available).expect("at least one level");
            assert!(lowest < levels.shown);

            settings.picks.detail_level = Some(lowest);
            let changed = load_held(&opened, &settings, &kit.tags())?;
            let low = changed.mesh.as_ref().expect("mesh at requested level");
            assert_eq!(low.detail_levels.as_ref().map(|levels| levels.shown), Some(lowest));
            assert!(low.indices.len() < highest.indices.len(), "{game}: {path}");
        }
        Ok(())
    }
}
