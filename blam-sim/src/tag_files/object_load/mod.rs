//! One object or model tag loaded into what the simulation and a renderer
//! read of it (Ares `tag_files/tag_files.cpp`'s `tag_load` is the nearest:
//! no Ares function loads a tag as something to draw): a tag that is its own
//! geometry, by its group ([`load_geometry_tag`]); the game it loads as
//! ([`game_of`]); what every feature reader is handed ([`load_cx`]) and the
//! guards that keep a crashing reader from costing the rest ([`load_guard`]).

pub mod load_cx;
pub mod load_guard;

use blam_tags::TagFile;
use blam_tags::game::{Game, GameId};

use crate::decorators::decorator_placement_reach::Layout;
use crate::decorators::decorator_set_patch::{
    DECORATOR_SET_GROUP, DETAIL_OBJECT_COLLECTION_GROUP, HALO_2_DECORATOR_SET_GROUP,
};
use crate::models::models::LoadedObject;
use crate::tag_files::tag_loader::TagLoader;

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
