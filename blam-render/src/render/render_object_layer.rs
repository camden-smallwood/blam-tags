//! The objects of a level, or the one object of a preview and what it carries:
//! which instances they have ([`ObjectLayer`]) and what a view shows of them
//! ([`ObjectView`]).
//!
//! An object has one instance for each mesh that it can show, at any level of
//! detail and of its far model too. The instance names the object's row; pose,
//! place, colors and light are read there, so nothing here follows an object
//! that moves. Which parts of a mesh show is a list of parts, worked out when an
//! object is placed, once for all objects that look alike. A view only picks
//! among these lists.
//!
//! The layer gives no stages. Structure, objects and sky are drawn by the same
//! passes, whose order is the frame's own: a frame selects its instances by
//! their tags.
//!
//! What an object shows at a distance is [`ObjectDistances::lod`]'s answer. This
//! module says for whom it is asked, the object or the root it hangs on
//! ([`ObjectFade`]), and turns the answer into instances and parts.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use blam_sim::game::game_rules::GameRules;
use blam_sim::objects::object_definitions::{FarModelKind, ObjectModel};
use blam_sim::objects::object_distances::{DistanceScales, ObjectDistances, ObjectLod};
use blam_sim::objects::object_placement::{LevelObjects, ObjectFade, ObjectIndex, ObjectType};
use blam_sim::objects::object_states::{ObjectState, ObjectStates};
use blam_sim::objects::placed_state::Life;
use blam_sim::render::render_view::View;
use blam_sim::tag_files::Tags;
use blam_sim::visibility::visibility_collection::{FadeRange, collection_lod_scale};
use blam_tags::TagLoadError;
use blam_tags::game::GameId;
use blam_tags::math::real_math::BoundingSphere;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::objects::cloth::{CLOTH, ClothLayer, SheetSwitches};
use crate::render::render_game_frame::{FrameContext, FrameFeature, FrameGame, StageList, StepContext, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_object_imposters::EditedImposter;
use crate::render::render_object_model::{
    ModelChoice, ModelMeshes, ModelPart, ModelRules, ObjectModelBuilder, OwnedModelChoice, PartRole, RegionOrder, WantedParts,
};
use crate::render::render_objects_halo2::SceneryBucket;
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shields::ShieldDraw;
use crate::render::render_sky::{keep_visible_sky, skies_of, sky_tags};
use crate::render::render_studio::ShownModel;
use crate::render::render_visibility::VisibleLevel;
use crate::render::render_world::{WorldKind, WorldRef};
use crate::render::views::game_views::{Halo1Game, Halo2Game, Halo3Game, Halo4Game, ReachGame};
use crate::render_methods::material_build::MaterialBuild;

/// Every object of a world in one layer: the skies in one, all others in
/// another.
pub struct ObjectLayer<R: ModelRules> {
    /// Shared with the editor, which builds with it on a worker. The drawing
    /// side never locks it.
    pub models: Arc<Mutex<ObjectModelBuilder<R>>>,
    /// The sheets the objects wear. `finish` takes it out: it is a feature of
    /// its own.
    pub cloth: Option<ClothLayer>,
    /// [`Layer::Objects`] or [`Layer::Sky`].
    layer: Layer,
    throttle: Throttle,
    /// By object index; an object of the other layer has an empty row.
    rows: Vec<ObjectRow>,
    /// The sky's index, its object and what hangs from it. Only in the sky's
    /// layer.
    skies: Vec<(u16, Vec<ObjectIndex>)>,
}

/// The instances of one object. An object that shows nothing has none, but
/// keeps its row.
#[derive(Debug, Clone, Default)]
pub struct ObjectSlots {
    pub model: Option<Arc<ModelMeshes>>,
    /// Scene slot, and index into the model's meshes.
    pub near: Vec<(u32, u16)>,
    /// Halo 3 and ODST: the `lod render model`, hidden while the near one
    /// shows. (An imposter is not one: its instances belong to the imposters.)
    pub far_model: Option<Arc<ModelMeshes>>,
    pub far: Vec<(u32, u16)>,
    /// The worker's replacement shield draws, when it rebuilt this object.
    pub(crate) shields: Option<Vec<ShieldDraw>>,
    pub(crate) imposter: Option<EditedImposter>,
    pub(crate) sky: Option<u16>,
}

/// How much farther a level's performance throttle lets its objects be seen, 1
/// without one.
#[derive(Debug, Clone, Copy)]
struct Throttle {
    object: DistanceScales,
    /// The distance modifier for pieces a model places as instances.
    pieces: f32,
}

static NO_SLOTS: ObjectSlots = ObjectSlots {
    model: None, near: Vec::new(), far_model: None, far: Vec::new(), shields: None, imposter: None, sky: None,
};

impl ObjectSlots {
    fn holds(&self, slot: u32) -> bool {
        self.near.iter().chain(&self.far).any(|(own, _)| *own == slot)
    }

    fn is_empty(&self) -> bool {
        self.near.is_empty() && self.far.is_empty()
    }
}

#[derive(Debug, Clone, Default)]
struct ObjectRow {
    slots: ObjectSlots,
    forms: FormsByModel,
    generation: u64,
}

#[derive(Debug, Clone, Default)]
struct FormsByModel {
    permutations: Arc<[Option<u16>]>,
    instances: u128,
    near: Arc<Forms>,
    far: Arc<Forms>,
}

impl FormsByModel {
    fn matches(&self, state: &ObjectState) -> bool {
        self.instances == state.instances && (Arc::ptr_eq(&self.permutations, &state.permutations) || self.permutations == state.permutations)
    }

    fn of(objects: &LevelObjects, states: &ObjectStates, object: ObjectIndex, layer: Layer, slots: &ObjectSlots) -> Self {
        let state = states.row(object);
        let [near, far] = wanted(objects, states, object, layer);
        let forms = |meshes: &Option<Arc<ModelMeshes>>, slots: &[(u32, u16)], wanted: Option<Wanted<'_>>| {
            let (Some(meshes), Some(wanted)) = (meshes, wanted) else { return Arc::default() };
            let levels = choices(objects.game, meshes, &wanted.choice);
            Arc::new(Forms::of(meshes, &levels, slots.iter().map(|(_, mesh)| *mesh)))
        };
        Self {
            permutations: Arc::clone(&state.permutations),
            instances: state.instances,
            near: forms(&slots.model, &slots.near, near),
            far: forms(&slots.far_model, &slots.far, far),
        }
    }
}

fn lock<T>(held: &Mutex<T>) -> MutexGuard<'_, T> {
    held.lock().unwrap_or_else(PoisonError::into_inner)
}

// ------------------------------------------------------------ what a mesh shows

/// Levels of detail that a model of the game can have.
fn levels_of(game: GameId) -> u8 {
    match game {
        GameId::HaloCe => 5,
        GameId::Halo2 => 6,
        GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::Halo2Amp
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => 1,
    }
}

/// Parts by index, ascending.
#[derive(Debug, Clone, PartialEq)]
struct PartList {
    parts: Arc<[u16]>,
    /// These are all parts of the mesh.
    all: bool,
}

impl PartList {
    fn is(&self, choice: &PartChoice) -> bool {
        match choice {
            PartChoice::All => self.all,
            PartChoice::Some(parts) => Arc::ptr_eq(parts, &self.parts) || **parts == *self.parts,
            PartChoice::None => false,
        }
    }
}

/// What one instance shows at one level of detail, by which of the detail parts
/// have left: bit 0 the mid range ones, bit 1 the close ones, as
/// [`detail_gone`] counts them. `None`: nothing of the mesh.
#[derive(Debug, Clone, Default, PartialEq)]
struct Form([Option<PartList>; 4]);

impl Form {
    /// `shown`: the choice at this level with every detail part.
    fn of(parts: &[ModelPart], shown: &PartChoice) -> Self {
        let all = || (0..parts.len() as u16).collect::<Arc<[u16]>>();
        let whole = match shown {
            PartChoice::All => all(),
            PartChoice::Some(parts) => Arc::clone(parts),
            PartChoice::None => return Self::default(),
        };
        // A twin repeats the part before it and leaves with it.
        let mut kinds = Vec::with_capacity(parts.len());
        for part in parts {
            kinds.push(match part.role {
                PartRole::Drawn | PartRole::Decal => 0,
                PartRole::Detail { size } => {
                    if size < 0.5 {
                        1
                    } else {
                        2
                    }
                }
                PartRole::Twin => kinds.last().copied().unwrap_or(0),
            });
        }
        let kind = |part: &u16| kinds.get(usize::from(*part)).copied().unwrap_or(0);
        Self(std::array::from_fn(|gone| {
            let list: Arc<[u16]> = if whole.iter().any(|part| kind(part) & gone != 0) {
                whole.iter().copied().filter(|part| kind(part) & gone == 0).collect()
            } else {
                Arc::clone(&whole)
            };
            (!list.is_empty()).then(|| PartList { all: list.len() == parts.len(), parts: list })
        }))
    }
}

/// What the instances of one object show, for objects that look alike the same.
#[derive(Debug, Default)]
struct Forms {
    /// By level of detail, then as the slots are listed.
    levels: Vec<Vec<Form>>,
    /// As the slots are listed: the mesh is made of the pieces that the model
    /// places as instances, which leave before the rest of it.
    pieces: Vec<bool>,
}

impl Forms {
    /// `levels`: [`choices`] of the model. `slots`: the index of each slot's
    /// mesh in it.
    fn of(meshes: &ModelMeshes, levels: &[Vec<(u16, PartChoice)>], slots: impl Iterator<Item = u16> + Clone) -> Self {
        let parts = |mesh: u16| meshes.meshes.get(usize::from(mesh)).map_or(&[][..], |mesh| mesh.parts.as_slice());
        let form = |chosen: &[(u16, PartChoice)], mesh: u16| {
            let shown = chosen.binary_search_by_key(&mesh, |(at, _)| *at).ok().map(|at| &chosen[at].1);
            Form::of(parts(mesh), shown.unwrap_or(&PartChoice::None))
        };
        Self {
            levels: levels.iter().map(|chosen| slots.clone().map(|mesh| form(chosen, mesh)).collect()).collect(),
            pieces: slots.map(|mesh| parts(mesh).iter().any(|part| part.instance.is_some())).collect(),
        }
    }

    /// What each slot shows, and whether it is one of the placed pieces. A model
    /// that has fewer levels shows its last one.
    fn at(&self, level: u8) -> impl Iterator<Item = (&Form, bool)> {
        let last = self.levels.len().saturating_sub(1);
        self.levels.get(usize::from(level).min(last)).into_iter().flatten().zip(self.pieces.iter().copied())
    }
}

/// What the model shows at each level of detail that `choice` asks for.
fn choices(game: GameId, meshes: &ModelMeshes, choice: &OwnedModelChoice) -> Vec<Vec<(u16, PartChoice)>> {
    (0..levels_of(game))
        .filter(|level| choice.levels & (1 << level) != 0)
        .map(|level| meshes.choose(&ModelChoice { permutations: &choice.permutations, instances: choice.instances, level }))
        .collect()
}

/// The meshes that show at any level, in mesh order, each with what it shows at
/// the finest.
fn shown_meshes(levels: &[Vec<(u16, PartChoice)>]) -> Vec<(u16, PartChoice)> {
    let mut shown = levels.first().cloned().unwrap_or_default();
    for (mesh, _) in levels.iter().skip(1).flatten() {
        if let Err(at) = shown.binary_search_by_key(mesh, |(at, _)| *at) {
            shown.insert(at, (*mesh, PartChoice::None));
        }
    }
    shown
}

// ------------------------------------------------------------ placing an object

/// What an object asks of one model.
struct Wanted<'a> {
    model: &'a Arc<ObjectModel>,
    choice: OwnedModelChoice,
}

/// What an object asks of its own model and of the far one that is a render
/// model.
fn wanted<'a>(objects: &'a LevelObjects, states: &ObjectStates, object: ObjectIndex, layer: Layer) -> [Option<Wanted<'a>>; 2] {
    let Some(model) = objects.model_of(object) else { return [None, None] };
    let state = states.row(object);
    let permutations = Arc::clone(&state.permutations);
    // A sky is drawn whole at any distance.
    let levels = if layer == Layer::Sky { 1 } else { u8::MAX };
    let far = match objects.definition_of(object).and_then(|definition| definition.far_model.as_ref()) {
        Some(far) if layer != Layer::Sky => match far.kind {
            FarModelKind::LodRenderModel => {
                let (permutations, instances) = same_names(model, &far.model, &permutations, state.instances);
                Some(Wanted { model: &far.model, choice: OwnedModelChoice { permutations, instances, levels } })
            }
            FarModelKind::Imposter(_) => None,
        },
        Some(_) | None => None,
    };
    [Some(Wanted { model, choice: OwnedModelChoice { permutations, instances: state.instances, levels } }), far]
}

/// What `far` shows of an object that shows `permutations` and `instances` of
/// `near`: whatever has the same name. A region or an instance that `near` does
/// not have is drawn, a region by its first permutation.
fn same_names(near: &ObjectModel, far: &ObjectModel, permutations: &[Option<u16>], instances: u128) -> (Arc<[Option<u16>]>, u128) {
    let regions = far.regions.iter().map(|region| {
        let Some(at) = near.regions.iter().position(|own| own.name.eq_ignore_ascii_case(&region.name)) else { return Some(0) };
        let chosen = permutations.get(at).copied().unwrap_or(Some(0))?;
        let name = &near.regions[at].permutations.get(usize::from(chosen))?.name;
        let same = region.permutations.iter().position(|own| own.name.eq_ignore_ascii_case(name));
        Some(same.map_or(0, |at| at as u16))
    });
    let mut chosen = 0;
    for (at, name) in far.instance_names.iter().take(128).enumerate() {
        let own = near.instance_names.iter().take(128).position(|own| own.eq_ignore_ascii_case(name));
        if own.is_none_or(|own| instances & (1 << own) != 0) {
            chosen |= 1 << at;
        }
    }
    (regions.collect(), chosen)
}

/// The order of an object's see-through parts by region. Its far model takes the
/// same one.
fn order_of(tags: &Tags, game: GameId, objects: &LevelObjects, object: ObjectIndex) -> RegionOrder {
    let (Some(row), Some(definition)) = (objects.get(object), objects.definition_of(object)) else { return RegionOrder::default() };
    RegionOrder::of(tags, game, definition, definition.variant(&row.variant))
}

/// One object on its way into the scene.
struct Placing<'a> {
    object: ObjectIndex,
    order: RegionOrder,
    models: [Option<Wanted<'a>>; 2],
}

impl<'a> Placing<'a> {
    fn of(tags: &Tags, game: GameId, objects: &'a LevelObjects, states: &ObjectStates, object: ObjectIndex, layer: Layer) -> Self {
        Self { object, order: order_of(tags, game, objects, object), models: wanted(objects, states, object, layer) }
    }

    fn requests(&self) -> impl Iterator<Item = (&'a Arc<ObjectModel>, &RegionOrder, WantedParts)> {
        self.models.iter().flatten().map(move |wanted| (wanted.model, &self.order, WantedParts::Of(vec![wanted.choice.clone()])))
    }
}

/// Puts objects into a scene once their models are built.
struct Placer<'a> {
    game: GameId,
    objects: &'a LevelObjects,
    states: &'a ObjectStates,
    layer: Layer,
    /// By model and choice: what the objects that look alike share. Only looked
    /// up, never walked.
    looks: HashMap<LookKey, Look>,
}

/// Mesh list address, region permutations, and instance mask.
type LookKey = (usize, Arc<[Option<u16>]>, u128);

/// The meshes an object gets an instance of, with what each shows at rest, and
/// what they show at every level.
type Look = (Arc<[(u16, PartChoice)]>, Arc<Forms>);

impl<'a> Placer<'a> {
    fn new(game: GameId, objects: &'a LevelObjects, states: &'a ObjectStates, layer: Layer) -> Self {
        Self { game, objects, states, layer, looks: HashMap::new() }
    }

    fn look(&mut self, meshes: &Arc<ModelMeshes>, choice: &OwnedModelChoice) -> Look {
        // The caller holds every list of meshes until all objects are placed, so
        // an address names one list.
        let key = (Arc::as_ptr(meshes) as usize, Arc::clone(&choice.permutations), choice.instances);
        let game = self.game;
        let look = self.looks.entry(key).or_insert_with(|| {
            let levels = choices(game, meshes, choice);
            let shown = shown_meshes(&levels);
            let forms = Forms::of(meshes, &levels, shown.iter().map(|(mesh, _)| *mesh));
            (shown.into(), Arc::new(forms))
        });
        look.clone()
    }

    /// `built`: the meshes of the models that `placing` asked for, in that
    /// order.
    fn place(&mut self, sink: &mut SceneSink, placing: &Placing<'_>, mut built: impl Iterator<Item = Arc<ModelMeshes>>) -> ObjectRow {
        let mut row = ObjectRow::default();
        let state = self.states.row(placing.object);
        row.forms.permutations = Arc::clone(&state.permutations);
        row.forms.instances = state.instances;
        let [near, far] = &placing.models;
        if let Some((wanted, meshes)) = near.as_ref().and_then(|wanted| Some((wanted, built.next()?))) {
            let (shown, forms) = self.look(&meshes, &wanted.choice);
            row.slots.near = self.instances(sink, placing.object, &meshes, shown.iter().cloned());
            row.forms.near = forms;
            row.slots.model = Some(meshes);
        }
        if let Some((wanted, meshes)) = far.as_ref().and_then(|wanted| Some((wanted, built.next()?))) {
            let (shown, forms) = self.look(&meshes, &wanted.choice);
            // At rest the object stands near.
            row.slots.far = self.instances(sink, placing.object, &meshes, shown.iter().map(|(mesh, _)| (*mesh, PartChoice::None)));
            row.forms.far = forms;
            row.slots.far_model = Some(meshes);
        }
        row
    }

    fn instances(
        &self,
        sink: &mut SceneSink,
        object: ObjectIndex,
        meshes: &ModelMeshes,
        shown: impl Iterator<Item = (u16, PartChoice)>,
    ) -> Vec<(u32, u16)> {
        let state = self.states.row(object);
        let is_sky = self.layer == Layer::Sky;
        let mut slots = Vec::new();
        for (at, parts) in shown {
            let Some(mesh) = meshes.meshes.get(usize::from(at)) else { continue };
            let slot = sink.instance(Instance {
                mesh: mesh.mesh,
                transform: state.transform,
                // Both are in the object's row.
                lighting: InstanceLighting::None,
                fade: FadeRange::default(),
                cubemap: state.cubemaps.current.map(|cubemap| cubemap.bitmap_index),
                cluster: state.cluster.filter(|_| !is_sky).map(|at| (at.bsp, at.cluster)),
                tags: if is_sky { sky_tags(self.game) } else { object_tags(self.objects, object) },
                pick: PickId::object(object.0),
                object: Some(object),
                parts,
                layer: self.layer,
            });
            slots.push((slot, at));
        }
        slots
    }
}

/// What the meshes of an object outside the sky are marked with. The types a
/// scope shows in green are those of the table at `0x141053740` (Halo 3
/// Sapien), `0x1410FD7C0` (ODST) and `0x141B16C30` (Reach). Reach leaves out a
/// unit with a time of death (`0x140AE7450`), and one placed `dead` dies as it
/// is placed (`0x1410BC270`).
pub(crate) fn object_tags(objects: &LevelObjects, object: ObjectIndex) -> DrawableTags {
    let is_scope_target = matches!(objects.game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach)
        && objects.get(object).is_some_and(|row| match row.kind {
            ObjectType::Weapon | ObjectType::Creature => true,
            ObjectType::Biped | ObjectType::Vehicle | ObjectType::Giant => {
                objects.game != GameId::HaloReach || row.placed.life != Life::PlacedDead
            }
            _ => false,
        });
    if is_scope_target { DrawableTags::OBJECT.union(DrawableTags::SCOPE_TARGET) } else { DrawableTags::OBJECT }
}

/// The instances of one object, for a load and for an edit. Tags are read only
/// for a model that `models` has never built.
pub fn place_object<R: ModelRules>(
    models: &mut ObjectModelBuilder<R>,
    sink: &mut SceneSink,
    cx: &MaterialBuild<'_>,
    objects: &LevelObjects,
    states: &ObjectStates,
    object: ObjectIndex,
    layer: Layer,
) -> Result<ObjectSlots, TagLoadError> {
    let placing = Placing::of(cx.tags, cx.game, objects, states, object, layer);
    let requests: Vec<_> = placing.requests().collect();
    let built = models.meshes(sink, cx, &requests)?;
    Ok(Placer::new(cx.game, objects, states, layer).place(sink, &placing, built.into_iter()).slots)
}

/// Gives the studio's newly built meshes an instance that can be selected by
/// a live variant change. They start hidden and take the object's row.
pub(super) fn complete_slots(
    sink: &mut SceneSink,
    states: &ObjectStates,
    object: ObjectIndex,
    model: &ModelMeshes,
    slots: &mut Vec<(u32, u16)>,
) {
    let objects = states.objects();
    let unplaced: Vec<_> = (0..=u16::MAX)
        .zip(&model.meshes)
        .map(|(at, _)| at)
        .filter(|at| !slots.iter().any(|(_, placed)| placed == at))
        .collect();
    let placer = Placer::new(objects.game, objects, states, Layer::Objects);
    slots.extend(placer.instances(sink, object, model, unplaced.into_iter().map(|mesh| (mesh, PartChoice::None))));
}

impl<R: ModelRules> ObjectLayer<R> {
    /// One instance per mesh that an object can show, in object order; children
    /// follow their parent as [`LevelObjects`] lists them. With `sky` the
    /// scenario's skies, each with what hangs from it; without, everything else.
    /// Rows and objects are the load's own ([`LoadCx::states`]).
    pub fn build(cx: &LoadCx<'_>, rules: R, sky: bool) -> Result<(SceneSink, Self), LoadError> {
        let game = cx.known_game()?;
        let materials = cx.materials()?;
        let objects = &**cx.states.objects();
        let layer = if sky { Layer::Sky } else { Layer::Objects };
        let mut skies = cx.level.map(|level| skies_of(level, objects)).unwrap_or_default();
        let members: Vec<ObjectIndex> = if sky {
            skies.iter().flat_map(|(_, objects)| objects).copied().collect()
        } else {
            let mut of_a_sky = vec![false; objects.objects.len()];
            for object in skies.iter().flat_map(|(_, objects)| objects) {
                of_a_sky[object.at()] = true;
            }
            skies.clear();
            objects.iter().map(|(object, _)| object).filter(|object| !of_a_sky[object.at()]).collect()
        };

        let mut sink = SceneSink::default();
        let mut models = ObjectModelBuilder::new(rules);
        let placings: Vec<Placing<'_>> = members.iter().map(|&object| Placing::of(cx.tags, game, objects, cx.states, object, layer)).collect();
        let halo2 = cx.level.filter(|_| game == GameId::Halo2 && !sky);
        let requests: Vec<_> = placings.iter().flat_map(|placing| {
            let scenery = halo2.and_then(|level| SceneryBucket::of(level, cx.states, placing.object));
            placing.requests().map(move |(model, order, parts)| (model, order, parts, scenery))
        }).collect();
        let built = models.placed_meshes(&mut sink, materials, &requests)?;
        let mut rows = vec![ObjectRow::default(); objects.objects.len()];
        let mut placer = Placer::new(game, objects, cx.states, layer);
        let mut next = built.iter().cloned();
        for placing in &placings {
            rows[placing.object.at()] = placer.place(&mut sink, placing, next.by_ref());
        }
        let cloth = if sky { None } else { ClothLayer::build(cx, &mut sink, &mut models)? };
        let throttle = Throttle {
            object: object_throttle(cx),
            pieces: cx.level.and_then(|level| {
                let set = &level.throttles.set;
                match game {
                    GameId::HaloReach => set.object_instance_fade_modifier,
                    _ => set.instance_lod_scale,
                }
            }).unwrap_or(1.0),
        };
        Ok((sink, Self { models: Arc::new(Mutex::new(models)), cloth, layer, throttle, rows, skies }))
    }

    pub fn slots(&self, object: ObjectIndex) -> &ObjectSlots {
        self.rows.get(object.at()).map_or(&NO_SLOTS, |row| &row.slots)
    }

    /// Of the skies in this layer, leaves the instances of `sky` in `visible`,
    /// whole and in slot order, and takes those of the others out. `None`: no
    /// sky is in view.
    pub fn show_sky(&self, visible: &mut VisibleLevel, sky: Option<u16>) {
        let slots = |object: &ObjectIndex| self.slots(*object).near.iter().map(|(slot, _)| *slot);
        let skies: Vec<(u16, Vec<u32>)> = self.skies.iter().map(|(sky, objects)| (*sky, objects.iter().flat_map(slots).collect())).collect();
        keep_visible_sky(&mut visible.set, &skies, sky);
    }

    /// After an edit: the new instances, and what the touched objects show now.
    fn follow(&mut self, world: WorldRef<'_>, edit: &EditReport) {
        // A drag comes here in every frame, and a place is in the row.
        if edit.moved_only {
            return;
        }
        let objects = &**world.objects.objects();
        if self.rows.len() < objects.objects.len() {
            self.rows.resize_with(objects.objects.len(), ObjectRow::default);
        }
        if self.layer == Layer::Sky {
            for (_, members) in &mut self.skies {
                members.retain(|object| object.at() < world.objects.len() && world.objects.row(*object).shown);
            }
        }
        for (object, slots) in &edit.placed {
            let Some(row) = self.rows.get_mut(object.at()) else { continue };
            // An object without instances stays where it was.
            let mine = match slots.near.iter().chain(&slots.far).next() {
                Some((slot, _)) => world.instance(*slot).layer == self.layer,
                None => !row.slots.is_empty(),
            };
            row.slots = if mine {
                ObjectSlots {
                    model: slots.model.clone(), near: slots.near.clone(), far_model: slots.far_model.clone(), far: slots.far.clone(),
                    ..ObjectSlots::default()
                }
            } else {
                ObjectSlots::default()
            };
            if self.layer == Layer::Sky && world.assets.kind == WorldKind::Level {
                for (_, members) in &mut self.skies {
                    members.retain(|member| member != object);
                }
                if let Some(sky) = slots.sky {
                    let group = match self.skies.binary_search_by_key(&sky, |(index, _)| *index) {
                        Ok(at) => at,
                        Err(at) => {
                            self.skies.insert(at, (sky, Vec::new()));
                            at
                        }
                    };
                    let members = &mut self.skies[group].1;
                    members.push(*object);
                }
            }
        }
        let mut touched: Vec<ObjectIndex> = edit.objects.iter().chain(edit.placed.iter().map(|(object, _)| object)).copied().collect();
        touched.sort_unstable();
        touched.dedup();
        for object in touched {
            if object.at() >= world.objects.len() {
                continue;
            }
            let Some(row) = self.rows.get_mut(object.at()) else { continue };
            row.forms = FormsByModel::of(objects, world.objects, object, self.layer, &row.slots);
            row.generation = row.generation.wrapping_add(1);
        }
    }
}

impl<R: ModelRules> LayerOutput for ObjectLayer<R> {
    fn rebase(&mut self, at: SceneBase) {
        let moved = lock(&self.models).rebase(at);
        for row in &mut self.rows {
            let slots = &mut row.slots;
            for (slot, _) in slots.near.iter_mut().chain(&mut slots.far) {
                *slot += at.instance;
            }
            for model in [&mut slots.model, &mut slots.far_model].into_iter().flatten() {
                if let Some(rebased) = moved.get(&Arc::as_ptr(model)) {
                    *model = Arc::clone(rebased);
                }
            }
        }
        if let Some(cloth) = &mut self.cloth {
            cloth.rebase(at);
        }
    }

    /// Gathered into the world's assets before `finish` takes `cloth` out.
    fn sheets(&self) -> Option<SheetSwitches> {
        self.cloth.as_ref().map(ClothLayer::switches)
    }
}

macro_rules! object_feature {
    ($($game:ty),+) => {$(
        impl<R: ModelRules> FrameFeature<$game> for ObjectLayer<R> {
            fn view(&self, _cx: &ViewContext<'_>, state: &mut <$game as FrameGame>::ViewState, out: &mut <$game as FrameGame>::View) {
                // `GameFrame::visible` has chosen; whoever draws reads the view.
                if self.layer == Layer::Objects {
                    out.objects = state.objects.clone();
                }
            }

            fn stages(&self, _cx: &FrameContext<'_>, _out: &mut StageList<$game>) {}

            fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
                self.follow(cx.world, edit);
            }
        }
    )+};
}

object_feature!(Halo1Game, Halo2Game, Halo3Game, ReachGame, Halo4Game);

// ------------------------------------------------------------ what a view shows

/// What a view shows of the objects: made in `GameFrame::visible`, kept in the
/// game's view state (Halo CE holds a level of detail by 10 %), read by every
/// stage that draws objects. The rule is the same for a level and for the
/// preview of an object.
#[derive(Debug, Clone, Default)]
pub struct ObjectView {
    /// By object index. An object that the view did not reach stands whole.
    pub choice: Arc<[ObjectLod]>,
    /// Part selections changed live in the studio, keyed by the object they affect.
    live: Arc<HashMap<ObjectIndex, LiveForms>>,
}

#[derive(Debug, Clone)]
struct LiveForms {
    generation: u64,
    forms: FormsByModel,
}

const WHOLE: ObjectLod = ObjectLod { near: 1.0, far: 0.0, shadow: 1.0, level: 0, detail: [1.0; 2] };

impl ObjectView {
    /// Works out the level of detail of every object that `visible` reached and
    /// writes it into `visible`: the fades of its instances, those of its far
    /// model in their place, and the parts where they differ from what the
    /// instance shows at rest. An object that is gone at this distance is taken
    /// out. The instances of one object follow each other from where the first
    /// one stood; all others keep their place.
    pub fn choose<R: ModelRules>(cx: &ViewContext<'_>, layer: &ObjectLayer<R>, previous: &ObjectView, visible: &mut VisibleLevel) -> Self {
        let (world, states) = (cx.world, cx.world.objects);
        let objects = &**states.objects();
        let by_hand = cx.input.studio.as_deref().map_or(ShownModel::ByDistance, |studio| studio.shown);
        let level = |at: usize| previous.choice.get(at).map(|lod| lod.level);
        let mut choice: Vec<ObjectLod> = (0..states.len()).map(|at| ObjectLod { level: level(at).unwrap_or(0), ..WHOLE }).collect();
        let mut state = vec![Reached::No; states.len()];
        let mut live = HashMap::new();

        let set = std::mem::take(&mut visible.set);
        let mut shown = Shown { instances: Vec::with_capacity(set.instances.len()), parts: set.parts };
        for (slot, fade) in set.instances {
            let row = world.instance(slot);
            let Some(object) = row.object.filter(|object| row.layer == Layer::Objects && object.at() < states.len()) else {
                shown.instances.push((slot, fade));
                continue;
            };
            let at = object.at();
            let own = layer.slots(object).holds(slot);
            let shield = row.tags.intersects(DrawableTags::SHIELD);
            if row.tags.intersects(CLOTH) && world.assets.sheets.hides(slot, states) {
                // A sheet the editor hides.
                continue;
            }
            if !own && !shield && !row.tags.intersects(CLOTH) {
                // Its shadow, shield or imposter: each has a rule of its own.
                shown.instances.push((slot, fade));
                continue;
            }
            let view = &cx.input.view;
            if state[at] == Reached::No {
                state[at] = Reached::Chosen;
                let has_far = objects.definition_of(object).is_some_and(|definition| definition.far_model.is_some());
                choice[at] = shown_by_hand(by_hand, has_far).unwrap_or_else(|| object_lod(states, object, view, layer.throttle.object, level(at)));
            }
            let lod = &choice[at];
            if !own {
                // A shield-only object has no model instance to supply its fade.
                let fade = if shield { lod.near } else { lod.near.max(lod.far) };
                if fade > 0.0 {
                    shown.instances.push((slot, fade));
                }
            } else if state[at] == Reached::Chosen {
                state[at] = Reached::Listed;
                let pieces = || match by_hand {
                    ShownModel::ByDistance => pieces_alpha(states, object, view, layer.throttle.pieces),
                    ShownModel::Model | ShownModel::FarModel | ShownModel::Imposter => 1.0,
                };
                let row = &layer.rows[at];
                let state = states.row(object);
                let forms = if world.assets.kind == WorldKind::Object && !row.forms.matches(state) {
                    let kept = previous.live.get(&object).filter(|forms| forms.generation == row.generation && forms.forms.matches(state));
                    let forms = kept.cloned().unwrap_or_else(|| LiveForms {
                        generation: row.generation,
                        forms: FormsByModel::of(objects, states, object, layer.layer, &row.slots),
                    });
                    &live.entry(object).or_insert(forms).forms
                } else {
                    &row.forms
                };
                row.show(forms, lod, pieces, |slot| &world.instance(slot).parts, &mut shown);
            }
        }
        shown.parts.sort_unstable_by_key(|(slot, _)| *slot);
        visible.set.instances = shown.instances;
        visible.set.parts = shown.parts;
        let live = if live.is_empty() && previous.live.is_empty() { Arc::clone(&previous.live) } else { Arc::new(live) };
        Self { choice: choice.into(), live }
    }
}

/// How far [`ObjectView::choose`] has come with an object.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Reached {
    No,
    Chosen,
    /// All its instances are in the list.
    Listed,
}

/// The two lists of a `VisibleSet`, being made.
struct Shown {
    instances: Vec<(u32, f32)>,
    parts: Vec<(u32, Arc<[u16]>)>,
}

impl ObjectRow {
    /// Lists what `lod` shows of the object. `pieces`: the alpha of the pieces a
    /// model places as instances, at this distance. `rest`: the parts that a
    /// slot's instance shows by itself.
    fn show<'a>(&self, forms: &FormsByModel, lod: &ObjectLod, pieces: impl Fn() -> f32, rest: impl Fn(u32) -> &'a PartChoice, out: &mut Shown) {
        let gone = detail_gone(lod.detail);
        for (alpha, slots, forms) in [(lod.near, &self.slots.near, forms.near.at(lod.level)), (lod.far, &self.slots.far, forms.far.at(0))] {
            if alpha <= 0.0 {
                continue;
            }
            for ((slot, _), (form, is_pieces)) in slots.iter().zip(forms) {
                let Some(list) = &form.0[gone] else { continue };
                let alpha = if is_pieces { alpha.min(pieces()) } else { alpha };
                if alpha <= 0.0 {
                    continue;
                }
                out.instances.push((*slot, alpha));
                if !list.is(rest(*slot)) {
                    out.parts.push((*slot, Arc::clone(&list.parts)));
                }
            }
        }
    }
}

/// Which detail parts have left, as [`Form`] counts them. A part that is still
/// there is drawn with the object's alpha and not with its own (Reach MCC
/// 0x140882B90, Halo 4 0x140C7D150: a byte of 0 sets a bit, and a part whose
/// flag meets it is skipped).
fn detail_gone(detail: [f32; 2]) -> usize {
    let [middle, close] = detail.map(|alpha| usize::from(alpha <= 0.0));
    middle | close << 1
}

/// What `view` shows of `object` by distance. `throttle`: the level's scale of
/// object distances. `previous`: the level of detail that the view showed last.
fn object_lod(states: &ObjectStates, object: ObjectIndex, view: &View, throttle: DistanceScales, previous: Option<u8>) -> ObjectLod {
    let Some(row) = states.objects().get(object) else { return WHOLE };
    match row.fade {
        ObjectFade::None => WHOLE,
        ObjectFade::Own => own_lod(states, object, view, throttle, previous),
        ObjectFade::Root if row.root == object => own_lod(states, object, view, throttle, previous),
        ObjectFade::Root => carried_lod(own_lod(states, object, view, throttle, previous), own_lod(states, row.root, view, throttle, None)),
    }
}

/// Whether distance has taken `object` out of `view`, its model and its far
/// model both, or it is hidden. Its widgets go with it (Halo 2 0x6732C0), while
/// its lights, flares and sounds stay.
pub(crate) fn is_gone(states: &ObjectStates, object: ObjectIndex, view: &View, throttle: DistanceScales) -> bool {
    if object.at() >= states.len() || !states.row(object).shown {
        return true;
    }
    let lod = object_lod(states, object, view, throttle, None);
    lod.near.max(lod.far) <= 0.0
}

/// Object distance modifiers from the level's performance throttle.
pub(crate) fn object_throttle(cx: &LoadCx<'_>) -> DistanceScales {
    let Some(level) = cx.level else { return DistanceScales::default() };
    let set = &level.throttles.set;
    DistanceScales {
        throttle: set.object_lod_scale.unwrap_or(1.0),
        detail: set.object_detail_fade_modifier.unwrap_or(1.0),
        cutoff_offset: set.object_imposter_cutoff_offset.unwrap_or(0.0),
        ..DistanceScales::default()
    }
}

/// `object` by its own sphere and its own model's distances.
fn own_lod(states: &ObjectStates, object: ObjectIndex, view: &View, throttle: DistanceScales, previous: Option<u8>) -> ObjectLod {
    let Some((distances, sphere)) = measured(states, object) else { return WHOLE };
    let scales = DistanceScales { fov: object_lod_scale(states.objects().game, view), dead: dead_scale(states, object), ..throttle };
    distances.lod(&sphere, view, &scales, previous)
}

fn object_lod_scale(game: GameId, view: &View) -> f32 {
    match game {
        GameId::HaloReach => collection_lod_scale(view),
        _ => view.fov_scale,
    }
}

/// The distance from Reach on that the level of detail of `object` reads in
/// `view`, before a dead unit lengthens it: to its own sphere, times the view's
/// scale. Halo 4 keeps it in the object's render info (Sapien 0x140ADF81D,
/// `[+0x108]`). `None`: an object without a definition.
pub(crate) fn object_lod_distance_in(states: &ObjectStates, object: ObjectIndex, view: &View) -> Option<f32> {
    let (_, sphere) = measured(states, object)?;
    let distance = blam_sim::visibility::visibility_collection::object_lod_distance(view, sphere.center, sphere.radius);
    Some(distance * object_lod_scale(states.objects().game, view))
}

/// The distances of `object` and the sphere they are measured to: its own at the
/// place of its row. The row's sphere is grown over what the object carries, for
/// culling, and no distance is measured to that.
fn measured(states: &ObjectStates, object: ObjectIndex) -> Option<(&ObjectDistances, BoundingSphere)> {
    let definition = states.objects().definition_of(object)?;
    let row = states.row(object);
    let own = definition.cull_bounds.world(&row.transform);
    let radius = if own.radius > 0.0 { own.radius } else { row.sphere.radius };
    Some((&definition.distances, BoundingSphere { center: row.sphere.center, radius }))
}

/// How much more a distance counts for a unit that was placed dead.
fn dead_scale(states: &ObjectStates, object: ObjectIndex) -> f32 {
    match states.row(object).placed.life {
        Life::Alive => 1.0,
        Life::PlacedDead => GameRules::of(Some(states.objects().game)).objects.dead.fade_distance,
    }
}

/// The alpha of the pieces that the model of `object` places as instances (a
/// brute's straps and plates). `throttle`: the level's scale of their distance.
fn pieces_alpha(states: &ObjectStates, object: ObjectIndex, view: &View, throttle: f32) -> f32 {
    let game = states.objects().game;
    let (Some(family), Some((distances, sphere))) = (game.family(), measured(states, object)) else { return 1.0 };
    if let (GameId::HaloReach, ObjectDistances::Reach(lod)) = (game, distances) {
        return lod.reach_pieces_drawn(&sphere, view, throttle);
    }
    let disappear = distances.instance_disappear() * throttle / dead_scale(states, object);
    FadeRange::object_instance(family, &sphere, disappear).drawn(view, &sphere)
}

/// Halo 2 (0x81B3F0), Halo 3 (0x14067E2F0) and ODST ask the root once, with its
/// sphere and its model's distances, and all it carries goes with it. Level of
/// detail and far model are each object's own.
fn carried_lod(own: ObjectLod, root: ObjectLod) -> ObjectLod {
    let alpha = root.near.max(root.far);
    let (near, far) = if own.far > own.near { (0.0, alpha) } else { (alpha, 0.0) };
    ObjectLod { near, far, shadow: root.shadow, ..own }
}

/// The form that the panel of an object asks for. An object that has no other
/// one shows its model.
fn shown_by_hand(shown: ShownModel, has_far: bool) -> Option<ObjectLod> {
    match shown {
        ShownModel::ByDistance => None,
        ShownModel::Model => Some(WHOLE),
        ShownModel::FarModel | ShownModel::Imposter if has_far => Some(ObjectLod { near: 0.0, far: 1.0, ..WHOLE }),
        ShownModel::FarModel | ShownModel::Imposter => Some(WHOLE),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use blam_sim::objects::object_definitions::{ModelPermutation, ModelRegion};
    use blam_sim::objects::object_placement::{LevelObject, test_placed_object};
    use blam_sim::objects::placed_state::PlacedState;
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
    use blam_tags::math::real_math::Aabb;
    use blam_tags::{StoreId, TagKey};

    use super::*;
    use crate::render::render_mesh::MeshId;
    use crate::render::render_object_model::ModelMesh;

    fn part(levels: u8, role: PartRole) -> ModelPart {
        ModelPart { region: 0, permutation: 0, levels, instance: None, role }
    }

    /// Reach Sapien `0x140AE7450`.
    #[test]
    fn reachs_scope_leaves_dead_units_out() {
        let green = |game, kind, life| {
            let placed = PlacedState { life, ..PlacedState::default() };
            let object = LevelObject { kind, placed, ..test_placed_object(0, "", IDENTITY_TRANSFORM) };
            let objects = LevelObjects { game, objects: vec![object], ..LevelObjects::default() };
            object_tags(&objects, ObjectIndex(0)).intersects(DrawableTags::SCOPE_TARGET)
        };
        for kind in [ObjectType::Biped, ObjectType::Vehicle, ObjectType::Giant] {
            assert!(green(GameId::HaloReach, kind, Life::Alive));
            assert!(!green(GameId::HaloReach, kind, Life::PlacedDead));
        }
        assert!(green(GameId::HaloReach, ObjectType::Weapon, Life::PlacedDead), "only units die");
        assert!(green(GameId::Halo3, ObjectType::Biped, Life::PlacedDead));
    }

    fn model(meshes: Vec<Vec<ModelPart>>) -> ModelMeshes {
        ModelMeshes {
            model: TagKey::kit_file(StoreId::of(Path::new("object layer"), None, None), "objects\\test"),
            order: RegionOrder::default(),
            meshes: (0..).zip(meshes).map(|(mesh, parts)| ModelMesh { mesh: MeshId(mesh), parts }).collect(),
            bounds: Aabb::default(),
            bytes: 0,
        }
    }

    fn row(game: GameId, near: Vec<Vec<ModelPart>>, far: Vec<Vec<ModelPart>>) -> (ObjectRow, Vec<PartChoice>) {
        let choice = OwnedModelChoice { permutations: Arc::from([Some(0)]), instances: 1, levels: u8::MAX };
        let mut rest = Vec::new();
        let mut place = |meshes: Vec<Vec<ModelPart>>, far: bool| {
            let meshes = model(meshes);
            let levels = choices(game, &meshes, &choice);
            let shown = shown_meshes(&levels);
            let forms = Forms::of(&meshes, &levels, shown.iter().map(|(mesh, _)| *mesh));
            let first = rest.len() as u32;
            let slots = (first..).zip(&shown).map(|(slot, (mesh, _))| (slot, *mesh)).collect();
            rest.extend(shown.into_iter().map(|(_, parts)| if far { PartChoice::None } else { parts }));
            (slots, Arc::new(forms), Some(Arc::new(meshes)))
        };
        let (near_slots, near_forms, near_model) = place(near, false);
        let (far_slots, far_forms, far_model) = place(far, true);
        let slots = ObjectSlots { model: near_model, near: near_slots, far_model, far: far_slots, ..ObjectSlots::default() };
        (ObjectRow { slots, forms: FormsByModel { near: near_forms, far: far_forms, ..FormsByModel::default() }, generation: 0 }, rest)
    }

    type Listed = (Vec<(u32, f32)>, Vec<(u32, Vec<u16>)>);

    fn shown(row: &(ObjectRow, Vec<PartChoice>), lod: ObjectLod, pieces: f32) -> Listed {
        let mut out = Shown { instances: Vec::new(), parts: Vec::new() };
        row.0.show(&row.0.forms, &lod, || pieces, |slot| &row.1[slot as usize], &mut out);
        (out.instances, out.parts.into_iter().map(|(slot, parts)| (slot, parts.to_vec())).collect())
    }

    /// Halo 2: one mesh has parts of the two finest levels, another only those
    /// of the coarser ones.
    #[test]
    fn a_level_of_detail_brings_its_meshes_and_parts() {
        let drawn = PartRole::Drawn;
        let row = row(GameId::Halo2, vec![vec![part(0b1, drawn), part(0b10, drawn)], vec![part(0b11_1100, drawn)]], Vec::new());
        assert_eq!(row.1, [PartChoice::Some(Arc::from([0])), PartChoice::None]);
        let at = |level| shown(&row, ObjectLod { level, ..WHOLE }, 1.0);
        assert_eq!(at(0), (vec![(0, 1.0)], Vec::new()), "as the instance stands");
        assert_eq!(at(1), (vec![(0, 1.0)], vec![(0, vec![1])]));
        assert_eq!(at(2), (vec![(1, 1.0)], vec![(1, vec![0])]));
        assert_eq!(at(9), at(5), "past the last level");
    }

    #[test]
    fn the_far_model_takes_the_place_of_the_near_one() {
        let row = row(GameId::Halo3, vec![vec![part(u8::MAX, PartRole::Drawn)]], vec![vec![part(u8::MAX, PartRole::Drawn)]]);
        assert_eq!(shown(&row, WHOLE, 1.0), (vec![(0, 1.0)], Vec::new()));
        let far = ObjectLod { near: 0.0, far: 0.5, ..WHOLE };
        assert_eq!(shown(&row, far, 1.0), (vec![(1, 0.5)], vec![(1, vec![0])]));
        assert!(shown(&row, ObjectLod { near: 0.0, ..WHOLE }, 1.0).0.is_empty());
    }

    /// A brute's straps thin out while its body is still whole, and never show
    /// more of themselves than the body does.
    #[test]
    fn placed_pieces_leave_before_the_body() {
        let piece = ModelPart { instance: Some(0), ..part(u8::MAX, PartRole::Drawn) };
        let row = row(GameId::Halo3, vec![vec![part(u8::MAX, PartRole::Drawn)], vec![piece]], Vec::new());
        assert_eq!(shown(&row, WHOLE, 0.25).0, [(0, 1.0), (1, 0.25)]);
        assert_eq!(shown(&row, WHOLE, 0.0).0, [(0, 1.0)]);
        assert_eq!(shown(&row, ObjectLod { near: 0.5, ..WHOLE }, 1.0).0, [(0, 0.5), (1, 0.5)]);
    }

    #[test]
    fn reach_objects_use_the_collections_scale_floor() {
        let view = View { fov_scale: 0.000_5, ..View::default() };
        assert_eq!(object_lod_scale(GameId::HaloReach, &view), collection_lod_scale(&view));
        assert_eq!(object_lod_scale(GameId::Halo4, &view), view.fov_scale);
    }

    #[test]
    fn a_live_instance_mask_reselects_parts_of_the_same_mesh() {
        let piece = |instance| ModelPart { instance: Some(instance), ..part(u8::MAX, PartRole::Drawn) };
        let (row, rest) = row(GameId::Halo3, vec![vec![piece(0), piece(1)]], Vec::new());
        let model = row.slots.model.as_ref().expect("the shared mesh");
        let showing = |instances| {
            let levels = choices(GameId::Halo3, model, &OwnedModelChoice { permutations: Arc::from([Some(0)]), instances, levels: 1 });
            let forms = FormsByModel { near: Arc::new(Forms::of(model, &levels, [0].into_iter())), ..FormsByModel::default() };
            let mut out = Shown { instances: Vec::new(), parts: Vec::new() };
            row.show(&forms, &WHOLE, || 1.0, |slot| &rest[slot as usize], &mut out);
            (out.instances, out.parts.into_iter().map(|(slot, parts)| (slot, parts.to_vec())).collect::<Vec<_>>())
        };
        assert_eq!(rest, [PartChoice::Some(Arc::from([0]))]);
        assert_eq!(showing(1), (vec![(0, 1.0)], Vec::new()), "the instance already shows part 0");
        assert_eq!(showing(2), (vec![(0, 1.0)], vec![(0, vec![1])]));
        assert_eq!(showing(3), (vec![(0, 1.0)], vec![(0, vec![0, 1])]));
        assert!(showing(0).0.is_empty());
    }

    /// Detail parts leave when their own alpha is 0, each with the twin after
    /// it, and have the object's until then.
    #[test]
    fn detail_parts_leave_first() {
        let detail = |size| part(u8::MAX, PartRole::Detail { size });
        let twin = part(u8::MAX, PartRole::Twin);
        let mesh = vec![part(u8::MAX, PartRole::Drawn), detail(0.0), twin, detail(1.0), twin];
        let row = row(GameId::Halo4, vec![mesh, vec![detail(1.0)]], Vec::new());
        let at = |detail| shown(&row, ObjectLod { near: 0.5, detail, ..WHOLE }, 1.0);
        assert_eq!(at([0.1, 0.1]), (vec![(0, 0.5), (1, 0.5)], Vec::new()));
        assert_eq!(at([0.1, 0.0]), (vec![(0, 0.5)], vec![(0, vec![0, 1, 2])]));
        assert_eq!(at([0.0, 0.0]), (vec![(0, 0.5)], vec![(0, vec![0])]));
    }

    /// A turret with a far model of its own goes when its tank goes.
    #[test]
    fn a_carried_object_takes_the_alpha_of_its_root() {
        let own = ObjectLod { near: 0.0, far: 1.0, level: 0, ..WHOLE };
        let root = ObjectLod { near: 0.25, shadow: 0.5, ..WHOLE };
        assert_eq!(carried_lod(own, root), ObjectLod { near: 0.0, far: 0.25, shadow: 0.5, ..WHOLE });
        let gone_by_itself = ObjectLod { near: 0.0, far: 0.0, level: 3, ..WHOLE };
        assert_eq!(carried_lod(gone_by_itself, root), ObjectLod { near: 0.25, shadow: 0.5, level: 3, ..WHOLE });
    }

    #[test]
    fn a_far_model_shows_what_has_the_same_name() {
        let region = |name: &str, permutations: &[&str]| ModelRegion {
            name: name.to_owned(),
            permutations: permutations.iter().map(|name| ModelPermutation { name: (*name).to_owned(), sections: Vec::new() }).collect(),
        };
        let near = ObjectModel {
            regions: vec![region("hull", &["base", "damaged"]), region("glass", &["base"]), region("turret", &["base", "gauss"])],
            instance_names: vec!["strap".to_owned(), "box".to_owned()],
            ..ObjectModel::default()
        };
        let far = ObjectModel {
            regions: vec![region("turret", &["gauss", "base"]), region("Hull", &["base"]), region("glass", &["base"]), region("extra", &["base"])],
            instance_names: vec!["box".to_owned(), "strap".to_owned(), "lamp".to_owned()],
            ..ObjectModel::default()
        };
        let (permutations, instances) = same_names(&near, &far, &[Some(1), None, Some(1)], 0b10);
        assert_eq!(*permutations, [Some(0), Some(0), None, Some(0)]);
        assert_eq!(instances, 0b101);
    }

    /// With `BLAM_TEST_H3EK`: Halo 3's Covenant cruiser names an LOD render
    /// model (`cov_cruiser_lod`). It loads as the object's far model, draws in
    /// the near one's place when the page asks for the far model, and its
    /// meshes bind none of the cruiser's nodes past the last.
    #[test]
    fn a_shipped_model_carries_its_lod_model() {
        use blam_sim::objects::object_definitions::FarModelKind;
        use crate::harness::world_shot::WorldShot;

        let path = r"objects\vehicles\cov_cruiser\cov_cruiser";
        let Some(mut shot) = WorldShot::object(GameId::Halo3, (b"scen", path)) else { return };
        let world = &shot.preview.world;
        let objects = world.objects.objects();
        let (object, _) = objects.iter().find(|(object, _)| objects.definition_of(*object).is_some_and(|definition| definition.tag.path.eq_ignore_ascii_case(path))).expect("the cruiser");
        let definition = objects.definition_of(object).expect("its definition");
        let far = definition.far_model.as_ref().expect("an LOD model");
        assert!(matches!(far.kind, FarModelKind::LodRenderModel));
        assert!(far.model.render_model.path.ends_with("cov_cruiser_lod"), "{:?}", far.model.render_model);
        let nodes = definition.model.as_ref().expect("the cruiser's model").nodes.len();

        let camera = shot.opening_camera().view(blam_sim::game::game_rules::GameRules::of(Some(GameId::Halo3)).camera, [640, 360]);
        let mut input = shot.input(camera);
        let mut drawn = |shot: &mut WorldShot, shown: ShownModel| {
            let mut studio = crate::render::render_studio::StudioInput::clone(input.studio.as_deref().expect("an object page"));
            studio.shown = shown;
            input.studio = Some(Arc::new(studio));
            let frame = shot.frame(&input);
            let instances = &shot.preview.world.instances;
            let mut slots: Vec<u32> = frame.visible.set.instances.iter().map(|&(slot, _)| slot).filter(|&slot| instances.get(slot).object == Some(object)).collect();
            slots.sort_unstable();
            slots
        };
        let near = drawn(&mut shot, ShownModel::Model);
        let lod = drawn(&mut shot, ShownModel::FarModel);
        assert!(!near.is_empty() && !lod.is_empty(), "near {near:?}, far {lod:?}");
        assert!(lod.iter().all(|slot| !near.contains(slot)), "the far model draws in the near one's place: {near:?} {lod:?}");
        let world = &shot.preview.world;
        for slot in lod {
            let mesh = &world.assets.meshes[world.instances.get(slot).mesh.0 as usize].desc;
            assert!(mesh.nodes.iter().all(|&node| usize::from(node) < nodes.max(1)), "an LOD mesh binds past the cruiser's nodes: {:?}", mesh.nodes);
        }
    }
}
