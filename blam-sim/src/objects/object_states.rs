//! Poses and simulation state shared by rendering, attachments and sound.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, LazyLock};

use blam_tags::animation::AnimationType;
use blam_tags::game::GameId;
use blam_tags::math::{RealOrientation, RealPoint3d, RealQuaternion};
use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, affine_inverse, compose, translation};
use blam_tags::math::real_math::{BoundingSphere, length, minus};

use crate::animations::animation_ik::weapon::WeaponIk;
use crate::animations::animation_pose::{NodeMap, PosedSkeleton, RootMovement, SkeletonCache, pose_skeleton};
use crate::animations::clip_poses::{ClipPlay, ClipPose, ObjectClips, OverlayPlay, PlaybackClock};
use crate::animations::facial_animation::FacialSample;
use crate::animations::model_animations::{AnimationGraphChain, ClipRef};
use crate::cubemaps::cubemap::ObjectCubemaps;
use crate::devices::devices::{DeviceChange, DeviceDefinition, DeviceRest, GearRates, PositionClipRule, share_of_rate};
use crate::effects::effect_world::{CarriedNow, PartLocation};
use crate::effects::surroundings::StructureGround;
use crate::game::game_rules::GameRules;
use crate::game::game_time::AUTHORED_TICK_RATE;
use crate::game::world_clock::Step;
use crate::items::weapons::{WeaponDefinition, WeaponShots};
use crate::math::random_math::Random;
use crate::math::random_math_halo1::CeRandom;
use crate::models::models::{ModelVariant, VariantRoll};
use crate::objects::object_attachments::{Carried, CarriedSource};
use crate::objects::object_change_colors::{ColorPick, change_colors_at};
use crate::objects::object_definitions::{ObjectDefinition, ObjectModel, ObjectRole};
use crate::objects::object_functions::{FunctionInputs, WallClock};
use crate::objects::object_functions::names::{FunctionName, FunctionValue, FunctionsAt};
use crate::objects::object_functions::shield::{ShieldPlay, ShieldState};
use crate::objects::object_functions::state::{FunctionDriver, ObjectFunctionState, TurningGear};
use crate::objects::object_markers::{Follow, MarkerAt};
use crate::objects::object_placement::{LevelObject, LevelObjects, ObjectIndex, ObjectOrigin, ObjectType};
use crate::objects::object_rest_pose::{OverlayDrive, RestBase, armed_rest_animation, rest_suspension};
use crate::objects::objects::OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE;
use crate::objects::placed_state::{Life, PlacedState};
use crate::render::render_objects_static_lighting::Halo3ObjectLight;
use crate::render::render_objects_static_lighting_halo1::Halo1ObjectLight;
use crate::render::render_objects_static_lighting_halo2::Halo2ObjectLight;
use crate::render::render_objects_static_lighting_halo4::Halo4ObjectLight;
use crate::render::render_objects_static_lighting_reach::ReachObjectLight;
use crate::render::render_sky_halo1::{CeSkyAnimation, SkyAnimationRead};
use crate::render::render_view::View;
use crate::structures::cluster_partitions::ObjectLocationRetry;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::Tags;
use crate::units::unit_animation::UnitHolds;
use crate::units::vehicle_type_human_jeep::JeepExports;

pub use crate::objects::object_edits::ObjectStateEdit;

#[derive(Clone)]
pub struct ObjectStates {
    objects: Arc<LevelObjects>,
    rows: Arc<Vec<ObjectState>>,
    order: Arc<[ObjectIndex]>,
    time: f64,
    tick_time: f64,
    wall_clock: Option<WallClock>,
    clock_rows: Arc<Vec<ObjectIndex>>,
    /// [`ObjectStates::set_player_controlled`].
    player_controlled: bool,
}

/// The function inputs and clock of one row, without retaining the object table.
pub(crate) struct ObjectFunctionSnapshot {
    watched: Arc<Vec<(FunctionName, FunctionValue)>>,
    functions: Arc<ObjectFunctionState>,
    time: f64,
}

impl ObjectFunctionSnapshot {
    pub(crate) fn functions(&self) -> FunctionsAt<'_> {
        FunctionsAt::of_row(&self.watched, &self.functions, self.time)
    }
}

#[derive(Debug, Clone)]
pub struct ObjectState {
    pub transform: [f32; 12],
    pub velocity: [f32; 3],
    pub sphere: BoundingSphere,
    pub cluster: Option<ClusterReference>,
    pub light_sphere: BoundingSphere,
    pub pose: Option<Arc<[[f32; 4]]>>,
    /// Sampled pre-skinning morphs, sorted by original render-mesh index.
    pub facial: Arc<[FacialSample]>,
    pub change_colors: [[f32; 3]; 4],
    pub permutations: Arc<[Option<u16>]>,
    pub instances: u128,
    pub placed: PlacedState,
    pub body: f32,
    pub shield: f32,
    pub shield_play: Option<ShieldPlay>,
    pub camo: f32,
    /// The object whose camouflage this one wears, where it is not its own.
    pub camo_from: Option<ObjectIndex>,
    pub device: Option<DeviceRest>,
    pub light: ObjectLight,
    pub cubemaps: ObjectCubemaps,
    pub age: f64,
    pub shown: bool,
    pub running: Running,
    revision: u64,
    /// [`ObjectStates::set_down`].
    set_down: u64,
    created: f64,
    initial_colors: [[f32; 3]; 4],
    own_sphere: BoundingSphere,
    family_radius: f32,
    /// The sphere a root was last connected to the map with
    /// ([`ObjectStates::reconnect`]).
    connected: BoundingSphere,
    sound_reach: Option<f32>,
    anchor: [f32; 12],
    attachment: Option<[f32; 12]>,
    bind_nodes: Arc<[[f32; 12]]>,
    requested_shown: bool,
    /// The sheets the editor hides, a bit for each place in the definition's
    /// `cloths` ([`ObjectStates::set_sheet_shown`]).
    hidden_sheets: u32,
    vitality: [f32; 2],
    vitality_overridden: bool,
    base_inputs: FunctionInputs,
    panel: FunctionInputs,
    jeep: Option<JeepExports>,
    functions: Arc<ObjectFunctionState>,
    parent_functions: Option<Arc<ObjectFunctionState>>,
    watched: Arc<Vec<(FunctionName, FunctionValue)>>,
    shield_state: Option<ShieldState>,
    device_motion: DeviceMotion,
    gear: Option<TurningGear>,
    animation: ObjectAnimation,
    animator: Option<Arc<Animator>>,
    muted: Arc<[bool]>,
    /// What the object's parent hands down: how much, and whose.
    carried_camo: Option<(f32, ObjectIndex)>,
    sky: Option<Arc<CeSkyAnimation>>,
    idle: Option<Idle>,
    overlay_times: Vec<f64>,
    suspension: Arc<[(ClipRef, f32)]>,
    clips_dirty: bool,
    edited: bool,
    clock_inputs: u8,
    pose_stamp: Option<PoseStamp>,
    variant: Option<String>,
    equipment: Option<bool>,
    shots: BTreeMap<usize, Firing>,
    weapon: WeaponShots,
    shot_random: CeRandom,
    shot_effects: Vec<(f64, blam_tags_definitions::runtime::TagReference)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Running {
    Frozen,
    Live,
}

#[derive(Debug, Clone, Default)]
pub enum ObjectLight {
    #[default]
    None,
    Halo1(Arc<Halo1ObjectLight>),
    Halo2(Arc<Halo2ObjectLight>),
    Halo3(Arc<Halo3ObjectLight>),
    Reach(Arc<ReachObjectLight>),
    Halo4(Arc<Halo4ObjectLight>),
}

#[derive(Debug, Clone, Copy)]
pub struct ObjectMoment<'a> {
    pub time: f64,
    pub dt: f32,
    pub step: Step,
    pub eyes: &'a [View],
}

#[derive(Debug, Clone, Default)]
pub enum ObjectAnimation {
    #[default]
    AsPlaced,
    DefaultPose,
    Clip(ClipPlay),
    Rows(Arc<[[f32; 4]]>),
}

fn position(matrix: &[f32; 12]) -> [f32; 3] {
    [matrix[9], matrix[10], matrix[11]]
}

fn columns(rows: &[[f32; 4]; 3]) -> [f32; 12] {
    let [x, y, z] = rows;
    [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2], x[3], y[3], z[3]]
}

fn bind_nodes(model: &ObjectModel) -> Arc<[[f32; 12]]> {
    model.nodes.iter().map(|node| affine_inverse(&columns(&node.inverse_bind))).collect()
}

fn node_local(row: &ObjectState, node: u16) -> [f32; 12] {
    posed_node_local(&row.bind_nodes, row.pose.as_deref(), node)
}

/// A node's frame in its object's space with `pose`'s rows (`None`: the bind
/// pose).
fn posed_node_local(bind_nodes: &[[f32; 12]], pose: Option<&[[f32; 4]]>, node: u16) -> [f32; 12] {
    let index = usize::from(node);
    let Some(bind) = bind_nodes.get(index) else {
        return IDENTITY_TRANSFORM;
    };
    let rows = pose.and_then(|rows| rows.get(index * 3..index * 3 + 3)).and_then(|slice| slice.try_into().ok());
    rows.map_or(*bind, |rows| compose(&columns(rows), bind))
}

fn family_sphere(game: GameId) -> bool {
    match game {
        GameId::HaloCe | GameId::Halo2 => false,
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 | GameId::HaloCeSpeartest => true,
        GameId::CampaignEvolved => false,
    }
}

fn device_definition(definition: Option<&ObjectDefinition>) -> Option<&DeviceDefinition> {
    match definition.map(|definition| &definition.role) {
        Some(ObjectRole::Device(device)) => Some(device),
        _ => None,
    }
}

/// Whether a device that is asked to move from `position` waits for its delay
/// first: from Halo 3 on only where it stands at 0 (`device_update`, Halo 3
/// Sapien `0x1409D9B20`, Reach `0x1411440F7`, Halo 4 `0x1412BADF0`, H2A
/// `0x1412B95D0`).
fn waits_at(game: GameId, position: f32) -> bool {
    match game {
        GameId::HaloCe | GameId::Halo2 => true,
        GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::Halo2Amp
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => position == 0.0,
    }
}

fn row_at_rest(
    objects: &LevelObjects,
    index: ObjectIndex,
    object: &LevelObject,
    animator: Option<Arc<Animator>>,
    bind_nodes: Arc<[[f32; 12]]>,
    now: f64,
) -> ObjectState {
    let dead = object.placed.life == Life::PlacedDead;
    let vitality = if dead { 0.0 } else { 1.0 };
    let definition = objects.definition_of(index).map(Arc::as_ref);
    let mut watched = Vec::new();
    if let Some(definition) = definition {
        for &name in definition.carried_function_names() {
            add_watch(&mut watched, name);
        }
        if let ObjectRole::Weapon(_) = &definition.role {
            for &name in WEAPON_INPUTS.iter() {
                add_watch(&mut watched, name);
            }
        }
        if objects.game == GameId::HaloCe && definition.functions.is_some() {
            for name in [FunctionName::A_OUT, FunctionName::B_OUT, FunctionName::C_OUT, FunctionName::D_OUT] {
                add_watch(&mut watched, name);
            }
        }
        if let Some(camo) = &definition.camo {
            add_watch(&mut watched, camo.amount);
        }
    }
    let functions = if now == 0.0 {
        Arc::clone(&object.functions)
    } else {
        Arc::new(object.functions.as_ref().clone().created_at(now))
    };
    let mut base_inputs = functions.inputs().clone();
    if objects.game == GameId::HaloCe && let Some(weapon) = weapon_definition(definition) {
        for &name in AMMUNITION_INPUTS.iter() {
            base_inputs.set(name, weapon.ammunition_input(name));
        }
    }
    let muted = definition.and_then(|definition| definition.variant(&object.variant))
        .zip(animator.as_ref())
        .filter(|(variant, _)| !variant.muted_nodes.is_empty())
        .map(|(variant, animator)| animator.skeleton.muted(&variant.muted_nodes))
        .unwrap_or_default();
    let mut row = ObjectState {
        transform: object.transform,
        velocity: [0.0; 3],
        sphere: object.sphere,
        own_sphere: object.sphere,
        family_radius: object.sphere.radius,
        connected: object.sphere,
        sound_reach: None,
        cluster: object.cluster,
        light_sphere: object.sphere,
        pose: object.pose.clone(),
        facial: Arc::default(),
        change_colors: object.change_colors,
        permutations: object.permutations.clone(),
        instances: object.instances,
        placed: object.placed,
        body: vitality,
        shield: vitality,
        shield_play: None,
        camo: 0.0,
        camo_from: None,
        carried_camo: None,
        device: object.device,
        light: ObjectLight::None,
        cubemaps: ObjectCubemaps::at_rest(object.cubemap),
        age: 0.0,
        shown: true,
        requested_shown: true,
        hidden_sheets: 0,
        running: Running::Frozen,
        revision: 1,
        set_down: 0,
        created: now,
        initial_colors: object.change_colors,
        anchor: object.transform,
        attachment: object.attach.map(|at| at.local),
        bind_nodes,
        vitality: [vitality; 2],
        vitality_overridden: false,
        base_inputs,
        panel: FunctionInputs::default(),
        jeep: None,
        functions,
        parent_functions: None,
        watched: Arc::new(watched),
        shield_state: None,
        device_motion: DeviceMotion::default(),
        gear: None,
        animation: ObjectAnimation::AsPlaced,
        animator,
        muted,
        sky: None,
        idle: None,
        overlay_times: Vec::new(),
        suspension: Arc::default(),
        clips_dirty: true,
        edited: true,
        clock_inputs: 0,
        pose_stamp: None,
        variant: None,
        equipment: None,
        shots: BTreeMap::new(),
        weapon: WeaponShots::default(),
        shot_random: CeRandom(index.0),
        shot_effects: Vec::new(),
    };
    if let Some(animator) = &row.animator {
        for overlay in &animator.overlays {
            add_watch(Arc::make_mut(&mut row.watched), overlay.weight);
            match overlay.drive {
                OverlayDrive::Ratio { function, .. } | OverlayDrive::Speed { function, .. } => add_watch(Arc::make_mut(&mut row.watched), function),
                OverlayDrive::Fixed(_) => {}
            }
        }
        row.overlay_times.resize(animator.overlays.len(), 0.0);
        if let PreparedBase::Idle { head } = animator.base {
            row.idle = Idle::start(animator, head, object.roll, objects.game, index);
        }
    }
    if objects.game != GameId::HaloCe {
        row.clock_inputs = clock_mask(row.watched.iter().map(|&(name, _)| name));
        if let Some(functions) = row.functions.functions() {
            row.clock_inputs |= clock_mask(functions.imports().iter().copied());
        }
    }
    row
}

fn add_watch(watched: &mut Vec<(FunctionName, FunctionValue)>, name: FunctionName) {
    if !name.is_none() && !watched.iter().any(|&(known, _)| known == name) {
        watched.push((name, FunctionValue::OFF));
    }
}

const CLOCK_NAMES: [FunctionName; 4] = [
    FunctionName::TIME_HOURS, FunctionName::TIME_MINUTES, FunctionName::TIME_SECONDS, FunctionName::HOLIDAY,
];

fn clock_mask(names: impl Iterator<Item = FunctionName>) -> u8 {
    names.fold(0, |mask, name| {
        CLOCK_NAMES.iter().position(|&clock| clock == name).map_or(mask, |index| mask | (1 << index))
    })
}

impl ObjectStates {
    /// Builds rest clips on the load worker. Frame updates only sample the
    /// decoded poses retained by the rows.
    pub fn new(objects: Arc<LevelObjects>, clips: &ObjectClips) -> Self {
        let bank = prepare(&objects, clips, objects.iter().map(|(index, _)| index));
        let binds: Vec<_> = objects.models.iter().map(|model| bind_nodes(model)).collect();
        let rows: Vec<_> = objects.iter().map(|(index, object)| {
            let bind = object.model.and_then(|model| binds.get(model as usize)).cloned().unwrap_or_default();
            row_at_rest(&objects, index, object, bank.get(&index).cloned(), bind, 0.0)
        }).collect();
        let order = parent_order(&objects);
        let clock_rows = Arc::new(clock_rows(&rows));
        let mut table = Self { objects, rows: Arc::new(rows), order, time: 0.0, tick_time: 0.0, wall_clock: None, clock_rows, player_controlled: false };
        table.refresh(0.0, 0.0, true);
        for row in Arc::make_mut(&mut table.rows) {
            row.connected = row.sphere;
        }
        table
    }

    pub fn objects(&self) -> &Arc<LevelObjects> {
        &self.objects
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn row(&self, object: ObjectIndex) -> &ObjectState {
        &self.rows[object.at()]
    }

    /// Where an effect on `object` stands: at the location of the object's
    /// ultimate parent, and outside every BSP while that has none (Halo 3 Sapien
    /// 0x1404F6DA0, ODST 0x14055E890, Reach 0x1405C0130, Halo 4 0x14064CEC0,
    /// Halo 2 Anniversary 0x14064ADA0). A sky object is connected to every
    /// cluster that sees its sky instead, which is not modelled: its effects are
    /// where the object's own row says, else unknown.
    pub(crate) fn effect_location(&self, object: ObjectIndex) -> PartLocation {
        let root = self.objects.get(object).map_or(object, |placed| placed.root);
        if self.objects.get(root).is_some_and(|placed| matches!(placed.origin, ObjectOrigin::Sky { .. })) {
            return PartLocation::known(self.row(object).cluster);
        }
        PartLocation::found(self.row(root).cluster)
    }

    pub fn revision(&self, object: ObjectIndex) -> u64 {
        self.row(object).revision
    }

    /// How many times an edit has put `object` in its place, or put it there
    /// again: MCC Halo 2 Sapien refreshes an edited placement
    /// (`editor_scenario_object_refresh`, 0x9DBDF0) with `object_set_position`,
    /// however far it goes.
    pub fn set_down(&self, object: ObjectIndex) -> u64 {
        self.row(object).set_down
    }

    /// The current face of an original render mesh. Resolve this before the
    /// renderer's section split, vertex duplication, and skinning.
    pub fn facial_sample(&self, object: ObjectIndex, mesh_index: usize) -> Option<&FacialSample> {
        let face = &self.rows.get(object.at())?.facial;
        let index = face.binary_search_by_key(&mesh_index, |sample| sample.mesh_index).ok()?;
        face.get(index)
    }

    pub fn time(&self) -> f64 {
        self.time
    }

    pub fn moves(&self) -> bool {
        self.rows.iter().any(|row| row.shown && row.running == Running::Live)
    }

    /// Whether any row reads the local time or holiday exports.
    pub fn uses_wall_clock(&self) -> bool {
        !self.clock_rows.is_empty()
    }

    pub fn set_wall_clock(&mut self, now: WallClock) {
        if self.wall_clock == Some(now) {
            return;
        }
        self.wall_clock = Some(now);
        if self.clock_rows.is_empty() {
            return;
        }
        let mut values = FunctionInputs::default();
        values.set_wall_clock(&now);
        let mut changed = false;
        for &object in self.clock_rows.iter() {
            if clock_changes(&self.rows[object.at()], &values) {
                update_clock(&mut Arc::make_mut(&mut self.rows)[object.at()], &values);
                changed = true;
            }
        }
        if changed {
            self.refresh_now();
        }
    }

    pub fn step(&mut self, moment: &ObjectMoment<'_>) {
        let previous = self.time;
        if !moment.time.is_finite() {
            return;
        }
        self.time = moment.time;
        if self.objects.game == GameId::HaloCe {
            let rate = f64::from(moment.step.tick_rate.max(1.0));
            let tick_time = (self.time - f64::from(moment.step.fraction) / rate).max(0.0);
            if self.rows.iter().any(|row| row.running == Running::Live) {
                for tick in (0..moment.step.ticks().min(2)).rev() {
                    self.tick_time = (tick_time - tick as f64 / rate).max(0.0);
                    self.refresh(1.0 / rate as f32, self.tick_time, false);
                }
            }
            self.tick_time = tick_time;
            if self.rows.iter().any(|row| row.running == Running::Live) {
                self.draw_classic(moment.step.fraction, 1.0 / rate as f32);
            }
        } else if self.time != previous && self.rows.iter().any(|row| row.running == Running::Live) {
            self.tick_time = self.time;
            self.refresh(moment.dt.max(0.0), self.time, false);
        }
    }

    pub fn function(&self, object: ObjectIndex, name: FunctionName) -> FunctionValue {
        self.functions(object).get(name)
    }

    pub fn functions(&self, object: ObjectIndex) -> FunctionsAt<'_> {
        self.rows.get(object.at()).map_or(FunctionsAt::EMPTY, |row| {
            FunctionsAt::of_row(&row.watched, &row.functions, self.function_time())
        })
    }

    pub(crate) fn function_snapshot(&self, object: ObjectIndex) -> Option<ObjectFunctionSnapshot> {
        let row = self.rows.get(object.at())?;
        Some(ObjectFunctionSnapshot {
            watched: Arc::clone(&row.watched),
            functions: Arc::clone(&row.functions),
            time: self.function_time(),
        })
    }

    fn function_time(&self) -> f64 {
        if self.objects.game == GameId::HaloCe { self.tick_time } else { self.time }
    }

    /// The attachment at its owner's posed marker with its current inputs.
    pub fn now<D>(&self, carried: &Carried<D>) -> CarriedNow<'_> {
        let object = carried.at.object;
        let owner = self.rows.get(object.at());
        let functions = self.functions(object);
        let change_color = owner.and_then(|row| row.change_colors.get(usize::from(carried.change_color?))).copied();
        CarriedNow {
            object: owner.map(|_| object),
            frame: self.marker(&carried.at),
            functions,
            change_color,
            scales: [functions.get(carried.scales.primary), functions.get(carried.scales.secondary)],
            time: self.time,
            age: self.age(object) as f32,
            made_by_effect: matches!(carried.source, CarriedSource::Effect(_)),
        }
    }

    /// The same function state used for frame values, also used for
    /// retrospective queries such as the onset of an attachment.
    pub fn function_state(&self, object: ObjectIndex) -> Option<&ObjectFunctionState> {
        self.rows.get(object.at()).map(|row| row.functions.as_ref())
    }

    pub fn watch(&mut self, object: ObjectIndex, names: &[FunctionName]) {
        let time = if self.objects.game == GameId::HaloCe { self.tick_time } else { self.time };
        let Some(row) = Arc::make_mut(&mut self.rows).get_mut(object.at()) else { return };
        let watched = Arc::make_mut(&mut row.watched);
        let before = watched.len();
        for &name in names {
            add_watch(watched, name);
        }
        for (name, value) in &mut watched[before..] {
            *value = row.functions.value_at(*name, time);
        }
        if watched[before..].iter().any(|(name, _)| row.functions.moves(*name)) {
            row.running = Running::Live;
        }
        if self.objects.game != GameId::HaloCe {
            let before = row.clock_inputs;
            row.clock_inputs |= clock_mask(names.iter().copied());
            if before == 0 && row.clock_inputs != 0 {
                let list = Arc::make_mut(&mut self.clock_rows);
                let at = list.partition_point(|&index| index < object);
                list.insert(at, object);
            }
            if row.clock_inputs != before && let Some(now) = self.wall_clock {
                let mut values = FunctionInputs::default();
                values.set_wall_clock(&now);
                if update_clock(row, &values) {
                    self.refresh_now();
                }
            }
        }
    }

    pub fn set_variant(&mut self, object: ObjectIndex, variant: Option<&str>, regions: &[(Arc<str>, Option<Arc<str>>)]) {
        let (Some(placement), Some(model), Some(definition)) =
            (self.objects.get(object), self.objects.model_of(object), self.objects.definition_of(object))
        else {
            return;
        };
        let name = variant.unwrap_or(&placement.variant);
        let ce = (self.objects.game == GameId::HaloCe && !name.is_empty()).then(|| ModelVariant { name: name.to_owned(), ..Default::default() });
        let variant_index = definition.variant_index(name);
        let selected = ce.as_ref().or_else(|| variant_index.and_then(|index| definition.variants.get(index)));
        let mut permutations = if variant.is_none() { placement.permutations.clone() } else { model.region_permutations(selected, placement.roll) };
        for (region, permutation) in regions {
            let Some(index) = model.regions.iter().position(|row| row.name.eq_ignore_ascii_case(region)) else { continue };
            let values = &model.regions[index].permutations;
            let picked = match permutation {
                Some(name) => {
                    let Some(picked) = values.iter().position(|value| value.name.eq_ignore_ascii_case(name)) else { continue };
                    u16::try_from(picked).ok()
                }
                None => None,
            };
            if let Some(slot) = Arc::make_mut(&mut permutations).get_mut(index) {
                *slot = picked;
            }
        }
        let instances = variant_index.and_then(|index| definition.variant_instances.get(index)).copied().unwrap_or(0);
        let muted = selected.zip(self.row(object).animator.as_ref())
            .filter(|(variant, _)| !variant.muted_nodes.is_empty())
            .map(|(variant, animator)| animator.skeleton.muted(&variant.muted_nodes)).unwrap_or_default();
        let colors = matches!(placement.origin, ObjectOrigin::Opened).then(|| {
            if variant.is_none() {
                placement.change_colors
            } else {
                definition.change_colors.pick(&ColorPick {
                    game: self.objects.game, origin: position(&placement.transform), variant: selected.map(|variant| variant.name.as_str()), placed: None,
                })
            }
        });
        let picked = variant.map(str::to_owned);
        let Some(row) = self.row_mut(object) else { return };
        if row.permutations != permutations || row.instances != instances || row.variant != picked {
            row.permutations = permutations;
            row.instances = instances;
            row.variant = picked;
            if row.muted != muted {
                row.muted = muted;
                row.clips_dirty = true;
            }
            if let Some(colors) = colors {
                row.initial_colors = colors;
            }
            row.revision += 1;
            self.refresh_now();
        }
    }

    pub fn marker(&self, at: &MarkerAt) -> [f32; 12] {
        // `u16::MAX` carries origin fallback rather than a posed node.
        marker_on(&self.node_world(at.object, at.node), at)
    }

    /// Where `at` stands with the clip its object plays put back at `time`
    /// seconds into it, the rest of the row as it is: the marker as a tick
    /// inside the last step began, for a Halo 2 animation cue of that tick
    /// (`world_clock::TickMarkers`). The clip is posed again for this call
    /// alone; nothing of the row changes. `None` when the object plays no
    /// clip ([`ObjectAnimation::Clip`]) or has no model.
    pub fn marker_at_clip_time(&self, at: &MarkerAt, time: f64) -> Option<[f32; 12]> {
        self.node_local_at_clip_time(at.object, at.node, time)?;
        Some(self.marker_at_clip_times(at, &|object| (object == at.object).then_some(time)))
    }

    /// Where `at` stands with each object of its family put back at
    /// `time_of(object)` seconds into the clip it plays (`None`, or an object
    /// with no clip: its pose as it stands): an object attached to a parent
    /// stands on the parent's node as the parent was then. Halo 2 runs every
    /// object's update, a cue's callback with it, before it writes any node
    /// matrices (Sapien `game_update` 0x5E9AB0: 0x9D9890 at 0x5E9D02, then
    /// 0x9D8C20 at 0x5E9D21), so a child's cue reads the whole family as the
    /// tick began. Nothing of the rows changes.
    pub fn marker_at_clip_times(&self, at: &MarkerAt, time_of: &dyn Fn(ObjectIndex) -> Option<f64>) -> [f32; 12] {
        let local = self.node_local_at_clip_times(at.object, at.node, time_of);
        marker_on(&compose(&self.transform_at_clip_times(at.object, time_of, 0), &local), at)
    }

    /// `node` of `object` in its object's space, its clip put back at
    /// `time_of(object)`, else as it stands.
    fn node_local_at_clip_times(&self, object: ObjectIndex, node: u16, time_of: &dyn Fn(ObjectIndex) -> Option<f64>) -> [f32; 12] {
        time_of(object)
            .and_then(|time| self.node_local_at_clip_time(object, node, time))
            .or_else(|| self.rows.get(object.at()).map(|row| node_local(row, node)))
            .unwrap_or(IDENTITY_TRANSFORM)
    }

    /// `object`'s transform with its parents put back as
    /// [`Self::marker_at_clip_times`] says: an attached object on its
    /// parent's node by its attachment, any other as it stands.
    fn transform_at_clip_times(&self, object: ObjectIndex, time_of: &dyn Fn(ObjectIndex) -> Option<f64>, depth: usize) -> [f32; 12] {
        let Some(row) = self.rows.get(object.at()) else { return IDENTITY_TRANSFORM };
        let attached = self.objects.get(object).and_then(|placed| placed.parent.zip(placed.attach));
        match (attached, row.attachment) {
            (Some((parent, on)), Some(local)) if depth < 16 && parent.at() < self.rows.len() => {
                let parent_node = compose(&self.transform_at_clip_times(parent, time_of, depth + 1), &self.node_local_at_clip_times(parent, on.node, time_of));
                compose(&parent_node, &local)
            }
            _ => row.transform,
        }
    }

    /// `node` of `object` in its object's space with the clip it plays put
    /// back at `time`; `None` when it plays no clip or has no model.
    fn node_local_at_clip_time(&self, object: ObjectIndex, node: u16, time: f64) -> Option<[f32; 12]> {
        let row = self.rows.get(object.at())?;
        let ObjectAnimation::Clip(play) = &row.animation else { return None };
        let model = self.objects.model_of(object)?;
        if !time.is_finite() {
            return None;
        }
        let play = ClipPlay { time, ..play.clone() };
        let own;
        let skeleton = match &row.animator {
            Some(animator) => &animator.skeleton,
            None => {
                own = SkeletonCache::of(&model.nodes);
                &own
            }
        };
        let mut posed = PosedSkeleton::default();
        pose_skeleton(skeleton, &play, &mut posed);
        Some(posed_node_local(&row.bind_nodes, Some(&posed.rows), node))
    }

    /// The position Halo 2 keeps with an object (its `+100`): that of a root in
    /// the world, that of a child in the space of the node it hangs on
    /// (0x9CD400 takes a child's through its parent's node to place it).
    pub fn own_position(&self, object: ObjectIndex) -> [f32; 3] {
        let row = self.row(object);
        let [.., x, y, z] = row.attachment.unwrap_or(row.transform);
        [x, y, z]
    }

    pub fn node_world(&self, object: ObjectIndex, node: u16) -> [f32; 12] {
        self.rows.get(object.at()).map_or(IDENTITY_TRANSFORM, |row| node_world(row, node))
    }

    pub fn apply(&mut self, object: ObjectIndex, edit: ObjectStateEdit) {
        if object.at() >= self.len() {
            return;
        }
        let ObjectStateEdit { object: rebuilt, transform, permutations, change_colors, placed, device, light, shown, cluster, cubemaps } = edit;
        if let Some(rebuilt) = rebuilt {
            let mut objects = Arc::clone(&self.objects);
            Arc::make_mut(&mut objects).objects[object.at()] = *rebuilt;
            self.replace_objects(objects, &[object]);
        }
        let animator = placed.filter(|placed| *placed != self.row(object).placed).map(|placed| {
            self.row(object).animator.as_ref().and_then(|old| {
                let mut next = prepare_with_chain(&self.objects, object, placed, Arc::clone(&old.chain), None, |id| old.samples.get(&id).map(|sample| sample.clip.clone()))?;
                if let Some(next) = Arc::get_mut(&mut next) {
                    next.screen_layers.clone_from(&old.screen_layers);
                    next.held_layers.clone_from(&old.held_layers);
                }
                Some(next)
            })
        });
        let row = &mut Arc::make_mut(&mut self.rows)[object.at()];
        row.edited = true;
        row.set_down += 1;
        if let Some(permutations) = permutations {
            row.permutations = permutations;
        }
        if let Some(colors) = change_colors {
            row.initial_colors = colors;
        }
        if let Some(placed) = placed {
            if row.placed.life != placed.life {
                row.vitality = [if placed.life == Life::Alive { 1.0 } else { 0.0 }; 2];
                row.vitality_overridden = true;
                row.shield_play = None;
                row.shield_state = None;
            }
            row.placed = placed;
        }
        if let Some(animator) = animator {
            row.animator = animator;
            row.idle = None;
            row.clips_dirty = true;
            row.overlay_times.resize(row.animator.as_ref().map_or(0, |animator| animator.overlays.len()), 0.0);
            if let Some(animator) = &row.animator {
                for overlay in &animator.overlays {
                    add_watch(Arc::make_mut(&mut row.watched), overlay.weight);
                    match overlay.drive {
                        OverlayDrive::Ratio { function, .. } | OverlayDrive::Speed { function, .. } => add_watch(Arc::make_mut(&mut row.watched), function),
                        OverlayDrive::Fixed(_) => {}
                    }
                }
            }
        }
        if let Some(device) = device {
            row.device = device;
            row.device_motion = DeviceMotion::default();
            row.clips_dirty = true;
            if row.gear.take().is_some() {
                row.functions = Arc::new(row.functions.with_driver(FunctionDriver::Clock, self.tick_time));
            }
        }
        if let Some(shown) = shown {
            row.requested_shown = shown;
        }
        if let Some(cubemaps) = cubemaps {
            row.cubemaps = cubemaps;
        }
        row.revision += 1;
        if let Some(cluster) = cluster {
            self.set_cluster(object, cluster);
        }
        if let Some(light) = light {
            self.set_light(object, light);
        }
        if let Some(transform) = transform {
            self.set_transform(object, transform);
        } else {
            self.refresh_now();
        }
    }

    pub fn set_light(&mut self, object: ObjectIndex, light: ObjectLight) {
        if let Some(row) = Arc::make_mut(&mut self.rows).get_mut(object.at()) {
            row.light = light;
            row.revision += 1;
        }
    }

    pub fn set_transform(&mut self, object: ObjectIndex, transform: [f32; 12]) {
        let Some(placed) = self.objects.get(object) else { return };
        let attachment = placed.parent.zip(placed.attach).map(|(parent, at)| compose(&affine_inverse(&self.node_world(parent, at.node)), &transform));
        let Some(row) = self.row_mut(object) else { return };
        row.set_down += 1;
        if row.anchor == transform && row.attachment == attachment {
            return;
        }
        row.anchor = transform;
        row.attachment = attachment;
        self.refresh_now();
    }

    pub fn set_cluster(&mut self, object: ObjectIndex, cluster: Option<ClusterReference>) {
        let Some(root) = self.objects.get(object).map(|row| row.root) else { return };
        let rows = Arc::make_mut(&mut self.rows);
        let cluster = cluster.or_else(|| rows.get(root.at()).and_then(|row| row.cluster));
        for index in self.objects.family(root) {
            if let Some(row) = rows.get_mut(index.at())
                && row.cluster != cluster
            {
                row.cluster = cluster;
                row.revision += 1;
            }
        }
    }

    /// Finds the cluster anew of every object whose sphere left the one it was
    /// connected with, and gives it to its children: a machine that its own
    /// animation carries through the level is listed where it is, not where it
    /// was placed. `locate`: the cluster that holds a point.
    ///
    /// `object_compute_bounding_sphere` does it wherever the sphere changes, by
    /// [`OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE`] at least (Halo 2 Sapien
    /// 0x9C7870 with `object_reconnect_to_map` 0x9D0EA0; Halo 3, Ares
    /// `objects.cpp:9586` and `:8389`). Halo CE's does not look; its movers
    /// connect the object again themselves (Sapien 0x4A25F0, 0x4A2860, with
    /// 0x4A3800). What comes to stand in no cluster keeps its last one.
    pub fn reconnect(&mut self, locate: &dyn Fn([f32; 3]) -> Option<ClusterReference>) {
        let game = self.objects.game;
        let moved = |row: &ObjectState| {
            let (old, new) = (row.connected, row.sphere);
            length(minus(new.center, old.center)).max((new.radius - old.radius).abs()) > OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE
        };
        let roots = self.objects.iter().filter(|(index, object)| *index == object.root && !matches!(object.origin, ObjectOrigin::Sky { .. }));
        let moved: Vec<ObjectIndex> = roots.map(|(index, _)| index).filter(|index| self.rows.get(index.at()).is_some_and(moved)).collect();
        for object in moved {
            let Some(row) = Arc::make_mut(&mut self.rows).get_mut(object.at()) else { continue };
            row.connected = row.sphere;
            let found = ObjectLocationRetry::for_game(game).locate(locate, row.sphere.center, position(&row.transform));
            self.set_cluster(object, found);
        }
    }

    /// A sound scenery row uses its playback reach instead of a model bound.
    pub fn set_sound_reach(&mut self, object: ObjectIndex, reach: f32) {
        if !reach.is_finite() || !self.objects.get(object).is_some_and(|row| row.kind == ObjectType::SoundScenery) {
            return;
        }
        if let Some(row) = self.row_mut(object) {
            row.sound_reach = Some(reach.max(0.0));
            self.refresh_now();
        }
    }

    pub fn set_shown(&mut self, object: ObjectIndex, shown: bool) {
        let Some(row) = self.row_mut(object) else { return };
        row.requested_shown = shown;
        self.refresh_now();
    }

    /// Shows or hides the cloth sheet that `object` wears from its
    /// definition's `cloths` at `sheet`. No game hides a sheet it made (Halo 3
    /// Sapien makes them with the object, 0x1409EF6D0, and a model state change
    /// leaves them, 0x14094EA00): this is the editor's switch alone.
    pub fn set_sheet_shown(&mut self, object: ObjectIndex, sheet: u16, shown: bool) {
        if object.at() >= self.len() {
            return;
        }
        let bit = 1u32.checked_shl(u32::from(sheet)).unwrap_or(0);
        let hidden = self.row(object).hidden_sheets;
        let wanted = if shown { hidden & !bit } else { hidden | bit };
        if wanted == hidden {
            return;
        }
        let Some(row) = self.row_mut(object) else { return };
        row.hidden_sheets = wanted;
        row.revision += 1;
    }

    /// Whether the editor leaves the sheet at `sheet` of `object` shown
    /// ([`Self::set_sheet_shown`]).
    pub fn sheet_shown(&self, object: ObjectIndex, sheet: u16) -> bool {
        let bit = 1u32.checked_shl(u32::from(sheet)).unwrap_or(0);
        object.at() >= self.len() || self.row(object).hidden_sheets & bit == 0
    }

    pub fn set_vitality(&mut self, object: ObjectIndex, body: f32, shield: f32) {
        let Some(row) = self.row_mut(object) else { return };
        row.vitality = [body.clamp(0.0, 1.0), shield.clamp(0.0, 1.0)];
        row.vitality_overridden = true;
        row.shield_play = None;
        row.shield_state = None;
        self.refresh_now();
    }

    pub fn play_shield(&mut self, object: ObjectIndex, play: ShieldPlay) {
        let game = GameRules::of(Some(self.objects.game)).shields;
        let Some(shield) = self.objects.definition_of(object).and_then(|definition| definition.shield.as_ref()) else { return };
        let started = ShieldState::new(play, shield, game);
        let Some(row) = self.row_mut(object) else { return };
        if row.shield_play != Some(play) {
            row.shield_play = Some(play);
            row.shield_state = Some(started);
            self.refresh_now();
        }
    }

    pub fn set_input(&mut self, object: ObjectIndex, name: FunctionName, value: Option<f32>) {
        let Some(row) = self.row_mut(object) else { return };
        if row.panel.get(name) != value {
            row.panel.set(name, value);
            self.refresh_now();
        }
    }

    pub fn input(&self, object: ObjectIndex, name: FunctionName) -> Option<f32> {
        self.rows.get(object.at())?.panel.get(name)
    }

    pub fn set_animation(&mut self, object: ObjectIndex, animation: ObjectAnimation) {
        let Some(row) = self.row_mut(object) else { return };
        row.animation = animation;
        row.clips_dirty = true;
        self.refresh_now();
    }

    pub fn set_jeep(&mut self, object: ObjectIndex, sample: Option<JeepExports>) {
        let Some(row) = self.row_mut(object) else { return };
        if row.jeep != sample {
            row.jeep = sample;
            self.refresh_now();
        }
    }

    pub fn set_device(&mut self, object: ObjectIndex, position: Option<f32>, power: Option<f32>) {
        let delay = self.objects.definition_of(object).and_then(|definition| device_definition(Some(definition))).map_or(0.0, |device| device.delay.max(0.0));
        let game = self.objects.game;
        let now = self.time;
        let Some(row) = self.row_mut(object) else { return };
        let Some(device) = row.device else { return };
        let delay = if waits_at(game, device.position) { delay } else { 0.0 };
        row.device_motion.request(device, position, power, delay, now);
        self.refresh_now();
    }

    pub fn replace_objects(&mut self, objects: Arc<LevelObjects>, family: &[ObjectIndex]) {
        self.replace_prepared(objects, family, PreparedObjectRows::default());
    }

    /// Install a worker's clips without sampling or copying any unrelated row.
    pub fn replace_prepared(&mut self, objects: Arc<LevelObjects>, family: &[ObjectIndex], mut prepared: PreparedObjectRows) {
        let rows = Arc::make_mut(&mut self.rows);
        rows.truncate(objects.objects.len());
        let before = rows.len();
        for index in (before..objects.objects.len()).map(|index| ObjectIndex(index as u32)) {
            if let Some(object) = objects.get(index) {
                let bind = objects.model_of(index).map(|model| bind_nodes(model)).unwrap_or_default();
                let mut row = row_at_rest(&objects, index, object, prepared.animators.remove(&index), bind, self.time);
                row.suspension = prepared.suspension.remove(&index).unwrap_or_default();
                rows.push(row);
            }
        }
        for &index in family.iter().filter(|index| index.at() < before) {
            let Some(old) = rows.get_mut(index.at()) else { continue };
            if let Some(object) = objects.get(index) {
                let before = self.objects.get(index);
                let same_definition = same_handle(self.objects.definition_of(index), objects.definition_of(index));
                let same_model = same_handle(self.objects.model_of(index), objects.model_of(index));
                let animator = prepared.animators.remove(&index).or_else(|| {
                    (same_definition && same_model && old.placed == object.placed).then(|| old.animator.clone()).flatten()
                });
                let bind = if same_model { Arc::clone(&old.bind_nodes) } else { objects.model_of(index).map(|model| bind_nodes(model)).unwrap_or_default() };
                let mut row = row_at_rest(&objects, index, object, animator, bind, self.time);
                row.suspension = prepared.suspension.remove(&index).unwrap_or_default();
                row.revision = old.revision + 1;
                row.set_down = old.set_down + 1;
                if same_definition {
                    row.hidden_sheets = old.hidden_sheets;
                }
                if self.objects.game == GameId::HaloCe && same_definition && same_model && before.is_some_and(|before| before.origin == object.origin) {
                    // Sapien's same-definition sync keeps all creation rolls (0x4DC800).
                    row.initial_colors = old.initial_colors;
                    row.permutations = old.permutations.clone();
                    row.idle = old.idle;
                    row.created = old.created;
                    row.functions = Arc::clone(&old.functions);
                }
                if object.definition.is_none() && object.model.is_none() && before.is_some_and(|before| before.definition.is_some() || before.model.is_some()) {
                    row.requested_shown = false;
                }
                // Subscribers register by stable index; their watch list stays.
                for &(name, _) in old.watched.iter() {
                    add_watch(Arc::make_mut(&mut row.watched), name);
                }
                row.clock_inputs |= old.clock_inputs;
                *old = row;
            }
        }
        self.objects = objects;
        self.order = parent_order(&self.objects);
        self.clock_rows = Arc::new(clock_rows(rows));
        if let Some(now) = self.wall_clock {
            let mut values = FunctionInputs::default();
            values.set_wall_clock(&now);
            for &index in self.clock_rows.iter() {
                update_clock(&mut rows[index.at()], &values);
            }
        }
        self.refresh_now();
    }

    /// Build the CE sky's overlay stack once on the worker that has its entries.
    pub fn prepare_ce_sky(&mut self, object: ObjectIndex, sky: &crate::scenario::scenario_level_assembly_halo1::Halo1Sky, tags: &Tags) {
        if self.objects.game != GameId::HaloCe || !self.objects.get(object).is_some_and(|row| matches!(row.origin, ObjectOrigin::Sky { .. })) {
            return;
        }
        let Some(model) = self.objects.model_of(object) else { return };
        let Some(graph) = sky.animation_graph.as_ref() else { return };
        let Some(chain) = tags.noted(tags.runtime::<AnimationGraphChain>(graph, &())) else { return };
        let SkyAnimationRead::Animated(sky) = CeSkyAnimation::read(&ObjectClips::new(tags), &chain, &sky.animations, &model.nodes) else { return };
        if let Some(row) = self.row_mut(object) {
            row.sky = Some(Arc::from(sky));
            row.clips_dirty = true;
        }
        self.refresh_now();
    }

    /// Settles suspension against the level once its structure is available.
    pub fn prepare_suspension(&mut self, ground: &StructureGround<'_>, family: Option<&[ObjectIndex]>) {
        let rows = Arc::make_mut(&mut self.rows);
        for (index, object) in self.objects.iter() {
            if object.kind != ObjectType::Vehicle || !matches!(object.origin, ObjectOrigin::Placed { .. } | ObjectOrigin::VariantChild { .. })
                || family.is_some_and(|family| !family.contains(&index))
            {
                continue;
            }
            let row = &mut rows[index.at()];
            let Some(animator) = &row.animator else { continue };
            let ratios = rest_suspension(&animator.chain, &animator.model, &row.transform, ground);
            if row.suspension.as_ref() != ratios.as_slice() {
                row.suspension = ratios.into();
                row.edited = true;
                row.clips_dirty = true;
            }
        }
        self.refresh_now();
    }

    fn row_mut(&mut self, object: ObjectIndex) -> Option<&mut ObjectState> {
        let row = Arc::make_mut(&mut self.rows).get_mut(object.at())?;
        row.edited = true;
        Some(row)
    }

    fn refresh_now(&mut self) {
        let time = if self.objects.game == GameId::HaloCe { self.tick_time } else { self.time };
        self.refresh(0.0, time, true);
    }
}

fn clock_rows(rows: &[ObjectState]) -> Vec<ObjectIndex> {
    rows.iter().enumerate().filter_map(|(index, row)| (row.clock_inputs != 0).then_some(ObjectIndex(index as u32))).collect()
}

fn clock_changes(row: &ObjectState, values: &FunctionInputs) -> bool {
    CLOCK_NAMES.iter().copied().enumerate().any(|(index, name)| {
        row.clock_inputs & (1 << index) != 0 && row.base_inputs.get(name) != values.get(name)
    })
}

fn update_clock(row: &mut ObjectState, values: &FunctionInputs) -> bool {
    let mut changed = false;
    for (index, name) in CLOCK_NAMES.iter().copied().enumerate() {
        if row.clock_inputs & (1 << index) != 0 && row.base_inputs.get(name) != values.get(name) {
            row.base_inputs.set(name, values.get(name));
            changed = true;
        }
    }
    if changed {
        row.edited = true;
        row.revision += 1;
    }
    changed
}

/// Decoded rest stacks for the indices being replaced in one edit.
#[derive(Clone, Default)]
pub struct PreparedObjectRows {
    animators: HashMap<ObjectIndex, Arc<Animator>>,
    suspension: HashMap<ObjectIndex, Arc<[(ClipRef, f32)]>>,
}

impl PreparedObjectRows {
    pub fn new(objects: &LevelObjects, family: &[ObjectIndex], clips: &ObjectClips) -> Self {
        Self { animators: prepare(objects, clips, family.iter().copied()), suspension: HashMap::new() }
    }

    /// The same ground samples used to build the worker's posed placements.
    pub fn settle(&mut self, objects: &LevelObjects, ground: &StructureGround<'_>) {
        for (index, object) in objects.iter().filter(|(_, object)| object.kind == ObjectType::Vehicle) {
            let Some(animator) = self.animators.get(&index) else { continue };
            let suspension = rest_suspension(&animator.chain, &animator.model, &object.transform, ground);
            if !suspension.is_empty() {
                self.suspension.insert(index, suspension.into());
            }
        }
    }
}

/// `at` on its node's world frame `node`.
fn marker_on(node: &[f32; 12], at: &MarkerAt) -> [f32; 12] {
    match at.follow {
        Follow::Node => compose(node, &at.local),
        Follow::NodePosition => compose(&translation(position(node)), &at.local),
        Follow::WorldPosition => translation(position(&compose(node, &at.local))),
    }
}

fn node_world(row: &ObjectState, node: u16) -> [f32; 12] {
    compose(&row.transform, &node_local(row, node))
}

fn parent_order(objects: &LevelObjects) -> Arc<[ObjectIndex]> {
    let mut order: Vec<_> = objects.iter().map(|(index, _)| index).collect();
    order.sort_by_key(|index| {
        let mut parent = *index;
        for depth in 0..16 {
            let Some(next) = objects.get(parent).and_then(|row| row.parent) else { return depth };
            parent = next;
        }
        16
    });
    order.into()
}

#[derive(Debug, Clone, Copy, Default)]
struct DeviceMotion {
    position: Option<f32>,
    power: Option<f32>,
    velocity: [f32; 2],
    starts_at: f64,
    delay_started: Option<f64>,
    close_at: Option<f64>,
    previous: Option<DeviceRest>,
    /// Whether the power has moved since placing: until then the power
    /// channel stays at its first frame ([`power_channel_clock`]).
    power_moved: bool,
}

impl DeviceMotion {
    fn request(&mut self, device: DeviceRest, position: Option<f32>, power: Option<f32>, delay: f32, now: f64) {
        if let Some(position) = position.filter(|value| value.is_finite()) {
            let position = position.clamp(0.0, 1.0);
            if device.position == position {
                self.position = None;
                self.velocity[0] = 0.0;
            } else if self.position != Some(position) {
                self.position = Some(position);
                self.starts_at = now + f64::from(delay);
                self.delay_started = (delay > 0.0).then_some(now);
                self.close_at = None;
            }
        }
        if let Some(power) = power.filter(|value| value.is_finite()) {
            self.power = Some(power.clamp(0.0, 1.0));
        }
    }

    fn advance(&mut self, device: &mut DeviceRest, definition: &DeviceDefinition, now: f64, dt: f32, gear: bool) {
        if dt <= 0.0 {
            return;
        }
        self.previous = Some(*device);
        if let Some(target) = self.power {
            self.power_moved |= device.power != target || self.velocity[1] != 0.0;
            device.power = advance_channel(device.power, target, &mut self.velocity[1], definition.power_rate[0], definition.power_acceleration[0], dt);
            if device.power == target {
                self.power = None;
            }
        }
        if self.close_at.is_some_and(|at| at <= now) {
            self.position = Some(0.0);
            self.starts_at = now;
            self.close_at = None;
        }
        if let Some(target) = self.position.filter(|_| self.starts_at <= now) {
            let seconds = (now - self.starts_at).min(f64::from(dt)) as f32;
            if gear {
                device.position = target;
            } else {
                let blend = |[powered, depowered]: [f32; 2]| powered * device.power + depowered * (1.0 - device.power);
                device.position = advance_channel(device.position, target, &mut self.velocity[0], blend(definition.position_rate), blend(definition.position_acceleration), seconds);
            }
            if device.position == target {
                self.position = None;
                if target == 1.0 && definition.door_open_time > 0.0 {
                    self.close_at = Some(now + f64::from(definition.door_open_time));
                }
            }
        }
    }

    fn moves(self) -> bool {
        self.position.is_some() || self.power.is_some() || self.close_at.is_some()
    }

    /// What it exports at `now`.
    fn change(self, definition: &DeviceDefinition, now: f64) -> DeviceChange {
        let waited = self.delay_started.filter(|_| self.position.is_some() && definition.delay > 0.0);
        DeviceChange {
            position: share_of_rate(self.velocity[0], definition.position_rate[0]),
            power: share_of_rate(self.velocity[1], definition.power_rate[0]),
            delay: waited.map_or(0.0, |started| ((now - started) as f32 / definition.delay).clamp(0.0, 1.0)),
            closes: self.velocity[0] < 0.0,
        }
    }

    /// It waits for its delay to pass.
    fn waits(self, now: f64) -> bool {
        self.position.is_some() && self.starts_at > now
    }
}

fn advance_channel(current: f32, target: f32, velocity: &mut f32, rate: f32, acceleration: f32, dt: f32) -> f32 {
    if current == target || rate <= 0.0 {
        *velocity = 0.0;
        return target;
    }
    let direction = (target - current).signum();
    let wanted = direction * rate;
    if acceleration > 0.0 {
        let delta = acceleration * dt;
        *velocity += (wanted - *velocity).clamp(-delta, delta);
    } else {
        *velocity = wanted;
    }
    let next = current + *velocity * dt;
    if (target - next) * direction <= 0.0 {
        *velocity = 0.0;
        target
    } else {
        next.clamp(0.0, 1.0)
    }
}

static WEAPON_INPUTS: LazyLock<[FunctionName; 10]> = LazyLock::new(|| {
    [
        "heat", "primary_rate_of_fire", "secondary_rate_of_fire", "primary_firing_on",
        "secondary_firing_on", "primary_firing", "secondary_firing", "primary_ejection_port", "secondary_ejection_port", "illumination",
    ].map(FunctionName::of)
});

static AMMUNITION_INPUTS: LazyLock<[FunctionName; 4]> = LazyLock::new(|| {
    ["primary_ammunition", "secondary_ammunition", "primary_ammunition_ones", "primary_ammunition_tens"].map(FunctionName::of)
});

#[derive(Debug, Clone, Copy)]
struct Firing {
    rate: f32,
    next: f64,
    /// A shot was fired since the trigger was pressed. Halo CE keeps the
    /// opposite, bit 0 of the trigger's `+0x22C`: each update the trigger is
    /// not held sets it (Sapien 0x5E984E), each shot clears it (0x5ED831).
    fired: bool,
}

impl ObjectStates {
    pub fn fire(&mut self, weapon: ObjectIndex, trigger: usize, rate: f32) {
        let definition = self.objects.definition_of(weapon).map(Arc::as_ref);
        if !rate.is_finite() || !weapon_definition(definition).is_some_and(|weapon| trigger < weapon.triggers.len()) {
            return;
        }
        let now = self.time;
        let Some(row) = self.row_mut(weapon) else { return };
        row.shots.entry(trigger).and_modify(|firing| firing.rate = rate.clamp(0.0, 1.0)).or_insert(Firing { rate: rate.clamp(0.0, 1.0), next: now, fired: false });
        self.refresh_now();
    }

    /// Whether a player controls the opened unit, as against an actor or
    /// nobody (the default): what a weapon in its hands asks
    /// (`held_by_opened_unit`).
    pub fn set_player_controlled(&mut self, controlled: bool) {
        self.player_controlled = controlled;
    }

    pub fn stop_fire(&mut self, weapon: ObjectIndex) {
        if let Some(row) = self.row_mut(weapon) {
            row.shots.clear();
            self.refresh_now();
        }
    }

    pub fn use_equipment(&mut self, equipment: ObjectIndex, on: bool) {
        if !self.objects.definition_of(equipment).is_some_and(|definition| matches!(&definition.role, ObjectRole::Equipment(_))) {
            return;
        }
        if let Some(row) = self.row_mut(equipment) {
            row.equipment = Some(on);
            self.refresh_now();
        }
    }

    /// The requested delay edge. Consumers use the step's time interval.
    pub fn device_delay_started(&self, object: ObjectIndex) -> Option<f64> {
        self.rows.get(object.at())?.device_motion.delay_started
    }

    pub fn shield_state(&self, object: ObjectIndex) -> Option<&ShieldState> {
        self.rows.get(object.at())?.shield_state.as_ref()
    }

    pub fn weapon_effects(&self, object: ObjectIndex) -> &[(f64, blam_tags_definitions::runtime::TagReference)] {
        self.rows.get(object.at()).map_or(&[], |row| row.shot_effects.as_slice())
    }
}

fn weapon_definition(definition: Option<&ObjectDefinition>) -> Option<&WeaponDefinition> {
    match definition.map(|definition| &definition.role) {
        Some(ObjectRole::Weapon(weapon)) => Some(weapon),
        _ => None,
    }
}

/// Halo CE's least rate of fire that waits between shots: at or under it a
/// trigger waits no ticks and is ready every tick it is held (Sapien
/// 0x5EBA70: `rate > 1e-4` (0x9DF644) ? 30 / rate : 0 ticks, against the
/// ticks since the last shot plus 1). The Scorpion's cannon stores 0.
const CE_LEAST_WAITING_RATE: f32 = 1.0e-4;

/// Whether the weapon `index` is in the hands of the opened unit. Halo CE
/// keeps on a weapon whether a player's unit holds it (`+0x1C0` bit 1, Sapien
/// 0x609090: set while the holder's `+0x1F8`, its player, is not NONE, and
/// given again when that changes, 0x552850).
fn held_by_opened_unit(objects: &LevelObjects, index: ObjectIndex) -> bool {
    objects.get(index).and_then(|weapon| objects.get(weapon.parent?)).is_some_and(|holder| {
        holder.origin == ObjectOrigin::Opened && matches!(holder.kind, ObjectType::Biped | ObjectType::Vehicle)
    })
}

/// `player_held`: a player's unit holds the weapon. There a Halo CE trigger
/// that `does not repeat automatically` is ready again only after it was let
/// go (Sapien 0x5EBB92 to 0x5EBBAD); an actor's fires on.
fn step_weapon(row: &mut ObjectState, weapon: &WeaponDefinition, game: GameId, now: f64, dt: f32, tick_rate: f32, player_held: bool) {
    let before = now - f64::from(dt);
    row.shot_effects.retain(|(at, _)| *at >= before);
    for (&trigger, firing) in &mut row.shots {
        let once = player_held && weapon.triggers[trigger].once_per_press;
        let [lower, upper] = weapon.triggers[trigger].rounds_per_second;
        let frequency = lower + (upper - lower) * firing.rate;
        let frequency = if game == GameId::HaloCe && frequency <= CE_LEAST_WAITING_RATE { tick_rate } else { frequency };
        if !frequency.is_finite() || frequency <= 0.0 {
            continue;
        }
        // A preview cannot advance more shots than whole weapon updates.
        let interval = f64::from(frequency.min(tick_rate)).recip();
        firing.next = firing.next.max(before);
        while firing.next <= now && !(once && firing.fired) {
            firing.fired = true;
            if let Some(effect) = row.weapon.fire(weapon, trigger, firing.rate, firing.next, &mut row.shot_random) {
                row.shot_effects.push((firing.next, effect.clone()));
            }
            firing.next += interval;
        }
    }
}

#[derive(Debug, Clone)]
struct Sample {
    clip: Arc<ClipPose>,
    nodes: Arc<NodeMap>,
}

impl Sample {
    fn overlay(&self, clock: PlaybackClock, weight: f32) -> OverlayPlay {
        OverlayPlay { clip: Arc::clone(&self.clip), nodes: Arc::clone(&self.nodes), clock, weight, screen: None }
    }
}

#[derive(Debug)]
struct PreparedOverlay {
    id: ClipRef,
    sample: Sample,
    drive: OverlayDrive,
    weight: FunctionName,
}

#[derive(Debug, Clone, Copy)]
enum PreparedBase {
    Default,
    Idle { head: ClipRef },
    Held { clip: ClipRef, frame: u16 },
    Device { position: Option<ClipRef>, power: Option<ClipRef>, gear: Option<GearRates>, position_clip: PositionClipRule },
}

#[derive(Debug)]
struct Animator {
    model: Arc<ObjectModel>,
    skeleton: SkeletonCache,
    chain: Arc<AnimationGraphChain>,
    samples: HashMap<ClipRef, Sample>,
    bind: Option<Sample>,
    base: PreparedBase,
    overlays: Vec<PreparedOverlay>,
    screen_layers: HashMap<ClipRef, Vec<OverlayPlay>>,
    held_layers: HashMap<ClipRef, HeldLayers>,
    idle_sleeps: bool,
}

#[derive(Debug, Clone)]
struct HeldLayers {
    overlays: Vec<OverlayPlay>,
    ik: Vec<WeaponIk>,
}

fn prepare(objects: &LevelObjects, clips: &ObjectClips, indices: impl Iterator<Item = ObjectIndex>) -> HashMap<ObjectIndex, Arc<Animator>> {
    let mut bank = HashMap::new();
    let mut shared = HashMap::new();
    for index in indices {
        let Some(object) = objects.get(index).filter(|object| object.pose.is_none() && object.model.is_some()) else { continue };
        let holds_weapon = held_weapon(objects, index).is_some();
        // Identical rest stacks share their decoded clips, mappings and skeleton.
        let key = (object.definition, object.model, object.placed.life as u8, object.placed.opening as u8, holds_weapon.then_some(index));
        let animator = shared.entry(key).or_insert_with(|| {
            let definition = objects.definition_of(index)?;
            let chain = clips.chain(definition)?;
            prepare_with_chain(objects, index, object.placed, Arc::clone(&chain), Some(clips), |id| clips.load(&chain, id).ok())
        });
        if let Some(animator) = animator {
            bank.insert(index, Arc::clone(animator));
        }
    }
    bank
}

fn held_weapon(objects: &LevelObjects, index: ObjectIndex) -> Option<&WeaponDefinition> {
    if !objects.get(index).is_some_and(|row| matches!(row.kind, ObjectType::Biped | ObjectType::Vehicle)) {
        return None;
    }
    let weapon = objects.iter().find(|(_, child)| child.parent == Some(index) && matches!(child.origin, ObjectOrigin::Held { hand: 0 }))?.0;
    weapon_definition(objects.definition_of(weapon).map(Arc::as_ref))
}

fn unit_with_weapons(objects: &LevelObjects, index: ObjectIndex, chain: &AnimationGraphChain) -> Option<UnitHolds> {
    let definition = objects.definition_of(index)?;
    let unit = objects.get(index)?;
    if unit.kind != ObjectType::Biped || !matches!(&definition.role, ObjectRole::Unit(_)) {
        return None;
    }
    let mut family = LevelObjects { game: objects.game, ..LevelObjects::default() };
    let held = objects.iter().filter(|(_, row)| row.parent == Some(index) && matches!(row.origin, ObjectOrigin::Held { hand: 0 | 1 }));
    for (index, row) in std::iter::once((index, unit)).chain(held) {
        let mut row = row.clone();
        let is_unit = family.objects.is_empty();
        row.parent = (!is_unit).then_some(ObjectIndex(0));
        row.root = ObjectIndex(0);
        row.definition = objects.definition_of(index).map(|definition| {
            family.definitions.push(Arc::clone(definition));
            (family.definitions.len() - 1) as u32
        });
        row.model = objects.model_of(index).map(|model| {
            family.models.push(Arc::clone(model));
            (family.models.len() - 1) as u32
        });
        family.objects.push(row);
    }
    Some(UnitHolds::read(definition, chain, &[]).with_objects(&family, chain))
}

fn prepare_with_chain(
    objects: &LevelObjects,
    object: ObjectIndex,
    placed: PlacedState,
    chain: Arc<AnimationGraphChain>,
    clips: Option<&ObjectClips>,
    mut load: impl FnMut(ClipRef) -> Option<Arc<ClipPose>>,
) -> Option<Arc<Animator>> {
    let definition = objects.definition_of(object)?;
    let model = objects.model_of(object)?;
    if model.nodes.is_empty() {
        return None;
    }
    let rest = armed_rest_animation(definition, Some(&chain), placed, held_weapon(objects, object));
    let mut samples = HashMap::new();
    let mut sample = |id: ClipRef| {
        if let Some(sample) = samples.get(&id) {
            return Some(Sample::clone(sample));
        }
        let clip = load(id)?;
        if clip.frames == 0 {
            return None;
        }
        let value = Sample { clip, nodes: chain.node_map(id.graph, &model.nodes) };
        samples.insert(id, value.clone());
        Some(value)
    };
    let mut base_clips = Vec::new();
    let base = match rest.base {
        RestBase::Default | RestBase::Stored => PreparedBase::Default,
        RestBase::Idle(head) => {
            if sample(head).is_none() {
                PreparedBase::Default
            } else {
                base_clips.push(head);
                let mut next = chain.clip(head).next;
                let mut current = head;
                let mut remaining = chain.graphs.iter().map(|graph| graph.clips.len()).sum::<usize>();
                while let Some(id) = next.filter(|_| remaining > 0) {
                    let Some(id) = next_variant(&chain, current, id) else { break };
                    if base_clips.contains(&id) {
                        break;
                    }
                    if sample(id).is_some() {
                        base_clips.push(id);
                    }
                    current = id;
                    next = chain.clip(id).next;
                    remaining -= 1;
                }
                PreparedBase::Idle { head }
            }
        }
        RestBase::Held { clip, frame } => {
            sample(clip).map_or(PreparedBase::Default, |sample| {
                base_clips.push(clip);
                PreparedBase::Held { clip, frame: frame.of(sample.clip.frames) }
            })
        }
        RestBase::Device { position, power, gear, position_clip } => PreparedBase::Device {
            position: position.filter(|&id| sample(id).is_some()),
            power: power.filter(|&id| sample(id).is_some()),
            gear,
            position_clip,
        },
    };
    let overlays: Vec<_> = rest.overlays.iter().filter_map(|overlay| {
        Some(PreparedOverlay { id: overlay.clip, sample: sample(overlay.clip)?, drive: overlay.drive, weight: overlay.weight })
    }).collect();
    let mut held_layers = HashMap::new();
    let mut screen_layers = HashMap::new();
    if let Some(clips) = clips {
        let holds = unit_with_weapons(objects, object, &chain);
        for base in base_clips {
            if let Some(play) = holds.as_ref().and_then(|holds| holds.play(clips, &chain, base, None, None).ok()) {
                // UnitHolds already gets these from ObjectClips. Separate
                // them here so the object-function stack lays them once.
                let (screens, overlays): (Vec<_>, Vec<_>) = play.overlays.into_iter().partition(|overlay| overlay.screen.is_some());
                if !screens.is_empty() {
                    screen_layers.insert(base, screens);
                }
                if !overlays.is_empty() || !play.weapon_ik.is_empty() {
                    held_layers.insert(base, HeldLayers { overlays, ik: play.weapon_ik });
                }
            } else {
                let screens = clips.blend_screens(&chain, base, &model.nodes);
                if !screens.is_empty() {
                    screen_layers.insert(base, screens);
                }
            }
        }
    }
    let needs_bind = matches!(base, PreparedBase::Default | PreparedBase::Device { position: None, .. });
    if needs_bind && overlays.is_empty() && !matches!(base, PreparedBase::Device { power: Some(_), .. }) {
        return None;
    }
    let bind = keeps_bind_pose(base).then(|| bind_sample(model));
    Some(Arc::new(Animator {
        skeleton: SkeletonCache::of(&model.nodes),
        chain,
        model: Arc::clone(model),
        samples,
        bind,
        base,
        overlays,
        screen_layers,
        held_layers,
        idle_sleeps: definition.kind == ObjectType::Vehicle && GameRules::of(Some(objects.game)).objects.vehicles.idle_sleeps,
    }))
}

/// Whether an animator keeps the default pose as a sample: a base without a
/// clip of its own, and a Halo CE device whose position clip can lay nothing,
/// which leaves the default node orientations Sapien sets before the device
/// hook (0x4A7930 → 0x5822C0, hook at 0x4A7C80).
fn keeps_bind_pose(base: PreparedBase) -> bool {
    match base {
        PreparedBase::Default | PreparedBase::Device { position: None, .. } => true,
        PreparedBase::Device { position_clip, .. } => position_clip.may_lay_nothing(),
        PreparedBase::Idle { .. } | PreparedBase::Held { .. } => false,
    }
}

fn bind_sample(model: &ObjectModel) -> Sample {
    let transforms = model.nodes.iter().map(|node| {
        let [i, j, k, w] = node.bind_rotation;
        let [x, y, z] = node.bind_translation;
        let rotation = RealQuaternion { i, j, k, w }.normalized();
        let rotation = if [rotation.i, rotation.j, rotation.k, rotation.w].iter().all(|number| number.is_finite()) {
            rotation
        } else {
            RealQuaternion::IDENTITY
        };
        RealOrientation { rotation, translation: RealPoint3d { x, y, z }, scale: 1.0 }
    }).collect();
    Sample {
        clip: Arc::new(ClipPose {
            nodes: model.nodes.len() as u16, frames: 1, loop_frame: 0, transforms,
            movement: RootMovement::default(), solvers: Vec::new(), offsets: None, facial: None,
        }),
        nodes: Arc::new(NodeMap { to: None, z_scale: 1.0, root_only: false }),
    }
}

fn next_variant(chain: &AnimationGraphChain, from: ClipRef, id: blam_tags::animation::graph::AnimationId) -> Option<ClipRef> {
    chain.resolve(usize::from(from.graph), id)
}

#[derive(Debug, Clone, Copy)]
struct Idle {
    head: ClipRef,
    playing: ClipRef,
    random: Random,
    next_loop: f64,
    cycle_start: f64,
    ce_offset: u32,
}

impl Idle {
    fn start(animator: &Animator, head: ClipRef, roll: VariantRoll, game: GameId, object: ObjectIndex) -> Option<Self> {
        let mut random = match roll {
            VariantRoll::Seeded(seed) => Random::seeded(&[seed, 0x49_44_4c_45]),
            VariantRoll::Likeliest => Random::seeded(&[object.0, 0x49_44_4c_45]),
        };
        let playing = animator.chain.pick_variation(head, &mut random);
        let playing = if animator.samples.contains_key(&playing) { playing } else { head };
        let frames = animator.samples.get(&playing)?.clip.frames;
        // The game's handle is unavailable; its stable table index supplies the phase (CE 0x4A7930).
        let ce_offset = if game == GameId::HaloCe { object.0 } else { 0 };
        Some(Self { head, playing, random, ce_offset, next_loop: f64::from(frames) / 30.0, cycle_start: 0.0 })
    }

    fn clock<'a>(&mut self, animator: &'a Animator, game: GameId, age: f64) -> Option<(&'a Sample, PlaybackClock, f64)> {
        if game == GameId::HaloCe {
            return Some((animator.samples.get(&self.playing)?, PlaybackClock::WholeTicks { offset: self.ce_offset }, age));
        }
        let rerolls = match game {
            GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved => false,
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 | GameId::HaloCeSpeartest => true,
        };
        let mut sample = animator.samples.get(&self.playing)?;
        while rerolls && sample.clip.loop_frame == 0 && age >= self.next_loop {
            self.cycle_start = self.next_loop;
            let playing = animator.chain.pick_variation(self.head, &mut self.random);
            self.playing = if animator.samples.contains_key(&playing) { playing } else { self.head };
            sample = animator.samples.get(&self.playing)?;
            self.next_loop += f64::from(sample.clip.frames) / 30.0;
        }
        Some((sample, PlaybackClock::Loop, age - self.cycle_start))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PoseStamp {
    model: usize,
    clip: usize,
    frames: [u32; 3],
}

type PoseCache = HashMap<PoseStamp, Arc<[[f32; 4]]>>;

struct PoseMoment {
    game: GameId,
    time: f64,
    dt: f32,
}

fn pose_now(
    row: &mut ObjectState,
    index: ObjectIndex,
    object: &LevelObject,
    model: Option<&ObjectModel>,
    moment: &PoseMoment,
    device: Option<DeviceRest>,
    cache: &mut PoseCache,
) {
    let PoseMoment { game, time, dt } = *moment;
    if let ObjectAnimation::AsPlaced = &row.animation {
        if let Some(sky) = &row.sky {
            row.pose = Some(sky.bones_at(time));
            clear_face(row);
            return;
        }
        if let Some(stored) = &object.pose {
            row.pose = Some(Arc::clone(stored));
            clear_face(row);
            return;
        }
    }
    match &row.animation {
        ObjectAnimation::Rows(rows) => {
            row.pose = Some(Arc::clone(rows));
            clear_face(row);
        }
        ObjectAnimation::DefaultPose => {
            row.pose = None;
            clear_face(row);
        }
        ObjectAnimation::Clip(play) => {
            if row.clips_dirty {
                let face = play.facial_samples();
                if let Some(model) = model {
                    let mut posed = PosedSkeleton::default();
                    let own;
                    let skeleton = match &row.animator {
                        Some(animator) => &animator.skeleton,
                        None => {
                            own = SkeletonCache::of(&model.nodes);
                            &own
                        }
                    };
                    pose_skeleton(skeleton, play, &mut posed);
                    row.pose = Some(posed.rows.into());
                }
                set_face(row, face);
            }
        }
        ObjectAnimation::AsPlaced => {
            let Some(animator) = row.animator.clone() else {
                row.pose = None;
                clear_face(row);
                return;
            };
            let age = (time - row.created).max(0.0);
            let base = match animator.base {
                PreparedBase::Default => animator.bind.as_ref().map(|sample| (sample, PlaybackClock::Once, 0.0, None)),
                PreparedBase::Idle { head } => {
                    if row.idle.is_none() || row.idle.is_some_and(|idle| age < idle.cycle_start) {
                        row.idle = Idle::start(&animator, head, object.roll, game, index);
                    }
                    row.idle.as_mut().and_then(|idle| {
                        let sample_time = if game == GameId::HaloCe { time } else { age };
                        let (sample, clock, time) = idle.clock(&animator, game, sample_time)?;
                        Some((sample, clock, time, Some(idle.playing)))
                    })
                }
                PreparedBase::Held { clip, frame } => {
                    animator.samples.get(&clip).map(|sample| (sample, PlaybackClock::Once, f64::from(frame) / f64::from(AUTHORED_TICK_RATE), Some(clip)))
                }
                PreparedBase::Device { position, position_clip, .. } => {
                    let ratio = device.map_or(0.0, |device| {
                        let position = row.gear.map_or(device.position, |gear| gear.position_at(time));
                        DeviceRest { position, ..device }.ratio()
                    });
                    match position.and_then(|id| animator.samples.get(&id)) {
                        // Halo CE lays nothing for a whole frame past the
                        // last (0x58D9EC): the model's default node
                        // orientations stand (0x5822C0, set by 0x4A7930
                        // before the device hook) and the power clip is
                        // still laid over them (0x63CD71).
                        Some(sample) => match position_clip.clock(ratio, sample.clip.frames) {
                            Some(clock) => Some((sample, clock, 0.0, position)),
                            None => animator.bind.as_ref().map(|sample| (sample, PlaybackClock::Once, 0.0, None)),
                        },
                        None => animator.bind.as_ref().map(|sample| (sample, PlaybackClock::Ratio(ratio), 0.0, position)),
                    }
                }
            };
            let Some((sample, clock, clip_time, base_id)) = base else {
                row.pose = None;
                clear_face(row);
                return;
            };
            let functions = FunctionsAt::of_row(&row.watched, &row.functions, time);
            let mut play = ClipPlay {
                clip: Arc::clone(&sample.clip), nodes: Arc::clone(&sample.nodes), clock, time: clip_time,
                overlays: Vec::new(), muted: Arc::clone(&row.muted), root_movement: false, weapon_ik: Vec::new(), hand_pose: None,
            };
            if let Some(held) = base_id.and_then(|id| animator.held_layers.get(&id)) {
                play.overlays.extend(held.overlays.iter().cloned());
                play.weapon_ik.clone_from(&held.ik);
            }
            if let PreparedBase::Device { power: Some(power), .. } = animator.base
                && let Some(sample) = animator.samples.get(&power)
            {
                play.overlays.push(sample.overlay(power_channel_clock(game, device, row.device_motion.power_moved), 1.0));
            }
            let mut screens = base_id.and_then(|id| animator.screen_layers.get(&id));
            for (overlay, elapsed) in animator.overlays.iter().zip(&mut row.overlay_times) {
                if screens.is_some() && !early_overlay(&animator, overlay, game) {
                    play.overlays.extend(screens.take().into_iter().flatten().cloned());
                }
                let weight = functions.get(overlay.weight).or_zero().clamp(0.0, 1.0);
                let clock = match overlay.drive {
                    OverlayDrive::Fixed(ratio) => {
                        let ratio = row.suspension.iter().find(|(id, _)| *id == overlay.id).map_or(ratio, |(_, ratio)| *ratio);
                        PlaybackClock::Ratio(ratio)
                    }
                    OverlayDrive::Ratio { .. } | OverlayDrive::Speed { .. } => overlay_clock(overlay, elapsed, functions, animator.idle_sleeps, dt),
                };
                if weight > 0.0001 {
                    play.overlays.push(overlay.sample.overlay(clock, weight));
                }
            }
            play.overlays.extend(screens.into_iter().flatten().cloned());
            set_face(row, play.facial_samples());
            let stamp = if play.overlays.is_empty() && play.weapon_ik.is_empty() && play.muted.is_empty() {
                let (a, b, blend) = clock.at(&sample.clip, clip_time);
                Some(PoseStamp {
                    model: Arc::as_ptr(&animator.model) as usize,
                    clip: Arc::as_ptr(&sample.clip) as usize,
                    frames: [u32::from(a), u32::from(b), blend.to_bits()],
                })
            } else {
                None
            };
            if !row.clips_dirty && stamp.is_some() && stamp == row.pose_stamp {
                return;
            }
            if let Some(shared) = stamp.and_then(|stamp| cache.get(&stamp)) {
                row.pose = Some(Arc::clone(shared));
            } else {
                let mut posed = PosedSkeleton::default();
                pose_skeleton(&animator.skeleton, &play, &mut posed);
                if row.pose.as_deref() != Some(posed.rows.as_slice()) {
                    row.pose = Some(posed.rows.into());
                }
                if let Some((stamp, pose)) = stamp.zip(row.pose.as_ref()) {
                    cache.insert(stamp, Arc::clone(pose));
                }
            }
            row.pose_stamp = stamp;
        }
    }
}

/// Where a device's power channel stands.
///
/// Halo 2, Halo 3, ODST, Reach, Halo 4 and H2A set the channel up at ratio 0
/// and move it to the power only while the power differs from its group's
/// value or still has a velocity; placing copies the group's value into the
/// power, so a device at rest shows the power clip's first frame whatever its
/// power (`device_place` copies the power, then `device_update` skips the
/// channel while they agree: Halo 2 Sapien 0xA57220 (copy 0xA57426, channel
/// 0xA584B0), 0xA585B0 at 0xA58BC0; Halo 3 0x1409D8A80, 0x1409D9B20 at
/// 0x1409DA0CD; ODST 0x140A7F1D0, 0x140A80470 at 0x140A80A1D; Reach
/// 0x1411426C0, 0x141143B20 at 0x1411440F7; Halo 4 0x1412BCFF0, 0x1412BADF0 at
/// 0x1412BB502; H2A 0x1412B90C0 (copy 0x1412B92AE), 0x1412B95D0 at
/// 0x1412B9CE2). Halo 5 has no Sapien to read; it keeps Halo 4's engine and
/// so its rule.
///
/// Halo CE has no such channel: its device's node pass lays the power clip at
/// the power every time, at frame `frame count · power`, not
/// `(frame count − 1) · power`, and a frame past the last blends toward frame 0 (Sapien
/// 0x63CC40 at 0x63CDAB, sampled by 0x58E240, which wraps at 0x58E391). At
/// power 1 that is frame 0 again.
///
/// Campaign Evolved is not read and keeps the power as the ratio.
fn power_channel_clock(game: GameId, device: Option<DeviceRest>, power_moved: bool) -> PlaybackClock {
    let power = device.map_or(1.0, |device| device.power);
    match game {
        GameId::HaloCe => PlaybackClock::SkyOverlay { phase: power },
        GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 | GameId::HaloCeSpeartest => {
            PlaybackClock::Ratio(if power_moved { power } else { 0.0 })
        }
        GameId::CampaignEvolved => PlaybackClock::Ratio(power),
    }
}

fn set_face(row: &mut ObjectState, sampled: Vec<FacialSample>) {
    if row.facial.as_ref() != sampled.as_slice() {
        row.facial = sampled.into();
        row.revision += 1;
    }
}

fn clear_face(row: &mut ObjectState) {
    if !row.facial.is_empty() {
        row.facial = Arc::default();
        row.revision += 1;
    }
}

fn early_overlay(animator: &Animator, overlay: &PreparedOverlay, game: GameId) -> bool {
    let clip = animator.chain.clip(overlay.id);
    let speed_goes_first = match game {
        GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::CampaignEvolved => false,
        GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 | GameId::HaloCeSpeartest => true,
    };
    !matches!(overlay.drive, OverlayDrive::Fixed(_)) && clip.kind != AnimationType::Replacement
        && (clip.has_events || (speed_goes_first && matches!(overlay.drive, OverlayDrive::Speed { .. })))
}

fn frame_ratio(frame: u16, frames: u16) -> PlaybackClock {
    PlaybackClock::Ratio(f32::from(frame) / f32::from(frames.saturating_sub(1).max(1)))
}

fn overlay_clock(overlay: &PreparedOverlay, elapsed: &mut f64, functions: FunctionsAt<'_>, sleeps: bool, dt: f32) -> PlaybackClock {
    let clip = &overlay.sample.clip;
    match overlay.drive {
        OverlayDrive::Fixed(ratio) => PlaybackClock::Ratio(ratio),
        OverlayDrive::Ratio { function, strict_looping } => {
            let mut ratio = functions.get(function).or_zero().clamp(0.0, 1.0);
            let end = f32::from(clip.frames.saturating_sub(1)) / f32::from(clip.frames);
            if strict_looping && ratio > end {
                ratio -= end;
            }
            PlaybackClock::Ratio(ratio)
        }
        OverlayDrive::Speed { function, strict_looping } => {
            if sleeps {
                return PlaybackClock::Ratio(0.0);
            }
            *elapsed += f64::from(functions.get(function).or_zero().max(0.0001)) * f64::from(dt);
            let (frame, next, blend) = PlaybackClock::Loop.at(clip, *elapsed);
            if next == frame && frame == clip.frames.saturating_sub(1) && clip.loop_frame == 0 && !strict_looping {
                let phase = (*elapsed * f64::from(AUTHORED_TICK_RATE) / f64::from(clip.frames)).rem_euclid(1.0) as f32;
                return PlaybackClock::SkyOverlay { phase };
            }
            if strict_looping && next < frame {
                return frame_ratio(frame, clip.frames);
            }
            // SkyOverlay gives a fractional frame including the last-to-first
            // segment without giving the overlay the base clip's time.
            if next == 0 || next == frame.saturating_add(1) {
                PlaybackClock::SkyOverlay { phase: (f32::from(frame) + blend) / f32::from(clip.frames) }
            } else {
                frame_ratio(frame, clip.frames)
            }
        }
    }
}

impl ObjectStates {
    /// Age as a clock value even when no drawn column of a row has changed.
    pub fn age(&self, object: ObjectIndex) -> f64 {
        let time = if self.objects.game == GameId::HaloCe { self.tick_time } else { self.time };
        self.rows.get(object.at()).map_or(0.0, |row| (time - row.created).max(0.0))
    }

    fn refresh(&mut self, dt: f32, time: f64, edits: bool) {
        let objects = &self.objects;
        let rows = Arc::make_mut(&mut self.rows);
        let game = objects.game;
        let rules = GameRules::of(Some(game));
        let mut pose_cache = PoseCache::new();
        let mut bounds_changed = edits;
        for &index in self.order.iter() {
            let Some(object) = objects.get(index) else { continue };
            let definition = objects.definition_of(index).map(Arc::as_ref);
            let model = objects.model_of(index).map(Arc::as_ref);
            let parent = object.parent.filter(|parent| *parent != index);
            let transform = attached_transform(objects, rows, index);
            let cluster = rows.get(object.root.at()).map(|root| root.cluster);
            let shown = parent.and_then(|parent| rows.get(parent.at())).is_none_or(|row| row.shown);
            let follows = parent.and_then(|parent| rows.get(parent.at())).map(|row| Arc::clone(&row.functions));
            let follows_pose = parent.and_then(|parent| rows.get(parent.at())).is_some_and(|row| row.running == Running::Live);
            let carried_camo = parent.filter(|_| definition.is_some_and(ObjectDefinition::wears_parents_camouflage))
                .and_then(|parent| Some((parent, rows.get(parent.at())?)))
                .filter(|(_, row)| row.camo > 0.0)
                .map(|(parent, row)| (row.camo, row.camo_from.unwrap_or(parent)));
            let row = &mut rows[index.at()];
            let shown = shown && row.requested_shown;
            let camo_changed = row.carried_camo != carried_camo;
            row.carried_camo = carried_camo;
            let follows_changed = !same_handle(row.parent_functions.as_ref(), follows.as_ref());
            let moved = transform != row.transform;
            let edited = std::mem::take(&mut row.edited);
            if !edited && !moved && !follows_changed && !camo_changed && (edits || row.running == Running::Frozen) && row.shown == shown {
                continue;
            }
            let prior = node_local(row, 0);
            let prior = position(&compose(&row.transform, &prior));
            let mut changed = moved || row.shown != shown;
            row.shown = shown;
            row.transform = transform;
            if moved && !matches!(game, GameId::HaloCe | GameId::Halo2) {
                let root = node_world(row, 0);
                row.base_inputs.set_compass(&root, objects.local_north);
            }
            let old_cooldown = device_definition(definition).and_then(|device| device.cooldown_at(row.age));
            row.age = (time - row.created).max(0.0);
            changed |= device_definition(definition).and_then(|device| device.cooldown_at(row.age)) != old_cooldown;
            if object.root != index && let Some(cluster) = cluster {
                changed |= row.cluster != cluster;
                row.cluster = cluster;
            }
            let old_device = row.device;
            if let Some((device, definition)) = row.device.as_mut().zip(device_definition(definition)) {
                let rates = match row.animator.as_ref().map(|animator| animator.base) {
                    Some(PreparedBase::Device { gear, .. }) => gear,
                    _ => definition.gear,
                };
                row.device_motion.advance(device, definition, time, dt, rates.is_some());
                let frames = row.animator.as_ref().and_then(|animator| match animator.base {
                    PreparedBase::Device { position: Some(clip), .. } => animator.samples.get(&clip).map(|sample| sample.clip.frames),
                    PreparedBase::Default | PreparedBase::Idle { .. } | PreparedBase::Held { .. } | PreparedBase::Device { position: None, .. } => None,
                });
                if let Some((rates, frames)) = rates.zip(frames) {
                    let velocity = rates.velocity(device.power);
                    let wrap = rates.wrap(frames);
                    let reset = row.gear.is_none_or(|gear| gear.velocity != velocity || gear.wrap != wrap)
                        || (row.device_motion.position.is_none() && old_device.is_some_and(|old| old.position != device.position) && row.device_motion.starts_at == time);
                    if reset {
                        // On a power change the new speed takes over at the old gear's current frame.
                        let start = row.gear.map_or(device.position, |old| old.position_at(time));
                        let gear = TurningGear { start, velocity, wrap, since: time };
                        if row.gear != Some(gear) {
                            row.gear = Some(gear);
                            row.functions = Arc::new(row.functions.with_driver(FunctionDriver::Gear(gear), time));
                        }
                    }
                    if let Some(gear) = row.gear {
                        device.position = gear.position_at(time);
                    }
                }
            }
            if let Some(weapon) = weapon_definition(definition).filter(|_| !row.shots.is_empty() || !row.weapon.triggers.is_empty()) {
                let player_held = self.player_controlled && held_by_opened_unit(objects, index);
                step_weapon(row, weapon, game, time, dt, rules.time.tick_rate, player_held);
            }
            let old_shield = row.shield_state;
            let old_play = row.shield_play;
            if let Some((shield, definition)) = row.shield_state.as_mut().zip(definition.and_then(|definition| definition.shield.as_ref())) {
                shield.step(time, definition, rules.shields);
                if !shield.moves() && time > shield.play.at {
                    row.vitality[1] = shield.vitality;
                    row.shield_play = None;
                }
            }

            let vitality = [row.vitality[0], row.shield_state.as_ref().map_or(row.vitality[1], |shield| shield.vitality)];
            changed |= row.device_motion.waits(time);
            changed |= row.body != vitality[0] || row.shield != vitality[1] || old_device != row.device || old_play != row.shield_play;
            let shield_changed = old_shield.zip(row.shield_state).is_some_and(|(old, shield)| {
                old.damage != shield.damage || old.vitality != shield.vitality
            });
            if edited || changed || shield_changed || follows_changed || !row.weapon.triggers.is_empty() {
                row.body = vitality[0];
                row.shield = vitality[1];
                let mut inputs = row.base_inputs.clone();
                update_exports(&mut inputs, row, index, object, definition, game, time);
                if &inputs != row.functions.inputs() {
                    row.functions = Arc::new(row.functions.with_inputs(inputs, time));
                }
                if follows_changed {
                    if let Some(parent) = follows.as_ref() {
                        let functions = match object.origin {
                            ObjectOrigin::VariantChild { .. } => Some(row.functions.child_of(Arc::clone(parent), time)),
                            ObjectOrigin::Held { .. } => Some(row.functions.held_by(Arc::clone(parent), rules.sound.held_weapon_exports, time)),
                            ObjectOrigin::Placed { .. } | ObjectOrigin::Made | ObjectOrigin::Sky { .. } | ObjectOrigin::Opened => None,
                        };
                        if let Some(functions) = functions {
                            row.functions = Arc::new(functions);
                        }
                    }
                    row.parent_functions = follows;
                }
            }
            let mut values_changed = false;
            for at in 0..row.watched.len() {
                let (name, cached) = row.watched[at];
                let value = row.functions.value_at(name, time);
                if cached != value {
                    Arc::make_mut(&mut row.watched)[at].1 = value;
                    values_changed = true;
                }
            }
            let old_pose = row.pose.clone();
            let device = row.device;
            if row.clips_dirty || values_changed || old_device != row.device || (poses_with_time(row) && dt > 0.0) {
                pose_now(row, index, object, model, &PoseMoment { game, time, dt }, device, &mut pose_cache);
                row.clips_dirty = false;
            }
            let pose_changed = !same_handle(old_pose.as_ref(), row.pose.as_ref());
            if edited || values_changed || changed || camo_changed {
                let values = FunctionsAt::of_row(&row.watched, &row.functions, time);
                let colors = definition.map_or(row.initial_colors, |definition| {
                    change_colors_at(row.initial_colors, &definition.change_colors.functions, values)
                });
                let camo = definition.and_then(|definition| definition.camo.as_ref()).map_or(0.0, |rule| {
                    rule.always.unwrap_or_else(|| values.get(rule.amount).or_zero().clamp(0.0, 1.0))
                });
                let (camo, camo_from) = match row.carried_camo {
                    // Halo 2 hands its children the submission's own amount
                    // (0x672D03 to 0x672DFD), also to one whose function
                    // follows the unit's; in Halo CE a unit's own comes first
                    // (0x5E7514).
                    Some((amount, from)) if camo <= 0.0 || game == GameId::Halo2 => (amount, Some(from)),
                    Some(_) | None => (camo, None),
                };
                changed |= colors != row.change_colors || camo != row.camo || camo_from != row.camo_from;
                row.change_colors = colors;
                row.camo = camo;
                row.camo_from = camo_from;
            }
            if edited || moved || pose_changed {
                let root = node_world(row, 0);
                changed |= update_bounds(row, object, definition, &root, game);
                row.velocity = if dt > 0.0 { minus(position(&root), prior).map(|distance| distance / dt) } else { [0.0; 3] };
                bounds_changed = true;
            } else if dt > 0.0 {
                row.velocity = [0.0; 3];
            }
            if changed || values_changed || pose_changed {
                row.revision += 1;
            }
            let blend = game == GameId::HaloCe && row.device_motion.previous.zip(row.device).is_some_and(|(before, after)| before != after);
            row.running = if follows_pose || blend || live(row, definition) { Running::Live } else { Running::Frozen };
        }
        if bounds_changed && family_sphere(game) {
            grow_families(objects, rows);
        }
    }

    fn draw_classic(&mut self, fraction: f32, duration: f32) {
        let objects = &self.objects;
        let rows = Arc::make_mut(&mut self.rows);
        let mut pose_cache = PoseCache::new();
        for &index in self.order.iter() {
            let Some(object) = objects.get(index) else { continue };
            let transform = attached_transform(objects, rows, index);
            let row = &mut rows[index.at()];
            let old_pose = row.pose.clone();
            let moved = row.transform != transform;
            row.transform = transform;
            let model = objects.model_of(index).map(Arc::as_ref);
            if row.sky.is_some() || row.device_motion.previous.zip(row.device).is_some_and(|(before, now)| before != now) {
                let device = row.device.map(|device| {
                    let before = row.device_motion.previous.unwrap_or(device);
                    DeviceRest {
                        position: before.position + (device.position - before.position) * fraction,
                        power: before.power + (device.power - before.power) * fraction,
                        ..device
                    }
                });
                let time = if row.sky.is_some() { self.time } else { self.tick_time - f64::from((1.0 - fraction) * duration) };
                let moment = PoseMoment { game: GameId::HaloCe, time, dt: 0.0 };
                pose_now(row, index, object, model, &moment, device, &mut pose_cache);
            }
            if moved || !same_handle(old_pose.as_ref(), row.pose.as_ref()) {
                let root = node_world(row, 0);
                update_bounds(row, object, objects.definition_of(index).map(Arc::as_ref), &root, GameId::HaloCe);
                row.revision += 1;
            }
        }
    }
}

fn attached_transform(objects: &LevelObjects, rows: &[ObjectState], index: ObjectIndex) -> [f32; 12] {
    let row = &rows[index.at()];
    let Some((parent, attached)) = objects.get(index).and_then(|object| object.parent.zip(object.attach)) else { return row.anchor };
    let Some((parent_row, local)) = rows.get(parent.at()).zip(row.attachment) else { return row.anchor };
    compose(&node_world(parent_row, attached.node), &local)
}

fn same_handle<T: ?Sized>(old: Option<&Arc<T>>, new: Option<&Arc<T>>) -> bool {
    match (old, new) {
        (Some(old), Some(new)) => Arc::ptr_eq(old, new),
        (None, None) => true,
        (Some(_), None) | (None, Some(_)) => false,
    }
}

fn update_exports(
    inputs: &mut FunctionInputs, row: &ObjectState, index: ObjectIndex, object: &LevelObject,
    definition: Option<&ObjectDefinition>, game: GameId, time: f64,
) {
    if object.placed != row.placed || row.variant.is_some() {
        let variant = definition.and_then(|definition| {
            Some((definition.variant_index(row.variant.as_deref().unwrap_or(&object.variant))?, definition.variants.len()))
        });
        let rest = FunctionInputs::at_rest(index, object.kind, row.placed, variant, row.device, game);
        for name in [FunctionName::UNIT_OPEN, FunctionName::UNIT_CLOSED, FunctionName::VARIANT, FunctionName::CAN_BLINK] {
            inputs.set(name, rest.get(name));
        }
    }
    if row.vitality_overridden {
        inputs.set(FunctionName::BODY_VITALITY, Some(row.body));
        inputs.set(FunctionName::SHIELD_VITALITY, Some(row.shield));
        inputs.set(FunctionName::ALIVE, Some(if row.body > 0.0 { 1.0 } else { 0.0 }));
        inputs.set(FunctionName::SHIELD_DEPLETED, Some(if row.shield == 0.0 { 1.0 } else { 0.0 }));
    }
    if let Some(device) = row.device {
        let position = row.gear.map_or(device.position, |gear| gear.start);
        let device = DeviceRest { position, ..device };
        inputs.set_device(&device, game);
        if game != GameId::HaloCe
            && let Some(definition) = device_definition(definition)
        {
            inputs.set_device_change(&device, row.device_motion.change(definition, time), game);
            if let Some(cooldown) = definition.cooldown_at(row.age) {
                inputs.set_cooldown(cooldown);
            }
        }
    } else if object.device.is_some() {
        for name in [
            FunctionName::POSITION,
            FunctionName::POWER,
            FunctionName::LOCKED,
            FunctionName::LOOP,
            FunctionName::CHANGE_IN_POSITION,
            FunctionName::CHANGE_IN_POWER,
            FunctionName::DELAY,
            FunctionName::POSITION_WITH_DIRECTION,
        ] {
            inputs.set(name, None);
        }
    }
    if row.jeep.is_some() {
        inputs.set_jeep(row.jeep.as_ref());
    }
    if let Some(weapon) = weapon_definition(definition).filter(|_| !row.weapon.triggers.is_empty()) {
        for &name in WEAPON_INPUTS.iter() {
            if let Some(value) = row.weapon.input(weapon, name, time) {
                inputs.set(name, Some(value));
            }
        }
    }
    if let Some(on) = row.equipment {
        inputs.set(FunctionName::IS_ON, Some(if on { 1.0 } else { 0.0 }));
    }
    for (name, value) in row.panel.iter() {
        inputs.set(name, Some(value));
    }
    if let Some(shield) = row.shield_state {
        shield.write(inputs, GameRules::of(Some(game)).shields);
    }
}

fn poses_with_time(row: &ObjectState) -> bool {
    matches!(&row.animation, ObjectAnimation::AsPlaced)
        && (row.sky.is_some()
            || row.gear.is_some_and(|gear| gear.velocity != 0.0)
            || row.animator.as_ref().is_some_and(|animator| {
                matches!(animator.base, PreparedBase::Idle { .. })
                    || (!animator.idle_sleeps && animator.overlays.iter().any(|overlay| {
                        matches!(overlay.drive, OverlayDrive::Speed { .. }) && row.functions.value_at(overlay.weight, row.created + row.age).or_zero() > 0.0001
                    }))
            }))
}

fn live(row: &ObjectState, definition: Option<&ObjectDefinition>) -> bool {
    poses_with_time(row)
        || row.device_motion.moves()
        || device_definition(definition).and_then(|device| device.use_cooldown).is_some_and(|seconds| row.age < f64::from(seconds))
        || row.shield_state.is_some_and(|shield| shield.moves())
        || !row.shots.is_empty()
        || WEAPON_INPUTS.iter().any(|name| !row.weapon.triggers.is_empty() && row.functions.inputs().get(*name).unwrap_or(0.0) > 0.0)
        || row.watched.iter().any(|(name, _)| row.functions.moves(*name))
        || definition.and_then(|definition| definition.functions.as_ref()).is_some_and(|functions| {
            // Material meshes can be added after the rows have been built.
            functions.made().iter().any(|name| row.functions.moves(*name))
        })
}

fn update_bounds(row: &mut ObjectState, object: &LevelObject, definition: Option<&ObjectDefinition>, node: &[f32; 12], game: GameId) -> bool {
    let moved = || object.sphere.transformed(&compose(&row.transform, &affine_inverse(&object.transform)));
    let (mut sphere, light) = if let Some(definition) = definition {
        let cull = definition.cull_bounds.world(node);
        let mut light = definition.light_receive_bounds.world(node);
        if matches!(game, GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst) {
            light.center = std::array::from_fn(|axis| cull.center[axis] + definition.light_receive_bounds.center[axis] - definition.cull_bounds.center[axis]);
        }
        (if object.uses_stored_sphere(definition) { moved() } else { cull }, light)
    } else {
        let sphere = moved();
        (sphere, sphere)
    };
    if let Some(radius) = row.sound_reach {
        sphere = BoundingSphere { center: position(node), radius };
    }
    let changed = row.own_sphere != sphere || row.light_sphere != light;
    row.own_sphere = sphere;
    row.light_sphere = light;
    if !family_sphere(game) || object.parent.is_some() {
        row.sphere = sphere;
    }
    changed
}

impl ObjectStates {
    /// The definition's [`lighting_bounds`](ObjectDefinition::lighting_bounds)
    /// where `object` stands now: Halo CE's shadow matrix and its dynamic
    /// lights' reach. The object's light may be older: an edit moves an object
    /// without lighting it again. `None` without a definition.
    pub fn lighting_sphere(&self, object: ObjectIndex) -> Option<BoundingSphere> {
        Some(self.objects.definition_of(object)?.lighting_bounds.world(&self.row(object).transform))
    }

    /// The sphere the game connects `object` to the map by, and so lists it in
    /// clusters by: Halo 3 and later widen the sphere that holds the object
    /// and its children by [`OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE`] (Halo 3
    /// Sapien `object_compute_bounding_sphere` 0x140946DA0 adds 0.1 at
    /// 0x140946E91 before `object_reconnect_to_map`). Halo CE and Halo 2 list
    /// by the object's own sphere. An object whose definition says so goes by
    /// its light sphere instead ([`ObjectDefinition::attaches_by_light_sphere`]).
    pub fn attached_sphere(&self, object: ObjectIndex) -> BoundingSphere {
        let row = self.row(object);
        let by_light = self.objects.definition_of(object).is_some_and(|definition| definition.attaches_by_light_sphere);
        let sphere = if by_light { row.light_sphere } else { row.sphere };
        if family_sphere(self.objects.game) {
            BoundingSphere { radius: sphere.radius + OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE, ..sphere }
        } else {
            sphere
        }
    }
}

fn grow_families(objects: &LevelObjects, rows: &mut [ObjectState]) {
    for row in &mut *rows {
        row.family_radius = row.own_sphere.radius;
    }
    for (index, object) in objects.iter().filter(|(index, row)| *index != row.root) {
        let (Some(child), Some(root)) = (rows.get(index.at()), rows.get(object.root.at())) else { continue };
        if child.shown {
            let extent = length(minus(child.own_sphere.center, root.own_sphere.center)) + child.own_sphere.radius;
            rows[object.root.at()].family_radius = root.family_radius.max(extent);
        }
    }
    for (index, _) in objects.iter().filter(|(index, row)| *index == row.root) {
        let row = &mut rows[index.at()];
        let sphere = BoundingSphere { center: row.own_sphere.center, radius: row.family_radius };
        if row.sphere != sphere {
            row.sphere = sphere;
            row.revision += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::object_attachments::Scales;
    use crate::objects::object_definitions::AttachmentPolicy;
    use crate::objects::object_placement::{AttachedTo, test_placed_object};
    use crate::tag_files::test_kits::{definitions_root, documents};
    use blam_tags::TagFile;

    fn states(game: GameId, objects: Vec<LevelObject>) -> ObjectStates {
        let kit = documents(game, Vec::new());
        ObjectStates::new(Arc::new(LevelObjects { game, objects, ..LevelObjects::default() }), &ObjectClips::new(&kit.tags()))
    }

    /// Halo CE's `does not repeat automatically` (Sapien 0x5EBB92): held by
    /// a player's unit, one shot for each press; held by an actor's or by
    /// nobody, and without the flag, a shot each tick the trigger is held (a
    /// rate of 0 waits none).
    #[test]
    fn a_ce_trigger_that_does_not_repeat_fires_once_per_press_for_a_player() {
        for (flag, player_held, held_shots) in [(true, true, 1), (true, false, 4), (false, true, 4)] {
            let mut tag = TagFile::new(definitions_root().join(GameId::HaloCe.as_str()).join("weapon.json")).expect("the weapon definition");
            let mut root = tag.root_mut();
            root.field_path_mut("triggers").expect("triggers").as_block_mut().expect("a block").add_element();
            if flag {
                let mut triggers = root.field_path_mut("triggers").expect("triggers");
                let mut triggers = triggers.as_block_mut().expect("a block");
                let mut trigger = triggers.element_mut(0).expect("the trigger");
                assert_eq!(trigger.set_flags("flags", &["does not repeat automatically"], true), 1);
            }
            let weapon = WeaponDefinition::read(&tag.root(), GameId::HaloCe);
            assert_eq!(weapon.triggers[0].once_per_press, flag);

            let mut states = states(GameId::HaloCe, vec![test_placed_object(0, "", IDENTITY_TRANSFORM)]);
            let row = states.row_mut(ObjectIndex(0)).unwrap();
            let rate = AUTHORED_TICK_RATE;
            let shots = |ticks: std::ops::Range<u32>, row: &mut ObjectState| {
                ticks.filter(|tick| {
                    let now = (f64::from(*tick) + 0.5) / f64::from(rate);
                    let before = row.weapon.triggers.first().and_then(|trigger| trigger.last);
                    step_weapon(row, &weapon, GameId::HaloCe, now, 1.0 / rate, rate, player_held);
                    row.weapon.triggers.first().and_then(|trigger| trigger.last) != before
                }).count()
            };
            let press = |tick: u32| Firing { rate: 1.0, next: (f64::from(tick) + 0.25) / f64::from(rate), fired: false };
            row.shots.insert(0, press(1));
            assert_eq!(shots(1..5, row), held_shots, "flag {flag}, player {player_held}: held");
            row.shots.clear();
            assert_eq!(shots(5..7, row), 0, "let go");
            row.shots.insert(0, press(7));
            assert_eq!(shots(7..11, row), held_shots, "flag {flag}, player {player_held}: pressed again");
        }
    }

    /// Only a weapon on the opened unit is in a player's hands.
    #[test]
    fn a_player_holds_only_the_weapons_of_the_opened_unit() {
        let holder = |kind, origin| LevelObject { kind, origin, ..test_placed_object(0, "", IDENTITY_TRANSFORM) };
        let weapon = LevelObject { parent: Some(ObjectIndex(0)), ..holder(ObjectType::Weapon, ObjectOrigin::Held { hand: 0 }) };
        let held = |holder: LevelObject| held_by_opened_unit(&LevelObjects { objects: vec![holder, weapon.clone()], ..LevelObjects::default() }, ObjectIndex(1));
        assert!(held(holder(ObjectType::Biped, ObjectOrigin::Opened)));
        assert!(held(holder(ObjectType::Vehicle, ObjectOrigin::Opened)));
        assert!(!held(holder(ObjectType::Scenery, ObjectOrigin::Opened)));
        assert!(!held(holder(ObjectType::Biped, ObjectOrigin::Placed { created: 0, placement: 0 })));
        let alone = LevelObjects { objects: vec![holder(ObjectType::Weapon, ObjectOrigin::Opened)], ..LevelObjects::default() };
        assert!(!held_by_opened_unit(&alone, ObjectIndex(0)), "nobody holds it");
    }

    #[test]
    fn function_snapshots_keep_the_owners_sampling_clock() {
        let object = ObjectIndex(0);
        for (game, expected) in [(GameId::HaloCe, 0.25), (GameId::Halo3, 0.5)] {
            let mut states = states(game, vec![test_placed_object(0, "", IDENTITY_TRANSFORM)]);
            states.time = 0.5;
            states.tick_time = 0.25;
            let row = states.row_mut(object).unwrap();
            let gear = TurningGear { start: 0.0, since: 0.0, velocity: 1.0, wrap: 1.0 };
            row.functions = Arc::new(row.functions.with_driver(FunctionDriver::Gear(gear), 0.0));
            let snapshot = states.function_snapshot(object).unwrap();
            assert_eq!(states.function(object, FunctionName::POSITION).or_zero(), expected);
            states.time = 0.75;
            states.tick_time = 0.625;
            assert_eq!(snapshot.functions().get(FunctionName::POSITION).or_zero(), expected);
        }
    }

    /// An effect takes its object's ultimate parent's location: none is outside
    /// every BSP (Halo 3 Sapien 0x1404F6DA0), but not for a sky object.
    #[test]
    fn an_effect_on_an_object_stands_where_its_ultimate_parent_does() {
        let four = ClusterReference { bsp: 0, cluster: 4 };
        let nine = ClusterReference { bsp: 0, cluster: 9 };
        let root = |cluster| LevelObject { cluster, ..test_placed_object(0, "", IDENTITY_TRANSFORM) };
        let child = LevelObject {
            cluster: Some(nine),
            parent: Some(ObjectIndex(0)),
            attach: Some(AttachedTo { node: 0, local: IDENTITY_TRANSFORM }),
            ..root(None)
        };
        let inside = states(GameId::Halo3, vec![root(Some(four)), child.clone()]);
        assert_eq!(inside.effect_location(ObjectIndex(0)), PartLocation::Cluster(four));
        assert_eq!(inside.effect_location(ObjectIndex(1)), PartLocation::Cluster(four), "the parent's, not its own");
        let outside = states(GameId::Halo3, vec![root(None), child]);
        assert_eq!(outside.effect_location(ObjectIndex(0)), PartLocation::Outside);
        assert_eq!(outside.effect_location(ObjectIndex(1)), PartLocation::Outside);
        let sky = states(GameId::Halo4, vec![LevelObject { origin: ObjectOrigin::Sky { index: 0 }, ..root(None) }]);
        assert_eq!(sky.effect_location(ObjectIndex(0)), PartLocation::Unknown);
    }

    #[test]
    fn opened_and_placed_rows_have_the_same_rest_state() {
        let placement = test_placed_object(0, "", IDENTITY_TRANSFORM);
        let opened = LevelObject { origin: ObjectOrigin::Opened, ..placement.clone() };
        let scenario = states(GameId::Halo2, vec![placement]);
        let preview = states(GameId::Halo2, vec![opened]);
        let (scenario, preview) = (scenario.row(ObjectIndex(0)), preview.row(ObjectIndex(0)));
        assert_eq!(scenario.pose, preview.pose);
        assert_eq!(scenario.transform, preview.transform);
        assert_eq!(scenario.sphere, preview.sphere);
        assert_eq!(scenario.permutations, preview.permutations);
        assert_eq!(scenario.change_colors, preview.change_colors);
        assert_eq!(scenario.running, Running::Frozen);
        assert_eq!(preview.running, Running::Frozen);
    }

    #[test]
    fn posed_marker_drives_child_bounds_and_the_attachment() {
        let mut parent = test_placed_object(0, "", IDENTITY_TRANSFORM);
        let child = LevelObject {
            parent: Some(ObjectIndex(0)),
            attach: Some(AttachedTo { node: 0, local: translation([3.0, 0.0, 0.0]) }),
            ..test_placed_object(0, "", IDENTITY_TRANSFORM)
        };
        parent.pose = Some(Arc::from([[1.0, 0.0, 0.0, 2.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]));
        let kit = documents(GameId::Halo3, Vec::new());
        let model = ObjectModel {
            nodes: Arc::from([crate::models::render_model_markers::RenderModelPreviewNode {
                inverse_bind: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                ..Default::default()
            }]),
            ..ObjectModel::default()
        };
        let objects = LevelObjects { objects: vec![parent, child], models: vec![Arc::new(model)], ..LevelObjects::default() };
        let mut states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&kit.tags()));
        let original = states.clone();
        states.set_transform(ObjectIndex(0), translation([4.0, 0.0, 0.0]));
        assert_eq!(position(&original.row(ObjectIndex(1)).transform), [5.0, 0.0, 0.0]);
        assert_eq!(position(&states.row(ObjectIndex(1)).transform), [9.0, 0.0, 0.0]);
        assert_eq!(states.row(ObjectIndex(0)).sphere.radius, 6.0);
        assert_eq!(states.row(ObjectIndex(1)).velocity, [0.0; 3]);
        let carried = Carried {
            definition: Arc::new(()),
            at: MarkerAt { object: ObjectIndex(0), marker: None, node: 0, local: translation([3.0, 0.0, 0.0]), follow: Follow::Node },
            scales: Scales { primary: FunctionName::NONE, secondary: FunctionName::ZERO },
            change_color: Some(0),
            source: CarriedSource::Attachment { index: 0 },
            policy: AttachmentPolicy::default(),
        };
        let now = states.now(&carried);
        assert_eq!(position(&now.frame), position(&states.row(ObjectIndex(1)).transform));
        assert_eq!(now.scales, [FunctionValue::ON, FunctionValue::OFF]);
        assert_eq!(now.change_color, Some([1.0; 3]));
        states.set_shown(ObjectIndex(1), false);
        assert_eq!(states.row(ObjectIndex(0)).sphere.radius, 1.0);
    }

    #[test]
    fn wall_clock_invalidates_only_subscribed_rows_when_their_value_changes() {
        let fixture = test_placed_object(0, "", IDENTITY_TRANSFORM);
        let fixture2 = LevelObject { root: ObjectIndex(1), ..fixture.clone() };
        let mut states = states(GameId::Halo3, vec![fixture, fixture2]);
        let [clock, still] = [ObjectIndex(0), ObjectIndex(1)];
        assert!(!states.uses_wall_clock());
        states.watch(clock, &[FunctionName::TIME_MINUTES, FunctionName::HOLIDAY]);
        assert!(states.uses_wall_clock());
        let untouched = states.revision(still);
        let stamp = WallClock { month: 10, day: 31, hour: 12, minute: 30, second: 0 };
        states.set_wall_clock(stamp);
        assert_eq!(states.function(clock, FunctionName::TIME_MINUTES).value, 0.5);
        assert_eq!(states.function(clock, FunctionName::HOLIDAY).value, 0.75);
        let revision = states.revision(clock);
        states.set_wall_clock(stamp);
        states.set_wall_clock(WallClock { second: 1, ..stamp });
        assert_eq!(states.revision(clock), revision);
        assert_eq!(states.revision(still), untouched);
        states.set_wall_clock(WallClock { minute: 45, ..stamp });
        assert_eq!(states.function(clock, FunctionName::TIME_MINUTES).value, 0.75);
        assert!(states.revision(clock) > revision);
    }

    /// The editor's switch for one sheet: it hides that sheet alone, counts
    /// as a change of the row once, and leaves a sheet it never named shown.
    #[test]
    fn a_sheet_is_hidden_alone_and_shown_again() {
        let mut states = states(GameId::HaloReach, vec![test_placed_object(0, "", IDENTITY_TRANSFORM)]);
        let object = ObjectIndex(0);
        assert!(states.sheet_shown(object, 0) && states.sheet_shown(object, 1));
        let revision = states.revision(object);
        states.set_sheet_shown(object, 1, false);
        assert!(states.sheet_shown(object, 0), "the other sheet stays");
        assert!(!states.sheet_shown(object, 1));
        assert_eq!(states.revision(object), revision + 1);
        states.set_sheet_shown(object, 1, false);
        assert_eq!(states.revision(object), revision + 1, "no change, no new revision");
        states.set_sheet_shown(object, 1, true);
        assert!(states.sheet_shown(object, 1));
        assert!(states.sheet_shown(ObjectIndex(7), 0), "an object out of the list hides nothing");
    }

    /// Halo 3 and later list an object by the sphere holding it and its
    /// children, 0.1 wider (Halo 3 Sapien 0x140946E91); the object's own
    /// family sphere keeps no margin. The control: Halo 2 lists by the
    /// object's own sphere.
    #[test]
    fn attached_spheres_hold_the_children_about_the_parents_centre() {
        let parent = test_placed_object(0, "", IDENTITY_TRANSFORM);
        let child = LevelObject {
            parent: Some(ObjectIndex(0)),
            attach: Some(AttachedTo { node: 0, local: translation([3.0, 0.0, 0.0]) }),
            ..test_placed_object(0, "", IDENTITY_TRANSFORM)
        };
        let halo3 = states(GameId::Halo3, vec![parent.clone(), child]);
        let family = halo3.row(ObjectIndex(0)).sphere;
        let attached = halo3.attached_sphere(ObjectIndex(0));
        assert_eq!(attached.center, family.center);
        assert!((attached.radius - (family.radius + 0.1)).abs() < 1e-6, "{attached:?} from {family:?}");
        let alone = states(GameId::Halo2, vec![parent]);
        assert_eq!(alone.attached_sphere(ObjectIndex(0)), alone.row(ObjectIndex(0)).sphere, "control: Halo 2 adds no margin");
    }

    /// Halo 2, Halo 3, ODST, Reach, Halo 4 and H2A lay a device's power clip at
    /// its first frame until the power moves (`device_update`: Halo 2 Sapien
    /// 0xA58BC0, Halo 3 0x1409DA0CD, ODST 0x140A80A1D, Reach 0x1411440F7,
    /// Halo 4 0x1412BB502, H2A 0x1412B9CE2), whatever power it was placed
    /// with; once it moves the clip follows it. Halo 5 keeps Halo 4's rule.
    #[test]
    fn a_device_rests_at_its_power_clips_first_frame_until_the_power_moves() {
        let rest = DeviceRest { position: 0.0, power: 1.0, reversed: false, machine: None };
        let games = [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp, GameId::Halo5];
        for game in games {
            assert_eq!(power_channel_clock(game, Some(rest), false), PlaybackClock::Ratio(0.0), "{game:?} at rest");
            assert_eq!(power_channel_clock(game, Some(rest), true), PlaybackClock::Ratio(1.0), "{game:?} once moved");
        }
        let definition = DeviceDefinition {
            kind: ObjectType::Machine,
            position_rate: [1.0; 2],
            position_acceleration: [0.0; 2],
            power_rate: [1.0; 2],
            power_acceleration: [0.0; 2],
            delay: 0.0,
            door_open_time: 0.0,
            gear: None,
            effects: Vec::new(),
            power_effects: Vec::new(),
            delay_effect: None,
            position_clip: PositionClipRule::default(),
            use_cooldown: None,
        };
        let mut device = rest;
        let mut motion = DeviceMotion::default();
        motion.request(device, None, Some(1.0), 0.0, 0.0);
        motion.advance(&mut device, &definition, 0.0, 0.1, false);
        assert!(!motion.power_moved, "asking for the power it has moves nothing");
        motion.request(device, None, Some(0.0), 0.0, 0.0);
        motion.advance(&mut device, &definition, 0.0, 0.1, false);
        assert!(motion.power_moved);
        assert!((device.power - 0.9).abs() < 1e-6);
    }

    /// A device on its way exports its speed as a share of the powered one,
    /// and its delay until it stands again.
    #[test]
    fn a_moving_device_exports_its_change_and_delay() {
        let definition = DeviceDefinition {
            kind: ObjectType::Machine,
            position_rate: [0.5, 0.25],
            position_acceleration: [0.0; 2],
            power_rate: [1.0; 2],
            power_acceleration: [0.0; 2],
            delay: 2.0,
            door_open_time: 0.0,
            gear: None,
            effects: Vec::new(),
            power_effects: Vec::new(),
            delay_effect: None,
            position_clip: PositionClipRule::default(),
            use_cooldown: None,
        };
        let mut device = DeviceRest { position: 0.0, power: 0.0, reversed: false, machine: None };
        let mut motion = DeviceMotion::default();
        assert_eq!(motion.change(&definition, 0.0), DeviceChange::default(), "at rest");
        motion.request(device, Some(1.0), None, definition.delay, 0.0);
        motion.advance(&mut device, &definition, 1.0, 1.0, false);
        assert_eq!(motion.change(&definition, 1.0), DeviceChange { delay: 0.5, ..DeviceChange::default() });
        assert!(motion.waits(1.0) && !motion.waits(2.0));
        motion.advance(&mut device, &definition, 3.0, 1.0, false);
        assert_eq!(motion.change(&definition, 3.0), DeviceChange { position: 0.5, delay: 1.0, ..DeviceChange::default() }, "without power at half the speed");
        motion.advance(&mut device, &definition, 7.0, 4.0, false);
        assert_eq!((device.position, motion.change(&definition, 7.0)), (1.0, DeviceChange::default()), "there");
        motion.request(device, Some(0.0), None, 0.0, 7.0);
        motion.advance(&mut device, &definition, 8.0, 1.0, false);
        assert!(motion.change(&definition, 8.0).closes);
        assert!(waits_at(GameId::Halo4, 0.0) && !waits_at(GameId::Halo4, 1.0));
    }

    /// A dispenser counts its cooldown in whole seconds from its making.
    #[test]
    fn a_dispenser_is_ready_after_its_cooldown() {
        let mut inputs = FunctionInputs::default();
        let definition = |seconds| DeviceDefinition {
            kind: ObjectType::Dispenser,
            position_rate: [0.0; 2],
            position_acceleration: [0.0; 2],
            power_rate: [0.0; 2],
            power_acceleration: [0.0; 2],
            delay: 0.0,
            door_open_time: 0.0,
            gear: None,
            effects: Vec::new(),
            power_effects: Vec::new(),
            delay_effect: None,
            position_clip: PositionClipRule::default(),
            use_cooldown: seconds,
        };
        let mut read = |seconds, age| {
            inputs.set_cooldown(definition(Some(seconds)).cooldown_at(age).expect("a dispenser"));
            [FunctionName::COOLDOWN, FunctionName::READY].map(|name| inputs.get(name))
        };
        assert_eq!(read(4, 1.9), [Some(0.25), Some(0.0)]);
        assert_eq!(read(4, 9.0), [Some(1.0), Some(1.0)]);
        assert_eq!(read(0, 9.0), [Some(0.0), Some(0.0)], "0 over 0");
        assert_eq!(definition(None).cooldown_at(9.0), None);
    }

    /// Halo CE keeps no power channel: its device's node pass lays the power
    /// clip at the power whether or not it has moved, at frame `frame count ·
    /// power`, a frame past the last blending toward frame 0 (Sapien 0x63CC40
    /// at 0x63CDAB, 0x58E240). Campaign Evolved is not read and keeps the
    /// power as the ratio.
    #[test]
    fn a_halo_ce_device_lays_its_power_clip_at_its_power_over_the_whole_count() {
        let rest = DeviceRest { position: 0.0, power: 0.75, reversed: false, machine: None };
        for moved in [false, true] {
            assert_eq!(power_channel_clock(GameId::HaloCe, Some(rest), moved), PlaybackClock::SkyOverlay { phase: 0.75 }, "moved {moved}");
        }
        assert_eq!(power_channel_clock(GameId::HaloCe, None, false), PlaybackClock::SkyOverlay { phase: 1.0 });
        assert_eq!(power_channel_clock(GameId::CampaignEvolved, Some(rest), false), PlaybackClock::Ratio(0.75));
    }

    /// A Halo CE device whose looping whole-frame position clip comes to a
    /// frame past its last lays nothing there (0x58D9EC), so the default node
    /// orientations Sapien sets first (0x4A7930 → 0x5822C0) stand: the
    /// animator keeps the default pose for it. Other position clips always
    /// lay a frame and need none.
    #[test]
    fn a_halo_ce_device_past_its_last_whole_frame_keeps_the_default_pose() {
        let clip = ClipRef { graph: 0, clip: 0 };
        let device = |position_clip| PreparedBase::Device { position: Some(clip), power: None, gear: None, position_clip };
        let past = PositionClipRule { loops: true, whole_frames: true };
        assert_eq!(past.clock(1.0, 10), None);
        assert!(keeps_bind_pose(device(past)));
        assert!(!keeps_bind_pose(device(PositionClipRule::default())));
        assert!(!keeps_bind_pose(device(PositionClipRule { loops: false, whole_frames: true })));
        assert!(keeps_bind_pose(PreparedBase::Device { position: None, power: None, gear: None, position_clip: PositionClipRule::default() }));
    }

    /// On a node turned a quarter about z and moved up, a place follows the
    /// node's position whatever it follows; one with `use parent position but
    /// world orientation` (`effect_get_node_matrix`) or `use world orientation`
    /// keeps the world's axes.
    #[test]
    fn a_world_oriented_place_does_not_turn_with_its_node() {
        let mut posed = test_placed_object(0, "", IDENTITY_TRANSFORM);
        posed.pose = Some(Arc::from([[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 2.0]]));
        let kit = documents(GameId::Halo3, Vec::new());
        let model = ObjectModel {
            nodes: Arc::from([crate::models::render_model_markers::RenderModelPreviewNode {
                inverse_bind: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                ..Default::default()
            }]),
            ..ObjectModel::default()
        };
        let objects = LevelObjects { objects: vec![posed], models: vec![Arc::new(model)], ..LevelObjects::default() };
        let states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&kit.tags()));
        let at = |follow| states.marker(&MarkerAt { object: ObjectIndex(0), marker: None, node: 0, local: IDENTITY_TRANSFORM, follow });
        let (turned, kept, world) = (at(Follow::Node), at(Follow::NodePosition), at(Follow::WorldPosition));
        assert_eq!(position(&turned), [0.0, 0.0, 2.0]);
        assert_eq!([position(&kept), position(&world)], [position(&turned); 2]);
        assert_ne!(turned[0..3], [1.0, 0.0, 0.0], "the node's turn: {turned:?}");
        for frame in [kept, world] {
            assert_eq!((&frame[0..3], &frame[6..9]), (&[1.0, 0.0, 0.0][..], &[0.0, 0.0, 1.0][..]), "{frame:?}");
        }
    }

    /// A place set off its node: on a node turned a quarter about up and moved
    /// to x 5, one that follows the node is carried round by its turn; one
    /// with `use parent position but world orientation` keeps its offset along
    /// the world's axes from where the node's origin goes, as a world-oriented
    /// emitter or system on the object's own marker does (WP19-a-S4-03); one
    /// with `use world orientation` stands where the turn carries it.
    #[test]
    fn a_world_oriented_place_keeps_its_offset_from_the_node_origin() {
        let turned = [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 5.0, 0.0, 0.0];
        let states = states(GameId::HaloReach, vec![test_placed_object(0, "", turned)]);
        let at = |follow| states.marker(&MarkerAt { object: ObjectIndex(0), marker: None, node: 0, local: translation([1.0, 2.0, 0.0]), follow });
        let near = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5);
        let (node, kept, world) = (at(Follow::Node), at(Follow::NodePosition), at(Follow::WorldPosition));
        assert!(near(position(&node), [3.0, 1.0, 0.0]), "{node:?}");
        assert!(near(position(&kept), [6.0, 2.0, 0.0]), "the node's origin, then the offset unturned: {kept:?}");
        assert!(near(position(&world), [3.0, 1.0, 0.0]), "{world:?}");
        for frame in [kept, world] {
            assert_eq!(&frame[0..3], &[1.0, 0.0, 0.0][..], "the world's axes: {frame:?}");
        }
    }

    /// A Halo 2 cue of a later tick of a step reads its marker with the clip
    /// put back where it stood as that tick began; the row keeps the step's
    /// pose, and an object without a clip has no such marker.
    #[test]
    fn a_marker_is_read_with_the_clip_put_back_in_time() {
        let model = ObjectModel {
            nodes: Arc::from([crate::models::render_model_markers::RenderModelPreviewNode {
                name: "root".to_owned(),
                parent: -1,
                bind_rotation: [0.0, 0.0, 0.0, 1.0],
                bind_translation: [0.0; 3],
                inverse_bind: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            }]),
            ..ObjectModel::default()
        };
        let kit = documents(GameId::Halo2, Vec::new());
        let objects = LevelObjects { game: GameId::Halo2, objects: vec![test_placed_object(0, "", IDENTITY_TRANSFORM)], models: vec![Arc::new(model)], ..LevelObjects::default() };
        let mut states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&kit.tags()));
        let at = MarkerAt { object: ObjectIndex(0), marker: None, node: 0, local: IDENTITY_TRANSFORM, follow: Follow::Node };
        assert_eq!(states.marker_at_clip_time(&at, 0.0), None, "no clip");
        let raised = |z: f32| RealOrientation { translation: RealPoint3d { x: 0.0, y: 0.0, z }, ..RealOrientation::IDENTITY };
        let clip = ClipPose {
            frames: 3,
            nodes: 1,
            loop_frame: 0,
            transforms: Box::from([raised(0.0), raised(1.0), raised(2.0)]),
            movement: RootMovement::default(),
            solvers: Vec::new(),
            offsets: None,
            facial: None,
        };
        let frame = |frame: f64| frame / f64::from(AUTHORED_TICK_RATE);
        let play = ClipPlay {
            clip: Arc::new(clip),
            nodes: Arc::new(NodeMap::SAME),
            clock: PlaybackClock::Once,
            time: frame(2.0),
            overlays: Vec::new(),
            muted: Arc::default(),
            root_movement: false,
            weapon_ik: Vec::new(),
            hand_pose: None,
        };
        states.set_animation(ObjectIndex(0), ObjectAnimation::Clip(play));
        assert!((position(&states.marker(&at))[2] - 2.0).abs() < 1e-5, "the step's pose");
        let back = states.marker_at_clip_time(&at, frame(1.0)).expect("it plays a clip");
        assert!((position(&back)[2] - 1.0).abs() < 1e-5, "as the tick began: {back:?}");
        assert!((position(&states.marker(&at))[2] - 2.0).abs() < 1e-5, "the row keeps its pose");
    }

    /// Halo 2 updates every object, cue callbacks included, before it writes
    /// any node matrices (Sapien `game_update` 0x5E9AB0: 0x9D9890 at
    /// 0x5E9D02, then 0x9D8C20 at 0x5E9D21), so a child's cue reads its
    /// parent as the tick began too: with both clips put back, the child's
    /// marker stands on the parent's node as it was then; with its own alone,
    /// on the parent as it stands.
    #[test]
    fn a_childs_marker_is_read_on_its_parent_put_back_in_time() {
        let model = ObjectModel {
            nodes: Arc::from([crate::models::render_model_markers::RenderModelPreviewNode {
                name: "root".to_owned(),
                parent: -1,
                bind_rotation: [0.0, 0.0, 0.0, 1.0],
                bind_translation: [0.0; 3],
                inverse_bind: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            }]),
            ..ObjectModel::default()
        };
        let kit = documents(GameId::Halo2, Vec::new());
        let child = LevelObject {
            parent: Some(ObjectIndex(0)),
            attach: Some(AttachedTo { node: 0, local: translation([3.0, 0.0, 0.0]) }),
            ..test_placed_object(0, "", IDENTITY_TRANSFORM)
        };
        let objects = LevelObjects {
            game: GameId::Halo2,
            objects: vec![test_placed_object(0, "", IDENTITY_TRANSFORM), child],
            models: vec![Arc::new(model)],
            ..LevelObjects::default()
        };
        let mut states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&kit.tags()));
        let raised = |z: f32| RealOrientation { translation: RealPoint3d { x: 0.0, y: 0.0, z }, ..RealOrientation::IDENTITY };
        let clip = Arc::new(ClipPose {
            frames: 3,
            nodes: 1,
            loop_frame: 0,
            transforms: Box::from([raised(0.0), raised(1.0), raised(2.0)]),
            movement: RootMovement::default(),
            solvers: Vec::new(),
            offsets: None,
            facial: None,
        });
        let frame = |frame: f64| frame / f64::from(AUTHORED_TICK_RATE);
        let play = ClipPlay {
            clip,
            nodes: Arc::new(NodeMap::SAME),
            clock: PlaybackClock::Once,
            time: frame(2.0),
            overlays: Vec::new(),
            muted: Arc::default(),
            root_movement: false,
            weapon_ik: Vec::new(),
            hand_pose: None,
        };
        let (parent, child) = (ObjectIndex(0), ObjectIndex(1));
        states.set_animation(parent, ObjectAnimation::Clip(play.clone()));
        states.set_animation(child, ObjectAnimation::Clip(play));
        let at = MarkerAt { object: child, marker: None, node: 0, local: IDENTITY_TRANSFORM, follow: Follow::Node };
        let now = position(&states.marker(&at));
        assert!((now[0] - 3.0).abs() < 1e-5 && (now[2] - 4.0).abs() < 1e-5, "the step's pose: {now:?}");
        let own = position(&states.marker_at_clip_time(&at, frame(1.0)).expect("it plays a clip"));
        assert!((own[2] - 3.0).abs() < 1e-5, "its own clip put back, the parent as it stands: {own:?}");
        let family = position(&states.marker_at_clip_times(&at, &|_| Some(frame(1.0))));
        assert!((family[0] - 3.0).abs() < 1e-5 && (family[2] - 2.0).abs() < 1e-5, "both put back: {family:?}");
        assert_eq!(position(&states.marker(&at)), now, "the rows keep their poses");
    }
}
