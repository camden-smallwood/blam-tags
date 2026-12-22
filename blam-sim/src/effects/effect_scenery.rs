//! Effect scenery and the objects whose attachments start effects (Ares
//! `effects/effect_scenery.cpp`): what of a level's placed
//! objects' effects exists at a time ([`EffectScenery`]): which objects are
//! read, which of their attachments start, the projectiles their parts fire,
//! the space their particles run in. A renderer builds its particle sets,
//! light volumes and beams from these decisions.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;
use blam_tags::tag_file_backends::TagSource;
use crate::effects::particles::{ParticleSystem, particle_ground};
use blam_tags::math::matrix_math::{max_axis_scale, transform_point};
use blam_tags::math::real_math::unit_or_unchanged as normalize;
use crate::items::equipment::COUNTED_NAMES;
use crate::models::models::LoadedRenderModel;
use crate::objects::object_functions::live::{EffectValues, LiveObject, LiveObjects};
use crate::objects::object_placement::ObjectType;
use crate::objects::object_types::object_group_tag;
use crate::render::render_view::PlacementTurn;
use crate::tag_files::object_load::ObjectHost;
use crate::scenario::scenario::Placement;
use crate::scenario::scenario_zone_state::Level;
use crate::objects::object_attachments::attachment_refs;
use crate::objects::object_placement::placement_transform;
use blam_tags::game::GameId;

/// A placement's matrix in its game's rule: Halo 2's `rotate_euler` frame
/// (Sapien `0x5C3F60`, the same rotation as `euler_basis`, with Halo 2's
/// scale-or-one), else Halo 3's (`euler_basis`, which Reach and Halo CE's
/// composes place by too).
pub fn placement_transform_of(game: GameId, placement: &Placement) -> [f32; 12] {
    if game == GameId::Halo2 {
        let p = placement.position;
        crate::objects::object_placement_halo2::placement_transform([p.x, p.y, p.z], placement.rotation, placement.scale_or_one())
    } else {
        placement_transform(placement)
    }
}

/// Whether a created object's attachments run in the level at rest. Halo
/// CE: not for a placement flagged `not placed / automatically`. The game
/// does not create it at load (`object_new_from_scenario` MCC `0x804AE0`
/// returns none for an initial placement with that bit, 2-ce §1.4, §1.6).
/// A script creates it later (`object_create`, `object_new_by_name` MCC
/// `0x804A60`), and its attachments start then: a10's cryotube steam
/// (`cryotube_1_steam_1`.., `help_a10.hsc`) plays only while a pod opens.
/// Sapien's sync still creates it (S `0x4DC800`), so its model draws; its
/// effects, and its dynamic lights and their flares (`level_objects`), are
/// the game's at rest, as every other effect here is: a10's alert lights
/// (`cryo_explosion_light_2`..) stay dark.
///
/// Halo 3, ODST, Reach and Halo 4 the same (RH-FX): their creation at load
/// skips a placement with `not automatically` (placement flags bit 0) in
/// both passes, editor or not (the test is not under `game_in_editor`):
/// Halo 3 `object_placement_create_active_zone_set_objects` (halo3.dll
/// 0x18037915C, `!(flags & 1)`) and `object_placement_create_global_objects`
/// (0x180378DC0); ODST atlas_tag_test 0x140AF9620 and 0x140AF9C90; Reach
/// reach_tag_test 0x140D31560 and `scenario_object_is_placed_globally`
/// 0x140D34D90; Halo 4 halo4_tag_test 0x140E290E0 (0x140E2951F–37) and
/// 0x140E2C980. `Level::objects` leaves such placements out unless the
/// creation options ask for them (Sapien's option); when they are made,
/// their models draw and their effects wait on the script that would
/// create them. Halo 2 the same (H2-FX-AUDIT): its creation at load
/// (MCC halo2_mcc_tool 0xA69800) asks `sub_A6B4B0(type, placement, 0)`
/// (`object_placement.cpp` l.1185), which refuses `flags & 1` unless its
/// third argument says otherwise; only the script's `object_create`
/// (0xA6AB60) passes 1.
pub fn runs_at_rest(_game: GameId, placement: &Placement) -> bool {
    !placement.flags.not_automatically
}

/// Whether `object` attaches something it starts at rest: an `effect`
/// (Halo CE: or a `particle_system`) whose `primary scale` is unset (a
/// string id from Halo 2 on; Halo CE's `none` of `A out`..`D out`).
pub fn starts_effects_at_rest(object: &blam_tags::TagFile, game: GameId) -> bool {
    let effect = u32::from_be_bytes(*b"effe");
    let system = u32::from_be_bytes(*b"pctl");
    let contrail = u32::from_be_bytes(*b"cont");
    attachment_refs(object).any(|(group, _, attachment)| {
        let wanted = group == effect || (game == GameId::HaloCe && (group == system || group == contrail));
        let scale = attachment.read_string_id("primary scale").or_else(|| attachment.read_enum_option("primary scale"));
        wanted && scale.is_none_or(|name| name.is_empty() || name == "one" || name.eq_ignore_ascii_case("none"))
    })
}

/// A gen3 definition's object functions and what of it one placement's
/// values depend on: `attachments_update` (Ares
/// `objects.cpp:10586`) starts an effect attachment (`effect_new_looping`)
/// while its primary scale is unset or on (`object_get_function_value`'s
/// active), and the effect reads the scale's value as its scale A.
#[derive(Default)]
pub struct SceneryFunctions {
    /// None for a definition with no `functions` block: only an unset
    /// scale (`""`, `one`) reads on.
    pub functions: Option<Arc<crate::objects::object_functions::ObjectFunctions>>,
    /// Each effect attachment's primary scale.
    pub scales: Vec<String>,
    /// The model's variant names, and the definition's default variant.
    pub variants: Vec<String>,
    pub default_variant: String,
}

impl SceneryFunctions {
    /// For `object` (its `model`'s variants, damage info), `game`'s rules.
    pub fn read(game: blam_tags::game::GameFamily, object: &blam_tags::TagFile, model: Option<&blam_tags::TagFile>) -> Self {
        use crate::tag_files::tag_fields::elements;
        let effect = u32::from_be_bytes(*b"effe");
        Self {
            functions: crate::objects::object_functions::read_gen3_object_functions(game, object, model).map(Arc::new),
            scales: attachment_refs(object).filter(|(group, ..)| *group == effect).map(|(_, _, a)| a.read_string_id("primary scale").unwrap_or_default()).collect(),
            variants: model.map(|m| elements(m.root(), "variants").iter().map(|v| v.read_string_id("name").unwrap_or_default()).collect()).unwrap_or_default(),
            default_variant: crate::tag_files::tag_fields::object_default_variant(object).unwrap_or_default(),
        }
    }

    /// Halo 2's: the object's functions with its type's exports
    /// (`read_object_functions`, which takes `h2::function_exports`).
    pub fn read_halo2(object: &blam_tags::TagFile, model: Option<&blam_tags::TagFile>) -> Self {
        use crate::tag_files::tag_fields::elements;
        let effect = u32::from_be_bytes(*b"effe");
        Self {
            functions: crate::objects::object_functions::read_object_functions(object, model).map(Arc::new),
            scales: attachment_refs(object).filter(|(group, ..)| *group == effect).map(|(_, _, a)| a.read_string_id("primary scale").unwrap_or_default()).collect(),
            variants: model.map(|m| elements(m.root(), "variants").iter().map(|v| v.read_string_id("name").unwrap_or_default()).collect()).unwrap_or_default(),
            default_variant: crate::tag_files::tag_fields::object_default_variant(object).unwrap_or_default(),
        }
    }

    /// Whether any placement could start one of its effect attachments: one
    /// is unset, or one is on for a placement with nothing of its own, or
    /// one depends on what placements differ by (their hash, variant or
    /// device state) or moves as the level plays, so each placement is
    /// asked. Loading the systems is what this saves for every vehicle and
    /// weapon whose effects wait on a driver or a trigger.
    pub fn may_start(&self) -> bool {
        if self.scales.iter().any(|name| name.is_empty() || name == "one") {
            return true;
        }
        let Some(functions) = &self.functions else { return false };
        const PER_PLACEMENT: [&str; 6] = ["random_constant", "variant", "position", "power", "locked", "loop"];
        if functions.reads_any(&self.scales, &PER_PLACEMENT) || self.may_move() {
            return !self.scales.is_empty();
        }
        let variant = (!self.variants.is_empty()).then_some((0, self.variants.len()));
        let inputs = crate::objects::object_functions::halo3_rest_inputs(0, variant, None);
        self.scales.iter().any(|name| functions.at_rest(name, &inputs, crate::game::game_time::STILL_TIME, 0).1)
    }

    /// Whether one of the scales may come on or go off as the level plays:
    /// it reads a periodic function, or what loose equipment counts.
    pub fn may_move(&self) -> bool {
        self.functions
            .as_ref()
            .is_some_and(|functions| functions.clock_moves(&functions.reaching(&self.scales)) || functions.reads_any(&self.scales, &COUNTED_NAMES))
    }

    /// The placement's functions as the level plays, where one is periodic.
    fn live(&self, level: &Level, object: usize, placement: &Placement) -> Option<Arc<LiveObject>> {
        let functions = self.functions.as_ref().filter(|functions| functions.has_periodic())?;
        Some(Arc::new(LiveObject::clocked(Arc::clone(functions), self.inputs(level, object, placement), object as u32)))
    }

    /// What one placement gives the functions (`halo3_rest_inputs`): `object`
    /// its `Level::objects` index, its variant (`model_find_variant_by_name`:
    /// an empty name the default, still empty the first) and device state.
    pub fn inputs(&self, level: &Level, object: usize, placement: &Placement) -> crate::objects::object_functions::FunctionValues {
        use crate::objects::object_functions::DeviceRestValues;
        use crate::objects::object_functions::halo3_rest_inputs;
        let name = placement.variant.as_deref().filter(|v| !v.is_empty()).unwrap_or(self.default_variant.as_str());
        let variant = if name.is_empty() { (!self.variants.is_empty()).then_some(0) } else { self.variants.iter().position(|v| v == name) };
        let device_position = level.objects.get(object).and_then(|o| o.device_position);
        let device = crate::devices::devices::device_rest(&level.scenario, placement, device_position)
            .map(|d| DeviceRestValues { position: d.position, power: d.power });
        halo3_rest_inputs(object as u32, variant.map(|v| (v, self.variants.len())), device)
    }

    /// Each scale's value and whether it is on, at `time`.
    pub fn scale(&self, name: &str, inputs: &crate::objects::object_functions::FunctionValues, time: f32, object: usize) -> (f32, bool) {
        match &self.functions {
            Some(functions) => functions.at_rest(name, inputs, time, object as u32),
            None if name.is_empty() || name == "one" => (1.0, true),
            None => (0.0, false),
        }
    }

    /// The function values the placement's systems read, if any of its
    /// effect attachments starts: every name the functions make or read and
    /// every scale, a scale that is off read as 0 (its effect never
    /// started).
    pub fn values_if_started(&self, level: &Level, object: usize, placement: &Placement, time: f32) -> Option<crate::objects::object_functions::FunctionValues> {
        let inputs = self.inputs(level, object, placement);
        let states: Vec<(f32, bool)> = self.scales.iter().map(|name| self.scale(name, &inputs, time, object)).collect();
        if !states.iter().any(|(_, on)| *on) {
            return None;
        }
        let mut values = self.functions.as_ref().map(|f| f.values_at_rest(&inputs, &[], time, object as u32)).unwrap_or_default();
        for (name, (value, on)) in self.scales.iter().zip(states) {
            if !name.is_empty() {
                values.insert(name.clone(), if on { value } else { 0.0 });
            }
        }
        Some(values)
    }
}

/// Which created objects a level reads attached effects from: FX's rule
/// for Halo 3 and ODST, effect scenery only; every attaching object for
/// Reach, Halo 4, Halo 2 and Halo CE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SceneryObjects {
    /// The effect scenery objects (`efsc`), whatever they attach.
    EffectScenery,
    /// Every created object whose definition attaches an effect (Halo CE:
    /// or a particle system) with no `primary scale`.
    Attached,
}

impl SceneryObjects {
    /// FX's rule for Halo 3 and ODST (effect scenery); every attaching
    /// object for Reach, Halo 4, Halo 2 and Halo CE (module doc).
    pub fn of_game(game: GameId) -> Self {
        match game {
            GameId::Halo3 | GameId::Halo3Odst => Self::EffectScenery,
            _ => Self::Attached,
        }
    }

    /// Whether objects of `kind` are read.
    pub fn takes(self, kind: ObjectType) -> bool {
        match self {
            Self::EffectScenery => kind == ObjectType::EffectScenery,
            Self::Attached => true,
        }
    }
}

/// `parts` on an object placed with `turn`: each that kept the world's axes
/// when its effect was made taken back through the turn by `place` (the
/// part's `placed_by`, [`PartFollow::placed_by`](crate::render::render_view::PartFollow::placed_by)), so `to_world` lands it
/// where the game makes it; the rest shared as they are.
pub fn placed_by<T>(parts: &[Arc<T>], turn: &PlacementTurn, place: impl Fn(&T, &PlacementTurn) -> Option<T>) -> Vec<Arc<T>> {
    parts.iter().map(|part| place(part, turn).map_or_else(|| Arc::clone(part), Arc::new)).collect()
}

/// The space an object's particle `systems` run in, and the systems in it,
/// for a placement `to_world`. Halo 3 drops a placement's scale from its
/// particles: a location's matrix carries the object's scale only in its
/// position (`node × marker`, Ares `render_models.cpp:237`), and MCC Sapien's
/// `c_particle_emitter::calc_matrix` (0x1407A0410) copies it unscaled into
/// the emitter, whose spawn turns offsets and velocities by its 3×3 alone
/// (Ares `particle_emitter.cpp:652`) and whose draw uploads only its
/// forward, left, up and position (0x1408313B5: `+4`, `+0x10`, `+0x1C`,
/// `+0x28`, never the scale at `+0`). So a scale-2 altar's trails travel and
/// size as a scale-1 one's, from twice as far off its origin. Reach's MCC
/// Sapien does the same (`calc_matrix` 0x1409661E0, upload 0x140B8B4CE);
/// ODST is taken as Halo 3's (its engine, not read). Halo 4's GPU draw
/// uploads the same four rows (0x140C66372), but another of its draws reads
/// the matrix whole (0x140C63391), so Halo 4, and Halo 2 and Halo CE, keep
/// the scaled space.
pub fn particle_space(game: GameId, to_world: [f32; 12], systems: Vec<Arc<ParticleSystem>>) -> ([f32; 12], Vec<Arc<ParticleSystem>>) {
    let scale = max_axis_scale(&to_world);
    if !matches!(game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach) || scale <= 0.0 || (scale - 1.0).abs() < 1e-6 {
        return (to_world, systems);
    }
    let mut space = to_world;
    for k in 0..3 {
        let axis = normalize([to_world[3 * k], to_world[3 * k + 1], to_world[3 * k + 2]]);
        space[3 * k..3 * k + 3].copy_from_slice(&axis);
    }
    let systems = systems
        .into_iter()
        .map(|system| {
            let mut placed = (*system).clone();
            placed.position = system.position.map(|v| v * scale);
            Arc::new(placed)
        })
        .collect();
    (space, systems)
}

/// A definition as the object view loads it: its gen3/Halo 2 systems,
/// its Halo CE effects (when it has any), and where its particles land.
#[derive(Default)]
pub struct LoadedScenery {
    pub systems: Vec<Arc<ParticleSystem>>,
    /// Its started attachments' light volumes (`event_generate_part`'s
    /// `ltvl` parts), the same attachments as `systems`.
    pub volumes: Vec<crate::effects::light_volumes::Gen3LightVolumeAt>,
    /// Its started attachments' beams (`beam` parts); a contrail on a still
    /// object draws nothing.
    pub beams: Vec<Arc<crate::effects::strips::Gen3StripAt>>,
    /// Halo 4: its started attachments' point-to-point tracers (`trac`
    /// parts, RH-FX); a trailing one on a still object draws nothing.
    pub tracers: Vec<crate::effects::tracers_halo4::H4TracerAt>,
    pub ce: Option<Arc<LoadedRenderModel>>,
    pub ground: f32,
    /// The gen3 games: what decides, per placement, which of its effect
    /// attachments start ([`SceneryFunctions`]).
    pub functions: Option<SceneryFunctions>,
    /// Halo 3, ODST: its started attachments' water ripple parts (`rwrd`,
    /// H3-RIPPLE), the same attachments as `systems`.
    pub ripples: Vec<crate::effects::ripples::Gen3RippleAt>,
    /// Halo 3, ODST: its started attachments' area screen effects (`sefc`
    /// parts, H3-SCREENFX), the same attachments as `systems`.
    pub screens: Vec<crate::effects::screen_effect::Gen3ScreenEffectAt>,
    /// Halo 3, ODST: its started attachments' parts that fire projectiles
    /// (`event_generate_part`'s object case, PROJ), the same attachments as
    /// `systems`.
    pub projectiles: Vec<Arc<crate::effects::effects::projectiles::ProjectilePartAt>>,
}

/// What a projectile's own attachments draw as it flies (PROJ): their
/// effects' particle systems, light volumes and contrails, at its origin. A projectile has no
/// model (riverworld's `tower_pulse.projectile`), so it is not loaded as an
/// object preview: its attachments are read alone, and every location lands
/// on its origin (`part_markers`: no marker answers, the effect's own point).
/// Only the attachments `attachments_new` starts at rest: an unset primary
/// scale (one read from a function of the projectile is not traced).
#[derive(Default)]
pub struct ProjectileFeatures {
    pub systems: Vec<Arc<ParticleSystem>>,
    pub volumes: Vec<crate::effects::light_volumes::Gen3LightVolumeAt>,
    pub contrails: Vec<Arc<crate::effects::strips::Gen3StripAt>>,
    /// Its lens flare parts: the flare, its effect's events and the part's.
    pub flares: Vec<(String, Arc<crate::effects::effects::EffectTimes>, usize)>,
}

/// A read object of a level: its `Level::objects` index, placement,
/// definition path and loaded definition, and the function values its
/// effects read, for one whose functions start them.
pub struct PlacedScenery<'l> {
    pub index: usize,
    pub placement: &'l Placement,
    pub path: &'l str,
    pub loaded: Rc<LoadedScenery>,
    pub values: Option<EffectValues>,
}

impl PlacedScenery<'_> {
    /// Its parts that fire projectiles and whose effects run at `time`, on
    /// the object placed with `turn`. A scale that comes on or goes off as
    /// the level plays does not start or stop their fire.
    pub fn firing(&self, turn: &PlacementTurn, time: f32) -> Vec<Arc<crate::effects::effects::projectiles::ProjectilePartAt>> {
        let mut parts = placed_by(&self.loaded.projectiles, turn, crate::effects::effects::projectiles::ProjectilePartAt::placed_by);
        parts.retain(|part| self.values.as_ref().is_none_or(|values| values.onset(&part.scale_by, time).is_some()));
        parts
    }
}

/// A level's placed objects' effects decided (module doc): each object
/// definition loaded once through the host, the attachments that start
/// with it kept (by its functions' values placement by placement, or while
/// a scale is unset), and the projectiles its parts fire read once each. A
/// renderer builds its particle sets, light volumes and beams from what
/// [`Self::placed`] hands back.
pub struct EffectScenery<'a> {
    source: &'a TagSource,
    game: GameId,
    /// Which created objects are read ([`SceneryObjects::of_game`]).
    pub objects: SceneryObjects,
    names: Option<Rc<blam_tags::text::TagNameIndex>>,
    loaded: HashMap<(String, String), Option<Rc<LoadedScenery>>>,
    /// The projectiles effect parts fire, read once each (PROJ).
    projectiles: HashMap<String, Rc<ProjectileFeatures>>,
    /// The level's objects whose functions move, which their effects
    /// follow. Without them only periodic functions move.
    pub live: LiveObjects,
    /// Read objects whatever they start at rest (a test's).
    pub every_object: bool,
    /// The kit's root folder as the kit names it, where Halo CE's Game
    /// Shaders find the kit's shader source.
    pub kit_root: Option<std::path::PathBuf>,
    /// What did not load, and why.
    pub notes: Vec<String>,
}

impl<'a> EffectScenery<'a> {
    /// Decisions over `source` (a loose kit) of `game`, its objects
    /// [`SceneryObjects::of_game`].
    pub fn new(source: &'a TagSource, game: GameId) -> Self {
        Self {
            source,
            game,
            objects: SceneryObjects::of_game(game),
            names: None,
            loaded: HashMap::new(),
            projectiles: HashMap::new(),
            live: LiveObjects::default(),
            every_object: false,
            kit_root: None,
            notes: Vec::new(),
        }
    }

    /// The source read.
    pub fn source(&self) -> &'a TagSource {
        self.source
    }

    /// The game read as.
    pub fn game(&self) -> GameId {
        self.game
    }

    /// `path` of `group` as the object view loads it, once.
    pub fn definition<H: ObjectHost + ?Sized>(&mut self, host: &H, path: &str, group: &str) -> Option<Rc<LoadedScenery>> {
        let key = (path.to_ascii_lowercase(), group.to_owned());
        if let Some(known) = self.loaded.get(&key) {
            return known.clone();
        }
        let loaded = match self.load(host, path, group) {
            Ok(loaded) => Some(Rc::new(loaded)),
            Err(why) => {
                self.notes.push(format!("{group} {path}: {why}"));
                None
            }
        };
        self.loaded.insert(key, loaded.clone());
        loaded
    }

    fn load<H: ObjectHost + ?Sized>(&mut self, host: &H, path: &str, group: &str) -> Result<LoadedScenery, String> {
        let group_tag = object_group_tag(self.game, group).ok_or_else(|| format!("`{group}` is not an object group"))?;
        let root = self.source.loose_root().ok_or("only a loose kit's objects are read")?;
        let tag = host.read_tag(self.source, path, group, group_tag).map_err(|error| error.to_string())?;
        // Effect scenery is read whatever it attaches (FX's rule); another
        // object only when it starts something at rest: the gen3 games by
        // its functions' values ([`SceneryFunctions`]), placement by
        // placement; other games while a scale is unset.
        let rest_game = self.game.family().filter(|family| !family.is_dx9());
        // Halo 2 the same way (H2-FX-AUDIT): `sub_7D2530` (MCC
        // halo2_mcc_tool) runs an attached effect while
        // `object_get_function_value` (0xA75D90) answers its A scale active,
        // through the type's exports (`sub_A68160`: device `power` 1 at
        // rest, `body_vitality` 1 with a body; `h2::function_exports`) and
        // the object's functions.
        let halo2 = self.game == GameId::Halo2;
        let functions = if self.objects == SceneryObjects::Attached && (rest_game.is_some() || halo2) {
            let model = crate::tag_files::tag_fields::object_reference(&tag, "model")
                .filter(|path| !path.is_empty())
                .and_then(|path| host.read_tag(self.source, &path, "model", *b"hlmt").ok());
            let functions = match rest_game {
                Some(rest_game) => SceneryFunctions::read(rest_game, &tag, model.as_ref()),
                None => SceneryFunctions::read_halo2(&tag, model.as_ref()),
            };
            if !functions.may_start() {
                return Ok(LoadedScenery::default());
            }
            Some(functions)
        } else {
            if self.objects == SceneryObjects::Attached && !self.every_object && !starts_effects_at_rest(&tag, self.game) {
                return Ok(LoadedScenery::default());
            }
            None
        };
        if self.names.is_none() {
            let definitions = self.source.definitions_root().ok_or("the source names no definitions")?;
            let names = blam_tags::tag_file_backends::single_tag_file_backend::game_group_names(definitions, self.game).map_err(|error| error.to_string())?;
            self.names = Some(Rc::new(names));
        }
        let names = self.names.clone().ok_or("no tag names")?;
        let key = format!("{path}.{group}");
        let entry = blam_tags::tag_file_backends::TagEntry {
            display_path: key.clone(),
            group_tag: u32::from_be_bytes(group_tag),
            group_name: Some(blam_tags::tag_file_backends::intern_group_name(group)),
            location: blam_tags::tag_file_backends::TagEntryLocation::LooseFile(root.join(key.replace('\\', "/"))),
            key,
        };
        let settings = crate::tag_files::object_load::ObjectLoadSettings { game_shaders: true, kit_root: self.kit_root.clone(), ..Default::default() };
        let loaded = host.load_object(&tag, &entry, &names, self.source, &settings)?;
        let data = loaded.object();
        let features = &data.model.ce;
        let ce = (!features.effects.is_empty() || !features.particle_systems.is_empty() || !features.contrails.is_empty()).then(|| Arc::clone(&data.model));
        let mut systems = data.model.particles.clone();
        let mut volumes = data.model.gen3.light_volumes.clone();
        let mut beams: Vec<_> = data.model.gen3.strips.iter().filter(|strip| strip.is_beam()).cloned().collect();
        let mut tracers: Vec<_> = data.model.h4.tracers.iter().filter(|tracer| !tracer.trails()).cloned().collect();
        if let Some(functions) = &functions {
            tracers.retain(|tracer| functions.scales.iter().any(|scale| scale == tracer.scale_name()));
            // A volume or beam of an attachment that starts, as a system's.
            volumes.retain(|volume| functions.scales.iter().any(|scale| scale == volume.scale_name()));
            beams.retain(|beam| functions.scales.iter().any(|scale| scale == beam.scale_name()));
            // Only the attachments start with the object (`attachments_new`,
            // Ares `objects.cpp:10430`): the object's and model's event effects
            // (a turret's `transition effect`, damage effects) wait on their
            // events, which a level at rest never sends. A child goes with
            // the system before it that starts it.
            let mut kept = true;
            systems.retain(|system| {
                if !system.is_child() {
                    kept = functions.scales.iter().any(|scale| scale == system.scale_name());
                }
                kept
            });
        }
        // H3-RIPPLE: a ripple part of an attachment that starts, as a system's.
        let mut ripples = data.model.gen3.ripples.clone();
        if let Some(functions) = &functions {
            ripples.retain(|ripple| functions.scales.iter().any(|scale| scale == ripple.scale_name()));
        }
        // H3-SCREENFX: a screen effect of an attachment that starts, as a system's.
        let mut screens = data.model.gen3.screen_effects.clone();
        if let Some(functions) = &functions {
            screens.retain(|screen| functions.scales.iter().any(|scale| scale == screen.scale_name()));
        }
        // PROJ: the parts that fire projectiles, at the object's own markers.
        let mut projectiles = Vec::new();
        if matches!(self.game, GameId::Halo3 | GameId::Halo3Odst) {
            let reader = host.loader(self.source, true);
            // On the object's own markers with their nodes' binds, as its
            // other parts (`read_h3_object_features`).
            let nodes = &data.model.nodes;
            let own = |marker: &crate::models::render_model_markers::RenderModelPreviewMarker| {
                crate::objects::object_markers::own_marker_frame_on(marker, nodes)
            };
            projectiles = crate::effects::effects::projectiles::read_projectile_parts(&reader, &tag, 0, &data.model.markers, own);
            if let Some(functions) = &functions {
                projectiles.retain(|part| functions.scales.contains(&part.scale_by));
            }
        }
        let projectiles = projectiles.into_iter().map(Arc::new).collect();
        Ok(LoadedScenery { systems, volumes, beams, tracers, ce, ground: particle_ground(&data.model), functions, ripples, screens, projectiles })
    }

    /// A projectile's [`ProjectileFeatures`], read once.
    pub fn projectile<H: ObjectHost + ?Sized>(&mut self, host: &H, path: &str) -> Rc<ProjectileFeatures> {
        let key = path.to_ascii_lowercase();
        if let Some(known) = self.projectiles.get(&key) {
            return Rc::clone(known);
        }
        let read = match host.read_tag(self.source, path, "projectile", *b"proj") {
            Ok(tag) => {
                let reader = host.loader(self.source, true);
                let own = crate::objects::object_markers::own_marker_frame;
                let unscaled = |name: &str| name.is_empty();
                let mut volumes = crate::effects::light_volumes::read_h3_light_volumes(&reader, &tag, 0, &[], own);
                volumes.retain(|volume| unscaled(volume.scale_name()));
                let strips = crate::effects::strips::read_h3_strips(&reader, &tag, 0, &[], own);
                let contrails = strips.into_iter().filter(|strip| !strip.is_beam() && unscaled(strip.scale_name())).map(Arc::new).collect();
                // A child system goes with the system before it that starts it.
                let mut kept = true;
                let mut systems = crate::effects::particles::read_particles(&reader, &tag, 0, &[], own);
                systems.retain(|system| {
                    if !system.is_child() {
                        kept = unscaled(system.scale_name());
                    }
                    kept
                });
                let systems = systems.into_iter().map(Arc::new).collect();
                let mut flares = Vec::new();
                let flare_group = u32::from_be_bytes(*b"lens");
                crate::effects::effects::for_each_attached_part(&reader, &tag, |part| {
                    if part.group == flare_group && unscaled(&part.effect.scale_by) {
                        flares.push((part.path.clone(), Arc::clone(&part.times), part.event));
                    }
                });
                ProjectileFeatures { systems, volumes, contrails, flares }
            }
            Err(error) => {
                self.notes.push(format!("projectile {path}: {error}"));
                ProjectileFeatures::default()
            }
        };
        let read = Rc::new(read);
        self.projectiles.insert(key, Rc::clone(&read));
        read
    }

    /// Every created object of `level` this loader reads, with its
    /// placement, definition path and loaded definition.
    /// With `only`, just the created objects it names (`Level::objects` indices).
    pub fn placed<'l, H: ObjectHost + ?Sized>(&mut self, host: &H, level: &'l Level, time: f32, only: Option<&[u32]>) -> Vec<PlacedScenery<'l>> {
        let mut out = Vec::new();
        for (index, object) in level.objects.iter().enumerate() {
            if only.is_some_and(|only| !only.contains(&(index as u32))) {
                continue;
            }
            let Some(placement) = level.scenario.placements.get(object.placement as usize) else { continue };
            if !self.objects.takes(placement.kind) || !runs_at_rest(self.game, placement) {
                continue;
            }
            let Some(definition) = placement.definition.as_ref().filter(|d| !d.path.is_empty()) else { continue };
            let Some(loaded) = self.definition(host, &definition.path, crate::tag_files::reference_group_name(definition)) else { continue };
            let values = match &loaded.functions {
                Some(functions) => match self.effect_values(functions, level, index, placement, time) {
                    Some(values) => Some(values),
                    None => continue,
                },
                None => None,
            };
            out.push(PlacedScenery { index, placement, path: definition.path.as_str(), loaded, values });
        }
        out
    }

    /// What a placement's effects read; none where none of them starts, at
    /// `time` or as the level plays.
    fn effect_values(&self, functions: &SceneryFunctions, level: &Level, index: usize, placement: &Placement, time: f32) -> Option<EffectValues> {
        match self.live.of_created(index).cloned().or_else(|| functions.live(level, index, placement)) {
            Some(object) => EffectValues::following(object, &functions.scales),
            None => functions.values_if_started(level, index, placement, time).map(|values| EffectValues::Still(Arc::new(values))),
        }
    }

    /// Halo 4: the point-to-point tracers of every read object of `level`
    /// that starts any (RH-FX, the level's strips), at
    /// `time`, each with its `Level::objects` index, its placement and the
    /// object's own function values.
    #[allow(clippy::type_complexity, reason = "a one-off type, spelled where it is used")]
    pub fn effect_tracers<H: ObjectHost + ?Sized>(&mut self, host: &H, level: &Level, time: f32) -> Vec<(usize, crate::effects::tracers_halo4::H4TracerAt, [f32; 12], Option<EffectValues>)> {
        let game = self.game;
        let mut out = Vec::new();
        for PlacedScenery { index, placement, loaded, values, .. } in self.placed(host, level, time, None) {
            let to_world = placement_transform_of(game, placement);
            let turn = PlacementTurn::of(&to_world);
            for tracer in &loaded.tracers {
                let placed = tracer.placed_by(&turn).unwrap_or_else(|| tracer.clone());
                out.push((index, placed, to_world, values.clone().filter(|_| tracer.object == 0)));
            }
        }
        out
    }

    /// The water ripple parts (`rwrd`) of every read object of `level` that
    /// starts any (Halo 3, ODST: the level's ripples), at `time`,
    /// each with its `Level::objects` index, its origin in the world and the
    /// object's function values.
    pub fn ripple_parts<H: ObjectHost + ?Sized>(&mut self, host: &H, level: &Level, time: f32) -> Vec<crate::effects::ripples::PlacedRipple> {
        let game = self.game;
        let mut out = Vec::new();
        for PlacedScenery { index, placement, loaded, values, .. } in self.placed(host, level, time, None) {
            let to_world = placement_transform_of(game, placement);
            let turn = PlacementTurn::of(&to_world);
            for ripple in &loaded.ripples {
                let ripple = ripple.placed_by(&turn).unwrap_or_else(|| ripple.clone());
                let origin = transform_point(&to_world, ripple.origin());
                out.push((index, ripple, origin, values.clone()));
            }
        }
        out
    }

    /// The area screen effects of every read object of `level` that starts
    /// any (Halo 3, ODST: H3-SCREENFX),
    /// at `time`, each placement's in the world with its function values
    /// (owner 0).
    pub fn screen_effects<H: ObjectHost + ?Sized>(&mut self, host: &H, level: &Level, time: f32) -> Vec<crate::effects::screen_effect::LevelScreenPlacement> {
        use crate::effects::screen_effect::LevelScreenPlacement;
        let game = self.game;
        let mut out = Vec::new();
        for PlacedScenery { index, placement, loaded, values, .. } in self.placed(host, level, time, None) {
            if loaded.screens.is_empty() {
                continue;
            }
            let placed = LevelScreenPlacement::new(&loaded.screens, &placement_transform_of(game, placement), values);
            out.push(LevelScreenPlacement { object: Some(index as u32), ..placed });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::object_functions::{blink_test_function, halo3_test_functions};

    /// An attachment whose scale may come on later is read like one that is
    /// on in a still: a periodic function's, or one of what loose equipment
    /// counts, by itself or through a function.
    #[test]
    fn effects_whose_scales_move_may_start() {
        let mut functions = halo3_test_functions(*b"eqip", 0, &[("one", "blink", 1.0), ("one", "steady", 0.5), ("death", "dying", 1.0)]);
        blink_test_function(&mut functions, 0);
        let functions = Arc::new(functions);
        for (scale, starts, moves) in [("", true, false), ("steady", true, false), ("blink", true, true), ("dying", true, true), ("death", true, true), ("missing", false, false)] {
            let scenery = SceneryFunctions { functions: Some(Arc::clone(&functions)), scales: vec![scale.to_owned()], ..Default::default() };
            assert_eq!((scenery.may_start(), scenery.may_move()), (starts, moves), "{scale:?}");
        }
        let bare = SceneryFunctions { scales: vec!["blink".to_owned()], ..Default::default() };
        assert_eq!((bare.may_start(), bare.may_move()), (false, false), "no functions to come on");
    }
}
