//! One `effect` tag, read once for everybody: its events, where their parts
//! stand, when a part runs, and the finished definition of what each part
//! makes. The tag comes finished by `effect_postprocess`, so its events and
//! parts have the numbers the game knows them by; sounds, reports and drawing
//! all count alike.
//!
//! Halo CE to Halo 2 Anniversary use one form. What a game lacks is empty or
//! false; what differs between them in how a run goes is
//! [`EffectRules`](crate::effects::effect_rules::EffectRules)'.

use crate::effects::cheap_particles_reach::{CheapEmitterDefinition, CheapLibrary};
use crate::effects::classic_effects::CeSpriteLook;
use crate::effects::effect_globals::EffectPriority;
use crate::effects::effects::projectiles::ProjectileDefinition;
use crate::effects::effects_halo1::read::CeParticlePart;
use crate::effects::leaves_halo3::LeavesDefinition;
use crate::effects::lens_flares::LensFlareDefinition;
use crate::effects::light_volumes::LightVolumeDefinition;
use crate::effects::liquid_halo2::LiquidDefinition;
use crate::effects::particle_systems_halo1::CeParticleSystemDefinition;
use crate::effects::particles::system::ParticleSystemDefinition;
use crate::effects::ripples::RippleDefinition;
use crate::effects::screen_effect::ScreenEffectDefinition;
use crate::effects::strips::load::H2BeamDefinition;
use crate::effects::tracers_halo4::TracerDefinition;
use crate::effects::trail_world::TrailDefinition;
use crate::game::world_clock::DeviceMotionEdge;
use crate::objects::antennas::AntennaDefinition;
use crate::objects::light_definitions::{CheapLightDefinition, LightDefinition};
use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_functions::shield::ShieldEvent;
use crate::objects::object_markers::{Follow, MarkerFallback, MarkerRule, MarkerUse};
use crate::physics::point_physics::Medium;
use crate::render::render_active_camo_reach::CamoEffectDefinition;
use crate::render::render_shield_reach::ShieldImpactDefinition;
use crate::tag_files::Tags;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use blam_tags::game::GameId;
use blam_tags::{TagFieldData, TagFieldType, TagLoadError, TagReferenceAt, TagStruct, option_display_name};
use blam_tags_definitions::runtime::TagReference;
use std::collections::BTreeSet;
use std::sync::{Arc, OnceLock};

/// One `effect` tag. It holds the definitions of what its parts make, and
/// other effects by name alone, so that effects may name each other in a
/// circle; [`StartedEffects`](crate::effects::effects::started::StartedEffects)
/// opens those.
#[derive(Debug)]
pub struct EffectDefinition {
    pub tag: TagReference,
    pub game: GameId,
    pub flags: EffectFlags,
    /// How long a stopped effect is kept, in seconds.
    pub death_delay: [f32; 2],
    /// Event the loop goes back to.
    pub loop_start: Option<u16>,
    /// `always play distance`.
    pub always_visible_distance: f32,
    /// Halo 4's and Halo 2 Anniversary's `global size scale`, 1 elsewhere.
    pub size_scale: f32,
    pub locations: Vec<EffectLocation>,
    pub events: Vec<EffectEvent>,
}

/// An effect's `flags`, by name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EffectFlags {
    /// `deleted when attachment deactivates`: what it made goes with it.
    pub deleted_when_inactive: bool,
    /// The tag itself asks for a loop: Halo CE's `loop start event` and `loop
    /// stop event`, Halo 4's `force looping`. An attached effect loops without.
    pub loops: bool,
    /// `run events in parallel`.
    pub parallel_events: bool,
    /// Not `do not re-use parts when looping`.
    pub reuse_parts: bool,
    /// `use parent position but world orientation`.
    pub world_orientation: bool,
    /// Sample light at the effect even when its parent has a cached probe.
    pub force_own_lightprobe: bool,
    /// `lightprobe only sample airprobes` (Halo 4, Halo 2 Anniversary): when
    /// it samples its own light, from the placed air probes alone
    /// ([`crate::effects::effect_lightprobe`]).
    pub airprobes_only: bool,
    /// `can penetrate walls (expensive)`, and Halo 4's and Halo 2
    /// Anniversary's `play effect even outside bsps (expensive)`: the stored
    /// PVS never hides it. `effect_update` keeps such an effect visible before
    /// it tests its location (Halo 3 Sapien 0x1404FB33B, ODST 0x140562F7B,
    /// Reach 0x1405C4B27, Halo 4 0x140653B01, Halo 2 Anniversary 0x1406519E1).
    pub through_walls: bool,
    /// Halo 4's and Halo 2 Anniversary's `play effect even outside bsps
    /// (expensive)` alone: its particle systems draw outside every BSP, which
    /// those of an effect that only penetrates walls never do
    /// (`c_particle_system::submit`: Halo 4 Sapien 0x1409BAD25, Halo 2
    /// Anniversary 0x1409B9305; the system's bit 12 comes from the effect's at
    /// 0x140656770).
    pub outside_bsps: bool,
    /// Halo 4's and Halo 2 Anniversary's `play even on hidden objects`:
    /// `effect_update_object` goes on with an effect whose object is not
    /// active (Halo 4 Sapien 0x140652E00), so leaving the active clusters does
    /// not stop it.
    pub on_hidden_objects: bool,
    /// Halo 4's and Halo 2 Anniversary's `draw lens flares when stopped`, now
    /// labeled for its parts: the lens flares of an event stay when it is
    /// through, and those of the effect until the game deletes it (Halo 4
    /// Sapien 0x140651740 and 0x14064C880, Halo 2 Anniversary 0x14064F620 and
    /// 0x14064A760).
    pub flares_when_stopped: bool,
    /// No `effect` tag of the seven games can say so; false.
    pub synchronized: bool,
    /// Its delays, durations, skips and offsets come from the game's global
    /// random numbers and not from its own seed.
    pub must_be_deterministic: bool,
    /// No `effect` tag of the seven games can say so; false.
    pub dark_casings: bool,
}

/// One of the places an effect names.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectLocation {
    pub marker: String,
    pub rule: MarkerRule,
    pub follow: Follow,
}

#[derive(Debug)]
pub struct EffectEvent {
    /// Seconds, both bounds.
    pub delay: [f32; 2],
    pub duration: [f32; 2],
    pub skip_fraction: f32,
    /// The event's `parts`, then its `particle systems`, then the looping
    /// sounds bound to it ([`EffectPart::loop_slot`]).
    pub parts: Vec<EffectPart>,
    /// Halo CE's `particles`.
    pub ce_particles: Vec<CeParticlePart>,
}

/// What an event makes, at each marker of its location.
#[derive(Debug)]
pub struct EffectPart {
    /// Index in the tag's `parts` or `particle systems` (each counts for
    /// itself), as sounds and `StepEvent`s name it. A looping sound of the
    /// effect itself has [`LOOP_SLOT`] added to its own number.
    pub index: u16,
    /// Index in `locations`; one past them has no place and makes nothing.
    pub location: u16,
    pub kind: EffectPartKind,
    pub place: PartPlacement,
    pub conditions: PartConditions,
    pub scales_a: PartScales,
    pub scales_b: PartScales,
    /// `never attached to object` or `offset origin away from geometry
    /// (lights)`: it stays where it was made. Halo 2 too leaves an offset part
    /// unattached after the ray that moves it (H2 Sapien 0x6FDB10: bit 2 at
    /// 0x6FDC38, bit 1 at 0x6FDD1E casts at 0x6FDDA3 and sets unattached at
    /// 0x6FDDAB whatever the ray hit).
    pub detached: bool,
    /// `create even when event loops back to self` (Reach, Halo 4 and Halo 2
    /// Anniversary): a light, too, is made again on a pass that follows its own
    /// event.
    pub every_pass: bool,
    /// `make every tick`: generate while the event is active.
    pub make_every_tick: bool,
    /// The part bypasses the decal creation distance and probability check.
    pub draw_regardless_of_distance: bool,
    /// A looping sound that stops with its event and follows its scale.
    pub bind_scale_to_event: bool,
    /// Whether the effect's A scale and its B scale work on the part itself
    /// (`type-specific scale`).
    pub type_specific: [bool; 2],
    pub count: [f32; 2],
    pub velocity: [f32; 2],
    pub angular_velocity: [f32; 2],
    pub cone_angle: f32,
    /// `radius modifier bounds`.
    pub radius: [f32; 2],
    pub priority: EffectPriority,
}

/// Set in [`EffectPart::index`] of a looping sound that the effect holds and
/// no event's `parts` names: Halo 2's to ODST's `looping sound`, an element of
/// `looping sounds` from Reach on.
pub const LOOP_SLOT: u16 = 0x8000;
const H2_BEAM_SLOT: u16 = 0x4000;

impl EffectPart {
    /// The number of the looping sound this stands for, if it stands for one.
    /// One that no event binds is in event 0, plays as long as its effect
    /// runs, and has [`Self::bind_scale_to_event`] off.
    pub fn loop_slot(&self) -> Option<u16> {
        (self.index & LOOP_SLOT != 0).then_some(self.index & !LOOP_SLOT)
    }
}

#[derive(Debug, Clone)]
pub enum EffectPartKind {
    Particles(Arc<ParticleSystemDefinition>),
    Trail(Arc<TrailDefinition>),
    Volume(Arc<LightVolumeDefinition>),
    Tracer(Arc<TracerDefinition>),
    Light(Arc<LightDefinition>),
    CheapLight(Arc<CheapLightDefinition>),
    Flare(Arc<LensFlareDefinition>),
    CheapEmitter(Arc<CheapEmitterDefinition>),
    Ripple(Arc<RippleDefinition>),
    ScreenEffect(Arc<ScreenEffectDefinition>),
    Liquid(Arc<LiquidDefinition>),
    CeSystem(Arc<CeParticleSystemDefinition>),
    Shield(Arc<ShieldImpactDefinition>),
    Camo(Arc<CamoEffectDefinition>),
    Decal(TagReference),
    /// A projectile, and in Halo CE any thing that flies off: garbage and
    /// equipment too (0x4D6FD2).
    Projectile(Arc<ProjectileDefinition>),
    Effect(TagReference),
    Sound(TagReference),
    Object(TagReference),
    /// Drawn by nothing (a damage effect, a breakable surface), or a tag that
    /// did not load; kept so that indices and notes agree.
    Other(TagReference),
}

/// `create in` of a part, `environment` of a particle system.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CreateIn {
    #[default]
    Any,
    AirOnly,
    WaterOnly,
    /// Nowhere: no game has a level in space.
    SpaceOnly,
    /// In the rain.
    WetOnly,
    DryOnly,
}

/// `violence mode` of a part, `disposition` of a particle system.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ViolenceMode {
    #[default]
    Either,
    ViolentOnly,
    NonviolentOnly,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CameraMode {
    #[default]
    Independent,
    FirstPersonOnly,
    ThirdPersonOnly,
    /// Halo CE calls it `in first person if possible`.
    BothFirstAndThird,
}

/// What a part asks of the moment it is made in.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PartConditions {
    pub create_in: CreateIn,
    pub violence: ViolenceMode,
    pub camera: CameraMode,
    /// `disabled for debugging`, of the part or its event.
    pub never: bool,
}

/// Where and how an event runs.
#[derive(Debug, Clone, Copy)]
pub struct PartRun {
    pub medium: Medium,
    pub first_person: bool,
    pub wet: bool,
}

impl PartRun {
    /// In the air, in the dry, seen from outside.
    pub const OUTSIDE: Self = Self { medium: Medium::Air, first_person: false, wet: false };
}

impl PartConditions {
    /// Whether the part is made. The game is a violent one: a part for the
    /// nonviolent mode never is.
    pub fn runs(&self, run: &PartRun) -> bool {
        let place = match self.create_in {
            CreateIn::Any => true,
            CreateIn::AirOnly => run.medium == Medium::Air,
            CreateIn::WaterOnly => run.medium == Medium::Water,
            CreateIn::SpaceOnly => false,
            CreateIn::WetOnly => run.wet,
            CreateIn::DryOnly => !run.wet,
        };
        let camera = match self.camera {
            CameraMode::Independent | CameraMode::BothFirstAndThird => true,
            CameraMode::FirstPersonOnly => run.first_person,
            CameraMode::ThirdPersonOnly => !run.first_person,
        };
        !self.never && place && camera && self.violence != ViolenceMode::NonviolentOnly
    }

    /// Of `holder`, whose fields are called `environment`, `violence` and
    /// `camera`.
    pub(crate) fn read(holder: TagStruct<'_>, environment: &str, violence: &str, camera: &str, never: bool) -> Self {
        let option = |path: &str| holder.field_path(path).and_then(|field| field.enum_option()).map(option_display_name).unwrap_or_default();
        Self {
            create_in: match &*option(environment) {
                "air only" => CreateIn::AirOnly,
                "water only" => CreateIn::WaterOnly,
                "space only" => CreateIn::SpaceOnly,
                "wet only" => CreateIn::WetOnly,
                "dry only" => CreateIn::DryOnly,
                _ => CreateIn::Any,
            },
            violence: match &*option(violence) {
                "violent mode only" => ViolenceMode::ViolentOnly,
                "nonviolent mode only" => ViolenceMode::NonviolentOnly,
                _ => ViolenceMode::Either,
            },
            camera: match &*option(camera) {
                "only in first person" => CameraMode::FirstPersonOnly,
                "only in third person" => CameraMode::ThirdPersonOnly,
                "both first and third" | "in first person if possible" => CameraMode::BothFirstAndThird,
                _ => CameraMode::Independent,
            },
            never,
        }
    }
}

/// Where a part stands at its location (`effect_get_part_to_node`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PartPlacement {
    pub offset: [f32; 3],
    /// Radians, both.
    pub yaw: f32,
    pub pitch: f32,
    pub face: PartFacing,
}

/// `face down regardless of location (decals)`, and from Reach on `face up
/// regardless of location (replace_up)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PartFacing {
    #[default]
    Location,
    Down,
    Up,
}

/// `A scales values` and `B scales values`: the values of a part that a scale
/// works on. The first six bits are the same in every game.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PartScales(pub u32);

impl PartScales {
    pub const VELOCITY: u32 = 1 << 0;
    pub const VELOCITY_DELTA: u32 = 1 << 1;
    pub const VELOCITY_CONE: u32 = 1 << 2;
    pub const ANGULAR_VELOCITY: u32 = 1 << 3;
    pub const ANGULAR_VELOCITY_DELTA: u32 = 1 << 4;
    /// Of a part. In Halo CE's `particles` the bits 5 to 11 are count, count
    /// delta, distribution radius, its delta, particle radius, its delta, tint.
    pub const TYPE_SPECIFIC: u32 = 1 << 5;

    pub fn has(self, bit: u32) -> bool {
        self.0 & bit != 0
    }

    pub(crate) fn read(holder: TagStruct<'_>, field: &str) -> Self {
        const OPTIONS: [(&str, u32); 13] = [
            ("velocity", PartScales::VELOCITY),
            ("velocity delta", PartScales::VELOCITY_DELTA),
            ("velocity cone angle", PartScales::VELOCITY_CONE),
            ("angular velocity", PartScales::ANGULAR_VELOCITY),
            ("angular velocity delta", PartScales::ANGULAR_VELOCITY_DELTA),
            ("type-specific scale", PartScales::TYPE_SPECIFIC),
            ("count", 1 << 5),
            ("count delta", 1 << 6),
            ("distribution radius", 1 << 7),
            ("distribution radius delta", 1 << 8),
            ("particle radius", 1 << 9),
            ("particle radius delta", 1 << 10),
            ("tint", 1 << 11),
        ];
        Self(OPTIONS.iter().filter(|(option, _)| is_set(holder, field, option)).fold(0, |bits, (_, bit)| bits | bit))
    }
}

/// Whether `field` has `option` set. Unlike `TagStruct::has_flag` it takes an
/// option the game lacks for one that is off, without a word: the games'
/// effects have different ones.
pub(super) fn is_set(holder: TagStruct<'_>, field: &str, option: &str) -> bool {
    holder.field(field).and_then(|field| field.flag(option)).is_some_and(|flag| flag.is_set())
}

pub(super) const DISABLED: &str = "disabled for debugging";
pub(super) const OFFSET_ORIGIN: &str = "offset origin away from geometry (lights)";
const EFFECT: [u8; 4] = *b"effe";

pub(super) fn named(at: TagReferenceAt<'_>) -> TagReference {
    TagReference { group: Some(at.group), path: at.name.to_owned() }
}

pub(super) const DURATION: &str = "real bounds:duration bounds";

/// Use a typed path to skip the same-named `mela` field in Reach and later.
pub(super) fn effect_bounds(holder: TagStruct<'_>, field: &str) -> [f32; 2] {
    match holder.field_path(field).and_then(|field| field.value()) {
        Some(TagFieldData::RealBounds(bounds)) => [bounds.lower, bounds.upper],
        _ => [0.0; 2],
    }
}

impl RuntimeTag for EffectDefinition {
    type Params = ();
    const LAYER: u8 = layer::EFFECT;

    fn build(cx: &BuildContext<'_>, _: &Self::Params) -> Result<Self, TagLoadError> {
        let game = cx.game().ok_or_else(|| TagLoadError::NotUsable {
            file: format!("{}.effect", cx.key().name),
            why: "the kit's game is not known".into(),
        })?;
        let tag = cx.own()?;
        let root = tag.root();
        let flag = |option: &str| is_set(root, "flags", option);
        let index = |field: &str| root.index(field).and_then(|index| u16::try_from(index).ok());
        let flags = EffectFlags {
            deleted_when_inactive: flag("deleted when attachment deactivates"),
            loops: flag("force looping") || (index("loop start event").is_some() && index("loop stop event").is_some()),
            parallel_events: flag("run events in parallel"),
            reuse_parts: !flag("do not re-use parts when looping"),
            world_orientation: flag("use parent position but world orientation"),
            force_own_lightprobe: flag("force use own lightprobe"),
            airprobes_only: flag("lightprobe only sample airprobes"),
            through_walls: flag("can penetrate walls (expensive)") || flag("play effect even outside bsps (expensive)"),
            outside_bsps: flag("play effect even outside bsps (expensive)"),
            on_hidden_objects: flag("play even on hidden objects"),
            flares_when_stopped: flag("draw .parts when stopped"),
            synchronized: false,
            must_be_deterministic: must_be_deterministic(cx, game)?,
            dark_casings: false,
        };
        let locations = root.elements("locations").iter().map(|location| EffectLocation::read(*location, game, flags)).collect();
        // `effect_postprocess` (X 0x831F5C58): a scale of nothing is none.
        let size_scale = match root.real_or("global size scale", 1.0) {
            size if size < 1e-4 => 1.0,
            size => size,
        };
        let mut events: Vec<EffectEvent> =
            root.elements("events").iter().map(|event| EffectEvent::read(*event, size_scale, game, cx)).collect();
        place_looping_sounds(root, &mut events);
        Ok(Self {
            tag: TagReference { group: Some(cx.key().group), path: cx.key().name.as_str().to_owned() },
            game,
            flags,
            death_delay: [root.real("death_delay"); 2],
            loop_start: index("loop start event"),
            always_visible_distance: root.real("always play distance"),
            size_scale,
            locations,
            events,
        })
    }

    fn heap_bytes(&self) -> usize {
        let event = |event: &EffectEvent| {
            event.parts.capacity() * size_of::<EffectPart>() + event.ce_particles.capacity() * size_of::<CeParticlePart>()
        };
        self.locations.iter().map(|location| size_of::<EffectLocation>() + location.marker.capacity()).sum::<usize>()
            + self.events.iter().map(|made| size_of::<EffectEvent>() + event(made)).sum::<usize>()
    }
}

/// The groups that make an effect draw from the game's global random numbers
/// (`EffectRules::deterministic_groups`): any event with an acceleration, or
/// any part of theirs that the load keeps. Every event counts, one `disabled
/// for debugging` too, for both loads that decide it mark the effect before
/// they delete the event (Halo 3's tool 0x140A82D60, Reach's 0x140DD6520);
/// so it is read from the tag as it is stored. Halo CE and Halo 2 have it as a
/// flag, which their load sets (0x5A4230, 0x6C5C40).
fn must_be_deterministic(cx: &BuildContext<'_>, game: GameId) -> Result<bool, TagLoadError> {
    match game {
        GameId::HaloCe => return Ok(is_set(cx.own()?.root(), "flags", "must_be_deterministic")),
        GameId::Halo2 => {
            // 0x6C56E0 clears the authored bit and 0x6C5950 sets it from
            // the surviving parts. Read damage here so its edits are inputs
            // to the cached definition.
            let tag = cx.own()?;
            return Ok(tag.root().elements("events").iter().any(|event| {
                !event.elements("accelerations").is_empty() || event.elements("parts").iter().any(|part| {
                    let Some(reference) = part.reference("type") else { return false };
                    cx.group_is_a(reference.group, b"obje") || reference.group == u32::from_be_bytes(*b"char")
                        || (reference.group == u32::from_be_bytes(*b"jpt!")
                            && cx.raw(reference).is_ok_and(|damage| damage.root().int("flags") & 4 != 0))
                })
            }));
        }
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {}
    }
    let rules = cx.rules().effects;
    if rules.deterministic_groups.is_empty() {
        return Ok(false);
    }
    let stored = cx.own_raw()?;
    let root = stored.root();
    let locations = root.elements("locations").len();
    let marks = |part: &TagStruct<'_>| {
        !is_set(*part, "flags", DISABLED)
            && (rules.relocates_unplaced_parts || part.index("location").is_some_and(|at| at < locations))
            && part.reference("type").is_some_and(|tag| rules.deterministic_groups.iter().any(|group| cx.group_is_a(tag.group, group)))
    };
    Ok(root.elements("events").iter().any(|event| !event.elements("accelerations").is_empty() || event.elements("parts").iter().any(marks)))
}

impl EffectLocation {
    fn read(location: TagStruct<'_>, game: GameId, flags: EffectFlags) -> Self {
        let marker = location.string_id("marker name").to_owned();
        let rule = *MarkerRule::of(game, MarkerUse::EffectLocation);
        // Later games' `root` is the object's own place where the model has no
        // such marker (`effect_build_locations`, halo3.dll 0x1803005F0).
        let rooted = game != GameId::HaloCe && marker.eq_ignore_ascii_case("root");
        Self {
            rule: if rooted { MarkerRule { missing: MarkerFallback::Origin, ..rule } } else { rule },
            follow: if is_set(location, "flags", "use world orientation") {
                Follow::WorldPosition
            } else if flags.world_orientation || is_set(location, "flags", "use parent position but world orientation") {
                Follow::NodePosition
            } else {
                Follow::Node
            },
            marker,
        }
    }
}

impl EffectEvent {
    fn read(event: TagStruct<'_>, size_scale: f32, game: GameId, cx: &BuildContext<'_>) -> Self {
        let never = is_set(event, "flags", DISABLED);
        let mut parts = Vec::new();
        for (index, part) in (0u16..).zip(event.elements("parts")) {
            parts.extend(EffectPart::read(part, index, never, game, cx));
        }
        for (index, system) in (0u16..).zip(event.elements("particle systems")) {
            parts.push(EffectPart::system(system, event, index, never, size_scale, cx));
        }
        if game == GameId::Halo2 {
            for (index, row) in (H2_BEAM_SLOT..LOOP_SLOT).zip(event.elements("beams")) {
                let Some(beam) = H2BeamDefinition::read(cx, row) else { continue };
                let kind = EffectPartKind::Trail(Arc::new(TrailDefinition::Halo2Beam(beam)));
                parts.push(EffectPart::plain(index, location_of(row), kind));
            }
        }
        let ce_particles = if game == GameId::HaloCe {
            (0u16..).zip(event.elements("particles")).filter_map(|(index, entry)| CeParticlePart::read(entry, index, cx)).collect()
        } else {
            Vec::new()
        };
        Self {
            delay: effect_bounds(event, "real bounds:delay bounds"),
            duration: effect_bounds(event, DURATION),
            skip_fraction: event.real("skip fraction"),
            parts,
            ce_particles,
        }
    }
}

/// A location's number; none stays past every list.
fn location_of(holder: TagStruct<'_>) -> u16 {
    holder.index("location").and_then(|at| u16::try_from(at).ok()).unwrap_or(u16::MAX)
}

impl EffectPart {
    /// `None` for a part that names no tag.
    fn read(part: TagStruct<'_>, index: u16, never: bool, game: GameId, cx: &BuildContext<'_>) -> Option<Self> {
        let made = part.reference("type")?;
        let flag = |option: &str| is_set(part, "flags", option);
        // Halo 2 calls both settings `create in`; the second is the violence
        // (halo2_tag_test 0x515FC0 reads the part's second short).
        let legacy_violence = if game == GameId::Halo2 {
            part.fields().filter(|field| field.clean_name() == "create in").nth(1)
                .map(|field| format!("create in#{}", field.ordinal()))
        } else {
            None
        };
        let violence = legacy_violence.as_deref().unwrap_or("violence mode");
        let offset = part.read_point3d("relative offset");
        let turn = part.read_euler2d("relative orientation (yaw, pitch)");
        let face = if flag("face up regardless of location (replace_up)") {
            PartFacing::Up
        } else if flag("face down regardless of location (decals)") {
            PartFacing::Down
        } else {
            PartFacing::Location
        };
        let (scales_a, scales_b) = (PartScales::read(part, "A scales values"), PartScales::read(part, "B scales values"));
        Some(Self {
            index,
            location: location_of(part),
            kind: EffectPartKind::read(made, game, cx),
            place: PartPlacement { offset: [offset.x, offset.y, offset.z], yaw: turn.yaw, pitch: turn.pitch, face },
            conditions: PartConditions::read(part, "create in", violence, "camera mode", never || flag(DISABLED)),
            scales_a,
            scales_b,
            detached: flag("never attached to object") || flag(OFFSET_ORIGIN),
            every_pass: flag("create even when event loops back to self"),
            make_every_tick: flag("make every tick"),
            draw_regardless_of_distance: flag("draw regardless of distance"),
            bind_scale_to_event: false,
            type_specific: [scales_a, scales_b].map(|scales| scales.has(PartScales::TYPE_SPECIFIC)),
            count: [1.0; 2],
            velocity: effect_bounds(part, "real bounds:velocity bounds"),
            angular_velocity: part.bounds("angular velocity bounds"),
            cone_angle: part.real("velocity cone angle"),
            radius: effect_bounds(part, "real bounds:radius modifier bounds"),
            priority: EffectPriority::read(part, "priority"),
        })
    }

    /// One of an event's `particle systems`. One that would not load stays as
    /// [`EffectPartKind::Other`]: the game drew it a seed.
    fn system(system: TagStruct<'_>, event: TagStruct<'_>, index: u16, never: bool, size_scale: f32, cx: &BuildContext<'_>) -> Self {
        let kind = match ParticleSystemDefinition::read(system, event, size_scale, cx) {
            Some(made) => EffectPartKind::Particles(Arc::new(made)),
            None => EffectPartKind::Other(system.reference("particle").map(named).unwrap_or_default()),
        };
        let never = never || is_set(system, "flags", DISABLED);
        Self { conditions: PartConditions::read(system, "environment", "disposition", "camera mode", never), ..Self::plain(index, location_of(system), kind) }
    }

    fn plain(index: u16, location: u16, kind: EffectPartKind) -> Self {
        Self {
            index,
            location,
            kind,
            place: PartPlacement { offset: [0.0; 3], yaw: 0.0, pitch: 0.0, face: PartFacing::Location },
            conditions: PartConditions::default(),
            scales_a: PartScales::default(),
            scales_b: PartScales::default(),
            detached: false,
            every_pass: false,
            make_every_tick: false,
            draw_regardless_of_distance: false,
            bind_scale_to_event: false,
            type_specific: [false; 2],
            count: [1.0; 2],
            velocity: [0.0; 2],
            angular_velocity: [0.0; 2],
            cone_angle: 0.0,
            radius: [1.0; 2],
            priority: EffectPriority::default(),
        }
    }

    /// Whether it is a particle system, one that did not load too.
    pub(super) fn is_system(&self) -> bool {
        match &self.kind {
            EffectPartKind::Particles(_) => true,
            EffectPartKind::Other(tag) => tag.group.is_none_or(|group| group == u32::from_be_bytes(*b"prt3")),
            _ => false,
        }
    }

    /// An element of the `parts` block, whose number the event stream reports.
    pub(super) fn is_tag_part(&self) -> bool {
        self.index < H2_BEAM_SLOT && !self.is_system()
    }
}

/// The looping sounds an effect holds while it runs, put with the event each
/// is bound to, or with the first where none is. One without a location finds
/// no source and never plays.
fn place_looping_sounds(root: TagStruct<'_>, events: &mut [EffectEvent]) {
    // Halo 2 to ODST have room for one, at the root.
    let slots = if root.field("looping sounds").is_some() { root.elements("looping sounds") } else { vec![root] };
    for (slot, holder) in (0..LOOP_SLOT).zip(slots) {
        let Some(sound) = holder.reference("looping sound") else { continue };
        let bound = holder.index("bind scale to event");
        let Some(event) = events.get_mut(bound.unwrap_or(0)) else { continue };
        let part = EffectPart::plain(LOOP_SLOT | slot, location_of(holder), EffectPartKind::Sound(named(sound)));
        event.parts.push(EffectPart { bind_scale_to_event: bound.is_some(), ..part });
    }
}

impl EffectPartKind {
    fn read(at: TagReferenceAt<'_>, game: GameId, cx: &Tags) -> Self {
        fn form<T: RuntimeTag<Params = ()>>(at: TagReferenceAt<'_>, cx: &Tags, kind: fn(Arc<T>) -> EffectPartKind) -> EffectPartKind {
            cx.noted(cx.runtime::<T>(at, &())).map_or_else(|| EffectPartKind::Other(named(at)), kind)
        }
        match &at.group.to_be_bytes() {
            b"beam" | b"cntl" | b"cont" => form(at, cx, Self::Trail),
            b"ltvl" | b"MGS2" => form(at, cx, Self::Volume),
            b"trac" => form(at, cx, Self::Tracer),
            b"ligh" => form(at, cx, Self::Light),
            b"gldf" => form(at, cx, Self::CheapLight),
            b"lens" => form(at, cx, Self::Flare),
            b"cpem" => form(at, cx, Self::CheapEmitter),
            b"rwrd" => form(at, cx, Self::Ripple),
            b"sefc" => form(at, cx, Self::ScreenEffect),
            b"tdtl" => form(at, cx, Self::Liquid),
            b"pctl" => form(at, cx, Self::CeSystem),
            b"shit" => form(at, cx, Self::Shield),
            b"cmoe" => form(at, cx, Self::Camo),
            b"deca" | b"decs" => Self::Decal(named(at)),
            b"proj" => form(at, cx, Self::Projectile),
            b"garb" | b"eqip" if game == GameId::HaloCe => form(at, cx, Self::Projectile),
            &EFFECT => Self::Effect(named(at)),
            b"snd!" | b"lsnd" => Self::Sound(named(at)),
            _ if cx.group_is_a(at.group, b"obje") => Self::Object(named(at)),
            _ => Self::Other(named(at)),
        }
    }
}

impl EffectDefinition {
    /// What `projectile` carries besides effects, as an effect of one event
    /// that outlasts any flight: whoever shows what an effect makes shows it
    /// with no rule of its own. None where it carries no such thing.
    ///
    /// Only what has no function is there; a projectile that flies answers none.
    /// Its sounds and what it bursts into stay out.
    pub(super) fn of_projectile(projectile: &ProjectileDefinition, tags: &Tags) -> Option<Self> {
        let game = tags.game()?;
        let mut parts = Vec::new();
        for attached in projectile.attached.iter().filter(|attached| attached.primary_scale.is_none()) {
            let Some(group) = attached.tag.group.filter(|group| !RUN_ELSEWHERE.contains(&group.to_be_bytes())) else { continue };
            let kind = EffectPartKind::read(TagReferenceAt { group, name: &attached.tag.path }, game, tags);
            if !matches!(kind, EffectPartKind::Other(_) | EffectPartKind::Object(_)) {
                parts.push(EffectPart::plain(attached.index, 0, kind));
            }
        }
        if parts.is_empty() {
            return None;
        }
        Some(Self {
            tag: projectile.tag.clone(),
            game,
            flags: EffectFlags { reuse_parts: true, ..EffectFlags::default() },
            death_delay: [0.0; 2],
            loop_start: None,
            always_visible_distance: 0.0,
            size_scale: 1.0,
            locations: vec![EffectLocation { marker: String::new(), rule: *MarkerRule::of(game, MarkerUse::EffectLocation), follow: Follow::Node }],
            events: vec![EffectEvent { delay: [0.0; 2], duration: [LONGER_THAN_A_FLIGHT; 2], skip_fraction: 0.0, parts, ce_particles: Vec::new() }],
        })
    }
}

/// In seconds.
const LONGER_THAN_A_FLIGHT: f32 = 3600.0;
/// Groups that [`EffectDefinition::of_projectile`] leaves to others: effects,
/// which run as themselves, and sounds.
const RUN_ELSEWHERE: [[u8; 4]; 3] = [EFFECT, *b"snd!", *b"lsnd"];

/// What only a start asks of an `effect` tag, for the walks and clocks of this
/// folder.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct EffectSetup {
    /// `fixed random seed`; 0: a new one each start.
    pub fixed_seed: u32,
    /// `continue if within` and `restart if within`, in world units.
    pub continue_within: f32,
    pub restart_within: f32,
    /// Halo 4's and Halo 2 Anniversary's `scale A override` and `scale B
    /// override`: functions of the object, in place of the attachment's.
    pub scales: [FunctionName; 2],
    /// Halo CE's `loop start event` and `loop stop event`, where it has both.
    pub loop_pair: Option<(usize, usize)>,
    /// Parts, by event and number, that move their origin away from what is
    /// near and so draw a radius.
    pub offset: Vec<(u16, u16)>,
    /// `secondary location (beams)` of the parts that have one, by event and
    /// number.
    pub ends: Vec<((u16, u16), u16)>,
    /// `velocity orientation (yaw, pitch)`, in radians, of the parts whose
    /// velocity does not go straight ahead, by event and number.
    pub aims: Vec<((u16, u16), [f32; 2])>,
}

impl RuntimeTag for EffectSetup {
    type Params = ();
    const LAYER: u8 = layer::EFFECT;

    fn build(cx: &BuildContext<'_>, _: &Self::Params) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let mut setup = Self {
            fixed_seed: u32::try_from(root.int("fixed random seed")).unwrap_or(0),
            continue_within: root.real("continue if within"),
            restart_within: root.real("restart if within"),
            scales: ["scale A override", "scale B override"].map(|field| FunctionName::of(root.string_id(field))),
            loop_pair: root.index("loop start event").zip(root.index("loop stop event")),
            ..Self::default()
        };
        for (event, holder) in (0u16..).zip(root.elements("events")) {
            for (index, part) in (0u16..).zip(holder.elements("parts")) {
                if is_set(part, "flags", OFFSET_ORIGIN) {
                    setup.offset.push((event, index));
                }
                let end = part.index("secondary location (beams)").and_then(|at| u16::try_from(at).ok());
                setup.ends.extend(end.map(|end| ((event, index), end)));
                let aim = part.read_euler2d("velocity orientation (yaw, pitch)");
                if aim.yaw != 0.0 || aim.pitch != 0.0 {
                    setup.aims.push(((event, index), [aim.yaw, aim.pitch]));
                }
            }
        }
        Ok(setup)
    }

    fn heap_bytes(&self) -> usize {
        self.offset.capacity() * size_of::<(u16, u16)>()
            + self.ends.capacity() * size_of::<((u16, u16), u16)>()
            + self.aims.capacity() * size_of::<((u16, u16), [f32; 2])>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

/// The effects an object definition starts beside its attachments. Most
/// objects of a level start none, so what an event can play is looked for only
/// when somebody asks.
#[derive(Debug, Clone)]
pub struct AttachedEffects {
    object: TagReference,
    /// Halo CE's `creation effect`.
    created: Option<TagReference>,
    events: Arc<OnceLock<Arc<[EventEffect]>>>,
}

/// An effect that something the object does plays.
#[derive(Debug, Clone, PartialEq)]
pub struct EventEffect {
    /// What a panel calls it, no two alike on one object.
    pub name: String,
    pub effect: TagReference,
    /// Where its `replace` locations are; empty: the object's origin.
    pub marker: String,
    pub trigger: EffectTrigger,
    /// The name as an object function, by which a panel's switch starts it.
    pub function: FunctionName,
}

/// What started an effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EffectTrigger {
    Attachment,
    Fire { barrel: u8, slot: u8 },
    Melee,
    Equipment,
    Device(DeviceMotionEdge),
    Shield(ShieldEvent),
    Death,
    Named,
}

impl AttachedEffects {
    /// Of the object tag `object` with the root `root`.
    pub(crate) fn of(object: TagReference, root: TagStruct<'_>) -> Self {
        let created = root.holder_of("creation effect").and_then(|holder| holder.reference("creation effect"));
        Self { object, created: created.filter(|tag| tag.group == u32::from_be_bytes(EFFECT)).map(named), events: Arc::default() }
    }

    /// The effect that `object_new` starts on every new object (Halo CE
    /// 0x4A2A90, 0x4D2E30).
    pub(crate) fn created(&self) -> Option<&TagReference> {
        self.created.as_ref()
    }

    /// Every effect the object and its model name outside its attachments, in
    /// the tags' order, each once a marker.
    pub fn events(&self, tags: &Tags) -> Arc<[EventEffect]> {
        Arc::clone(self.events.get_or_init(|| read_event_effects(&self.object, tags).into()))
    }
}

/// Where in an object's tag a reference stands.
#[derive(Clone, Copy, Default)]
struct Inside<'a> {
    /// The element of `barrels` (Halo CE: `triggers`).
    barrel: Option<u8>,
    /// The element of its `firing effects`.
    slot: Option<u8>,
    barrel_marker: &'a str,
    equipment: bool,
}

struct NamedEffect {
    field: String,
    tag: TagReference,
    marker: String,
    trigger: EffectTrigger,
}

fn read_event_effects(object: &TagReference, tags: &Tags) -> Vec<EventEffect> {
    let Some(tag) = tags.noted(tags.tag(object)) else { return Vec::new() };
    let equipment = object.group == Some(u32::from_be_bytes(*b"eqip"));
    let mut found = Vec::new();
    collect_event_effects(tag.root(), Inside { equipment, ..Inside::default() }, &mut found);
    let model = tag.root().holder_of("model").and_then(|holder| holder.reference("model"));
    if let Some(model) = model.filter(|model| model.group == u32::from_be_bytes(*b"hlmt")).and_then(|model| tags.noted(tags.tag(model))) {
        collect_event_effects(model.root(), Inside::default(), &mut found);
    }
    let mut seen = BTreeSet::new();
    let mut names = BTreeSet::new();
    let mut effects = Vec::new();
    for NamedEffect { field, tag: effect, marker, trigger } in found {
        if !seen.insert((effect.path.to_ascii_lowercase(), marker.to_ascii_lowercase())) {
            continue;
        }
        // Halo CE's list leaves out what shows nothing, such as a sound alone.
        if tags.game() == Some(GameId::HaloCe) && !shows(&effect, tags) {
            continue;
        }
        let name = free_name(&field, &effect.path, &marker, &names);
        names.insert(name.clone());
        effects.push(EventEffect { function: FunctionName::of(&name), name, effect, marker, trigger });
    }
    effects
}

fn shows(effect: &TagReference, tags: &Tags) -> bool {
    let Some(effect) = tags.noted(tags.runtime::<EffectDefinition>(effect, &())) else { return false };
    let silent = |part: &EffectPart| matches!(part.kind, EffectPartKind::Sound(_) | EffectPartKind::Other(_) | EffectPartKind::Object(_));
    effect.events.iter().any(|event| !event.ce_particles.is_empty() || !event.parts.iter().all(silent))
}

/// The field and the effect's file name; one effect at two markers is told
/// apart by them, and by a number where that is not enough.
fn free_name(field: &str, path: &str, marker: &str, taken: &BTreeSet<String>) -> String {
    let name = format!("{field}: {}", path.rsplit('\\').next().unwrap_or(path));
    if !taken.contains(&name) {
        return name;
    }
    let at_marker = format!("{name} @ {marker}");
    if !marker.is_empty() && !taken.contains(&at_marker) {
        return at_marker;
    }
    let mut number = 2;
    loop {
        let numbered = format!("{name} {number}");
        if !taken.contains(&numbered) {
            return numbered;
        }
        number += 1;
    }
}

/// Every effect reference under `holder`, but for its `attachments`, which run
/// by their functions.
fn collect_event_effects<'a>(holder: TagStruct<'a>, inside: Inside<'a>, found: &mut Vec<NamedEffect>) {
    for field in holder.fields() {
        let name = field.clean_name();
        let name = &*name;
        if name == "attachments" {
            continue;
        }
        if field.field_type() == TagFieldType::TagReference {
            let effect = holder.reference(name).filter(|tag| tag.group == u32::from_be_bytes(EFFECT));
            found.extend(effect.map(|tag| {
                let trigger = trigger_of(name, inside);
                let mut marker = marker_beside(holder, name);
                if marker.is_empty() && matches!(trigger, EffectTrigger::Fire { .. }) {
                    inside.barrel_marker.clone_into(&mut marker);
                }
                NamedEffect { field: name.to_owned(), tag: named(tag), marker, trigger }
            }));
        } else if let Some(child) = field.as_struct() {
            collect_event_effects(child, inside, found);
        } else if let Some(block) = field.as_block() {
            for (index, element) in (0..=u8::MAX).zip(block.iter()) {
                let inside = match name {
                    "barrels" | "triggers" => Inside { barrel: Some(index), barrel_marker: element.string_id("optional barrel marker name"), ..inside },
                    "firing effects" => Inside { slot: Some(index), ..inside },
                    _ => inside,
                };
                collect_event_effects(element, inside, found);
            }
        } else if let Some(array) = field.as_array() {
            array.iter().for_each(|element| collect_event_effects(element, inside, found));
        }
    }
}

fn trigger_of(field: &str, inside: Inside<'_>) -> EffectTrigger {
    match (field, inside.barrel, inside.slot) {
        ("firing effect", Some(barrel), Some(slot)) => EffectTrigger::Fire { barrel, slot },
        ("open (up)", ..) => EffectTrigger::Device(DeviceMotionEdge::OpeningStarted),
        ("close (down)", ..) => EffectTrigger::Device(DeviceMotionEdge::ClosingStarted),
        ("opened", ..) => EffectTrigger::Device(DeviceMotionEdge::ArrivedOpen),
        ("closed", ..) => EffectTrigger::Device(DeviceMotionEdge::ArrivedClosed),
        ("shield depleted effect", ..) => EffectTrigger::Shield(ShieldEvent::Depleted),
        ("shield recharging effect" | "recharging effect", ..) => EffectTrigger::Shield(ShieldEvent::Recharging),
        ("pre recharge effect", ..) => EffectTrigger::Shield(ShieldEvent::Precharge),
        ("body depleted effect" | "body destroyed effect", ..) => EffectTrigger::Death,
        (melee, ..) if melee.contains("melee") => EffectTrigger::Melee,
        _ if inside.equipment => EffectTrigger::Equipment,
        _ => EffectTrigger::Named,
    }
}

/// The marker field that goes with an effect field of the same element: an
/// instant response's `transition effect` takes `effect marker name` (Reach
/// splits it into `generic effect marker` and `specific effect marker`), any
/// other the field of its own name plus `marker name` or `marker`.
fn marker_beside(holder: TagStruct<'_>, effect: &str) -> String {
    let mut candidates = vec![format!("{effect} marker name"), format!("{effect} marker")];
    if effect.starts_with("transition effect") {
        let split = if effect.contains("(specific)") { "specific effect marker" } else { "generic effect marker" };
        candidates.extend([split.to_owned(), "effect marker name".to_owned()]);
    }
    let marker = candidates.iter().map(|field| holder.string_id(field)).find(|marker| !marker.is_empty());
    marker.unwrap_or_default().to_owned()
}

/// Everything a world can ever run, each definition once and always in the
/// same order: what a scene needs a material for before its first frame. The
/// `Arc`s are the ones `RunningPart::definition` gives.
#[derive(Debug, Clone, Default)]
pub struct RunnableDefinitions {
    pub particles: Vec<Arc<ParticleSystemDefinition>>,
    pub trails: Vec<Arc<TrailDefinition>>,
    pub volumes: Vec<Arc<LightVolumeDefinition>>,
    pub tracers: Vec<Arc<TracerDefinition>>,
    pub liquids: Vec<Arc<LiquidDefinition>>,
    pub leaves: Vec<Arc<LeavesDefinition>>,
    pub cheap_emitters: Vec<Arc<CheapEmitterDefinition>>,
    pub cheap_library: Option<Arc<CheapLibrary>>,
    pub antennas: Vec<Arc<AntennaDefinition>>,
    pub flares: Vec<Arc<LensFlareDefinition>>,
    pub lights: Vec<Arc<LightDefinition>>,
    pub cheap_lights: Vec<Arc<CheapLightDefinition>>,
    pub screens: Vec<Arc<ScreenEffectDefinition>>,
    pub shields: Vec<Arc<ShieldImpactDefinition>>,
    pub ripples: Vec<Arc<RippleDefinition>>,
    /// Halo CE: particles and `pctl` states by what they are drawn with.
    pub ce_looks: Vec<Arc<CeSpriteLook>>,
    /// Halo CE's glows, light volumes and lightning, which are drawn with the
    /// objects that wear them and not with the particles.
    pub ce_widgets: Vec<Arc<CeSpriteLook>>,
    pub decals: Vec<TagReference>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conditions(create_in: CreateIn, camera: CameraMode) -> PartConditions {
        PartConditions { create_in, camera, ..PartConditions::default() }
    }

    /// What a part asks for is weighed at the run, not at the load: the same
    /// part runs under water and not above it.
    #[test]
    fn a_part_runs_where_its_conditions_hold() {
        let water = PartRun { medium: Medium::Water, ..PartRun::OUTSIDE };
        let rain = PartRun { wet: true, ..PartRun::OUTSIDE };
        let runs = |create_in, run: &PartRun| conditions(create_in, CameraMode::Independent).runs(run);
        assert!(runs(CreateIn::AirOnly, &PartRun::OUTSIDE) && !runs(CreateIn::AirOnly, &water));
        assert!(runs(CreateIn::WaterOnly, &water) && !runs(CreateIn::WaterOnly, &PartRun::OUTSIDE));
        assert!(runs(CreateIn::WetOnly, &rain) && !runs(CreateIn::DryOnly, &rain));
        assert!(!runs(CreateIn::SpaceOnly, &PartRun::OUTSIDE));
        let camera = |camera| conditions(CreateIn::Any, camera).runs(&PartRun::OUTSIDE);
        assert!(!camera(CameraMode::FirstPersonOnly) && camera(CameraMode::ThirdPersonOnly) && camera(CameraMode::BothFirstAndThird));
        assert!(!PartConditions { violence: ViolenceMode::NonviolentOnly, ..PartConditions::default() }.runs(&PartRun::OUTSIDE));
        assert!(!PartConditions { never: true, ..PartConditions::default() }.runs(&PartRun::OUTSIDE));
    }

    /// Two effects of one name are told apart by their marker, then by number.
    #[test]
    fn event_effects_have_names_of_their_own() {
        let mut taken = BTreeSet::new();
        let mut name = |marker: &str| {
            let name = free_name("firing effect", r"fx\boom", marker, &taken);
            taken.insert(name.clone());
            name
        };
        assert_eq!(name(""), "firing effect: boom");
        assert_eq!(name("muzzle"), "firing effect: boom @ muzzle");
        assert_eq!(name("muzzle"), "firing effect: boom 2");
        assert_eq!(name(""), "firing effect: boom 3");
    }

    #[test]
    fn a_firing_effect_knows_its_barrel() {
        let inside = Inside { barrel: Some(1), slot: Some(2), ..Inside::default() };
        assert_eq!(trigger_of("firing effect", inside), EffectTrigger::Fire { barrel: 1, slot: 2 });
        assert_eq!(trigger_of("misfire effect", inside), EffectTrigger::Named);
        assert_eq!(trigger_of("activate effect", Inside { equipment: true, ..Inside::default() }), EffectTrigger::Equipment);
    }

    use crate::effects::effects::rolls::{EffectDraws, PartDraw};
    use blam_tags::{StringIdData, TagFile, TagReferenceData};

    /// A new element at the end of the block at `path`.
    fn add_element(tag: &mut TagFile, path: &str) {
        let mut root = tag.root_mut();
        let mut field = root.field_path_mut(path).unwrap_or_else(|| panic!("{path}"));
        field.as_block_mut().unwrap_or_else(|| panic!("{path}: a block")).add_element();
    }

    fn set(tag: &mut TagFile, path: &str, value: TagFieldData) {
        let mut root = tag.root_mut();
        root.field_path_mut(path).unwrap_or_else(|| panic!("{path}")).set(value).unwrap_or_else(|error| panic!("{path}: {error:?}"));
    }

    /// A string id, in the form the field at `path` stores one.
    fn set_name(tag: &mut TagFile, path: &str, name: &str) {
        let string = StringIdData { string: name.to_owned() };
        let value = match tag.root().field_path(path).and_then(|field| field.value()) {
            Some(TagFieldData::OldStringId(_)) => TagFieldData::OldStringId(string),
            _ => TagFieldData::StringId(string),
        };
        set(tag, path, value);
    }

    fn reference(group: [u8; 4], path: &str) -> TagFieldData {
        TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(group), path.to_owned())) })
    }

    /// An effect of `folder`'s layout with one event of one sound part at its
    /// one location, with `fields` of the part set to an option's number, as
    /// the load reads it.
    fn one_part(game: GameId, folder: &str, fields: &[(&str, i16)]) -> Arc<EffectDefinition> {
        one_flagged_part(game, folder, fields, &[])
    }

    /// [`one_part`] with the part's `flags` options named in `flags` set.
    fn one_flagged_part(game: GameId, folder: &str, fields: &[(&str, i16)], flags: &[&str]) -> Arc<EffectDefinition> {
        let definitions = |group: &str| TagFile::new(blam_tags::test_kits::definition(&format!("{folder}/{group}.json"))).expect("a definition");
        let mut tag = definitions("effect");
        for block in ["locations", "events", "events[0]/parts"] {
            add_element(&mut tag, block);
        }
        set(&mut tag, "events[0]/parts[0]/type", reference(*b"snd!", r"fx\boom"));
        {
            let mut root = tag.root_mut();
            let mut location = root.field_path_mut("events[0]/parts[0]/location").expect("location");
            let first = location.as_ref().value().and_then(|value| value.with_int(0)).expect("an index");
            location.set(first).expect("location 0");
        }
        for (field, value) in fields {
            set(&mut tag, &format!("events[0]/parts[0]/{field}"), TagFieldData::ShortEnum { value: *value, name: None });
        }
        for flag in flags {
            let mut root = tag.root_mut();
            let mut field = root.field_path_mut("events[0]/parts[0]/flags").expect("flags");
            field.flag_mut(flag).unwrap_or_else(|| panic!("{folder}: {flag}")).set(true).unwrap_or_else(|error| panic!("{flag}: {error:?}"));
        }
        let kit = crate::tag_files::test_kits::documents(game, vec![(b"effe", r"fx\test", tag), (b"snd!", r"fx\boom", definitions("sound"))]);
        kit.tags().runtime::<EffectDefinition>((b"effe", r"fx\test"), &()).expect("the effect reads")
    }

    /// A part asked to be nonviolent is not made, whether it says so in its
    /// `violence mode` or, in Halo 2, in its second `create in`
    /// (halo2_tag_test 0x515FC0 reads the part's second short). Control: Halo
    /// 2's first `create in` is the environment.
    #[test]
    fn a_nonviolent_part_is_not_made_in_either_naming() {
        for (game, folder, violence) in [(GameId::Halo2, "halo2_mcc", "create in#1"), (GameId::Halo3, "halo3_mcc", "violence mode")] {
            for (value, mode, made) in [(2, ViolenceMode::NonviolentOnly, false), (1, ViolenceMode::ViolentOnly, true), (0, ViolenceMode::Either, true)] {
                let effect = one_part(game, folder, &[(violence, value)]);
                let part = effect.events[0].parts.first().unwrap_or_else(|| panic!("{game:?}: the part is kept"));
                assert_eq!(part.conditions.violence, mode, "{game:?}: {violence} {value}");
                assert_eq!(part.conditions.runs(&PartRun::OUTSIDE), made, "{game:?}: {violence} {value}");
            }
        }
        let effect = one_part(GameId::Halo2, "halo2_mcc", &[("create in", 2)]);
        let conditions = effect.events[0].parts[0].conditions;
        assert_eq!((conditions.create_in, conditions.violence), (CreateIn::WaterOnly, ViolenceMode::Either), "the control");
    }

    /// Halo 2 leaves a part unattached for `never attached to object` and for
    /// `offset origin away from geometry (lights)` alike (H2 Sapien 0x6FDC38,
    /// 0x6FDDAB). Control: a part with neither, or only `face down`, rides its
    /// marker.
    #[test]
    fn a_halo2_part_offset_from_geometry_stays_where_it_was_made() {
        let detached = |flags: &[&str]| one_flagged_part(GameId::Halo2, "halo2_mcc", &[], flags).events[0].parts[0].detached;
        assert!(detached(&["never attached to object"]));
        assert!(detached(&["offset origin away from geometry (lights)"]));
        assert!(!detached(&[]), "the control");
        assert!(!detached(&["face down regardless of location (decals)"]), "the control");
    }

    /// An instant response's effect plays at the marker its response names:
    /// `effect marker name`, in ODST the delay effect's own, in Reach the
    /// generic or the specific effect marker.
    #[test]
    fn an_instant_responses_effect_takes_the_marker_named_beside_it() {
        for (folder, effect, marker) in [
            ("halo2_mcc", "transition effect", "effect marker name"),
            ("halo3_mcc", "transition effect (generic)", "effect marker name"),
            ("halo3_mcc", "transition effect (specific)", "effect marker name"),
            ("halo3odst_mcc", "delay effect", "delay effect marker name"),
            ("haloreach_mcc", "transition effect (generic)", "generic effect marker"),
            ("haloreach_mcc", "transition effect (specific)", "specific effect marker"),
        ] {
            let mut tag = TagFile::new(blam_tags::test_kits::definition(&format!("{folder}/model.json"))).expect("a model");
            // Reach's `damage info` is a struct of the model; the others keep
            // theirs as the one element of the `new damage info` block.
            let info = if folder == "haloreach_mcc" { "damage info".to_owned() } else { add_element(&mut tag, "new damage info"); "new damage info[0]".to_owned() };
            for block in [format!("{info}/damage sections"), format!("{info}/damage sections[0]/instant responses")] {
                add_element(&mut tag, &block);
            }
            let response = format!("{info}/damage sections[0]/instant responses[0]");
            set(&mut tag, &format!("{response}/{effect}"), reference(EFFECT, r"fx\boom"));
            set_name(&mut tag, &format!("{response}/{marker}"), "damage_marker");
            let mut found = Vec::new();
            collect_event_effects(tag.root(), Inside::default(), &mut found);
            let found = found.iter().find(|found| found.field == effect).unwrap_or_else(|| panic!("{folder}: {effect}"));
            assert_eq!(found.marker, "damage_marker", "{folder}: {effect}");
        }
    }

    /// The `effect` `path` of `game`'s kit.
    fn kit_effect(game: GameId, path: &str) -> Option<Arc<EffectDefinition>> {
        let kit = crate::tag_files::test_kits::kit(game)?;
        Some(kit.tags().runtime::<EffectDefinition>((b"effe", path), &()).unwrap_or_else(|error| panic!("{path}: {error}")))
    }

    /// With `BLAM_TEST_HREK`: an effect with a light part must be deterministic
    /// in Reach (`effect_part_deterministic`, `EffectRules::REACH`): m10's
    /// warthog fire. 35_island's heat vent, whose part is a light volume, is
    /// not, and its location draws a speed, a cone fraction (its cone is 0: no
    /// direction) and a seed.
    #[test]
    fn kit_reach_deterministic_effects_and_location_draws() {
        let Some(fire) = kit_effect(GameId::HaloReach, r"levels\solo\m10\fx\warthog_fire\warthog_fire") else { return };
        assert!(fire.flags.must_be_deterministic, "a light part");
        let vent = kit_effect(GameId::HaloReach, r"objects\levels\multi\35_island\covy_heat_vent\fx\gravlift").expect("kit");
        assert!(!vent.flags.must_be_deterministic, "a light volume part is not deterministic");
        let draws = EffectDraws::of(&vent, &EffectSetup::default());
        assert_eq!(draws.events[0].part_draws, vec![PartDraw::Location { cone: false }]);
    }

    /// With `BLAM_TEST_HREK`: the MCC Reach tool's scrubber (tool.exe
    /// 0x140DD6520, 0x140DD62C0) marks an effect deterministic for a part
    /// whose base group is `obje` (the mine tank's `bloc`) and for an event
    /// with an acceleration (the ghost's firing), and deletes systems without a
    /// location: the jet pack's draw no seed. Controls: the heat vent's light
    /// volume is not deterministic; the jet pack's tag has its three systems.
    #[test]
    fn kit_reach_tool_scrub_marks_object_parts_and_accelerations() {
        let Some(tank) = kit_effect(GameId::HaloReach, r"objects\scenery\human\industrial\mine_tank_small\fx\destruction_tank") else { return };
        assert!(tank.flags.must_be_deterministic, "a `bloc` part is an `obje`");
        let ghost = kit_effect(GameId::HaloReach, r"objects\vehicles\covenant\ghost\fx\weapon\firing").expect("kit");
        assert!(ghost.flags.must_be_deterministic, "an acceleration");
        let vent = kit_effect(GameId::HaloReach, r"objects\levels\multi\35_island\covy_heat_vent\fx\gravlift").expect("kit");
        assert!(!vent.flags.must_be_deterministic, "the control: a light volume part");
        let path = r"objects\equipment\jet_pack\feedback\jet_pack_activate";
        let jet = kit_effect(GameId::HaloReach, path).expect("kit");
        assert!(EffectDraws::of(&jet, &EffectSetup::default()).events[0].systems.is_empty(), "no location: deleted");
        let kit = crate::tag_files::test_kits::kit(GameId::HaloReach).expect("kit");
        let stored = kit.tags().raw((b"effe", path)).expect("the jet pack");
        assert_eq!(stored.root().elements("events")[0].elements("particle systems").len(), 3, "the control: stored, it has them");
    }

    /// With `BLAM_TEST_H3EK`: Halo 3's tool marks an effect deterministic
    /// (flag 0x800, `effect_validate_event_parts`, MCC tool.exe 0x140A82B20)
    /// for a part whose base group is `obje` (100lc's window `bloc`), but not
    /// for a light (010la's cigar light), which only Reach counts.
    #[test]
    fn kit_halo3_tool_marks_object_parts_but_not_lights() {
        let rules = crate::game::game_rules::GameRules::of(Some(GameId::Halo3)).effects;
        assert!(!rules.deterministic_groups.contains(b"ligh"));
        let Some(window) = kit_effect(GameId::Halo3, r"fx\cinematics\100lc_miranda\01\shot_2\window_destroyed_topright") else { return };
        assert!(window.flags.must_be_deterministic, "a `bloc` part");
        let cigar = kit_effect(GameId::Halo3, r"fx\cinematics\010la_jungle_intro\02\light_cigar").expect("kit");
        assert!(!cigar.flags.must_be_deterministic, "a light alone");
    }

    /// `can penetrate walls (expensive)` (bit 5) keeps an effect visible in
    /// every game's `effect_update` (Halo 3 Sapien 0x1404FB33B, ODST
    /// 0x140562F7B, Reach 0x1405C4B27, Halo 4 0x140653B01, Halo 2 Anniversary
    /// 0x1406519E1), and so does Halo 4's and Halo 2 Anniversary's `play effect
    /// even outside bsps (expensive)` (bit 12). An effect without either is
    /// tested by the PVS. Only the second lets particles draw outside every BSP
    /// (Halo 4 0x1409BAD25, Halo 2 Anniversary 0x1409B9305).
    #[test]
    fn an_effect_that_penetrates_walls_is_seen_through_them() {
        use crate::tag_files::test_kits;
        let read = |game: GameId, folder: &str, option: Option<&str>| {
            let mut tag = TagFile::new(blam_tags::test_kits::definition(&format!("{folder}/effect.json"))).expect("a definition");
            if let Some(option) = option {
                let mut root = tag.root_mut();
                let mut flags = root.field_path_mut("flags").expect("the effect's flags");
                flags.flag_mut(option).unwrap_or_else(|| panic!("{folder}: no {option}")).set(true).expect("set");
            }
            let kit = test_kits::documents(game, vec![(b"effe", r"fx\walls", tag)]);
            let effect = kit.tags().runtime::<EffectDefinition>((b"effe", r"fx\walls"), &()).unwrap_or_else(|error| panic!("{folder}: {error}"));
            (effect.flags.through_walls, effect.flags.outside_bsps)
        };
        for (game, folder) in [
            (GameId::Halo3, "halo3_mcc"),
            (GameId::Halo3Odst, "halo3odst_mcc"),
            (GameId::HaloReach, "haloreach_mcc"),
            (GameId::Halo4, "halo4_mcc"),
            (GameId::Halo2Amp, "halo2amp_mcc"),
        ] {
            assert_eq!(read(game, folder, None), (false, false), "{folder}: no flag");
            assert_eq!(read(game, folder, Some("run events in parallel")), (false, false), "{folder}: another flag");
            assert_eq!(read(game, folder, Some("can penetrate walls (expensive)")), (true, false), "{folder}");
        }
        for (game, folder) in [(GameId::Halo4, "halo4_mcc"), (GameId::Halo2Amp, "halo2amp_mcc")] {
            assert_eq!(read(game, folder, Some("play effect even outside bsps (expensive)")), (true, true), "{folder}");
        }
    }
}
