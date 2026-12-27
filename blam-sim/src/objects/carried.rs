//! Everything the objects of a world carry by attachment and as widgets: one
//! walk over the objects, for every kind of thing and every game, the same
//! for a level, a preview of one object and an edit.
//!
//! What a definition hangs on its objects is read once, however many objects
//! have it; what differs from object to object is where a marker lies and
//! which of them its permutations draw. Children count like their parents: a
//! variant's children, held weapons and what those carry
//! (`object_create_attachments` runs for every object made, whoever made it).
//!
//! What a list holds for one attachment or widget:
//!
//! - **lights, cheap lights, flares, trails, volumes, tracers, particle
//!   systems, cheap emitters, screen effects:** one entry at each marker the
//!   reader's [`MarkerRule`] gives, in the game's marker order, and none where
//!   it gives no place. Entries with one object and one source belong
//!   together: they are the lines of one contrail, or the lights of one
//!   attachment, which all submit their flare at the first one's marker from
//!   Reach on.
//! - **effects:** one entry, whose place is where the effect's own vectors
//!   start. An effect starts although the model lacks the attachment's
//!   marker; its locations name markers of their own.
//! - **sounds, antennas, cloth, widgets, liquids, leaves:** one entry, at the
//!   first marker. The other markers a definition names (a sheet's second pin,
//!   a glow's further markers, the ends of a lightning) are looked up by what
//!   runs it.

use crate::effects::cheap_particles_reach::CheapEmitterDefinition;
use crate::effects::effects::definition::{EffectDefinition, EffectPartKind};
use crate::effects::leaves_halo3::LeavesDefinition;
use crate::effects::lens_flares::LensFlareDefinition;
use crate::effects::light_volumes::LightVolumeDefinition;
use crate::effects::liquid_halo2::LiquidDefinition;
use crate::effects::particle_systems_halo1::CeParticleSystemDefinition;
use crate::effects::screen_effect::ScreenEffectDefinition;
use crate::effects::tracers_halo4::TracerDefinition;
use crate::effects::trail_world::TrailDefinition;
use crate::objects::antennas::AntennaDefinition;
use crate::objects::cloth::ClothDefinition;
use crate::objects::light_definitions::{CheapLightDefinition, LightDefinition};
use crate::objects::object_attachments::{Carried, CarriedSource, Scales};
use crate::objects::object_definitions::{AttachmentPolicy, ObjectAttachment, ObjectDefinition, ObjectModel, ObjectRole};
use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_markers::{MarkerAt, MarkerFallback, MarkerRule, MarkerUse};
use crate::objects::object_placement::{LevelObjects, ObjectIndex, ObjectOrigin, ObjectType};
use crate::objects::object_definitions::SpeartestAttachment;
use crate::objects::widgets_halo1::{AttachedEffect, SpeartestEmitter, WidgetDefinition};
use crate::tag_files::Tags;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use blam_tags::TagLoadError;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::{compose, translation};
use blam_tags::math::real_math::unit_or_unchanged;
use blam_tags_definitions::runtime::TagReference;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

/// Everything `objects` carry, by kind, in the game's creation order: object
/// by object as they were made, each one's `attachments` in tag order. What a
/// running effect made is in `StartedEffects`.
pub fn carried(objects: &LevelObjects, tags: &Tags) -> CarriedThings {
    let every: Vec<ObjectIndex> = objects.iter().map(|(index, _)| index).collect();
    CarriedThings::of(objects, &every, tags)
}

/// What objects carry, by kind (module doc).
#[derive(Debug, Clone, Default)]
pub struct CarriedThings {
    pub lights: Vec<Carried<LightDefinition>>,
    pub cheap_lights: Vec<Carried<CheapLightDefinition>>,
    pub flares: Vec<Carried<LensFlareDefinition>>,
    pub effects: Vec<Carried<EffectDefinition>>,
    pub trails: Vec<Carried<TrailDefinition>>,
    pub volumes: Vec<Carried<LightVolumeDefinition>>,
    pub tracers: Vec<Carried<TracerDefinition>>,
    /// Halo CE `pctl`.
    pub particle_systems: Vec<Carried<CeParticleSystemDefinition>>,
    pub screen_effects: Vec<Carried<ScreenEffectDefinition>>,
    pub liquids: Vec<Carried<LiquidDefinition>>,
    pub cheap_emitters: Vec<Carried<CheapEmitterDefinition>>,
    pub leaves: Vec<Carried<LeavesDefinition>>,
    pub antennas: Vec<Carried<AntennaDefinition>>,
    pub cloths: Vec<Carried<ClothDefinition>>,
    pub widgets: Vec<Carried<WidgetDefinition>>,
    pub sounds: Vec<CarriedSound>,
    /// What the definitions of these objects hang on them, read once: an
    /// object that draws other permutations is hung again from it
    /// ([`CarriedDefinitions::place_on`]).
    pub hung: CarriedDefinitions,
}

/// An attached sound: its tag, which the sound world reads, and its place.
#[derive(Debug, Clone)]
pub struct CarriedSound {
    pub tag: TagReference,
    pub at: MarkerAt,
    pub scales: Scales,
    pub source: CarriedSource,
    pub policy: AttachmentPolicy,
}

impl CarriedThings {
    /// What the objects of `family` carry (an edit), in the order
    /// [`carried`] has them.
    pub fn of(objects: &LevelObjects, family: &[ObjectIndex], tags: &Tags) -> Self {
        let mut family = family.to_vec();
        family.sort_unstable_by_key(|object| object.0);
        family.dedup();
        let without_model = ObjectModel::default();
        let mut hung = CarriedDefinitions::default();
        let mut things = Self::default();
        for index in family {
            let Some(object) = objects.get(index) else { continue };
            let Some(definition) = objects.definition_of(index) else { continue };
            let Some(worn) = wearer_of(objects, index, definition) else { continue };
            let Some(drawn) = objects.get(worn) else { continue };
            let wearer = Wearer::new(objects, worn, &drawn.permutations, &without_model);
            if matches!(object.origin, ObjectOrigin::Sky { .. }) {
                // Halo 4 and H2A start the active BSP defaults' sky effects
                // as attached effects on the sky objects (0x140E2D180).
                // Direct sky flares are collected with the level's flares.
                if matches!(objects.game, GameId::Halo4 | GameId::Halo2Amp) && !object.bsps.is_empty() {
                    for attachment in &definition.attachments {
                        if attachment.tag.group == Some(u32::from_be_bytes(*b"effe"))
                            && let Some(effect) = form::<EffectDefinition>(&attachment.tag, tags)
                        {
                            Hanger::attachment(attachment).place_effect(&effect, &wearer, &attachment.marker, &mut things.effects);
                        }
                    }
                }
                continue;
            }
            hung.read(definition, objects.game, tags).place(&wearer, &mut things);
        }
        things.hung = hung;
        things
    }

    /// The cloth sheets alone that `objects` wear, in the order [`carried`]
    /// has them: all that a world without game shaders runs. The sheets are
    /// read with the definitions that hang them, so no tag is read here.
    pub fn cloths_of(objects: &LevelObjects) -> Self {
        let without_model = ObjectModel::default();
        let mut things = Self::default();
        for (index, object) in objects.iter() {
            if matches!(object.origin, ObjectOrigin::Sky { .. }) {
                continue;
            }
            let Some(definition) = objects.definition_of(index) else { continue };
            let Some(worn) = wearer_of(objects, index, definition) else { continue };
            let Some(drawn) = objects.get(worn) else { continue };
            let wearer = Wearer::new(objects, worn, &drawn.permutations, &without_model);
            if wears_widgets(wearer.game, definition.kind) {
                place_cloths(definition, &wearer, &mut things);
            }
        }
        things
    }

    /// Every object function these things read, with the object it is read
    /// on, for `ObjectStates::watch`. A name comes as often as it is read.
    pub fn function_names(&self) -> impl Iterator<Item = (ObjectIndex, FunctionName)> + '_ {
        fn scales<D>(things: &[Carried<D>]) -> impl Iterator<Item = (ObjectIndex, FunctionName)> {
            things.iter().flat_map(|thing| [thing.scales.primary, thing.scales.secondary].map(|name| (thing.at.object, name)))
        }
        let lights = self.lights.iter().flat_map(|light| {
            let object = light.at.object;
            light.definition.function_names().iter().map(move |name| (object, *name))
        });
        let emitters = self
            .cheap_emitters
            .iter()
            .flat_map(|emitter| [emitter.definition.input, emitter.definition.range].map(|name| (emitter.at.object, name)));
        let screens = self.screen_effects.iter().flat_map(|screen| {
            let falloffs = screen.definition.effects.iter().filter_map(|effect| effect.object_falloff.as_ref());
            falloffs.flat_map(|falloff| [falloff.input, falloff.range]).map(move |name| (screen.at.object, name))
        });
        let sounds = self
            .sounds
            .iter()
            .flat_map(|sound| [sound.scales.primary, sound.scales.secondary].map(|name| (sound.at.object, name)));
        // Leaves, antennas, cloth and Halo CE's widgets read no function by
        // name.
        scales(&self.lights)
            .chain(lights)
            .chain(scales(&self.cheap_lights))
            .chain(scales(&self.flares))
            .chain(scales(&self.effects))
            .chain(scales(&self.trails))
            .chain(scales(&self.volumes))
            .chain(scales(&self.tracers))
            .chain(scales(&self.particle_systems))
            .chain(scales(&self.screen_effects))
            .chain(screens)
            .chain(scales(&self.liquids))
            .chain(scales(&self.cheap_emitters))
            .chain(emitters)
            .chain(sounds)
            .filter(|(_, name)| !name.is_none())
    }
}

/// The object's own origin, whatever the name.
const ORIGIN: MarkerRule = MarkerRule { empty: MarkerFallback::Origin, missing: MarkerFallback::Origin, most: 1 };
/// The first marker of a name, or no place.
const MARKER: MarkerRule = MarkerRule { empty: MarkerFallback::None, missing: MarkerFallback::None, most: 1 };

/// Where an object's things find their markers.
struct Wearer<'a> {
    object: ObjectIndex,
    model: &'a ObjectModel,
    permutations: &'a [Option<u16>],
    game: GameId,
}

/// Whose markers the things of `object`, of `definition`, hang on: `object`
/// itself, or its parent for a weapon that is an `extension of parent`: a held
/// one hands its marker lookup to the unit that holds it (Halo 2 0x9CD070,
/// Halo 3 0x180343CCC, ODST 0x140ABC7F0), and its things read the unit's
/// functions.
fn wearer_of(objects: &LevelObjects, object: ObjectIndex, definition: &ObjectDefinition) -> Option<ObjectIndex> {
    let extends_parent = matches!(&definition.role, ObjectRole::Weapon(weapon) if weapon.extension_of_parent);
    let parent = objects.get(object)?.parent.filter(|_| extends_parent);
    Some(parent.unwrap_or(object))
}

impl<'a> Wearer<'a> {
    /// `object`, which draws `permutations`.
    fn new(objects: &'a LevelObjects, object: ObjectIndex, permutations: &'a [Option<u16>], without_model: &'a ObjectModel) -> Self {
        Self { object, model: objects.model_of(object).map_or(without_model, |model| &**model), permutations, game: objects.game }
    }

    fn find(&self, name: &str, rule: MarkerRule) -> Vec<MarkerAt> {
        self.model.find(self.object, name, self.permutations, &rule)
    }

    fn first(&self, name: &str, rule: MarkerRule) -> Option<MarkerAt> {
        self.find(name, rule).into_iter().next()
    }

    /// The rule of the wearer's game.
    fn rule(&self, use_: MarkerUse) -> MarkerRule {
        *MarkerRule::of(self.game, use_)
    }

    /// The places of an attachment. From Halo 3 on `root` is node 0 and never
    /// a marker of that name (lens flares: Halo 3 0x14085F990, ODST
    /// 0x1408D4820, Reach 0x140BDC940, Halo 4 0x140C9B000, Halo 2 Anniversary
    /// 0x140C9E280); in Halo CE and Halo 2 it is a name like any other.
    fn attached(&self, name: &str, use_: MarkerUse) -> Vec<MarkerAt> {
        let root_is_node_zero = match self.game {
            GameId::HaloCe | GameId::Halo2 | GameId::HaloCeSpeartest => false,
            GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::Halo2Amp
            | GameId::CampaignEvolved
            | GameId::Halo5 => true,
        };
        let name = if root_is_node_zero && is_root(name) { "" } else { name };
        self.find(name, self.rule(use_))
    }

    /// The places of a light or a cheap light. From Reach on an empty name
    /// asks for `root`, which is a marker of that name where the model has
    /// one, else node 0 (`light_new_attached`, Reach 360 0x82B45B00).
    fn lights(&self, name: &str) -> Vec<MarkerAt> {
        let empty_is_root = match self.game {
            GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst => false,
            GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => true,
        };
        let rule = self.rule(MarkerUse::Light);
        if !empty_is_root || !(name.is_empty() || is_root(name)) {
            return self.find(name, rule);
        }
        let marker = self.find("root", rule);
        if marker.is_empty() { self.find("", rule) } else { marker }
    }
}

fn is_root(name: &str) -> bool {
    name.eq_ignore_ascii_case("root")
}

/// What an entry has beside its definition and its place.
#[derive(Clone, Copy)]
struct Hanger {
    scales: Scales,
    change_color: Option<u8>,
    source: CarriedSource,
    policy: AttachmentPolicy,
}

impl Hanger {
    fn attachment(attachment: &ObjectAttachment) -> Self {
        Self {
            scales: Scales { primary: attachment.primary_scale, secondary: attachment.secondary_scale },
            change_color: attachment.change_color,
            source: CarriedSource::Attachment { index: attachment.index },
            policy: attachment.policy,
        }
    }

    fn widget(index: u16) -> Self {
        Self {
            scales: Scales { primary: FunctionName::NONE, secondary: FunctionName::NONE },
            change_color: None,
            source: CarriedSource::Widget { index },
            policy: AttachmentPolicy::default(),
        }
    }

    fn at<D>(self, definition: &Arc<D>, at: MarkerAt) -> Carried<D> {
        let Self { scales, change_color, source, policy } = self;
        Carried { definition: Arc::clone(definition), at, scales, change_color, source, policy }
    }

    fn each<D>(self, definition: &Arc<D>, places: Vec<MarkerAt>) -> impl Iterator<Item = Carried<D>> {
        places.into_iter().map(move |at| self.at(definition, at))
    }

    fn place_effect(self, definition: &Arc<EffectDefinition>, wearer: &Wearer<'_>, name: &str, out: &mut Vec<Carried<EffectDefinition>>) {
        out.extend(wearer.first(name, ORIGIN).map(|at| self.at(definition, at)));
    }
}

/// What the definitions of a world's objects hang on them, each read once
/// with every tag it names: where a marker lies and which of them an object's
/// permutations draw is all that differs between its objects, and between
/// one permutation and another.
#[derive(Clone, Default)]
pub struct CarriedDefinitions {
    /// By the address of the definition each was read for, which it holds.
    read: BTreeMap<usize, Arc<DefinitionThings>>,
}

impl fmt::Debug for CarriedDefinitions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CarriedDefinitions").field("read", &self.read.len()).finish()
    }
}

/// Every definition of a kind that objects can hang on themselves, placed now
/// or not: one on a marker of a permutation the load doesn't draw shows once
/// that permutation is picked, and is drawn with what the load made for it.
/// A definition comes once for each object definition that hangs it.
#[derive(Debug, Default)]
pub struct Hangable {
    pub lights: Vec<Arc<LightDefinition>>,
    pub cheap_lights: Vec<Arc<CheapLightDefinition>>,
    pub flares: Vec<Arc<LensFlareDefinition>>,
    pub trails: Vec<Arc<TrailDefinition>>,
    pub volumes: Vec<Arc<LightVolumeDefinition>>,
    pub tracers: Vec<Arc<TracerDefinition>>,
    pub particle_systems: Vec<Arc<CeParticleSystemDefinition>>,
    pub screen_effects: Vec<Arc<ScreenEffectDefinition>>,
    pub cheap_emitters: Vec<Arc<CheapEmitterDefinition>>,
    pub liquids: Vec<Arc<LiquidDefinition>>,
    pub leaves: Vec<Arc<LeavesDefinition>>,
    pub antennas: Vec<Arc<AntennaDefinition>>,
    pub widgets: Vec<Arc<WidgetDefinition>>,
}

impl CarriedDefinitions {
    fn read(&mut self, definition: &Arc<ObjectDefinition>, game: GameId, tags: &Tags) -> &DefinitionThings {
        let read = self.read.entry(Arc::as_ptr(definition) as usize);
        read.or_insert_with(|| Arc::new(DefinitionThings::read(definition, game, tags)))
    }

    /// `other`'s too; where both read a definition, `other`'s.
    pub fn extend(&mut self, other: &Self) {
        self.read.extend(other.read.iter().map(|(at, things)| (*at, Arc::clone(things))));
    }

    /// What the objects whose things hang on one of `wearers` carry when each
    /// wearer draws the permutations `drawn` gives it, in the order
    /// [`CarriedThings::of`] has them: a held weapon that extends its holder is
    /// among them. A sky object isn't, nor an object of a definition not read
    /// here. A marker is found under the permutations the object draws, as the
    /// game finds it each time it asks (Halo 3 Sapien: the lens flares of an
    /// object's attachments look theirs up as they are drawn, 0x14085F990, by
    /// 0x140944640, which reads the object's current region permutations).
    pub fn place_on<'a>(
        &self,
        objects: &'a LevelObjects,
        wearers: &[ObjectIndex],
        drawn: impl Fn(ObjectIndex) -> Option<&'a [Option<u16>]>,
    ) -> CarriedThings {
        let without_model = ObjectModel::default();
        let mut things = CarriedThings::default();
        for (index, object) in objects.iter() {
            if matches!(object.origin, ObjectOrigin::Sky { .. }) {
                continue;
            }
            let Some(definition) = objects.definition_of(index) else { continue };
            let Some(read) = self.read.get(&(Arc::as_ptr(definition) as usize)) else { continue };
            let Some(worn) = wearer_of(objects, index, definition).filter(|worn| wearers.contains(worn)) else { continue };
            let Some(permutations) = drawn(worn) else { continue };
            read.place(&Wearer::new(objects, worn, permutations, &without_model), &mut things);
        }
        things
    }

    /// Every definition these objects can hang on themselves (the type's doc).
    pub fn hangable(&self) -> Hangable {
        let mut out = Hangable::default();
        for things in self.read.values() {
            for (_, hung) in &things.attached {
                match hung {
                    Hung::Light(light) => {
                        out.lights.push(Arc::clone(&light.first));
                        out.lights.extend(light.further.iter().chain(&light.without_marker).cloned());
                        out.volumes.extend(light.volume.iter().cloned());
                    }
                    Hung::CheapLight(light) => out.cheap_lights.push(Arc::clone(light)),
                    Hung::Flare(flare) => out.flares.push(Arc::clone(flare)),
                    Hung::Trail(trail) => out.trails.push(Arc::clone(trail)),
                    Hung::Volume(volume) => out.volumes.push(Arc::clone(volume)),
                    Hung::Tracer(tracer) => out.tracers.push(Arc::clone(tracer)),
                    Hung::ParticleSystem(system) => out.particle_systems.push(Arc::clone(system)),
                    Hung::ScreenEffect(screen) => out.screen_effects.push(Arc::clone(screen)),
                    Hung::CheapEmitter(emitter) => out.cheap_emitters.push(Arc::clone(emitter)),
                    Hung::Widget(widget) => out.widgets.push(Arc::clone(widget)),
                    // An effect is started whatever its marker; a sound isn't
                    // drawn.
                    Hung::Effect(_) | Hung::Sound => {}
                }
            }
            if wears_widgets(things.game, things.definition.kind) {
                out.antennas.extend(things.definition.antennas.iter().cloned());
                out.widgets.extend(things.definition.widgets.iter().cloned());
                out.liquids.extend(things.liquids.iter().map(|liquid| Arc::clone(&liquid.definition)));
                out.leaves.extend(things.leaves.iter().map(|system| Arc::clone(&system.definition)));
            }
        }
        out
    }
}

/// What one definition hangs on each of its objects.
struct DefinitionThings {
    definition: Arc<ObjectDefinition>,
    game: GameId,
    /// By position in the definition's `attachments`.
    attached: Vec<(usize, Hung)>,
    liquids: Vec<HungWidget<LiquidDefinition>>,
    leaves: Vec<HungWidget<LeavesDefinition>>,
}

/// The tag of one attachment. A group without an arm hangs nothing we draw or
/// play (Halo CE `mgs2`, Halo 2 `tdtl`, Halo 4 `egfd` and `decs`).
enum Hung {
    Light(HungLight),
    CheapLight(Arc<CheapLightDefinition>),
    Flare(Arc<LensFlareDefinition>),
    Effect(Arc<EffectDefinition>),
    Trail(Arc<TrailDefinition>),
    Volume(Arc<LightVolumeDefinition>),
    Tracer(Arc<TracerDefinition>),
    ParticleSystem(Arc<CeParticleSystemDefinition>),
    ScreenEffect(Arc<ScreenEffectDefinition>),
    /// The 1999 Halo CE: an effect that repeats, a contrail or a particle
    /// system.
    Widget(Arc<WidgetDefinition>),
    CheapEmitter(Arc<CheapEmitterDefinition>),
    Sound,
}

impl Hung {
    fn read(attachment: &ObjectAttachment, tags: &Tags) -> Option<Self> {
        let tag = &attachment.tag;
        match attachment.speartest {
            // A light is seen by its flare alone.
            Some(SpeartestAttachment::Light(light)) => {
                let flare: Arc<LensFlareDefinition> = form(tag, tags)?;
                return Some(Self::Flare(Arc::new(LensFlareDefinition { attached: Some(light), ..(*flare).clone() })));
            }
            Some(SpeartestAttachment::Effect(rhythm)) => {
                let WidgetDefinition::Emitter(effect) = &*form::<WidgetDefinition>(tag, tags)? else { return None };
                let effect = SpeartestEmitter { rhythm: Some(rhythm), ..effect.clone() };
                return Some(Self::Widget(Arc::new(WidgetDefinition::Emitter(effect))));
            }
            Some(SpeartestAttachment::Scaled { rhythm, scale }) => {
                let attached = Some(AttachedEffect { marker: attachment.marker.clone(), rhythm, scale });
                let mut widget = (*form::<WidgetDefinition>(tag, tags)?).clone();
                match &mut widget {
                    WidgetDefinition::Contrail(contrail) => contrail.attached = attached,
                    WidgetDefinition::ParticleSystem(system) => system.attached = attached,
                    _ => return None,
                }
                return Some(Self::Widget(Arc::new(widget)));
            }
            None => {}
        }
        Some(match &tag.group?.to_be_bytes() {
            b"ligh" => Self::Light(HungLight::read(tag, tags)?),
            b"gldf" => Self::CheapLight(form(tag, tags)?),
            b"lens" => Self::Flare(form(tag, tags)?),
            b"effe" => Self::Effect(form(tag, tags)?),
            b"cont" | b"cntl" | b"beam" => Self::Trail(form(tag, tags)?),
            b"MGS2" | b"ltvl" => Self::Volume(form(tag, tags)?),
            b"trac" => Self::Tracer(form(tag, tags)?),
            b"pctl" => Self::ParticleSystem(form(tag, tags)?),
            b"sefc" => Self::ScreenEffect(form(tag, tags)?),
            b"cpem" => Self::CheapEmitter(form(tag, tags)?),
            b"lsnd" => Self::Sound,
            _ => return None,
        })
    }
}

/// The finished definition of `tag`; what would not read is noted.
fn form<T: RuntimeTag<Params = ()>>(tag: &TagReference, tags: &Tags) -> Option<Arc<T>> {
    tags.noted(tags.runtime::<T>(tag, &()))
}

/// An attached light, by the marker it hangs on.
struct HungLight {
    /// At the first marker.
    first: Arc<LightDefinition>,
    /// At each further one.
    further: Option<Arc<LightDefinition>>,
    /// At the object's origin when the name finds no marker.
    without_marker: Option<Arc<LightDefinition>>,
    /// Halo 2: the light's own `light volume`.
    volume: Option<Arc<LightVolumeDefinition>>,
    /// The light's own `always on for weapon`.
    always_on_for_weapon: bool,
}

impl HungLight {
    fn read(tag: &TagReference, tags: &Tags) -> Option<Self> {
        let first: Arc<LightDefinition> = form(tag, tags)?;
        let one_each = |always_on_for_weapon: bool, volume: Option<Arc<LightVolumeDefinition>>| Self {
            further: Some(Arc::clone(&first)),
            without_marker: None,
            volume,
            always_on_for_weapon,
            first: Arc::clone(&first),
        };
        match &*first {
            LightDefinition::Halo1(_) => Self::halo1(&first),
            LightDefinition::Halo2(_) => Some(one_each(false, light_volume_of(tag, tags))),
            LightDefinition::Halo3(_) => Some(one_each(false, None)),
            LightDefinition::Reach(light) => Some(one_each(light.always_on_for_weapon, None)),
            LightDefinition::Halo4(light) => Some(one_each(light.always_on_for_weapon, None)),
        }
    }

    /// Halo CE makes one dynamic light an attachment and puts it at the first
    /// slot of its marker lookup whatever the count
    /// (`light_reconnect_to_map`), which holds the object's origin when no
    /// marker was found; the lens flare is drawn at every marker that was
    /// found (`lights_preprocess_scene`). So the further markers carry the
    /// flare without the light, and the origin the light without the flare.
    fn halo1(first: &Arc<LightDefinition>) -> Option<Self> {
        let LightDefinition::Halo1(light) = &**first else { return None };
        let whole = || Some(Arc::clone(first));
        let (further, without_marker) = match (light.dynamic, light.flare.is_some()) {
            (false, false) => return None,
            (false, true) => (whole(), None),
            (true, false) => (None, whole()),
            (true, true) => {
                let (mut flare_alone, mut light_alone) = (light.clone(), light.clone());
                flare_alone.dynamic = false;
                light_alone.flare = None;
                (Some(Arc::new(LightDefinition::Halo1(flare_alone))), Some(Arc::new(LightDefinition::Halo1(light_alone))))
            }
        };
        Some(Self { first: Arc::clone(first), further, without_marker, volume: None, always_on_for_weapon: false })
    }

    fn place(&self, name: &str, wearer: &Wearer<'_>, hanger: Hanger, things: &mut CarriedThings) {
        let policy = AttachmentPolicy { always_on_for_weapon: self.always_on_for_weapon, ..hanger.policy };
        let hanger = Hanger { policy, ..hanger };
        let places = wearer.lights(name);
        let Some((first, further)) = places.split_first() else {
            if let (Some(light), Some(at)) = (&self.without_marker, wearer.first("", ORIGIN)) {
                things.lights.push(hanger.at(light, at));
            }
            return;
        };
        things.lights.push(hanger.at(&self.first, *first));
        if let Some(light) = &self.further {
            things.lights.extend(further.iter().map(|at| hanger.at(light, *at)));
        }
        if let Some(volume) = &self.volume {
            // At the light: scale 1 whatever its marker's, and white.
            let at = MarkerAt { local: without_scale(first.local), ..*first };
            things.volumes.push(Hanger { change_color: None, ..hanger }.at(volume, at));
        }
    }
}

/// The `light volume` a Halo 2 `light` brings itself, which
/// `light_submit_lens_flares` (tag_test 0x8EC8C0) submits for every light that
/// is on, as bright as the light's scale. `None` too for a light that never is
/// in a third person view: nothing sets the bit `sub_8ED2A0` turns it on by.
fn light_volume_of(light: &TagReference, tags: &Tags) -> Option<Arc<LightVolumeDefinition>> {
    let tag = tags.noted(tags.tag(light))?;
    let root = tag.root();
    let never_on = root.has_flag("flags", "no illumination")
        || root.has_flag("flags", "only render in first person")
        || root.option("default lightmap setting") == "lightmaps only";
    if never_on {
        return None;
    }
    tags.noted(tags.runtime::<LightVolumeDefinition>(root.reference("light volume")?, &()))
}

/// `local` with its three axes at unit length.
fn without_scale(local: [f32; 12]) -> [f32; 12] {
    let mut unscaled = local;
    for axis in unscaled[..9].as_chunks_mut::<3>().0 {
        *axis = unit_or_unchanged(*axis);
    }
    unscaled
}

impl DefinitionThings {
    fn read(definition: &Arc<ObjectDefinition>, game: GameId, tags: &Tags) -> Self {
        let attached: Vec<_> =
            definition.attachments.iter().enumerate().filter_map(|(at, attachment)| Some((at, Hung::read(attachment, tags)?))).collect();
        let (mut liquids, mut leaves) = (Vec::new(), Vec::new());
        // The groups `widgets` allows in these games; the definition holds
        // every other kind.
        let other_widgets = match game {
            GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst => tags.noted(tags.runtime::<OtherWidgets>(&definition.tag, &())),
            GameId::HaloCe | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        };
        if let Some(other) = other_widgets {
            for widget in &other.liquids {
                let Some(liquid) = form::<LiquidDefinition>(&widget.tag, tags) else { continue };
                // Without an effect that runs it, it stays at scale 0.
                let Some(scale) = driver_of(&definition.attachments, &attached, &liquid) else { continue };
                liquids.push(HungWidget {
                    definition: liquid,
                    marker: widget.marker.clone(),
                    hanger: Hanger { scales: Scales { primary: scale, secondary: FunctionName::NONE }, ..Hanger::widget(widget.index) },
                });
            }
            for widget in &other.leaves {
                let Some(system) = form::<LeavesDefinition>(&widget.tag, tags) else { continue };
                leaves.push(HungWidget { definition: system, marker: widget.marker.clone(), hanger: Hanger::widget(widget.index) });
            }
        }
        Self { definition: Arc::clone(definition), game, attached, liquids, leaves }
    }

    fn place(&self, wearer: &Wearer<'_>, things: &mut CarriedThings) {
        for (at, hung) in &self.attached {
            let Some(attachment) = self.definition.attachments.get(*at) else { continue };
            let (name, hanger) = (attachment.marker.as_str(), Hanger::attachment(attachment));
            let each = |use_: MarkerUse| wearer.attached(name, use_);
            match hung {
                Hung::Light(light) => light.place(name, wearer, hanger, things),
                Hung::CheapLight(light) => things.cheap_lights.extend(hanger.each(light, wearer.lights(name))),
                Hung::Flare(flare) => things.flares.extend(hanger.each(flare, each(MarkerUse::Flare))),
                Hung::Effect(effect) => hanger.place_effect(effect, wearer, name, &mut things.effects),
                Hung::Trail(trail) => things.trails.extend(hanger.each(trail, each(MarkerUse::Trail))),
                // The submit that draws an object's flares draws its volumes.
                Hung::Volume(volume) => things.volumes.extend(hanger.each(volume, each(MarkerUse::Flare))),
                Hung::Tracer(tracer) => things.tracers.extend(hanger.each(tracer, each(MarkerUse::Particles))),
                Hung::ParticleSystem(system) => things.particle_systems.extend(hanger.each(system, each(MarkerUse::Particles))),
                Hung::ScreenEffect(screen) => things.screen_effects.extend(hanger.each(screen, each(MarkerUse::Particles))),
                Hung::CheapEmitter(emitter) => things.cheap_emitters.extend(hanger.each(emitter, each(MarkerUse::Particles))),
                Hung::Widget(widget) => things.widgets.extend(widget_place(widget, wearer).map(|at| hanger.at(widget, at))),
                Hung::Sound => {
                    let Hanger { scales, source, policy, .. } = hanger;
                    let at = wearer.first(name, wearer.rule(MarkerUse::Sound));
                    things.sounds.extend(at.map(|at| CarriedSound { tag: attachment.tag.clone(), at, scales, source, policy }));
                }
            }
        }
        if wears_widgets(wearer.game, self.definition.kind) {
            self.place_widgets(wearer, things);
        }
    }

    fn place_widgets(&self, wearer: &Wearer<'_>, things: &mut CarriedThings) {
        for (index, antenna) in (0..).zip(&self.definition.antennas) {
            let at = wearer.first(&antenna.marker, wearer.rule(MarkerUse::Antenna));
            things.antennas.extend(at.map(|at| Hanger::widget(index).at(antenna, at)));
        }
        place_cloths(&self.definition, wearer, things);
        for (index, widget) in (0..).zip(&self.definition.widgets) {
            things.widgets.extend(widget_place(widget, wearer).map(|at| Hanger::widget(index).at(widget, at)));
        }
        for liquid in &self.liquids {
            // `object_get_markers_by_string_id` for one.
            let at = wearer.first(&liquid.marker, wearer.rule(MarkerUse::Flare));
            things.liquids.extend(at.map(|at| liquid.hanger.at(&liquid.definition, at)));
        }
        for system in &self.leaves {
            // Without its marker it blows round the middle of the object, as
            // `object_get_bounding_sphere` has it.
            let middle = || {
                let origin = wearer.first("", ORIGIN)?;
                Some(MarkerAt { local: compose(&origin.local, &translation(self.definition.bounds.center)), ..origin })
            };
            let at = wearer.first(&system.marker, MARKER).or_else(middle);
            things.leaves.extend(at.map(|at| system.hanger.at(&system.definition, at)));
        }
    }
}

/// The sheets of `definition`, each on the first of its markers that the
/// wearer's permutations draw; a sheet without one is not made (Halo 3 Sapien
/// `cloth_new` 0x1409E3210 drops it when 0x1409E3880 finds none).
fn place_cloths(definition: &ObjectDefinition, wearer: &Wearer<'_>, things: &mut CarriedThings) {
    for (index, cloth) in (0..).zip(&definition.cloths) {
        // A Halo CE flag names its markers down the pole.
        let top = cloth.flag.as_ref().and_then(|flag| flag.attachments.first());
        let marker = top.map_or(&cloth.attach_marker, |(_, marker)| marker);
        let at = wearer.first(marker, wearer.rule(MarkerUse::Cloth));
        things.cloths.extend(at.map(|at| Hanger::widget(index).at(cloth, at)));
    }
}

/// `object_create_attachments` makes every object its widgets but, from Halo 3
/// on, a projectile (Ares `objects/widgets/widgets.cpp`, `widgets_new`).
fn wears_widgets(game: GameId, kind: ObjectType) -> bool {
    match game {
        GameId::HaloCe | GameId::Halo2 | GameId::HaloCeSpeartest => true,
        GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::Halo2Amp
        | GameId::CampaignEvolved
        | GameId::Halo5 => kind != ObjectType::Projectile,
    }
}

/// Where a Halo CE widget hangs. A glow and a light volume stand at the
/// object's origin when their marker is missing; a lightning isn't made
/// without its first one.
fn widget_place(widget: &WidgetDefinition, wearer: &Wearer<'_>) -> Option<MarkerAt> {
    match widget {
        // Finds its own markers.
        // They find their own markers.
        WidgetDefinition::Emitter(_) | WidgetDefinition::Contrail(_) | WidgetDefinition::ParticleSystem(_) => wearer.first("", ORIGIN),
        WidgetDefinition::Glow(glow) => wearer.first(&glow.marker, ORIGIN),
        WidgetDefinition::LightVolume(volume) => wearer.first(&volume.marker, ORIGIN),
        WidgetDefinition::Lightning(lightning) => match lightning.markers.first()?.marker.as_str() {
            "" => wearer.first("", ORIGIN),
            marker => wearer.first(marker, MARKER),
        },
    }
}

/// The primary scale of the first attachment whose effect has a part of
/// `liquid`: a `standard` liquid starts at nothing until that effect's
/// `liquid_set_scale`.
fn driver_of(attachments: &[ObjectAttachment], attached: &[(usize, Hung)], liquid: &Arc<LiquidDefinition>) -> Option<FunctionName> {
    attached.iter().find_map(|(at, hung)| {
        let Hung::Effect(effect) = hung else { return None };
        let mut parts = effect.events.iter().flat_map(|event| &event.parts);
        // One tag is one form, so the part holds the very `Arc`.
        let runs_it = parts.any(|part| matches!(&part.kind, EffectPartKind::Liquid(run) if Arc::ptr_eq(run, liquid)));
        attachments.get(*at).filter(|_| runs_it).map(|attachment| attachment.primary_scale)
    })
}

/// A widget whose definition doesn't say which marker it hangs on.
struct HungWidget<D> {
    definition: Arc<D>,
    marker: String,
    hanger: Hanger,
}

/// The entries of an object's `widgets` that `ObjectDefinition` has no list
/// for: Halo 2's liquids, the leaf systems of Halo 3 and ODST.
#[derive(Default, PartialEq)]
struct OtherWidgets {
    liquids: Vec<OtherWidget>,
    leaves: Vec<OtherWidget>,
}

#[derive(PartialEq)]
struct OtherWidget {
    /// In the `widgets` block.
    index: u16,
    tag: TagReference,
    /// The marker its own tag names.
    marker: String,
}

impl RuntimeTag for OtherWidgets {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &Self::Params) -> Result<Self, TagLoadError> {
        let object = cx.own()?;
        let mut found = Self::default();
        let Some(holder) = object.root().holder_of("widgets") else { return Ok(found) };
        for (index, element) in (0..).zip(holder.elements("widgets")) {
            let Some(at) = element.reference("type") else { continue };
            let (list, marker_field) = match &at.group.to_be_bytes() {
                b"tdtl" => (&mut found.liquids, "attachment marker name"),
                b"lswd" => (&mut found.leaves, "marker attach name"),
                _ => continue,
            };
            let Some(tag) = cx.noted(cx.tag(at)) else { continue };
            let root = tag.root();
            // Of the liquid types only `standard` shows, and a leaf system
            // without a sprite plate has nothing to draw.
            let shows = match &at.group.to_be_bytes() {
                b"tdtl" => root.option("type") == "standard",
                _ => root.reference("bitmap sprite plate").is_some(),
            };
            if shows {
                let tag = TagReference { group: Some(at.group), path: at.name.to_owned() };
                list.push(OtherWidget { index, tag, marker: root.string_id(marker_field).to_owned() });
            }
        }
        Ok(found)
    }

    fn heap_bytes(&self) -> usize {
        let widgets = self.liquids.iter().chain(&self.leaves);
        widgets.map(|widget| size_of::<OtherWidget>() + widget.tag.path.capacity() + widget.marker.capacity()).sum()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::object_definitions::ModelMarker;
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

    fn model(names: &[&str]) -> ObjectModel {
        let marker = |name: &&str| ModelMarker {
            group: (*name).to_owned(),
            region: None,
            permutation: None,
            node: 4,
            frame: IDENTITY_TRANSFORM,
            local: IDENTITY_TRANSFORM,
        };
        ObjectModel { markers: names.iter().map(marker).collect(), ..Default::default() }
    }

    fn wearer(model: &ObjectModel, game: GameId) -> Wearer<'_> {
        Wearer { object: ObjectIndex(0), model, permutations: &[], game }
    }

    fn markers(places: &[MarkerAt]) -> Vec<Option<u16>> {
        places.iter().map(|at| at.marker).collect()
    }

    /// A light of Reach and later asks for `root` when it names no marker, and
    /// takes a marker so called before node 0; at most 8 of a name.
    #[test]
    fn a_reach_light_takes_its_models_root_marker_first() {
        let (with, without) = (model(&["root", "lamp"]), model(&["lamp"; 12]));
        for game in [GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            for name in ["", "root", "Root"] {
                assert_eq!(markers(&wearer(&with, game).lights(name)), [Some(0)], "{game:?} {name}");
                assert_eq!(markers(&wearer(&without, game).lights(name)), [None], "{game:?} {name}");
            }
            assert_eq!(wearer(&without, game).lights("lamp").len(), 8, "{game:?}");
            assert!(wearer(&with, game).lights("exhaust").is_empty(), "{game:?}");
        }
    }

    /// A flare of Halo 3 and later on `root` sits at node 0 even where the
    /// model has a marker of that name; Halo 2 looks the name up.
    #[test]
    fn a_flare_on_root_sits_at_node_zero_from_halo_3_on() {
        let model = model(&["root"]);
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            assert_eq!(markers(&wearer(&model, game).attached("root", MarkerUse::Flare)), [None], "{game:?}");
        }
        assert_eq!(markers(&wearer(&model, GameId::Halo2).attached("root", MarkerUse::Flare)), [Some(0)]);
    }

    #[test]
    fn halo3_and_odst_require_named_light_and_flare_markers() {
        let model = model(&["lamp"; 18]);
        let without = ObjectModel::default();
        for game in [GameId::Halo3, GameId::Halo3Odst] {
            let light = wearer(&model, game);
            assert_eq!(markers(&light.lights("lamp")), [Some(0)]);
            assert_eq!(
                markers(&light.attached("lamp", MarkerUse::Flare)),
                (0u16..16).map(Some).collect::<Vec<_>>(),
            );
            for owner in [&model, &without] {
                let owner = wearer(owner, game);
                assert!(owner.lights("missing").is_empty());
                assert!(owner.attached("missing", MarkerUse::Flare).is_empty());
                assert_eq!(markers(&owner.lights("")), [None]);
                assert_eq!(markers(&owner.attached("", MarkerUse::Flare)), [None]);
                assert_eq!(markers(&owner.attached("missing", MarkerUse::Child)), [None]);
            }
        }
    }

    #[test]
    fn halo2_model_less_owners_can_carry_unnamed_lights_and_flares() {
        let without = ObjectModel::default();
        let owner = wearer(&without, GameId::Halo2);
        assert_eq!(markers(&owner.lights("")), [None]);
        assert_eq!(markers(&owner.attached("", MarkerUse::Flare)), [None]);
        assert!(owner.lights("missing").is_empty());
        assert!(owner.attached("missing", MarkerUse::Flare).is_empty());
    }

    #[test]
    #[ignore = "needs Halo 4 and Halo 2 Anniversary editing kits"]
    fn bsp_default_skies_start_their_authored_flare_effects_on_sky_objects() {
        use crate::animations::clip_poses::ObjectClips;
        use crate::effects::effects::started::{EffectHost, StartedEffects};
        use crate::game::world_clock::WorldClock;
        use crate::objects::object_states::{ObjectMoment, ObjectStates};
        use crate::scenario::scenario_constants::BspMask;
        use crate::scenario::scenario_zone_state::{LevelInputs, LoadedLevel};
        use crate::tag_files::test_kits;

        let fixtures: [(GameId, &str, &[&str]); 2] = [
            (
                GameId::Halo4,
                r"levels\multi\ca_tower\ca_tower",
                &[r"levels\multi\ca_tower\fx\ca_tower_sun_01a", r"levels\multi\ca_tower\fx\ca_tower_sun_02a"],
            ),
            (
                GameId::Halo2Amp,
                r"levels\sway\ca_zanzibar\ca_zanzibar",
                &[r"levels\sway\ca_zanzibar\fx\zanz_sunflare"],
            ),
        ];
        for (game, scenario, flare_paths) in fixtures {
            let Some(kit) = test_kits::kit(game) else { continue };
            let tags = kit.tags();
            let inputs = LevelInputs { scenario, selection: None, creation: Default::default(), previous: None, threads: 1 };
            let level = LoadedLevel::load(&tags, &inputs).expect("the sky's level loads");
            let sky_rows: Vec<_> = level.objects.iter().filter_map(|(index, object)| {
                matches!(object.origin, ObjectOrigin::Sky { .. }).then_some(index)
            }).collect();
            let carried = CarriedThings::of(&level.objects, &sky_rows, &tags);
            let mut started = StartedEffects::new(&level.objects, &carried, &[], &tags);
            let mut states = ObjectStates::new(Arc::clone(&level.objects), &ObjectClips::new(&tags));
            let mut clock = WorldClock::for_game(game);
            let step = clock.accept_frame(1.0 / f64::from(clock.tick_rate()));
            let moment = ObjectMoment { time: clock.seconds(), dt: step.seconds() as f32, step, eyes: &[] };
            states.step(&moment);
            started.step(&states, &moment);
            for path in flare_paths {
                let matching: Vec<_> = started.iter().filter(|run| {
                    run.definition.events.iter().flat_map(|event| &event.parts).any(|part| {
                        matches!(&part.kind, EffectPartKind::Flare(flare) if flare.tag.path == *path)
                    })
                }).collect();
                assert_eq!(matching.len(), 1, "{path}");
                let run = matching[0];
                let EffectHost::Object(at) = &run.host else { panic!("{path} has no object host") };
                assert_eq!(run.owner, Some(at.object));
                assert_eq!(run.placed, None);
                assert!(sky_rows.contains(&at.object));
            }
            assert!(carried.flares.is_empty(), "direct sky flares use the level list");

            let mut inactive = (*level.objects).clone();
            for sky in &sky_rows {
                inactive.objects[sky.at()].bsps = BspMask::EMPTY;
            }
            assert!(CarriedThings::of(&inactive, &sky_rows, &tags).effects.is_empty());
        }
    }

    /// Halo 2's own volume of a light has scale 1, whatever its marker's.
    #[test]
    fn a_lights_own_volume_drops_the_markers_scale() {
        let scaled = [2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 5.0, 6.0, 7.0];
        assert_eq!(without_scale(scaled), translation([5.0, 6.0, 7.0]));
    }

    /// Without game shaders a world carries its sheets alone, read from the
    /// definitions: each kit flag's sheets as the whole read places them.
    #[test]
    fn the_sheets_alone_are_placed_as_the_whole_read_places_them() {
        use crate::objects::object_placement::{ObjectPicks, opened_object};
        use crate::tag_files::test_kits;
        for (game, path) in [
            (GameId::HaloCe, r"weapons\flag\flag"),
            (GameId::Halo2, r"objects\weapons\multiplayer\flag\flag"),
            (GameId::Halo3, r"objects\weapons\multiplayer\flag\flag"),
            (GameId::HaloReach, r"objects\weapons\multiplayer\flag\flag"),
        ] {
            let Some(kit) = test_kits::kit(game) else { continue };
            let tags = kit.tags();
            let tag = TagReference { group: Some(u32::from_be_bytes(*b"weap")), path: path.to_owned() };
            let objects = opened_object(&tag, &ObjectPicks::default(), &tags).unwrap_or_else(|error| panic!("{game:?}: {error}"));
            let whole = carried(&objects, &tags);
            let alone = CarriedThings::cloths_of(&objects);
            assert!(!alone.cloths.is_empty(), "{game:?}: no sheet");
            assert_eq!(alone.cloths.len(), whole.cloths.len(), "{game:?}");
            for (alone, whole) in alone.cloths.iter().zip(&whole.cloths) {
                assert!(Arc::ptr_eq(&alone.definition, &whole.definition), "{game:?}");
                assert_eq!((alone.at, alone.source), (whole.at, whole.source), "{game:?}");
            }
            assert!(alone.lights.is_empty() && alone.effects.is_empty() && alone.antennas.is_empty(), "{game:?}: more than sheets");
        }
    }
}
