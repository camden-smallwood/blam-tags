//! The particle system of an object's attachment in the 1999 Halo CE
//! ("Speartest"): the later game's types, states and sprites
//! (`particle_systems_halo1`), stepped a tick at a time, with a particle's
//! physics in its type and the two kinds of state.
//!
//! Read from `blambeta.exe`: the load steps (0x41B3E0, 0x41B430), a new system
//! (0x41B550), its new particles (0x41B760, and 0x41CB20, 0x41CED0, 0x41D000 for
//! the three physics), its tick (0x41BB80), a particle's (0x41CB60) and the draw
//! (0x41C410). Times are kept in ticks and rates by the tick, as the load steps
//! leave them. A preview has no water, no ground and nothing with a velocity of
//! its own.

use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::bitmap::{BitmapHeader, speartest_sprite_scale};
use blam_tags::math::real_math::{plus, scaled};
use blam_tags_definitions::runtime::TagReference;

use super::{AttachedEffect, SpriteAt, blended, speartest_blend};
use crate::bitmaps::bitmap_group_halo1::{CeSpriteSheet, read_sheet_layout};
use crate::effects::classic_effects::{CeSprite, CeSpriteLook, Screen};
use crate::effects::particle_systems_halo1::draw::{SpritesOf, type_sprites};
use crate::effects::particle_systems_halo1::sim::{
    PsParticle, RunningType, StateList, StateRun, advance_state, jet, randomize, share_left,
};
use crate::effects::particle_systems_halo1::{
    CeParticleState, CreationPhysics, ParticleType, ParticleTypeFlags, ParticleVariables, TypeState, TypeVariables,
};
use crate::math::random_math_halo1::CeRandom;
use crate::objects::flags_halo1::SPEARTEST_GRAVITY as GRAVITY;
use crate::objects::object_placement::ObjectIndex;
use crate::tag_files::runtime_tag::BuildContext;

const TICKS: f32 = 30.0;
/// As the later game has for all of its systems. The kit's largest asks for 150.
const MOST_PARTICLES: usize = 512;
/// How many markers it asks its object for (0x41B550).
pub(super) const MOST_MARKERS: u8 = 8;

/// A `particle_system` tag, and the attachment that plays it.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeartestParticleSystem {
    /// The tag itself knows none and never plays.
    pub attached: Option<AttachedEffect>,
    types: Vec<SpeartestParticleType>,
    sheets: Vec<Arc<CeSpriteSheet>>,
}

#[derive(Debug, Clone, PartialEq)]
struct SpeartestParticleType {
    kind: ParticleType,
    motion: Motion,
    /// What each of the type's states multiplies [`Self::motion`] by.
    states: Vec<Motion>,
    /// And each of its particles'.
    particle_states: Vec<Motion>,
}

/// How the air moves a particle.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Motion {
    gravity: f32,
    air_friction: f32,
}

impl Motion {
    fn read(of: &TagStruct<'_>, ending: &str) -> Self {
        Self { gravity: of.real(&format!("gravity scale{ending}")), air_friction: of.real(&format!("air friction{ending}")) }
    }

    fn times(self, other: Self) -> Self {
        Self { gravity: self.gravity * other.gravity, air_friction: self.air_friction * other.air_friction }
    }

    /// `self` weighted by `weight`, `other` by the rest.
    fn mix(self, other: Self, weight: f32) -> Self {
        let mix = |a: f32, b: f32| a * weight + b * (1.0 - weight);
        Self { gravity: mix(self.gravity, other.gravity), air_friction: mix(self.air_friction, other.air_friction) }
    }

    /// Of a state, or of the two that something is between.
    fn now(states: &[Self], state: usize, next: Option<usize>, left: f32) -> Self {
        match next {
            Some(next) => states[state].mix(states[next], left),
            None => states[state],
        }
    }
}

/// The system in `root`. `None`: it has no type, or one without a state.
pub(super) fn read(cx: &BuildContext<'_>, root: &TagStruct<'_>) -> Option<SpeartestParticleSystem> {
    let mut sheets = Vec::new();
    let types: Vec<_> = root.elements("particle types").iter().map(|entry| read_type(cx, entry, &mut sheets)).collect();
    let usable = !types.is_empty() && types.iter().all(|kind| !kind.states.is_empty());
    usable.then_some(SpeartestParticleSystem { attached: None, types, sheets })
}

fn bounds(of: &TagStruct<'_>, name: &str, unit: f32) -> [f32; 2] {
    ["lower", "upper"].map(|side| of.real(&format!("{name} {side} bound")) * unit)
}

fn alpha_first(of: &TagStruct<'_>, name: &str) -> [f32; 4] {
    let [red, green, blue, alpha] = of.argb(name);
    [alpha, red, green, blue]
}

fn read_type(cx: &BuildContext<'_>, entry: &TagStruct<'_>, sheets: &mut Vec<Arc<CeSpriteSheet>>) -> SpeartestParticleType {
    let rotational = entry.option("complex sprite render modes") == "rotational";
    let constants = entry.elements("physics constants");
    let (states, particle_states) = (entry.elements("states"), entry.elements("particle states"));
    let multipliers = |states: &[TagStruct<'_>]| states.iter().map(|state| Motion::read(state, " multiplier")).collect();
    SpeartestParticleType {
        motion: Motion::read(entry, ""),
        states: multipliers(&states),
        particle_states: multipliers(&particle_states),
        kind: ParticleType {
            flags: ParticleTypeFlags::read(*entry),
            initial_count: entry.int("initial particle count") as i32,
            rotational,
            radius: entry.real("radius"),
            initial_physics: CreationPhysics::read(*entry),
            constants: std::array::from_fn(|at| constants.get(at).map_or(0.0, |constant| constant.real("k"))),
            states: states.iter().map(read_state).collect(),
            particle_states: particle_states.iter().map(|state| read_particle_state(cx, state, rotational, sheets)).collect(),
        },
    }
}

fn read_state(state: &TagStruct<'_>) -> TypeState {
    TypeState {
        duration: bounds(state, "duration", TICKS),
        transition: bounds(state, "transition time", TICKS),
        variables: TypeVariables {
            scale: state.real("scale multiplier"),
            animation: state.real("animation_rate_multiplier"),
            rotation: state.real("rotation rate multiplier"),
            color: alpha_first(state, "color multiplier"),
            radius: state.real("radius multiplier"),
            minimum: state.real("minimum particle count"),
            rate: state.real("particle creation rate") / TICKS,
        },
        creation_physics: CreationPhysics::read(*state),
    }
}

fn read_particle_state(cx: &BuildContext<'_>, state: &TagStruct<'_>, rotational: bool, sheets: &mut Vec<Arc<CeSpriteSheet>>) -> CeParticleState {
    let bitmap = state.reference("bitmaps").map(|at| TagReference { group: Some(at.group), path: at.name.to_owned() });
    let blend = speartest_blend(&state.read_enum_option("transfer mode").unwrap_or_default());
    if blend.is_none() {
        cx.note(format!("{}: a particle of its transfer mode is not shown", cx.key().name));
    }
    let sequence = state.int("sequence index") as i32;
    let sheet = bitmap.as_ref().filter(|_| blend.is_some()).and_then(|bitmap| {
        let at = match sheets.iter().position(|sheet| sheet.bitmap == *bitmap) {
            Some(at) => at,
            None => {
                sheets.push(Arc::new(read_sheet(cx, bitmap)?));
                sheets.len() - 1
            }
        };
        // A rotational one picks from the sequence that shows it end on.
        Some((u16::try_from(at).ok()?, sheets[at].count(sequence.saturating_add(i32::from(rotational)))))
    });
    CeParticleState {
        duration: bounds(state, "duration", TICKS),
        transition: bounds(state, "transition time", TICKS),
        sheet,
        sequence,
        scale: bounds(state, "scale", 1.0),
        animation_rate: bounds(state, "animation rate", TICKS.recip()),
        rotation_rate: bounds(state, "rotation rate", TICKS.recip()),
        colors: ["color 1", "color 2"].map(|name| alpha_first(state, name)),
        radius: state.real("radius multiplier"),
        physics: None,
        look: blended(bitmap.unwrap_or_default(), blend.unwrap_or_default(), state.has_flag("render flags", "clamped")),
    }
}

/// The sprites of `bitmap`, whose images are as large as a pixel of its form
/// makes them.
fn read_sheet(cx: &BuildContext<'_>, bitmap: &TagReference) -> Option<CeSpriteSheet> {
    let header = cx.noted(cx.runtime::<BitmapHeader>(bitmap, &()))?;
    let scale = speartest_sprite_scale(&cx.noted(cx.tag(bitmap))?.root()).unwrap_or(1.0);
    let (sizes, sequences) = read_sheet_layout(&header);
    let sizes: Vec<_> = sizes.into_iter().map(|size| size.map(|side| side * scale)).collect();
    Some(CeSpriteSheet { bitmap: bitmap.clone(), image_widths: sizes.iter().map(|size| size[0]).collect(), sizes, sequences, by_height: true })
}

impl SpeartestParticleSystem {
    pub(super) fn heap_bytes(&self) -> usize {
        self.types.iter().map(|kind| {
            size_of::<SpeartestParticleType>()
                + (kind.states.capacity() + kind.particle_states.capacity()) * size_of::<Motion>()
                + kind.kind.states.capacity() * size_of::<TypeState>()
                + kind.kind.particle_states.capacity() * size_of::<CeParticleState>()
        }).sum()
    }

    /// Of each of its particles' states that shows something.
    pub fn looks(&self) -> impl Iterator<Item = &Arc<CeSpriteLook>> {
        self.types.iter().flat_map(|kind| &kind.kind.particle_states).filter(|state| state.sheet.is_some()).map(|state| &state.look)
    }
}

/// The particles of one attachment.
#[derive(Debug, Clone, Default)]
pub(super) struct RunningParticleSystem {
    /// None before the first tick.
    types: Vec<RunningType>,
    made: u32,
}

impl RunningParticleSystem {
    pub(super) fn tick(&mut self, system: &SpeartestParticleSystem, markers: &[[f32; 12]], object: ObjectIndex, time: f64, random: &mut CeRandom) {
        let scale = system.attached.as_ref().and_then(|attached| attached.scale(object, time));
        let first = self.types.is_empty();
        if first {
            self.types = system.types.iter().map(|_| RunningType { forward: true, ..RunningType::default() }).collect();
        }
        let Self { types, made } = self;
        let mut room = MOST_PARTICLES.saturating_sub(types.iter().map(|run| run.particles.len()).sum());
        for (kind, run) in system.types.iter().zip(types).filter(|(kind, _)| !kind.kind.flags.disabled) {
            if first {
                let initial = kind.kind.initial_count;
                let count = match scale {
                    Some(scale) if kind.kind.flags.initial_count_scales => (initial as f32 * scale) as i32,
                    Some(_) => initial,
                    None => 0,
                };
                kind.make(run, count, kind.kind.initial_physics, markers, made, &mut room, random);
                let [least, most] = kind.kind.states[0].duration;
                run.length = random.range(least, most);
                (run.state, run.time_left) = (Some(0), run.length);
            }
            kind.tick(run, scale, markers, made, &mut room, random);
        }
    }

    pub(super) fn quads(&self, system: &SpeartestParticleSystem, screen: &Screen, sprite: &SpriteAt<'_>, out: &mut Vec<CeSprite>) {
        // A number of its own for each system, apart from the widgets'.
        let of = SpritesOf { run: u32::MAX - 1 - sprite.key.slot, slot: 0, object: sprite.object, lighting: [1.0; 3] };
        for (kind, run) in system.types.iter().zip(&self.types) {
            type_sprites(&kind.kind, run, &system.sheets, &of, screen, out);
        }
    }
}

impl SpeartestParticleType {
    /// `count` new particles, each at one of the markers.
    #[expect(clippy::too_many_arguments, reason = "what one creation reads and counts")]
    fn make(
        &self, run: &mut RunningType, count: i32, physics: CreationPhysics, markers: &[[f32; 12]], made: &mut u32, room: &mut usize, random: &mut CeRandom,
    ) {
        for _ in 0..count {
            if markers.is_empty() || *room == 0 {
                return;
            }
            let marker = markers[random.index(markers.len())];
            let rotation = random.range(0.0, std::f32::consts::TAU);
            let (place, forward) = ([marker[9], marker[10], marker[11]], [marker[0], marker[1], marker[2]]);
            let (position, velocity, axis) = match physics {
                CreationPhysics::Default => (place, [0.0; 3], [0.0; 3]),
                CreationPhysics::Explosion => explosion(self.kind.constants, place, random),
                CreationPhysics::Jet => jet(self.kind.constants, place, forward, [0.0; 3], random),
            };
            *room -= 1;
            run.particles.push_front(PsParticle {
                number: *made, forward: true, valid: true, state: None, transition: None, time_left: 0.0, length: 0.0, position, cluster: None,
                velocity, axis, rotation, sprite: -1.0, variables: ParticleVariables::default(), transition_variables: ParticleVariables::default(),
            });
            *made = made.wrapping_add(1);
        }
    }

    fn tick(&self, run: &mut RunningType, scale: Option<f32>, markers: &[[f32; 12]], made: &mut u32, room: &mut usize, random: &mut CeRandom) {
        let kind = &self.kind;
        run.time_left -= 1.0;
        let list = StateList {
            count: kind.states.len(),
            looping: kind.flags.type_states_loop,
            bounce: kind.flags.type_states_bounce,
            bounds: |at, leaving| if leaving { kind.states[at].transition } else { kind.states[at].duration },
        };
        let mut states = StateRun {
            state: &mut run.state, transition: &mut run.transition, forward: &mut run.forward, time_left: &mut run.time_left, length: &mut run.length,
        };
        advance_state(&mut states, &list, random, |_, _| {});
        let Some(state) = run.state else {
            run.particles.clear();
            return;
        };
        let left = share_left(run.time_left, run.length);
        run.variables = match run.transition {
            None => kind.states[state].variables,
            Some(next) => kind.states[state].variables.mix(&kind.states[next].variables, left),
        };
        if let Some(scale) = scale {
            let (flags, variables) = (&kind.flags, &mut run.variables);
            for (scales, value) in [
                (flags.minimum_count_scales, &mut variables.minimum),
                (flags.creation_rate_scales, &mut variables.rate),
                (flags.scale_scales, &mut variables.scale),
                (flags.animation_rate_scales, &mut variables.animation),
                (flags.rotation_rate_scales, &mut variables.rotation),
            ] {
                if scales {
                    *value *= scale;
                }
            }
            run.fractional += run.variables.rate;
            let count = run.fractional as i32;
            run.fractional -= count as f32;
            self.make(run, count, kind.states[state].creation_physics, markers, made, room, random);
            if (run.particles.len() as f32) < run.variables.minimum {
                run.time_left *= 0.3;
            }
        }
        let motion = self.motion.times(Motion::now(&self.states, state, run.transition, left));
        let multipliers = run.variables;
        run.particles.retain_mut(|particle| self.particle_tick(particle, &multipliers, motion, random));
    }

    /// `false`: it is over.
    fn particle_tick(&self, particle: &mut PsParticle, multipliers: &TypeVariables, motion: Motion, random: &mut CeRandom) -> bool {
        let states = &self.kind.particle_states;
        particle.time_left -= 1.0;
        if particle.state.is_none() {
            let Some(first) = states.first() else { return false };
            let length = random.range(first.duration[0], first.duration[1]);
            (particle.state, particle.time_left, particle.length) = (Some(0), length, length);
            particle.variables = randomize(first, random);
        }
        let list = StateList {
            count: states.len(),
            looping: self.kind.flags.particle_states_loop,
            bounce: self.kind.flags.particle_states_bounce,
            bounds: |at, leaving| if leaving { states[at].transition } else { states[at].duration },
        };
        let (variables, next_variables) = (&mut particle.variables, &mut particle.transition_variables);
        let mut run = StateRun {
            state: &mut particle.state, transition: &mut particle.transition, forward: &mut particle.forward, time_left: &mut particle.time_left,
            length: &mut particle.length,
        };
        advance_state(&mut run, &list, random, |next, random| match next {
            None => *variables = *next_variables,
            Some(next) => *next_variables = randomize(&states[next], random),
        });
        let Some(state) = particle.state else { return false };
        let left = share_left(particle.time_left, particle.length);
        let rates = match particle.transition {
            None => particle.variables,
            Some(_) => particle.variables.mix(&particle.transition_variables, left),
        };
        particle.rotation += rates.rotation * multipliers.rotation;
        particle.sprite += rates.animation * multipliers.animation;
        let motion = motion.times(Motion::now(&self.particle_states, state, particle.transition, left));
        particle.velocity[2] -= GRAVITY * motion.gravity;
        particle.velocity = scaled(particle.velocity, 1.0 - motion.air_friction.min(1.0));
        particle.position = plus(particle.position, particle.velocity);
        if particle.sprite == -1.0
            && let Some((_, count @ 1..)) = states[state].sheet
        {
            particle.sprite = random.index(count) as f32;
        }
        !self.kind.flags.die_in_air && particle.position.iter().all(|axis| axis.is_finite())
    }
}

/// 0x41CED0: out from the marker, as far along each axis as chance says, and on
/// at the third constant times that; the axis lies flat, square to the way out.
fn explosion([across, up, speed]: [f32; 3], marker: [f32; 3], random: &mut CeRandom) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let out = [across, across, up].map(|most| random.range(-most, most));
    (plus(marker, out), scaled(out, speed), [-out[1], out[0], 0.0])
}

#[cfg(test)]
mod tests {
    use blam_tags::game::GameId;
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

    use super::*;
    use crate::effects::effect_world::PartKey;
    use crate::effects::lens_flares::view_ahead;
    use crate::effects::lens_flares_speartest::Rhythm;
    use crate::objects::widgets_halo1::WidgetDefinition;
    use crate::render::render_blend_halo1::FramebufferBlend;
    use crate::tag_files::test_kits::{kit, kit_root};

    fn system(name: &str) -> Option<SpeartestParticleSystem> {
        let (root, kit) = kit_root(GameId::HaloCeSpeartest).zip(kit(GameId::HaloCeSpeartest))?;
        // A folder can hold a part of the tags.
        if !root.join("particle systems").join(name).exists() {
            return None;
        }
        let tag = TagReference { group: Some(u32::from_be_bytes(*b"pctl")), path: name.to_owned() };
        let widget = kit.tags().runtime::<WidgetDefinition>(&tag, &()).expect("a particle system");
        let WidgetDefinition::ParticleSystem(system) = &*widget else { panic!("{name}: {widget:?}") };
        Some(system.clone())
    }

    fn on(scale: f32) -> Option<AttachedEffect> {
        Some(AttachedEffect { marker: String::new(), rhythm: Rhythm::ALWAYS, scale: [scale, scale] })
    }

    fn run(system: &SpeartestParticleSystem, ticks: u32) -> RunningParticleSystem {
        let (mut running, mut random) = (RunningParticleSystem::default(), CeRandom::for_slot(1));
        for tick in 0..ticks {
            running.tick(system, &[IDENTITY_TRANSFORM], ObjectIndex(0), f64::from(tick) / 30.0, &mut random);
        }
        running
    }

    /// The defoliant's jet: 20 a second along the marker, fire that turns to
    /// smoke, and nothing while nobody fires.
    #[test]
    fn a_jet_of_fire_turns_to_smoke() {
        let Some(system) = system("defoliant") else { return };
        let firing = SpeartestParticleSystem { attached: on(1.0), ..system.clone() };
        let one_second = run(&firing, 31);
        assert!((19..=21).contains(&one_second.made), "{}", one_second.made);
        let particles = &one_second.types[0].particles;
        assert!(particles.iter().all(|particle| particle.position[0] > 0.0 && particle.position[0] < 10.5), "{particles:?}");
        // The newest is in front, and the older the farther.
        assert!(particles.back().expect("the oldest").position[0] > particles.front().expect("the newest").position[0]);
        for idle in [on(0.0), None] {
            assert_eq!(run(&SpeartestParticleSystem { attached: idle, ..system.clone() }, 60).made, 0);
        }
        // A folder can hold a part of the bitmaps.
        if firing.looks().count() < firing.types[0].kind.particle_states.len() {
            return;
        }
        let screen = Screen::of(&view_ahead());
        let widget = PartKey { run: u32::MAX, slot: 3 };
        let look = Arc::clone(firing.looks().next().expect("a look"));
        let sprite = SpriteAt { view: &screen.frame, look: &look, image: 0, key: widget, center: [0.0; 3], cluster: None, object: None };
        let mut out = Vec::new();
        run(&firing, 200).quads(&firing, &screen, &sprite, &mut out);
        assert!(out.iter().all(|sprite| sprite.key.run == u32::MAX - 4));
        for blend in [FramebufferBlend::Add, FramebufferBlend::AlphaBlend] {
            assert!(out.iter().any(|sprite| sprite.look.blend == blend && sprite.color[3] > 0.0), "none {blend:?}");
        }
    }

    /// The mortar's blast is all there at once and over within its states' time.
    #[test]
    fn a_blast_starts_at_once_and_ends() {
        let Some(system) = system("mortar blast") else { return };
        let blast = SpeartestParticleSystem { attached: on(1.0), ..system };
        assert_eq!(run(&blast, 1).types[0].particles.len(), 150);
        let later = run(&blast, 200);
        assert!(later.types[0].particles.is_empty() && later.made == 150, "{}", later.made);
    }
}
