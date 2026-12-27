//! What an object's attachment repeats in the 1999 Halo CE ("Speartest"): as
//! long as the attachment is on, its effect starts anew each tick (`blambeta.exe`
//! 0x44AED0), and that effect lets go of particles, sprites that fly by
//! themselves.
//!
//! Read from `blambeta.exe`: what an effect makes (0x41A2C0, 0x41B290), what a
//! particle starts with (0x41D1E0), its tick (0x41D3B0), its draw (0x46C9B0)
//! and the sprite (0x46FF70). Only effects of one moment are read, and of their
//! parts only particles: no attachment of the kit repeats another. A preview has
//! no ground and no water, which is where particles land in the game.

use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::bitmap::{BitmapHeader, speartest_sprite_scale};
use blam_tags::math::real_math::{cross, minus, nonzero_unit, plus, scaled};
use blam_tags_definitions::runtime::TagReference;

use super::SpriteAt;
use crate::effects::classic_effects::{CeSprite, CeSpriteLook, Screen};
use crate::effects::lens_flares_speartest::Rhythm;
use crate::math::random_math_halo1::CeRandom;
use crate::objects::flags_halo1::SPEARTEST_GRAVITY as GRAVITY;
use crate::objects::object_placement::ObjectIndex;
use crate::render::render_blend_halo1::FramebufferBlend;
use crate::tag_files::runtime_tag::BuildContext;

const TICKS: f32 = 30.0;
/// More than any object of the kit has in the air.
const MOST_PARTICLES: usize = 1024;

/// An effect that an attachment repeats.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeartestEmitter {
    pub locations: Vec<EmitterLocation>,
    /// Of the attachment. The tag itself knows none and never plays.
    pub rhythm: Option<Rhythm>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EmitterLocation {
    pub marker: String,
    pub parts: Vec<EmitterPart>,
}

/// A `particle` that a location lets go of, and how.
#[derive(Debug, Clone, PartialEq)]
pub struct EmitterPart {
    count: [i32; 2],
    radius: [f32; 2],
    /// Along the marker's forward and to any side, units a second.
    velocity: [f32; 2],
    velocity_error: [f32; 2],
    /// Radians a second.
    spin: [f32; 2],
    random_orientation: bool,
    /// Alpha last.
    tint: [[f32; 4]; 2],
    particle: SpeartestParticle,
}

#[derive(Debug, Clone, PartialEq)]
struct SpeartestParticle {
    animates_backwards: bool,
    starts_on_random_frame: bool,
    dies_in_air: bool,
    along_velocity: bool,
    frame_period: [i32; 2],
    /// How many sequences are for the start, the middle and the end.
    sequence_counts: [i32; 3],
    /// Seconds.
    lifespan: [f32; 2],
    fades: [f32; 2],
    size: [f32; 2],
    gravity: f32,
    air_friction: f32,
    look: Arc<CeSpriteLook>,
    sequences: Vec<Vec<EmitterFrame>>,
}

/// A frame of a particle's bitmap: its image, its left, top, right and bottom
/// edge there, and the pixels from the point it is placed by to those edges,
/// right and up.
#[derive(Debug, Clone, Copy, PartialEq)]
struct EmitterFrame {
    image: u16,
    uv: [f32; 4],
    edges: [f32; 4],
}

/// The effect in `root`. `None`: it has nothing that is read.
pub(super) fn read(cx: &BuildContext<'_>, root: &TagStruct<'_>) -> Option<SpeartestEmitter> {
    let mut locations = Vec::new();
    let mut unread = 0;
    for event in root.elements("events") {
        let waits = ["delay lower bound", "delay upper bound", "duration lower bound", "duration upper bound"];
        if waits.iter().any(|name| event.real(name) != 0.0) {
            unread += 1;
            continue;
        }
        for location in event.elements("locations") {
            let listed = location.elements("parts");
            let parts: Vec<_> = listed.iter().filter_map(|part| read_part(cx, part)).collect();
            unread += listed.len() - parts.len();
            locations.push(EmitterLocation { marker: location.read_string("marker name").unwrap_or_default(), parts });
        }
    }
    if unread > 0 {
        cx.note(format!("{}: {unread} of what this effect makes are not shown for this game", cx.key().name));
    }
    locations.retain(|location| !location.parts.is_empty());
    (!locations.is_empty()).then_some(SpeartestEmitter { locations, rhythm: None })
}

impl SpeartestEmitter {
    /// Of each of its parts.
    pub fn looks(&self) -> impl Iterator<Item = &Arc<CeSpriteLook>> {
        self.locations.iter().flat_map(|location| &location.parts).map(|part| &part.particle.look)
    }
}

fn bounds(of: &TagStruct<'_>, name: &str) -> [f32; 2] {
    ["lower", "upper"].map(|side| of.real(&format!("{name} {side} bound")))
}

fn counts(of: &TagStruct<'_>, name: &str) -> [i32; 2] {
    ["lower", "upper"].map(|side| of.int(&format!("{name} {side} bound")) as i32)
}

fn read_part(cx: &BuildContext<'_>, part: &TagStruct<'_>) -> Option<EmitterPart> {
    let at = part.reference("reference").filter(|at| at.group == u32::from_be_bytes(*b"part"))?;
    let tag = cx.noted(cx.tag(at))?;
    let tint = |name| {
        let [red, green, blue, alpha] = part.argb(name);
        [red, green, blue, alpha]
    };
    Some(EmitterPart {
        count: counts(part, "count"),
        radius: bounds(part, "radius"),
        velocity: bounds(part, "velocity"),
        velocity_error: bounds(part, "velocity error"),
        spin: bounds(part, "rotational velocity").map(f32::to_radians),
        random_orientation: part.has_flag("flags", "random orientation"),
        tint: ["tint lower bound", "tint upper bound"].map(tint),
        particle: read_particle(cx, &tag.root())?,
    })
}

fn read_particle(cx: &BuildContext<'_>, root: &TagStruct<'_>) -> Option<SpeartestParticle> {
    let at = root.reference("bitmap")?;
    let bitmap = TagReference { group: Some(at.group), path: at.name.to_owned() };
    let header = cx.noted(cx.runtime::<BitmapHeader>(&bitmap, &()))?;
    let scale = speartest_sprite_scale(&cx.noted(cx.tag(&bitmap))?.root()).unwrap_or(1.0);
    let blend = super::speartest_blend(&root.option("render mode"))?;
    let along_velocity = match &*root.option("render orientation") {
        "screen facing" => false,
        "parallel to direction" => true,
        _ => return None,
    };
    let sequences = header.sequences.iter().map(|sequence| {
        sequence.sprites.iter().filter_map(|sprite| {
            let image = u16::try_from(sprite.bitmap_index).ok()?;
            let info = header.images.get(usize::from(image))?;
            let [wide, high] = [info.width, info.height].map(|side| f32::from(side) * scale);
            let [x, y] = sprite.registration_point;
            let [across, down] = [sprite.right - sprite.left, sprite.bottom - sprite.top];
            Some(EmitterFrame {
                image,
                uv: [sprite.left, sprite.top, sprite.right, sprite.bottom],
                edges: [-x * wide, y * high, (across - x) * wide, (y - down) * high],
            })
        }).collect::<Vec<_>>()
    }).collect::<Vec<_>>();
    // A later one can be empty, as the last of `sparks` is, which no particle of
    // the kit comes to.
    if sequences.first().is_none_or(Vec::is_empty) {
        return None;
    }
    Some(SpeartestParticle {
        animates_backwards: root.has_flag("flags", "particle can animate backwards"),
        starts_on_random_frame: root.has_flag("flags", "starts on random frame"),
        dies_in_air: root.has_flag("flags", "dies on contact with air"),
        along_velocity,
        frame_period: counts(root, "frame period"),
        sequence_counts: ["initial", "looping", "final"].map(|part| root.int(&format!("{part} sequence count")) as i32),
        lifespan: bounds(root, "lifespan"),
        fades: [root.real("fade in time"), root.real("fade out time")],
        size: bounds(root, "world units per pixel"),
        gravity: root.real("gravity scale"),
        air_friction: root.real("air friction"),
        look: super::blended(bitmap, blend, root.has_flag("render flags", "clamped")),
        sequences,
    })
}

/// A particle in the air.
#[derive(Debug, Clone)]
struct Particle {
    location: u16,
    part: u16,
    position: [f32; 3],
    /// Units a tick.
    velocity: [f32; 3],
    angle: f32,
    spin: f32,
    tint: [f32; 4],
    size: f32,
    age: i32,
    life: i32,
    backwards: bool,
    period: u8,
    until_next: u8,
    sequence: usize,
    frame: usize,
}

/// The particles of one attachment.
#[derive(Debug, Clone, Default)]
pub(super) struct RunningEmitter {
    particles: Vec<Particle>,
}

fn between([low, high]: [f32; 2], random: &mut CeRandom) -> f32 {
    random.range(low, high)
}

/// From the first on and short of the last (0x42E030).
fn whole([low, high]: [i32; 2], random: &mut CeRandom) -> i32 {
    low + random.index(high.saturating_sub(low).max(0) as usize) as i32
}

impl SpeartestParticle {
    fn sequence(&self, among: [i32; 2], random: &mut CeRandom) -> usize {
        (whole(among, random).max(0) as usize).min(self.sequences.len() - 1)
    }

    fn next_frame(&self, particle: &mut Particle, random: &mut CeRandom) {
        let [first, looping, _] = self.sequence_counts;
        let count = self.sequences[particle.sequence].len();
        let over = if particle.backwards { particle.frame == 0 } else { particle.frame + 1 >= count };
        if over {
            particle.sequence = self.sequence([first, first.saturating_add(looping)], random);
            particle.frame = if particle.backwards { self.sequences[particle.sequence].len().saturating_sub(1) } else { 0 };
        } else if particle.backwards {
            particle.frame -= 1;
        } else {
            particle.frame += 1;
        }
    }
}

impl RunningEmitter {
    pub(super) fn clear(&mut self) {
        self.particles.clear();
    }

    /// One tick: what is let go of at `markers`, each with the number of its
    /// location, then every particle's own.
    pub(super) fn tick(
        &mut self, emitter: &SpeartestEmitter, markers: &[(u16, [f32; 12])], object: ObjectIndex, time: f64, random: &mut CeRandom,
    ) {
        if emitter.rhythm.is_some_and(|rhythm| rhythm.magnitude(object, time).is_some()) {
            self.start(emitter, markers, random);
        }
        self.particles.retain_mut(|particle| {
            let Some(kind) = part_of(emitter, particle).map(|part| &part.particle) else { return false };
            particle.age += 1;
            if particle.age >= particle.life || kind.dies_in_air {
                return false;
            }
            // A period of 0 comes round after 256 ticks.
            particle.until_next = particle.until_next.wrapping_sub(1);
            if particle.until_next == 0 {
                particle.until_next = particle.period;
                kind.next_frame(particle, random);
            }
            particle.velocity = scaled(particle.velocity, 1.0 - kind.air_friction);
            particle.velocity[2] -= GRAVITY * kind.gravity;
            particle.position = plus(particle.position, particle.velocity);
            particle.angle += particle.spin;
            particle.position.iter().all(|axis| axis.is_finite())
        });
    }

    fn start(&mut self, emitter: &SpeartestEmitter, markers: &[(u16, [f32; 12])], random: &mut CeRandom) {
        for (at, location) in (0u16..).zip(&emitter.locations) {
            for (number, part) in (0u16..).zip(&location.parts) {
                // The upper bound is as far above the lower as below it.
                let [low, high] = part.count.map(|count| count as f32);
                let count = ((high - low) * random.range(-1.0, 1.0) + low) as i32;
                for (_, frame) in markers.iter().filter(|(of, _)| *of == at) {
                    for _ in 0..count {
                        if self.particles.len() >= MOST_PARTICLES {
                            return;
                        }
                        self.particles.push(part.particle_at([at, number], frame, random));
                    }
                }
            }
        }
    }

    pub(super) fn quads(&self, emitter: &SpeartestEmitter, screen: &Screen, sprite: &SpriteAt<'_>, out: &mut Vec<CeSprite>) {
        let start = out.len();
        for particle in &self.particles {
            let Some(part) = part_of(emitter, particle) else { continue };
            let kind = &part.particle;
            let Some(frame) = kind.sequences.get(particle.sequence).and_then(|frames| frames.get(particle.frame)) else { continue };
            let [right, up] = if kind.along_velocity {
                let Some(along) = nonzero_unit(particle.velocity) else { continue };
                let Some(across) = nonzero_unit(cross(along, minus(particle.position, screen.frame.eye))) else { continue };
                [along, across]
            } else {
                [screen.frame.right, screen.frame.up]
            };
            let (sine, cosine) = particle.angle.sin_cos();
            let corner = |x: f32, y: f32, u: f32, v: f32| {
                let turned = plus(scaled(right, (x * cosine - y * sine) * particle.size), scaled(up, (y * cosine + x * sine) * particle.size));
                let [x, y, z] = plus(particle.position, turned);
                [x, y, z, u, v]
            };
            let ([left, top, end, bottom], [u0, v0, u1, v1]) = (frame.edges, frame.uv);
            let [red, green, blue, alpha] = particle.tint;
            let fade = kind.fade(particle);
            // What is added fades to black, whatever its alpha.
            let alpha = if kind.look.blend == FramebufferBlend::Add { fade } else { alpha * fade };
            let of = SpriteAt { image: frame.image, look: &kind.look, center: particle.position, ..*sprite };
            out.push(of.quad(
                [corner(left, bottom, u0, v1), corner(end, bottom, u1, v1), corner(left, top, u0, v0), corner(end, top, u1, v0)],
                [red, green, blue, alpha].map(|channel| channel.clamp(0.0, 1.0)),
            ));
        }
        // The game draws particle by particle tag.
        out[start..].sort_by_key(|sprite| (Arc::as_ptr(&sprite.look).addr(), sprite.image));
    }
}

fn part_of<'a>(emitter: &'a SpeartestEmitter, particle: &Particle) -> Option<&'a EmitterPart> {
    emitter.locations.get(usize::from(particle.location))?.parts.get(usize::from(particle.part))
}

impl SpeartestParticle {
    fn fade(&self, particle: &Particle) -> f32 {
        let share = |ticks: i32, seconds: f32| if seconds > 0.0 { ticks as f32 / (seconds * TICKS) } else { 1.0 };
        let [fade_in, fade_out] = self.fades;
        share(particle.age, fade_in).min(share(particle.life - particle.age, fade_out)).clamp(0.0, 1.0)
    }
}

impl EmitterPart {
    fn particle_at(&self, [location, part]: [u16; 2], frame: &[f32; 12], random: &mut CeRandom) -> Particle {
        let kind = &self.particle;
        let radius = between(self.radius, random);
        let position = plus([frame[9], frame[10], frame[11]], scaled(random.direction3d(), radius));
        let forward = scaled([frame[0], frame[1], frame[2]], between(self.velocity, random));
        let error = between(self.velocity_error, random);
        let velocity = scaled(plus(forward, scaled(random.direction3d(), error)), TICKS.recip());
        let angle = if self.random_orientation { random.range(0.0, std::f32::consts::TAU) } else { 0.0 };
        let spin = between(self.spin, random) / TICKS;
        let share = random.next();
        let [low, high] = self.tint;
        let backwards = kind.animates_backwards && random.bits() & 1 == 1;
        let size = between(kind.size, random);
        let life = (between(kind.lifespan, random) * TICKS) as i32;
        let period = whole(kind.frame_period, random) as u8;
        let started = kind.sequence_counts.into_iter().find(|count| *count > 0).unwrap_or(0);
        let sequence = kind.sequence([0, started], random);
        let frames = kind.sequences[sequence].len();
        let frame = if kind.starts_on_random_frame { random.index(frames) } else if backwards { frames.saturating_sub(1) } else { 0 };
        Particle {
            location, part, position, velocity, angle, spin,
            tint: std::array::from_fn(|channel| low[channel] + (high[channel] - low[channel]) * share),
            size, age: -1, life, backwards, period, until_next: period.wrapping_add(1), sequence, frame,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tag_files::test_kits::{kit, kit_root};
    use crate::objects::antennas::AntennaDefinition;
    use crate::objects::cloth::ClothDefinition;
    use crate::objects::widgets_halo1::WidgetDefinition;
    use crate::render_methods::material_speartest::SpeartestMaterials;
    use blam_tags::game::GameId;
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

    fn emitter(rhythm: Option<Rhythm>) -> SpeartestEmitter {
        let frame = EmitterFrame { image: 0, uv: [0.0, 0.0, 1.0, 1.0], edges: [-2.0, 1.0, 2.0, -1.0] };
        let particle = SpeartestParticle {
            animates_backwards: false, starts_on_random_frame: false, dies_in_air: false, along_velocity: true, frame_period: [2, 2],
            sequence_counts: [0, 1, 0], lifespan: [0.5, 0.5], fades: [0.0, 0.25], size: [0.5, 0.5], gravity: 1.0, air_friction: 0.0,
            look: super::super::blended(TagReference::default(), FramebufferBlend::Add, false), sequences: vec![vec![frame; 3]],
        };
        let part = EmitterPart {
            count: [1, 1], radius: [0.0; 2], velocity: [3.0, 3.0], velocity_error: [0.0; 2], spin: [0.0; 2], random_orientation: false,
            tint: [[1.0, 0.5, 0.25, 1.0]; 2], particle,
        };
        SpeartestEmitter { locations: vec![EmitterLocation { marker: String::new(), parts: vec![part] }], rhythm }
    }

    fn run(emitter: &SpeartestEmitter, markers: &[(u16, [f32; 12])], ticks: u32) -> RunningEmitter {
        let (mut running, mut random) = (RunningEmitter::default(), CeRandom::for_slot(1));
        for tick in 0..ticks {
            running.tick(emitter, markers, ObjectIndex(0), f64::from(tick) / 30.0, &mut random);
        }
        running
    }

    #[test]
    fn each_tick_lets_a_particle_go_that_flies_and_dies() {
        let on = emitter(Some(Rhythm::ALWAYS));
        let at = [(0, IDENTITY_TRANSFORM)];
        let first = run(&on, &at, 1);
        let [one] = first.particles.as_slice() else { panic!("one: {first:?}") };
        assert_eq!(one.age, 0);
        assert!((one.position[0] - 0.1).abs() < 1e-5 && (one.position[2] + GRAVITY).abs() < 1e-6, "{:?}", one.position);
        let later = run(&on, &at, 40);
        // Half a second is 15 ticks, the first at an age of 0.
        assert_eq!(later.particles.len(), 15);
        assert!(later.particles.iter().any(|particle| particle.frame == 2));
        // Controls: no marker, no attachment that plays it.
        assert!(run(&on, &[], 5).particles.is_empty());
        assert!(run(&emitter(None), &at, 5).particles.is_empty());
    }

    #[test]
    fn a_particle_lies_along_its_way_and_fades_out() {
        let on = emitter(Some(Rhythm::ALWAYS));
        let running = run(&on, &[(0, IDENTITY_TRANSFORM)], 20);
        let part = &on.locations[0].parts[0].particle;
        let mut fades: Vec<_> = running.particles.iter().map(|particle| (particle.age, part.fade(particle))).collect();
        fades.sort_by_key(|(age, _)| *age);
        assert_eq!(fades.first().map(|(_, fade)| *fade), Some(1.0));
        assert!(fades.last().is_some_and(|(_, fade)| *fade < 0.2), "{fades:?}");
        let screen = Screen::of(&crate::effects::lens_flares::view_ahead());
        let look = &part.look;
        let sprite = SpriteAt {
            view: &screen.frame, look, image: 0, key: crate::effects::effect_world::PartKey { run: 0, slot: 0 }, center: [0.0; 3], cluster: None, object: None,
        };
        let mut out = Vec::new();
        let mut one = running;
        one.particles.truncate(1);
        one.particles[0].position = [5.0, 0.0, 0.0];
        one.particles[0].velocity = [0.0, 0.0, 1.0];
        one.quads(&on, &screen, &sprite, &mut out);
        let [quad] = out.as_slice() else { panic!("one quad") };
        // Four pixels of half a unit along the way, two across it.
        let side = |a: usize, b: usize, axis: usize| (quad.corners[a][axis] - quad.corners[b][axis]).abs();
        assert!((side(0, 1, 2) - 2.0).abs() < 1e-5 && (side(0, 2, 1) - 1.0).abs() < 1e-5, "{:?}", quad.corners);
    }

    /// Everything that the kit's objects wear or repeat is read, but for the
    /// effects its files leave out.
    #[test]
    fn what_the_kits_objects_carry_is_read() {
        let Some((root, kit)) = kit_root(GameId::HaloCeSpeartest).zip(kit(GameId::HaloCeSpeartest)) else { return };
        let tags = kit.tags();
        let tag = |group: &[u8; 4], name: &str| TagReference { group: Some(u32::from_be_bytes(*group)), path: name.to_owned() };
        for name in ["slime drip", "fuel rod trails", "fuel rod trail sparks"] {
            // A folder can hold a part of the tags.
            if !root.join("effects").join(name).exists() {
                continue;
            }
            let widget = tags.runtime::<WidgetDefinition>(&tag(b"effe", name), &());
            let Ok(WidgetDefinition::Emitter(emitter)) = widget.as_deref() else { panic!("{name}: {:?}", widget.err()) };
            assert!(emitter.locations.iter().flat_map(|location| &location.parts).all(|part| part.tint[1][1] > 0.0), "{name}: {emitter:?}");
        }
        for file in std::fs::read_dir(root.join("widgets.antennas")).into_iter().flatten() {
            let name = file.expect("a file").file_name().into_string().expect("a name");
            let antenna = tags.runtime::<AntennaDefinition>(&tag(b"ant!", &name), &()).expect("an antenna");
            assert!(!antenna.vertices.is_empty() && antenna.vertices.iter().all(|vertex| vertex.scale > 0.0 && vertex.color[3] == 1.0), "{name}: {antenna:?}");
        }
        if !root.join("widgets.flags").exists() {
            return;
        }
        let flag = tags.runtime::<ClothDefinition>(&tag(b"flag", "unit flag"), &()).expect("the flag");
        assert_eq!((flag.grid, flag.indices.len()), ([16, 13], 15 * 12 * 6));
        let materials = tags.runtime::<SpeartestMaterials>(&tag(b"flag", "unit flag"), &()).expect("its material");
        assert_eq!(materials.0.iter().map(|material| material.maps.len()).collect::<Vec<_>>(), [2]);
    }
}
