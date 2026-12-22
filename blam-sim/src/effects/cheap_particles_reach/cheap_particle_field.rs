//! The shared ring of cheap particles: stepping, spawning and building vertices.

use crate::game::game_clock::SimClock;
use crate::game::game_clock::frame_steps;
use crate::game::game_clock::resume_point;
use crate::effects::particles::rules::PRE_ROLL;
use crate::effects::particles::sim::SimFrame;
use crate::math::random_math::Random;
use super::cheap_particle_emitters::{
    CheapEmitterAt, CheapParticle, CheapSubmission, illumination, packed_lighting, spawn_count,
    spawn_input, spawn_transforms, turned_up,
};
use super::cheap_particle_type_library::{CheapLibrary, turbulence_of};
use super::{
    COLOR0, EMPTY, EffectOnsets, FADE, FunctionValues, MOST_EMITTERS, MOST_PARTICLES,
    MOST_SHADER_STEP, PHYSICS, RENDER, ViewFrame, clamped_unit, cross, dot,
    frac, minus, object_value, sign,
};
use std::sync::Arc;

/// The pool every emitter writes, as the card holds it.
pub struct CheapField {
    pub clock: SimClock,
    pub particles: Vec<CheapParticle>,
    /// `spawn_offset`.
    pub cursor: usize,
    /// One generator per emitter, seeded so a held pose repeats; the game's
    /// is the local seed [inferred: preview convention].
    random: Vec<Random>,
    /// Each kind of turbulence's `(u, v)` phase.
    pub phases: Vec<[f32; 2]>,
    /// Per-step working lists, kept so a frame's steps reuse them rather
    /// than allocate their own; empty between steps and not part of the
    /// field's state.
    scratch: CheapScratch,
    /// Present only while the field belongs to a [`SparseCheapField`].
    sparse: Option<Box<SparseSlots>>,
}

/// A field that indexes live slots for updates and drawing. It owns the ring
/// so the slot index cannot fall out of sync with edits.
#[derive(Debug)]
pub struct SparseCheapField(CheapField);

impl std::ops::Deref for SparseCheapField {
    type Target = CheapField;

    fn deref(&self) -> &CheapField {
        &self.0
    }
}

impl SparseCheapField {
    /// Compare with a dense field on the same running simulation. Rebuild
    /// from current ages only when the benchmark changes paths.
    #[cfg(feature = "test-support")]
    pub fn use_dense_for_test(&mut self, dense: bool) {
        if dense {
            self.0.sparse = None;
        } else if self.0.sparse.is_none() {
            self.0.index_slots();
        }
    }

    /// Return the field with direct mutable access to its particle vector.
    pub fn into_dense(mut self) -> CheapField {
        self.0.sparse = None;
        self.0
    }

    /// [`CheapField::advance`] with sparse updates.
    pub fn advance<'v>(
        &mut self,
        emitters: &[CheapEmitterAt],
        shown: &[bool],
        values: impl Fn(u8) -> Option<&'v FunctionValues>,
        onsets: &mut EffectOnsets,
        to: SimFrame<'_>,
    ) {
        self.0.advance(emitters, shown, values, onsets, to);
    }
}

/// Draw includes both boundaries and NaN, none of which take an update.
#[derive(Default)]
struct SparseSlots {
    update: SlotBits,
    draw: SlotBits,
}

impl SparseSlots {
    #[allow(clippy::neg_cmp_op_on_partial_ord, reason = "the draw rejects only greater ages, keeping NaN")]
    fn write(&mut self, slot: usize, age: f32) {
        let age = age.abs();
        self.update.set(slot, age < 1.0);
        // Keep NaN, just as the draw's `age > 1.0` rejection does.
        self.draw.set(slot, !(age > 1.0));
    }
}

const WORD_BITS: usize = u64::BITS as usize;
const SLOT_WORDS: usize = MOST_PARTICLES.div_ceil(WORD_BITS);
const OCCUPIED_WORDS: usize = SLOT_WORDS.div_ceil(WORD_BITS);

/// Bits by original ring slot; a second level skips words with no live slots.
struct SlotBits {
    words: [u64; SLOT_WORDS],
    occupied: [u64; OCCUPIED_WORDS],
}

impl Default for SlotBits {
    fn default() -> Self {
        Self { words: [0; SLOT_WORDS], occupied: [0; OCCUPIED_WORDS] }
    }
}

impl SlotBits {
    fn write_word(&mut self, index: usize, word: u64) {
        let was_empty = self.words[index] == 0;
        self.words[index] = word;
        let is_empty = word == 0;
        if is_empty != was_empty {
            self.occupied[index / WORD_BITS] ^= 1 << (index % WORD_BITS);
        }
    }

    fn set(&mut self, slot: usize, present: bool) {
        let index = slot / WORD_BITS;
        let bit = 1 << (slot % WORD_BITS);
        let previous = self.words[index];
        let word = if present { previous | bit } else { previous & !bit };
        if word != previous {
            self.write_word(index, word);
        }
    }

    fn word_indices(occupied: [u64; OCCUPIED_WORDS]) -> impl Iterator<Item = usize> {
        occupied.into_iter().enumerate().flat_map(|(group, word)| {
            set_bits(word).map(move |bit| group * WORD_BITS + bit)
        })
    }

    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        Self::word_indices(self.occupied).flat_map(|index| {
            set_bits(self.words[index]).map(move |bit| index * WORD_BITS + bit)
        })
    }

    fn retain(&mut self, mut keep: impl FnMut(usize) -> bool) {
        for index in Self::word_indices(self.occupied) {
            let previous = self.words[index];
            let mut word = previous;
            for bit in set_bits(previous) {
                if !keep(index * WORD_BITS + bit) {
                    word &= !(1 << bit);
                }
            }
            if word != previous {
                self.write_word(index, word);
            }
        }
    }
}

fn set_bits(mut word: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if word == 0 {
            return None;
        }
        let bit = word.trailing_zeros() as usize;
        word &= word - 1;
        Some(bit)
    })
}

/// [`CheapField::advance`]'s and [`CheapField::update`]'s working lists.
#[derive(Default)]
struct CheapScratch {
    /// Each emitter's onset, by the frame's clock.
    onsets: Vec<f32>,
    /// The emitters a step submitted, by index, and where.
    submitted: Vec<(usize, CheapSubmission)>,
    /// Each kind of turbulence's `(du_dp, dv_dp, phase)` for a step.
    transforms: Vec<[f32; 4]>,
}

/// The field's state, as a derived `Debug` would print it: the scratch
/// lists are left out, so the G-sim gate reads the same lines.
impl std::fmt::Debug for CheapField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CheapField")
            .field("clock", &self.clock)
            .field("particles", &self.particles)
            .field("cursor", &self.cursor)
            .field("random", &self.random)
            .field("phases", &self.phases)
            .finish()
    }
}

impl Default for CheapField {
    fn default() -> Self {
        Self::fresh(0)
    }
}

/// A cheap particle's quad corner, in world space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CheapVertex {
    pub place: [f32; 3],
    /// u, v and the render texture's layer.
    pub texcoord: [f32; 3],
    pub color: [f32; 4],
}

impl CheapField {
    pub fn fresh(emitters: usize) -> Self {
        Self {
            clock: SimClock::default(),
            particles: vec![EMPTY; MOST_PARTICLES],
            cursor: 0,
            random: (0..emitters)
                .map(|at| Random((at as u32 + 1).wrapping_mul(977)))
                .collect(),
            phases: Vec::new(),
            scratch: CheapScratch::default(),
            sparse: None,
        }
    }

    /// Index this field's particles for sparse updates and draws. A vector
    /// grown past the ring capacity is still visited in full, using dense
    /// iteration until the next reset restores the ring.
    pub fn into_sparse(mut self) -> SparseCheapField {
        self.index_slots();
        SparseCheapField(self)
    }

    fn index_slots(&mut self) {
        let mut sparse = Box::<SparseSlots>::default();
        if self.particles.len() <= MOST_PARTICLES {
            for (slot, particle) in self.particles.iter().enumerate() {
                sparse.write(slot, particle.age);
            }
        }
        self.sparse = Some(sparse);
    }

    /// Run to `to.time` a frame at a time, as `c_player_view::render` (the 360's
    /// 0x82729774) does: the emitters alive submitted (`shown` leaves out
    /// those under hidden regions), then `s_cheap_particle_system::update`'s
    /// `update_particles` and `spawn_particles`. A new field starts a
    /// pre-roll short, so a held pose has particles in flight, and belongs
    /// to `to.load` from then on: the next frame of the same load carries on
    /// from it rather than starting again.
    pub fn advance<'v>(
        &mut self,
        emitters: &[CheapEmitterAt],
        shown: &[bool],
        values: impl Fn(u8) -> Option<&'v FunctionValues>,
        onsets: &mut EffectOnsets,
        to: SimFrame<'_>,
    ) {
        let SimFrame { bones, eye, time, load } = to;
        if self.clock.needs_reset(time, load) {
            let mut sparse = self.sparse.take();
            if let Some(slots) = &mut sparse {
                **slots = SparseSlots::default();
            }
            *self = Self::fresh(emitters.len());
            self.sparse = sparse;
            self.clock = SimClock::starting_at(time - PRE_ROLL, load);
        }
        let (Some(now), Some(first)) = (self.clock.last(), emitters.first()) else {
            return;
        };
        // Every emitter runs by the global library ([`CheapLibrary`]).
        let library = Arc::clone(first.library());
        let mut now = resume_point(now, time, PRE_ROLL);
        // Borrowed, per emitter: the frame owns these maps and outlives the step.
        let scopes: Vec<Option<&FunctionValues>> =
            emitters.iter().map(|at| values(at.object)).collect();
        // By the frame's clock, which the steps trail.
        let mut onset_of = std::mem::take(&mut self.scratch.onsets);
        onset_of.clear();
        onset_of.extend(
            emitters
                .iter()
                .zip(&scopes)
                .map(|(at, scope)| onsets.of(at.object, &at.scale_by, *scope, time)),
        );
        let mut submitted = std::mem::take(&mut self.scratch.submitted);
        for dt in frame_steps(now, time) {
            now += dt;
            submitted.clear();
            for (index, at) in emitters.iter().enumerate() {
                if !shown.get(index).copied().unwrap_or(true) {
                    continue;
                }
                let Some(mut submission) =
                    at.submission(scopes[index], bones, eye, now, onset_of[index])
                else {
                    continue;
                };
                if submitted.len() >= MOST_EMITTERS {
                    continue;
                }
                if at.definition.rotate_up {
                    submission.up = turned_up(submission.forward, &mut self.random[index]);
                }
                submitted.push((index, submission));
            }
            self.update(&library, dt);
            for &(index, submission) in &submitted {
                self.spawn(
                    &emitters[index],
                    &submission,
                    scopes[index],
                    now,
                    dt,
                    index,
                );
            }
        }
        submitted.clear();
        self.scratch.submitted = submitted;
        self.scratch.onsets = onset_of;
        self.clock.record(time);
    }

    /// `update_particles` (Reach: the 360's 0x82DB3790; Halo 4: the 360's
    /// 0x82F2BCF8, MCC 0x140384020) and the update shader: each kind of
    /// turbulence's phase moves by the frame, and every live particle ages
    /// and, unless at rest, moves by drag, gravity and its type's turbulence
    /// (which moves its place, not its velocity), at the shaders' step.
    pub fn update(&mut self, library: &CheapLibrary, dt: f32) {
        self.phases.resize(library.turbulence.len(), [0.0; 2]);
        let transforms = &mut self.scratch.transforms;
        transforms.clear();
        transforms.extend(library.turbulence.iter().zip(&mut self.phases).map(
            |(turbulence, phase)| {
                let [du_dt, dv_dt, du_dp, dv_dp] = turbulence.rates;
                *phase = [frac(phase[0] + du_dt * dt), frac(phase[1] + dv_dt * dt)];
                [du_dp, dv_dp, phase[0], phase[1]]
            },
        ));
        let dt = dt.min(MOST_SHADER_STEP);
        if self.particles.len() <= MOST_PARTICLES && let Some(slots) = &mut self.sparse {
            let SparseSlots { update, draw } = &mut **slots;
            let particles = &mut self.particles;
            update.retain(|index| {
                let particle = &mut particles[index];
                update_particle(particle, index, library, transforms, dt);
                let age = particle.age.abs();
                if age < 1.0 {
                    return true;
                }
                if age > 1.0 {
                    draw.set(index, false);
                }
                false
            });
        } else {
            for (index, particle) in self.particles.iter_mut().enumerate() {
                if particle.age.abs() < 1.0 {
                    update_particle(particle, index, library, transforms, dt);
                }
            }
        }
    }

    /// `s_emitter::spawn` (the 360's 0x82DB2F68) and `s_particle_buffers::spawn`
    /// (0x82DB35E8): how many this frame, from the spawn rate at the game
    /// time (or what the input names) and a fresh roll for its range, then
    /// each at the next ring slot, over whatever was there.
    pub fn spawn(
        &mut self,
        at: &CheapEmitterAt,
        submission: &CheapSubmission,
        values: Option<&FunctionValues>,
        time: f32,
        dt: f32,
        index: usize,
    ) {
        let definition = &*at.definition;
        let random = &mut self.random[index];
        let input = if at.objectless {
            crate::effects::particles::rules::particle_game_time(true, time)
        } else {
            spawn_input(&definition.input, values, time, submission.scale)
        };
        let rolled = random.next();
        let range = if definition.range.is_empty() || at.objectless {
            rolled
        } else {
            object_value(values, &definition.range)
        };
        let rate = definition.spawn_rate.evaluate(input, range);
        let count = spawn_count(rate, dt, submission.scale, random.range(0.0, 1.0 - 1e-4));
        if count == 0 {
            return;
        }
        let transforms = spawn_transforms(random, definition.correlate);
        let lighting = packed_lighting(definition.lighting, at.intensity);
        let shader_dt = dt.min(MOST_SHADER_STEP);
        for _ in 0..count {
            let slot = self.cursor;
            let particle =
                definition.spawn_particle(submission, &transforms, lighting, slot, shader_dt);
            self.particles[slot] = particle;
            if let Some(sparse) = &mut self.sparse {
                sparse.write(slot, particle.age);
            }
            self.cursor = (slot + 1) % MOST_PARTICLES;
        }
    }

    /// `cheap_particles_render.hlsl`'s quads in ring-slot order, as two
    /// triangles each: facing along the velocity, stretched by its speed, or
    /// the screen; coloured by the type's colour, its fade and the packed
    /// lighting. There is no fog to scatter in.
    pub fn vertices(&self, library: &CheapLibrary, view: &ViewFrame) -> Vec<CheapVertex> {
        let mut vertices = Vec::new();
        self.each_vertex(library, view, |vertex| vertices.push(vertex));
        vertices
    }

    /// [`CheapField::vertices`], each handed to `emit` in order: the draw
    /// builds its stream straight into a buffer it keeps between frames, as
    /// the field can hold tens of thousands of corners.
    pub fn each_vertex(&self, library: &CheapLibrary, view: &ViewFrame, mut emit: impl FnMut(CheapVertex)) {
        self.each_draw_particle(|index, particle| {
            let [kind, lighting, dx, dy] = particle.parameters;
            let Some(found) = library
                .type_index(i32::from(kind))
                .and_then(|kind| library.types.get(kind))
            else {
                return;
            };
            let [_, size, stretch_factor, y_scale] = found.rows[RENDER];
            // Halo 4's lies between `size`'s bounds, by a cheap hash of the
            // slot (`frac(index · 0.863182394)`).
            let size = if library.turbulence_per_type {
                let [lower, upper, _, _] = found.rows[FADE];
                lower + (upper - lower) * frac(index as f32 * 0.863_182_4)
            } else {
                size
            };
            let to_particle = clamped_unit(minus(particle.position, view.eye));
            // Pulled 1 cm toward the camera.
            let place: [f32; 3] =
                std::array::from_fn(|axis| particle.position[axis] - to_particle[axis] * 0.01);
            let local = [f32::from(dx) / 63.5 * size, f32::from(dy) / 63.5 * size];
            let velocity = particle.velocity;
            let speed = dot(velocity, velocity).sqrt();
            let basis = if y_scale > 0.0 {
                // Unguarded in the shader: at rest the quad is NaN.
                if speed == 0.0 {
                    return;
                }
                let stretch = (stretch_factor * speed).max(1.0) / speed;
                let along = velocity.map(|axis| axis * stretch);
                [along, clamped_unit(cross(along, to_particle))]
            } else {
                [view.right, view.up]
            };
            let fade = found.rows[FADE][3];
            let blend = (fade - (fade * particle.age).abs()).clamp(0.0, 1.0);
            let [red, green, blue, alpha] = found.rows[COLOR0];
            let lit = blend * illumination(lighting);
            let color = [
                red * lit,
                green * lit,
                blue * lit,
                (alpha * blend).clamp(0.0, 1.0),
            ];
            // `generate_quad_point_2d`'s Direct3D 11 order, as a strip.
            let corner = |[x, y]: [f32; 2]| {
                let (across, down) = (x - 0.5, y - 0.5);
                let offset = [
                    across * local[0] - down * local[1],
                    across * local[1] + down * local[0],
                ];
                CheapVertex {
                    place: std::array::from_fn(|axis| {
                        place[axis] + offset[0] * basis[0][axis] + offset[1] * basis[1][axis]
                    }),
                    texcoord: [x, (y - 0.5) * y_scale + 0.5, found.texture as f32],
                    color,
                }
            };
            let corners = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]].map(corner);
            for at in [0, 1, 2, 2, 1, 3] {
                emit(corners[at]);
            }
        });
    }

    fn each_draw_particle(&self, mut draw: impl FnMut(usize, &CheapParticle)) {
        if self.particles.len() <= MOST_PARTICLES && let Some(slots) = &self.sparse {
            for index in slots.draw.iter() {
                draw(index, &self.particles[index]);
            }
        } else {
            for (index, particle) in self.particles.iter().enumerate() {
                if particle.age.abs() > 1.0 {
                    continue;
                }
                draw(index, particle);
            }
        }
    }
}

/// `update.hlsl`'s `update_particle` for a live particle at ring slot
/// `index`, with each kind of turbulence's `(du_dp, dv_dp, phase)` and the
/// shaders' `dt`.
pub fn update_particle(
    particle: &mut CheapParticle,
    index: usize,
    library: &CheapLibrary,
    transforms: &[[f32; 4]],
    dt: f32,
) {
    let kind = library
        .type_index(i32::from(particle.parameters[0]))
        .unwrap_or(usize::MAX);
    let [drag, gravity, strength, place] = library.row(kind, PHYSICS);
    let (layer, transform) = if library.turbulence_per_type {
        turbulence_of(place)
    } else {
        (0, 0)
    };
    let gravity = -gravity;
    particle.age += sign(particle.age) * particle.delta_age * dt;
    if particle.age >= 0.0 {
        // The library's `turbulence` on the sampler the shader calls
        // `velocity_texture`, point sampled [inferred: MCC's filter mode 2
        // was not mapped].
        let push = match (library.turbulence.get(layer), transforms.get(transform)) {
            (Some(turbulence), Some(transform)) => turbulence.push(index, *transform),
            _ => [0.0; 4],
        };
        for axis in 0..3 {
            particle.position[axis] += (particle.velocity[axis] + push[axis] * strength) * dt;
        }
        particle.position[2] += gravity * dt * dt;
        let pull = [0.0, 0.0, gravity];
        for axis in 0..3 {
            particle.velocity[axis] += (pull[axis] - particle.velocity[axis] * drag) * dt;
        }
    }
    // Here the game projects the particle into the screen and collides it
    // with the depth and normal buffers (`_surface_depth_stencil`,
    // `_surface_normal_biased`): a bounce by `elasticity`, rest, a kill on
    // leaving the surface and the type's `change type` all happen only
    // there. The preview has no such buffers to read back and leaves it out
    // (cheap particle spec §4.1–4.2, open item 1).
}

#[cfg(test)]
#[path = "sparse_tests.rs"]
mod sparse_tests;
