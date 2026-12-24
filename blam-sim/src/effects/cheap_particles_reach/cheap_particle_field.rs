//! The ring every cheap particle lives in: stepping, spawning and building
//! vertices.

use blam_tags::math::real_math::{clamped_unit, cross, dot, length, minus, plus, scaled};

use super::cheap_particle_emitters::{
    CheapEmitterDefinition, CheapParticle, CheapSubmission, illumination, packed_lighting, spawn_transforms,
};
use super::cheap_particle_type_library::{CheapLibrary, turbulence_of};
use super::collision_surface::{Contact, Surface};
use super::{COLLISION, COLOR0, EMPTY, FADE, MOST_PARTICLES, MOST_SHADER_STEP, PHYSICS, RENDER, frac, sign};
use crate::effects::surroundings::{SurfaceTest, Surroundings};
use crate::math::random_math::Random;
use crate::objects::object_placement::{ObjectIndex, ObjectKinds};
use crate::render::render_view::ViewFrame;

/// The pool every emitter writes, as the card holds it. Its slots are there
/// from the first particle on.
#[derive(Default)]
pub(super) struct CheapField {
    particles: Vec<CheapParticle>,
    /// `spawn_offset`.
    cursor: usize,
    /// Each kind of turbulence's `(u, v)` phase.
    phases: Vec<[f32; 2]>,
    /// Each kind of turbulence's `(du_dp, dv_dp, phase)`, for one step.
    transforms: Vec<[f32; 4]>,
    slots: LiveSlots,
    /// Not the game's: by slot, the object whose emitter spawned it, so a view
    /// that hides its type leaves it out ([`Self::vertices_where`]).
    owners: Vec<Option<ObjectIndex>>,
    /// The object of what is spawned next.
    pub(super) owner: Option<ObjectIndex>,
}

/// The slots an update and a draw have to look at. Draw includes both
/// boundaries and NaN, none of which take an update.
#[derive(Default)]
struct LiveSlots {
    update: SlotBits,
    draw: SlotBits,
}

impl LiveSlots {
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

    fn is_empty(&self) -> bool {
        self.occupied == [0; OCCUPIED_WORDS]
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

/// A cheap particle's quad corner, in world space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CheapVertex {
    pub place: [f32; 3],
    /// u, v and the render texture's layer.
    pub texcoord: [f32; 3],
    pub color: [f32; 4],
}

impl CheapField {
    /// Every slot empty, spawning from the first.
    pub fn clear(&mut self) {
        self.particles.clear();
        self.cursor = 0;
        self.phases.clear();
        self.slots = LiveSlots::default();
        self.owners.clear();
    }

    /// Whether there is nothing to draw.
    pub fn is_empty(&self) -> bool {
        self.slots.draw.is_empty()
    }

    pub(super) fn needs_collision_surface(&self, library: &CheapLibrary) -> bool {
        self.slots.update.iter().any(|index| {
            let particle = &self.particles[index];
            particle.age < 0.0 || library.type_index(i32::from(particle.parameters[0]))
                .is_some_and(|kind| library.row(kind, COLLISION)[0] > 0.0)
        })
    }

    /// `update_particles` (Reach: the 360's 0x82DB3790; Halo 4: the 360's
    /// 0x82F2BCF8, MCC 0x140384020) and the update shader: each kind of
    /// turbulence's phase moves by the frame, and every live particle ages
    /// and, unless at rest, moves by drag, gravity and its type's turbulence
    /// (which moves its place, not its velocity), at the shaders' step.
    pub(super) fn update(&mut self, library: &CheapLibrary, around: &dyn Surroundings, surface: Option<&Surface>, dt: f32) {
        self.phases.resize(library.turbulence.len(), [0.0; 2]);
        self.transforms.clear();
        self.transforms.extend(library.turbulence.iter().zip(&mut self.phases).map(|(turbulence, phase)| {
            let [du_dt, dv_dt, du_dp, dv_dp] = turbulence.rates;
            *phase = [frac(phase[0] + du_dt * dt), frac(phase[1] + dv_dt * dt)];
            [du_dp, dv_dp, phase[0], phase[1]]
        }));
        let dt = dt.min(MOST_SHADER_STEP);
        let Self { particles, transforms, slots: LiveSlots { update, draw }, .. } = self;
        update.retain(|index| {
            let particle = &mut particles[index];
            update_particle(particle, index, library, transforms, around, surface, dt);
            let age = particle.age.abs();
            if age < 1.0 {
                return true;
            }
            if age > 1.0 {
                draw.set(index, false);
            }
            false
        });
    }

    /// `s_particle_buffers::spawn` (the 360's 0x82DB35E8): `count` particles of
    /// an emitter submitted as `at`, each at the next ring slot, over whatever
    /// was there.
    pub fn spawn(
        &mut self,
        library: &CheapLibrary,
        definition: &CheapEmitterDefinition,
        at: &CheapSubmission,
        count: usize,
        dt: f32,
        random: &mut Random,
    ) {
        if count == 0 {
            return;
        }
        self.particles.resize(MOST_PARTICLES, EMPTY);
        self.owners.resize(MOST_PARTICLES, None);
        let transforms = spawn_transforms(random, definition.correlate);
        let lighting = packed_lighting(definition.lighting, at.intensity);
        let dt = dt.min(MOST_SHADER_STEP);
        // Every spawn uses its physical slot and the same transforms. After
        // a full turn further writes to the same slot are identical.
        let end = (self.cursor + count % MOST_PARTICLES) % MOST_PARTICLES;
        for offset in 0..count.min(MOST_PARTICLES) {
            let slot = (self.cursor + offset) % MOST_PARTICLES;
            let particle = definition.spawn_particle(library, at, &transforms, lighting, slot, dt);
            self.particles[slot] = particle;
            self.owners[slot] = self.owner;
            self.slots.write(slot, particle.age);
        }
        self.cursor = end;
    }

    /// `cheap_particles_render.hlsl`'s quads in ring-slot order, as two
    /// triangles each, put after what `out` holds: facing along the velocity,
    /// stretched by its speed, or the screen; colored by the type's color, its
    /// fade and the packed lighting. There is no fog to scatter in.
    #[cfg(test)]
    pub fn vertices(&self, library: &CheapLibrary, view: &ViewFrame, out: &mut Vec<CheapVertex>) {
        self.vertices_where(library, view, &|_| true, out);
    }

    /// [`Self::vertices`] of the particles whose object `shown` keeps; one
    /// spawned by no object is always kept.
    pub fn vertices_where(&self, library: &CheapLibrary, view: &ViewFrame, shown: &dyn Fn(ObjectIndex) -> bool, out: &mut Vec<CheapVertex>) {
        for index in self.slots.draw.iter() {
            if self.owners.get(index).copied().flatten().is_some_and(|owner| !shown(owner)) {
                continue;
            }
            let particle = &self.particles[index];
            let [kind, lighting, dx, dy] = particle.parameters;
            let Some(found) = library
                .type_index(i32::from(kind))
                .and_then(|kind| library.types.get(kind))
            else {
                continue;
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
                    continue;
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
            out.extend([0, 1, 2, 2, 1, 3].map(|at| corners[at]));
        }
    }
}

/// `update.hlsl`'s `update_particle` for a live particle at ring slot
/// `index`, with each kind of turbulence's `(du_dp, dv_dp, phase)` and the
/// shaders' `dt`.
fn update_particle(particle: &mut CheapParticle, index: usize, library: &CheapLibrary, transforms: &[[f32; 4]], around: &dyn Surroundings, surface: Option<&Surface>, dt: f32) {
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
    let from = particle.position;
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
    if !surface.is_some_and(|surface| collide_screen(particle, kind, library, surface, dt)) && particle.age >= 0.0 {
        collide(particle, from, kind, library, around, dt);
    }
}

/// How slow a bounce leaves a particle at rest.
const REST_SPEED: f32 = 0.2;
/// How fast one that leaves a surface from behind dies, so that it does not
/// come out of the ground.
const LEAVING_SPEED: f32 = 0.1;
/// The preview cast represents the level depth here. In particular, an effect
/// must not collide with the object that carries it.
const COLLISION_TEST: SurfaceTest = SurfaceTest {
    structure: true, media: false, objects: ObjectKinds::NONE, layer: None, ignore: None, two_sided: true,
};

/// The update shader's collision (`cheap_particles_update.fx`) of a particle
/// of type `kind` that moved here from `from`. The game compares its depth on
/// the screen with the depth buffer: it meets a surface when it is up to twice
/// the type's `depth_range` behind it. Without a screen to look at, the step
/// itself is cast at the structure, seen or not.
fn collide(particle: &mut CheapParticle, from: [f32; 3], kind: usize, library: &CheapLibrary, around: &dyn Surroundings, dt: f32) {
    let collision = library.row(kind, COLLISION);
    let range = if library.turbulence_per_type { collision[0] } else { library.row(kind, PHYSICS)[3] };
    if range <= 0.0 {
        return;
    }
    let Some(hit) = around.first_hit(from, minus(particle.position, from), &COLLISION_TEST) else {
        return;
    };
    if dot(hit.normal, minus(hit.point, particle.position)).abs() > 2.0 * range {
        return;
    }
    bounce(particle, hit.point, hit.normal, collision, library.type_offset, dt);
}

/// A depth result, even a miss, is authoritative. Only an unavailable or
/// unusable sample asks the caller to use the structure cast.
fn collide_screen(particle: &mut CheapParticle, kind: usize, library: &CheapLibrary, surface: &Surface, dt: f32) -> bool {
    let Some(contact) = surface.contact(particle.position) else { return false };
    if particle.age < 0.0 {
        // `cheap_particles_update.fx`: a resting particle wakes after the
        // visible surface recedes by more than 3 cm.
        if matches!(contact, Contact::Clear)
            || matches!(contact, Contact::Surface { separation, .. } if separation < -0.03)
        {
            particle.age = -particle.age;
        }
        return true;
    }
    let Contact::Surface { separation, point, encoded_normal } = contact else { return true };
    let collision = library.row(kind, COLLISION);
    let range = collision[0];
    if (separation - range).abs() < range {
        let Some(normal) = surface.normal(encoded_normal) else { return false };
        bounce(particle, point, normal, collision, library.type_offset, dt);
    }
    true
}

fn bounce(particle: &mut CheapParticle, point: [f32; 3], normal: [f32; 3], collision: [f32; 4], type_offset: i32, dt: f32) {
    particle.position = point;
    let along = dot(normal, particle.velocity);
    if along > LEAVING_SPEED {
        particle.age = 2.0;
        return;
    }
    let [_, elasticity, _, change] = collision;
    particle.velocity = scaled(minus(particle.velocity, scaled(normal, 2.0 * along)), elasticity);
    particle.position = plus(particle.position, scaled(particle.velocity, 0.5 * dt));
    if length(particle.velocity) < REST_SPEED {
        particle.age = -particle.age;
    }
    particle.parameters[0] = (change as i32 - type_offset).clamp(-128, 127) as i8;
}

#[cfg(test)]
#[path = "sparse_tests.rs"]
mod sparse_tests;

#[cfg(test)]
#[path = "cheap_particle_field_tests.rs"]
mod tests;
