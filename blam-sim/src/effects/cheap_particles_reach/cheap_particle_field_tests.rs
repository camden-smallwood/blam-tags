//! A particle's update and quad, against the shaders: Reach's
//! `cheap_particles_update.hlsl` and `cheap_particles_render.hlsl` (the kit's
//! `shaders\effects\*.hlsl_include`), Halo 4's `cheap_particles_update` and
//! `cheap_particles_render` (the kit's
//! `shaders\material_shaders\explicit_shaders\fx\*.material_shader`).

use std::sync::Arc;

use super::*;
use crate::effects::cheap_particles_reach::cheap_particle_type_library::MOST_TURBULENCE_TYPES;
use crate::effects::cheap_particles_reach::{CheapTexels, CheapTurbulence, CheapType};
use crate::effects::surroundings::GridSurroundings;

/// A floor no particle of these tests falls to.
const DEEP: GridSurroundings = GridSurroundings { floor: -1.0e6 };

/// Ten back from the origin, looking along y.
const VIEW: ViewFrame = ViewFrame { eye: [0.0, -10.0, 0.0], forward: [0.0, 1.0, 0.0], right: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0] };

fn texels(texels: Vec<[f32; 4]>) -> Arc<CheapTexels> {
    Arc::new(CheapTexels { width: texels.len(), height: 1, texels })
}

fn turbulence(value: [f32; 4], centered: bool) -> CheapTurbulence {
    CheapTurbulence { texels: texels(vec![value]), rates: [0.0; 4], centered }
}

/// Reach's library of `types`, its one turbulence `push`.
fn library(types: Vec<[[f32; 4]; 5]>, push: [f32; 4]) -> CheapLibrary {
    CheapLibrary {
        names: (0..types.len()).map(|at| format!("type{at}")).collect(),
        types: types.into_iter().map(|rows| CheapType { rows, texture: 3 }).collect(),
        random: texels(vec![[0.5; 4]]),
        turbulence: vec![turbulence(push, false)],
        render: None,
        turbulence_per_type: false,
        type_offset: 0,
    }
}

/// A white type of size 1 facing the screen, by `physics`.
fn rows(physics: [f32; 4]) -> [[f32; 4]; 5] {
    let mut rows = [[0.0; 4]; 5];
    rows[PHYSICS] = physics;
    rows[COLOR0] = [1.0; 4];
    rows[FADE] = [0.0, 0.0, 0.0, 1.0];
    rows[RENDER] = [3.5 / 14.0, 1.0, 0.0, -1.0];
    rows
}

/// Rotation (−64, 0) at full lighting, at rest at the origin.
const STILL: CheapParticle = CheapParticle { position: [0.0; 3], age: 0.0, velocity: [0.0; 3], delta_age: 0.0, parameters: [0, 127, -64, 0] };

/// A field holding `particles` from slot 0.
fn field(particles: &[CheapParticle]) -> CheapField {
    let mut field = CheapField { particles: vec![EMPTY; MOST_PARTICLES], ..CheapField::default() };
    for (slot, particle) in particles.iter().enumerate() {
        field.particles[slot] = *particle;
        field.slots.write(slot, particle.age);
    }
    field
}

fn quads(field: &CheapField, library: &CheapLibrary) -> Vec<CheapVertex> {
    let mut out = Vec::new();
    field.vertices(library, &VIEW, &mut out);
    out
}

/// How far `quad`'s corners spread along `axis`.
fn span(quad: &[CheapVertex], axis: usize) -> f32 {
    let values = quad.iter().map(|vertex| vertex.place[axis]);
    values.clone().fold(f32::MIN, f32::max) - values.fold(f32::MAX, f32::min)
}

/// Drag slows, a positive gravity pulls down, turbulence moves the place and
/// not the velocity, and at rest (a negative age) nothing moves but the age,
/// which runs away from 0: `update_particle`'s `position += (velocity +
/// turbulence) · dt + gravity · dt²` and `velocity += (gravity − velocity ·
/// drag) · dt`.
#[test]
fn the_update_drags_falls_and_turbulates_the_place_only() {
    let library = library(vec![rows([1.0, 4.0, 2.0, 0.0])], [0.5, 0.0, 0.0, 0.0]);
    let moving = CheapParticle { position: [0.0; 3], age: 0.5, velocity: [1.0, 0.0, 0.0], delta_age: 0.5, parameters: [0; 4] };
    let mut particle = moving;
    update_particle(&mut particle, 0, &library, &[[0.0; 4]], &DEEP, None, 0.1);
    assert!((particle.age - 0.55).abs() < 1e-6);
    assert!((particle.position[0] - (1.0 + 0.5 * 2.0) * 0.1).abs() < 1e-6, "{:?}", particle.position);
    assert!((particle.position[2] + 4.0 * 0.01).abs() < 1e-6, "gravity pulls down");
    assert!((particle.velocity[0] - 0.9).abs() < 1e-6, "dragged, and the turbulence is not in it");
    assert!((particle.velocity[2] + 0.4).abs() < 1e-6);
    let mut resting = CheapParticle { age: -0.5, ..moving };
    update_particle(&mut resting, 0, &library, &[[0.0; 4]], &DEEP, None, 0.1);
    assert_eq!((resting.position, resting.velocity), (moving.position, moving.velocity), "at rest it stays");
    assert!((resting.age + 0.55).abs() < 1e-6, "and ages away from 0");
}

/// Facing the velocity, a quad stretches along it by its speed; facing the
/// screen it lies in the camera's right and up and flips v; a quad at rest
/// facing its velocity is NaN in the shader and draws nothing.
#[test]
fn a_quad_faces_its_velocity_or_the_screen() {
    let mut moving = rows([0.0; 4]);
    moving[RENDER] = [0.0, 1.0, 2.0, 1.0];
    let library = library(vec![moving, rows([0.0; 4])], [0.0; 4]);
    let along = CheapParticle { velocity: [0.0, 0.0, 3.0], ..STILL };
    let quad = quads(&field(&[along]), &library);
    assert_eq!(quad.len(), 6);
    let side = 64.0 / 63.5;
    assert!((span(&quad, 2) - side * 6.0).abs() < 1e-4, "stretched by 2 · 3: {}", span(&quad, 2));
    let at_rest = field(&[STILL]);
    assert!(quads(&at_rest, &library).is_empty(), "NaN at rest");
    let screen = quads(&field(&[CheapParticle { parameters: [1, 127, -64, 0], ..along }]), &library);
    assert!((span(&screen, 0) - side).abs() < 1e-4 && (span(&screen, 2) - side).abs() < 1e-4, "the screen's right and up, unstretched");
    assert!(span(&screen, 1) < 1e-4, "square to the view");
    let corner = screen.iter().find(|vertex| vertex.texcoord[0] == 0.0 && vertex.place[0] > 0.0).expect("a corner");
    assert_eq!(corner.texcoord[2], 3.0, "the type's layer");
    assert!(screen.iter().any(|vertex| vertex.texcoord[1] == 1.0), "{screen:?}");
}

/// Color is the type's by its intensity, the packed lighting and the fade from
/// `fade start`; alpha by the fade alone.
#[test]
fn a_quads_colour_fades_from_its_fade_start() {
    let mut faded = rows([0.0; 4]);
    // White at intensity 2 and alpha 0.5, fading from half its life.
    faded[COLOR0] = [2.0, 2.0, 2.0, 0.5];
    faded[FADE] = [0.0, 0.0, 0.0, 2.0];
    let library = library(vec![faded], [0.0; 4]);
    let at = |age: f32| quads(&field(&[CheapParticle { age, ..STILL }]), &library)[0].color;
    let full = at(0.25);
    assert!((full[0] - 2.0 * illumination(127)).abs() < 1e-5 && full[3] == 0.5, "{full:?}");
    let half = at(0.75);
    assert!((half[0] - full[0] * 0.5).abs() < 1e-5 && (half[3] - 0.25).abs() < 1e-6, "{half:?}");
}

/// Halo 4's push is its type's own turbulence, spanning −1 to 1 of the map
/// (`GenerateRandomInRange(…, -1.0f, 1.0f)`); Reach's one map pushes as it is.
#[test]
fn halo_4_pushes_by_its_types_turbulence_centered() {
    // Turbulence 1, type 2 of eight.
    let physics = [0.0, 0.0, 1.0, 2.5 / MOST_TURBULENCE_TYPES as f32];
    let mut library = library(vec![rows(physics)], [0.0; 4]);
    library.turbulence_per_type = true;
    library.turbulence = vec![turbulence([0.5, 0.5, 0.5, 1.0], true), turbulence([0.5, 0.5, 0.5, 1.0], true), turbulence([1.0, 1.0, 1.0, 1.0], true)];
    let still = CheapParticle { age: 0.5, parameters: [0; 4], ..STILL };
    let mut particle = still;
    update_particle(&mut particle, 0, &library, &[[0.0; 4]; 2], &DEEP, None, 0.1);
    assert!((particle.position[0] - 0.1).abs() < 1e-6, "layer 2, 1 centered to 1: {:?}", particle.position);
    library.turbulence[2] = turbulence([0.5, 0.5, 0.5, 1.0], true);
    let mut centered = still;
    update_particle(&mut centered, 0, &library, &[[0.0; 4]; 2], &DEEP, None, 0.1);
    assert_eq!(centered.position, [0.0; 3], "the map's middle pushes nothing");
    library.turbulence_per_type = false;
    library.turbulence = vec![turbulence([0.5, 0.5, 0.5, 1.0], false)];
    let mut reach = still;
    update_particle(&mut reach, 0, &library, &[[0.0; 4]], &DEEP, None, 0.1);
    assert!((reach.position[0] - 0.05).abs() < 1e-6, "Reach's map as it is: {:?}", reach.position);
}

/// Halo 4's quad is sized between `size`'s bounds by its slot
/// (`lerp(sizeConstants.x, sizeConstants.y, frac(particleIndex · 0.863182394))`);
/// Reach's is the upper bound.
#[test]
fn halo_4_sizes_each_quad_between_its_bounds() {
    let mut sized = rows([0.0; 4]);
    sized[FADE] = [1.0, 3.0, 0.0, 1.0];
    sized[RENDER] = [3.5 / 14.0, 3.0, 0.0, -1.0];
    let mut library = library(vec![sized], [0.0; 4]);
    library.turbulence_per_type = true;
    let field = field(&[STILL, STILL]);
    let width = |quad: &[CheapVertex]| span(quad, 0) * 63.5 / 64.0;
    let halo4 = quads(&field, &library);
    let (first, second) = (width(&halo4[..6]), width(&halo4[6..]));
    // Slot 0 hashes to 0, slot 1 to frac(0.863…).
    assert!((first - 1.0).abs() < 1e-4, "{first}");
    assert!((second - (1.0 + 2.0 * 0.863_182_4)).abs() < 1e-3, "{second}");
    library.turbulence_per_type = false;
    let reach = quads(&field, &library);
    assert!((width(&reach[..6]) - 3.0).abs() < 1e-4);
}
