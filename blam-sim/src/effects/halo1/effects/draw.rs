//! An effect particle's sprite quad and its basis.

use crate::math::real_math::rotate_about_scaled_last;
use crate::effects::halo1::effects::CeSecondaryDraw;
use crate::effects::halo1::effects::FramebufferBlend;
use crate::effects::halo1::effects::ViewFrame;
use crate::effects::halo1::effects::cross;
use crate::effects::halo1::effects::dot;
use crate::effects::halo1::effects::unit_or_unchanged;
use crate::effects::halo1::options::ParticleOrientation;

/// What a sprite draws: the effect and particle it came from, its corners
/// with texture coordinates, and the vertex color the `effect` shader reads.
#[derive(Debug, Clone)]
pub struct CeParticleQuad {
    /// [`def_key`](crate::effects::halo1::effects::sim::def_key) of the effect it came from, and which of its particles.
    pub effect: usize,
    pub def: usize,
    pub blend: FramebufferBlend,
    pub nonlinear_tint: bool,
    pub sort_bias: bool,
    pub secondary: Option<CeSecondaryDraw>,
    pub image: usize,
    pub corners: [[f32; 5]; 4],
    pub color: [f32; 4],
}

/// `build_sprite_compute_basis`: the sprite's across (its u) and up (its v).
/// Screen facing takes the view's; parallel to its direction runs across
/// along it, up square to it and the way to the eye; perpendicular lies
/// across it, square to world up, or to world left (which the game calls
/// `viewer_space_world_forward`) where it is near vertical, turned a quarter
/// about it.
pub fn sprite_basis(
    orientation: ParticleOrientation,
    direction: [f32; 3],
    to_particle: [f32; 3],
    view: &ViewFrame,
) -> ([f32; 3], [f32; 3]) {
    match orientation {
        ParticleOrientation::ParallelToDirection => {
            let along = unit_or_unchanged(direction);
            (along, unit_or_unchanged(cross(to_particle, along)))
        }
        ParticleOrientation::PerpendicularToDirection => {
            let along = unit_or_unchanged(direction);
            let world_up = [0.0, 0.0, 1.0];
            let reference = if dot(along, world_up).powi(2) > 0.99 {
                [0.0, 1.0, 0.0]
            } else {
                world_up
            };
            let side = unit_or_unchanged(cross(along, reference));
            (side, rotate_about_scaled_last(side, along, -1.0, 0.0))
        }
        ParticleOrientation::ScreenFacing => (view.right, view.up),
    }
}
