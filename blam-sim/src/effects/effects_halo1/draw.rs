//! An effect particle's sprite and its basis.

use crate::effects::classic_effects::{CeSprite, Screen, SpriteShader};
use crate::effects::effects_halo1::particle::{CeParticle, MIRROR_U, MIRROR_V};
use crate::render::render_blend_halo1::FramebufferBlend;
use crate::render::render_view::ViewFrame;
use crate::tag_files::tag_options_halo1::{FadeMode, ParticleOrientation};
use blam_tags::math::real_math::{cross, dot, minus, rotate_about_scaled_last, unit_or_unchanged};
use std::sync::Arc;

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

/// Whether a view shows `particle` at all: `render_particles` leaves out one
/// at or below its `fade end size` in pixels.
pub(crate) fn is_seen(particle: &CeParticle, screen: &Screen) -> bool {
    let center = particle.in_world(particle.pose).place;
    screen.particle_diameter(center, particle.radius()) > particle.definition.fade_end_size
}

/// `render_particles` and `build_sprite`: the sprite of `particle`, `share` of
/// the way from its tick before to its last one. None where it is too small to
/// draw.
pub(crate) fn particle_sprite(particle: &CeParticle, screen: &Screen, share: f32) -> Option<CeSprite> {
    let definition = &*particle.definition;
    let view = &screen.frame;
    let pose = particle.in_world(particle.before.toward(&particle.pose, share));
    let center = pose.place;
    let radius = particle.radius();
    let diameter = screen.particle_diameter(center, radius);
    if diameter <= definition.fade_end_size {
        return None;
    }
    let mut scale = radius * 2.0 * definition.sprite_scale;
    if diameter < definition.minimum_size {
        scale *= definition.minimum_size / diameter;
    }
    let mut fade = 1.0;
    if definition.fade_in > 0.0 && particle.age < definition.fade_in {
        fade = particle.age / definition.fade_in;
    }
    if definition.fade_out > 0.0 && particle.lifespan - particle.age < definition.fade_out {
        fade *= (particle.lifespan - particle.age) / definition.fade_out;
    }
    let frames = definition.sheet.sequences.get(usize::try_from(particle.sequence).ok()?)?;
    let sprite = frames.get(usize::try_from(particle.sprite).ok()?)?;
    let to_particle = unit_or_unchanged(minus(center, view.eye));
    let (across, up) = sprite_basis(definition.orientation, pose.direction, to_particle, view);
    // `build_sprite_compute_vertex_fade`, which only a turned sprite takes.
    if definition.orientation != ParticleOrientation::ScreenFacing {
        let normal = unit_or_unchanged(cross(across, up));
        let facing = || dot(to_particle, normal).abs();
        match definition.look.fades {
            FadeMode::None => {}
            FadeMode::WhenPerpendicular => fade *= facing(),
            FadeMode::WhenParallel => fade *= 1.0 - facing(),
        }
    }
    let [red, green, blue, alpha] = particle.color;
    // The fade alone is the alpha but for alpha blend and a nonlinear tint.
    // Held to [0, 1]: a particle with final sequences lives past its lifespan,
    // where the fade out goes negative, and a negative alpha brightens double
    // multiply rather than hiding it.
    let look = &definition.look;
    let alpha = if look.blend != FramebufferBlend::AlphaBlend && !look.nonlinear_tint { fade } else { alpha * fade };
    let size = definition.sheet.image_widths.get(sprite.image).copied().unwrap_or(1.0) * scale;
    let [left, right, top, bottom] = sprite.rect;
    let center_uv = [left + sprite.registration[0], top + sprite.registration[1]];
    let (sine, cosine) = pose.rotation.sin_cos();
    let corner = |u: f32, v: f32| {
        let x0 = u - center_uv[0];
        let y0 = center_uv[1] - v;
        let mut x = x0 * cosine - y0 * sine;
        let mut y = y0 * cosine + x0 * sine;
        if particle.flags & MIRROR_U != 0 {
            x = -x;
        }
        if particle.flags & MIRROR_V != 0 {
            y = -y;
        }
        let place: [f32; 3] = std::array::from_fn(|axis| center[axis] + (across[axis] * x + up[axis] * y) * size);
        [place[0], place[1], place[2], u, v]
    };
    Some(CeSprite {
        corners: [corner(left, bottom), corner(right, bottom), corner(left, top), corner(right, top)],
        color: [red, green, blue, alpha.clamp(0.0, 1.0)],
        right_color: None,
        normal: view.forward.map(|axis| -axis),
        center,
        image: u16::try_from(sprite.image).ok()?,
        look: Arc::clone(look),
        key: particle.key,
        cluster: particle.cluster,
        object: particle.stream.object,
        first_person: false,
        // Not grown to the minimum size: summed at 0x6743A9, before that.
        shader: Some(SpriteShader::of_particle(definition, radius)),
    })
}
