//! A particle system's sprites.

use crate::bitmaps::bitmap_group_halo1::{CeSpriteSheet, SpritePlaced};
use crate::effects::classic_effects::{CeSprite, Screen, SpriteShader};
use crate::effects::effect_world::PartKey;
use crate::effects::particle_systems_halo1::read::{CeParticleState, ParticleType};
use crate::effects::particle_systems_halo1::sim::{RunningSystem, RunningType, share_left};
use crate::objects::object_placement::ObjectIndex;
use crate::render::render_blend_halo1::FramebufferBlend;
use crate::render::render_view::ViewFrame;
use crate::structures::structure_bsp_constants::ClusterReference;
use blam_tags::math::real_math::{dot, minus, unit_or_unchanged};
use std::f32::consts::{FRAC_1_PI, FRAC_PI_2, PI};
use std::sync::Arc;

/// `particle_system_render` for one system.
pub(crate) fn system_sprites(system: &RunningSystem, screen: &Screen, out: &mut Vec<CeSprite>) {
    let definition = &*system.definition;
    let of = SpritesOf { run: system.run, slot: system.slot, object: system.object(), lighting: system.lighting };
    for (kind, run) in definition.types.iter().zip(&system.types) {
        type_sprites(kind, run, &definition.sheets, &of, screen, out);
    }
}

/// What the sprites of one system share.
pub(crate) struct SpritesOf {
    /// [`PartKey::run`], and which system of that run it is.
    pub run: u32,
    pub slot: u32,
    pub object: Option<ObjectIndex>,
    /// What alpha-blended sprites take.
    pub lighting: [f32; 3],
}

/// The particles of one type: each a sprite, or two while it passes between
/// states that draw differently.
pub(crate) fn type_sprites(
    kind: &ParticleType, run: &RunningType, sheets: &[Arc<CeSpriteSheet>], of: &SpritesOf, screen: &Screen, out: &mut Vec<CeSprite>,
) {
    let view = &screen.frame;
    if run.state.is_none() || kind.flags.disabled {
        return;
    }
    let multipliers = &run.variables;
    for particle in run.particles.iter().filter(|particle| particle.valid) {
        let state_at = |at: Option<usize>| at.and_then(|at| kind.particle_states.get(at));
        let Some(current) = state_at(particle.state) else { continue };
        let next = state_at(particle.transition);
        let left = share_left(particle.time_left, particle.length);
        let mixed = match next {
            Some(_) => particle.variables.mix(&particle.transition_variables, left),
            None => particle.variables,
        };
        let mut color: [f32; 4] = std::array::from_fn(|channel| mixed.color[channel] * multipliers.color[channel]);
        // Alpha blend takes the light where the system is.
        if current.look.blend == FramebufferBlend::AlphaBlend {
            for channel in 0..3 {
                color[1 + channel] *= of.lighting[channel];
            }
        }
        let (fade, fade_next) = match next {
            Some(next)
                if next.look.blend != current.look.blend
                    || next.look.point_sampled != current.look.point_sampled
                    || next.look.clamp != current.look.clamp
                    || next.sequence != current.sequence =>
            {
                (left, 1.0 - left)
            }
            Some(_) | None => (1.0, 0.0),
        };
        let Some((_, count @ 1..)) = current.sheet else { continue };
        let sprite = (particle.sprite as i32).rem_euclid(count as i32) as usize;
        let scale = mixed.scale * multipliers.scale;
        // A scale of nothing is a pixel's.
        let size = if scale == 0.0 { screen.pixel(particle.position) } else { scale };
        // The sprite is picked once, against the current state's sequence,
        // and handed unchanged to the next state's draw:
        // `particle_system_render` (tag_test 0x529E90) passes the same
        // index to both, and `build_sprite` (0x832620) draws nothing when
        // it is past that sequence's end rather than wrapping it.
        for (which, state, fade, nudge) in [(0, current, fade, 0.0), (1, next.unwrap_or(current), fade_next, 0.001)] {
            if fade <= 0.01 {
                continue;
            }
            let Some((sheet, 1..)) = state.sheet else { continue };
            let Some(sheet) = sheets.get(usize::from(sheet)) else { continue };
            Shown {
                state,
                // The current state's for both draws (0x5C7F63, 0x5C8109).
                radius: current.radius,
                sheet,
                // The second sits a thousandth nearer, in view space.
                center: std::array::from_fn(|axis| particle.position[axis] - view.forward[axis] * nudge),
                axis: particle.axis,
                rotation: particle.rotation,
                size,
                color,
                fade,
                key: PartKey { run: of.run, slot: draw_slot(of.slot, particle.number, which) },
                cluster: particle.cluster,
                object: of.object,
                view,
            }
            .build(sprite, kind.rotational.then_some(kind.flags.rotational_sideways), out);
        }
    }
}

/// [`PartKey::slot`] of one draw: `particle_system_render` sends each state of
/// each particle as a batch of its own. Never one of an effect's kinds of
/// particle, which count up from 0.
fn draw_slot(system: u32, particle: u32, which: u32) -> u32 {
    1 << 31 | (system & 0x7F) << 24 | (particle & 0x7F_FFFF) << 1 | which
}

/// One draw of one particle.
struct Shown<'a> {
    state: &'a CeParticleState,
    /// How far a `zsprite` map may move it.
    radius: f32,
    sheet: &'a CeSpriteSheet,
    center: [f32; 3],
    axis: [f32; 3],
    rotation: f32,
    size: f32,
    /// Alpha, red, green, blue.
    color: [f32; 4],
    fade: f32,
    key: PartKey,
    cluster: Option<ClusterReference>,
    object: Option<ObjectIndex>,
    view: &'a ViewFrame,
}

/// One sprite of a particle's sheet as `build_sprite` draws it: its
/// sequence and sprite, turned by `rotation`, faded by `fade` and mirrored
/// across or not.
#[derive(Clone, Copy)]
struct SpritePick {
    sequence: i32,
    sprite: usize,
    rotation: f32,
    fade: f32,
    mirror: bool,
}

impl Shown<'_> {
    /// `sideways`: whether end on sprites animate sideways, of a type whose
    /// sprites are `rotational`.
    fn build(&self, sprite: usize, sideways: Option<bool>, out: &mut Vec<CeSprite>) {
        match sideways {
            Some(sideways) => self.rotational(sprite, sideways, out),
            None => {
                self.push(SpritePick { sequence: self.state.sequence, sprite, rotation: self.rotation, fade: self.fade, mirror: false }, out)
            }
        }
    }

    /// `build_sprite`'s color: the fade is the alpha unless the blend is alpha
    /// blend or the tint nonlinear.
    fn push(&self, pick: SpritePick, out: &mut Vec<CeSprite>) {
        let SpritePick { sequence, sprite, rotation, fade, mirror } = pick;
        let placed = SpritePlaced { center: self.center, rotation, scale: self.size, mirror };
        let Some((image, corners)) = self.sheet.corners(sequence, sprite, placed, self.view) else { return };
        let Ok(image) = u16::try_from(image) else { return };
        let look = &self.state.look;
        let [alpha, red, green, blue] = self.color;
        let alpha = if look.blend != FramebufferBlend::AlphaBlend && !look.nonlinear_tint { fade } else { alpha * fade };
        out.push(CeSprite {
            corners,
            color: [red, green, blue, alpha.clamp(0.0, 1.0)],
            normal: self.view.forward.map(|axis| -axis),
            center: self.center,
            right_color: None,
            image,
            look: Arc::clone(look),
            key: self.key,
            cluster: self.cluster,
            object: self.object,
            first_person: false,
            shader: Some(SpriteShader::of_state(self.state, self.radius)),
        });
    }

    /// `build_sprite_rotational`: end on, the next sequence's sprite; side
    /// on, the sequence's sprite for the angle it turns through, laid along
    /// the axis on screen; between, both.
    fn rotational(&self, sprite: usize, sideways: bool, out: &mut Vec<CeSprite>) {
        let Self { sheet, view, .. } = *self;
        let sequence = self.state.sequence;
        let toward = unit_or_unchanged(minus(self.center, view.eye));
        let axis = unit_or_unchanged(self.axis);
        let angle = dot(toward, axis).clamp(-1.0, 1.0).acos();
        let off = angle - FRAC_PI_2;
        let end_on = (off * off * (4.0 / (PI * PI))).clamp(0.0, 1.0);
        let turns = self.rotation * (FRAC_1_PI * 0.5);
        // `fmod` keeps the sign, and `build_sprite` draws no sprite below 0.
        if end_on > 0.05 {
            let next = sequence.saturating_add(1);
            let (sprite, rotation, mirror) = if sideways {
                (sideways_sprite(sheet.count(next), turns, sprite, off), 0.0, false)
            } else {
                (sprite as i32, self.rotation, off < 0.0)
            };
            if let Ok(sprite) = usize::try_from(sprite) {
                self.push(SpritePick { sequence: next, sprite, rotation, fade: end_on * self.fade, mirror }, out);
            }
        }
        if 1.0 - end_on > 0.05 {
            let count = sheet.count(sequence) as f32;
            let at = ((count * turns + 0.5) % count) as i32;
            let rotation = dot(axis, view.up).atan2(dot(axis, view.right));
            if let Ok(sprite) = usize::try_from(at) {
                self.push(SpritePick { sequence, sprite, rotation, fade: (1.0 - end_on) * self.fade, mirror: false }, out);
            }
        }
    }
}

/// `build_sprite_rotational`'s end-on sprite when sprites animate sideways
/// (HCEX 0x837ECBC8): the angle turned through, from the sprite, or `count -
/// sprite` when seen from behind. The game wraps neither, so this can land
/// past the sequence (`count` itself for sprite 0 from behind, up to
/// `2 * count - 1` otherwise), and `build_sprite` then draws nothing; so
/// does [`CeSpriteSheet::corners`].
pub(crate) fn sideways_sprite(count: usize, turns: f32, sprite: usize, off: f32) -> i32 {
    let count = count as f32;
    if off < 0.0 {
        count as i32 - sprite as i32
    } else {
        ((count * turns + 0.5) % count + sprite as f32) as i32
    }
}
