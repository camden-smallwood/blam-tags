//! Halo CE's `particle_system` (`pctl`) on an object's attachments: types of
//! particle, each stepping through states of its own while its particles
//! step through theirs, made by default, explosion or jet physics and moved
//! by point physics. Read from the Xbox 360 build's symbols:
//! `particle_system_new_attached`, `particle_system_initialize`,
//! `particle_system_update`, `particle_system_new_particles`, the
//! `particle_system_new_particle_*` and `particle_system_update_particle_default`
//! functions, `randomize_particle_variables`, `particle_system_render` and
//! `build_sprite_rotational`. What tool's postprocess (`sub_49BFC0`,
//! `sub_49BFE0`) fills in for the game is filled in here.

use crate::math::random_math_halo1::CeRandom;
use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_fields::function_slot_of;
use crate::tag_files::tag_fields::has_flag;
use crate::tag_files::tag_fields::has_flag_after;
use crate::render::render_view::ViewFrame;
use crate::render::render_view::posed_on;
use crate::render::render_blend_halo1::FramebufferBlend;
use crate::bitmaps::bitmap_group_halo1::CeSecondaryDraw;
use crate::bitmaps::bitmap_group_halo1::CeSecondaryMap;
use crate::bitmaps::bitmap_group_halo1::CeSpriteSheet;
use crate::bitmaps::bitmap_group_halo1::read_secondary_map;
use crate::bitmaps::bitmap_group_halo1::read_sprite_sheet;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::dot;
use blam_tags::math::real_math::unit_or_unchanged;
use crate::physics::point_physics::PointPhysics;

pub mod read;
pub use read::*;
pub mod sim;
pub use sim::*;
pub mod draw;
pub use draw::*;

#[cfg(test)]
mod tests;
