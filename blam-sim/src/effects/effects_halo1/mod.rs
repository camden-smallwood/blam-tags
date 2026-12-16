//! Halo CE's effects on an object: the `effect` tags `attachments_new` hangs
//! on a marker through `effect_new_looping`, and the `particle`s their events
//! let go (`effect_generate_particles`), stepped by `particles_update` and drawn
//! by `render_particles` through the `effect` shaders of the kit's `fx` folder.
//! Everything read from the Xbox 360 build's symbols (HCEX_Release); what the
//! tags on disk lack, tool's postprocess (`haloce_mcc_tool`) bakes as noted.
//!
//! One departure on purpose: the game makes no effect or particle system
//! particle outside a level, since `particle_new` (0x8373e808) and
//! `particle_system_new_particles` (0x83739cc0) need a leaf or cluster to put
//! it in. The preview has no level, and simulates as though the object stood
//! in one.

use crate::math::random_math_halo1::CeRandom;
use blam_tags::math::color_math::rgb_colors_interpolate_halo1;
use blam_tags::math::color_math::RgbInterpolation;
use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_fields::function_slot_of;
use crate::tag_files::tag_fields::has_flag;
use crate::bitmaps::bitmap_images::Image;
use crate::physics::point_physics::PointPhysics;
use crate::render::render_view::ViewFrame;
use crate::render::render_view::posed_on;
use crate::objects::lights_halo1::CeEffectLightDef;
use crate::objects::lights_halo1::CeLight;
use crate::objects::lights_halo1::read_effect_light;
use crate::effects::particle_systems_halo1::CePctlDef;
use crate::effects::particle_systems_halo1::CePctlQuad;
use crate::effects::particle_systems_halo1::CeRunningSystem;
use crate::effects::particle_systems_halo1::MOST_SYSTEM_PARTICLES;
use crate::effects::particle_systems_halo1::UnattachedStart;
use crate::effects::particle_systems_halo1::new_unattached;
use crate::effects::particle_systems_halo1::read_pctl_def;
use crate::effects::particle_systems_halo1::unattached_quads;
use crate::effects::particle_systems_halo1::update_unattached;
use crate::render::render_blend_halo1::FramebufferBlend;
use crate::bitmaps::bitmap_group_halo1::CeSecondaryDraw;
use crate::bitmaps::bitmap_group_halo1::CeSecondaryMap;
use crate::bitmaps::bitmap_group_halo1::CeSpriteFrame;
use crate::bitmaps::bitmap_group_halo1::CeSpriteSheet;
use crate::bitmaps::bitmap_group_halo1::read_secondary_map;
use crate::bitmaps::bitmap_group_halo1::read_sprite_sheet;
use crate::game::game_time_halo1::CeTicks;
use crate::game::game_time_halo1::PRE_ROLL;
use crate::game::game_time_halo1::STEP;
use crate::tag_files::tag_fields::argb;
use blam_tags::math::real_math::perpendicular;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::dot;
use blam_tags::math::real_math::unit_or_unchanged;

pub mod read;
pub use read::*;
pub mod place;
pub use place::*;
pub mod events;
pub use events::*;
pub mod sim;
pub use sim::*;
pub mod draw;
pub use draw::sprite_basis as ce_sprite_basis;
pub mod particle;
pub mod simulations;
#[cfg(any(test, feature = "test-support"))]
pub use draw::*;

#[cfg(test)]
mod tests;
