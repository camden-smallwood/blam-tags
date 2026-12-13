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

use crate::effects::halo1::random::CeRandom;
use crate::math::color_math::rgb_colors_interpolate;
use crate::math::color_math::RgbInterpolation;
use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_fields::function_slot_of;
use crate::tag_files::tag_fields::has_flag;
use crate::bitmaps::bitmap_images::Image;
use crate::physics::point_physics::PointPhysics;
use crate::render::render_view::ViewFrame;
use crate::render::render_view::posed_on;
use crate::effects::halo1::lights::CeEffectLightDef;
use crate::effects::halo1::lights::CeLight;
use crate::effects::halo1::lights::read_effect_light;
use crate::effects::halo1::particle_systems::CePctlDef;
use crate::effects::halo1::particle_systems::CePctlQuad;
use crate::effects::halo1::particle_systems::CeRunningSystem;
use crate::effects::halo1::particle_systems::MOST_SYSTEM_PARTICLES;
use crate::effects::halo1::particle_systems::UnattachedStart;
use crate::effects::halo1::particle_systems::new_unattached;
use crate::effects::halo1::particle_systems::read_pctl_def;
use crate::effects::halo1::particle_systems::unattached_quads;
use crate::effects::halo1::particle_systems::update_unattached;
use crate::effects::halo1::blend::FramebufferBlend;
use crate::effects::halo1::sprite_sheet::CeSecondaryDraw;
use crate::effects::halo1::sprite_sheet::CeSecondaryMap;
use crate::effects::halo1::sprite_sheet::CeSpriteFrame;
use crate::effects::halo1::sprite_sheet::CeSpriteSheet;
use crate::effects::halo1::sprite_sheet::read_secondary_map;
use crate::effects::halo1::sprite_sheet::read_sprite_sheet;
use crate::effects::halo1::ticks::CeTicks;
use crate::effects::halo1::ticks::PRE_ROLL;
use crate::effects::halo1::ticks::STEP;
use crate::tag_files::tag_fields::argb;
use crate::math::real_math::perpendicular;
use crate::math::real_math::cross;
use crate::math::real_math::dot;
use crate::math::real_math::unit_or_unchanged;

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
#[cfg(any(test, feature = "test-support"))]
pub use draw::*;
