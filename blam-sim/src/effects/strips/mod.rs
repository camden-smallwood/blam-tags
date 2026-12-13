//! Halo 3's beams and contrails: ribbons, crosses and tubes of profiles. A beam
//! is worked out whole each frame; a contrail leaves profiles behind as its
//! location moves, so one on a still object draws nothing, as in the game.

use crate::tag_files::tag_fields::{elements, has_flag};
use crate::render::render_view::{ViewFrame, posed_on};
use crate::effects::effects::{
    EffectOnsets, EffectTimes, for_each_attached_part, part_frame, read_part_placement,
};
use crate::objects::object_functions::FunctionValues;
use crate::effects::particles::{
    ParticleCorner, SpriteShader, lightmap_tint, particle_exposure,
};
use crate::objects::object_attachments::attached;
use crate::objects::object_markers::MarkerFrame;
use crate::math::real_math::{clamped_unit, cross, dot, minus};
use crate::math::random_math::{high24_over_2_24, lcg_step};

pub mod load;
pub use load::*;
pub mod contrail;
pub mod field;
pub mod geometry;
pub use field::*;
