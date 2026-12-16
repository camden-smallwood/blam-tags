//! Halo 2's, Halo 3's and Reach's cloth (Halo 4 runs Reach's): a sheet of
//! points kept apart by links, pinned to markers and blown by the wind. The tag
//! holds only the sheet's size; `tool.exe` works the rest out, so it is worked
//! out here the same way.

use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_fields::has_flag;
use crate::tag_files::tag_fields::object_block;
use crate::render::render_view::posed_on;
use crate::effects::effects::marker_name;
use crate::objects::object_markers::MarkerFrame;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::dot;
use blam_tags::math::real_math::minus;
use blam_tags::math::real_math::unit_or_unchanged;
use crate::math::random_math::lcg_step;

pub mod rules;
pub use rules::*;
pub mod wind;
pub use wind::*;
pub mod links;
pub use links::*;
pub mod read;
pub use read::*;
pub mod sim;
pub use sim::*;
pub mod geometry;
pub use geometry::*;
pub mod cloth_rules_halo2;
pub mod cloth_rules_halo3;
pub mod cloth_rules_reach;
