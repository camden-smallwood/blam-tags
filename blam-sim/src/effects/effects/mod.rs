//! Attached effects, as Halo 3's `effect_new_looping` runs them on an object at
//! rest: what each event's parts are, and where they go. Halo 2, Halo 3, ODST,
//! Reach and Halo 4 read and time their effect parts through these.

use blam_tags::math::real_math::perpendicular;

use crate::tag_files::tag_fields::{elements, function_slot_of, has_flag};
use crate::objects::object_functions::FunctionValues;
use crate::objects::object_markers::MarkerFrame;
use blam_tags::math::real_math::{cross, dot, unit_by_reciprocal};

pub mod times;
pub use times::*;
pub mod parts;
pub use parts::*;
pub mod object;
pub use object::*;
pub mod events;
pub use events::*;
pub mod placement;
pub use placement::*;
pub mod rolls;
pub mod projectiles;
