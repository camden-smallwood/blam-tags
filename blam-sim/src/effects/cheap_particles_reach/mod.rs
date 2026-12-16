//! Reach's cheap particles (`cheap_particle_emitter`, `cpem`): one pool of
//! 8192 the card spawns, moves and draws every frame, from emitters that an
//! effect's parts submit while their event runs. Here they run on the
//! processor a preview frame at a time, and draw as one batch after every
//! other transparent. They collide only with what is on screen, which the
//! preview leaves out (see [`CheapField::update`]).

use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_fields::has_flag;
use crate::math::function_definitions::tag_function_at;
use crate::render::render_view::ViewFrame;
use crate::effects::effects::CHEAP_PARTICLE_EMITTER;
use crate::effects::effects::EffectOnsets;
use crate::effects::effects::EffectTimes;
use crate::effects::effects::for_each_attached_part;
use crate::effects::effects::part_frame;
use crate::effects::effects::read_part_placement;
use crate::objects::object_functions::FunctionValues;
use crate::objects::object_functions::object_value;
use crate::objects::object_attachments::attached;
use crate::objects::object_markers::MarkerFrame;
use blam_tags::math::real_math::clamped_unit;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::dot;
use blam_tags::math::real_math::minus;

pub mod cheap_particle_type_library;
pub use cheap_particle_type_library::*;
pub mod cheap_particle_emitters;
pub use cheap_particle_emitters::*;
pub mod cheap_particle_field;
pub use cheap_particle_field::*;

/// `s_cheap_particle_system::k_max_particles`: the ring every emitter writes.
pub const MOST_PARTICLES: usize = 0x2000;
/// `add_emitter`'s room (the 360's 0x82DB1D68, MCC 0x1403E7E10): past it,
/// "too many cheap particle emitters".
pub const MOST_EMITTERS: usize = 200;
/// `shader_setup_global_state` (the 360's 0x82DB2368): the shaders'
/// `delta_time.x` is the frame's, at most this.
pub const MOST_SHADER_STEP: f32 = 0.5;
/// `s_emitter::spawn`'s string id 440: the spawn rate reads the emitter's
/// scale.
pub const ALPHA: &str = "alpha";
/// What `effects_submit_cheap_attachments` (the 360's 0x82EA9570) passes for
/// an effect with no lightprobe; the preview has none [inferred: the game's
/// sample is a level's lightmap].
pub const NO_PROBE_INTENSITY: f32 = 1.0;
/// `postprocess`'s textures for an emitter that names none.
pub const DEFAULT_POSITION: &str = "shaders\\default_bitmaps\\bitmaps\\random_in_sphere";
pub const DEFAULT_VELOCITY: &str = "shaders\\default_bitmaps\\bitmaps\\random_in_sphere_center_biased";

/// `cheap_particle_emitter_flags`, by option name.
pub const CORRELATE: &str = "correlate position and velocity";
pub const POSITION_LOCAL: &str = "position texture in local space";
pub const VELOCITY_LOCAL: &str = "velocity texture in local space";
pub const NORMALIZE: &str = "normalize velocity before scaling";
pub const ROTATE_UP: &str = "randomly rotate emitter about up vector";

/// The type texture's rows (`cheap_particles_common.hlsl`'s `TYPE_DATA_*`).
pub const PHYSICS: usize = 0;
pub const COLLISION: usize = 1;
pub const COLOR0: usize = 2;
pub const FADE: usize = 3;
pub const RENDER: usize = 4;

/// `cheap_particles_initialize.hlsl`: an empty slot, `(0, 0, 0, 2)` and
/// `(0, 1, 0, 0)`, dead by its age.
pub const EMPTY: CheapParticle = CheapParticle {
    position: [0.0; 3],
    age: 2.0,
    velocity: [0.0, 1.0, 0.0],
    delta_age: 0.0,
    parameters: [0; 4],
};

/// HLSL's `frac`.
pub fn frac(x: f32) -> f32 {
    x - x.floor()
}

/// HLSL's `sign`: 0 at 0, which Rust's `signum` is not.
pub fn sign(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}
