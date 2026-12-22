//! The director and its cameras: first person, following, orbiting (Ares `camera/`):
//! each game's camera numbers ([`camera_rules`]), what each camera hands the
//! view ([`observer`]), the fly-through camera ([`flying_camera`]) and the
//! model viewer's orbit ([`orbiting_camera`]).

pub mod camera_rules;
pub mod flying_camera;
pub mod observer;
pub mod orbiting_camera;
