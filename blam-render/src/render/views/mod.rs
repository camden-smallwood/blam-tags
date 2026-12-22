//! Ares `render/views/`: the view (`c_view`) and its draws, the views a frame renders (the player's view of a level,
//! its ODST and Reach variants, an object's view), the object viewer, and the present gate.

pub mod object_view;
pub mod object_view_halo1;
pub mod object_view_halo2;
pub mod object_view_halo4;
pub mod object_view_reach;
pub mod render_object_view;
pub mod render_object_view_draws;
pub mod render_player_view;
pub mod render_player_view_halo1;
pub mod render_player_view_halo2;
mod render_player_view_halo2_preload;
pub mod render_player_view_halo4;
pub mod render_player_view_odst;
mod render_player_view_preload;
pub mod render_player_view_reach;
pub mod render_view;
pub mod render_view_present;
#[cfg(test)]
mod riverworld_cannon_tests;
