//! Ares `render/views/`: the views a frame renders (the player's view of a level, its ODST variant, an object's view), by game.

pub mod object_view;
pub mod object_view_reach;
pub mod render_player_view;
pub mod render_player_view_odst;
pub mod render_player_view_reach;
#[cfg(test)]
mod riverworld_cannon_tests;
