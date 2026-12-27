//! Ares `render/views/`: the view (`c_view`), what one view of each game works
//! out, the five game frames with their loaders, the plain look, and the
//! present gate.
//!
//! A level and a lone object of one game have the same frame and the same
//! loader. [`game_load`] is the one place that turns a game into its loader.

use blam_tags::game::GameId;

use crate::main::preview_load::GameLoad;

pub mod game_views;
pub mod render_plain_frame;
pub mod render_player_view;
pub mod render_player_view_halo1;
pub mod render_player_view_halo1_load;
pub mod render_player_view_halo2;
pub mod render_player_view_halo2_load;
pub mod render_player_view_halo4;
pub mod render_player_view_halo4_load;
pub mod render_player_view_load;
pub mod render_player_view_odst;
pub mod render_player_view_reach;
pub mod render_player_view_reach_load;
pub mod render_view;
pub mod render_view_frame;
pub mod render_view_present;

/// How a preview is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Look {
    /// As the game draws it.
    Game,
    /// Without the game's shaders.
    Plain,
}

/// The loader of a game's worlds. `game` `None`: a tag of no known game. That,
/// Campaign Evolved and Halo 5 have no frame of their own and get the plain
/// one, whatever `look` says. So do the 1999 Halo CE tools, whose own look the
/// plain frame draws.
pub fn game_load(game: Option<GameId>, look: Look) -> &'static dyn GameLoad {
    let plain = &render_plain_frame::PLAIN_LOAD;
    let Some(game) = game else { return plain };
    match (look, game) {
        (Look::Plain, _) | (Look::Game, GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest) => plain,
        (Look::Game, GameId::HaloCe) => &render_player_view_halo1_load::HALO1_LOAD,
        (Look::Game, GameId::Halo2) => &render_player_view_halo2_load::HALO2_LOAD,
        (Look::Game, GameId::Halo3) => &render_player_view_load::HALO3_LOAD,
        (Look::Game, GameId::Halo3Odst) => &render_player_view_odst::ODST_LOAD,
        (Look::Game, GameId::HaloReach) => &render_player_view_reach_load::REACH_LOAD,
        (Look::Game, GameId::Halo4) => &render_player_view_halo4_load::HALO4_LOAD,
        (Look::Game, GameId::Halo2Amp) => &render_player_view_halo4_load::H2A_LOAD,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_world::WorldKind;

    /// Each game's world goes to its own frame. Campaign Evolved, Halo 5 and a
    /// tag of no game take the plain one, as every game does under the plain
    /// look.
    #[test]
    fn a_preview_routes_to_its_games_frame() {
        let same = |a: &'static dyn GameLoad, b: &'static dyn GameLoad| {
            [WorldKind::Level, WorldKind::Object].into_iter().all(|kind| std::ptr::eq(a.layers(kind), b.layers(kind)))
        };
        let plain: &'static dyn GameLoad = &render_plain_frame::PLAIN_LOAD;
        let games: [(GameId, &'static dyn GameLoad); 7] = [
            (GameId::HaloCe, &render_player_view_halo1_load::HALO1_LOAD),
            (GameId::Halo2, &render_player_view_halo2_load::HALO2_LOAD),
            (GameId::Halo3, &render_player_view_load::HALO3_LOAD),
            (GameId::Halo3Odst, &render_player_view_odst::ODST_LOAD),
            (GameId::HaloReach, &render_player_view_reach_load::REACH_LOAD),
            (GameId::Halo4, &render_player_view_halo4_load::HALO4_LOAD),
            (GameId::Halo2Amp, &render_player_view_halo4_load::H2A_LOAD),
        ];
        for (game, own) in games {
            assert!(same(game_load(Some(game), Look::Game), own), "{game:?}");
            assert!(!same(game_load(Some(game), Look::Game), plain), "{game:?} has a frame of its own");
            assert!(same(game_load(Some(game), Look::Plain), plain), "{game:?} under the plain look");
        }
        for game in [Some(GameId::CampaignEvolved), Some(GameId::Halo5), None] {
            assert!(same(game_load(game, Look::Game), plain), "{game:?}");
        }
    }
}
