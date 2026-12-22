//! Reach's sky objects as `adjust_sky_object_position` moves them: a sky
//! model that attaches to the camera, and its parallax.

use blam_tags::game::GameId;

use crate::objects::object_definitions::Halo3ObjectModel;
use crate::tag_files::BackendTags;

/// The part of the way from the camera to a camera-attached sky's root that
/// its drawn root keeps: 0 on the camera, 1 where it was placed. `stored` is
/// `Sky parallax percent`, which `get_object_values` (haloreach_tag_debug
/// 0x830701B8) cuts to a byte.
///
/// `adjust_sky_object_position` moves the sky by `(camera − root) × (1 −
/// parallax)` each frame it draws. Halo 4 (Sapien 0x140C7BB20) and Halo 2
/// Anniversary (Sapien 0x140C7A190) move that frame's skinning alone, so the
/// parallax holds. Reach (Sapien 0x140BAE970) also moves the object's own
/// nodes (0x1410842C0), and nothing puts a resting object's back: only an
/// object that asked for motion computes its nodes again (0x141084330), which
/// a scenery does for an animation of more than one frame (`scenery_update`,
/// haloreach_tag_debug 0x82CA9B08), and the frame interpolation hands a
/// resting object its stored nodes (0x1406FC160). Each frame then starts from
/// the last one's root and leaves `parallax` of the way, so the sky comes to
/// rest on the camera whatever its parallax, short of the byte's 255.
///
/// Deviation: Reach's sky is drawn at that rest. In the game it gets there
/// over some frames, and trails a moving camera by `parallax / (1 −
/// parallax)` of one frame's motion.
pub fn drawn_sky_parallax(game: GameId, stored: f32, animated: bool) -> f32 {
    let byte = (stored * 255.0) as u8;
    let accumulates = game == GameId::HaloReach && !animated;
    if accumulates && byte < u8::MAX { 0.0 } else { f32::from(byte) / 255.0 }
}

/// A sky's [`drawn_sky_parallax`] where its model sets `If sky attaches to
/// camera` (by name, from the model tag's own layout), else `None`.
pub fn sky_camera_parallax(provider: &BackendTags, scenery: &str) -> Option<f32> {
    let tag = provider.read_tag("scenery", scenery).ok()?;
    let model = tag.root().field("object").and_then(|f| f.as_struct())?.read_tag_ref_path("model")?;
    let model = provider.read_tag("model", &model).ok()?;
    let root = model.root();
    let attached = root.read_flag_names("flags")?.iter().any(|(_, name)| name.starts_with("If sky attaches to camera"));
    // Only a model with an animation graph can play a sky's animation.
    let animated = root.read_tag_ref_path("animation").is_some_and(|graph| !graph.is_empty());
    attached.then(|| drawn_sky_parallax(provider.game(), root.read_real("Sky parallax percent").unwrap_or(0.0), animated))
}

/// How a sky at the origin follows the camera, its parts and all that hangs on
/// it alike: its root node's place and its [`sky_camera_parallax`]. `None` for
/// one that does not.
pub fn sky_follow(provider: &BackendTags, scenery: &str, model: &Halo3ObjectModel) -> Option<([f32; 3], f32)> {
    let parallax = sky_camera_parallax(provider, scenery)?;
    let root = model.nodes.first().map_or([0.0; 3], |node| node.bind_translation);
    Some((root, parallax))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The engine's own steps: each frame moves the root by `(camera −
    /// root) × (1 − parallax)`, from the last frame's root where the game
    /// moves the object's nodes too (a resting Reach sky), else from the
    /// placed root. [`drawn_sky_parallax`] is where a still camera's frames
    /// end.
    #[test]
    fn the_drawn_parallax_is_where_the_games_frames_settle() {
        let (placed, camera) = (40.0_f32, 240.0_f32);
        for (game, animated, accumulates) in [
            (GameId::HaloReach, false, true),
            (GameId::HaloReach, true, false),
            (GameId::Halo4, false, false),
            (GameId::Halo2Amp, false, false),
        ] {
            for stored in [0.0_f32, 0.25, 0.6, 1.0] {
                let parallax = f32::from((stored * 255.0) as u8) / 255.0;
                let mut node = placed;
                let mut drawn = placed;
                for _ in 0..64 {
                    drawn = node + (camera - node) * (1.0 - parallax);
                    if accumulates {
                        node = drawn;
                    }
                }
                let ours = placed + (camera - placed) * (1.0 - drawn_sky_parallax(game, stored, animated));
                assert!((ours - drawn).abs() < 1e-3, "{game:?} animated {animated} parallax {stored}: {ours} against the game's {drawn}");
            }
        }
    }

    /// The controls of the rule above: at 0.6 a resting Reach sky rides the
    /// camera where Halo 4's keeps 0.6 of the way, and a full byte leaves
    /// either where it was placed.
    #[test]
    fn a_resting_reach_sky_rides_the_camera() {
        assert_eq!(drawn_sky_parallax(GameId::HaloReach, 0.6, false), 0.0);
        assert!((drawn_sky_parallax(GameId::Halo4, 0.6, false) - 0.6).abs() < 1e-6);
        for game in [GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            assert_eq!(drawn_sky_parallax(game, 1.0, false), 1.0, "{game:?}");
        }
    }
}
