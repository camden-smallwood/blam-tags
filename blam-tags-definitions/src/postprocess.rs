//! Tool's tag postprocess: what tool computes when it loads a tag, and so
//! what the game reads, but loose tags don't hold. Halo 3's tool fills every
//! weapon barrel's `runtime_*_rate` from its times on load; on disk they are 0.
//!
//! Each proc ports one of tool's, cites its address, and lives with its type
//! (`items/weapon_definitions.rs` for the weapon). Decoding stays a faithful
//! copy of the tag; [`postprocess_group`] is a separate step, as tool runs
//! postprocess after loading and fixup (`tag_groups.cpp`).

use blam_tags::game::GameId;

use crate::items::weapon_definitions::WeaponDefinition;
use crate::runtime::TagGroupValue;

/// What postprocessing did.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PostprocessReport {
    /// The procs that ran, `group: game tool address`.
    pub applied: Vec<String>,
    /// A group whose tool postprocess isn't ported for this game: the
    /// runtime fields it fills stay as the tag holds them.
    pub not_ported: Vec<String>,
}

/// Run tool's postprocess for a decoded tag of `group`.
pub fn postprocess_group(group: &str, game: GameId, value: &mut dyn TagGroupValue, report: &mut PostprocessReport) {
    let any = value.as_any_mut();
    match group {
        "weapon" => {
            if let Some(w) = any.downcast_mut::<WeaponDefinition>() {
                w.postprocess(game, report);
            }
        }
        _ => {}
    }
}
