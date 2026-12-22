//! Tools' struct new procs: the values a game's tools give a new tag beyond
//! the zero-filled defaults. Placement-new of a struct calls its vtable's
//! `new_proc` (faux `c_tag_struct_vtable_interface::on_new_thunk`,
//! `tag_group_definitions.h:358`), and `tag_new_explicit` places a new tag's
//! root with `call_new_procs` (`tag_groups.cpp:2347`).
//!
//! Each proc ports one of the tools', cites its address, and lives with its
//! type (`render_methods/render_method_definitions.rs` for the render-method
//! subclasses), as the weapon postprocess does in `WeaponDefinition::postprocess`.
//! [`apply_new_procs`] is a separate step after `TagFile::new`, which builds
//! the zero-filled tag.

use blam_tags_core::TagFile;
use blam_tags_core::game::GameId;

use crate::render_methods::render_method_definitions::apply_render_method_new_procs;

/// Give a tag `TagFile::new` just built the values `game`'s tools give a new
/// tag of its group. Every other game and group is left as it is.
pub fn apply_new_procs(tag: &mut TagFile, game: GameId) {
    apply_render_method_new_procs(tag, game);
}
