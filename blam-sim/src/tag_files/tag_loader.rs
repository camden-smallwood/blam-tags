//! What the simulation reads tags through: the host's reader (Baboon's
//! `TagReader`), which keeps what one load has read, holds unsaved edits in
//! place of their files, and decodes bitmaps the way its renderer uploads
//! them.

use std::sync::Arc;

use blam_tags::TagFile;
use blam_tags::game::GameId;

use crate::bitmaps::bitmap_images::{Gen3Bitmap, Image, SamplerKind};
use crate::effects::particles::SpriteShader;
use crate::game::game_rules::SimRules;

/// A load's tag reader.
pub trait TagLoader {
    /// The kit's game, where the source knows it.
    fn game(&self) -> Option<GameId>;

    /// `reference`'s tag of `extension` and `group`, read once per load.
    fn load(&self, reference: &str, extension: &str, group: [u8; 4]) -> anyhow::Result<Arc<TagFile>>;

    /// What the kit's game's simulation does differently.
    fn rules(&self) -> &'static SimRules;

    /// Notes something the load left out, for the host to show.
    fn note(&self, note: String);

    /// The bitmap at `path`, image `index`, decoded in the shape `kind`
    /// samples (the host's `decode_image`).
    fn decode_image(&self, path: &str, kind: SamplerKind, index: usize) -> Option<Image>;

    /// The bitmap at `path`, image `index`, as a gen3 pass binds it: decoded
    /// once per load, with its stored levels (the host's `read_gen3_bitmap`).
    fn read_gen3_bitmap(&self, path: &str, index: i16, kind: SamplerKind) -> Option<Gen3Bitmap>;

    /// A particle's sprite shader read from its render method (the host's:
    /// it resolves the method and decodes its maps).
    fn read_sprite_shader(&self, shader: blam_tags::TagStruct<'_>) -> Option<SpriteShader>;

    /// Whether group `group` is `ancestor` or descends from it in `game`'s
    /// definitions (the host's bundled group hierarchy).
    fn group_is_a(&self, game: GameId, group: u32, ancestor: u32) -> bool;

    /// The reader itself, for a host hook that needs its own type back.
    fn as_any(&self) -> &dyn std::any::Any;
}
