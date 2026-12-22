//! Halo CE's detail objects: a collection's types of sprite, each a
//! billboard standing on its bottom edge, painted on the ground by Sapien's
//! brush (MCC `haloce_mcc_sapien`'s `detail_object_tool_handler.cpp`).
//!
//! The game draws each instance as a quad of its type's sprite, turned to the
//! viewer in its vertex shader (`detail_object_type0` and `type1.vsh`). Baked
//! here, for Solid and Textured, it faces an eye looking along +Y, where the
//! screen-facing and viewer-facing kinds stand alike.

mod read;

use blam_tags_definitions::runtime::TagReference;

use super::detail_object_tool_handler_halo1::Instance;

/// A `detail_object_collection` with its sprite plate, finished as the game
/// finishes it at load (`detail_object_collection_postprocess`, 0x5A9200): what
/// a level draws its palette entry from, and the collection opened by itself.
/// It has a type and a plate, or it is not made.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HaloCeCollection {
    /// `global z offset`, which a level lays under its instances
    /// (`DetailObjects::with_palette`).
    pub z_offset: f32,
    /// `collection type`: its quads stand parallel to the screen, else they
    /// turn to the viewer.
    pub screen_facing: bool,
    pub sprite_plate: TagReference,
    pub plate: Plate,
    pub types: Vec<DetailType>,
    /// Where the preview stands each detail object: none as read.
    pub instances: Vec<Instance>,
}

/// One `types` element.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DetailType {
    pub name: String,
    /// The plate's sequence it shows.
    pub sequence: usize,
    /// Where that sequence's sprites start among those of every sequence in
    /// order, as the vertex shader's table lists them, and how many they are.
    /// The load step writes both (0x5A9330, bytes 34 and 35 of the type).
    pub first_frame: usize,
    pub frame_count: usize,
    /// World units per texel of its sprite.
    pub size: f32,
    pub near_fade: f32,
    pub far_fade: f32,
    /// `minimum color` and `maximum color`.
    pub colors: [[f32; 3]; 2],
    /// `interpolate color in hsv`, and `...more colors`, which takes the hue
    /// the long way round.
    pub hsv: bool,
    pub more_colors: bool,
    pub color_override: f32,
    /// `ambient color`, alpha first, each 0 to 1.
    pub ambient: [f32; 4],
}

/// The sprite plate: its sprites by sequence, and each image's size, which
/// sizes a sprite drawn from it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Plate {
    pub sequences: Vec<Vec<Sprite>>,
    pub images: Vec<[f32; 2]>,
}

/// A sprite: its image and its bounds on it, `[left, right, top, bottom]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sprite {
    pub image: usize,
    pub bounds: [f32; 4],
}

impl HaloCeCollection {
    /// Whether type `index` has a sprite to draw.
    pub fn draws(&self, index: usize) -> bool {
        self.types
            .get(index)
            .and_then(|kind| self.plate.sequences.get(kind.sequence))
            .is_some_and(|sprites| !sprites.is_empty())
    }
}
