//! Where decorators stand: one placement, as the game keeps it. No Ares file
//! of this name: Ares keeps a placement inside the decorator BSP block
//! (`decorators/decorator_definitions`); the brush that stands them is
//! [`super::decorator_placement_reach`].

/// One decorator stood on the ground, as the game's placement keeps it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placement {
    pub type_index: usize,
    pub position: [f32; 3],
    /// A unit quaternion, `[x, y, z, w]`.
    pub rotation: [f32; 4],
    pub scale: f32,
    /// How far the wind moves it, from the type's wind range.
    pub motion: f32,
    /// The type's three colours mixed at random.
    pub tint: [f32; 3],
    /// How far its colour leans toward the ground's.
    pub ground_tint: f32,
}
