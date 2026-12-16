//! Ares `game/players`: player spawns.

use crate::tag_files::BackendTags;

/// The scenario's first `player starting locations` element: its position
/// and the yaw it faces (`facing`, an euler pair from Halo 3 on, one angle
/// in Halo CE and Halo 2), none when the block is empty or will not read.
pub fn first_player_spawn(provider: &BackendTags, scenario: &str) -> Option<([f32; 3], f32)> {
    let tag = provider.read_tag("scenario", scenario).ok()?;
    let root = tag.root();
    let start = root.field("player starting locations")?.as_block()?.iter().next()?;
    let p = start.read_point3d("position");
    let yaw = start.read_real("facing").unwrap_or_else(|| start.read_euler2d("facing").yaw);
    Some(([p.x, p.y, p.z], yaw))
}
