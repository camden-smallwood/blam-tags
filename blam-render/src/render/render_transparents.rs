//! Shared description of a sorted transparent stage.

use crate::render::render_frame_ids::StageId;
use crate::render::render_instance::DrawableTags;
use crate::render::render_stages::{DrawOrder, DrawStage, Read, StageDesc, TargetSet};
use crate::render_methods::render_method_submit::EntryName;

/// Decals drawn after static lighting (`_pass_post_static_lighting`). Decals
/// drawn after albedo carry [`DrawableTags::DECAL`]. A B-8 bit, past B-2's
/// seven (`scene/instance.rs`).
pub const DECAL_LIT: DrawableTags = DrawableTags::DECAL_LIT;
/// Post-albedo decals that bump-modulate: their second draw, into the
/// normal target (Ares `decals.cpp:3329`).
pub const DECAL_BUMP: DrawableTags = DrawableTags::DECAL_BUMP;

// ---------------------------------------------------------------- transparents

/// The entry the level frame's sorted transparents stage asks materials
/// for (B-6's `level_frame::TRANSPARENT`; a structure material answers it
/// with entry 3, `static_per_pixel`, rewritten per part: the transparent
/// callbacks pass entry 3, 1-h3 §2.3).
pub const TRANSPARENT_ENTRY: EntryName = EntryName("halo3_transparent");

/// The sorted transparent stage. The caller supplies the surfaces to select
/// and effects are added as ranges from that view's record list.
pub fn transparents_stage(id: StageId, targets: TargetSet, entry: EntryName) -> StageDesc {
    let reads = targets.depth.map(|depth| (depth, Read::Material)).into_iter().collect();
    StageDesc {
        depth_read_only: targets.depth.is_some(),
        targets,
        reads,
        ..StageDesc::draw(id, DrawStage { entry, order: DrawOrder::BackToFront, ..DrawStage::default() })
    }
}
