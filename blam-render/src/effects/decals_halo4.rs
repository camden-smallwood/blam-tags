//! The decal rules of Halo 4 and Halo 2 Anniversary's multiplayer for
//! [`DecalLayer`] (`DecalManager::RenderDecals`, M 0x14025EC50, X 0x82A46458).
//!
//! - **Two calls.** `RenderDecals(false)` after the surfaces' albedo, into the
//!   albedo and normal targets; `RenderDecals(true)` over the lit picture before
//!   the water. A decal draws in the one its definition's flag bit 0, `render
//!   in transparents pass`, names (`DecalSystem::Render`, M 0x14025E860): that
//!   is `DecalMesh::pass`.
//! - **Visibility.** None: the game walks its lists and tests that flag alone,
//!   neither cluster nor volume nor distance (Halo 4 Sapien 0x14050BEC0, H2AMP
//!   Sapien 0x14050A050).
//! - **Age.** The vertex stage reads the time a decal was made from the vertex
//!   and darkens it by the share of its life that has passed. A placed one is
//!   as new.

use blam_sim::structures::structure_runtime_decals::DecalSystemDefinition;
use blam_tags::TagKey;
use blam_tags::game::GameId;
use blam_tags::render_geometry::LevelVertexLayout;

use crate::effects::decals::{DecalLayer, DecalRules, DecalStage, embedded_decal};
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_stages::OverrideValue;
use crate::render::views::game_views::Halo4Game;
use crate::render_methods::gen3_entries::H4_DECAL;
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::MaterialEntry;

/// Seconds a decal takes to fade out. The game gives the system's `material
/// shader fade time` and a clock that starts with the decal; the clock here is
/// the level's, so a placed one gets a life that no session uses up.
const ENDLESS: [f32; 4] = [1.0e30, 0.0, 0.0, 0.0];

/// Halo 4 or Halo 2 Anniversary. The two draw their decals alike.
#[derive(Debug, Clone, Copy)]
pub struct H4DecalRules {
    pub game: GameId,
}

impl DecalRules for H4DecalRules {
    fn material(&self, cx: &MaterialBuild<'_>, tag: &TagKey, system: &DecalSystemDefinition, decal: u16, image: Option<u32>) -> Option<MaterialEntry> {
        embedded_decal(cx, tag, system, decal, image, "actual material?", H4_DECAL)
    }

    fn stages(&self) -> &'static [DecalStage] {
        &[DecalStage::Albedo, DecalStage::Lit]
    }

    /// Its position has a w, the time the decal was made; the vertex stage sets
    /// it to 1 before it projects (`entrypoints/decals.fxh`,
    /// `default_world_vs`).
    fn layout(&self) -> LevelVertexLayout {
        LevelVertexLayout::Halo4World
    }

    /// The pieces are plain triangles, corner after corner.
    fn triangles(&self, indices: &[u16]) -> Vec<u32> {
        indices.iter().map(|&index| u32::from(index)).collect()
    }

    fn draws_every_decal(&self) -> bool {
        true
    }

    fn constants(&self) -> Vec<(&'static str, OverrideValue)> {
        vec![("vsCurrentTimeLifetime", OverrideValue::Vec4(ENDLESS))]
    }
}

fn slot(stage: DecalStage) -> Halo4Slot {
    match stage {
        DecalStage::Albedo | DecalStage::Bump => Halo4Slot::Decals,
        DecalStage::Lit => Halo4Slot::DecalsLit,
    }
}

impl FrameFeature<Halo4Game> for DecalLayer<H4DecalRules> {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        self.push(cx, 0.0, out, slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two calls and nothing between: a decal of these games writes color
    /// and normal in one draw.
    #[test]
    fn a_decal_is_drawn_in_one_of_two_calls() {
        let rules = H4DecalRules { game: GameId::Halo4 };
        assert_eq!(rules.stages(), [DecalStage::Albedo, DecalStage::Lit]);
        assert!(slot(DecalStage::Albedo) < slot(DecalStage::Lit));
        assert_eq!(rules.triangles(&[0, 1, 2, 2, 1, 3]), [0, 1, 2, 2, 1, 3]);
    }

    /// Even after a day the share of a placed decal's life that has passed
    /// darkens nothing.
    #[test]
    fn a_placed_decal_does_not_age() {
        let rules = H4DecalRules { game: GameId::Halo2Amp };
        let constants = rules.constants();
        let [("vsCurrentTimeLifetime", OverrideValue::Vec4([life, ..]))] = constants.as_slice() else { panic!("one constant") };
        assert!(1.0 - 86_400.0 / life == 1.0);
        assert!(rules.draws_every_decal());
    }
}
