//! Halo 4's and Halo 2 Anniversary multiplayer's instance imposters: the BSP
//! connect's build (`blam_sim::structures::structure_instance_imposters_reach`,
//! Reach's builder, which theirs is taken to be `[inferred]`) drawn in the
//! single-pass lighting stage (stage 5: decorators and imposters, packed RGBk
//! into the albedo), then moved into the light by stage 12's composite where
//! their stencil bit 7 is set. What a view draws of them, and the stage, are
//! every game's
//! ([`InstanceImposters`](super::structure_instance_imposters::InstanceImposters));
//! here is their own pass.
//!
//! # The draw (`c_imposter_renderer::render_instances` X `0x82A980F8`)
//!
//! Explicit 117 (`rasterizer_globals.explicit shaders[117]`,
//! `explicit_shaders\imposters\render_instance_imposter`) on vertex type 26,
//! its `_default` technique (the polygon) for every imposter but the cards,
//! `albedo` (the card) for the cards, each on its `structure_instance_imposter`
//! pass. The polygon's color is `rgb · 2^(a · 63.75 − 31.75) · brightness.x`
//! with `brightness` = the instance's `imposter brightness` + 1; the pixel
//! stage writes `PackRGBk(color)` into the albedo and the encoded normal
//! into the normal. Z test and write, back faces culled: Halo 4 Sapien
//! `0x140C449D0` sets cull mode 2 (`0x140C44A20`, setter `0x140BFEC60`) before
//! it draws the instances (`0x140C44BA0`), Halo 2 Anniversary Sapien
//! `0x140C42FD0` the same (`0x140C431A0`). Stencil mode 9 (stamps 0xA0: bit 7
//! is stage 12's composite test).
//!
//! The vertex is Reach's
//! ([`structure_instance_imposters_reach`](super::structure_instance_imposters_reach):
//! four floats of world position, the color dword's little-endian bytes read
//! as `R8G8B8A8_UNORM`), the mesh compression the identity
//! (`vs_mesh_position_compression_scale` 1, `_offset` 0).
//!
//! An imposter whose instance still draws uses mode 20 at
//! `0xA0 | (instance byte >> 4)` (tag_test: H4 `0x1408A2AD0`, H2AMP
//! `0x14089F9D0`), so the two pass at complementary pixels; bit 7 is stamped
//! either way. One whose instance is gone stamps mode 9.
//! A group no cluster lists (`cluster count` 0) is left out at placing, as
//! the game's collector never reaches it (`AddInstanceGroupsToVisibilityViaFrusta`, X
//! `0x82AA1450`, M `0x14077D4F0`, A `0x140774680`).
//!
//! # Which clusters reach an imposter
//!
//! `c_visibility_collection::collect_structure_elements_from_regions` (X
//! `0x8385C2D8`) walks the view's visibility region cluster by cluster and,
//! for each whose `instance imposter cluster mopp index` (cluster `+0x42`)
//! is set, calls `AddInstanceGroupsToVisibilityViaFrusta` for that cluster
//! alone: its MOPP is queried with each of the cluster's volumes, and each
//! group hit (once per BSP, a bit set over the groups) gives its members
//! to `visibility_add_all_structure_instances_to_global_list` (X
//! `0x82A8FAE0`; `visibility_add_instance_group_members_r4` in M) or
//! `visibility_add_structure_instances_to_global_list` (X `0x82A93030`; M
//! `0x14077F010`, a group's own MOPP's hits), both of which add a member's
//! own imposter through `MaybeAddInstanceImposter` (X `0x82A93390`, called
//! from those two alone). `0x82A93030` is called from
//! `AddInstanceGroupsToVisibilityViaFrusta` alone; `0x82A8FAE0` also from
//! `AddAllInstanceGroupsToVisibility` (X `0x8385C220`, every group of the
//! BSP), the collection's debug branch, still taken per visible cluster. So
//! no imposter draws unless the walk reached a cluster that lists its group.
//!
//! The code can also hand a far group over whole
//! (`visibility_add_structure_instance_impostor_group_to_global_list`, X
//! `0x8385CB40`, M `0x14077EC90`, A `0x140775E20`), but never does: the byte
//! that forbids it starts at 1 and nothing writes it (Halo 4 Sapien
//! `0x14277DDD4`, read at `0x140B44013` and `0x140B441E5`; Halo 2 Anniversary
//! Sapien `0x142782264`, read at `0x140B48713`). Every imposter goes by its own
//! instance's distance and byte (`0x140B44CA0`).

use std::sync::Arc;

use blam_shade::shader_library::engine_shaders::{HALO4_RENDER_INSTANCE_IMPOSTER, HALO4_RENDER_INSTANCE_IMPOSTER_ALBEDO};
use blam_shade::uniform_writer::UniformValue;

use crate::rasterizer::rasterizer_stencil_modes::StencilMode;
use crate::rasterizer::rasterizer_states::{CullKey, PassState};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::shader_pass::ShaderPass;
use crate::structures::structure_instance_imposters::{CardAtlas, instance_imposter_pass};

/// The state imposters draw in (module doc): both targets written.
fn imposter_state() -> PassState {
    PassState {
        depth_write: true,
        cull: CullKey::BACK,
        stencil: StencilMode::Halo4(9).key(),
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8, wgpu::ColorWrites::ALL.bits() as u8, 0, 0],
        ..PassState::default()
    }
}

/// The pass of a BSP's cards, or without `atlas` of the other imposters whose
/// instances have this `imposter brightness`. The cards' shader has no
/// brightness.
pub(super) fn imposter_pass(cx: &MaterialBuild<'_>, brightness: f32, atlas: Option<CardAtlas>) -> Result<Arc<ShaderPass>, String> {
    let compression = ["vs_mesh_position_compression_scale", "vs_mesh_position_compression_offset"];
    let pass = match atlas {
        // The DX11 PIXEL_TEXTURE_AND_SAMPLER macro appends `_texture` to the texture resource.
        Some(atlas) => atlas.on(
            instance_imposter_pass(cx, HALO4_RENDER_INSTANCE_IMPOSTER_ALBEDO, compression)?,
            "k_ps_texture_imposter_atlas_texture",
        ),
        None => instance_imposter_pass(cx, HALO4_RENDER_INSTANCE_IMPOSTER, compression)?
            .value("brightness", UniformValue::Vec4([brightness + 1.0; 4])),
    };
    pass.state(imposter_state()).build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structures::structure_instance_imposters::IMPOSTER_STENCIL_BITS;

    /// Whole imposters stamp the bit that stage 12's composite (mode 25) tests;
    /// a pixel with bit 5 alone is not composited.
    #[test]
    fn imposters_stamp_the_composite_bit() {
        let state = imposter_state();
        assert_eq!(state.stencil, StencilMode::Halo4(9).key());
        assert_eq!(state.cull, CullKey::BACK, "cull mode 2");
        let stamped = IMPOSTER_STENCIL_BITS & state.stencil.state().write_mask;
        let composite = StencilMode::Halo4(25).key().state();
        assert_eq!(stamped & composite.read_mask, 0x80);
        assert_eq!(0x20 & composite.read_mask, 0);
    }
}
