//! Reach's instance imposters: the BSP connect's build
//! (`blam_sim::structures::structure_instance_imposters_reach`,
//! `s_instance_imposter_builder::build` X `0x833BFAE8`) drawn as
//! `c_imposter_renderer::render_instances` (X `0x8278B7E8`) draws it, in the
//! single-pass lighting stage (stage 4: decorators, then imposters, M
//! `0x1408137D0` order), past each instance's transition distance. What a view
//! draws of them, and the stage, are every game's
//! ([`InstanceImposters`](super::structure_instance_imposters::InstanceImposters));
//! here are the vertex, which Halo 4 shares, and Reach's own pass.
//!
//! # The draw
//!
//! Explicit 117 (`explicit\render_instance_imposter`) on vertex type 26:
//! entry `default` (the polygon: `rgb · 2^(a · 63.75 − 31.75) · wetness.y`,
//! the normal from the position's derivatives) for every imposter but the
//! cards, entry `albedo` (the card: the atlas at `k_ps_texture_imposter_atlas`
//! through `k_vs_atlas_tile_texcoord_scalar`, clipped at alpha 0.95) for
//! the cards. Sapien `0x140B688E0` selects those two entries, and its
//! `0x140B686D0` submits the card atlas as image 0 at slot 2, with
//! `256 / (tile resolution · tile count)` per axis.
//! Both entries scale by `k_ps_wetness_coefficients.y`, which is
//! where the exposure comes in: `setup_wetness_constants_special_objects`
//! (X `0x8275BB78`, M `0x140814A20`) writes `(wet, wet · 1.3 ·
//! g_current_exposure.x, 1, 1)`, `g_current_exposure` being `g_exposure`
//! (`restore_render_target_globals_with_exposure` X `0x82666F08`), read
//! again in Sapien (`0x140B69A20`, called from `0x140B71A30` and
//! `0x140B74760`): the factor 1.3 is the game's own. `wet` is 1 while the
//! frame's wetness (`0x14557ABC8`) is at most 0.0001, and in rain goes
//! towards the object type's dimming (`0x145581E68`): `rain x dim + 1 - rain`
//! (`wet_share`). `render_single_pass_lighting` (X
//! `0x8272D250`) sets it with object type 0 right before
//! `c_imposter_renderer::render` (type 1 is the decorators', set before
//! them); the type only picks the dimming, so dry both are 1. The imposter
//! stages supply the coefficients in both dry and wet views (`ImposterWetness`). The
//! kit's compiled pixel shaders (`rasterizer\shaders\render_instance_imposter`,
//! both entries) are `o0.rgb = color · cb0[5].y` and nothing else: no
//! `g_exposure`, no fog, no lighting of their own; the color is the tool's
//! bake. Z test and write, color writes to shared sRGB surface 16 and
//! normal 17 (`set_color_write_enable(0 | 1, 15)`), stencil mode 9 set
//! (stamps 0xA0) then mode 20 per imposter (the cross-fade, below), back
//! faces culled: `render_instances` sets no cull mode, but its caller
//! `c_imposter_renderer::render` (X `0x8278D1B0`, M `0x1408137D0`) sets
//! cull mode 2 right before it, the mode the object imposters drawn after
//! it keep ([`crate::render::render_object_imposters`]); strips keep
//! their windings.
//!
//! # The vertex
//!
//! The game feeds `(UHenDN3 position, ARGB dword)` (`build_group_buffers` X
//! `0x833BDF90`) under the group's compression. Here the position is the
//! build's world position as four floats (w 1) with the compression the
//! identity (`Position_Compression_Scale` 1, `_Offset` 0), and the dword in
//! its memory order (little-endian: B, G, R, A of the ARGB reading), as the
//! MCC builds copy it (`*(u32*)(vertex + 12) = color`: Reach M
//! `0x14028A6A0`, Halo 4 M `0x14039D2E0`) and `COLOR0` reads it as
//! `R8G8B8A8_UNORM`: `.x` the dword's low byte, `.z` its bits 16–23, `.w`
//! the exponent (or the card's HDR scale). The cards settle the order: in
//! every kit (Reach, Halo 4, H2AMP) a card's vertices hold small tile
//! indices in bits 16–23 (0x00, 0x01, 0x10, 0x11, 0x20…: `.z` in the
//! shader, 16 to a row) and its texcoord in the low byte and bits 8–15
//! (`.xy`), together a compact patch of the atlas. Read as D3DCOLOR (`.z`
//! the low byte) the tile jumps across each card, which draws foliage as
//! striped slats, and the polygons' red and blue cross. Strips become triangle
//! lists with their windings (`strip_to_list`).
//!
//! # Which imposters can be reached
//!
//! An imposter whose instance group no cluster lists (`cluster count` 0,
//! in no `cluster to instance group spheres` list) is not placed at all, in
//! any game: the game reaches groups only through a
//! visible cluster's MOPP over that cluster's list
//! (`s_visibility_structure_collector::collect_cluster_instanced_geometry_from_projections`
//! X `0x82EE90D0`, the list at sbsp `+572`, the MOPP index the cluster's
//! `instance imposter cluster mopp index`), and `add_instance_impostor` (X
//! `0x82EEAB40`) and `add_instance_impostor_group` (X `0x82EEA468`) are
//! called only from that collection (`add_single_structure_instance` X
//! `0x82EEA678`, `collect_fully_visible_group` X `0x82EEBB10`,
//! `collect_partially_visible_group` X `0x82EE9D18`); MCC's walk is the
//! same (haloreach.dll `sub_18022638C` → `sub_18022684C` / `sub_1802269F0`).
//! Such a group is never drawn, neither its instances nor its imposters. In
//! the kit `cluster count` equals the number of clusters listing the group
//! in every Reach sbsp. m10_030's groups 415, 416 and 419 (boulders, a stump
//! and `tree_vasewillow_a` #217 at y ≈ 12, z ≈ 0; five boulders at (165–171,
//! 27–30, 3–8)) lie outside every m10_030 cluster: their imposters would
//! hang in the air over the chasm and dissolve on approach.
//!
//! Halo 4 and H2AMP reach groups the same way:
//! `c_visibility_collection::AddInstanceGroupsToVisibilityViaFrusta`
//! (midnight_tag_debug X `0x82AA1450`, halo4_tag_test M `0x14077D4F0`,
//! halo2a_tag_test A `0x140774680`) walks the view's visible clusters,
//! queries each one's `cluster to instance group mopps` (the cluster's
//! `instance imposter cluster mopp index`, cluster `+0x42`) with the
//! projection's frustum and hands each group hit to
//! `visibility_add_structure_instance_impostor_group_to_global_list` (X
//! `0x8385CB40`, M `0x14077EC90`, A `0x140775E20`) or its members to the
//! instance list; that function is the group list's only writer. The
//! cluster's MOPP is built over that cluster's groups alone
//! (`c_instance_group_builder::build_instance_group_mopps_and_save_to_tag`
//! X `0x8307DB68`: `c_cluster_instance_groups_shape` per cluster, its
//! groups written to the cluster's `instance group indices`), and a group's
//! `cluster count` is the bit count of its members' cluster set (the same
//! function's assert), so a group of `cluster count` 0 is in no cluster's
//! MOPP and is never drawn. No stored group in the Halo 4 or H2AMP kit has
//! `cluster count` 0; the rebuilt groups of a prefab BSP
//! (`structure_instance_groups_halo4`) can, when a merged prefab instance
//! lies in no cluster's buckets.
//!
//! # The cross-fade
//!
//! Every imposter draws through `rasterizer_stipple_set_fade_byte(byte, 160,
//! inverted)` (mode 20), `byte` its instance's own visibility byte
//! (`add_instance_impostor` X `0x82EEAB40`, from
//! `add_single_structure_instance`'s alpha when below 1), while the
//! instance draws mode 16 at that byte ([`crate::rasterizer::rasterizer_stipple_reach`]): inside the
//! band the two take complementary pixels of the stipple pattern, never
//! both. Here the draw plan gives a fading imposter that reference; one whose
//! instance is gone draws in the state below at level 0, everywhere.

use std::sync::{Arc, Mutex, PoisonError};

use blam_shade::shader_library::engine_shaders::{REACH_RENDER_INSTANCE_IMPOSTER, REACH_RENDER_INSTANCE_IMPOSTER_ALBEDO};
use blam_sim::structures::structure_instance_imposters_reach::ImposterVertex;

use crate::rasterizer::rasterizer_stencil_modes::StencilMode;
use crate::rasterizer::rasterizer_stipple_reach::MODE_FADE_INVERTED;
use crate::rasterizer::rasterizer_states::{CullKey, PassState};
use crate::rasterizer::rasterizer_vertex_definitions::{VertexFormat, VertexLayout, attribute};
use crate::render::render_game_frame::FrameContext;
use crate::render::render_stages::{DrawOverrides, OverrideValue};
use crate::render::render_view_features::FeatureGame;
use crate::render::views::game_views::ReachGame;
use crate::render_methods::engine_rows::Wetness;
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::shader_pass::ShaderPass;
use crate::structures::structure_instance_imposters::{CardAtlas, ImposterRules, KEPT_LISTS, instance_imposter_pass};

/// Bytes of one vertex: four floats of position, four color bytes.
pub(super) const IMPOSTER_STRIDE: u32 = 20;

/// The imposter vertex by DX11 semantic (`s_imposter_vertex`: `float4 position :
/// POSITION`, `float4 color : COLOR0`), as fed (module doc).
pub(super) fn imposter_layout() -> VertexLayout {
    VertexLayout {
        stride: IMPOSTER_STRIDE,
        attributes: vec![attribute("POSITION0", VertexFormat::Float32x4, 0), attribute("COLOR0", VertexFormat::Unorm8x4, 16)],
    }
}

/// The color dword as the vertex buffer holds it (module doc): its
/// little-endian bytes, which `Unorm8x4` reads as `R8G8B8A8_UNORM` does.
fn argb_bytes(color: u32) -> [u8; 4] {
    color.to_le_bytes()
}

/// `vertices` in the imposter layout.
pub(super) fn imposter_vertices(vertices: &[ImposterVertex]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vertices.len() * IMPOSTER_STRIDE as usize);
    for v in vertices {
        for x in [v.position[0], v.position[1], v.position[2], 1.0] {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        bytes.extend_from_slice(&argb_bytes(v.color));
    }
    bytes
}

/// What rain leaves of an imposter's light: Sapien `0x140B69A20` with the
/// imposters' dimming.
fn wet_share(wetness: &Wetness) -> f32 {
    let rain = wetness.amount;
    if rain <= 0.0001 { 1.0 } else { rain * wetness.dim_imposters + (1.0 - rain) }
}

/// `k_ps_wetness_coefficients` as `setup_wetness_constants_special_objects`
/// writes it (M `0x140814A20`): `exposure` is the view's `g_exposure.r`, `wet`
/// what the rain leaves.
fn imposter_wetness(exposure: f32, wet: f32) -> [f32; 4] {
    [wet, wet * 1.3 * exposure, 1.0, 1.0]
}

/// What the stages of instance and object imposters lay over the view's values
/// in every view (module doc). The last lists are kept: with another one a stage's
/// draws are bound again.
#[derive(Default)]
pub(crate) struct ImposterWetness(Mutex<Vec<([f32; 4], Arc<DrawOverrides>)>>);

impl ImposterWetness {
    /// Reach's explicit imposter shaders read this coefficient from the draw
    /// block. They have no object row to supply its dry exposure.
    pub(crate) fn of(&self, rules: ImposterRules, cx: &FrameContext<'_>) -> Option<Arc<DrawOverrides>> {
        let wetness = &cx.game.reach().filter(|_| rules.wetness)?.wetness;
        // `g_exposure.r`: an eighth of the exposure.
        let exposure = if rules.exposure_stops { ReachGame::effect_terms(cx).exposure.stops.exp2() / 8.0 } else { 1.0 };
        Some(self.kept(imposter_wetness(exposure, wet_share(wetness))))
    }

    fn kept(&self, value: [f32; 4]) -> Arc<DrawOverrides> {
        let mut kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, overrides)) = kept.iter().find(|(of, _)| *of == value) {
            return Arc::clone(overrides);
        }
        let values = vec![(None, "k_ps_wetness_coefficients", OverrideValue::Vec4(value))];
        let overrides = Arc::new(DrawOverrides { values, ..DrawOverrides::default() });
        if kept.len() == KEPT_LISTS {
            kept.remove(0);
        }
        kept.push((value, Arc::clone(&overrides)));
        overrides
    }
}

/// The state imposters draw in (module doc): back faces culled (cull mode
/// 2, set by `c_imposter_renderer::render` before `render_instances`).
fn imposter_state() -> PassState {
    PassState {
        depth_write: true,
        cull: CullKey::BACK,
        stencil: StencilMode::Reach(MODE_FADE_INVERTED).key(),
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8, wgpu::ColorWrites::ALL.bits() as u8, 0, 0],
        ..PassState::default()
    }
}

/// The pass of a BSP's cards, or without `atlas` of all other imposters.
pub(super) fn imposter_pass(cx: &MaterialBuild<'_>, atlas: Option<CardAtlas>) -> Result<Arc<ShaderPass>, String> {
    let compression = ["Position_Compression_Scale", "Position_Compression_Offset"];
    let pass = match atlas {
        Some(atlas) => atlas.on(instance_imposter_pass(cx, REACH_RENDER_INSTANCE_IMPOSTER_ALBEDO, compression)?, "k_ps_texture_imposter_atlas"),
        None => instance_imposter_pass(cx, REACH_RENDER_INSTANCE_IMPOSTER, compression)?,
    };
    pass.state(imposter_state()).build()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The polygon's color as the vertex stage makes it: `rgb · 2^(a · 63.75 −
    /// 31.75)`.
    fn polygon_color(color: u32) -> [f32; 3] {
        let [r, g, b, a] = argb_bytes(color).map(|x| f32::from(x) / 255.0);
        let scale = (a * 63.75 - 31.75).exp2();
        [r * scale, g * scale, b * scale]
    }

    /// The exposure reaches the imposters through `k_ps_wetness_coefficients.y`
    /// (M `0x140814A20`): at 0 stops `g_exposure.r` is 1/8 (the lit target's
    /// three stops down), so `.y` is 1.3/8, and one stop up doubles it. Dry,
    /// `.x`, `.z`, `.w` stay 1.
    #[test]
    fn the_imposters_take_the_exposure_through_wetness_y() {
        let dry = imposter_wetness(0.125, wet_share(&Wetness::default()));
        assert!((dry[1] - 1.3 / 8.0).abs() < 1e-6, "{dry:?}");
        assert_eq!([dry[0], dry[2], dry[3]], [1.0; 3]);
        assert!((imposter_wetness(0.25, 1.0)[1] - 2.0 * dry[1]).abs() < 1e-6);
    }

    /// Rain takes light away in proportion, down to the rain definition's
    /// `dim of imposters`; below 0.0001 nothing is wet.
    #[test]
    fn rain_dims_the_imposters() {
        let share = |amount: f32| wet_share(&Wetness { amount, dim_imposters: 0.4, ..Wetness::default() });
        assert_eq!(share(0.0001), 1.0);
        assert!((share(0.5) - 0.7).abs() < 1e-6);
        assert!((share(1.0) - 0.4).abs() < 1e-6);
        let wet = imposter_wetness(0.125, share(1.0));
        assert!((wet[0] - 0.4).abs() < 1e-6 && (wet[1] - 0.4 * 1.3 / 8.0).abs() < 1e-6, "{wet:?}");
        assert_eq!(wet[2..], [1.0; 2]);
        let kept = ImposterWetness::default();
        assert!(Arc::ptr_eq(&kept.kept(wet), &kept.kept(wet)), "one list as long as nothing changes");
    }

    /// The dword's bytes in memory order and the polygon's color: 0x77F46740
    /// is exponent 0x77 (2^−2) over (0x40, 0x67, 0xF4) as `.rgb`. Two kit
    /// cards (Reach `20_sword_slayer` imposter 251, H2AMP `ca_sanctuary_bsp01`
    /// imposter 212; their first 16 vertices) each stay within half of a
    /// 256 px block (`.xy` + the tile `.z`, 16 to a row, in block units)
    /// read so; the control: read as D3DCOLOR (`.z` the low byte) the same
    /// cards sweep many blocks, the striped slats.
    #[test]
    fn the_color_reads_in_memory_order() {
        assert_eq!(argb_bytes(0x77F4_6740), [0x40, 0x67, 0xF4, 0x77]);
        let [r, g, b] = polygon_color(0x77F4_6740);
        let scale = (f32::from(0x77u8) / 255.0 * 63.75 - 31.75).exp2();
        assert!((scale - 0.25).abs() < 1e-3, "{scale}");
        assert!((b - 0xF4 as f32 / 255.0 * scale).abs() < 1e-6 && r < g && g < b);
        // Exponent byte 0 (the rainbow box): black.
        assert!(polygon_color(0x0080_8080).iter().all(|c| *c < 1e-9));
        let reach: [u32; 16] = [
            0x70CAE6F5, 0x1600807C, 0x1600467C, 0x16008080, 0x16004680, 0x16004400, 0x16004100, 0x1600447A, 0x1600417A, 0x16008000, 0x16004600, 0x1600807A, 0x1600467A,
            0x16003F7C, 0x1600057C, 0x16003F80,
        ];
        let h2amp: [u32; 16] = [
            0x16449EDD, 0x1320006F, 0x1310D46F, 0x13200080, 0x1310D480, 0x1310D200, 0x1310C100, 0x1310D26D, 0x1310C16D, 0x13200000, 0x1310D400, 0x1320006D, 0x1310D46D,
            0x1310BF6F, 0x1310936F, 0x1310BF80,
        ];
        // The card's texcoord span in 256 px blocks, as the card stage
        // reads `bytes` (the first vertex of each list is the strip's lead,
        // left out).
        let span = |card: &[u32], read: &dyn Fn(u32) -> [u8; 4]| {
            let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
            for &c in &card[1..] {
                let [x, y, z, _] = read(c);
                let uv = [f32::from(x) / 255.0 + f32::from(z % 16), f32::from(y) / 255.0 + f32::from(z / 16)];
                for k in 0..2 {
                    lo[k] = lo[k].min(uv[k]);
                    hi[k] = hi[k].max(uv[k]);
                }
            }
            (hi[0] - lo[0]).max(hi[1] - lo[1])
        };
        let d3dcolor = |c: u32| {
            let [a, r, g, b] = c.to_be_bytes();
            [r, g, b, a]
        };
        for (name, card) in [("reach", &reach[..]), ("h2amp", &h2amp[..])] {
            let read = span(card, &argb_bytes);
            let control = span(card, &d3dcolor);
            assert!(read <= 0.55, "{name}: the card spans {read} blocks read in memory order");
            assert!(control > 1.0, "{name}: read as D3DCOLOR the card spans only {control} blocks");
        }
        assert_eq!(imposter_layout().attributes.len(), 2);
        let bytes = imposter_vertices(&[ImposterVertex { position: [1.0, 2.0, 3.0], color: 0x7F01_0203 }]);
        assert_eq!(bytes.len(), IMPOSTER_STRIDE as usize);
        assert_eq!(f32::from_le_bytes(bytes[12..16].try_into().unwrap()), 1.0);
        assert_eq!(&bytes[16..20], &[3, 2, 1, 0x7F]);
    }

    /// Mode 20 (the inverted stipple), both targets written, back faces culled.
    #[test]
    fn imposters_draw_in_mode_twenty() {
        let state = imposter_state();
        assert_eq!(state.stencil, StencilMode::Reach(20).key());
        assert_eq!(state.cull, CullKey::BACK, "cull mode 2");
        assert!(state.depth_write);
        let all = wgpu::ColorWrites::ALL.bits() as u8;
        assert_eq!(state.write_mask, [all, all, 0, 0]);
    }
}
