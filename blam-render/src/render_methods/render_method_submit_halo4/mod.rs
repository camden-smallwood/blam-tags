//! Halo 4's materials on the wgpu renderer: a `material` resolved for draw
//! (its `material_shader` read once, [`H4Shader`]; [`resolve_h4_material`],
//! [`resolve_h4_water_material`], an effect's [`resolve_h4_effect_material`],
//! the hologram screen materials), and its techniques
//! translated through [`H4Shaders`] with the wgpu back end, and everything
//! they read resolved as the GL preview resolves it (`h4::materials::resolve`,
//! `h4::pass_hooks::H4PassHooks`, `h4::lighting::h4_frame_values`), so the GL
//! preview stays the pixel oracle.
//!
//! - **Entries** (`resolve_h4_material`): an opaque material with `albedo`
//!   and `static_probe` draws `albedo` into the G-buffer, then `static_probe`
//!   into the light (`select_mesh_entry_point_for_pass`, MCC 0x1408CE100);
//!   an opaque one without draws `single_pass_single_probe`; a blended one
//!   `single_pass_single_probe`, else `albedo`. `opaque_alpha_blend` adds its
//!   fringe: `single_pass_single_probe` again, under `alpha_blend`
//!   (`material_submit_volatile_per_shader`, X360 0x83B08008). A level part
//!   takes the entry its lightmap gives it (`level_frame::structure_entry`).
//!   A decal material's part draws its decal technique's `_default` as
//!   [`ALBEDO_DECAL`] (`c_object_renderer::render_albedo_decals`, see
//!   [`albedo_decal_state`]); a frame without that stage leaves it out. A
//!   hologram is refused by [`h4_entries`]; the object
//!   frame draws it through `RenderHolograms`' three passes instead
//!   ([`H4Material::hologram`], [`h4_hologram_entries`], S4-H4).
//! - **Values** (`draw_pass`'s order for a Halo 4 material): the matrices
//!   `H4PassHooks::set_matrix` sets (`vs_view_view_projection_matrix`,
//!   `vs_view_camera_to_world_matrix`, `ps_camera_to_world_matrix`,
//!   `ps_worldspace_normal_axis`), the nodes (`vs_model_skinning_matrices`),
//!   then the engine's globals (`h4_frame_values`), the draw's values
//!   (`H4Submit::draw_values` with `ps_material_object_parameters`), and the
//!   bake's.
//! - **The vertex.** Halo 4's DX11 vertices carry the binormal's handedness
//!   in the tangent's w (`generate_binormal(normal, tangent, tangent.w)`).
//!   The GL preview's three-component tangent leaves w at 1, so it patches
//!   the text to take the sign from the authored binormal
//!   (blam-shade's `shader_compiler_gen3`, `TANGENT_WITHOUT_HANDEDNESS`). Here the tangent
//!   stream is four floats and w is that sign, so the text is not touched.
//!   `BLENDINDICES` (`uint4` under DX11) arrives as floats, as the emitter
//!   feeds every input not named an integer. `TEXCOORD5` is the raw
//!   vertex's second UV (`texcoord1`, decompressed as `texcoord` is), which
//!   materials read as `texcoord.zw`; the GL preview left it unbound (0),
//!   which collapsed every second-UV map to one texel. A weightless vertex rides the spare node (the GL preview's
//!   `NODE_WEIGHTS` patch), done in the vertex data.
//! - **The shadow mask.** The lit passes `Load` `ps_view_shadow_mask` at
//!   their pixel; with no level it is the white stand-in, which the GL
//!   preview's `SHADOW_MASK_FETCH` patch keeps the read inside of. The same
//!   patch is applied to the wgpu text.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use crate::rasterizer::rasterizer_shader_definitions_halo4::{H4Shaders, H4Vertex};
use crate::render_methods::render_method_submit_reach::reads_transparent_globals;
use blam_sim::objects::object_functions::FunctionValues;
use blam_tags::game::GameId;
use blam_tags::render_method::AlphaBlendMode;
use crate::render_methods::render_method_submit::Gen3Material;
use blam_sim::render_methods::render_method_types::Gen3Value;
use blam_sim::render_methods::render_method_types::Gen3Values;
use blam_sim::render_methods::material_submit_halo4::{DrawnObject, H4Draw, blend_constant_in_view, object_parameters};
use crate::rasterizer::rasterizer_shader_definitions::{ShaderCache, ShaderStage, StageSource};
use blam_sim::render::render_view::View;
use blam_sim::render::render_view::DepthConvention;
use crate::render_methods::render_method_submit::{BoundTexture, Halo3LevelObjectState, MemberValue, bound_texture, camera_matrices, node_rows, pass_state, patch_stage, sampler_groups, visit_frame_images, write_member};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::render_methods::render_method_submit::{MaterialTexture, SortLayer};
use crate::rasterizer::rasterizer_vertex_definitions::{VertexFormat, VertexLayout, attribute};
use crate::render::render_instance::{Instance, InstanceLighting};
use crate::render_methods::render_method_submit::{DrawContext, EntryName, MaterialPasses, PassRef, VertexKind};
use blam_shade::hlsl::emit::Stage;
use blam_shade::interface::{TextureBinding, TextureKind as InterfaceTextureKind, UniformBlock, UniformMember, ValueType, WgpuInterface};

pub use crate::render_methods::render_method_submit::{ALBEDO, ALBEDO_TARGET, NORMAL_TARGET};

mod shader;
pub use shader::{H4Shader, LazyProgram};
mod resolve;
pub use resolve::{H4ResolveCaches, resolve_h4_material, resolve_h4_water_material};
pub(crate) use resolve::{resolve_h4_read_material, resolve_h4_shadow_policy_material};
mod effect;
pub use effect::{H4EffectMaterial, resolve_h4_effect_material};
mod packed;
use packed::PackedLevelUniforms;
#[cfg(test)]
mod resolve_tests;

impl Gen3Material {
    /// Halo 4's per-draw functions and hologram rig.
    pub fn h4(&self) -> Option<&blam_sim::render_methods::material_submit_halo4::H4Submit> {
        self.extension()?.as_any().downcast_ref()
    }

    /// Halo 4's, while the material is still its reader's alone.
    pub fn h4_mut(&mut self) -> Option<&mut blam_sim::render_methods::material_submit_halo4::H4Submit> {
        self.extension_mut()?.as_any_mut().downcast_mut()
    }

    /// Whether its parts draw in the albedo pass alone
    /// (`H4Submit::draws_albedo_only`), through an `albedo` entry that lights
    /// the surface itself and writes packed RGBk.
    pub fn draws_albedo_only(&self) -> bool {
        !self.decal && self.h4().is_some_and(|submit| submit.draws_albedo_only())
    }
}

/// The material's lit pass: opaque parts into the light after the albedo
/// pass, blended parts among the transparents.
pub const LIT: EntryName = EntryName("halo4_lit");
/// `opaque_alpha_blend`'s fringe: its opaque parts again among the
/// transparents, under `alpha_blend`.
pub const FRINGE: EntryName = EntryName("halo4_fringe");
/// A forward spot's re-draw (`RenderSpotlightInternal`, pass 5: the
/// `midnight_spotlight` technique; `render::render_lights_halo4::forward`).
pub const SPOTLIGHT: EntryName = EntryName("halo4_spotlight");
/// The object view's full camo (`c_render_active_camo::render_object_callback`,
/// MCC 0x140914160): the `active_camo` technique over the finished picture,
/// `alpha_blend` (SW-H4b, `render::render_objects_halo4::active_camo`).
pub const CAMO: EntryName = EntryName("halo4_camo");
/// The camo's depth-only draw when nothing of the object is under it (the GL
/// preview's `draw_camo` with no lit base: colour masked, depth written).
pub const CAMO_DEPTH: EntryName = EntryName("halo4_camo_depth");
/// `RenderHolograms`' pass 0, "hologram opaque" (`handle_object_part`, X360
/// 0x83B2EB80): every hologram not on layer 3, blending off, depth written,
/// into the hologram surface (S4-H4, `render::render_holograms_halo4`).
pub const HOLOGRAM_OPAQUE: EntryName = EntryName("halo4_hologram_opaque");
/// Its pass 2, "hologram blend": blended holograms whose own blend is not
/// opaque, through `alpha_blend_max`, depth tested and not written.
pub const HOLOGRAM_BLEND: EntryName = EntryName("halo4_hologram_blend");
/// Its pass 3, "hologram postbloom": layer-3 holograms under their own baked
/// blend, after the hologram bloom.
pub const HOLOGRAM_POST_BLOOM: EntryName = EntryName("halo4_hologram_post_bloom");
/// An object's decal part (`c_object_renderer::render_albedo_decals`, H2AMP
/// tag_test M `0x1408F2810`, Halo 4 tag_test M `0x1408F50D0`): object pass 1
/// `_pass_albedo_decal`, entry 0 (`select_mesh_entry_point_for_pass`'s
/// default), which is the decal technique's `_default`, over the albedo
/// target after the scenario decals and before the lights
/// (`c_player_view::render_albedo`). See [`albedo_decal_state`].
pub const ALBEDO_DECAL: EntryName = EntryName("halo4_albedo_decal");

/// The state an object's decal part draws under. `c_player_view::render_albedo`
/// (H2AMP M `0x1408B4780`, Halo 4 M `0x1408B7900`) calls
/// `DecalManager::RenderDecals(0)`, which ends at cull mode 2 and colour
/// writes 7 (RGB) on targets 0 and 1. Then it sets z mode 1 (tested, not
/// written, the default bias, which nothing writes: none), and
/// `render_albedo_decals` sets stencil mode 29 ([`albedo_decal_stencil`]).
/// The part's material submit sets its own `alpha blend mode`. Afterwards
/// the caller resets the blend to opaque and the writes to 15. The base decal
/// shaders write only target 0. When a shader writes target 1 (`o_target1`,
/// `DECAL_OUTPUT_NORMAL`), its RGB is written too. Cull follows the model
/// (mode 2 is the object passes' own).
pub fn albedo_decal_state(blend: AlphaBlendMode, two_sided: bool, writes_normal: bool) -> crate::rasterizer::rasterizer_states::PassState {
    use crate::rasterizer::rasterizer_states::{BlendKey, CullKey};
    let key = if blend == AlphaBlendMode::Opaque { BlendKey::NONE } else { pass_state(LIT, blend, two_sided).blend[0] };
    let rgb = wgpu::ColorWrites::COLOR.bits() as u8;
    crate::rasterizer::rasterizer_states::PassState {
        blend: [key; 4],
        depth_write: false,
        stencil: albedo_decal_stencil(),
        cull: if two_sided { CullKey::NONE } else { CullKey::BACK },
        write_mask: [rgb, if writes_normal { rgb } else { 0 }, 0, 0],
        ..crate::rasterizer::rasterizer_states::PassState::default()
    }
}

/// A blended instance part whose material's `Transparent Shadow Policy` is
/// `render as decal (cheap)`: `c_structure_renderer::render_instance_part`
/// (Halo 4 X `0x82AA0290`, H2AMP tag_test M `0x140897CF6`) queues it on the
/// shadowed transparents as decals (`AddShadowedElement`) instead of the
/// sorted list, and `c_player_view::render_albedo` (X `0x82B1AC70`) draws
/// them after the structure, the objects and the sky and before the albedo
/// decals (`RenderShadowedTransparents(…, 8)`, X `0x82B1E248`, M
/// `0x1408EDB80`). Each is `render_transparent_instance_mesh_part_as_decal`
/// (X `0x82AB9D48`, M `0x140899070`): pass 21, which
/// `select_mesh_entry_point_for_pass` (X `0x82BCE448`) maps to entry 24,
/// the `single_pass_as_decal` technique (`techniques.fxh`), whose vertex
/// shader is the albedo one (`texcoord.zw` the second UV, no lightmap UV)
/// and whose pixel shader writes the albedo and the normal with the lit
/// alpha. See [`albedo_as_decal_state`].
pub const ALBEDO_AS_DECAL: EntryName = EntryName("halo4_albedo_as_decal");

/// Entry 24, drawn through [`ALBEDO_AS_DECAL`].
pub const AS_DECAL_TECHNIQUE: &str = "single_pass_as_decal";

/// The state [`ALBEDO_AS_DECAL`] draws under, as
/// `c_transparency_renderer::RenderShadowedTransparents(…, 8)` sets it
/// (X `0x82B1E248`, H2AMP M `0x1408EDB80`): z mode 1 (tested, not written),
/// colour writes 7 (RGB) on target 0 and 3 (red and green: the encoded
/// normal) on target 1, so the G-buffer's alpha keeps what the albedo pass
/// wrote. The part's material submit sets its own `alpha blend mode`. The
/// stencil is the part's fade byte ([`part_stencil_reference`]), none here.
/// Cull follows the material, as [`albedo_decal_state`]'s.
pub fn albedo_as_decal_state(blend: AlphaBlendMode, two_sided: bool) -> crate::rasterizer::rasterizer_states::PassState {
    use crate::rasterizer::rasterizer_states::{BlendKey, CullKey};
    let key = if blend == AlphaBlendMode::Opaque { BlendKey::NONE } else { pass_state(LIT, blend, two_sided).blend[0] };
    let rgb = wgpu::ColorWrites::COLOR.bits() as u8;
    let red_green = (wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN).bits() as u8;
    crate::rasterizer::rasterizer_states::PassState {
        blend: [key; 4],
        depth_write: false,
        cull: if two_sided { CullKey::NONE } else { CullKey::BACK },
        write_mask: [rgb, red_green, 0, 0],
        ..crate::rasterizer::rasterizer_states::PassState::default()
    }
}

/// A blended part whose material's `Transparent Shadow Policy` is `render
/// with material (expensive)`: `c_structure_renderer::render_instance_part`
/// (Halo 4 X `0x82AA0290`, H2AMP tag_test M `0x140897800`) and
/// `c_object_renderer::add_transparent_mesh_part` (X `0x83B211B0`, M
/// `0x1408F1B90`) queue it on the shadowed transparents
/// (`AddShadowedElement`, X `0x83B24E20`, M `0x1408ED740`, its last argument
/// false) instead of the sorted list. `c_player_view::render` (X
/// `0x82A3A9E0`, M `0x1408B3240`) draws them after the static lighting, the
/// single-pass composite and the first-person static lighting and before the
/// screen-space lights: `c_player_view::RenderShadowedTransparents` (X
/// `0x83AF3FD8`) submits extern 4 (`_render_method_extern_texture_global_
/// target_shadow_mask`) and calls `c_transparency_renderer::
/// RenderShadowedTransparents(…, 7)` (X `0x82B1E248`, M `0x1408EDB80`),
/// which hands each element flag 7. `render_transparent_instance_mesh_part`
/// (X `0x83AB96D8`, M `0x140898BA0`) and `render_transparent_object_mesh_part`
/// (X `0x83B22278`, M `0x1408F4870`) turn flag 7 into pass 20, which
/// `select_mesh_entry_point_for_pass` (X `0x82BCE448`, M `0x1408CB840`) maps
/// as pass 7's twins: per-pixel → 31, per-vertex → 32, probe → 33, the
/// `single_pass_shadowed_no_fog_*` techniques (the entry-name table, M
/// `0x1424A64E0`). Their vertex shaders are the static lighting ones and
/// their pixel shaders light under the screen shadow mask with no fog
/// (`single_pass_lighting.fxh`). See [`shadowed_transparent_state`].
pub const SHADOWED_TRANSPARENT: EntryName = EntryName("halo4_shadowed_transparent");

pub(crate) const SHADOWED_TRANSPARENT_TECHNIQUES: [&str; 3] = [
    "single_pass_shadowed_no_fog_per_pixel",
    "single_pass_shadowed_no_fog_per_vertex",
    "single_pass_shadowed_no_fog_single_probe",
];

/// The state [`SHADOWED_TRANSPARENT`] draws under, as
/// `c_transparency_renderer::RenderShadowedTransparents(…, 7)` sets it
/// (X `0x82B1E248`, M `0x1408EDB80`): z mode 1 (tested, not written), colour
/// writes 7 (RGB) on target 0, the light buffer the static lighting set up
/// (`setup_targets_static_lighting`), so its alpha keeps what the static
/// lighting wrote. The part's material submit sets its own `alpha blend
/// mode`; stencil and cull as [`albedo_as_decal_state`]'s.
pub fn shadowed_transparent_state(blend: AlphaBlendMode, two_sided: bool) -> crate::rasterizer::rasterizer_states::PassState {
    use crate::rasterizer::rasterizer_states::{BlendKey, CullKey};
    let key = if blend == AlphaBlendMode::Opaque { BlendKey::NONE } else { pass_state(LIT, blend, two_sided).blend[0] };
    let rgb = wgpu::ColorWrites::COLOR.bits() as u8;
    crate::rasterizer::rasterizer_states::PassState {
        blend: [key; 4],
        depth_write: false,
        cull: if two_sided { CullKey::NONE } else { CullKey::BACK },
        write_mask: [rgb, 0, 0, 0],
        ..crate::rasterizer::rasterizer_states::PassState::default()
    }
}

/// The reference a whole object part queued on the transparency lists draws
/// under: high bits 0x20, which the scenario decals skip (their stencil
/// mode 10, `effects::decals_halo4`).
pub const QUEUED_OBJECT_STENCIL_REFERENCE: u32 = 0x2F;

/// The stencil reference a whole part draws `entry` under, where the engine
/// gives it other than the albedo stage's: `set_fade_byte(fade, high bits,
/// inverted)` (Halo 4 Sapien 0x140C96220, H2AMP Sapien 0x140C9A8B0) sets
/// mode 16 at `high bits | fade >> 4`. `None`: no fade byte is set, or the
/// stage's own ([`ALBEDO_STENCIL_REFERENCE`]).
///
/// - In the albedo pass only an instance's single-pass part takes the high
///   bits 0xA0, which the single-pass composite moves into the light (Halo 4
///   Sapien 0x140C31D40, H2AMP Sapien 0x140C3AA40). A cluster's part draws
///   under the 0 set before the cluster loop (0x140C30D50, 0x140C39A50), and
///   an object's under its own 0 (0x140C7D150, 0x140C7B7C0), which it keeps
///   in the lighting and the forward spots.
/// - A queued part, sorted, as a decal or under the shadow mask, takes 0x20
///   from an object in both games (0x140C7E500, 0x140C7CB70). An instance's
///   sets no fade byte in Halo 4 (0x140C31D40 skips it, and 0x140C961D0
///   leaves mode 0); in H2AMP it takes 0xA0 when sorted, under the shadow
///   mask or from a single-pass material, else 0.
///
/// A fading part keeps the high bits, its own byte's high nibble in the low
/// ones.
///
/// [`ALBEDO_STENCIL_REFERENCE`]: crate::decorators::decorators_halo4::ALBEDO_STENCIL_REFERENCE
pub fn part_stencil_reference(game: GameId, entry: EntryName, vertex: H4Vertex, single_pass: bool) -> Option<u32> {
    use crate::decorators::decorators_halo4::{ALBEDO_STENCIL_REFERENCE, DECORATOR_STENCIL_REFERENCE};
    use crate::render::views::render_player_view_halo4::{STATIC_LIGHTING, TRANSPARENT};
    let queued = [TRANSPARENT, ALBEDO_AS_DECAL, SHADOWED_TRANSPARENT].contains(&entry);
    match vertex {
        H4Vertex::Skinned if queued => Some(QUEUED_OBJECT_STENCIL_REFERENCE),
        H4Vertex::Skinned if [STATIC_LIGHTING, SPOTLIGHT].contains(&entry) => Some(ALBEDO_STENCIL_REFERENCE),
        H4Vertex::Rigid if entry == ALBEDO && single_pass => Some(DECORATOR_STENCIL_REFERENCE),
        H4Vertex::Rigid if queued && game == GameId::Halo2Amp => {
            Some(if single_pass || entry != ALBEDO_AS_DECAL { DECORATOR_STENCIL_REFERENCE } else { ALBEDO_STENCIL_REFERENCE })
        }
        H4Vertex::World | H4Vertex::Rigid | H4Vertex::Skinned => None,
    }
}

/// Stencil mode 29's reference and read mask (`set_stencil_mode` H2AMP M
/// `0x1408557A0`): the test is `NOT_EQUAL` against 0x80 over read mask
/// 0x80, with no write. It is mode 10's test on bit 7 instead of bit 5. The
/// object preview's albedo never sets bit 7, so the test passes everywhere.
pub const ALBEDO_DECAL_STENCIL_REFERENCE: u32 = 0x80;

/// Stencil mode 29 ([`ALBEDO_DECAL_STENCIL_REFERENCE`]).
pub fn albedo_decal_stencil() -> crate::rasterizer::rasterizer_states::StencilKey {
    let face = wgpu::StencilFaceState {
        compare: wgpu::CompareFunction::NotEqual,
        fail_op: wgpu::StencilOperation::Keep,
        depth_fail_op: wgpu::StencilOperation::Keep,
        pass_op: wgpu::StencilOperation::Keep,
    };
    crate::rasterizer::rasterizer_states::StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask: ALBEDO_DECAL_STENCIL_REFERENCE, write_mask: 0 })
}

/// The technique every hologram pass draws (`resolve`'s `lit` for a
/// hologram: `single_pass_single_probe`).
const HOLOGRAM_TECHNIQUE: &str = "single_pass_single_probe";

/// The state a hologram pass draws under (`RenderHolograms`, X360
/// 0x829B63C8, as the GL preview's `generate_holograms` sets GL): pass 0
/// opaque, depth tested `LEQUAL` (reversed here) and written; pass 2
/// `alpha_blend_max` (22): colour `SRC_ALPHA, ONE_MINUS_SRC_ALPHA`, alpha
/// the larger (`MAX`, factors one, which wgpu requires), every channel
/// written, depth tested and not written; pass 3 the material's own baked
/// blend (`blend`, `gen3_set_blend`: alpha masked where it only adds),
/// depth tested and not written. Back faces are culled unless `two_sided`
/// (`gen3_set_cull`) in every pass.
pub fn hologram_state(entry: EntryName, blend: Option<AlphaBlendMode>, two_sided: bool) -> crate::rasterizer::rasterizer_states::PassState {
    use crate::rasterizer::rasterizer_states::{BlendKey, CullKey};
    if entry == HOLOGRAM_BLEND {
        let color = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add };
        let alpha = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Max };
        return crate::rasterizer::rasterizer_states::PassState {
            cull: if two_sided { CullKey::NONE } else { CullKey::BACK },
            ..crate::rasterizer::rasterizer_states::PassState::blended(BlendKey::new(Some(wgpu::BlendState { color, alpha })))
        };
    }
    if entry == HOLOGRAM_POST_BLOOM {
        return pass_state(LIT, blend.unwrap_or(AlphaBlendMode::AlphaBlend), two_sided);
    }
    pass_state(LIT, AlphaBlendMode::Opaque, two_sided)
}

/// A hologram's entries (S4-H4), as `RenderHolograms` sorts its parts
/// (`handle_object_part`): layer 3 (`PostPass`) draws only in pass 3, and
/// only under a blend of its own; any other draws pass 0, and pass 2 too
/// when it is a blended hologram whose own blend is not opaque. Refused for
/// a material the GL preview does not draw through `RenderHolograms`
/// (`draws_as_hologram`: a hologram whose screen materials were read), or a
/// layer-3 hologram whose own blend is opaque (it draws nothing).
pub fn h4_hologram_entries(gen3: &Gen3Material) -> Result<Vec<(EntryName, &'static str)>, String> {
    let submit = gen3.h4().ok_or("not a Halo 4 material")?;
    if !crate::render::render_holograms_halo4::draws_as_hologram(gen3) {
        return Err("not a hologram drawn through `RenderHolograms`".to_owned());
    }
    let blend = submit.hologram_blend();
    let mut entries = Vec::new();
    if gen3.sort_layer == blam_sim::render::render_quads::GlobalSortLayer::PostPass {
        if blend.is_some() {
            entries.push((HOLOGRAM_POST_BLOOM, HOLOGRAM_TECHNIQUE));
        }
    } else {
        entries.push((HOLOGRAM_OPAQUE, HOLOGRAM_TECHNIQUE));
        if submit.is_blended_hologram() && blend.is_some() {
            entries.push((HOLOGRAM_BLEND, HOLOGRAM_TECHNIQUE));
        }
    }
    if entries.is_empty() {
        return Err("a layer-3 hologram whose own blend is opaque draws nothing (`handle_object_part`)".to_owned());
    }
    Ok(entries)
}

/// `camo depth bias function`'s constant in the GL preview's 24-bit units
/// (`h4::camo_pass`, `-2e-5 · 2^24`), the pull toward the eye turned for the
/// reversed depth (positive). A float depth's unit shrinks with the depth it
/// is at, so this pulls less than GL's wherever the depth is under 0.5
/// `[deviation, named in notes-sw-h4b.md: drawn only where the camo leaves a
/// lit base, which the kit's full camo does not]`.
pub const CAMO_DEPTH_BIAS: i32 = 335;

/// The camo pass's state (`draw_camo`): `SRC_ALPHA, ONE_MINUS_SRC_ALPHA` on
/// colour and alpha alike (`glBlendFunc`), depth tested and not written,
/// culled as the model is; over a lit base, pulled toward the eye by
/// [`CAMO_DEPTH_BIAS`].
pub fn camo_state(two_sided: bool, has_base: bool) -> crate::rasterizer::rasterizer_states::PassState {
    use crate::rasterizer::rasterizer_states::{BlendKey, CullKey, DepthBiasKey};
    let over = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add };
    crate::rasterizer::rasterizer_states::PassState {
        cull: if two_sided { CullKey::NONE } else { CullKey::BACK },
        bias: if has_base { DepthBiasKey::new(CAMO_DEPTH_BIAS, 0.0) } else { DepthBiasKey::NONE },
        ..crate::rasterizer::rasterizer_states::PassState::blended(BlendKey::new(Some(wgpu::BlendState { color: over, alpha: over })))
    }
}

/// The camo's depth-only draw (`draw_camo` with no lit base): depth tested
/// and written, no blend, every colour channel masked, culled as the model
/// is.
pub fn camo_depth_state(two_sided: bool) -> crate::rasterizer::rasterizer_states::PassState {
    use crate::rasterizer::rasterizer_states::CullKey;
    crate::rasterizer::rasterizer_states::PassState {
        depth_write: true,
        cull: if two_sided { CullKey::NONE } else { CullKey::BACK },
        write_mask: [0; 4],
        ..crate::rasterizer::rasterizer_states::PassState::default()
    }
}

/// The camo's read of what lies behind, as the emitter writes it, and the
/// GL preview's patch of it (blam-shade's `shader_compiler_gen3`, `TRUE_SCENE_COLOR`):
/// the game reads its light ahead of the tone curve, the preview's copy has
/// been through it, so the curve `1.5x − 0.5x³` is undone.
const TRUE_SCENE_COLOR: &str = "vec3 l_true_scene_color = l_ldr_color.xyz;";
const TRUE_SCENE_COLOR_UNDONE: &str = "vec3 l_true_scene_color = 2.0 * sin(asin(clamp(l_ldr_color.xyz, 0.0, 1.0)) / 3.0);";

/// The forward spot's state (`RenderSpotlightInternal` X `0x83AE0488`): z
/// tested, not written (z mode 5), colour added (`SetBlendReturnColor` for a
/// light of positive colour), RGB written, back faces culled unless
/// `two_sided`.
pub fn spotlight_state(two_sided: bool) -> crate::rasterizer::rasterizer_states::PassState {
    use crate::rasterizer::rasterizer_states::{BlendKey, CullKey};
    let add = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
    crate::rasterizer::rasterizer_states::PassState {
        blend: [BlendKey::new(Some(wgpu::BlendState { color: add, alpha: add })); 4],
        depth_write: false,
        cull: if two_sided { CullKey::NONE } else { CullKey::BACK },
        write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4],
        ..crate::rasterizer::rasterizer_states::PassState::opaque()
    }
}

/// Bytes of one [`h4_skinned_layout`] vertex.
pub const H4_SKINNED_STRIDE: u32 = 96;
/// Bytes of one [`h4_level_layout`] vertex.
pub const H4_LEVEL_STRIDE: u32 = 72;


/// The skinned vertex every Halo 4 object part is drawn from:
/// `s_skinned_vertex` (`core_vertex_types.fxh`: `float4 position`,
/// `float2 texcoord`, `float2 texcoord1` at `TEXCOORD5`, `float4 normal`,
/// `float4 tangent`, `uint4 node_indices`, `float4 node_weights`), all
/// floats, the position's and normal's w 1 (as GL fills a three-component
/// stream), the tangent's w the handedness. 96 bytes.
pub fn h4_skinned_layout() -> VertexLayout {
    VertexLayout {
        stride: H4_SKINNED_STRIDE,
        attributes: vec![
            attribute("POSITION0", VertexFormat::Float32x4, 0),
            attribute("NORMAL0", VertexFormat::Float32x4, 16),
            attribute("TEXCOORD0", VertexFormat::Float32x2, 32),
            attribute("TEXCOORD5", VertexFormat::Float32x2, 40),
            attribute("TANGENT0", VertexFormat::Float32x4, 48),
            attribute("BLENDINDICES0", VertexFormat::Float32x4, 64),
            attribute("BLENDWEIGHT0", VertexFormat::Float32x4, 80),
        ],
    }
}

/// The vertex structure parts and instances are drawn from: `s_world_vertex`
/// and `s_rigid_vertex` (position, texcoord, `TEXCOORD5`, normal, tangent;
/// world reads the normal's three floats, rigid its four) and
/// `s_lightmap_per_pixel`'s `TEXCOORD1` beside them. 72 bytes.
pub fn h4_level_layout() -> VertexLayout {
    VertexLayout {
        stride: H4_LEVEL_STRIDE,
        attributes: vec![
            attribute("POSITION0", VertexFormat::Float32x4, 0),
            attribute("NORMAL0", VertexFormat::Float32x4, 16),
            attribute("TEXCOORD0", VertexFormat::Float32x2, 32),
            attribute("TEXCOORD5", VertexFormat::Float32x2, 40),
            attribute("TANGENT0", VertexFormat::Float32x4, 48),
            attribute("TEXCOORD1", VertexFormat::Float32x2, 64),
        ],
    }
}

/// The semantics a layout feeds, with the types a stage may read them as.
type Fed = &'static [(&'static str, &'static [ValueType])];

const SKINNED_SEMANTICS: Fed = &[
    ("POSITION0", &[ValueType::Vec3, ValueType::Vec4]),
    ("NORMAL0", &[ValueType::Vec3, ValueType::Vec4]),
    ("TEXCOORD0", &[ValueType::Vec2, ValueType::Vec3, ValueType::Vec4]),
    ("TEXCOORD5", &[ValueType::Vec2]),
    ("TANGENT0", &[ValueType::Vec3, ValueType::Vec4]),
    ("BLENDINDICES0", &[ValueType::Vec4]),
    ("BLENDWEIGHT0", &[ValueType::Vec4]),
];

const LEVEL_SEMANTICS: Fed = &[
    ("POSITION0", &[ValueType::Vec3, ValueType::Vec4]),
    ("NORMAL0", &[ValueType::Vec3, ValueType::Vec4]),
    ("TEXCOORD0", &[ValueType::Vec2, ValueType::Vec3, ValueType::Vec4]),
    ("TEXCOORD5", &[ValueType::Vec2]),
    ("TANGENT0", &[ValueType::Vec3, ValueType::Vec4]),
    ("TEXCOORD1", &[ValueType::Vec2]),
];

/// Why a pass's attributes cannot be fed from [`h4_skinned_layout`] (an
/// explicit pass drawn on the object's vertices: the shield).
pub fn skinned_attributes_fed(interface: &WgpuInterface) -> Result<(), String> {
    attributes_fed(interface, SKINNED_SEMANTICS)
}

/// Why a pass's attributes cannot be fed from a layout feeding `fed`.
fn attributes_fed(interface: &WgpuInterface, fed: Fed) -> Result<(), String> {
    for attribute in &interface.attributes {
        let Some((_, types)) = fed.iter().find(|(semantic, _)| *semantic == attribute.semantic) else {
            return Err(format!("it reads {}, which the vertex has not", attribute.semantic));
        };
        if !types.contains(&attribute.ty) {
            return Err(format!("it reads {} as {:?}", attribute.semantic, attribute.ty));
        }
    }
    Ok(())
}

/// The tangent's w for a vertex of `normal`, `tangent` and authored
/// `binormal`: the GL preview's patch, `(dot(cross(N, T), B) < 0) ? -1 : 1`.
pub fn tangent_sign(normal: [f32; 3], tangent: [f32; 3], binormal: [f32; 3]) -> f32 {
    let [n, t] = [normal, tangent];
    let cross = [n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2], n[0] * t[1] - n[1] * t[0]];
    let side = cross[0] * binormal[0] + cross[1] * binormal[1] + cross[2] * binormal[2];
    if side < 0.0 { -1.0 } else { 1.0 }
}

/// The GL preview's read of the shadow mask (blam-shade's `shader_compiler_gen3`,
/// `SHADOW_MASK_FETCH`) and the read it is patched to.
const SHADOW_MASK_FETCH: &str = "texelFetch(l_shadowMask, l_screen_texcoord.xy, l_screen_texcoord.z)";
const SHADOW_MASK_CLAMPED: &str = "texelFetch(l_shadowMask, min(l_screen_texcoord.xy, textureSize(l_shadowMask, 0) - 1), 0)";

/// The engine's textures a pass may read, by the sampler state they are
/// bound with: the G-buffer and shadow mask, the point-sampled lightmap
/// textures and every map a material lacks (point, clamped: `Load`s,
/// `ps_bsp_point_sampler`, the per-vertex fetch, B-5's fallbacks), and the
/// filtered lightmap textures (`ps_bsp_bilinear_sampler`).
const ENGINE_POINT: [&str; 7] = [
    "ps_view_albedo",
    "ps_view_normal",
    "ps_view_shadow_mask",
    "ps_bsp_lightprobe_hybrid_overlay_micro",
    "ps_bsp_lightprobe_hybrid_overlay_macro",
    "vs_bsp_lightprobe_data",
    "vs_bsp_lightprobe_ao_data",
];
const ENGINE_BILINEAR: [&str; 5] = [
    "ps_bsp_lightprobe_hdr_color",
    "ps_bsp_lightprobe_dir_and_bandwidth",
    "ps_bsp_lightprobe_analytic",
    "ps_bsp_lightprobe_hybrid_refinement",
    "ps_lightmap_sharpen_falloff",
];

/// Sampler-state ids for the engine's textures (see [`ENGINE_POINT`]), past
/// the material's own (`base`): textures of one state share a sampler slot,
/// as the game binds the lightmaps through two shared samplers, so a lit
/// pass stays within Metal's 16 samplers a stage.
pub fn engine_sampler_groups(base: u32) -> Vec<(String, u32)> {
    let point = ENGINE_POINT.iter().map(|name| ((*name).to_owned(), base));
    let bilinear = ENGINE_BILINEAR.iter().map(|name| ((*name).to_owned(), base + 1));
    point.chain(bilinear).collect()
}

/// The sampler states a material's passes share slots by: its own maps',
/// then the engine's two ([`engine_sampler_groups`]).
pub fn material_sampler_groups(gen3: &Gen3Material) -> Vec<(String, u32)> {
    let mut groups = sampler_groups(gen3);
    let base = groups.iter().map(|(_, id)| id + 1).max().unwrap_or(0);
    groups.extend(engine_sampler_groups(base));
    groups
}

/// `technique`'s pass of `shader` on `vertex` (fed from `layout`, which
/// feeds `fed`), each stage patched for `depth` (the pixel stage's shadow
/// mask and camo reads as the GL preview patches them) and kept in `stages`
/// once: its vertex and fragment stage ids and its interface.
#[allow(clippy::too_many_arguments)]
fn translate_entry(
    shaders: &mut H4Shaders,
    shader: &str,
    technique: &str,
    vertex: H4Vertex,
    layout: &VertexLayout,
    fed: Fed,
    states: &[(&str, u32)],
    depth: DepthConvention,
    stages: &mut Vec<ShaderStage>,
) -> Result<(ShaderId, Option<ShaderId>, Arc<WgpuInterface>), String> {
    let translated = shaders.technique_pass(shader, technique, vertex, layout.id(), states)?;
    let interface = translated.interface.clone().ok_or_else(|| format!("{technique}: a pass without an interface"))?;
    attributes_fed(&interface, fed).map_err(|why| format!("{shader} {technique}: {why}"))?;
    let mut stage_of = |id, kind: Stage| -> Result<ShaderId, String> {
        let kept = shaders.stage(id).ok_or_else(|| format!("{technique}: a stage the translator did not keep"))?;
        let text = patch_stage(&kept.source, kind, depth).map_err(|why| format!("{shader} {technique}: {why}"))?;
        let text = if kind == Stage::Pixel { text.replace(SHADOW_MASK_FETCH, SHADOW_MASK_CLAMPED).replace(TRUE_SCENE_COLOR, TRUE_SCENE_COLOR_UNDONE) } else { text };
        let stage = ShaderStage { label: "halo4 material", source: StageSource::Glsl { source: Arc::from(text), fragment: kind == Stage::Pixel }, entry: "main".to_owned() };
        let id = stage.id();
        if !stages.iter().any(|known| known.id() == id) {
            stages.push(stage);
        }
        Ok(id)
    };
    let vertex_id = stage_of(translated.vertex, Stage::Vertex)?;
    let fragment = translated.fragment.map(|id| stage_of(id, Stage::Pixel)).transpose()?;
    Ok((vertex_id, fragment, interface))
}

/// Whether the kept pixel stage `fragment` writes the second target
/// (`o_target1`, a decal's `DECAL_OUTPUT_NORMAL`).
fn writes_target_one(stages: &[ShaderStage], fragment: Option<ShaderId>) -> bool {
    let Some(fragment) = fragment else { return false };
    stages.iter().filter(|stage| stage.id() == fragment).any(|stage| match &stage.source {
        StageSource::Glsl { source, .. } => source.contains("o_target1"),
        #[allow(unreachable_patterns)]
        _ => false,
    })
}

/// A Halo 4 material's entries, from what the GL preview's resolve made of it
/// (see the module doc): `(entry, technique)` in drawing order, or why the
/// material is not drawn here.
pub fn h4_entries(gen3: &Gen3Material, has: &mut dyn FnMut(&str) -> bool) -> Result<Vec<(EntryName, &'static str)>, String> {
    let submit = gen3.h4().ok_or("not a Halo 4 material")?;
    if submit.is_hologram() {
        return Err("a hologram draws through `RenderHolograms`, which this frame does not".to_owned());
    }
    // `render_albedo_decals` draws every decal part of an object, whatever
    // its `decal post lighting` flag (the flag is not read on that path, and
    // no other object pass draws a decal part).
    if gen3.decal {
        return Ok(vec![(ALBEDO_DECAL, "_default")]);
    }
    if gen3.draws_albedo_only() {
        return Ok(vec![(ALBEDO, "albedo")]);
    }
    let opaque = gen3.blend == AlphaBlendMode::Opaque;
    let mut entries = Vec::new();
    if gen3.albedo.is_some() && opaque {
        entries.push((ALBEDO, "albedo"));
        entries.push((LIT, "static_probe"));
    } else if opaque || has("single_pass_single_probe") {
        entries.push((LIT, "single_pass_single_probe"));
    } else {
        entries.push((LIT, "albedo"));
    }
    if gen3.fringe.is_some() {
        entries.push((FRINGE, "single_pass_single_probe"));
    }
    Ok(entries)
}

/// What one Halo 4 object's passes read this frame (the object view's).
#[derive(Debug, Clone, Default)]
pub struct H4ObjectValues {
    /// `vs_view_view_projection_matrix`: the GL preview's `view_projection`.
    pub view_projection: [f32; 16],
    /// `camera_to_world` (right, up, backward, eye in its columns).
    pub camera_to_world: [f32; 16],
    /// The pose, three rows a node; empty for the bind pose.
    pub pose: Vec<[f32; 4]>,
    /// The object's placement (4×3, column major); `None` at the origin.
    pub transform: Option<[f32; 12]>,
    /// The engine's globals by uniform name (`h4_frame_values`).
    pub globals: HashMap<String, Gen3Value>,
    pub change_colors: [[f32; 3]; 4],
    /// How many change colours the object has (`H4Features::change_color_count`).
    pub change_color_count: u8,
    pub time: f32,
    pub owner: u8,
    pub functions: Option<FunctionValues>,
    /// The hologram rig's node (`h4_hologram_node`).
    pub hologram_node: [[f32; 4]; 3],
}

/// The name [`H4LevelGlobals::texture`] answers for both dynamic environment
/// externs: the draw's object, BSP instance or cluster selects one cube.
pub const H4_DYNAMIC_CUBEMAP: &str = "dynamic_environment_map_0";

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test control: draws on this thread keep each dynamic-cubemap
    /// sampler's own bitmap (the binding before F15 H2A-VEH).
    pub static OWN_REFLECTION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether [`OWN_REFLECTION`] is set (never outside tests).
fn own_reflection_forced() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        OWN_REFLECTION.with(std::cell::Cell::get)
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        false
    }
}

/// A level's answers to what a Halo 4 material draw reads beyond the
/// material: the engine's globals for the draw's instance (its lightmap
/// constants, its probe, the sun, the exposure) and the textures that are
/// the level's (lightmaps, the shadow mask), by uniform name.
pub trait H4LevelGlobals: Send + Sync {
    fn global(&self, name: &str, view: &View, instance: Option<&Instance>) -> Option<Gen3Value>;

    fn texture(&self, name: &str, instance: Option<&Instance>) -> Option<MaterialTexture> {
        let _ = (name, instance);
        None
    }

    /// The draw's placed object's change colours and how many of them reach
    /// its materials (`render_object_update_change_colors` packs the first
    /// four the object has; `sub_1408C7650`, H2AMP tag_test M, fills
    /// `ps_material_object_parameters` from them). `None` for no object:
    /// white, none counted.
    fn object_change_colors(&self, instance: Option<&Instance>) -> Option<([[f32; 3]; 4], u8)> {
        let _ = instance;
        None
    }
}

type CachedSubmitConstants = ((u32, bool), Arc<Gen3Values>);

struct EntryPass {
    entry: EntryName,
    vertex: VertexKind,
    /// The submit draw whose functions and blend constant it reads.
    draw: H4Draw,
    pass: PassRef,
    interface: Arc<WgpuInterface>,
    uniform_reads: OnceLock<UniformReads>,
    /// Last exact clock/fog pair for draws without object functions or
    /// change colours. View and instance globals are resolved separately.
    submit_constants: Mutex<Option<CachedSubmitConstants>>,
    texture_plan: OnceLock<TexturePlan>,
    own_textures: GenerationMemo<(), Arc<[BoundTexture]>>,
    /// The reference it draws under in place of the stage's
    /// ([`part_stencil_reference`]).
    stencil_reference: Option<u32>,
}

impl EntryPass {
    fn new(entry: EntryName, vertex: VertexKind, pass: PassRef, interface: Arc<WgpuInterface>) -> Self {
        Self {
            entry, vertex, draw: submit_draw(entry), pass, interface,
            stencil_reference: None,
            uniform_reads: OnceLock::new(),
            submit_constants: Mutex::new(None),
            texture_plan: OnceLock::new(),
            own_textures: GenerationMemo::default(),
        }
    }
}

struct UniformReads {
    projection: bool,
    camera_to_world: bool,
    nodes: bool,
    change_colors: bool,
    object_functions: bool,
    lod_biases: Vec<Option<f32>>,
    packed: Option<PackedLevelUniforms>,
}

impl UniformReads {
    fn new(block: &UniformBlock, material: &H4Material) -> Self {
        let reads = |names: &[&str]| block.members.iter().any(|member| names.contains(&member.name.as_str()));
        Self {
            projection: reads(&["vs_view_view_projection_matrix"]),
            camera_to_world: reads(&["vs_view_camera_to_world_matrix", "ps_camera_to_world_matrix", "ps_worldspace_normal_axis"]),
            nodes: reads(&["vs_model_skinning_matrices"]),
            change_colors: reads(&["ps_material_object_parameters"]),
            object_functions: material.gen3.h4().is_some_and(|submit| submit.inputs().next().is_some()),
            lod_biases: block.members.iter().map(|member| member.name.strip_suffix(LOD_BIAS_SUFFIX).map(|name| material.lod_bias(name))).collect(),
            packed: PackedLevelUniforms::new(block),
        }
    }
}

struct TexturePlan {
    bindings: Vec<PlannedBinding>,
    slots: usize,
    depth: Vec<usize>,
}

struct PlannedBinding {
    index: usize,
    slot: usize,
    real: bool,
    dynamic_cube: bool,
    reads_frame: bool,
}

impl TexturePlan {
    fn new(interface: &WgpuInterface, gen3: &Gen3Material) -> Self {
        let mut order: Vec<_> = (0..interface.textures.len()).collect();
        order.sort_by_key(|&index| interface.textures[index].binding);
        let mut slots = HashMap::new();
        let mut depth = Vec::new();
        let bindings = order.into_iter().enumerate().map(|(position, index)| {
            let binding = &interface.textures[index];
            let name = binding.name.as_str();
            let own = gen3.textures.iter().find(|texture| texture.uniform == name);
            let target = matches!(name, "albedo_texture" | "ps_view_albedo" | "normal_texture" | "ps_view_normal");
            let next_slot = slots.len();
            let slot = *slots.entry(binding.sampler_slot).or_insert(next_slot);
            if name.starts_with("psDepthSampler") && binding.kind == InterfaceTextureKind::D2 {
                depth.push(position);
            }
            PlannedBinding {
                index, slot,
                real: own.is_some() || target,
                dynamic_cube: gen3.h4().is_some_and(|submit| submit.takes_dynamic_cubemap(name)),
                // `material_texture` ignores a chosen index if there is no
                // actual image at that index, and for frame targets.
                reads_frame: !target && own.is_some_and(|texture| !texture.frames.is_empty()),
            }
        }).collect();
        Self { bindings, slots: slots.len(), depth }
    }
}

/// A Halo 4 material drawn by the wgpu renderer, with the GL preview's
/// resolved material (bake, maps, per-draw functions).
pub struct H4Material {
    names: OnceLock<Vec<String>>,
    gen3: Arc<Gen3Material>,
    passes: Vec<EntryPass>,
    stages: Vec<ShaderStage>,
    object: Mutex<Option<Arc<H4ObjectValues>>>,
    level: Mutex<Option<Arc<dyn H4LevelGlobals>>>,
    /// Each part's node map, by (mesh, part) (R-B's `NodeMaps`).
    node_maps: Mutex<Option<Arc<crate::render_methods::render_method_submit_reach::NodeMaps>>>,
    /// Sky instances that follow the camera (Reach's rule, Halo 4's
    /// `adjust_sky_object_position` the same: the 360's 0x82b76ea0).
    sky_follow: Mutex<Option<Arc<crate::render_methods::render_method_submit_reach::SkyFollow>>>,
    /// The level's turning devices, whose draws take their pose per draw
    /// (`halo3::device_animation`).
    devices: Mutex<Option<crate::render::render_objects::DeviceAnimations>>,
    /// The level's objects' function values by object index
    /// ([`Self::set_level_objects`]); a draw of no object reads none.
    level_objects: Mutex<Option<Arc<[Halo3LevelObjectState]>>>,
    entries: Vec<(EntryName, String)>,
    /// Drawn through `RenderHolograms` ([`Self::hologram`]): it casts no
    /// self shadow (`H4Game::split` takes holograms out before the shadow).
    hologram: bool,
    /// FRAME-PERF: [`bound_texture`]'s answers by (binding, kind, frame):
    /// of the material's own maps and the stored blocks registered for
    /// them, so kept while the stored blocks' generation holds.
    bound: GenerationMemo<(String, InterfaceTextureKind, Option<usize>), BoundTexture>,
}

/// Values kept by key while a generation holds: a lookup at another
/// generation drops them all first (what they were made from may have
/// changed).
pub(super) struct GenerationMemo<K, V> {
    held: Mutex<(u64, HashMap<K, V>)>,
}

impl<K, V> Default for GenerationMemo<K, V> {
    fn default() -> Self {
        Self { held: Mutex::new((0, HashMap::new())) }
    }
}

impl<K: std::hash::Hash + Eq, V: Clone> GenerationMemo<K, V> {
    /// `key`'s value at `generation`: the one kept, else `make`'s, kept.
    pub(super) fn get_or_make(&self, key: K, generation: u64, make: impl FnOnce() -> V) -> V {
        let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        if held.0 != generation {
            held.1.clear();
            held.0 = generation;
        }
        if let Some(found) = held.1.get(&key) {
            return found.clone();
        }
        let made = make();
        held.1.insert(key, made.clone());
        made
    }
}

impl std::fmt::Debug for H4Material {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("H4Material").field("entries", &self.entries).field("blend", &self.gen3.blend).finish()
    }
}

/// The submit draw an entry reads (`H4PassHooks::draw_values`).
fn submit_draw(entry: EntryName) -> H4Draw {
    if entry == ALBEDO {
        H4Draw::Albedo
    } else if entry == FRINGE {
        H4Draw::Fringe
    } else if entry == HOLOGRAM_OPAQUE {
        H4Draw::HologramOpaque
    } else if entry == HOLOGRAM_BLEND {
        H4Draw::HologramBlend
    } else if entry == HOLOGRAM_POST_BLOOM {
        H4Draw::HologramPostBloom
    } else {
        H4Draw::Lit
    }
}

/// The scene's vertex kind a Halo 4 vertex type answers.
fn vertex_kind(vertex: H4Vertex) -> VertexKind {
    match vertex {
        H4Vertex::World => VertexKind::World,
        H4Vertex::Rigid => VertexKind::Rigid,
        H4Vertex::Skinned => VertexKind::Skinned,
    }
}

impl H4Material {
    /// The object view's material: `shader` (the `material_shader` path the
    /// material names) with `gen3`, the GL preview's resolve of it, its
    /// entries ([`h4_entries`]) on the skinned vertex, patched for `depth`.
    pub fn object(shaders: &mut H4Shaders, shader: &str, gen3: Arc<Gen3Material>, depth: DepthConvention, two_sided: bool) -> Result<Self, String> {
        let wanted = h4_entries(&gen3, &mut |technique| shaders.has_technique(shader, technique))?;
        Self::with_entries(shaders, shader, gen3, &wanted, &[H4Vertex::Skinned], depth, two_sided)
    }

    /// A level's material: `wanted` entries (the structure entry choice) on
    /// each of `vertices` (world for clusters, rigid for instances), on
    /// [`h4_level_layout`].
    pub fn with_entries(
        shaders: &mut H4Shaders,
        shader: &str,
        gen3: Arc<Gen3Material>,
        wanted: &[(EntryName, &'static str)],
        vertices: &[H4Vertex],
        depth: DepthConvention,
        two_sided: bool,
    ) -> Result<Self, String> {
        let groups = material_sampler_groups(&gen3);
        let states: Vec<(&str, u32)> = groups.iter().map(|(name, id)| (name.as_str(), *id)).collect();
        let (mut passes, mut stages, mut entries) = (Vec::new(), Vec::new(), Vec::new());
        for &vertex in vertices {
            let (layout, fed) = if vertex == H4Vertex::Skinned { (h4_skinned_layout(), SKINNED_SEMANTICS) } else { (h4_level_layout(), LEVEL_SEMANTICS) };
            for &(entry, technique) in wanted {
                let (vertex_id, fragment, interface) = translate_entry(shaders, shader, technique, vertex, &layout, fed, &states, depth, &mut stages)?;
                let blend = if entry == FRINGE { AlphaBlendMode::AlphaBlend } else { gen3.blend };
                let mut state = if entry == SPOTLIGHT {
                    spotlight_state(two_sided)
                } else if entry == ALBEDO_DECAL {
                    albedo_decal_state(blend, two_sided, writes_target_one(&stages, fragment))
                } else if entry == ALBEDO_AS_DECAL {
                    albedo_as_decal_state(blend, two_sided)
                } else if entry == SHADOWED_TRANSPARENT {
                    shadowed_transparent_state(blend, two_sided)
                } else {
                    pass_state(if entry == ALBEDO { ALBEDO } else { LIT }, blend, two_sided)
                };
                // Structure and objects laid over decorator-stamped albedo
                // clear the decorator bit, so stage 12 composites only
                // decorators still in view (H4-C, notes-h4-b-halo4.md).
                let stencil_reference = part_stencil_reference(shaders.game(), entry, vertex, gen3.h4().is_some_and(|submit| submit.is_single_pass()));
                if (entry == ALBEDO && !gen3.decorator) || stencil_reference.is_some() {
                    state.stencil = crate::decorators::decorators_halo4::albedo_stencil();
                }
                let pass = PassRef { vertex: vertex_id, fragment, layout: layout.id(), interface: Some(interface.clone()), state };
                passes.push(EntryPass { stencil_reference, ..EntryPass::new(entry, vertex_kind(vertex), pass, interface) });
                if !entries.iter().any(|(known, _): &(EntryName, String)| *known == entry) {
                    entries.push((entry, technique.to_owned()));
                }
            }
        }
        Ok(Self { names: OnceLock::new(), gen3, passes, stages, object: Mutex::new(None), level: Mutex::new(None), node_maps: Mutex::new(None), sky_follow: Mutex::new(None), devices: Mutex::new(None), level_objects: Mutex::new(None), entries, hologram: false, bound: GenerationMemo::default() })
    }

    /// A level part of a material that [draws in the albedo pass
    /// alone](Gen3Material::draws_albedo_only): packed RGBk from `albedo`, no
    /// static redraw. Only an instance's part is stamped for the single-pass
    /// composite ([`part_stencil_reference`]).
    pub(crate) fn packed_albedo(shaders: &mut H4Shaders, shader: &str, gen3: Arc<Gen3Material>, vertex: H4Vertex) -> Result<Self, String> {
        Self::with_entries(shaders, shader, gen3, &[(ALBEDO, "albedo")], &[vertex], DepthConvention::Direct, false)
    }

    /// The object view's hologram (S4-H4): `shader`'s
    /// `single_pass_single_probe` on the skinned vertex as each of
    /// [`h4_hologram_entries`], in [`hologram_state`], reading the submit's
    /// hologram draws (the clip and the rig, `H4Submit::draw_values`).
    pub fn hologram(shaders: &mut H4Shaders, shader: &str, gen3: Arc<Gen3Material>, depth: DepthConvention, two_sided: bool) -> Result<Self, String> {
        let wanted = h4_hologram_entries(&gen3)?;
        let blend = gen3.h4().and_then(|submit| submit.hologram_blend());
        let mut material = Self::with_entries(shaders, shader, gen3, &wanted, &[H4Vertex::Skinned], depth, two_sided)?;
        for pass in &mut material.passes {
            pass.pass.state = hologram_state(pass.entry, blend, two_sided);
        }
        material.hologram = true;
        Ok(material)
    }

    /// The material's own shadow pass, where its shader alpha-tests one:
    /// `shadow_generate` as `shadow_generate_textured` (a pixel stage that
    /// clips) under `REQUIRE_Z_PASS_PIXEL_SHADER` (`techniques.fxh`; Halo 4's
    /// foliage and Forerunner-light shaders, H2AMP's `srf_foliage_clip`), as
    /// [`SHADOW_GENERATE`] on the skinned vertex in the generate state. MCC
    /// renders every caster with its material's `shadow_generate`
    /// (`c_lightmap_shadows_view::render_shadow_generate` halo4_tag_test
    /// 0x140896780: `render_object` in pass 3, entry 13 by
    /// `select_mesh_entry_point_for_pass` 0x1408CE100). A depth-only
    /// technique (no pixel stage) is left to the shared depth-only caster
    /// material, which draws the same depth.
    ///
    /// [`SHADOW_GENERATE`]: crate::render::render_lightmap_shadows::SHADOW_GENERATE
    pub fn with_shadow_generate(mut self, shaders: &mut H4Shaders, shader: &str, depth: DepthConvention) -> Self {
        use crate::render::render_lightmap_shadows::{SHADOW_GENERATE, shadow_generate_state};
        const TECHNIQUE: &str = "shadow_generate";
        // Only opaque parts cast (the caster mirrors take opaque parts), and
        // the shadow pass refuses a single-pass material's.
        if self.gen3.blend != AlphaBlendMode::Opaque || self.gen3.draws_albedo_only() || !shaders.has_technique(shader, TECHNIQUE) {
            return self;
        }
        let groups = material_sampler_groups(&self.gen3);
        let states: Vec<(&str, u32)> = groups.iter().map(|(name, id)| (name.as_str(), *id)).collect();
        let layout = h4_skinned_layout();
        let mut stages = std::mem::take(&mut self.stages);
        let made = translate_entry(shaders, shader, TECHNIQUE, H4Vertex::Skinned, &layout, SKINNED_SEMANTICS, &states, depth, &mut stages);
        self.stages = stages;
        if let Ok((vertex, fragment @ Some(_), interface)) = made {
            let pass = PassRef { vertex, fragment, layout: layout.id(), interface: Some(interface.clone()), state: shadow_generate_state() };
            self.names.take();
            self.passes.push(EntryPass::new(SHADOW_GENERATE, VertexKind::Skinned, pass, interface));
            self.entries.push((SHADOW_GENERATE, TECHNIQUE.to_owned()));
        }
        self
    }

    /// Whether it casts through its own [`Self::with_shadow_generate`] pass.
    #[cfg(test)]
    pub fn casts_own_shadow(&self) -> bool {
        self.passes.iter().any(|pass| pass.entry == crate::render::render_lightmap_shadows::SHADOW_GENERATE)
    }

    /// Whether it draws through `RenderHolograms` ([`Self::hologram`]).
    pub fn is_hologram(&self) -> bool {
        self.hologram
    }

    /// An object material with its full camo (SW-H4b): the shader's
    /// `active_camo` technique on the skinned vertex as [`CAMO`] (in
    /// [`camo_state`]) and [`CAMO_DEPTH`] (in [`camo_depth_state`]), as the
    /// GL preview's `material.camo` (`resolve`: `shader.pass("active_camo")`).
    /// A shader without the technique, or whose pass does not translate,
    /// keeps the material as it was and says why: the GL preview draws no
    /// camo for such a part either.
    pub fn with_camo(mut self, shaders: &mut H4Shaders, shader: &str, depth: DepthConvention, two_sided: bool, has_base: bool) -> (Self, Option<String>) {
        const TECHNIQUE: &str = "active_camo";
        if !shaders.has_technique(shader, TECHNIQUE) {
            return (self, Some(format!("{shader}: no {TECHNIQUE} technique")));
        }
        let groups = material_sampler_groups(&self.gen3);
        let states: Vec<(&str, u32)> = groups.iter().map(|(name, id)| (name.as_str(), *id)).collect();
        let layout = h4_skinned_layout();
        let mut stages = std::mem::take(&mut self.stages);
        let made = translate_entry(shaders, shader, TECHNIQUE, H4Vertex::Skinned, &layout, SKINNED_SEMANTICS, &states, depth, &mut stages);
        self.stages = stages;
        match made {
            Ok((vertex, fragment, interface)) => {
                for (entry, state) in [(CAMO, camo_state(two_sided, has_base)), (CAMO_DEPTH, camo_depth_state(two_sided))] {
                    let pass = PassRef { vertex, fragment, layout: layout.id(), interface: Some(interface.clone()), state };
                    self.names.take();
                    self.passes.push(EntryPass::new(entry, VertexKind::Skinned, pass, interface.clone()));
                    self.entries.push((entry, TECHNIQUE.to_owned()));
                }
                (self, None)
            }
            Err(why) => (self, Some(why)),
        }
    }

    /// Whether its parts cast the object's self shadow: opaque, not a decal,
    /// with a `shadow_generate` pass (the GL preview's `shadow_casters`).
    pub fn casts_shadow(&self) -> bool {
        !self.hologram && self.gen3.blend == AlphaBlendMode::Opaque && !self.gen3.decal && self.gen3.shadow_generate.is_some()
    }

    /// Whether it has a camo pass ([`Self::with_camo`]).
    pub fn has_camo(&self) -> bool {
        self.passes.iter().any(|pass| pass.entry == CAMO)
    }

    /// `entry`'s passes with `state` in place of [`Self::with_entries`]'
    /// (the volume fog's passes 14 and 15 draw in fixed engine states).
    #[must_use]
    pub fn with_entry_state(mut self, entry: EntryName, state: &crate::rasterizer::rasterizer_states::PassState) -> Self {
        for pass in self.passes.iter_mut().filter(|pass| pass.entry == entry) {
            pass.pass.state.clone_from(state);
        }
        self
    }

    pub fn register(&self, cache: &mut ShaderCache) {
        for stage in &self.stages {
            cache.register(stage.clone());
        }
    }

    /// Whether its lit parts draw among the transparents.
    pub fn blended(&self) -> bool {
        self.gen3.blend != AlphaBlendMode::Opaque
    }

    /// Whether a level draw of it takes the view's atmosphere fog
    /// ([`H4Submit::takes_atmosphere_fog`]); a material with no Halo 4
    /// submit, as before.
    ///
    /// [`H4Submit::takes_atmosphere_fog`]: blam_sim::render_methods::material_submit_halo4::H4Submit::takes_atmosphere_fog
    pub fn takes_atmosphere_fog(&self) -> bool {
        self.gen3.h4().is_none_or(|submit| submit.takes_atmosphere_fog())
    }

    /// Whether its parts draw among the transparents: blended, or opaque
    /// with the fog disabled ([`H4Submit::draws_opaque_among_transparents`]).
    ///
    /// [`H4Submit::draws_opaque_among_transparents`]: blam_sim::render_methods::material_submit_halo4::H4Submit::draws_opaque_among_transparents
    pub fn draws_among_transparents(&self) -> bool {
        self.blended() || self.gen3.h4().is_some_and(|submit| submit.draws_opaque_among_transparents())
    }

    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
    pub fn entries(&self) -> &[(EntryName, String)] {
        &self.entries
    }

    /// Every uniform its passes read, by name.
    pub fn uniform_names(&self) -> Vec<&str> {
        if crate::render::render::frame_caches_off("campaign_names") { return self.collect_names(); }
        self.names.get_or_init(|| self.collect_names().into_iter().map(str::to_owned).collect())
            .iter().map(String::as_str).collect()
    }

    fn collect_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self
            .passes
            .iter()
            .filter_map(|pass| pass.interface.block.as_ref())
            .flat_map(|block| block.members.iter().map(|member| member.name.as_str()))
            .collect();
        names.sort_unstable();
        names.dedup();
        names
    }

    /// The node slots its passes' `vs_model_skinning_matrices` hold, if any
    /// reads them (`float4 [70][3]`: the last is the spare).
    pub fn node_slots(&self) -> Option<usize> {
        self.passes
            .iter()
            .filter_map(|pass| pass.interface.block.as_ref())
            .flat_map(|block| block.members.iter())
            .find(|member| member.name == "vs_model_skinning_matrices")
            .map(|member| member.count as usize / 3)
    }

    /// The object view's values for this frame: every draw takes them.
    pub fn set_object(&self, values: H4ObjectValues) {
        *self.object.lock().unwrap_or_else(PoisonError::into_inner) = Some(Arc::new(values));
    }

    /// A level's globals and textures, which its draws read with no object
    /// values set.
    pub fn set_level(&self, level: Arc<dyn H4LevelGlobals>) {
        *self.level.lock().unwrap_or_else(PoisonError::into_inner) = Some(level);
    }

    /// The parts' node maps (R-B's `split_by_node_maps`); `None` where every
    /// part names the model's nodes directly.
    pub fn set_node_maps(&self, maps: Option<Arc<crate::render_methods::render_method_submit_reach::NodeMaps>>) {
        *self.node_maps.lock().unwrap_or_else(PoisonError::into_inner) = maps;
    }

    /// The level's turning devices (by object index).
    pub fn set_device_animations(&self, devices: crate::render::render_objects::DeviceAnimations) {
        *self.devices.lock().unwrap_or_else(PoisonError::into_inner) = Some(devices);
    }

    /// The level's objects by object index: a draw reads its object's
    /// function values (`Halo3LevelObjectState::functions_at`: its
    /// definition's functions with Halo 4's exporters, a device's `position`
    /// and `power` (MCC Halo 4 Sapien `device_compute_function_value`
    /// `0x1412BBD00`, Halo 3's names), a turning gear's at its position
    /// then), as Halo 3's level draws do.
    pub fn set_level_objects(&self, objects: Arc<[Halo3LevelObjectState]>) {
        *self.level_objects.lock().unwrap_or_else(PoisonError::into_inner) = Some(objects);
    }

    /// The level's camera-attached sky instances.
    pub fn set_sky_follow(&self, follow: Arc<crate::render_methods::render_method_submit_reach::SkyFollow>) {
        *self.sky_follow.lock().unwrap_or_else(PoisonError::into_inner) = Some(follow);
    }

    /// What one draw reads: the object view's values if set, else the
    /// level's from the draw's view and instance (the placed object's change
    /// colours, [`H4LevelGlobals::object_change_colors`]; its function values; a turning
    /// device's pose, else the default pose).
    /// The level's globals are looked up for `names` alone, the members the
    /// caller reads (FRAME-PERF: every pass's names were looked up and
    /// sorted per draw, twice, for the one block read).
    fn draw_values(&self, draw: &DrawContext<'_>, names: &[&str]) -> Arc<H4ObjectValues> {
        if let Some(object) = self.object.lock().unwrap_or_else(PoisonError::into_inner).clone() {
            return object;
        }
        let level = self.level.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let instance = draw.scene.instances.get(draw.instance as usize);
        let view = draw.view;
        let vp = view.view_projection();
        let view_projection: [f32; 16] = std::array::from_fn(|i| vp[i / 4][i % 4]);
        let row = |r: usize| [view.view[0][r], view.view[1][r], view.view[2][r]];
        let (_, camera_to_world) = camera_matrices(view.forward, row(1), view.position);
        let mut globals: HashMap<String, Gen3Value> = match &level {
            Some(level) if crate::render::render::frame_caches_off("globals") => {
                self.uniform_names().into_iter().filter_map(|name| level.global(name, view, instance).map(|value| (name.to_owned(), value))).collect()
            }
            Some(level) => names.iter().filter_map(|&name| level.global(name, view, instance).map(|value| (name.to_owned(), value))).collect(),
            None => HashMap::new(),
        };
        // `ComputeDepthFade` (`depth_fade.fxh`) decodes the frame's depth
        // through `psDepthConstants` (`k_ps_depth_fade_depth_constants`),
        // which the engine sets per view and no level global answers.
        if level.is_some()
            && !globals.contains_key(H4_DEPTH_CONSTANTS)
            && (names.contains(&H4_DEPTH_CONSTANTS) || crate::render::render::frame_caches_off("globals") && self.uniform_names().contains(&H4_DEPTH_CONSTANTS))
            && let Some(constants) = h4_depth_constants(view)
        {
            globals.insert(H4_DEPTH_CONSTANTS.to_owned(), Gen3Value::Floats(constants));
        }
        // The view's atmosphere is what `render_transparents` submits
        // (`submit_default_atmosphere(…, 0)`) and its fog table is drawn just
        // before that stage, for the sky's sort and the sorted transparents
        // alike (`reads_transparent_globals`): a level draw elsewhere reads
        // none. The fog
        // flag is kept whether or not the block reads it: the blend
        // constant follows it (`submit_values`).
        if let Some(level) = &level {
            // ZAN-FOG: and only for a material that takes it
            // (`H4Submit::takes_atmosphere_fog`: blended, `disable atmosphere
            // fog` clear).
            let fogged = reads_transparent_globals(draw.stage)
                && self.takes_atmosphere_fog()
                && matches!(level.global(ATMOSPHERE_ON, view, instance), Some(Gen3Value::Integer(1)));
            if !fogged {
                for (name, value) in globals.iter_mut() {
                    if let Some(off) = crate::render::views::render_player_view_halo4::H4ViewAtmosphere::off_value(name) {
                        *value = off;
                    }
                }
            }
            globals.insert(ATMOSPHERE_ON.to_owned(), Gen3Value::Integer(i32::from(fogged)));
        }
        let (change_colors, change_color_count) = level.as_ref().and_then(|level| level.object_change_colors(instance)).unwrap_or(([[1.0; 3]; 4], 0));
        // A turning device's pose at the view's time; else the default.
        let devices = self.devices.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let pose = crate::render::render_objects::device_pose_for(devices.as_deref(), instance.map(|i| i.pick), draw.scene.constants.view.time);
        // The object's function values (`set_level_objects`); none for a draw of no object.
        let objects = self.level_objects.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let functions = Halo3LevelObjectState::functions_for(objects.as_deref(), instance.map(|i| i.pick), draw.scene.constants.view.time);
        Arc::new(H4ObjectValues {
            view_projection,
            camera_to_world,
            pose,
            transform: instance.map(|instance| self.instance_transform(draw, instance)),
            globals,
            change_colors,
            change_color_count,
            time: draw.scene.constants.view.time,
            owner: 0,
            functions,
            hologram_node: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        })
    }

    fn instance_transform(&self, draw: &DrawContext<'_>, instance: &Instance) -> [f32; 12] {
        let follow = self.sky_follow.lock().unwrap_or_else(PoisonError::into_inner).clone();
        match follow.as_ref().and_then(|follow| follow.get(&draw.instance)) {
            Some(&(root, parallax)) => crate::render_methods::render_method_submit_reach::sky_follow_transform(instance.transform, root, parallax, draw.view.position),
            None => draw.scene.placed(draw.instance).unwrap_or(instance.transform),
        }
    }

    /// The draw's own values (`H4PassHooks::draw_values`): the submit's
    /// functions and blend constant for `draw`, and the object's change
    /// colours as `ps_material_object_parameters`.
    fn submit_values(&self, draw: H4Draw, values: &H4ObjectValues, fogged: bool) -> Gen3Values {
        let Some(submit) = self.gen3.h4() else { return Gen3Values::new() };
        let object = DrawnObject { values: values.functions.as_ref(), time: values.time, owner: values.owner };
        let mut drawn = submit.draw_values(draw, &object, values.hologram_node);
        // With the view's fog on, `set_alpha_blend_mode` sets the fogged
        // blend constant (y 0 under the additive states: no inscatter).
        if fogged {
            let constant = Gen3Value::Floats(blend_constant_in_view(submit.blend_state(draw), true));
            for name in ["ps_material_blend_constant", "vs_material_blend_constant"] {
                drawn.insert(name.to_owned(), constant.clone());
            }
        }
        let count = if values.owner == 0 { values.change_color_count } else { 0 };
        drawn.insert("ps_material_object_parameters".to_owned(), Gen3Value::FloatArray(object_parameters(values.change_colors, count)));
        drawn
    }

    fn cached_level_submit_values(&self, pass: &EntryPass, values: &H4ObjectValues, fogged: bool) -> Option<Arc<Gen3Values>> {
        // These level draws use owner 0 and the same identity hologram
        // node. Without function exports or change colours, only the
        // clock and the fogged blend state can change the submit result.
        if values.functions.is_some() || values.change_color_count != 0 {
            return None;
        }
        let key = (values.time.to_bits(), fogged);
        let mut held = pass.submit_constants.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, constants)) = held.as_ref().filter(|(known, _)| *known == key) {
            return Some(constants.clone());
        }
        let constants = Arc::new(self.submit_values(pass.draw, values, fogged));
        *held = Some((key, constants.clone()));
        Some(constants)
    }

    fn lod_bias(&self, texture: &str) -> f32 {
        self.gen3.textures.iter().find(|known| known.uniform == texture).map_or(0.0, |known| known.lod_bias.at(0))
    }

    fn write_node_member(bytes: &mut [u8], member: &UniformMember, values: &H4ObjectValues, map: Option<&[usize]>) {
        let local;
        let pose = match map {
            Some(map) => {
                local = crate::render_methods::render_method_submit_reach::mapped_pose(&values.pose, map);
                &local
            }
            None => &values.pose,
        };
        let rows = node_rows(member.count as usize, pose, values.transform.as_ref());
        write_member(bytes, member, &MemberValue::Value(Gen3Value::FloatArray(rows)));
    }

    fn write_uniform_value(bytes: &mut [u8], member: &UniformMember, value: Gen3Value) {
        match value {
            Gen3Value::FloatArray(rows) if member.ty == ValueType::Mat4x3 => write_mat4x3(bytes, member, &rows),
            value => write_member(bytes, member, &MemberValue::Value(value)),
        }
    }

    /// `block` as this material fills it for `values` (see the module doc).
    /// `lazy`: a level draw's globals asked for member by member
    /// ([`LazyGlobals`]) after `values.globals`.
    fn block_bytes(&self, block: &UniformBlock, values: &H4ObjectValues, map: Option<&[usize]>, lazy: Option<&LazyGlobals<'_>>, drawn: &Gen3Values, reads: Option<&UniformReads>) -> Vec<u8> {
        let mut bytes = vec![0u8; block.size as usize];
        for (index, member) in block.members.iter().enumerate() {
            match member.name.as_str() {
                "vs_view_view_projection_matrix" => write_member(&mut bytes, member, &MemberValue::Matrix(values.view_projection)),
                "vs_view_camera_to_world_matrix" | "ps_camera_to_world_matrix" => write_member(&mut bytes, member, &MemberValue::Matrix(values.camera_to_world)),
                // The DX11 material frame clock is read in seconds from x
                // (e.g. srf_ca_water_zan's 600-second wrap). Use the same
                // view clock as the material's animated texture transforms.
                "vs_time" | "ps_time" => {
                    let time = Gen3Value::Floats([values.time, 0.0, 0.0, 0.0]);
                    write_member(&mut bytes, member, &MemberValue::Value(time));
                }
                "ps_worldspace_normal_axis" => write_mat3(&mut bytes, member, &normal_axis(&values.camera_to_world)),
                "vs_model_skinning_matrices" => Self::write_node_member(&mut bytes, member, values, map),
                // A texture's sampler LOD bias (`TranslateOptions::lod_bias`).
                name if name.ends_with(LOD_BIAS_SUFFIX) => {
                    let texture = &name[..name.len() - LOD_BIAS_SUFFIX.len()];
                    let bias = reads.and_then(|reads| reads.lod_biases[index]).unwrap_or_else(|| self.lod_bias(texture));
                    write_member(&mut bytes, member, &MemberValue::Value(Gen3Value::Floats([bias, 0.0, 0.0, 0.0])));
                }
                name => {
                    let asked;
                    let global = match values.globals.get(name) {
                        Some(found) => Some(found),
                        None => {
                            asked = lazy.and_then(|lazy| lazy.get(name));
                            asked.as_ref()
                        }
                    };
                    let value = global.or_else(|| drawn.get(name)).or_else(|| self.gen3.values.get(name));
                    if let Some(value) = value {
                        Self::write_uniform_value(&mut bytes, member, value.clone());
                    }
                }
            }
        }
        bytes
    }

    fn functions_for(&self, instance: Option<&Instance>, time: f32) -> Option<FunctionValues> {
        // Structure picks have no entry in the placed-object function table.
        let pick = instance?.pick;
        if !matches!(pick.decode(), crate::render::render_picking::Picked::Object(_)) {
            return None;
        }
        let objects = self.level_objects.lock().unwrap_or_else(PoisonError::into_inner).clone();
        Halo3LevelObjectState::functions_for(objects.as_deref(), Some(pick), time)
    }

    fn read_view_uniforms(reads: &UniformReads, view: &View, values: &mut H4ObjectValues) {
        if reads.projection {
            let vp = view.view_projection();
            values.view_projection = std::array::from_fn(|i| vp[i / 4][i % 4]);
        }
        if reads.camera_to_world {
            let up = [view.view[0][1], view.view[1][1], view.view[2][1]];
            (_, values.camera_to_world) = camera_matrices(view.forward, up, view.position);
        }
    }

    fn level_uniforms(&self, pass: &EntryPass, block: &UniformBlock, draw: &DrawContext<'_>, level: &dyn H4LevelGlobals) -> Vec<u8> {
        let reads = pass.uniform_reads.get_or_init(|| UniformReads::new(block, self));
        let instance = draw.scene.instances.get(draw.instance as usize);
        let view = draw.view;
        let time = draw.scene.constants.view.time;
        let fogged = reads_transparent_globals(draw.stage)
            && self.takes_atmosphere_fog()
            && matches!(level.global(ATMOSPHERE_ON, view, instance), Some(Gen3Value::Integer(1)));
        let (change_colors, change_color_count) = if reads.change_colors {
            level.object_change_colors(instance).unwrap_or(([[1.0; 3]; 4], 0))
        } else {
            ([[1.0; 3]; 4], 0)
        };
        let mut values = H4ObjectValues {
            time, change_colors, change_color_count,
            functions: if reads.object_functions { self.functions_for(instance, time) } else { None },
            hologram_node: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            ..Default::default()
        };
        let packed = reads.packed.as_ref().filter(|_| {
            values.functions.is_none() && values.change_color_count == 0
                && !crate::render::render::frame_caches_off("campaign_h4_bake")
        });
        let bytes = packed.map(|packed| {
            packed.base_bytes(reads, view, time, fogged, || {
                Self::read_view_uniforms(reads, view, &mut values);
                let drawn = self.submit_values(pass.draw, &values, fogged);
                self.block_bytes(block, &values, None, None, &drawn, Some(reads))
            })
        });
        let maps = if reads.nodes {
            if let Some(instance) = instance
                && matches!(instance.pick.decode(), crate::render::render_picking::Picked::Object(_))
            {
                let devices = self.devices.lock().unwrap_or_else(PoisonError::into_inner).clone();
                values.pose = crate::render::render_objects::device_pose_for(devices.as_deref(), Some(instance.pick), time);
            }
            values.transform = instance.map(|instance| self.instance_transform(draw, instance));
            self.node_maps.lock().unwrap_or_else(PoisonError::into_inner).clone()
        } else { None };
        let map = maps.as_deref().and_then(|maps| maps.get(&(draw.mesh.0, draw.part))).map(|map| &map[..]);
        let lazy = LazyGlobals { level, view, instance, fogged };
        if let Some((packed, mut bytes)) = packed.zip(bytes) {
            packed.apply_draw_values(&mut bytes, block, &values, map, &lazy);
            return bytes;
        }
        Self::read_view_uniforms(reads, view, &mut values);
        let cached = self.cached_level_submit_values(pass, &values, fogged);
        let uncached;
        let drawn = match cached.as_deref() {
            Some(drawn) => drawn,
            None => {
                uncached = self.submit_values(pass.draw, &values, fogged);
                &uncached
            }
        };
        self.block_bytes(block, &values, map, Some(&lazy), drawn, Some(reads))
    }

    /// `interface`'s textures in binding order, the level's own maps first,
    /// each with its slot's state ([`slot_states`]): the executor binds one
    /// sampler a slot, its first member's.
    fn pass_textures(&self, interface: &WgpuInterface, values: &H4ObjectValues, level: Option<&dyn H4LevelGlobals>, instance: Option<&Instance>) -> Vec<MaterialTexture> {
        let mut bindings: Vec<_> = interface.textures.iter().collect();
        bindings.sort_by_key(|binding| binding.binding);
        let object = DrawnObject { values: values.functions.as_ref(), time: values.time, owner: values.owner };
        let resolved: Vec<(BoundTexture, bool)> = bindings
            .iter()
            .map(|binding| {
                // A dynamic-cubemap sampler (`H4Submit::takes_dynamic_cubemap`)
                // binds the level's cube for this draw, under the
                // material's own sampler state (the extern sets the texture
                // alone); with none, its own bitmap stays bound.
                if !own_reflection_forced()
                    && let Some(level) = level
                    && self.gen3.h4().is_some_and(|submit| submit.takes_dynamic_cubemap(&binding.name))
                    && let Some(cube) = level.texture(H4_DYNAMIC_CUBEMAP, instance)
                {
                    let (_, _, state) = self.bound_texture(&binding.name, binding.kind, None);
                    return ((cube.key, cube.source, state), true);
                }
                match level.and_then(|level| level.texture(&binding.name, instance)) {
                Some(texture) => ((texture.key, texture.source, texture.sampler), true),
                None => {
                    let frame = self.gen3.h4().and_then(|submit| submit.frame(&binding.name, &object));
                    let real = self.gen3.textures.iter().any(|texture| texture.uniform == binding.name) || matches!(binding.name.as_str(), "albedo_texture" | "ps_view_albedo" | "normal_texture" | "ps_view_normal");
                    (self.bound_texture(&binding.name, binding.kind, frame), real)
                }
                }
            })
            .collect();
        let slots: Vec<u32> = bindings.iter().map(|binding| binding.sampler_slot).collect();
        let owned: Vec<(SamplerState, bool)> = resolved.iter().map(|((_, _, state), real)| (*state, *real)).collect();
        let states = slot_states(&slots, &owned);
        resolved
            .into_iter()
            .zip(states)
            .map(|(((key, source, _), _), sampler)| MaterialTexture { key, sampler, source })
            .collect()
    }

    fn planned_textures(&self, pass: &EntryPass, draw: &DrawContext<'_>, object: Option<&H4ObjectValues>, level: Option<&dyn H4LevelGlobals>, instance: Option<&Instance>) -> Vec<MaterialTexture> {
        let plan = pass.texture_plan.get_or_init(|| TexturePlan::new(&pass.interface, &self.gen3));
        if plan.bindings.is_empty() {
            return Vec::new();
        }
        let generation = blam_sim::bitmaps::bitmap_stored::stored_blocks_generation();
        let own = pass.own_textures.get_or_make((), generation, || {
            plan.bindings.iter().map(|planned| {
                let binding = &pass.interface.textures[planned.index];
                self.bound.get_or_make((binding.name.clone(), binding.kind, None), generation, || {
                    bound_texture(&self.gen3, &binding.name, binding.kind, None)
                })
            }).collect()
        });
        let functions = OnceLock::new();
        let time = draw.scene.constants.view.time;
        let own_reflection = own_reflection_forced();
        let mut slots: Vec<Option<(SamplerState, bool)>> = vec![None; plan.slots];
        let mut textures = Vec::with_capacity(plan.bindings.len());
        for (planned, (own_key, own_source, own_state)) in plan.bindings.iter().zip(own.iter()) {
            let binding = &pass.interface.textures[planned.index];
            let (texture, real) = if !own_reflection && planned.dynamic_cube
                && let Some(mut cube) = level.and_then(|level| level.texture(H4_DYNAMIC_CUBEMAP, instance))
            {
                cube.sampler = *own_state;
                (cube, true)
            } else if let Some(texture) = level.and_then(|level| level.texture(&binding.name, instance)) {
                (texture, true)
            } else {
                let frame = if planned.reads_frame && let Some(submit) = self.gen3.h4() {
                    let values = match object {
                        Some(values) => DrawnObject { values: values.functions.as_ref(), time: values.time, owner: values.owner },
                        None => DrawnObject { values: functions.get_or_init(|| self.functions_for(instance, time)).as_ref(), time, owner: 0 },
                    };
                    submit.frame(&binding.name, &values)
                } else {
                    None
                };
                let (key, source, sampler) = match frame {
                    Some(frame) => self.bound_texture(&binding.name, binding.kind, Some(frame)),
                    None => (own_key.clone(), own_source.clone(), *own_state),
                };
                (MaterialTexture { key, source, sampler }, planned.real)
            };
            let slot = &mut slots[planned.slot];
            if slot.is_none() || real && slot.is_some_and(|(_, found_real)| !found_real) {
                *slot = Some((texture.sampler, real));
            }
            textures.push(texture);
        }
        for (texture, planned) in textures.iter_mut().zip(&plan.bindings) {
            texture.sampler = slots[planned.slot].expect("every slot has a binding").0;
        }
        // Like `bind_depth_sampler`: replace after choosing sampler state
        // for the other members of the slot.
        if !plan.depth.is_empty() && level.is_some() && object.is_none()
            && reads_transparent_globals(draw.stage) && h4_depth_constants(draw.view).is_some()
        {
            for &position in &plan.depth {
                textures[position] = MaterialTexture::frame(crate::render::render_stages::TargetRef::Depth, SamplerState::point_clamp());
            }
        }
        textures
    }

    /// [`bound_texture`] of this material, kept once made.
    fn bound_texture(&self, name: &str, kind: InterfaceTextureKind, frame: Option<usize>) -> BoundTexture {
        if crate::render::render::frame_caches_off("bound") {
            return bound_texture(&self.gen3, name, kind, frame);
        }
        let generation = blam_sim::bitmaps::bitmap_stored::stored_blocks_generation();
        self.bound.get_or_make((name.to_owned(), kind, frame), generation, || bound_texture(&self.gen3, name, kind, frame))
    }

    fn entry_pass(&self, entry: EntryName, vertex: Option<VertexKind>) -> Option<&EntryPass> {
        let exact = vertex.and_then(|vertex| self.passes.iter().find(|pass| pass.entry == entry && pass.vertex == vertex));
        exact.or_else(|| self.passes.iter().find(|pass| pass.entry == entry))
    }

    /// The pass a draw drew with: by its vertex stage, the entry's first
    /// otherwise.
    fn drawn_pass(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<&EntryPass> {
        self.passes.iter().find(|pass| pass.entry == entry && pass.pass.vertex == draw.pass.vertex).or_else(|| self.entry_pass(entry, None))
    }
}

/// A level draw's globals, asked for one member at a time: what
/// [`H4Material::draw_values`] gathers for the names it is given, the same
/// value for each (the level's, `psDepthConstants` from the view where the
/// level has none, an atmosphere value switched off outside the fogged
/// stage).
pub(super) struct LazyGlobals<'a> {
    level: &'a dyn H4LevelGlobals,
    view: &'a View,
    instance: Option<&'a Instance>,
    fogged: bool,
}

impl LazyGlobals<'_> {
    fn get(&self, name: &str) -> Option<Gen3Value> {
        if name == ATMOSPHERE_ON {
            return Some(Gen3Value::Integer(i32::from(self.fogged)));
        }
        let mut value = self.level.global(name, self.view, self.instance);
        if value.is_none() && name == H4_DEPTH_CONSTANTS {
            value = h4_depth_constants(self.view).map(Gen3Value::Floats);
        }
        if !self.fogged
            && value.is_some()
            && let Some(off) = crate::render::views::render_player_view_halo4::H4ViewAtmosphere::off_value(name)
        {
            value = Some(off);
        }
        value
    }
}

/// Each texture's sampler, from `own` (its state, and whether it is a real
/// map rather than a constant fallback) and `slots` (its sampler slot): the
/// state of the first real member of its slot, else of the slot's first
/// member. Members of a slot share one state (`sampler_groups`,
/// `engine_sampler_groups` group equal states only), so a real map keeps the
/// state the GL preview gives it; a constant fallback reads alike through
/// any sampler, so it may take its slot's.
pub fn slot_states(slots: &[u32], own: &[(SamplerState, bool)]) -> Vec<SamplerState> {
    slots
        .iter()
        .zip(own)
        .map(|(slot, (state, _))| {
            let mut members = slots.iter().zip(own).filter(|(known, _)| *known == slot).map(|(_, member)| member);
            let first_real = members.clone().find(|(_, real)| *real);
            first_real.or_else(|| members.next()).map_or(*state, |(found, _)| *found)
        })
        .collect()
}

/// `ps_worldspace_normal_axis` (`h4_normal_axis`): `camera_to_world`'s three
/// axes, column after column as GL takes a `mat3`.
pub fn normal_axis(camera_to_world: &[f32; 16]) -> [f32; 9] {
    let c = camera_to_world;
    [c[0], c[1], c[2], c[4], c[5], c[6], c[8], c[9], c[10]]
}

/// A `float4x3` member (GLSL `mat4x3`, std140: four columns of a vec3 in
/// 16 bytes each, a column per HLSL row) from its HLSL rows (`rows[i]`'s
/// first three).
pub fn write_mat4x3(bytes: &mut [u8], member: &UniformMember, rows: &[[f32; 4]]) {
    if member.ty != ValueType::Mat4x3 {
        return;
    }
    for (row, values) in rows.iter().take(4).enumerate() {
        for (column, value) in values.iter().take(3).enumerate() {
            let at = member.offset as usize + row * 16 + column * 4;
            if let Some(slot) = bytes.get_mut(at..at + 4) {
                slot.copy_from_slice(&value.to_le_bytes());
            }
        }
    }
}

/// A `mat3` member, columns 16 bytes apart (std140), from GL's nine floats.
pub fn write_mat3(bytes: &mut [u8], member: &UniformMember, columns: &[f32; 9]) {
    if member.ty != ValueType::Mat3 {
        return;
    }
    for column in 0..3 {
        for row in 0..3 {
            let at = member.offset as usize + column * 16 + row * 4;
            if let Some(slot) = bytes.get_mut(at..at + 4) {
                slot.copy_from_slice(&columns[column * 3 + row].to_le_bytes());
            }
        }
    }
}

/// `depth_fade.fxh`'s constants (`k_ps_depth_fade_depth_constants`).
pub const H4_DEPTH_CONSTANTS: &str = "psDepthConstants";

/// The level stage whose draws may sample the scene depth for
/// `ComputeDepthFade`: the transparents, which hold it read-only
/// (`level_frame`'s frame); the depth-fading surfaces (`srf_*_depth_fade`,
/// `srf_plasma`, `srf_env_distancefade*`) are blended. The sky's own sort
/// before it (`REACH_SKY_TRANSPARENTS_STAGE`) reads the same depth and
/// atmosphere: [`reads_transparent_globals`], Reach's rule, whose stage
/// names are Halo 4's.
pub const H4_DEPTH_READ_STAGE: &str = "transparents";

/// The engine's fog flag for single-pass and particle draws
/// (`s_atmosphere_fog_enable`): 1 where the view's atmosphere is on.
const ATMOSPHERE_ON: &str = "s_atmosphere_fog_enable";

/// `psDepthConstants` for `view`: `ComputeDepthFade` reads the scene's
/// distance as `1 / ((x + y) − y·d)` from the depth `d` at pixel `vPos ·
/// z`, so `y = −b`, `x = a + b` of [`direct_depth_decode`] and `z` 1 (whole
/// pixels); `w` is read by nothing. The light cones' `depth_constants` in
/// the same form. `None` where the view's depth is not decodable.
///
/// [`direct_depth_decode`]: crate::render_methods::render_method_submit::direct_depth_decode
pub fn h4_depth_constants(view: &View) -> Option<[f32; 4]> {
    crate::render_methods::render_method_submit::direct_depth_decode(view).map(|(a, b)| [a + b, -b, 1.0, 0.0])
}

/// `textures` (a pass's, in binding order) with `psDepthSampler`
/// (`PIXEL_TEXTURE_AND_SAMPLER(_2D, psDepthSampler, …, 14)`) on the frame's
/// depth. Left on the placeholder with the constants unset, the fade read
/// an infinite scene distance: never fading, and a `Depth Fade Invert`
/// surface gone whole.
pub fn bind_depth_sampler(interface: &WgpuInterface, textures: &mut [MaterialTexture]) {
    let mut bindings: Vec<_> = interface.textures.iter().collect();
    bindings.sort_by_key(|binding| binding.binding);
    for (binding, texture) in bindings.iter().zip(textures.iter_mut()) {
        if binding.name.starts_with("psDepthSampler") && binding.kind == InterfaceTextureKind::D2 {
            *texture = MaterialTexture::frame(crate::render::render_stages::TargetRef::Depth, SamplerState::point_clamp());
        }
    }
}

impl MaterialPasses for H4Material {
    fn lod_biases(&self) -> Vec<(String, blam_sim::bitmaps::bitmap_images::LodBias)> {
        self.gen3.textures.iter().map(|texture| (texture.uniform.clone(), texture.lod_bias)).collect()
    }

    fn animated_images(&self, visit: &mut dyn FnMut(MaterialTexture, InterfaceTextureKind)) {
        let bound = |binding: &TextureBinding, image: usize| {
            let (key, source, sampler) = self.bound_texture(&binding.name, binding.kind, Some(image));
            MaterialTexture { key, sampler, source }
        };
        visit_frame_images(&self.gen3, self.passes.iter().map(|pass| &*pass.interface), bound, visit);
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        self.entry_pass(entry, Some(vertex)).map(|pass| pass.pass.clone())
    }

    fn stencil_reference(&self, entry: EntryName) -> Option<u32> {
        self.entry_pass(entry, None)?.stencil_reference
    }

    /// Never: every draw's block holds its own instance's nodes and light.
    fn merges_instances(&self, entry: EntryName) -> bool {
        let _ = entry;
        false
    }

    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        let Some(pass) = self.drawn_pass(entry, draw) else { return Vec::new() };
        let level = self.level.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let instance = draw.scene.instances.get(draw.instance as usize);
        if !crate::render::render::frame_caches_off("campaign_h4")
            && !crate::render::render::frame_caches_off("bound")
            && !crate::render::render::frame_caches_off("globals")
        {
            let object = self.object.lock().unwrap_or_else(PoisonError::into_inner).clone();
            return self.planned_textures(pass, draw, object.as_deref(), level.as_deref(), instance);
        }
        // The textures read no global (`pass_textures`): none looked up.
        let mut textures = self.pass_textures(&pass.interface, &self.draw_values(draw, &[]), level.as_deref(), instance);
        let level_draw = level.is_some() && self.object.lock().unwrap_or_else(PoisonError::into_inner).is_none();
        if level_draw && reads_transparent_globals(draw.stage) && h4_depth_constants(draw.view).is_some() {
            bind_depth_sampler(&pass.interface, &mut textures);
        }
        textures
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let Some(pass) = self.drawn_pass(entry, draw) else { return Vec::new() };
        let Some(block) = pass.interface.block.as_ref() else { return Vec::new() };
        let level = self.level.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let level_draw = level.is_some() && self.object.lock().unwrap_or_else(PoisonError::into_inner).is_none();
        let lazy_globals = !crate::render::render::frame_caches_off("globals");
        if let Some(level) = level.as_deref().filter(|_| level_draw && lazy_globals)
            && !crate::render::render::frame_caches_off("campaign_h4")
        {
            return self.level_uniforms(pass, block, draw, level);
        }
        let maps = self.node_maps.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let map = maps.as_deref().and_then(|maps| maps.get(&(draw.mesh.0, draw.part)));
        let lazy_level = level.as_deref().filter(|_| level_draw && lazy_globals);
        let names: Vec<&str> = if lazy_level.is_some() { Vec::new() } else { block.members.iter().map(|member| member.name.as_str()).collect() };
        let values = self.draw_values(draw, &names);
        let fogged = matches!(values.globals.get(ATMOSPHERE_ON), Some(Gen3Value::Integer(1)));
        let lazy = lazy_level.map(|level| LazyGlobals { level, view: draw.view, instance: draw.scene.instances.get(draw.instance as usize), fogged });
        let drawn = self.submit_values(pass.draw, &values, fogged);
        self.block_bytes(block, &values, map.map(|map| &map[..]), lazy.as_ref(), &drawn, None)
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.stages.iter().find(|stage| stage.id() == id).cloned()
    }

    fn sort_layer(&self) -> SortLayer {
        SortLayer(self.gen3.sort_layer as u8)
    }

    /// The material's `sort offset` (`GetMaterialTransparentSortOffset`,
    /// X360 0x82A7AA78): ca_zanzibar's sky draws its background (10), sun
    /// (5) and ocean (1) before the fake fog, island and city sheets (0),
    /// all sorting from the sky's origin (MCC capture B, events 1148 to
    /// 1285).
    fn sort_offset(&self) -> f32 {
        self.gen3.h4().map_or(0.0, |submit| submit.sort_offset())
    }
}

pub use blam_sim::render_methods::render_method_types::LOD_BIAS_SUFFIX;

/// What a level draw's instance is lit by, for [`H4LevelGlobals`]
/// implementations: the BSP of a lightmapped instance.
pub fn lit_bsp(instance: Option<&Instance>) -> Option<u8> {
    match instance.map(|instance| instance.lighting) {
        Some(InstanceLighting::PerPixel { bsp } | InstanceLighting::PerVertex { bsp, .. }) => Some(bsp),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The references each game's parts draw under, and what they do to the
    /// scenario decals and the single-pass composite after them. `None` keeps
    /// the albedo stage's 0x0F, or no stencil on a queue's stage.
    #[test]
    fn parts_stamp_their_games_stencil() {
        use crate::effects::decals_halo4::decal_stencil_passes;
        use crate::render::views::render_player_view_halo4::{STATIC_LIGHTING, TRANSPARENT};
        let (cluster, instance, object) = (H4Vertex::World, H4Vertex::Rigid, H4Vertex::Skinned);
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let h2a = game == GameId::Halo2Amp;
            for (entry, vertex, single_pass, reference) in [
                (ALBEDO, cluster, false, None),
                (ALBEDO, instance, false, None),
                (ALBEDO, object, false, None),
                (ALBEDO, cluster, true, None),
                (ALBEDO, instance, true, Some(0xAF)),
                (ALBEDO, object, true, None),
                (ALBEDO_AS_DECAL, instance, false, h2a.then_some(0x0F)),
                (ALBEDO_AS_DECAL, instance, true, h2a.then_some(0xAF)),
                (ALBEDO_AS_DECAL, object, false, Some(0x2F)),
                (SHADOWED_TRANSPARENT, instance, false, h2a.then_some(0xAF)),
                (SHADOWED_TRANSPARENT, object, false, Some(0x2F)),
                (TRANSPARENT, cluster, false, None),
                (TRANSPARENT, instance, false, h2a.then_some(0xAF)),
                (TRANSPARENT, object, false, Some(0x2F)),
                (STATIC_LIGHTING, cluster, false, None),
                (STATIC_LIGHTING, instance, false, None),
                (STATIC_LIGHTING, object, false, Some(0x0F)),
                (SPOTLIGHT, instance, false, None),
                (SPOTLIGHT, object, false, Some(0x0F)),
                (LIT, instance, true, None),
            ] {
                assert_eq!(part_stencil_reference(game, entry, vertex, single_pass), reference, "{game:?} {entry:?} {vertex:?} single pass {single_pass}");
            }
            // An object's part drawn as a decal keeps the scenario decals
            // off it, and is not composited; an instance's leaves them on.
            let stamped = |vertex| part_stencil_reference(game, ALBEDO_AS_DECAL, vertex, false).unwrap_or(0) & 0xF0;
            assert!(!decal_stencil_passes(stamped(object)) && stamped(object) & 0x80 == 0, "{game:?}");
            assert!(decal_stencil_passes(stamped(instance)), "{game:?}");
        }
    }

    #[test]
    fn planned_level_material_matches_full_submission() {
        use crate::render::render::FRAME_PART_OFF;
        use crate::render::render_instance::{DrawableTags, PickId};
        use crate::render::render_mesh::MeshId;
        use crate::render::render_scene::Scene;
        use crate::render::render_stages::TargetRef;
        use blam_shade::interface::TextureBinding;
        use blam_shade::shader_compiler::shader_compiler_gen3::Gen3Pass;
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::render::render_quads::GlobalSortLayer;
        use blam_sim::render_methods::material_submit_halo4::H4Submit;
        use blam_sim::render_methods::render_method_types::Gen3MaterialDialect;
        use blam_tags::material::BakedMaterial;

        struct Level;
        impl H4LevelGlobals for Level {
            fn global(&self, name: &str, view: &View, instance: Option<&Instance>) -> Option<Gen3Value> {
                match name {
                    ATMOSPHERE_ON => Some(Gen3Value::Integer(1)),
                    "user_parameter_160" if instance.is_some_and(|instance| instance.pick == PickId::object(1)) => Some(Gen3Value::Floats([2.0; 4])),
                    "ps_material_shader_transforms" if instance.is_some_and(|instance| instance.pick == PickId::object(2)) => {
                        Some(Gen3Value::FloatArray(vec![[view.size[0] as f32; 4]]))
                    }
                    _ => None,
                }
            }
            fn texture(&self, name: &str, instance: Option<&Instance>) -> Option<MaterialTexture> {
                let index = instance?.pick.0 & 1;
                (name == "lightmap").then(|| MaterialTexture::frame(TargetRef::Frame(index), SamplerState::wrap()))
            }
            fn object_change_colors(&self, instance: Option<&Instance>) -> Option<([[f32; 3]; 4], u8)> {
                (instance?.pick == PickId::object(1)).then_some(([[0.5; 3]; 4], 1))
            }
        }

        let bake = BakedMaterial { alpha_blend_mode: AlphaBlendMode::Additive, real_vectors: vec![[1.0; 4]], ..Default::default() };
        let submit = H4Submit::new(bake, 0, 0, None);
        let gen3 = Arc::new(Gen3Material {
            values: submit.baked_values(),
            dialect: Gen3MaterialDialect::Halo4(Arc::new(submit)),
            albedo: None,
            lit: Arc::new(Gen3Pass { fullscreen: false, vertex: String::new(), pixel: String::new(), uniforms: Vec::new(), textures: Vec::new() }),
            fringe: None, screen_maps: Vec::new(), decal: false, decal_modulates_specular: false, after_lighting: false,
            sort_layer: GlobalSortLayer::Invalid, prt: [None, None, None], camo: None, shadow_generate: None, dynamic_light: None,
            blend: AlphaBlendMode::Additive, textures: Vec::new(), change_colors: Vec::new(), animations: Vec::new(), shield: None, decorator: false,
        });
        let member = |name: &str, ty, offset, count| UniformMember { name: name.to_owned(), ty, offset, count, stride: if count > 1 { 16 } else { 0 } };
        let binding = |name: &str, binding| TextureBinding { name: name.to_owned(), kind: InterfaceTextureKind::D2, binding, sampler_slot: 0 };
        let interface = Arc::new(WgpuInterface {
            block: Some(UniformBlock { size: 320, members: vec![
                member("vs_view_view_projection_matrix", ValueType::Mat4, 0, 1),
                member("vs_model_skinning_matrices", ValueType::Vec4, 64, 3),
                member("ps_material_object_parameters", ValueType::Vec4, 112, 4),
                member("user_parameter_160", ValueType::Vec4, 176, 1),
                member("ps_material_blend_constant", ValueType::Vec4, 192, 1),
                member("vs_time", ValueType::Vec4, 208, 1),
                member("ps_material_shader_transforms", ValueType::Vec4, 224, 2),
                member("ps_camera_to_world_matrix", ValueType::Mat4, 256, 1),
            ] }),
            textures: vec![binding("lightmap", 2), binding("psDepthSampler_texture", 1), binding("fallback", 0)],
            ..Default::default()
        });
        let pass = PassRef { vertex: ShaderId(1), fragment: None, layout: h4_level_layout().id(), interface: Some(interface.clone()), state: pass_state(LIT, AlphaBlendMode::Additive, false) };
        let material = H4Material {
            names: OnceLock::new(),
            gen3, passes: vec![EntryPass::new(LIT, VertexKind::Rigid, pass.clone(), interface)],
            stages: Vec::new(), object: Mutex::new(None), level: Mutex::new(Some(Arc::new(Level))),
            node_maps: Mutex::new(None), sky_follow: Mutex::new(None), devices: Mutex::new(None), level_objects: Mutex::new(None),
            entries: Vec::new(), hologram: false, bound: GenerationMemo::default(),
        };
        let view = FlyingCamera::default().view([64, 32]);
        let mut reprojected_view = view;
        reprojected_view.projection[0][0] *= 0.5;
        let mut moved_view = reprojected_view;
        moved_view.position[0] += 2.0;
        let mut resized_view = moved_view;
        resized_view.size = [128, 32];
        let mut scene = Scene::default();
        for index in 0..3 {
            scene.instances.push(Instance {
                mesh: MeshId(0), transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, index as f32, 0.0, 0.0],
                lighting: InstanceLighting::None, cubemap: None, fade: Default::default(),
                cluster: None, tags: DrawableTags::OBJECT, pick: PickId::object(index),
            });
        }
        for (time, view) in [(1.0, &view), (1.0, &reprojected_view), (1.0, &moved_view), (1.0, &resized_view), (2.0, &resized_view)] {
            scene.constants.view.time = time;
            for (stage, instance) in [(H4_DEPTH_READ_STAGE, 0), (H4_DEPTH_READ_STAGE, 2), ("albedo", 0), (H4_DEPTH_READ_STAGE, 1), (H4_DEPTH_READ_STAGE, 0)] {
                let draw = DrawContext { stage, view, scene: &scene, instance, instances: &[instance], mesh: MeshId(0), part: 0, pass: &pass };
                let answers = || {
                    let bytes = material.draw_uniforms(LIT, &draw);
                    let textures = material.draw_textures(LIT, &draw).into_iter().map(|t| (t.key, t.sampler)).collect::<Vec<_>>();
                    (bytes, textures)
                };
                let actual = answers();
                for control in ["campaign_h4_bake", "campaign_h4"] {
                    let previous = FRAME_PART_OFF.replace(Some(control));
                    let baseline = answers();
                    FRAME_PART_OFF.set(previous);
                    assert_eq!(actual, baseline, "{control}: {stage}, instance {instance}, time {time}");
                }
                assert_eq!(actual.1[0].1, SamplerState::wrap(), "fallback takes the first real sampler's state");
                if instance == 2 {
                    assert_eq!(&actual.0[224..228], &(view.size[0] as f32).to_le_bytes());
                    assert_eq!(&actual.0[240..256], &[0; 16], "a shorter override clears the rest of the baked array");
                }
            }
        }
    }

    #[test]
    fn zanzibar_puddle_draw_submits_wave_time_and_color_map_transform() {
        use crate::render::render::FRAME_PART_OFF;
        use crate::render::render_mesh::MeshId;
        use crate::render::render_scene::Scene;
        use crate::render::views::render_player_view_halo4::TRANSPARENT;
        use blam_sim::models::models::RenderModelMaterial;
        use blam_tags::game::GameId;

        let Some(source) = blam_sim::tag_files::test_kits::kit_source(GameId::Halo2Amp) else {
            eprintln!("no H2AMP kit, skipped");
            return;
        };
        let host = crate::host::test_host();
        let reader = crate::host::loader_for(&host, &source, true);
        let path = r"levels\sway\ca_zanzibar\materials\ca_zan_water_puddle_beach";
        let wanted = RenderModelMaterial { shader_path: path.to_owned(), shader_group: u32::from_be_bytes(*b"mat "), ..Default::default() };
        let resolved = host.resolve_model_textures(&reader, &mut crate::host::resolve_caches(&source), &[wanted]).remove(0);
        let gen3 = resolved.gen3.unwrap_or_else(|| panic!("{path}: {:?}", resolved.description.error));
        let tag = reader.load(path, "material", *b"mat ").expect("puddle material");
        let authored = blam_tags::material::Material::from_tag(&tag);
        let offset_v = authored.parameter("color_map").unwrap().functions.iter()
            .find(|f| f.kind == blam_tags::material::MaterialFunctionType::OffsetV).expect("color_map V offset");
        let header = offset_v.function.as_ref().unwrap().as_blob().unwrap().header();
        assert_eq!(offset_v.time_period, 10.0);
        assert_eq!((header.clamp_range_min(), header.clamp_range_max()), (-0.075, 0.005));
        let shader = authored.shader;
        let mut shaders = H4Shaders::new(&host, &source);
        let material = H4Material::with_entries(
            &mut shaders, &shader, gen3, &[(TRANSPARENT, "single_pass_per_pixel")], &[H4Vertex::Rigid], DepthConvention::Direct, false,
        ).expect("puddle shader translates");
        // Exercise the level path, including re-evaluating the animated
        // constants when the mapped clock changes.
        struct Level;
        impl H4LevelGlobals for Level {
            fn global(&self, _: &str, _: &View, _: Option<&Instance>) -> Option<Gen3Value> {
                None
            }
        }
        material.set_level(Arc::new(Level));
        let pass = material.pass(TRANSPARENT, VertexKind::Rigid).expect("puddle transparent pass");
        let blend = pass.state.blend[0].state().expect("puddle alpha blend");
        assert_eq!((blend.color.src_factor, blend.color.dst_factor), (wgpu::BlendFactor::SrcAlpha, wgpu::BlendFactor::OneMinusSrcAlpha));
        let interface = pass.interface.as_ref().unwrap();
        let block = interface.block.as_ref().unwrap();
        let offset = |name: &str| block.members.iter().find(|m| m.name == name).unwrap_or_else(|| panic!("missing {name}")).offset as usize;
        let time_at = offset("vs_time");
        let transform_at = offset("ps_material_shader_transforms");
        let mut bindings: Vec<_> = interface.textures.iter().collect();
        bindings.sort_by_key(|binding| binding.binding);
        let slot = bindings.iter().position(|binding| binding.name == "color_mapTexture").expect("color map binding");
        let view = View::default();
        let mut scene = Scene::default();
        // Sapien 0x140C251A0 divides by the period. Its cosine lookup
        // (0x14073C730) reads 255 at phase 0 and 0 at both taps for 0.5;
        // 0x1405A81A0 maps those to the authored output bounds above.
        for (time, expected_v) in [(0.0, 0.005), (5.0, -0.075)] {
            scene.constants.view.time = time;
            let draw = DrawContext { stage: "transparents", view: &view, scene: &scene, instance: 0, instances: &[0], mesh: MeshId(0), part: 0, pass: &pass };
            let bytes = material.draw_uniforms(TRANSPARENT, &draw);
            let previous = FRAME_PART_OFF.replace(Some("campaign_h4"));
            let baseline = material.draw_uniforms(TRANSPARENT, &draw);
            FRAME_PART_OFF.set(previous);
            assert_eq!(bytes, baseline, "animated constants at {time}s");
            let float = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            assert_eq!(float(time_at), time);
            assert_eq!([float(transform_at), float(transform_at + 4), float(transform_at + 8)], [1.0, 1.0, 0.0]);
            let v = float(transform_at + 12);
            eprintln!("Zanzibar color_map at {time}s: V offset {v}, expected {expected_v}");
            assert!((v - expected_v).abs() < 1e-7, "color_map V at {time}s: {v} vs {expected_v}");

            let textures = material.draw_textures(TRANSPARENT, &draw);
            let image = textures[slot].source.describe().expect("stored puddle bitmap");
            assert!(image.contains("ca_zan_water_beach_diff"), "{image}");
            assert_eq!(textures[slot].sampler.address[..2], [wgpu::AddressMode::Repeat, wgpu::AddressMode::ClampToEdge]);
        }
    }

    /// With the Halo 4 kit: Valhalla's tree leaves (`srf_foliage_clip`,
    /// `REQUIRE_Z_PASS_PIXEL_SHADER`) cast through their own
    /// `shadow_generate`, a pass with a pixel stage that clips, so their
    /// shadow is cut out; the control, a plain `srf_blinn` material (the
    /// cruise missile's), whose technique is depth-only, keeps the shared
    /// solid caster.
    #[test]
    fn foliage_casts_through_its_own_alpha_tested_shadow_generate() {
        use blam_sim::models::models::RenderModelMaterial;
        use crate::render::render_lightmap_shadows::SHADOW_GENERATE;
        use blam_tags::game::GameId;
        let Some(source) = blam_sim::tag_files::test_kits::kit_source(GameId::Halo4) else {
            eprintln!("no Halo 4 kit, skipped");
            return;
        };
        let reader = crate::host::loader_for(&crate::host::test_host(), &source, true);
        let mut caches = crate::host::resolve_caches(&source);
        let mut shaders = H4Shaders::new(&crate::host::test_host(), &source);
        let mut build = |path: &str| -> H4Material {
            let wanted = RenderModelMaterial { shader_path: path.to_owned(), shader_group: u32::from_be_bytes(*b"mat "), ..Default::default() };
            let resolved = crate::host::test_host().resolve_model_textures(&reader, &mut caches, &[wanted]).remove(0);
            let gen3 = resolved.gen3.unwrap_or_else(|| panic!("{path}: {:?}", resolved.description.error));
            let tag = reader.load(path, "material", *b"mat ").expect("the material reads");
            let shader = blam_tags::material::Material::from_tag(&tag).shader;
            H4Material::with_entries(&mut shaders, &shader, gen3, &[(ALBEDO, "albedo")], &[H4Vertex::Skinned], DepthConvention::Direct, false)
                .expect("the albedo pass translates")
                .with_shadow_generate(&mut shaders, &shader, DepthConvention::Direct)
        };
        let leaves = build("levels\\multi\\z11_valhalla\\materials\\tree_valhalla_leaves");
        assert!(leaves.casts_own_shadow(), "the leaves cast through their own pass");
        let pass = leaves.pass(SHADOW_GENERATE, VertexKind::Skinned).expect("a skinned shadow pass");
        let fragment = pass.fragment.and_then(|id| leaves.stage(id)).expect("the pass clips in a pixel stage");
        let StageSource::Glsl { source: text, .. } = &fragment.source else { panic!("translated GLSL") };
        assert!(text.contains("discard"), "the pixel stage alpha-tests");
        let solid = build("objects\\vehicles\\remote_vehicles\\rv_cruise_missile\\shaders\\rv_cruise_missile");
        assert!(!solid.casts_own_shadow(), "control: a depth-only technique keeps the shared caster");
        assert!(solid.pass(SHADOW_GENERATE, VertexKind::Skinned).is_none());
    }

    /// A bound texture kept by `H4Material`'s memo follows the stored
    /// blocks registered for its image: bound before the image's blocks
    /// are registered, it is the decode; the next frame, after they are,
    /// it is the blocks. The control: the same memo held at its first
    /// generation (not validated) keeps the decode.
    #[test]
    fn a_kept_binding_follows_the_stored_blocks_registered_for_its_image() {
        use blam_sim::bitmaps::bitmap_images::Image;
        use blam_sim::bitmaps::bitmap_images::ImageTexels;
        use blam_sim::bitmaps::bitmap_stored::{BlocksView, StoredBlocks, register_stored_blocks, stored_blocks_generation};
        use crate::render_methods::render_method_submit::stored_blocks_texture;
        let image = Arc::new(Image::volume_of(1, 1, 1, vec![0; 4]));
        let bind = || stored_blocks_texture(&image, ImageTexels::Linear, true).map(|(key, _)| key);
        let memo: GenerationMemo<&str, Option<crate::cache::texture_cache::TextureKey>> = GenerationMemo::default();
        let unvalidated: GenerationMemo<&str, Option<crate::cache::texture_cache::TextureKey>> = GenerationMemo::default();
        let first = stored_blocks_generation();
        assert_eq!(memo.get_or_make("map", first, bind), None, "frame 1: no blocks, the decode");
        assert_eq!(unvalidated.get_or_make("map", first, bind), None);
        let blocks = StoredBlocks {
            reread: blam_sim::tag_files::tag_loader::TagReread::new(Arc::new(blam_tags::tag_file_backends::TagSource::SingleFile { path: std::path::PathBuf::from("t") }), None),
            path: "t".to_owned(),
            index: 0,
            format: blam_tags::bitmap::BitmapFormat::A8r8g8b8,
            cube: false,
            depth: Some(1),
            array: None,
            width: 1,
            height: 1,
            mips: 1,
            order: blam_tags::bitmap::SubresourceOrder::ChainMajor,
            view: BlocksView::Native { srgb: false },
        };
        register_stored_blocks(&image, Arc::new(blocks));
        let second = stored_blocks_generation();
        assert_ne!(first, second, "registering moves the generation");
        let now = memo.get_or_make("map", second, bind);
        assert!(now.as_ref().is_some_and(|key| key.tag.starts_with("<blocks")), "frame 2: the blocks ({now:?})");
        assert_eq!(unvalidated.get_or_make("map", first, bind), None, "control: held at its first generation, the decode stays");
    }

    /// A binormal on `N × T`'s side keeps +1, a mirrored one −1: the GL
    /// patch's sign.
    #[test]
    fn the_tangent_w_is_the_gl_patch_sign() {
        let (n, t) = ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        assert_eq!(tangent_sign(n, t, [0.0, 1.0, 0.0]), 1.0);
        assert_eq!(tangent_sign(n, t, [0.0, -1.0, 0.0]), -1.0);
    }

    /// The layouts' attributes fill their strides exactly, and a pass reading
    /// what a layout lacks (the skinned one's indices from the level one, an
    /// integer stream) is refused.
    #[test]
    fn the_halo4_layouts_feed_what_their_vertices_read() {
        for layout in [h4_skinned_layout(), h4_level_layout()] {
            let sum: u32 = layout.attributes.iter().map(|a| a.format.size()).sum();
            assert_eq!(sum, layout.stride);
        }
        assert_ne!(h4_skinned_layout().id(), h4_level_layout().id());
        let attribute = |semantic: &str, ty| blam_shade::interface::Attribute { semantic: semantic.to_owned(), location: 0, ty };
        let skinned = WgpuInterface { attributes: vec![attribute("POSITION0", ValueType::Vec4), attribute("BLENDINDICES0", ValueType::Vec4)], ..Default::default() };
        assert!(attributes_fed(&skinned, SKINNED_SEMANTICS).is_ok());
        assert!(attributes_fed(&skinned, LEVEL_SEMANTICS).is_err(), "the level vertex has no node indices");
        let lightmapped = WgpuInterface { attributes: vec![attribute("TEXCOORD1", ValueType::Vec2)], ..Default::default() };
        assert!(attributes_fed(&lightmapped, LEVEL_SEMANTICS).is_ok());
        assert!(attributes_fed(&lightmapped, SKINNED_SEMANTICS).is_err());
        let integer = WgpuInterface { attributes: vec![attribute("BLENDINDICES0", ValueType::UVec4)], ..Default::default() };
        assert!(attributes_fed(&integer, SKINNED_SEMANTICS).is_err());
    }

    /// The normal axis is `camera_to_world`'s first three columns' first
    /// three rows, written column by column 16 bytes apart; a member of
    /// another type is left alone.
    #[test]
    fn the_normal_axis_writes_as_a_std140_mat3() {
        let c2w: [f32; 16] = std::array::from_fn(|i| i as f32 + 1.0);
        let axis = normal_axis(&c2w);
        assert_eq!(axis, [1.0, 2.0, 3.0, 5.0, 6.0, 7.0, 9.0, 10.0, 11.0]);
        let member = UniformMember { name: "ps_worldspace_normal_axis".to_owned(), ty: ValueType::Mat3, offset: 16, stride: 0, count: 1 };
        let mut bytes = vec![0u8; 64];
        write_mat3(&mut bytes, &member, &axis);
        let float = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        assert_eq!((float(16), float(24), float(28)), (1.0, 3.0, 0.0), "column 0, its pad untouched");
        assert_eq!((float(32), float(48), float(56)), (5.0, 9.0, 11.0));
        let mut other = vec![0u8; 64];
        write_mat3(&mut other, &UniformMember { ty: ValueType::Mat4, ..member }, &axis);
        assert!(other.iter().all(|byte| *byte == 0));
    }

    /// The shadow mask's read is patched as the GL preview patches it.
    #[test]
    fn the_shadow_mask_read_stays_inside_its_texture() {
        let text = format!("x = {SHADOW_MASK_FETCH};");
        let patched = text.replace(SHADOW_MASK_FETCH, SHADOW_MASK_CLAMPED);
        assert!(patched.contains("textureSize(l_shadowMask, 0) - 1"));
        assert_ne!(patched, text);
    }

    /// A lit pass of 18 textures (six material maps over two states, the
    /// twelve engine textures) groups into 4 sampler slots through
    /// `engine_sampler_groups`; the control, the same textures with no
    /// states, wants a slot each, 18, past the 16 a stage binds.
    #[test]
    fn a_lit_pass_of_18_textures_groups_within_16_samplers() {
        use blam_shade::hlsl::wgpu_layout::assign_sampler_slots;
        use blam_shade::interface::MAX_SAMPLERS;
        let maps = ["base_map", "detail_map", "bump_map", "bump_detail_map", "specular_map", "color_mask_map"];
        let mut names: Vec<String> = maps.iter().map(|name| (*name).to_owned()).collect();
        names.extend(ENGINE_POINT.iter().chain(&ENGINE_BILINEAR).map(|name| (*name).to_owned()));
        assert_eq!(names.len(), 18);
        let mut groups: Vec<(String, u32)> = maps.iter().enumerate().map(|(at, name)| ((*name).to_owned(), (at % 2) as u32)).collect();
        let base = groups.iter().map(|(_, id)| id + 1).max().unwrap_or(0);
        groups.extend(engine_sampler_groups(base));
        let states: Vec<(&str, u32)> = groups.iter().map(|(name, id)| (name.as_str(), *id)).collect();
        let slots = assign_sampler_slots(&names, &states).unwrap();
        let count = slots.iter().max().map_or(0, |max| max + 1);
        assert_eq!(count, 4);
        assert!(count <= MAX_SAMPLERS);
        let why = assign_sampler_slots(&names, &[]).unwrap_err();
        assert!(why.contains("18 sampler states"), "{why}");
    }

    /// Each texture keeps its own state when its slot's members agree; a
    /// constant fallback takes its slot's real map's state, even listed
    /// first. Control: the old rule (texture `p` given slot `p`'s first
    /// member's state) hands texture 1 the state of texture 2, another slot's.
    #[test]
    fn a_slot_binds_its_real_members_state() {
        use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
        let trilinear = SamplerState { filter: Filter::Trilinear, ..SamplerState::wrap() };
        let anisotropic = SamplerState { filter: Filter::Anisotropic, anisotropy: 2, ..SamplerState::wrap() };
        let point = SamplerState::point_clamp();
        // Textures 0, 1 share slot 0 (trilinear); 2 is slot 1 (anisotropic);
        // 3 is a fallback (point) in slot 1.
        let slots = [0, 0, 1, 1];
        let own = [(trilinear, true), (trilinear, true), (anisotropic, true), (point, false)];
        assert_eq!(slot_states(&slots, &own), vec![trilinear, trilinear, anisotropic, anisotropic]);
        let fallback_first = [(point, false), (trilinear, true)];
        assert_eq!(slot_states(&[0, 0], &fallback_first), vec![trilinear, trilinear]);
        let old: Vec<SamplerState> = (0..slots.len()).map(|p| slots.iter().position(|s| *s as usize == p).map_or(own[p].0, |at| own[at].0)).collect();
        assert_eq!(old[1], anisotropic, "the old rule mixes slots");
    }

    /// Entries per kind: the albedo's by draw, the fringe's under its own;
    /// the camo reads the lit draw's (the GL preview's hooks: neither albedo
    /// nor fringe).
    /// `render_albedo`'s state for an object's decal part: its own blend,
    /// depth tested and not written, no bias, RGB on target 0, and target 1
    /// only for a shader that writes it. Stencil mode 29 passes where bit 7
    /// is clear. The control is the lit pass of the same blend: it writes
    /// alpha and carries no stencil.
    #[test]
    fn an_object_decal_draws_under_render_albedos_state() {
        use crate::rasterizer::rasterizer_states::{CullKey, DepthBiasKey, StencilKey};
        let rgb = wgpu::ColorWrites::COLOR.bits() as u8;
        let state = albedo_decal_state(AlphaBlendMode::AlphaBlend, false, false);
        assert!(!state.depth_write);
        assert_eq!(state.bias, DepthBiasKey::default());
        assert_eq!(state.cull, CullKey::BACK);
        assert_eq!(state.write_mask, [rgb, 0, 0, 0]);
        assert_eq!(state.blend[0], pass_state(LIT, AlphaBlendMode::AlphaBlend, false).blend[0]);
        assert_eq!(albedo_decal_state(AlphaBlendMode::AlphaBlend, true, true).write_mask, [rgb, rgb, 0, 0]);
        assert_eq!(albedo_decal_state(AlphaBlendMode::AlphaBlend, true, true).cull, CullKey::NONE);
        let stencil = state.stencil.state();
        assert_eq!((stencil.front.compare, stencil.read_mask, stencil.write_mask), (wgpu::CompareFunction::NotEqual, 0x80, 0));
        let passes = |value: u32| value & stencil.read_mask != ALBEDO_DECAL_STENCIL_REFERENCE & stencil.read_mask;
        assert!(passes(0) && passes(0x3F) && !passes(0x80));
        let lit = pass_state(LIT, AlphaBlendMode::AlphaBlend, false);
        assert_ne!(lit.write_mask, state.write_mask);
        assert_eq!(lit.stencil, StencilKey::NONE);
    }

    #[test]
    fn each_entry_reads_its_own_submit_draw() {
        assert_eq!(submit_draw(ALBEDO), H4Draw::Albedo);
        assert_eq!(submit_draw(LIT), H4Draw::Lit);
        assert_eq!(submit_draw(FRINGE), H4Draw::Fringe);
        assert_eq!(submit_draw(CAMO), H4Draw::Lit);
        assert_eq!(submit_draw(HOLOGRAM_OPAQUE), H4Draw::HologramOpaque);
        assert_eq!(submit_draw(HOLOGRAM_BLEND), H4Draw::HologramBlend);
        assert_eq!(submit_draw(HOLOGRAM_POST_BLOOM), H4Draw::HologramPostBloom);
    }

    /// The hologram passes' states (`generate_holograms`): pass 0 opaque and
    /// depth-writing; pass 2 `alpha_blend_max`, its alpha the larger with
    /// both factors one (wgpu refuses `MAX` with any other) and its colour
    /// an alpha blend, depth not written; pass 3 the material's own blend
    /// (the control: an additive one masks alpha, an alpha blend does not).
    /// All cull back faces unless two-sided.
    #[test]
    fn the_hologram_states_follow_generate_holograms() {
        use crate::rasterizer::rasterizer_states::CullKey;
        let opaque = hologram_state(HOLOGRAM_OPAQUE, Some(AlphaBlendMode::Additive), false);
        assert!(opaque.depth_write && opaque.blend[0].state().is_none());
        assert_eq!(opaque.cull, CullKey::BACK);
        let max = hologram_state(HOLOGRAM_BLEND, None, false);
        let blend = max.blend[0].state().expect("alpha_blend_max blends");
        assert_eq!(blend.alpha.operation, wgpu::BlendOperation::Max);
        assert_eq!((blend.alpha.src_factor, blend.alpha.dst_factor), (wgpu::BlendFactor::One, wgpu::BlendFactor::One));
        assert_eq!((blend.color.src_factor, blend.color.dst_factor, blend.color.operation), (wgpu::BlendFactor::SrcAlpha, wgpu::BlendFactor::OneMinusSrcAlpha, wgpu::BlendOperation::Add));
        assert!(!max.depth_write);
        assert_eq!(max.write_mask[0], wgpu::ColorWrites::ALL.bits() as u8);
        assert_eq!(hologram_state(HOLOGRAM_BLEND, None, true).cull, CullKey::NONE);
        let additive = hologram_state(HOLOGRAM_POST_BLOOM, Some(AlphaBlendMode::Additive), false);
        let alpha = hologram_state(HOLOGRAM_POST_BLOOM, Some(AlphaBlendMode::AlphaBlend), false);
        assert!(!additive.depth_write && additive.blend[0].state().is_some());
        assert_eq!(additive.write_mask[0], wgpu::ColorWrites::COLOR.bits() as u8);
        assert_eq!(alpha.write_mask[0], wgpu::ColorWrites::ALL.bits() as u8);
        assert_ne!(additive.blend, alpha.blend);
    }

    /// The camo's blend is `glBlendFunc(SRC_ALPHA, ONE_MINUS_SRC_ALPHA)` on
    /// alpha too (the control: wgpu's `ALPHA_BLENDING` keeps `One` on alpha,
    /// another state), it writes no depth, and only over a lit base is it
    /// pulled toward the eye; its depth draw writes depth and no colour.
    #[test]
    fn the_camo_states_follow_draw_camo() {
        let over = camo_state(false, false);
        let blend = over.blend[0].state().expect("a blend");
        assert_eq!(blend.color, blend.alpha);
        assert_eq!(blend.alpha.src_factor, wgpu::BlendFactor::SrcAlpha);
        assert_ne!(Some(blend), Some(wgpu::BlendState::ALPHA_BLENDING));
        assert!(!over.depth_write);
        assert_eq!(over.bias, crate::rasterizer::rasterizer_states::DepthBiasKey::NONE);
        let based = camo_state(false, true);
        assert_eq!(based.bias.state().constant, CAMO_DEPTH_BIAS);
        const { assert!(CAMO_DEPTH_BIAS > 0, "toward the eye in reversed depth") };
        assert_ne!(camo_state(true, false).cull, over.cull);
        let depth = camo_depth_state(false);
        assert!(depth.depth_write && depth.write_mask == [0; 4]);
    }

    /// The camo's read of the picture behind is patched as the GL preview
    /// patches it (the curve undone), and the patch finds what it replaces.
    #[test]
    fn the_camo_read_undoes_the_tone_curve() {
        let text = format!("void main() {{\n    {TRUE_SCENE_COLOR}\n}}\n");
        let patched = text.replace(TRUE_SCENE_COLOR, TRUE_SCENE_COLOR_UNDONE);
        assert!(patched.contains("asin(") && !patched.contains(TRUE_SCENE_COLOR));
        // 1.5x − 0.5x³ at the undone value gives the stored byte back.
        let stored: f32 = 0.6;
        let undone = 2.0 * (stored.asin() / 3.0).sin();
        assert!((1.5 * undone - 0.5 * undone.powi(3) - stored).abs() < 1e-5);
    }

    /// `ComputeDepthFade`'s decode reads the free camera's depth back as the
    /// distance along the view, and matches the light cones' constants;
    /// controls: unset constants read an infinite distance (so `Depth Fade
    /// Invert` gives 0, the surface gone), and an orbit view gets none.
    #[test]
    fn the_depth_fade_constants_decode_the_levels_depth() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::render::render_view::DepthConvention;
        let view = FlyingCamera { yaw: 1.1, pitch: -0.3, ..FlyingCamera::default() }.view([64, 32]);
        let k = h4_depth_constants(&view).expect("the free camera's depth decodes");
        assert_eq!(k, crate::render::render_light_cones_halo4::depth_constants(&view));
        for distance in [0.5f32, 30.0, 900.0] {
            let p = std::array::from_fn(|i| view.position[i] + view.forward[i] * distance);
            let clip = view.clip(p);
            let d = clip[2] / clip[3];
            let decoded = 1.0 / ((k[0] + k[1]) - k[1] * d);
            assert!((decoded - distance).abs() <= distance * 1e-3, "{distance}: {decoded}");
            let unset = 1.0f32 / ((0.0 + 0.0) - 0.0 * d);
            assert_eq!((1.0 - (unset - distance) / 0.5).clamp(0.0, 1.0), 0.0, "control: the inverted fade with no constants");
        }
        let orbit = View { depth: DepthConvention::GlFixup, ..view };
        assert!(h4_depth_constants(&orbit).is_none());
    }

    /// Only `psDepthSampler` moves onto the frame's depth, in the stage that
    /// holds it read-only; control: another map keeps its own.
    #[test]
    fn only_the_depth_sampler_binds_the_depth() {
        use crate::render::render_stages::TargetRef;
        use blam_shade::interface::TextureBinding;
        let frame = crate::render::views::render_player_view_halo4::h4_level_frame(7, blam_sim::render::lighting_interface_halo4::DEFAULT_LIT_CLEAR, Vec::new());
        assert!(frame.stages.iter().any(|s| s.name == H4_DEPTH_READ_STAGE && s.depth_read_only));
        // The sky's sort reads them too, and holds the depth read-only too.
        use crate::render::views::render_player_view_halo4::REACH_SKY_TRANSPARENTS_STAGE;
        assert_eq!(H4_DEPTH_READ_STAGE, crate::render_methods::render_method_submit_reach::REACH_DEPTH_READ_STAGE, "Reach's rule names Halo 4's stage");
        for stage in frame.stages.iter().filter(|s| reads_transparent_globals(s.name)) {
            assert!(stage.depth_read_only, "{} reads the depth it holds", stage.name);
        }
        assert!(reads_transparent_globals(REACH_SKY_TRANSPARENTS_STAGE) && frame.stages.iter().any(|s| s.name == REACH_SKY_TRANSPARENTS_STAGE));
        assert!(!reads_transparent_globals("static lighting") && !reads_transparent_globals("albedo"), "control: the opaque stages read neither");
        let binding = |name: &str, binding: u32| TextureBinding { name: name.to_owned(), kind: InterfaceTextureKind::D2, binding, sampler_slot: binding };
        let interface = WgpuInterface { textures: vec![binding("psDepthSampler_texture", 1), binding("color_map_texture", 0)], ..Default::default() };
        let solid = || crate::render::views::render_player_view::constant_texture(InterfaceTextureKind::D2, [255; 4]);
        let mut textures = vec![solid(), solid()];
        bind_depth_sampler(&interface, &mut textures);
        assert_eq!(textures.iter().map(|t| t.frame_target()).collect::<Vec<_>>(), [None, Some(TargetRef::Depth)]);
    }
}
