//! Halo 4's decorators on the wgpu renderer: H4-A's rebuild
//! (`structure_bsp_build_decorators_from_scenario` M `0x1401572A0`: per
//! cluster blocks, one 16-byte instance buffer per set, the light baked in as
//! RGBk) drawn as the game draws them, then moved into the light.
//!
//! # Stage 5: the draw (`c_structure_renderer::render_decorators`, M `0x1408FA170`)
//!
//! Each set draws with explicit shader `[47, 70, 71, 72, 73, 82, 203]`
//! `[render shader]` (`rasterizer_globals.explicit shaders`, read through
//! [`h4_explicit_path`]), entry 0 (the `_default` technique's `decorator`
//! pass), z mode 0 (test and write), colour write 15 on target 0, blend 0,
//! cull mode 1 for a two-sided set (`render flags` bit 0),
//! else 2; the set's `texture` at slot 0. The pixel stage returns
//! `PackRGBk(texture × light)` into the albedo target: the light is in the
//! vertex stage (the instance's baked RGBk plus the sun term), the exposure
//! is stage 12's.
//!
//! # Stencil (read in M)
//!
//! `render_decorators` sets mode 9, but each LOD draw replaces it:
//! `c_decorator_lod_renderer::render` (M `0x1408F9E20`) calls
//! `rasterizer_stipple_set_fade_byte(fade·255, 160, inverted)` (M
//! `0x140909740`), which sets `set_stencil_mode_with_value(16 + 4·inverted,
//! 0xA0 | (fade·255 >> 4))` (M `0x140858420`). Mode 16: GREATER_EQUAL, read
//! mask 0x0F, write mask 0xF0, REPLACE; mode 20 the same with LESS_EQUAL (the
//! depth-stencil builder M `0x140909010` takes bits 7–14 as the write mask,
//! 15–22 the read mask). Bits 0–3 hold the stipple pattern
//! (`rasterizer_stipple_initialize`, run before the frame's clear, which
//! clears colour alone: flags 1), so the fade is a 16-level dissolve; bits
//! 4–7 take 0xA. The structure clears them: `draw_visible_structure` (M
//! `0x14088BAD0`) calls `set_fade_byte(255, 0, 0)` (mode 16, reference 0x0F),
//! `render_instance_mesh_part` (M `0x14088CAC0`) `set_fade_byte(fade, 0xA0 if
//! the material is single pass else 0, 0)`, objects their own value. Stage 12
//! then composites where bit 7 is set: decorators and single-pass parts.
//! Here the stipple stage ([`stipple_stage`], explicit 45's four passes)
//! writes the pattern after the clear; each decorator draw takes mode 16 or
//! 20 and its reference from the frame's view ([`lod_draw`]) — the
//! reference per draw needs the executor change in the notes (Lead); until
//! it lands every draw takes the stage's 0xAF (whole). The albedo stage
//! draws at reference 0 ([`albedo_stencil`]): where the pattern is above 0
//! its mode 16 test fails, so the structure's own reference (0x0F) is
//! needed there too (Lead).
//!
//! The instance input (`s_decorator_instance_input`, DX11) is Reach's, so the
//! vertex records are Reach's ([`reach::decorators`](crate::decorators::decorators_reach)'s `expand_block`, the
//! CPU expansion of each block: the renderer has one vertex stream), but for
//! the rotation's normalisation: H4-A packs `round(q·√scale·127/√5)`
//! (`compress_placement` M `0x140155830`), so `|q|² = scale/5` and the vertex
//! compression multiplies 5 back (the GL preview's `InstanceLayout::Halo4`).
//!
//! # Constants
//!
//! - per BSP (`render_decorators`' per-cluster sun, ids 0x17000C / 0x17000D):
//!   with the `Lbsp` floating-shadow flag (0x200) the direction is −(Lbsp
//!   +36) with `w = 1/max(dir.z, 0.001)` and the intensity the mean of
//!   `Lbsp +48..+56` over π on all three; else (0, 0, 1) and 0
//!   ([`decorator_sun`]);
//! - per set (ids 0x490003 ← dctr +100, 0x490004 ← +116, 0x4A0000 ← +132):
//!   `translucency` = (translucency A, B, C, translucency), `wave_flow` =
//!   (wavelength X, Y, wave speed, wave frequency), `contrast` = (shaded
//!   dark, shaded bright, unused1), as the loose tag holds them (the load's
//!   postprocess of A–C is not run: only the simple lights read them, which
//!   MCC never fills, 2-h4 §8.4);
//! - per block (id 0x490000): `instance_compression_offset/scale` = its
//!   bounds' min and size.
//!
//! # LOD (read: `render_decorators` M `0x1408FA170`)
//!
//! Per view `S = T / max(0.785, 1.718673·f)`: `T` the current throttle's
//! `decorator fade dist scale` (`sub_1408883E0`: the scenario's
//! `performance throttles` (+1896), else `rasterizer_globals.default
//! performance throttles` (+1836), else the built-in 1.0; element 0 for one
//! view; 0 draws no decorator), `f` =
//! `rasterizer_camera_get_fov_pixel_linear_scale` (M `0x140849A30`) =
//! `max(0.001, tan(vfov/2)·(H/h + W/w, integer divisions)·0.5)`, `H`, `W`
//! the backbuffer's size (1 and 1 for a whole-screen view). A
//! block is culled past `(1 − early cull)(radius + S·end point3)` (end 0:
//! never) from its sphere's centre ([`block_culled`]); its LOD is the first
//! `n` with `S·end n` > that distance (`end 0` = 0 on LOD 0: LOD 0 whole),
//! faded by `1 − clamp((d − S·start n)/(S·end n − S·start n))`, with LOD
//! `n + 1` also drawn (inverted) past `S·start n` ([`decorator_lod`]); each
//! LOD draws its own model (`Base`, `Lod2..4`). Unselected levels have no
//! draw pass once the frame's view is set.
//!
//! # Wind (read: `sub_1403C2830` update, `sub_1416B39D0` setup)
//!
//! The camera BSP's `structure bsps[i].wind` (+88), else globals `default
//! wind settings`; one state for the game, stepped by the frame time:
//! `t += dt`; `direction(t)` degrees, `speed(t)`; `bend`, `oscillation`,
//! `frequency` of the scaled speed; `scroll −= (sin, cos)·frequency·dt` in 20 bits;
//! `wind_data = (scroll / 2²⁰, 1/gust size, 0)`, `wind_data2 = (sin·bend,
//! cos·bend, oscillation, t)`; the gust bitmap (else `rasterizer_globals`
//! default bitmap 10) on the wind texture ([`H4WindClock`]). The preview
//! steps at 1/30 s; every function is evaluated at range 0.5, and the speed
//! feeds the other three ÷ 6.818182 ÷ 200 (read).
//!
//! Left as the preview has them [deviations named]: the simple lights
//! (`v_simple_light_count` 0, MCC's own state, 2-h4 §8.4); `instance_data` 0
//! and no decimation (render flag 2: the game draws `int(N·a)` strip indices
//! per instance, which the per-block CPU expansion cannot cut).
//!
//! # Stage 12: the single-pass composite (`apply_lightmap_shadows_to_single_pass`, M `0x1408B55C0`)
//!
//! Read: explicit 144 (`shadow_single_pass_apply`), vertex type 7 (the
//! screen), entry 0; alpha blend 0 (opaque), z mode 2 (no depth test), stencil
//! mode 25 (`byte_1424A11CD`, 1), cull mode 1, colour write 15; slot 0 the
//! shadow mask (surface 2), slot 1 the albedo (surface 13), onto the
//! accumulation (`setup_targets_static_lighting`), after static lighting.
//! Stencil mode 25: EQUAL, KEEP, read mask 0x80, write mask 0, reference
//! 0x80. Its pixel stage writes `(UnpackRGBk(albedo) · shadow · exposure.r,
//! 0)`.

/// The decorator-set view's feed of this layer (Baboon's `object_decorators`).
pub mod decorator_set_feed;
pub use decorator_set_feed::*;

use std::sync::Arc;

use blam_sim::decorators::decorator_draw_halo4::{DecoratorLods, block_culled, decorator_lod, decorator_sun, decorator_tan_half_fov, fov_pixel_linear_scale_of, lod_draw, lod_scale};
use blam_sim::scenario::wind_halo4::{H4Wind, H4WindClock, WindRule};

use blam_sim::decorators::decorator_bake_halo4::{Halo4BspDecorators, Halo4DecoratorBlock};
use blam_sim::decorators::decorator_bake_reach::{ReachDecoratorBlock, ReachDecoratorSetDefinition};
use blam_sim::tag_files::BackendTags;
use blam_tags::render_model::{DecoratorSubpartGeometry, extract_decorator_subparts};

use crate::sky_atm::atmosphere_fog_halo4::fog_layout;
use crate::sky_atm::atmosphere_fog_halo4::fog_quad;
use crate::render_methods::render_method_submit::ALBEDO_TARGET;
use crate::render::views::render_player_view_halo4::SHADOW_MASK_TARGET;
use crate::rasterizer::rasterizer_shader_definitions_halo4::H4Shaders;
use blam_sim::render_methods::render_method_types::Gen3Value;
use crate::render::lighting_interface_halo4::h4_frame_value;
use blam_shade::shader_compiler::material_shader_halo4::ExplicitStage;
use crate::rasterizer::rasterizer_shader_definitions_halo4::h4_explicit_path;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use blam_sim::render::render_view::View;
use blam_sim::render::render_view::DepthConvention;
use crate::render::views::render_player_view::BitmapSource;
use crate::render::views::render_player_view::constant_texture;
use crate::render_methods::render_method_submit::MemberValue;
use crate::render_methods::render_method_submit::patch_stage;
use crate::render_methods::render_method_submit::write_member;
use crate::decorators::decorators_reach::decorator_layout;
use crate::decorators::decorators_reach::expand_block;
use crate::decorators::decorators_reach::DECORATOR_STRIDE;
use crate::rasterizer::rasterizer_states::CompareKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_states::StencilKey;
use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::MaterialTexture;
use blam_tags::math::real_math::{Aabb, BoundingSphere};
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_instance::PickId;
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::StageView;
use crate::render::render_stages::TargetSet;
use blam_shade::hlsl::emit::{Backend, ScreenCoordinates, Stage, TranslateOptions, link, translate, translate_with_screen_coordinates};
use blam_shade::interface::{TextureKind as InterfaceTextureKind, WgpuInterface};
use blam_tags::tag_file_backends::TagSource;

/// The decorator stage's entry.
pub const DECORATOR: EntryName = EntryName("halo4_decorator");
/// The loading pass's entries ([`decorator_preload_stages`]): a set's whole
/// pass and its inverted next LOD's, at any distance from the view.
const DECORATOR_PRELOAD: EntryName = EntryName("halo4_decorator_preload");
const DECORATOR_PRELOAD_INVERTED: EntryName = EntryName("halo4_decorator_preload_inverted");
/// Stage 12's entry.
pub const SINGLE_PASS_COMPOSITE: EntryName = EntryName("halo4_single_pass_composite");

/// `render_decorators`' explicit shaders by `render shader` (2-h4 §6.3).
pub const DECORATOR_EXPLICIT: [usize; 7] = [47, 70, 71, 72, 73, 82, 203];
/// `shadow_single_pass_apply`.
pub const SINGLE_PASS_APPLY_EXPLICIT: usize = 144;

/// The structure's mode 16 reference (`set_fade_byte(255, 0, 0)`: value 0,
/// fade nibble 15), which passes over any stipple value.
pub const ALBEDO_STENCIL_REFERENCE: u32 = 0x0F;

/// A whole decorator's mode 16 reference (`0xA0 | 255 >> 4`), and mode 25's.
pub const DECORATOR_STENCIL_REFERENCE: u32 = 0xAF;
pub const COMPOSITE_STENCIL_REFERENCE: u32 = 0x80;

/// The pick kind of a decorator block (kinds are 4 bits; the H4 sky is 14).
pub const DECORATOR_PICK_KIND: u8 = 15;

/// Expanded bytes past which blocks are left out (and counted).
pub const DECORATOR_BYTES_LIMIT: u64 = 768 << 20;

/// The vertex compression that multiplies `|q|² = scale/5` back.
pub const VERTEX_SCALE: f32 = 5.0;

/// Halo 4's stencil modes the decorators use (read: `set_stencil_mode` M
/// `0x140857E90` for 9 and 25, `set_stencil_mode_with_value` M `0x140858420`
/// for 16 and 20); any other is none here.
pub fn h4_stencil_mode(mode: u8) -> StencilKey {
    use wgpu::{CompareFunction as C, StencilOperation as O};
    let state = |compare, pass_op, read_mask, write_mask| {
        let face = wgpu::StencilFaceState { compare, fail_op: O::Keep, depth_fail_op: O::Keep, pass_op };
        StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask, write_mask })
    };
    match mode {
        9 => state(C::Always, O::Replace, 0x00, 0xA0),
        16 => state(C::GreaterEqual, O::Replace, 0x0F, 0xF0),
        20 => state(C::LessEqual, O::Replace, 0x0F, 0xF0),
        25 => state(C::Equal, O::Keep, 0x80, 0x00),
        _ => StencilKey::NONE,
    }
}

/// The stencil an ordinary albedo draw takes: mode 16, as the structure's
/// `set_fade_byte(255, 0, 0)` (M `0x14088BAD0`) sets it, clearing bits 4–7
/// where it draws, at [`ALBEDO_STENCIL_REFERENCE`] (the compose sets it on
/// the albedo stage).
pub fn albedo_stencil() -> StencilKey {
    h4_stencil_mode(16)
}

/// Whether a draw under `stencil` tests its fade byte against the pattern:
/// mode 16, also where a read-only attachment turned its writes off.
pub(crate) fn h4_tests_fade(stencil: StencilKey) -> bool {
    let state = stencil.state();
    state.front.compare == wgpu::CompareFunction::GreaterEqual && state.read_mask == 0x0F
}

/// The reference `set_fade_byte(byte, bits, 0)` draws with (Halo 4 Sapien
/// 0x140C96220, H2AMP Sapien 0x140C9A8B0): the byte's high nibble under
/// `bits`' own.
pub(crate) const fn h4_fade_value(byte: u8, bits: u32) -> u32 {
    (bits & 0xF0) | (byte >> 4) as u32
}

/// The decorators' state: depth tested and written, stencil mode 16, back
/// faces culled unless two sided, target 0 alone written, opaque (the
/// shader clips at its 0.5 alpha test).
pub fn decorator_state(two_sided: bool) -> PassState {
    PassState {
        depth_write: true,
        cull: if two_sided { CullKey::NONE } else { CullKey::BACK },
        stencil: h4_stencil_mode(16),
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8, 0, 0, 0],
        ..PassState::default()
    }
}

/// Stage 12's state: opaque, no depth test, stencil mode 25.
pub fn composite_state() -> PassState {
    PassState {
        depth_write: false,
        depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
        stencil: h4_stencil_mode(25),
        cull: CullKey::NONE,
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4],
        ..PassState::default()
    }
}

/// Stage 5's decorator draw: into the albedo with the depth, a whole
/// decorator's mode 16 reference.
pub fn decorator_stage() -> StageDesc {
    StageDesc {
        name: "decorators",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![ALBEDO_TARGET], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: DrawableTags::DECORATOR, pass: PassFilter::All },
        entry: DECORATOR,
        stencil_reference: DECORATOR_STENCIL_REFERENCE,
        ..StageDesc::default()
    }
}

/// `live`, the frame's decorator draw, over one block of each set in `sets`
/// ([`H4DecoratorsBuilt::preload`]): the pass of a whole block, and of an
/// inverted one where the set has another LOD, whichever the view reaches.
pub(crate) fn decorator_preload_stages(live: &StageDesc, view: &View, sets: &[(u32, bool)]) -> Vec<StageDesc> {
    let stage = |entry: EntryName, instances: Vec<(u32, f32)>| {
        let visible = crate::render::render_visibility::VisibleSet { instances, objects: Vec::new() };
        (!visible.instances.is_empty()).then(|| StageDesc {
            entry,
            view: Some(Arc::new(StageView { view: *view, visible: Some(visible), viewport: None })),
            ..live.clone()
        })
    };
    let whole = sets.iter().map(|&(id, _)| (id, 1.0)).collect();
    let inverted = sets.iter().filter(|(_, lods)| *lods).map(|&(id, _)| (id, 1.0)).collect();
    [stage(DECORATOR_PRELOAD, whole), stage(DECORATOR_PRELOAD_INVERTED, inverted)].into_iter().flatten().collect()
}

/// Stage 12 on scene instance `quad`: onto the accumulation, the depth
/// attached read-only for the stencil test, mode 25's reference; its own
/// visible set (the pass reads no view).
pub fn composite_stage(quad: u32) -> StageDesc {
    let visible = crate::render::render_visibility::VisibleSet { instances: vec![(quad, 1.0)], objects: Vec::new() };
    StageDesc {
        name: "single-pass composite",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All },
        entry: SINGLE_PASS_COMPOSITE,
        stencil_reference: COMPOSITE_STENCIL_REFERENCE,
        depth_read_only: true,
        view: Some(Arc::new(StageView { view: View::default(), visible: Some(visible), viewport: None })),
        ..StageDesc::default()
    }
}

/// The stipple pattern `rasterizer_stipple_initialize` (M `0x140909420`)
/// writes into stencil bits 0–3 with explicit 45 `stencil_stipple`, four
/// passes (write masks 1, 2, 4, 8; `ps_block_size` 2, 2, 1, 1; `ps_odd_bits`
/// 0, 1, 0, 1; mode 1: ALWAYS, REPLACE, reference 0xFF): at pixel `(x, y)`.
#[cfg(test)]
pub fn stipple_pattern(x: u32, y: u32) -> u32 {
    ((y >> 1) & 1) | ((((x ^ y) >> 1) & 1) << 1) | ((y & 1) << 2) | (((x ^ y) & 1) << 3)
}

/// The four stipple passes' `(write mask, ps_block_size, ps_odd_bits)`.
pub const STIPPLE_PASSES: [(u32, f32, bool); 4] = [(1, 2.0, false), (2, 2.0, true), (4, 1.0, false), (8, 1.0, true)];

/// The stipple stage's entry.
pub const STIPPLE: EntryName = EntryName("halo4_stipple");

/// One stipple pass's state: no colour, no depth, stencil mode 1 with its
/// write mask.
pub fn stipple_state(write_mask: u32) -> PassState {
    use wgpu::{CompareFunction as C, StencilOperation as O};
    let face = wgpu::StencilFaceState { compare: C::Always, fail_op: O::Keep, depth_fail_op: O::Keep, pass_op: O::Replace };
    PassState {
        depth_write: false,
        depth_compare: CompareKey::new(C::Always),
        stencil: StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask: 0, write_mask }),
        cull: CullKey::NONE,
        write_mask: [0; 4],
        ..PassState::default()
    }
}

/// One of explicit 45's four passes as a material on the screen quad.
pub struct H4StipplePass {
    pass: PassRef,
    interface: Arc<WgpuInterface>,
    stages: Vec<ShaderStage>,
    block_size: f32,
    odd_bits: bool,
}

impl H4StipplePass {
    /// The four passes (one translation, four states).
    pub fn all(shaders: &mut H4Shaders, source: &TagSource) -> Result<Vec<Self>, String> {
        let reader = crate::host::loader(shaders.host(), source);
        let vertex_path = h4_explicit_path(&reader, 45, ExplicitStage::Vertex)?;
        let pixel_path = h4_explicit_path(&reader, 45, ExplicitStage::Pixel)?;
        let (stages, vertex, fragment, interface) = translated_pass(shaders, &vertex_path, &pixel_path, "_default", ("screen", "screen"), &[], &|_| 0, "halo4 stencil stipple")?;
        Ok(STIPPLE_PASSES
            .iter()
            .map(|&(mask, block_size, odd_bits)| H4StipplePass {
                pass: PassRef { vertex, fragment: Some(fragment), layout: fog_layout().id(), interface: Some(interface.clone()), state: stipple_state(mask) },
                interface: interface.clone(),
                stages: stages.clone(),
                block_size,
                odd_bits,
            })
            .collect())
    }
}

impl MaterialPasses for H4StipplePass {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == STIPPLE).then(|| self.pass.clone())
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let _ = (entry, draw);
        let Some(block) = self.interface.block.as_ref() else { return Vec::new() };
        let mut bytes = vec![0u8; block.size as usize];
        for member in &block.members {
            match member.name.as_str() {
                "ps_block_size" => write_member(&mut bytes, member, &MemberValue::Value(Gen3Value::Floats([self.block_size; 4]))),
                "ps_odd_bits" => write_member(&mut bytes, member, &MemberValue::Value(Gen3Value::Integer(i32::from(self.odd_bits)))),
                _ => {}
            }
        }
        bytes
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.stages.iter().find(|stage| stage.id() == id).cloned()
    }
}

/// The stipple stage on scene instance `quad` (four parts, one per pass),
/// before the decorators: depth attached for its stencil, reference 0xFF.
pub fn stipple_stage(quad: u32) -> StageDesc {
    let visible = crate::render::render_visibility::VisibleSet { instances: vec![(quad, 1.0)], objects: Vec::new() };
    StageDesc {
        name: "stipple",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![ALBEDO_TARGET], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All },
        entry: STIPPLE,
        stencil_reference: 0xFF,
        view: Some(Arc::new(StageView { view: View::default(), visible: Some(visible), viewport: None })),
        ..StageDesc::default()
    }
}

/// The level's winds and the clocks the decorator draws step (one a view).
#[derive(Default)]
pub struct H4DecoratorWind {
    /// Per BSP its `wind`; `default` the globals'.
    pub by_bsp: Vec<(u8, Arc<H4Wind>)>,
    pub default: Option<Arc<H4Wind>>,
    /// The gust textures, by BSP then the default's.
    pub textures: Vec<(Option<u8>, MaterialTexture)>,
    /// The camera's BSP (`Halo4Part::set_frame_cluster`).
    pub camera_bsp: std::sync::Mutex<Option<u8>>,
    /// The frame's view (`Halo4Part::set_frame_view`): each decorator draw's
    /// LOD, pass and stencil reference follow it.
    pub view: std::sync::Mutex<Option<View>>,
    /// The `tan(vfov/2)` every decorator draw's LOD measures with in place of
    /// the view's ([`decorator_tan_half_fov`]): an object preview's lens
    /// (`PERSPECTIVE_FOV_Y`), as the GL preview's decorators measured (a
    /// snapshot's tiles keep the whole picture's); `None` in a level.
    pub lens: Option<f32>,
    /// The game's scroll rule.
    pub rule: WindRule,
    /// Halo 3 / ODST / Reach `get_wind_definition`: the globals' default
    /// only where the camera is in no BSP; a BSP naming no wind updates
    /// nothing (the constants hold, zero from the start). Halo 4 as it was
    /// read: any BSP without a wind takes the default.
    pub default_outside_bsps_only: bool,
    /// `rasterizer_globals` default bitmap 10, which `setup_wind_constants`
    /// binds without a wind (or a wind without gust noise).
    pub fallback: Option<MaterialTexture>,
    /// The clocks the draws step: one per moment asked for, at most
    /// [`WIND_CLOCKS`] ([`Self::constants_at`]).
    pub clocks: std::sync::Mutex<Vec<H4WindClock>>,
}

/// The most wind clocks one level keeps: a view each (a split shows the
/// level twice, each view on its own clock).
const WIND_CLOCKS: usize = 4;

impl H4DecoratorWind {
    /// These winds with every decorator draw's LOD measured through `lens`
    /// (`tan(vfov/2)`, [`Self::lens`]).
    pub fn with_lens(mut self, lens: f32) -> Self {
        self.lens = Some(lens);
        self
    }

    /// The camera BSP's wind, else the default; and its texture key.
    fn current(&self) -> (Option<&Arc<H4Wind>>, Option<u8>) {
        let bsp = *self.camera_bsp.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        self.current_at(bsp)
    }

    /// [`Self::current`] with the camera in `bsp`.
    fn current_at(&self, bsp: Option<u8>) -> (Option<&Arc<H4Wind>>, Option<u8>) {
        match bsp.and_then(|b| self.by_bsp.iter().find(|(known, _)| *known == b)) {
            Some((b, wind)) => (Some(wind), Some(*b)),
            None if self.default_outside_bsps_only && bsp.is_some() => (None, bsp),
            None => (self.default.as_ref(), None),
        }
    }

    /// `wind_data`, `wind_data2` at `time` (zero without a wind).
    pub fn constants(&self, time: f32) -> [[f32; 4]; 2] {
        let bsp = *self.camera_bsp.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        self.constants_at(bsp, time)
    }

    /// [`Self::constants`] with the camera in `bsp`.
    pub fn constants_at(&self, bsp: Option<u8>, time: f32) -> [[f32; 4]; 2] {
        let (Some(wind), _) = self.current_at(bsp) else { return [[0.0; 4]; 2] };
        let mut clocks = self.clocks.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // The furthest clock not past `time` steps on to it. Every clock
        // steps the same 1/30 s grid from 0, so it reads what one clock
        // stepped all the way would. With one shared clock, two views on
        // their own clocks (a split) took turns resetting it: each frame
        // stepped only the last second of scroll and the gusts all but
        // stood still.
        let at = clocks.iter().enumerate().filter(|(_, clock)| clock.time <= time).max_by(|(_, a), (_, b)| a.time.total_cmp(&b.time)).map(|(i, _)| i);
        let index = match at {
            Some(index) => index,
            None => {
                if clocks.len() >= WIND_CLOCKS {
                    // The furthest ahead goes: the least likely to be asked for.
                    let furthest = clocks.iter().enumerate().max_by(|(_, a), (_, b)| a.time.total_cmp(&b.time)).map_or(0, |(i, _)| i);
                    clocks.swap_remove(furthest);
                }
                clocks.push(H4WindClock::default());
                clocks.len() - 1
            }
        };
        let clock = &mut clocks[index];
        clock.advance_by(wind, time, self.rule);
        clock.constants(wind)
    }

    /// Every gust texture a camera can bind, for the loading pass.
    pub(crate) fn images(&self) -> impl Iterator<Item = &MaterialTexture> {
        self.textures.iter().map(|(_, texture)| texture).chain(&self.fallback)
    }

    fn texture(&self) -> Option<MaterialTexture> {
        let (_, bsp) = self.current();
        self.textures.iter().find(|(b, _)| *b == bsp).map(|(_, t)| t.clone())
    }

    /// The gust texture with the camera in `bsp` (the fallback where its
    /// wind has none, or there is no wind).
    pub fn texture_at(&self, bsp: Option<u8>) -> Option<MaterialTexture> {
        let (wind, key) = self.current_at(bsp);
        wind.and_then(|_| self.textures.iter().find(|(b, _)| *b == key).map(|(_, t)| t.clone())).or_else(|| self.fallback.clone())
    }

    /// The level's winds read for Halo 3 / ODST / Reach (`get_wind_definition`
    /// H3 M `0x1809081E0`, Reach in `render_decorators` M `0x1802A0B40`):
    /// each scenario `structure bsps[i].wind`, the globals' `default wind
    /// settings`, `rasterizer_globals` default bitmap 10; `texture` makes
    /// each gust bitmap.
    pub fn read_gen3(p: &BackendTags, scenario: &str, rule: WindRule, texture: &mut dyn FnMut(&str) -> Option<MaterialTexture>) -> Self {
        let read = |p: &BackendTags, path: &str| p.read_tag("wind", path).ok().map(|t| Arc::new(H4Wind::read(&t)));
        let mut out = H4DecoratorWind { rule, default_outside_bsps_only: true, ..H4DecoratorWind::default() };
        if let Ok(tag) = p.read_tag("scenario", scenario) {
            let paths: Vec<Option<String>> = blam_sim::tag_files::tag_fields::elements(tag.root(), "structure bsps")
                .iter()
                .map(|entry| entry.read_tag_ref_path("wind").map(|p| p.trim().to_owned()).filter(|p| !p.is_empty()))
                .collect();
            for (k, path) in paths.into_iter().enumerate() {
                if let Some(wind) = path.and_then(|path| read(p, &path)) {
                    out.by_bsp.push((k as u8, wind));
                }
            }
        }
        let globals = p.read_tag("globals", "globals\\globals").ok();
        let default = globals.as_ref().and_then(|g| g.root().read_tag_ref_path("default wind settings")).map(|p| p.trim().to_owned()).filter(|p| !p.is_empty());
        out.default = default.and_then(|path| read(p, &path));
        let fallback = p
            .read_tag("rasterizer_globals", "globals\\rasterizer_globals")
            .ok()
            .and_then(|g| blam_sim::tag_files::tag_fields::elements(g.root(), "default bitmaps").get(10).and_then(|e| e.read_tag_ref_path("default bitmaps")))
            .map(|p| p.trim().to_owned())
            .filter(|p| !p.is_empty());
        out.fallback = fallback.as_deref().and_then(&mut *texture);
        let mut textures = Vec::new();
        for (bsp, wind) in &out.by_bsp {
            if let Some(t) = wind.gust_bitmap.as_deref().and_then(&mut *texture) {
                textures.push((Some(*bsp), t));
            }
        }
        if let Some(t) = out.default.as_ref().and_then(|w| w.gust_bitmap.as_deref()).and_then(&mut *texture) {
            textures.push((None, t));
        }
        out.textures = textures;
        out
    }
}

/// One explicit pass, both stages translated with the wgpu back end
/// (`integer_inputs` fed as integers), linked, and patched for the renderer
/// (the header in the block, y turned): `(stages, vertex id, fragment id,
/// interface)`. Textures share sampler slots by `group` (a sampler-state id
/// per texture name, as `core::hlsl::wgpu::group_sampler_states` gives the
/// other games): the stages are first translated to learn their textures,
/// then again with the groups, so a pass binds at most 16 samplers (Metal's
/// limit; the translator refuses more).
#[allow(clippy::too_many_arguments)]
pub fn translated_pass(
    shaders: &mut H4Shaders,
    vertex_path: &str,
    pixel_path: &str,
    technique: &str,
    passes: (&str, &str),
    integer_inputs: &[&str],
    group: &dyn Fn(&str) -> u32,
    label: &'static str,
) -> Result<(Vec<ShaderStage>, ShaderId, ShaderId, Arc<WgpuInterface>), String> {
    translated_pass_by(shaders, vertex_path, pixel_path, TechniqueRef::Named(technique), passes, integer_inputs, group, label)
}

/// A technique by name, or by place (explicit shaders' unnamed ones).
#[derive(Debug, Clone, Copy)]
pub enum TechniqueRef<'a> {
    Named(&'a str),
    Place(usize),
}

fn pass_shader<'p>(program: &'p blam_shade::hlsl::parse::Program, technique: TechniqueRef<'_>, pass: &str, stage: &str) -> Option<&'p blam_shade::hlsl::parse::PassShader> {
    match technique {
        TechniqueRef::Named(name) => program.pass_function(name, pass, stage),
        TechniqueRef::Place(index) => {
            let (_, shaders) = program.techniques.get(index)?.passes.iter().find(|(name, _)| &**name == pass)?;
            shaders.iter().find(|shader| &*shader.stage == stage)
        }
    }
}

/// [`translated_pass`] with the technique by name or place.
#[allow(clippy::too_many_arguments)]
pub fn translated_pass_by(
    shaders: &mut H4Shaders,
    vertex_path: &str,
    pixel_path: &str,
    technique: TechniqueRef<'_>,
    passes: (&str, &str),
    integer_inputs: &[&str],
    group: &dyn Fn(&str) -> u32,
    label: &'static str,
) -> Result<(Vec<ShaderStage>, ShaderId, ShaderId, Arc<WgpuInterface>), String> {
    translated_pass_with(shaders, vertex_path, pixel_path, technique, passes, integer_inputs, group, label, false, None)
}

/// [`translated_pass_by`] for a `material`'s pass, whose textures take
/// their sampler's LOD bias (`TranslateOptions::lod_bias`): every material
/// draw submits its textures through `material_submit`'s texture loop
/// (H2AMP sapien 0x140C26F20 / 0x140C210C0 → 0x140C25E20 → 0x140C269C0,
/// which packs the postprocess texture's bias mode): decals (0x14050A050,
/// "decal system") and water among them. The caller writes each
/// `<texture>_lod_bias`.
#[allow(clippy::too_many_arguments)]
pub fn translated_material_pass_by(
    shaders: &mut H4Shaders,
    vertex_path: &str,
    pixel_path: &str,
    technique: TechniqueRef<'_>,
    passes: (&str, &str),
    integer_inputs: &[&str],
    group: &dyn Fn(&str) -> u32,
    label: &'static str,
) -> Result<(Vec<ShaderStage>, ShaderId, ShaderId, Arc<WgpuInterface>), String> {
    translated_pass_with(shaders, vertex_path, pixel_path, technique, passes, integer_inputs, group, label, true, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn translated_pass_with(
    shaders: &mut H4Shaders,
    vertex_path: &str,
    pixel_path: &str,
    technique: TechniqueRef<'_>,
    passes: (&str, &str),
    integer_inputs: &[&str],
    group: &dyn Fn(&str) -> u32,
    label: &'static str,
    lod_bias: bool,
    pixel_coordinates: Option<(&str, ScreenCoordinates<'_>)>,
) -> Result<(Vec<ShaderStage>, ShaderId, ShaderId, Arc<WgpuInterface>), String> {
    // Both translations kept on disk between runs (TAG-LOAD step 3): the
    // first learns the textures (`group` names their samplers), the second
    // is the pass. Read back, neither shader is parsed.
    let stages_with = |shaders: &mut H4Shaders, states: &[(&str, u32)]| -> Result<(blam_shade::hlsl::emit::Translated, blam_shade::hlsl::emit::Translated), String> {
        let vertex_program = shaders.program(vertex_path)?;
        let pixel_program = shaders.program(pixel_path)?;
        let vs = pass_shader(&vertex_program, technique, passes.0, "vs").ok_or_else(|| format!("{vertex_path}: no vs in {technique:?}/{}", passes.0))?;
        let ps = pass_shader(&pixel_program, technique, passes.1, "ps").ok_or_else(|| format!("{pixel_path}: no ps in {technique:?}/{}", passes.1))?;
        let coordinates = match pixel_coordinates {
            Some((entry, coordinates)) if &*ps.function == entry => coordinates,
            Some((entry, _)) => return Err(format!("{pixel_path}: expected {entry} for screen coordinates, found {}", ps.function)),
            None => ScreenCoordinates::Native,
        };
        let vertex = translate(&vertex_program, &vs.function, Stage::Vertex, &TranslateOptions { arguments: &vs.arguments, integer_inputs, backend: Backend::Wgpu450, sampler_states: states, lod_bias })?;
        let pixel = translate_with_screen_coordinates(
            &pixel_program, &ps.function, Stage::Pixel,
            &TranslateOptions { arguments: &ps.arguments, integer_inputs, backend: Backend::Wgpu450, sampler_states: states, lod_bias },
            coordinates,
        )?;
        Ok((vertex, pixel))
    };
    let mut what = format!("pass|{technique:?}|{passes:?}|{integer_inputs:?}{}", if lod_bias { "|lod bias" } else { "" });
    if let Some((entry, coordinates)) = pixel_coordinates {
        use std::fmt::Write as _;
        write!(what, "|screen coordinates:{entry}:{coordinates:?}").expect("writing to a string");
    }
    let (first_vertex, first_pixel) = shaders.kept(&[vertex_path, pixel_path], &format!("{what}|[]"), |shaders| stages_with(shaders, &[]))?;
    let mut names: Vec<String> = first_vertex.textures.iter().chain(&first_pixel.textures).map(|(name, _)| name.clone()).collect();
    names.dedup();
    let owned: Vec<(String, u32)> = names.into_iter().map(|name| {
        let id = group(&name);
        (name, id)
    }).collect();
    let states: Vec<(&str, u32)> = owned.iter().map(|(name, id)| (name.as_str(), *id)).collect();
    let linked = shaders.kept(&[vertex_path, pixel_path], &format!("{what}|{states:?}|linked"), |shaders| {
        let (vertex, pixel) = stages_with(shaders, &states)?;
        link(&vertex, &pixel, &states)
    })?;
    let make = |text: &str, kind: Stage| -> Result<ShaderStage, String> {
        let patched = patch_stage(text, kind, DepthConvention::Direct)?;
        Ok(ShaderStage { label, source: StageSource::Glsl { source: Arc::from(patched), fragment: kind == Stage::Pixel }, entry: "main".to_owned() })
    };
    let vertex_stage = make(&linked.vertex, Stage::Vertex)?;
    let pixel_stage = make(&linked.pixel, Stage::Pixel)?;
    let (vertex_id, pixel_id) = (vertex_stage.id(), pixel_stage.id());
    Ok((vec![vertex_stage, pixel_stage], vertex_id, pixel_id, Arc::new(linked.interface)))
}

/// A decorator pass's sampler groups: the set's texture (trilinear, wrap),
/// the wind's gust noise (bilinear, wrap), and one for the rest, which bind
/// constant textures (any sampler reads them alike).
pub fn decorator_sampler_group(name: &str) -> u32 {
    if name.contains("diffuse_texture") {
        0
    } else if name.contains("wind") {
        1
    } else {
        2
    }
}

/// `textures` (in binding order, with `bindings`) given each the sampler of
/// the first texture in its sampler slot: textures that share a slot bind one
/// sampler.
#[allow(clippy::needless_range_loop)]
pub fn share_slot_samplers(bindings: &[&blam_shade::interface::TextureBinding], mut textures: Vec<MaterialTexture>) -> Vec<MaterialTexture> {
    for k in 0..textures.len().min(bindings.len()) {
        if let Some(first) = (0..k).find(|&j| bindings[j].sampler_slot == bindings[k].sampler_slot) {
            textures[k].sampler = textures[first].sampler;
        }
    }
    textures
}

/// `block` as Reach's expansion reads it (count and offset are all it
/// reads).
fn as_reach_block(block: &Halo4DecoratorBlock) -> ReachDecoratorBlock {
    ReachDecoratorBlock { count: block.count, byte_offset: block.byte_offset, ..ReachDecoratorBlock::default() }
}

/// One block's material: the set's pass and texture, the block's
/// compression, the set's and BSP's constants.
pub struct H4DecoratorMaterial {
    pass: PassRef,
    /// The same pass under mode 20 (the inverted next LOD).
    inverted: PassRef,
    interface: Arc<WgpuInterface>,
    stages: Arc<[ShaderStage]>,
    texture: Option<MaterialTexture>,
    /// Constants by member name.
    values: Vec<(String, [f32; 4])>,
    /// This draw's LOD level, the set's LODs, the block's sphere.
    level: usize,
    lods: DecoratorLods,
    centre: [f32; 3],
    radius: f32,
    /// The current throttle's `decorator fade dist scale`.
    throttle: f32,
    wind: Arc<H4DecoratorWind>,
    /// The view's exposure (the level's camera fx per cluster).
    exposure: Arc<crate::render::views::render_player_view_halo4::H4Exposure>,
}

impl H4DecoratorMaterial {
    /// How this draw shows from `view` ([`lod_draw`]); `None` hidden.
    pub fn draw_now(&self, view: &View) -> Option<(bool, u32)> {
        if self.throttle == 0.0 {
            return None;
        }
        let s = lod_scale(self.throttle, fov_pixel_linear_scale_of(decorator_tan_half_fov(self.wind.lens, view)));
        let [x, y, z] = self.centre;
        let p = view.position;
        let distance = ((x - p[0]).powi(2) + (y - p[1]).powi(2) + (z - p[2]).powi(2)).sqrt();
        if block_culled(&self.lods, self.radius, distance, s) {
            return None;
        }
        lod_draw(self.level, decorator_lod(&self.lods, distance, s))
    }

    fn frame_view(&self) -> Option<View> {
        *self.wind.view.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// This draw's stencil reference for the frame's view (a whole decorator
    /// without one). For the executor's per-draw reference (notes, Lead).
    pub fn stencil_reference_now(&self) -> u32 {
        self.frame_view().and_then(|view| self.draw_now(&view)).map_or(DECORATOR_STENCIL_REFERENCE, |(_, reference)| reference)
    }

    fn value(&self, name: &str, view: &View) -> Option<MemberValue> {
        match name {
            "vs_view_view_projection_matrix" => {
                let vp = view.view_projection();
                return Some(MemberValue::Matrix(std::array::from_fn(|i| vp[i / 4][i % 4])));
            }
            "vs_view_camera_position" | "ps_camera_position" => {
                let [x, y, z] = view.position;
                return Some(MemberValue::Value(Gen3Value::Floats([x, y, z, 0.0])));
            }
            "v_simple_light_count" => return Some(MemberValue::Value(Gen3Value::Integer(0))),
            _ => {}
        }
        if let Some((_, v)) = self.values.iter().find(|(known, _)| known == name) {
            return Some(MemberValue::Value(Gen3Value::Floats(*v)));
        }
        crate::render::views::render_player_view_halo4::h4_level_frame_value(&self.exposure, name).map(MemberValue::Value)
    }
}

impl MaterialPasses for H4DecoratorMaterial {
    fn stencil_reference(&self, entry: EntryName) -> Option<u32> {
        (entry == DECORATOR).then(|| self.stencil_reference_now())
    }

    /// Mode 16, or mode 20 where the frame's view draws this LOD as the
    /// inverted next. The loading pass asks for either at any distance.
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        let inverted = match entry {
            // Without a frame view the pass is still available for layout discovery.
            DECORATOR => match self.frame_view() {
                Some(view) => self.draw_now(&view)?.0,
                None => false,
            },
            DECORATOR_PRELOAD => false,
            DECORATOR_PRELOAD_INVERTED => true,
            _ => return None,
        };
        Some(if inverted { self.inverted.clone() } else { self.pass.clone() })
    }

    fn merges_instances(&self, entry: EntryName) -> bool {
        let _ = entry;
        false
    }

    /// The set's texture at `diffuse_texture`; the wind's gust bitmap;
    /// white for anything else.
    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        let _ = (entry, draw);
        let mut bindings: Vec<_> = self.interface.textures.iter().collect();
        bindings.sort_by_key(|binding| binding.binding);
        let textures = bindings
            .iter()
            .map(|binding| {
                if binding.name.contains("diffuse_texture") {
                    self.texture.clone().unwrap_or_else(|| constant_texture(binding.kind, [255; 4]))
                } else if binding.name.contains("wind") {
                    self.wind.texture().unwrap_or_else(|| constant_texture(binding.kind, [0, 0, 0, 255]))
                } else {
                    constant_texture(binding.kind, [255; 4])
                }
            })
            .collect();
        share_slot_samplers(&bindings, textures)
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let _ = entry;
        let Some(block) = self.interface.block.as_ref() else { return Vec::new() };
        let mut bytes = vec![0u8; block.size as usize];
        let drawn = self.draw_now(draw.view).is_some();
        let [wind_data, wind_data2] = self.wind.constants(draw.scene.constants.view.time);
        for member in &block.members {
            let value = match member.name.as_str() {
                // Keep the collapse for callers preparing a draw without setting the frame view.
                "vs_mesh_position_compression_scale" | "instance_compression_scale" if !drawn => Some(MemberValue::Value(Gen3Value::Floats([0.0; 4]))),
                "wind_data" => Some(MemberValue::Value(Gen3Value::Floats(wind_data))),
                "wind_data2" => Some(MemberValue::Value(Gen3Value::Floats(wind_data2))),
                name => self.value(name, draw.view),
            };
            if let Some(value) = value {
                write_member(&mut bytes, member, &value);
            }
        }
        bytes
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.stages.iter().find(|stage| stage.id() == id).cloned()
    }
}

/// Stage 12's material: explicit 144 on the screen quad.
pub struct H4SinglePassComposite {
    pass: PassRef,
    interface: Arc<WgpuInterface>,
    stages: Vec<ShaderStage>,
}

impl H4SinglePassComposite {
    pub fn new(shaders: &mut H4Shaders, source: &TagSource) -> Result<Self, String> {
        let reader = crate::host::loader(shaders.host(), source);
        let vertex_path = h4_explicit_path(&reader, SINGLE_PASS_APPLY_EXPLICIT, ExplicitStage::Vertex)?;
        let pixel_path = h4_explicit_path(&reader, SINGLE_PASS_APPLY_EXPLICIT, ExplicitStage::Pixel)?;
        let (stages, vertex, fragment, interface) = translated_pass(shaders, &vertex_path, &pixel_path, "_default", ("screen", "screen"), &[], &|_| 0, "halo4 single-pass composite")?;
        let pass = PassRef { vertex, fragment: Some(fragment), layout: fog_layout().id(), interface: Some(interface.clone()), state: composite_state() };
        Ok(Self { pass, interface, stages })
    }
}

impl MaterialPasses for H4SinglePassComposite {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == SINGLE_PASS_COMPOSITE).then(|| self.pass.clone())
    }

    /// Slot 0 the shadow mask, slot 1 the albedo, both fetched by pixel.
    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        let _ = (entry, draw);
        let mut bindings: Vec<_> = self.interface.textures.iter().collect();
        bindings.sort_by_key(|binding| binding.binding);
        let textures = bindings
            .iter()
            .map(|binding| match binding.name.as_str() {
                name if name.starts_with("shadow_sampler") => MaterialTexture::frame(SHADOW_MASK_TARGET, SamplerState::point_clamp()),
                name if name.starts_with("image_sampler") => MaterialTexture::frame(ALBEDO_TARGET, SamplerState::point_clamp()),
                _ => constant_texture(binding.kind, [255; 4]),
            })
            .collect();
        share_slot_samplers(&bindings, textures)
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let _ = (entry, draw);
        let Some(block) = self.interface.block.as_ref() else { return Vec::new() };
        let mut bytes = vec![0u8; block.size as usize];
        for member in &block.members {
            if let Some(value) = h4_frame_value(&member.name) {
                write_member(&mut bytes, member, &MemberValue::Value(value));
            }
        }
        bytes
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.stages.iter().find(|stage| stage.id() == id).cloned()
    }
}

/// The composite's quad (`s_screen_vertex`, the fog's).
pub fn composite_quad(material: MaterialId) -> MeshDesc {
    fog_quad(&[material])
}

/// A set's model, texture, pass and constants, made once.
struct SetDraw {
    inverted: PassRef,
    /// Per LOD (`Base`, `Lod2..4`): its model's subparts, where it has one.
    geometries: [Option<DecoratorSubpartGeometry>; 4],
    pass: PassRef,
    interface: Arc<WgpuInterface>,
    stages: Arc<[ShaderStage]>,
    texture: Option<MaterialTexture>,
    values: Vec<(String, [f32; 4])>,
    lods: DecoratorLods,
}

/// What [`h4_decorators_layer`] added.
#[derive(Debug, Clone, Default)]
pub struct H4DecoratorsBuilt {
    pub blocks: usize,
    /// Each block's baked sphere, by its [`DECORATOR_PICK_KIND`] index:
    /// `render_decorators` tests it against the block's own cluster's
    /// volumes (Halo 4 Sapien 0x140BED7A0).
    pub spheres: Vec<BoundingSphere>,
    pub instances: usize,
    pub bytes: u64,
    pub left_out: usize,
    pub notes: Vec<String>,
    /// One block's scene instance per set that can draw, and whether the
    /// set has an LOD past its first (drawn inverted between two): what
    /// [`decorator_preload_stages`] asks for.
    pub(crate) preload: Vec<(u32, bool)>,
}

/// The decorator set's own constants (module doc), by offset +100, +116,
/// +132, and its `early cull` (+148).
fn set_constants(p: &BackendTags, set: &blam_tags_definitions::runtime::TagReference) -> (Vec<(String, [f32; 4])>, f32) {
    let Ok(tag) = p.read_reference(set) else { return (Vec::new(), 0.0) };
    let root = tag.root();
    let r = |name: &str| root.read_real(name).unwrap_or(0.0);
    let values = vec![
        ("translucency".to_owned(), [r("translucency A"), r("translucency B"), r("translucency C"), r("translucency")]),
        ("wave_flow".to_owned(), [r("wavelength X"), r("wavelength Y"), r("wave speed"), r("wave frequency")]),
        ("contrast".to_owned(), [r("shaded dark"), r("shaded bright"), r("unused1"), 0.0]),
    ];
    (values, r("early cull"))
}

/// The set's draw: its model's subparts, its explicit shader, its texture.
fn set_draw(p: &BackendTags, source: &TagSource, shaders: &mut H4Shaders, set: Option<&blam_tags_definitions::runtime::TagReference>, definition: &ReachDecoratorSetDefinition) -> Result<SetDraw, String> {
    let model = definition.render_model.as_ref().ok_or("no render model")?;
    let tag = p.read_reference(model).map_err(|e| format!("{}: {e:?}", model.path))?;
    let base = extract_decorator_subparts(&tag).ok_or_else(|| format!("{}: no decorator geometry", model.path))?;
    drop(tag);
    // A LOD draws only if its model reference is set (M 0x1408F9E20).
    let mut geometries: [Option<DecoratorSubpartGeometry>; 4] = [Some(base), None, None, None];
    for (k, lod) in definition.lod_models.iter().enumerate() {
        geometries[k + 1] = lod.as_ref().and_then(|r| p.read_reference(r).ok()).and_then(|t| extract_decorator_subparts(&t));
    }
    let index = *DECORATOR_EXPLICIT.get(usize::from(definition.render_shader)).ok_or_else(|| format!("render shader {} is no Halo 4 option", definition.render_shader))?;
    let reader = crate::host::loader(shaders.host(), source);
    let vertex_path = h4_explicit_path(&reader, index, ExplicitStage::Vertex)?;
    let pixel_path = h4_explicit_path(&reader, index, ExplicitStage::Pixel)?;
    let (stages, vertex, fragment, interface) =
        translated_pass(shaders, &vertex_path, &pixel_path, "_default", ("decorator", "decorator"), &["POSITION1"], &decorator_sampler_group, "halo4 decorator")?;
    let pass = PassRef { vertex, fragment: Some(fragment), layout: decorator_layout().id(), interface: Some(interface.clone()), state: decorator_state(definition.render_flags & 1 != 0) };
    let mut inverted_state = pass.state.clone();
    inverted_state.stencil = h4_stencil_mode(20);
    let inverted = PassRef { state: inverted_state, ..pass.clone() };
    let sampler = SamplerState { filter: Filter::Trilinear, ..SamplerState::wrap() };
    let texture = definition.texture.as_ref().map(|t| BitmapSource { source: source.clone(), path: t.path.clone(), image: 0, kind: InterfaceTextureKind::D2 }.texture(sampler));
    let (mut values, early_cull) = set.map(|set| set_constants(p, set)).unwrap_or_default();
    values.extend([
        ("vs_mesh_position_compression_scale".to_owned(), [VERTEX_SCALE, VERTEX_SCALE, VERTEX_SCALE, 1.0]),
        ("vs_mesh_position_compression_offset".to_owned(), [0.0; 4]),
        ("vs_mesh_uv_compression_scale_offset".to_owned(), [1.0, 1.0, 0.0, 0.0]),
        ("instance_data".to_owned(), [0.0; 4]),
    ]);
    let lods = DecoratorLods::of(definition, early_cull);
    Ok(SetDraw { geometries, inverted, pass, interface, stages: Arc::from(stages), texture, values, lods })
}

/// Every BSP's decorator blocks into `scene`: a mesh and material per block
/// and LOD model, in its cluster, tagged `DECORATOR`, each draw choosing per
/// view whether it shows ([`H4DecoratorMaterial::draw_now`]). `definitions` are
/// by input set (`halo4_decorator_inputs_load`'s order, which
/// `Halo4BspDecorators::sets` indexes); `sun_of` gives a BSP's baked sun;
/// `throttle` the current `decorator fade dist scale`; `wind` the level's;
/// `exposure` the view's (every draw's `ps_view_exposure`).
#[allow(clippy::too_many_arguments)]
pub fn h4_decorators_layer(
    scene: &mut Scene,
    bsps: &[Halo4BspDecorators],
    definitions: &[(Option<blam_tags_definitions::runtime::TagReference>, Option<ReachDecoratorSetDefinition>)],
    p: &BackendTags,
    source: &TagSource,
    shaders: &mut H4Shaders,
    sun_of: &dyn Fn(u8) -> Option<([f32; 3], [f32; 3])>,
    throttle: f32,
    wind: &Arc<H4DecoratorWind>,
    exposure: &Arc<crate::render::views::render_player_view_halo4::H4Exposure>,
) -> H4DecoratorsBuilt {
    let mut out = H4DecoratorsBuilt::default();
    let mut sets: Vec<Option<Option<SetDraw>>> = (0..definitions.len()).map(|_| None).collect();
    // A throttle of 0 draws no decorator from anywhere.
    let mut represented = vec![throttle == 0.0; definitions.len()];
    let layout = decorator_layout();
    for bsp in bsps {
        let (direction, intensity) = decorator_sun(sun_of(bsp.bsp));
        for (cluster, blocks) in bsp.clusters.iter().enumerate() {
            for block in blocks {
                let Some(&input) = bsp.sets.get(usize::from(block.set)) else { continue };
                let Some((set_ref, Some(definition))) = definitions.get(input) else { continue };
                let slot = &mut sets[input];
                if slot.is_none() {
                    *slot = Some(match set_draw(p, source, shaders, set_ref.as_ref(), definition) {
                        Ok(made) => Some(made),
                        Err(why) => {
                            out.notes.push(format!("decorator set {input}: {why}"));
                            None
                        }
                    });
                }
                let Some(Some(draw)) = slot.as_ref() else { continue };
                let Some(buffer) = bsp.buffers.get(usize::from(block.set)) else { continue };
                let mut placed = false;
                for (level, geometry) in draw.geometries.iter().enumerate() {
                    let Some(geometry) = geometry else { continue };
                    let Some(vertices) = expand_block(&as_reach_block(block), buffer, geometry) else {
                        out.notes.push(format!("BSP {} cluster {cluster} LOD {level}: a block names a subpart its model lacks", bsp.bsp));
                        continue;
                    };
                    if vertices.is_empty() {
                        continue;
                    }
                    if out.bytes + vertices.len() as u64 > DECORATOR_BYTES_LIMIT {
                        out.left_out += 1;
                        continue;
                    }
                    out.bytes += vertices.len() as u64;
                    let count = vertices.len() as u32 / DECORATOR_STRIDE;
                    let mut values = draw.values.clone();
                    let [x, y, z] = block.bounds_min;
                    let [sx, sy, sz] = block.bounds_size;
                    values.push(("instance_compression_offset".to_owned(), [x, y, z, 1.0]));
                    values.push(("instance_compression_scale".to_owned(), [sx, sy, sz, 1.0]));
                    values.push(("vs_analytical_light_direction".to_owned(), direction));
                    values.push(("vs_analytical_light_intensity".to_owned(), intensity));
                    let material = MaterialId(scene.materials.len() as u32);
                    scene.materials.push(MaterialEntry {
                        passes: Arc::new(H4DecoratorMaterial {
                            pass: draw.pass.clone(),
                            inverted: draw.inverted.clone(),
                            interface: Arc::clone(&draw.interface),
                            stages: Arc::clone(&draw.stages),
                            texture: draw.texture.clone(),
                            values,
                            level,
                            lods: draw.lods,
                            centre: block.center,
                            radius: block.radius,
                            throttle,
                            wind: Arc::clone(wind),
                            exposure: Arc::clone(exposure),
                        }),
                    });
                    // The block's bounds hold every placement's model box.
                    let bounds = Aabb { min: [x, y, z], max: [x + sx, y + sy, z + sz] };
                    scene.meshes.push(MeshEntry {
                        desc: MeshDesc {
                            layout: layout.clone(),
                            vertices: Arc::from(vertices),
                            indices: Arc::from((0..count).collect::<Vec<u32>>()),
                            parts: vec![MeshPart { index_start: 0, index_count: count, material, kind: PartKind::Opaque, sort: None }],
                            streams: Vec::new(),
                            bounds,
                        },
                    });
                    scene.instances.push(Instance {
                        mesh: MeshId(scene.meshes.len() as u32 - 1),
                        transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
                        lighting: InstanceLighting::None,
                        cubemap: None,
                        fade: FadeRange::default(),
                        cluster: Some((bsp.bsp, cluster as u16)),
                        tags: DrawableTags::DECORATOR,
                        pick: PickId::new(DECORATOR_PICK_KIND, out.blocks as u32),
                    });
                    if !std::mem::replace(&mut represented[input], true) {
                        let another_lod = draw.geometries[1..].iter().any(Option::is_some);
                        out.preload.push((scene.instances.len() as u32 - 1, another_lod));
                    }
                    placed = true;
                }
                if !placed {
                    continue;
                }
                out.spheres.push(BoundingSphere { center: block.center, radius: block.radius });
                out.blocks += 1;
                out.instances += usize::from(block.count);
            }
        }
    }
    if out.left_out > 0 {
        out.notes.push(format!("{} decorator blocks past {} MiB left out", out.left_out, DECORATOR_BYTES_LIMIT >> 20));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stencil `state` applied as D3D/wgpu apply it to `stored` at
    /// reference `reference`: `Some(new value)` when the test passes.
    fn apply(state: &wgpu::StencilState, reference: u32, stored: u32) -> Option<u32> {
        let (r, v) = (reference & state.read_mask, stored & state.read_mask);
        let pass = match state.front.compare {
            wgpu::CompareFunction::Always => true,
            wgpu::CompareFunction::Equal => r == v,
            wgpu::CompareFunction::GreaterEqual => r >= v,
            wgpu::CompareFunction::LessEqual => r <= v,
            _ => unreachable!(),
        };
        pass.then_some(match state.front.pass_op {
            wgpu::StencilOperation::Replace => (stored & !state.write_mask) | (reference & state.write_mask),
            _ => stored,
        })
    }

    /// A whole decorator (mode 16 at 0xAF) stamps bits 4–7 with 0xA, mode 25
    /// then passes there; the structure (mode 16 at 0x0F, the albedo stage's
    /// 0 here) clears them over a decorator (the control: it is not
    /// composited), and a faded decorator under a stipple pattern above its
    /// nibble fails (the dissolve).
    #[test]
    fn decorators_stamp_what_stage_twelve_finds() {
        let decorator = h4_stencil_mode(16).state();
        assert_eq!((decorator.read_mask, decorator.write_mask), (0x0F, 0xF0));
        let stamped = apply(&decorator, DECORATOR_STENCIL_REFERENCE, 0).expect("bits 0–3 0: a whole decorator draws");
        assert_eq!(stamped, 0xA0);
        let test = h4_stencil_mode(25).state();
        assert_eq!((test.write_mask, test.front.compare), (0, wgpu::CompareFunction::Equal));
        assert!(apply(&test, COMPOSITE_STENCIL_REFERENCE, stamped).is_some(), "a decorator pixel is composited");
        assert!(apply(&test, COMPOSITE_STENCIL_REFERENCE, 0).is_none(), "an unstamped pixel keeps its static lighting");
        for reference in [0x0F, 0] {
            let over = apply(&albedo_stencil().state(), reference, stamped).expect("the structure draws over it");
            assert!(apply(&test, COMPOSITE_STENCIL_REFERENCE, over).is_none(), "structure over a decorator is not composited");
        }
        // Over the stipple pattern the structure needs its own 0x0F (the
        // control: reference 0 fails where the pattern is above 0).
        assert!(apply(&albedo_stencil().state(), ALBEDO_STENCIL_REFERENCE, 9).is_some());
        assert!(apply(&albedo_stencil().state(), 0, 9).is_none());
        assert_eq!((0..8).flat_map(|y| (0..8).map(move |x| stipple_pattern(x, y))).collect::<std::collections::BTreeSet<_>>().len(), 16, "the pattern holds all 16 levels");
        assert_eq!((stipple_pattern(0, 0), stipple_pattern(1, 0), stipple_pattern(0, 1), stipple_pattern(0, 2)), (0, 8, 4 | 8, 1 | 2));
        // A decorator faded to 0x7F (nibble 7) on stipple value 9 fails;
        // the inverted next LOD (mode 20) passes there.
        assert!(apply(&decorator, 0xA7, 9).is_none());
        assert!(apply(&h4_stencil_mode(20).state(), 0xA7, 9).is_some());
        assert_eq!(decorator_state(false).stencil, h4_stencil_mode(16));
        assert_eq!(decorator_state(true).cull, CullKey::NONE);
        assert_eq!(decorator_state(false).write_mask[1], 0, "only the albedo is written");
        assert_eq!(composite_state().depth_compare.function(), wgpu::CompareFunction::Always, "z mode 2: no depth test");
        assert_eq!(h4_stencil_mode(10), StencilKey::NONE);
    }

    #[test]
    fn decorator_plan_submits_only_the_current_and_transition_lods() {
        use crate::render::render::{pipeline_key, plan_frame};
        use crate::render::render_stages::{FrameDesc, TargetFormats};
        use crate::render::render_visibility::VisibleSet;
        use crate::render::views::render_player_view_halo4::{H4Exposure, frame_targets};

        let wind = Arc::new(H4DecoratorWind::default().with_lens(0.5));
        let interface = Arc::new(WgpuInterface::default());
        let exposure = Arc::new(H4Exposure::default());
        let lods = DecoratorLods { starts: [10.0, 30.0, 60.0, 90.0], ends: [20.0, 50.0, 80.0, 100.0], early_cull: 0.0 };
        let layout = decorator_layout();
        let pass = PassRef { vertex: ShaderId(1), fragment: Some(ShaderId(2)), layout: layout.id(), interface: None, state: decorator_state(false) };
        let inverted = PassRef { state: PassState { stencil: h4_stencil_mode(20), ..pass.state.clone() }, ..pass.clone() };
        let mut scene = Scene::default();
        for index in 0..4u32 {
            scene.materials.push(MaterialEntry {
                passes: Arc::new(H4DecoratorMaterial {
                    pass: pass.clone(),
                    inverted: inverted.clone(),
                    interface: Arc::clone(&interface),
                    stages: Arc::from([]),
                    texture: None,
                    values: Vec::new(),
                    level: index as usize,
                    lods,
                    centre: [0.0; 3],
                    radius: 1.0,
                    throttle: 1.718_672_9 * 0.5,
                    wind: Arc::clone(&wind),
                    exposure: Arc::clone(&exposure),
                }),
            });
            scene.meshes.push(MeshEntry {
                desc: MeshDesc {
                    layout: layout.clone(),
                    vertices: Arc::from([0; DECORATOR_STRIDE as usize * 3]),
                    indices: Arc::from([0, 1, 2]),
                    parts: vec![MeshPart { index_start: 0, index_count: 3, material: MaterialId(index), kind: PartKind::Opaque, sort: None }],
                    streams: Vec::new(),
                    bounds: Aabb { min: [-1.0; 3], max: [1.0; 3] },
                },
            });
            scene.instances.push(Instance {
                mesh: MeshId(index),
                transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
                lighting: InstanceLighting::None,
                cubemap: None,
                fade: FadeRange::default(),
                cluster: Some((0, 0)),
                tags: DrawableTags::DECORATOR,
                pick: PickId::new(DECORATOR_PICK_KIND, 0),
            });
        }
        let frame = FrameDesc { stages: vec![decorator_stage()], targets: frame_targets(), ..FrameDesc::default() };
        let formats = TargetFormats::scene(&frame);
        let visible = VisibleSet { instances: (0..4).map(|index| (index, 1.0)).collect(), objects: Vec::new() };
        let submitted = |distance: Option<f32>| {
            let view = View { position: [distance.unwrap_or_default(), 0.0, 0.0], ..View::default() };
            *wind.view.lock().unwrap() = distance.map(|_| view);
            let plan = plan_frame(&frame, &scene, &visible, &view, &formats);
            assert_eq!(plan.layout_mismatches, 0);
            let mut draws: Vec<_> = plan.stages[0].batches.iter().map(|batch| {
                let material = &scene.materials[batch.material.0 as usize].passes;
                (batch.instance, batch.key.state.stencil == h4_stencil_mode(20), material.stencil_reference(DECORATOR).unwrap())
            }).collect();
            assert_eq!(plan.record_count() as usize, draws.len());
            draws.sort_by_key(|draw| draw.0);
            draws
        };
        assert_eq!(submitted(None).len(), 4, "passes are discoverable before the first view");
        assert_eq!(submitted(Some(5.0)), [(0, false, 0xAF)]);
        assert_eq!(submitted(Some(15.0)), [(0, false, 0xA7), (1, true, 0xA7)]);
        assert_eq!(submitted(Some(20.0)), [(1, false, 0xAF)], "the first LOD's end is exclusive");
        assert!(submitted(Some(100.0)).is_empty(), "the last LOD has ended");
        assert!(submitted(Some(200.0)).is_empty(), "the block is culled");
        assert_eq!(submitted(Some(5.0)), [(0, false, 0xAF)], "moving back restores the pass");

        // The loading pass asks for a set's whole and inverted pipelines
        // from a view that draws none of its levels.
        let view = View { position: [200.0, 0.0, 0.0], ..View::default() };
        *wind.view.lock().unwrap() = Some(view);
        let asked = |sets: &[(u32, bool)]| -> Vec<_> {
            let preload = FrameDesc { stages: decorator_preload_stages(&frame.stages[0], &view, sets), ..frame.clone() };
            let plan = plan_frame(&preload, &scene, &VisibleSet::default(), &view, &formats);
            plan.stages.iter().flat_map(|stage| &stage.batches).map(|batch| (batch.instance, batch.key.clone())).collect()
        };
        let key = |pass: &PassRef| pipeline_key(pass, frame.stages[0].targets.id(&formats), None);
        assert_ne!(key(&pass), key(&inverted));
        assert_eq!(asked(&[(2, true)]), [(2, key(&pass)), (2, key(&inverted))]);
        assert_eq!(asked(&[(2, false)]), [(2, key(&pass))], "a set of one LOD never draws inverted");
        assert!(asked(&[]).is_empty());
    }

    /// The explicit table is the game's seven, in `render shader` order.
    #[test]
    fn explicit_shaders_by_render_shader() {
        assert_eq!(DECORATOR_EXPLICIT[0], 47);
        assert_eq!(DECORATOR_EXPLICIT[6], 203);
        assert_eq!(DECORATOR_EXPLICIT.get(7), None);
    }

}
