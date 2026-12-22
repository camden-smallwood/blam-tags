//! Reach's level frame as data: the stage table of 4-reach-digest.md
//! section 2 (1-reach-level.md section 1.2, read in the Xbox 360 build and
//! MCC; Ares's `c_player_view::render`, `render/views/render_player_view.cpp`,
//! is the Halo 3 map it descends from), with its targets (section 6) and the
//! entries its stages ask materials for.
//!
//! | # | Stage | Here |
//! |---|---|---|
//! | 1 | clear depth, albedo, normal | surfaces 16 and 17 clear before either lighting path |
//! | 2 | z prepass (`shadow_generate`, opaque) | [`Z_PREPASS`], depth only: the structure's shader, terrain and mux parts (objects not yet) |
//! | 4 | single-pass lighting: decorators, imposters, objects, sky 0, far instances | into the shared albedo and normal surfaces, laying depth |
//! | 5 | albedo: structure, objects, sky 1, decals | [`ALBEDO`] into albedo and normal |
//! | 7 | shadow mask | clear to neutral R/A; per-caster and SSAO stages at [`ReachSlot::ShadowMask`] |
//! | 8 | mask onto single-pass output | explicit 144 reads mask and albedo, overwrites accumulation |
//! | 9 | static lighting: objects, structure, sky 2, decals | [`STATIC_LIGHTING`], depth tested, not written |
//! | 10 | dynamic lights | [`ReachSlot::Lights`] |
//! | 11 | water | [`ReachSlot::Water`] |
//! | 12 | fog table, screen fog, planar fog | [`ReachSlot::Fog`] (explicit 128, 142) |
//! | 13 | sky 3 (its own sort, first), then transparents, effects, patchy fog | [`REACH_SKY_TRANSPARENTS_STAGE`] (the sky's blended parts, far to near), then `transparents` ([`TRANSPARENT`], [`SORTED_TRANSPARENTS_SELECT`]), far to near |
//! | 14 | rain | [`ReachSlot::Particles`] |
//! | 16 | lens flares | [`ReachSlot::Flares`] |
//! | 17 | bloom, exposure, composite | [`reach_bloom_chain`] into the bloom levels, then Reach's composite ([`crate::render::views::object_view_reach::reach_bloomed_composite_stage`]) |
//!
//! Stage 4 before 5 is the game's order. The single-pass stage draws what a
//! material answers [`SINGLE_PASS`] for: parts flagged `cannot render two
//! pass` and, in MCC, instances beyond 12 wu plus their radius with no decal
//! on them (digest section 1a); the distance rule is the scene builder's
//! (which entry it hands an instance), not this table's.
//!
//! Sapien promotes both views of surface 16 to sRGB
//! (`0x1423D2BF0`, `0x140B82960` → `0x140B82490` → `0x140BBE570`).
//! Normal is `RGB10A2`, shadow mask `RGBA8`, and surface 15 defaults
//! to `R11G11B10_FLOAT`, with `RGBA16F` on devices without packed HDR.

#[cfg(test)]
use std::sync::Arc;

#[cfg(test)]
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
#[cfg(test)]
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::rasterizer::rasterizer_render_targets::DEPTH_CLEAR;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_states::StencilKey;
use crate::rasterizer::rasterizer_stipple_reach::{SINGLE_PASS_BITS, WHOLE_LEVEL};
use crate::render::render_instance::DrawableTags;
use crate::render::render_lightmap_shadows_reach::{single_pass_mask_apply_shader, single_pass_mask_apply_stage};
use crate::render_methods::render_method_submit::EntryName;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::ClearValues;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::FrameDesc;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::TargetDesc;
use crate::render::render_stages::TargetSet;
pub(crate) use crate::render::views::render_player_view::SCENE_DRAWABLES as LEVEL_TAGS;
use crate::render::screen_postprocess_reach::{BLOOM_RESULT, ReachBloomChain};

/// Stage 2: opaque parts' `shadow_generate`, depth only: the structure's
/// shader, terrain and mux parts (`render_structure_reach::z_prepass_draws`,
/// `ReachMaterial::add_z_prepass`), before the decorators test against it.
pub const Z_PREPASS: EntryName = EntryName("reach_z_prepass");
/// Stage 4: a material's single-pass entry, where it draws single-pass.
pub const SINGLE_PASS: EntryName = EntryName("reach_single_pass");
/// Stage 4: an instance part's single-pass twin, drawn when its visible
/// instance is beyond the single-pass distance (MCC Reach's visible entry
/// bit 4: `blam_sim::structures::structure_instance_group_visibility_reach::instance_draws_single_pass`).
/// Its stage selects nothing until the view's far set is handed it
/// (`games::reach::instance_order`).
pub const SINGLE_PASS_FAR: EntryName = EntryName("reach_single_pass_far");
/// Stage 5: `albedo`.
pub const ALBEDO: EntryName = EntryName("albedo");
/// Stage 9: the part's static entry (`lighting_interface_reach::static_entry`).
pub const STATIC_LIGHTING: EntryName = EntryName("reach_static_lighting");
/// Stage 13: blended parts' static entry, as pass 2 (digest section 1a:
/// "Transparent structure parts draw `static_*` as pass 2").
pub const TRANSPARENT: EntryName = EntryName("reach_transparent");

/// Surface 16: forward colour and the two-pass albedo, with sRGB RTV and SRV.
pub const ALBEDO_TARGET: TargetRef = TargetRef::Frame(0);
/// Surface 17: encoded normal and its two-bit material alpha.
pub const NORMAL_TARGET: TargetRef = TargetRef::Frame(1);
/// The screen shadow mask (2).
pub const SHADOW_MASK_TARGET: TargetRef = TargetRef::Frame(2);
/// The alternate accumulation water and refraction read (frame target 3).
/// Its direct copies take the selected surface-15 format.
pub const SCENE_COPY_TARGET: TargetRef = TargetRef::Frame(3);
/// The fog table (4).
pub const FOG_TABLE_TARGET: TargetRef = TargetRef::Frame(4);

/// The fog table's side (explicit 128's `albedo` entry, 1-reach-level.md
/// section 5.3).
pub const FOG_TABLE_SIDE: u32 = 256;

/// `_surface_aux_small` and its second (5, 6): the bloom curve's level and
/// the level the composite adds.
pub const BLOOM_SMALL: TargetRef = TargetRef::Frame(5);
pub const BLOOM_SMALL2: TargetRef = TargetRef::Frame(6);
/// `_surface_aux_tiny` and its second (7, 8).
pub const BLOOM_TINY: TargetRef = TargetRef::Frame(7);
pub const BLOOM_TINY2: TargetRef = TargetRef::Frame(8);
/// `_surface_aux_mini` and its second (9, 10).
pub const BLOOM_MINI: TargetRef = TargetRef::Frame(9);
pub const BLOOM_MINI2: TargetRef = TargetRef::Frame(10);

/// `_surface_distortion` (11): W3's distortion target, where distortion
/// particles accumulate before `apply_distortions` bends the picture.
pub const DISTORTION_TARGET: TargetRef = TargetRef::Frame(11);

/// The depth copy the water samples (12): `render_water` copies the depth
/// surface before the parts, which write the depth (z mode 0).
pub const WATER_DEPTH_TARGET: TargetRef = TargetRef::Frame(12);

/// The exposure surface (13): `downsample_generate`'s 1 × 1 `R16G16B16A16F`
/// that `exposure_downsample` writes and the auto exposure reads back
/// (named as Halo 3's, so `halo3::exposure`'s readback finds it).
pub const EXPOSURE_TARGET: TargetRef = TargetRef::Frame(13);

/// The bloom levels' fixed sizes: `sub_140848A60` fixes `aux_small`,
/// `aux_tiny` and `aux_mini` at 288×180, 72×45 and 18×11 when the frame is
/// high resolution (`sub_1407C4D90 || sub_1407C4E10`: more than 720 lines,
/// or a portrait frame wider than 1152), as the GL preview's
/// `reach::bloom::surface_sizes`. Here they are always fixed: a frame
/// target's size is the scene's or fixed, never a fraction of the scene's
/// (B-2's `TargetDesc`), so a frame of 720 lines or fewer takes the high
/// resolution sizes too \[deviation\].
pub const BLOOM_SMALL_SIZE: [u32; 2] = [288, 180];
pub const BLOOM_TINY_SIZE: [u32; 2] = [72, 45];
pub const BLOOM_MINI_SIZE: [u32; 2] = [18, 11];

/// The frame's own targets, in [`TargetRef::Frame`] order. The bloom
/// levels are `RGBA16F` (MCC's format 10, 1-reach-level.md section 1.1).
pub fn frame_targets() -> Vec<TargetDesc> {
    let bloom = |name, size| TargetDesc { name, format: wgpu::TextureFormat::Rgba16Float, size: Some(size) };
    vec![
        TargetDesc { name: "albedo", format: wgpu::TextureFormat::Rgba8UnormSrgb, size: None },
        TargetDesc { name: "normal", format: wgpu::TextureFormat::Rgb10a2Unorm, size: None },
        TargetDesc { name: "shadow_mask", format: wgpu::TextureFormat::Rgba8Unorm, size: None },
        TargetDesc { name: "scene_copy", format: wgpu::TextureFormat::Rgba16Float, size: None },
        TargetDesc { name: "fog_table", format: wgpu::TextureFormat::Rgba16Float, size: Some([FOG_TABLE_SIDE; 2]) },
        bloom("aux_small", BLOOM_SMALL_SIZE),
        bloom("aux_small2", BLOOM_SMALL_SIZE),
        bloom("aux_tiny", BLOOM_TINY_SIZE),
        bloom("aux_tiny2", BLOOM_TINY_SIZE),
        bloom("aux_mini", BLOOM_MINI_SIZE),
        bloom("aux_mini2", BLOOM_MINI_SIZE),
        crate::render::render_distortions::distortion_target(),
        TargetDesc { name: "water_depth", format: wgpu::TextureFormat::Depth32Float, size: None },
        TargetDesc { name: crate::render::views::render_player_view::EXPOSURE_TARGET_NAME, format: wgpu::TextureFormat::Rgba16Float, size: Some([1, 1]) },
    ]
}

/// Where a layer's own stages go in the table, after the stage of the same
/// number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReachSlot {
    /// Start of single-pass lighting (4): decorators, then imposters.
    SinglePass,
    /// After albedo (5): decals into albedo and normal.
    Albedo,
    /// Stage 7: per casting root object into the mask, SSAO.
    ShadowMask,
    /// After static lighting (9): lit decals.
    StaticLighting,
    /// Stage 10.
    Lights,
    /// Stage 11.
    Water,
    /// Stage 12.
    Fog,
    /// Stage 13, after the sky's transparents ([`REACH_SKY_TRANSPARENTS_STAGE`])
    /// and before the sorted transparents: the misc transparents
    /// (`render_misc_transparents`).
    Transparents,
    /// Stage 14.
    Particles,
    /// Stage 16.
    Flares,
}

/// The stencil modes Reach's frame draws with, as MCC's
/// `g_stencil_mode_settings` (M `0x142030680`, 3-reach-carryover appendix A)
/// holds them, both faces alike; the stage supplies the reference unless
/// the material overrides it (structure draws among objects).
/// Mode 0 and any mode not listed: no stencil.
///
/// - 9 (decorators, instance imposters): always, pass replace, write 0xA0.
/// - 10 (`c_decal_system` render, `sub_14019A950`): not equal, read 0x20:
///   decals stay off what set bit 5 (objects).
/// - 16 (structure and objects, `sub_14089C690` from
///   `c_object_renderer::setup_per_object_render_state` M `0x140885320`):
///   greater on the fade bits (read 0x07), pass replace, write 0xF8.
/// - 20 (the inverted stipple, `rasterizer_stipple_set_fade_byte` X
///   `0x827634C8` with `inverted`: instance imposters, a decorator LOD's
///   next level): less-or-equal on the fade bits (read 0x07), pass
///   replace, write 0xF8 (X `g_stencil_mode_settings` `0x851B6220` row 20).
/// - 31 (object albedo decals, `sub_140881EA0`): not equal, read 0x80.
pub fn reach_stencil_mode(mode: u8) -> StencilKey {
    let face = |compare, pass_op| wgpu::StencilFaceState { compare, fail_op: wgpu::StencilOperation::Keep, depth_fail_op: wgpu::StencilOperation::Keep, pass_op };
    let state = |compare, pass_op, read_mask, write_mask| {
        let f = face(compare, pass_op);
        StencilKey::new(&wgpu::StencilState { front: f, back: f, read_mask, write_mask })
    };
    use wgpu::{CompareFunction as C, StencilOperation as O};
    match mode {
        9 => state(C::Always, O::Replace, 0x00, 0xA0),
        10 => state(C::NotEqual, O::Keep, 0x20, 0x00),
        16 => state(C::Greater, O::Replace, 0x07, 0xF8),
        20 => state(C::LessEqual, O::Replace, 0x07, 0xF8),
        31 => state(C::NotEqual, O::Keep, 0x80, 0x00),
        _ => StencilKey::NONE,
    }
}

/// The value an object's albedo draws stencil mode 16 with: the object bit
/// 0x20 (`setup_per_object_render_state` passes 32; 0xA0 only in pass 6)
/// and the fade bits of a whole object, `(255·3 + 253) / 254 & 7` = 4
/// (`sub_14089C690`).
pub const OBJECT_STENCIL_REFERENCE: u32 = 0x20 | WHOLE_LEVEL;

/// The reference object albedo decals test mode 31 against.
pub const OBJECT_DECAL_STENCIL_REFERENCE: u32 = 0x80;

/// What the sorted transparents (stage 13) draw: the level's transparent
/// parts, the effects (particle emitters, beams, contrails, light volumes)
/// and patchy fog's apply. `render_transparents` (X `0x8272E838`) queues
/// them all on one `c_transparency_renderer` before `sort` and `render`:
/// `c_transparency_renderer::add_element`'s callers in
/// `haloreach_tag_debug.xex` include `c_particle_emitter::submit`,
/// `c_beam::submit`, `c_contrail::submit`, `c_light_volume::submit` and
/// `c_player_view::queue_patchy_fog` (the render camera's position +
/// forward × the atmosphere globals' `Transparent sort distance`, layer
/// `Transparent sort layer`, invalid taken as normal). Stage 14 is the
/// cheap particles and rain alone. Their materials answer [`TRANSPARENT`]
/// through `effects::sorted`.
///
/// The level objects' started effects' shields (`level_shield`) join them,
/// as `add_effect_object_to_transparency_list` adds them to the game's list.
pub const TRANSPARENTS_SELECT: DrawableTags = LEVEL_TAGS.union(DrawableTags::PARTICLES).union(DrawableTags::PATCHY_FOG).union(DrawableTags::SHIELD);

/// Reach's sorted transparents: [`TRANSPARENTS_SELECT`] without the sky,
/// whose blended parts draw before them in their own sort
/// ([`REACH_SKY_TRANSPARENTS_STAGE`]).
pub const SORTED_TRANSPARENTS_SELECT: DrawableTags = DrawableTags(TRANSPARENTS_SELECT.0 & !DrawableTags::SKY.0);

/// The stage drawing the sky's blended parts (sky pass 3), in their own
/// sort, before every other transparent. `c_player_view::render_transparents`
/// (X `0x8272E838`; MCC reach_tag_test `0x1408376E0`) calls
/// `c_object_renderer::submit_and_render_sky(3, …)` (X `0x82741858`, MCC
/// `0x1408856C0`) before `render_misc_transparents`, `render_effects`,
/// `c_transparency_renderer::sort` and `render`; for pass 3 that runs
/// `c_object_renderer::render_transparents` (X `0x82741508`), which queues
/// the sky's blended parts and sorts and renders them at once. In the shared
/// sort the sky sat at its origin, which from much of a level lies behind
/// the camera (a negative view depth: the nearest key), so its clouds drew
/// last, over the effects in front of them: m10's falls spray cut off at
/// the skyline (`m10_sky_tests`).
pub const REACH_SKY_TRANSPARENTS_STAGE: &str = "sky transparents";

pub(crate) fn draw(name: &'static str, targets: TargetSet, pass: PassFilter, entry: EntryName) -> StageDesc {
    // MCC 0x18025379C, 0x180253704, 0x180253818: forward draws stamp
    // 0xA0. Albedo and static lighting mark objects with 0x20 and clear
    // it on structure (StructureMaterial::stencil_reference).
    let stencil_reference = match entry {
        SINGLE_PASS | SINGLE_PASS_FAR => SINGLE_PASS_BITS | WHOLE_LEVEL,
        ALBEDO | STATIC_LIGHTING => OBJECT_STENCIL_REFERENCE,
        _ => 0,
    };
    StageDesc { name, kind: StageKind::Draw, targets, select: Select { tags: LEVEL_TAGS, pass }, entry, stencil_reference, ..StageDesc::default() }
}

/// Reach's level frame (see the module doc), compositing with `composite`
/// (a [`crate::render::views::object_view_reach::reach_composite_stage`] id) over black, with
/// `layers` (each at its slot, in the order given) in place.
#[cfg(test)]
pub fn reach_level_frame(composite: ShaderId, layers: Vec<(ReachSlot, StageDesc)>) -> FrameDesc {
    level_frame(composite, layers, None)
}

/// `reach_level_frame` with `bloom`'s chain after the flares (stage 17,
/// `postprocess_player_view`), the composite reading its last level as a
/// third input ([`crate::render::views::object_view_reach::reach_bloomed_composite_stage`]);
/// the chain's shaders registered with the frame.
pub fn reach_level_frame_with_bloom(composite: ShaderId, layers: Vec<(ReachSlot, StageDesc)>, bloom: &ReachBloomChain) -> FrameDesc {
    let mut frame = level_frame(composite, layers, Some(bloom));
    frame.shaders.extend(bloom.shaders.iter().cloned());
    frame
}

fn level_frame(composite: ShaderId, mut layers: Vec<(ReachSlot, StageDesc)>, bloom: Option<&ReachBloomChain>) -> FrameDesc {
    let depth = Some(TargetRef::Depth);
    let set = |color: Vec<TargetRef>, inputs: Vec<TargetRef>| TargetSet { color, depth, inputs };
    let gbuffer = || set(vec![ALBEDO_TARGET, NORMAL_TARGET], Vec::new());
    let clear_color = |name, target, color| StageDesc {
        name,
        kind: StageKind::Clear,
        targets: TargetSet { color: vec![target], ..TargetSet::default() },
        clear: Some(ClearValues { color: Some(color), depth: None, stencil: None }),
        ..StageDesc::default()
    };
    let mut take = |slot: ReachSlot| -> Vec<StageDesc> {
        let (here, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut layers).into_iter().partition(|(at, _)| *at == slot);
        layers = rest;
        here.into_iter().map(|(_, stage)| stage).collect()
    };
    const HALF_BYTE: f64 = 128.0 / 255.0;
    // Initial targets in Sapien 0x140B40B60: the albedo to its global
    // 0x145574310, which starts at ARGB 0 and nothing writes; the normal to
    // the literal ARGB FF8080FF, whose alpha is a material input.
    let mut stages = vec![
        clear_color("clear albedo first", ALBEDO_TARGET, [0.0; 4]),
        clear_color("clear normal first", NORMAL_TARGET, [HALF_BYTE, HALF_BYTE, 1.0, 1.0]),
        StageDesc {
            clear: Some(ClearValues { color: None, depth: Some(DEPTH_CLEAR), stencil: Some(0) }),
            order: DrawOrder::FrontToBack,
            ..draw("z prepass", set(Vec::new(), Vec::new()), PassFilter::Opaque, Z_PREPASS)
        },
    ];
    stages.extend(take(ReachSlot::SinglePass));
    // MCC 0x1408371C0: decorators and imposters, forward objects, sky
    // mode 0, then structure. Mandatory and distance-selected structure
    // passes select disjoint parts within that last phase.
    stages.extend([
        StageDesc {
            select: Select { tags: DrawableTags::OBJECT, pass: PassFilter::Opaque },
            ..draw("single pass objects", gbuffer(), PassFilter::Opaque, SINGLE_PASS)
        },
        StageDesc {
            select: Select { tags: DrawableTags::SKY, pass: PassFilter::Opaque },
            ..draw("single pass sky", gbuffer(), PassFilter::Opaque, SINGLE_PASS)
        },
        StageDesc {
            select: Select { tags: DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE), pass: PassFilter::Opaque },
            ..draw("single pass", gbuffer(), PassFilter::Opaque, SINGLE_PASS)
        },
        // The far instances' parts (the single-pass iterator draws them
        // with the structure, reach_tag_test 0x140809DC0); nothing selected
        // until a view hands it its set.
        StageDesc {
            select: Select { tags: DrawableTags(0), pass: PassFilter::Opaque },
            ..draw("single pass far", gbuffer(), PassFilter::Opaque, SINGLE_PASS_FAR)
        },
    ]);
    // Albedo and decals use the same surfaces without clearing the
    // surviving forward pixels (Sapien 0x140B72E20).
    stages.push(draw("albedo", gbuffer(), PassFilter::Opaque, ALBEDO));
    stages.extend(take(ReachSlot::Albedo));
    // The default MCC rain path sets up this mask even on a dry map with
    // no casters or SSAO (Sapien 0x140B73B90 → 0x140B411A0). R/A are
    // neutral, so 144 still transfers surface 16 to surface 15.
    stages.push(clear_color("shadow mask", SHADOW_MASK_TARGET, [1.0, HALF_BYTE, HALF_BYTE, 1.0]));
    stages.extend(take(ReachSlot::ShadowMask));
    let resolve = single_pass_mask_apply_shader();
    stages.push(single_pass_mask_apply_stage(SHADOW_MASK_TARGET, resolve.id()));
    // The game's order (`DrawOrder::ClusterTwoPass`): an alpha-tested card's
    // lit pass shades its whole quad, and the surface behind, drawn after it,
    // takes those pixels back.
    stages.push(StageDesc {
        // Z mode 1: the material disables depth writes. Keep the stencil
        // attachment writable for the post-lighting decal test.
        order: DrawOrder::ClusterTwoPass,
        ..draw("static lighting", set(vec![TargetRef::Hdr], Vec::new()), PassFilter::Opaque, STATIC_LIGHTING)
    });
    stages.extend(take(ReachSlot::StaticLighting));
    stages.extend(take(ReachSlot::Lights));
    stages.extend(take(ReachSlot::Water));
    stages.extend(take(ReachSlot::Fog));
    // The sky's blended parts first, in their own sort
    // ([`REACH_SKY_TRANSPARENTS_STAGE`]); depth read-only, as the
    // transparents', so their fog and depth fade read it.
    let mut sky = draw(REACH_SKY_TRANSPARENTS_STAGE, set(vec![TargetRef::Hdr], Vec::new()), PassFilter::Transparent, TRANSPARENT);
    sky.select.tags = DrawableTags::SKY;
    stages.push(StageDesc { depth_read_only: true, order: DrawOrder::BackToFront, ..sky });
    stages.extend(take(ReachSlot::Transparents));
    let mut transparents = draw("transparents", set(vec![TargetRef::Hdr], Vec::new()), PassFilter::Transparent, TRANSPARENT);
    transparents.select.tags = SORTED_TRANSPARENTS_SELECT;
    stages.push(StageDesc { depth_read_only: true, order: DrawOrder::BackToFront, ..transparents });
    stages.extend(take(ReachSlot::Particles));
    stages.extend(take(ReachSlot::Flares));
    let mut inputs = vec![TargetRef::Hdr, TargetRef::Depth];
    if let Some(bloom) = bloom {
        stages.extend(bloom.stages.iter().cloned());
        inputs.push(BLOOM_RESULT);
    }
    stages.push(StageDesc {
        name: "composite",
        kind: StageKind::FullScreen(composite),
        targets: TargetSet { color: vec![TargetRef::Ldr], depth: None, inputs },
        clear: Some(ClearValues { color: Some([0.0, 0.0, 0.0, 1.0]), depth: None, stencil: None }),
        select: Select { tags: DrawableTags::ALL, pass: PassFilter::All },
        state_override: Some(crate::render::views::object_view::composite_state()),
        ..StageDesc::default()
    });
    FrameDesc { targets: frame_targets(), stages, shaders: vec![resolve] }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::screen_postprocess_reach::*;
    use crate::render::render_stages::TargetFormats;

    fn names(frame: &FrameDesc) -> Vec<&'static str> {
        frame.stages.iter().map(|stage| stage.name).collect()
    }

    #[test]
    fn only_pending_mesh_draws_can_be_cancelled_by_late_occlusion() {
        use crate::effects::decals::{DECAL_ALBEDO_ENTRY, DECAL_BUMP_ENTRY, DECAL_LIT_ENTRY};
        use crate::rasterizer::rasterizer_stipple_reach::FADED_PASSES;
        use crate::render::render_visibility_reach::occlusion::History;
        use crate::structures::structure_instance_imposters_reach::imposter_stage;
        let frame = reach_level_frame(ShaderId(1), Vec::new());
        for (name, base, faded, _) in FADED_PASSES {
            let stage = frame.stages.iter().find(|s| s.name == name && s.entry == base).unwrap();
            assert_eq!(History::mesh_stage(stage.entry), Some(base == Z_PREPASS));
            assert_eq!(History::mesh_stage(faded), Some(base == Z_PREPASS));
        }
        let imposter = imposter_stage(&Default::default(), Vec::new());
        assert_eq!(History::mesh_stage(imposter.entry), None);
        let transparent = frame.stages.iter().find(|s| s.entry == TRANSPARENT).unwrap();
        assert_eq!(History::mesh_stage(transparent.entry), Some(false));
        for entry in [DECAL_ALBEDO_ENTRY, DECAL_BUMP_ENTRY, DECAL_LIT_ENTRY] {
            assert_eq!(History::mesh_stage(entry), None, "{entry:?} completes the wall's appearance");
        }
    }

    /// CAVE-SUN: Reach's exposure surface weights the lower screen as MCC's
    /// does (its bitmap's heavy rows 5–8 are the lower screen in D3D, and
    /// the scene's targets hold the bottom row first): a mini bright in its
    /// bottom half meters brighter than one bright in its top half. With
    /// the weights read at `v`, as before, the order flipped, and the cave
    /// of Sapien 458 (bright sunlit floor at the bottom) settled 0.15 stop
    /// higher. The control: the bitmap's lower rows outweigh its upper.
    #[test]
    fn reach_exposure_surface_weights_the_lower_screen() {
        use crate::rasterizer::rasterizer_shader_definitions::StageSource;
        let lower: u32 = REACH_EXPOSURE_WEIGHTS[90..].iter().map(|&w| u32::from(w)).sum();
        let upper: u32 = REACH_EXPOSURE_WEIGHTS[..90].iter().map(|&w| u32::from(w)).sum();
        assert!(lower > upper, "control: the bitmap's lower rows weigh more ({lower} against {upper})");
        let Some(gpu) = crate::harness::device::gpu_for("reach_exposure_surface_weights_the_lower_screen") else { return };
        let stage = exposure_shader(0.4);
        let StageSource::Wgsl(fs) = &stage.source else { panic!("wgsl") };
        let meter = |alpha: &dyn Fn(u32) -> f32| crate::render::screen_postprocess::meter_mini(gpu, fs, None, BLOOM_MINI_SIZE, alpha);
        let bottom = meter(&|row| if row < 6 { 1.0 } else { 0.01 });
        let top = meter(&|row| if row >= 5 { 1.0 } else { 0.01 });
        println!("bottom bright {bottom}, top bright {top}");
        assert!(bottom > top + 0.1, "the lower screen weighs more: bottom-bright {bottom} against top-bright {top}");
    }

    /// CAVE-SUN: Reach's exposure weights are Reach's own
    /// `auto_exposure_weight` bitmap (green), rasterizer_globals default
    /// bitmap 7, the one MCC Reach Sapien `sub_140B4FE10` binds. The
    /// control: Halo 3's bitmap, which the stage used before, differs.
    #[test]
    fn reach_exposure_weights_are_reachs_own_bitmap() {
        use blam_tags::game::GameId;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::HaloReach).unwrap_or_default();
        let globals = tags.join("globals/rasterizer_globals.rasterizer_globals");
        let file = tags.join("shaders/default_bitmaps/bitmaps/auto_exposure_weight.bitmap");
        if !file.exists() || !globals.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_HREK", &file);
            return;
        }
        let globals = blam_tags::TagFile::read(&globals).expect("rasterizer_globals reads");
        let bound = globals.root().field_path("default bitmaps[7]/default bitmaps").and_then(|f| f.value()).map(|v| format!("{v:?}")).unwrap_or_default();
        assert!(bound.contains("auto_exposure_weight"), "default bitmap 7 is the weight bitmap: {bound}");
        let tag = blam_tags::TagFile::read(&file).expect("the bitmap reads");
        let bitmap = blam_tags::bitmap::Bitmap::new(&tag).expect("a bitmap");
        let image = bitmap.image(0).expect("one image");
        assert_eq!((image.width(), image.height()), (18, 10));
        let rgba = blam_tags::bitmap::decode::decode_to_rgba8(image.format().expect("a format"), 18, 10, image.pixel_bytes().expect("pixels"), bitmap.p8_palette())
            .expect("decodes");
        let green: Vec<u8> = rgba.as_chunks::<4>().0.iter().map(|p| p[1]).collect();
        assert_eq!(green, REACH_EXPOSURE_WEIGHTS.to_vec());
        assert_ne!(green, crate::render::screen_postprocess::EXPOSURE_WEIGHTS.to_vec(), "control: Halo 3's weights differ");
    }

    /// MCC's end-to-end surface route even on a dry frame without casters:
    /// initial clears, shared forward/albedo MRT, 144 into accumulation,
    /// then static lighting, transparents and composite.
    #[test]
    fn the_table_follows_the_games_order() {
        let frame = reach_level_frame(ShaderId(3), Vec::new());
        assert_eq!(
            names(&frame),
            [
                "clear albedo first", "clear normal first", "z prepass", "single pass objects", "single pass sky",
                "single pass", "single pass far", "albedo", "shadow mask", "reach mask onto single pass",
                "static lighting", REACH_SKY_TRANSPARENTS_STAGE, "transparents", "composite",
            ]
        );
        let stage = |name: &str| frame.stages.iter().find(|stage| stage.name == name).unwrap();
        assert_eq!(stage("single pass").entry, SINGLE_PASS);
        assert_eq!(stage("single pass objects").select.tags, DrawableTags::OBJECT);
        assert_eq!(stage("single pass sky").select.tags, DrawableTags::SKY);
        assert_eq!(stage("single pass").select.tags, DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE));
        for name in ["single pass objects", "single pass sky", "single pass", "single pass far", "albedo"] {
            assert_eq!(stage(name).targets.color, [ALBEDO_TARGET, NORMAL_TARGET]);
            assert!(stage(name).clear.is_none(), "{name} preserves earlier pixels of both surfaces");
        }
        assert_eq!(stage("clear albedo first").clear.and_then(|clear| clear.color), Some([0.0; 4]), "transparent black: a pixel nothing covers transfers no light");
        assert_eq!(stage("clear normal first").clear.and_then(|clear| clear.color), Some([128.0 / 255.0, 128.0 / 255.0, 1.0, 1.0]));
        assert_eq!(stage("shadow mask").clear.and_then(|clear| clear.color), Some([1.0, 128.0 / 255.0, 128.0 / 255.0, 1.0]));
        let resolve = stage("reach mask onto single pass");
        assert_eq!(resolve.targets.inputs, [SHADOW_MASK_TARGET, ALBEDO_TARGET]);
        assert_eq!(resolve.targets.color, [TargetRef::Hdr]);
        assert!(frame.shaders.iter().any(|shader| Some(shader.id()) == resolve.kind.full_screen_shader()));
        assert!(!stage("static lighting").depth_read_only, "static lighting writes stencil");
        assert!(stage("transparents").depth_read_only);
        assert!(!stage("albedo").depth_read_only, "albedo lays depth");
        assert_eq!(stage("transparents").order, DrawOrder::BackToFront);
        assert_eq!(stage("composite").targets.inputs, [TargetRef::Hdr, TargetRef::Depth]);
    }

    /// `render_transparents`' order: the sky's blended parts in their own
    /// sort, first, then the sorted list with the effects. The sky's stage
    /// selects the sky alone and the sorted one everything else but the sky
    /// (the control: particles, structure, objects and shields stay in it),
    /// so no sky part can sort after an effect; a layer at the transparents'
    /// slot (the misc transparents) lands between them.
    #[test]
    fn the_sky_transparents_draw_first_in_their_own_sort() {
        let layer = |name| StageDesc { name, ..StageDesc::default() };
        let frame = reach_level_frame(ShaderId(3), vec![(ReachSlot::Transparents, layer("misc transparents"))]);
        let at = |name: &str| frame.stages.iter().position(|stage| stage.name == name).unwrap();
        assert!(at(REACH_SKY_TRANSPARENTS_STAGE) < at("misc transparents") && at("misc transparents") < at("transparents"));
        let sky = &frame.stages[at(REACH_SKY_TRANSPARENTS_STAGE)];
        let sorted = &frame.stages[at("transparents")];
        assert_eq!(sky.select.tags, DrawableTags::SKY);
        assert_eq!((sky.select.pass, sky.entry, sky.order, sky.depth_read_only), (PassFilter::Transparent, TRANSPARENT, DrawOrder::BackToFront, true));
        assert!(!sorted.select.tags.intersects(DrawableTags::SKY), "no sky part in the sorted list");
        for kept in [DrawableTags::PARTICLES, DrawableTags::STRUCTURE, DrawableTags::INSTANCE, DrawableTags::OBJECT, DrawableTags::PATCHY_FOG, DrawableTags::SHIELD] {
            assert!(sorted.select.tags.intersects(kept), "control: {kept:?} stays in the sorted list");
        }
    }

    /// A layer lands after its stage and before the next; layers of one slot
    /// keep their order; the control, a layer at another slot, lands
    /// elsewhere.
    #[test]
    fn layers_land_at_their_slots() {
        let layer = |name| StageDesc { name, ..StageDesc::default() };
        let frame = reach_level_frame(
            ShaderId(3),
            vec![(ReachSlot::Water, layer("water")), (ReachSlot::Albedo, layer("decals")), (ReachSlot::Albedo, layer("decals 2")), (ReachSlot::SinglePass, layer("decorators"))],
        );
        let at = |name| names(&frame).iter().position(|known| *known == name).unwrap();
        assert!(at("z prepass") < at("decorators") && at("decorators") < at("single pass objects"));
        assert!(at("single pass objects") < at("single pass sky") && at("single pass sky") < at("single pass far") && at("single pass far") < at("albedo"));
        assert!(at("albedo") < at("decals") && at("decals") < at("decals 2") && at("decals 2") < at("shadow mask"));
        assert!(at("static lighting") < at("water") && at("water") < at("transparents"));
    }

    /// The targets' formats are the game's (albedo sRGB, normal
    /// R10G10B10A2), each its own texture, the fog table its own size.
    #[test]
    fn targets_are_the_games_formats() {
        let frame = reach_level_frame(ShaderId(3), Vec::new());
        let formats = TargetFormats::scene(&frame);
        assert_eq!(formats.of(ALBEDO_TARGET), Some(wgpu::TextureFormat::Rgba8UnormSrgb));
        assert_eq!(formats.of(NORMAL_TARGET), Some(wgpu::TextureFormat::Rgb10a2Unorm));
        assert_eq!(formats.of(SHADOW_MASK_TARGET), Some(wgpu::TextureFormat::Rgba8Unorm));
        assert_eq!(frame.target_size(4, [800, 600]), Some([FOG_TABLE_SIDE; 2]));
        assert_eq!(frame.target_size(0, [800, 600]), Some([800, 600]));
        assert_ne!(formats.of(ALBEDO_TARGET), formats.of(SHADOW_MASK_TARGET), "only albedo decodes sRGB");
    }

    #[test]
    fn reach_resolve_overwrites_accumulation_with_the_two_input_transfer() {
        use crate::cache::{ResourceCaches, cache_budget::Budget};
        use crate::rasterizer::{SceneTargets, read_back_hdr};
        use crate::render::{render::draw_until_ready, render_scene::Scene, render_visibility::VisibleSet};
        use blam_sim::render::render_view::View;
        use wgpu::TextureFormat;

        let Some(gpu) = crate::harness::device::gpu_for("reach_resolve_overwrites_accumulation_with_the_two_input_transfer") else { return };
        let view = View { size: [4, 4], ..View::default() };
        let mut frame = reach_level_frame(ShaderId(1), Vec::new());
        let resolve = frame.stages.iter().find(|stage| stage.name == "reach mask onto single pass").expect("explicit 144").clone();
        let clear = |target, color| StageDesc {
            kind: StageKind::Clear,
            targets: TargetSet { color: vec![target], ..TargetSet::default() },
            clear: Some(ClearValues { color: Some(color), depth: None, stencil: None }),
            ..StageDesc::default()
        };
        let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
        let mut formats = vec![TextureFormat::Rgba16Float];
        if gpu.packed_hdr_targets() {
            formats.push(TextureFormat::Rg11b10Ufloat);
        }
        for format in formats {
            let targets = SceneTargets::new_with_hdr(gpu, view.size, format);
            let alpha = if format == TextureFormat::Rg11b10Ufloat { 0x3c00 } else { 0x1c00 }; // 1 or 1/256
            for (mask, red) in [([1.0, 0.5, 0.5, 1.0], 0x3c00), ([0.0, 0.0, 0.0, 1.0], 0x3800)] {
                frame.stages = vec![
                    clear(ALBEDO_TARGET, [1.0, 0.0, 0.0, 1.0]),
                    clear(SHADOW_MASK_TARGET, mask),
                    // A different prior HDR value distinguishes overwrite
                    // from either omission or the old multiplying blend.
                    clear(TargetRef::Hdr, [0.0, 1.0, 0.0, 1.0]),
                    resolve.clone(),
                ];
                let stats = draw_until_ready(gpu, &frame, &Scene::default(), &VisibleSet::default(), &mut caches, &view, &targets);
                assert!(stats.errors.is_empty() && stats.draws_waiting == 0, "{format:?} {mask:?}: {stats:?}");
                let pixels = read_back_hdr(gpu, &targets.hdr);
                assert_eq!(pixels.len(), 4 * 4 * 4);
                assert!(pixels.as_chunks::<4>().0.iter().all(|pixel| *pixel == [red, 0, 0, alpha]), "{format:?} {mask:?}: {pixels:?}");
            }
        }
    }

    /// The stencil as Reach runs it, simulated with the modes' states: an
    /// object's albedo (mode 16 at the object value) sets bit 5, and the
    /// decal system's test (mode 10, and Halo 3's decal stencil B-8's layer
    /// draws with: equal on bit 5 at reference 0) then fails on the object
    /// and passes on the structure. The control: with no object stamp, the
    /// decal passes on the object's pixel too.
    #[test]
    fn objects_keep_decals_off_by_their_stencil_bit() {
        fn passes(key: StencilKey, reference: u32, stored: u32) -> bool {
            let s = key.state();
            let (r, v) = (reference & s.read_mask, stored & s.read_mask);
            match s.front.compare {
                wgpu::CompareFunction::Always => true,
                wgpu::CompareFunction::Equal => r == v,
                wgpu::CompareFunction::NotEqual => r != v,
                wgpu::CompareFunction::Greater => r > v,
                other => panic!("{other:?}"),
            }
        }
        fn write(key: StencilKey, reference: u32, stored: u32) -> u32 {
            let s = key.state();
            match s.front.pass_op {
                wgpu::StencilOperation::Replace => (stored & !s.write_mask) | (reference & s.write_mask),
                _ => stored,
            }
        }
        let object = reach_stencil_mode(16);
        assert!(passes(object, OBJECT_STENCIL_REFERENCE, 0));
        let stamped = write(object, OBJECT_STENCIL_REFERENCE, 0);
        assert_eq!(stamped, 0x20);
        let decals = reach_stencil_mode(10);
        assert!(!passes(decals, 0x20, stamped), "a decal on the object");
        assert!(passes(decals, 0x20, 0), "a decal on the structure");
        // B-8's Halo 3 decal stencil: equal, read 0x20, reference 0.
        let face = wgpu::StencilFaceState { compare: wgpu::CompareFunction::Equal, fail_op: wgpu::StencilOperation::Keep, depth_fail_op: wgpu::StencilOperation::Keep, pass_op: wgpu::StencilOperation::Keep };
        let halo3 = StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask: 32, write_mask: 0 });
        assert!(!passes(halo3, 0, stamped) && passes(halo3, 0, 0), "Halo 3's decal test agrees with mode 10");
        assert!(passes(decals, 0x20, write(StencilKey::NONE, OBJECT_STENCIL_REFERENCE, 0)), "control: no stamp, the decal lands");
        assert!(passes(reach_stencil_mode(31), OBJECT_DECAL_STENCIL_REFERENCE, stamped), "object decals land on the object");
        let frame = reach_level_frame(ShaderId(3), Vec::new());
        for stage in &frame.stages {
            match stage.entry {
                ALBEDO | STATIC_LIGHTING => assert_eq!(stage.stencil_reference, 0x24),
                SINGLE_PASS | SINGLE_PASS_FAR => assert_eq!(stage.stencil_reference, 0xA4),
                _ => {}
            }
        }
        for pattern in 0..4 {
            let covered = write(object, SINGLE_PASS_BITS | WHOLE_LEVEL, pattern);
            assert!(!passes(decals, 0x20, covered));
            assert!(passes(object, WHOLE_LEVEL, covered));
            assert_eq!(write(object, WHOLE_LEVEL, covered), pattern, "a nearer wall replaces only the surface bits");
        }
    }

    /// The chain in the game's order (`ReachBloom::build`): each pass's
    /// target and inputs, every level its own texture of its fixed size, the
    /// composite reading the last level; every shader parses and validates
    /// as WGSL. Controls: other curve scales make another curve shader, an
    /// intensity of 0 other level shaders, and the frame without bloom has
    /// no bloom stage and a two-input composite.
    #[test]
    fn the_bloom_chain_follows_the_games_order() {
        let settings = ReachBloomSettings::default();
        let chain = reach_bloom_chain(&settings);
        let frame = reach_level_frame_with_bloom(ShaderId(3), Vec::new(), &chain);
        let at = |name: &str| frame.stages.iter().position(|s| s.name == name).unwrap_or_else(|| panic!("{name}"));
        let order = [
            "reach bloom curve",
            "reach bloom tiny",
            "reach bloom mini",
            "reach bloom large across",
            "reach bloom large down",
            "reach bloom medium add",
            "reach bloom medium across",
            "reach bloom medium down",
            "reach bloom small add",
            "reach bloom small across",
            "reach bloom small down",
        ];
        for pair in order.windows(2) {
            assert!(at(pair[0]) < at(pair[1]), "{pair:?}");
        }
        assert!(at("transparents") < at("reach bloom curve") && at("reach bloom small down") < at("composite"));
        let stage = |name: &str| &frame.stages[at(name)];
        assert_eq!(stage("reach bloom curve").targets.inputs, [TargetRef::Hdr]);
        assert_eq!(stage("reach bloom medium add").targets.inputs, [BLOOM_TINY, BLOOM_MINI]);
        assert_eq!(stage("reach bloom small add").targets.inputs, [BLOOM_SMALL, BLOOM_TINY2]);
        assert_eq!(stage("reach bloom small down").targets.color, [BLOOM_RESULT]);
        assert_eq!(stage("composite").targets.inputs, [TargetRef::Hdr, TargetRef::Depth, BLOOM_RESULT]);
        for stage in &chain.stages {
            assert!(!stage.targets.inputs.contains(&stage.targets.color[0]), "{} reads what it writes", stage.name);
        }
        let index = |t: TargetRef| match t {
            TargetRef::Frame(i) => i,
            _ => unreachable!(),
        };
        assert_eq!(frame.target_size(index(BLOOM_SMALL2), [1920, 1080]), Some(BLOOM_SMALL_SIZE));
        assert_eq!(frame.target_size(index(BLOOM_MINI), [640, 360]), Some(BLOOM_MINI_SIZE));
        let ordinals = frame.target_ordinals([1920, 1080]);
        assert_ne!(ordinals[index(BLOOM_SMALL) as usize], ordinals[index(BLOOM_SMALL2) as usize], "a level and its second are two textures");
        for shader in &chain.shaders {
            let StageSource::Wgsl(source) = &shader.source else { panic!("wgsl") };
            let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}: {e}\n{source}", shader.label));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}: {e:?}", shader.label));
        }
        let shader_of = |s: &StageDesc| match s.kind {
            StageKind::FullScreen(id) => id,
            _ => panic!("{} is not full screen", s.name),
        };
        let other = reach_bloom_chain(&ReachBloomSettings { highlight: 0.5, ..settings });
        assert_ne!(shader_of(&other.stages[0]), shader_of(&chain.stages[0]), "another curve is another shader");
        let dark = reach_bloom_chain(&ReachBloomSettings { intensity: 0.0, ..settings });
        // By name: the exposure pass moved the levels along the chain.
        let small_add = |chain: &ReachBloomChain| shader_of(chain.stages.iter().find(|stage| stage.name == "reach bloom small add").expect("the small add"));
        assert_ne!(small_add(&dark), small_add(&chain), "the intensity reaches the small level");
        let bare = reach_level_frame(ShaderId(3), Vec::new());
        assert!(bare.stages.iter().all(|s| !is_bloom_stage(s.name)));
        assert_eq!(bare.stages.last().map(|s| s.targets.inputs.len()), Some(2));
    }

    /// Below 720 lines the chain takes the GL preview's low path: the frame
    /// halved into the temp, the curve from there into `aux_small`, every
    /// level the frame divided (GL `surface_sizes([1000, 700])`: ½ 500×350,
    /// ¼ 250×175, 1/16 63×44, 1/64 16×11), every shader valid WGSL. The
    /// control: a frame above 720 lines is the fixed chain, unchanged.
    #[test]
    fn a_small_frame_takes_the_low_resolution_bloom() {
        let temp = TargetRef::Frame(11);
        let settings = ReachBloomSettings::default();
        assert_eq!(bloom_surface_sizes([1000, 700]), [[500, 350], [250, 175], [63, 44], [16, 11]]);
        assert_eq!(bloom_surface_sizes([1920, 1080]), [[960, 540], BLOOM_SMALL_SIZE, BLOOM_TINY_SIZE, BLOOM_MINI_SIZE]);
        assert!(!bloom_high_resolution([1280, 720]) && bloom_high_resolution([1000, 760]) && bloom_high_resolution([1200, 1300]));
        let low = reach_bloom_chain_at(&settings, [1000, 700], temp);
        let names: Vec<_> = low.stages.iter().map(|s| s.name).collect();
        assert_eq!(names[..3], ["reach bloom downsample", "reach bloom curve", "reach bloom tiny"]);
        assert_eq!(low.stages.len(), 12);
        assert_eq!(low.stages[0].targets.inputs, [TargetRef::Hdr]);
        assert_eq!(low.stages[0].targets.color, [temp]);
        assert_eq!(low.stages[1].targets.inputs, [temp]);
        assert_eq!(low.stages[11].targets.color, [BLOOM_RESULT]);
        assert!(low.stages.iter().all(|s| is_bloom_stage(s.name)));
        for shader in &low.shaders {
            let StageSource::Wgsl(source) = &shader.source else { panic!("wgsl") };
            let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}: {e}\n{source}", shader.label));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}: {e:?}", shader.label));
        }
        let targets = bloom_targets_at([1000, 700]);
        assert_eq!(targets.iter().map(|t| t.size).collect::<Vec<_>>(), [Some([250, 175]), Some([250, 175]), Some([63, 44]), Some([63, 44]), Some([16, 11]), Some([16, 11]), Some([500, 350])]);
        let high = reach_bloom_chain_at(&settings, [1000, 760], temp);
        let fixed = reach_bloom_chain(&settings);
        assert_eq!(high.stages.iter().map(|s| s.name).collect::<Vec<_>>(), fixed.stages.iter().map(|s| s.name).collect::<Vec<_>>());
        assert_eq!(bloom_targets_at([1000, 760])[6].size, Some([1, 1]), "the high path draws no temp");
    }

    /// The curve's CPU twin at the default tag (highlight 0.1, inherent 0):
    /// white is 8 at the target's scale, `I` = 8, `8 · 0.8 / 4` = 1.6, alpha
    /// 2; a dim grey keeps the inherent share only. The must-disagree case:
    /// without the saturate, a sample of 3 would bloom far more.
    #[test]
    fn the_bloom_curve_keeps_the_games_numbers() {
        let white = bloom_curve([1.0; 4], 0.1, 0.0);
        assert!((white[0] - 1.6).abs() < 1e-5 && (white[3] - 2.0).abs() < 1e-5, "{white:?}");
        let over = bloom_curve([3.0, 3.0, 3.0, 1.0], 0.1, 0.0);
        assert_eq!(over, white, "the lit sample is saturated first");
        let dim = bloom_curve([0.05, 0.05, 0.05, 1.0], 0.0, 0.5);
        assert!((dim[0] - 0.05 * 8.0 * 0.5 * 0.25).abs() < 1e-6, "{dim:?}");
        let s = ReachBloomSettings::default();
        assert_eq!(s.scaled(0), [0.0, 0.0, 0.0, 1.0]);
        assert!((s.scaled(1)[0] - 0.072_188_25).abs() < 1e-7);
        assert_eq!(s.scaled(2), [0.3, 0.3, 0.3, 1.0]);
    }

    /// On the GPU: a bright square in the lit target, the chain, then the
    /// composite. With the default bloom the black around the square takes
    /// light (the blur reaches past it); the control, intensity 0, leaves
    /// that black; and the square itself is drawn either way.
    #[test]
    fn a_bright_square_blooms_past_itself() {
        use crate::cache::cache_budget::Budget;
        use crate::cache::ResourceCaches;
        use blam_sim::render::render_view::View;
        use blam_sim::render::render_view::{DepthConvention, look_along, reversed_infinite_projection};
        use crate::rasterizer::Gpu;
        use crate::rasterizer::rasterizer_render_targets::SceneTargets;
        use crate::harness::shot::shoot_into;
        use crate::render::render_scene::Scene;
        use crate::render::render_visibility::VisibleSet;
        use crate::render::render::run_frame;
        use crate::render::views::object_view_reach::ReachCompositeSettings;
        use crate::render::views::object_view_reach::reach_bloomed_composite_stage;
        let Ok(gpu) = Gpu::windowless() else {
            eprintln!("skip: no wgpu adapter");
            return;
        };
        let size = [640u32, 360];
        let square = ShaderStage {
            label: "probe square",
            source: StageSource::Wgsl(Arc::from(
                "@fragment\nfn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {\n    let d = abs(frag.xy - vec2<f32>(320.0, 180.0));\n    if (max(d.x, d.y) < 12.0) {\n        return vec4<f32>(1.0, 1.0, 1.0, 1.0);\n    }\n    return vec4<f32>(0.0, 0.0, 0.0, 1.0);\n}\n",
            )),
            entry: "fs_main".to_owned(),
        };
        let view = View {
            position: [0.0; 3],
            view: look_along([0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            projection: reversed_infinite_projection(1.0, 640.0 / 360.0, 0.05),
            size,
            forward: [1.0, 0.0, 0.0],
            depth: DepthConvention::Direct,
        };
        let composite = reach_bloomed_composite_stage(&ReachCompositeSettings::default());
        let shoot = |settings: ReachBloomSettings| -> Vec<u8> {
            let chain = reach_bloom_chain(&settings);
            let mut frame = reach_level_frame_with_bloom(composite.id(), Vec::new(), &chain);
            let at = frame.stages.iter().position(|s| s.name == "reach bloom curve").expect("the chain");
            frame.stages.insert(
                at,
                StageDesc {
                    name: "probe square",
                    kind: StageKind::FullScreen(square.id()),
                    targets: TargetSet { color: vec![TargetRef::Hdr], depth: None, inputs: Vec::new() },
                    ..StageDesc::default()
                },
            );
            frame.shaders.push(square.clone());
            frame.shaders.push(composite.clone());
            let mut caches = ResourceCaches::new(&gpu, Budget { limit_bytes: u64::MAX });
            let targets = SceneTargets::new(&gpu, size);
            let mut last = Vec::new();
            for _ in 0..40 {
                let shot = shoot_into(&gpu, &targets, |encoder| run_frame(&gpu, &frame, &Scene::default(), &VisibleSet::default(), &mut caches, &view, encoder, &targets));
                assert!(shot.stats.errors.is_empty(), "{:?}", shot.stats.errors);
                last = shot.ldr;
                if shot.stats.draws_waiting == 0 && caches.pipelines.pending() == 0 {
                    break;
                }
                caches.pipelines.wait_idle();
            }
            last
        };
        let pixel = |picture: &[u8], x: usize, y: usize| picture[(y * size[0] as usize + x) * 4];
        let bloomed = shoot(ReachBloomSettings::default());
        let control = shoot(ReachBloomSettings { intensity: 0.0, ..ReachBloomSettings::default() });
        println!("centre {} / {}; 24 px out {} / {}; 60 px out {} / {}", pixel(&bloomed, 320, 180), pixel(&control, 320, 180), pixel(&bloomed, 344, 180), pixel(&control, 344, 180), pixel(&bloomed, 380, 180), pixel(&control, 380, 180));
        assert!(pixel(&bloomed, 320, 180) > 200 && pixel(&control, 320, 180) > 200, "the square is drawn");
        assert_eq!(pixel(&control, 344, 180), 0, "control: no bloom, the black stays");
        assert!(pixel(&bloomed, 344, 180) > 0, "the bloom reaches past the square");
    }

    /// One pixel of an alpha-tested card in front of the ground, through the
    /// game's two passes (kit `foliage.hlsl` `albedo_ps` and
    /// `static_common_ps`, whose compiled static entries read only
    /// `albedo_texture` and discard on its alpha): the albedo pass writes
    /// depth and albedo where the card's own alpha passes 0.5 and leaves the
    /// ground's (alpha 1) where it clips; the lit pass tests greater-equal
    /// (reversed z) without writing depth and clips on the albedo target's
    /// alpha. `order` lists the lit draws: `true` the card, `false` the
    /// ground. Returns what the pixel's light is: `Some(true)` the card's.
    fn lit_pixel(card_alpha: f32, order: &[bool]) -> Option<bool> {
        let (ground_depth, card_depth) = (0.2_f32, 0.5_f32);
        // Albedo pass: the ground, then the card.
        let (mut depth, mut albedo_alpha) = (ground_depth, 1.0_f32);
        if card_alpha >= 0.5 && card_depth >= depth {
            depth = card_depth;
            albedo_alpha = card_alpha;
        }
        let mut lit = None;
        for &card in order {
            let z = if card { card_depth } else { ground_depth };
            if z >= depth && albedo_alpha >= 0.5 {
                lit = Some(card);
            }
        }
        lit
    }

    /// Static lighting draws in the game's order (`DrawOrder::ClusterTwoPass`):
    /// objects, then per cluster in the order first reached its instanced
    /// geometry before its structure, the sky last; so where a card's albedo
    /// pass clipped, the ground behind it lights the pixel again, and the
    /// ground is unchanged. Control: the state-sorted order the stage had
    /// (the ground's pipeline first reached) leaves the card's light on the
    /// ground across its whole quad; where the card's own alpha passes, the
    /// card lights the pixel either way.
    #[test]
    fn a_card_over_the_ground_leaves_the_ground_where_its_alpha_clips() {
        use crate::rasterizer::rasterizer_states::PassState;
        use blam_tags::math::matrix_math::scale_translation;
        use crate::render_methods::render_method_submit::MaterialEntry;
        use crate::render_methods::render_method_submit::MaterialId;
        use crate::render_methods::render_method_submit::MaterialPasses;
        use crate::render::render_mesh::PartKind;
        use crate::render_methods::render_method_submit::PassRef;
        use crate::render::render_scene::Scene;
        use crate::render_methods::render_method_submit::VertexKind;
        use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
        use crate::render::render_visibility::VisibleSet;
        use crate::render::render::plan_frame;
        use crate::render::render::tests::cube;
        use crate::render::render::tests::place;

        struct Lit(u64);
        impl MaterialPasses for Lit {
            fn pass(&self, entry: EntryName, _: VertexKind) -> Option<PassRef> {
                (entry == STATIC_LIGHTING).then(|| PassRef {
                    vertex: ShaderId(1),
                    fragment: Some(ShaderId(self.0)),
                    layout: VertexLayout::plain().id(),
                    interface: None,
                    state: PassState::opaque(),
                })
            }
        }
        let mut scene = Scene { materials: (0..6u64).map(|m| MaterialEntry { passes: Arc::new(Lit(10 + m)) }).collect(), ..Scene::default() };
        scene.meshes = (0..6).map(|m| cube(MaterialId(m), PartKind::Opaque, 1.0)).collect();
        let with = |mesh: u32, tags: DrawableTags, cluster: Option<(u8, u16)>| {
            let mut instance = place(mesh, scale_translation(1.0, [10.0 + mesh as f32, 0.0, 0.0]), mesh);
            instance.tags = tags;
            instance.cluster = cluster;
            instance
        };
        // The visible set's order: cluster 3's ground, a sky, cluster 3's
        // card, cluster 1's ground and instance, an object.
        let (ground, card) = (0u32, 2u32);
        scene.instances = vec![
            with(0, DrawableTags::STRUCTURE, Some((0, 3))),
            with(1, DrawableTags::SKY, None),
            with(2, DrawableTags::INSTANCE, Some((0, 3))),
            with(3, DrawableTags::STRUCTURE, Some((0, 1))),
            with(4, DrawableTags::INSTANCE, Some((0, 1))),
            with(5, DrawableTags::OBJECT, None),
        ];
        // As the walk lists it for Reach (`ReachInstanceOrder::arrange`): each
        // cluster's instances, then its structure, then the rest; the
        // control's set is the cull's own order (structure first).
        let arranged = VisibleSet { instances: [2u32, 0, 4, 3, 1, 5].iter().map(|&i| (i, 1.0)).collect(), objects: Vec::new() };
        let vis = VisibleSet { instances: (0..6).map(|i| (i, 1.0)).collect(), objects: Vec::new() };
        let frame = reach_level_frame(ShaderId(3), Vec::new());
        let formats = TargetFormats::scene(&frame);
        let view = blam_sim::camera::flying_camera::FlyingCamera::default().view([64, 64]);
        let lit = frame.stages.iter().find(|stage| stage.name == "static lighting").unwrap().clone();
        let drawn = |stage: StageDesc, vis: &VisibleSet| -> Vec<u32> {
            let plan = plan_frame(&FrameDesc { stages: vec![stage], ..FrameDesc::default() }, &scene, vis, &view, &formats);
            plan.stages[0].batches.iter().map(|batch| batch.instance).collect()
        };
        let game = drawn(lit.clone(), &arranged);
        assert_eq!(game, [5, 2, 0, 4, 3, 1], "objects; cluster 3's card, then its ground; cluster 1's; the sky");
        let control = drawn(StageDesc { order: DrawOrder::StateSorted, ..lit }, &vis);
        assert_eq!(control, [0, 1, 2, 3, 4, 5], "control: pipelines in the order first reached");
        let lit_order = |order: &[u32]| -> Vec<bool> { order.iter().filter(|&&i| i == ground || i == card).map(|&i| i == card).collect() };
        // Where the card's alpha clips, the ground keeps its own light.
        assert_eq!(lit_pixel(0.2, &lit_order(&game)), Some(false));
        assert_eq!(lit_pixel(0.2, &lit_order(&control)), Some(true), "control: the card's quad over the ground");
        // Where it passes, the card's needles draw in both orders.
        assert_eq!(lit_pixel(0.9, &lit_order(&game)), Some(true));
        assert_eq!(lit_pixel(0.9, &lit_order(&control)), Some(true));
    }
}
