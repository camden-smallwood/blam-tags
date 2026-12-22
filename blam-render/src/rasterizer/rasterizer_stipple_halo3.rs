//! Halo 3's stipple fade: the dither each view lays in the stencil, which
//! every structure and object draw tests its fade byte against. ODST has a
//! draw before each fading part's own instead
//! ([`rasterizer_stipple_odst`](crate::rasterizer::rasterizer_stipple_odst)).
//!
//! `rasterizer_stipple_initialize` (halo3_sapien 0x140861210) runs right
//! before `render_albedo`. It clears the stencil, then draws six full-screen
//! quads through `stencil_stipple.hlsl`, each writing one stencil bit where
//! its pattern has it (`PATTERN_PASSES`). Nothing here has touched the
//! stencil since the frame's clear, so the six passes alone are drawn
//! ([`pattern_stages`]). A frame whose visible parts are all whole leaves
//! them out: a whole draw passes over a cleared stencil as it does over the
//! dither.
//!
//! `rasterizer_stipple_set_fade_byte` (0x1408614F0) then draws a part in
//! stencil mode 16 ([`StencilMode::Halo3`]) with the reference
//! `(byte >> 3) + flags` ([`fade_reference`]). The mode (0x14080B440) keeps
//! the pixels whose low five bits are at most the reference's, and writes the
//! reference's high three. A structure instance calls it for each part
//! (0x1407F4F00), its transparent parts included (0x1407F59F0), and an object
//! for each context it draws (0x14085DD90, transparents 0x14085E7A0).
//!
//! The object shadows, drawn after the static lighting (`c_player_view::render`
//! 0x1407EA350), mark their boxes in the same stencil and take the dither off
//! ([`clear_under_shadow_volumes`]), so a faded transparent part draws whole
//! there.
//!
//! [`StencilMode::Halo3`]: crate::rasterizer::rasterizer_stencil_modes::StencilMode::Halo3
//! [`fade_reference`]: crate::rasterizer::rasterizer_stencil_modes::fade_reference

use std::sync::{Arc, LazyLock};

use blam_shade::stage::ShaderStage;

use crate::rasterizer::rasterizer_states::{CompareKey, CullKey, PassState, StencilKey};
use crate::rasterizer::rasterizer_stencil_modes::pattern_stage;
use crate::render::render_frame_ids::StageId;
use crate::render::render_stages::{DrawStage, FrameDesc, StageDesc, StageKind, TargetRef, TargetSet};
use crate::render_methods::render_method_submit::EntryName;

/// The pattern's quads, from stencil bit 0: each one's block size in pixels
/// as a shift, and whether its bit is `x ^ y` or `y` alone.
const PATTERN_PASSES: [(u32, bool); 6] = [(2, false), (2, true), (1, false), (1, true), (0, false), (0, true)];

const PATTERN_WGSL: &str = r#"
fn baboon_stipple_bit(p: vec4<f32>, block: u32, crossed: bool) -> bool {
    let q = vec2<u32>(p.xy) >> vec2<u32>(block);
    let bit = select(q.y, q.x ^ q.y, crossed);
    return (bit & 1u) != 0u;
}

@fragment
fn fs_bit0(@builtin(position) p: vec4<f32>) {
    if !baboon_stipple_bit(p, 2u, false) { discard; }
}

@fragment
fn fs_bit1(@builtin(position) p: vec4<f32>) {
    if !baboon_stipple_bit(p, 2u, true) { discard; }
}

@fragment
fn fs_bit2(@builtin(position) p: vec4<f32>) {
    if !baboon_stipple_bit(p, 1u, false) { discard; }
}

@fragment
fn fs_bit3(@builtin(position) p: vec4<f32>) {
    if !baboon_stipple_bit(p, 1u, true) { discard; }
}

@fragment
fn fs_bit4(@builtin(position) p: vec4<f32>) {
    if !baboon_stipple_bit(p, 0u, false) { discard; }
}

@fragment
fn fs_bit5(@builtin(position) p: vec4<f32>) {
    if !baboon_stipple_bit(p, 0u, true) { discard; }
}
"#;

static PATTERN_SHADERS: LazyLock<[Arc<ShaderStage>; 6]> = LazyLock::new(|| {
    let source: Arc<str> = Arc::from(PATTERN_WGSL);
    std::array::from_fn(|bit| ShaderStage::wgsl("halo3 stipple pattern", source.clone(), &format!("fs_bit{bit}")))
});

/// The fragment stage of each pass, from stencil bit 0, for
/// [`FrameDesc::shaders`].
pub fn pattern_shaders() -> Vec<Arc<ShaderStage>> {
    PATTERN_SHADERS.to_vec()
}

/// `rasterizer_stipple_initialize`: a full-screen stage for each stencil bit
/// of the dither, to stand between the frame's clear and the decorators that
/// open `render_albedo`. Only for a frame that draws a faded part.
pub fn pattern_stages() -> Vec<StageDesc> {
    PATTERN_SHADERS.iter().zip(0..).map(|(shader, bit)| pattern_stage(shader.id(), 1 << bit, 0xFF)).collect()
}

/// The stencil bits a shadow box writes: the dither and the box's own mark.
const VOLUME_BITS: u32 = 0x7F;

/// A shadow box's stencil draw. The material that applies the shadow answers
/// it with its own vertex stage, no fragment stage and
/// [`volume_stencil_state`].
pub const VOLUME_STENCIL: EntryName = EntryName("halo3_shadow_volume_stencil");

/// What the volume modes 2, 3 and 6 (0x14080B2A0) leave together: no bit of
/// `VOLUME_BITS` wherever the box's back faces fall. Mode 2 zeroes them
/// where the face passes the depth test and sets the mark (0x40) alone where
/// it fails; modes 3 and 6 then clear the mark, which only the shadow reads.
pub fn volume_stencil_state() -> PassState {
    let face = wgpu::StencilFaceState {
        compare: wgpu::CompareFunction::Always,
        fail_op: wgpu::StencilOperation::Zero,
        depth_fail_op: wgpu::StencilOperation::Zero,
        pass_op: wgpu::StencilOperation::Zero,
    };
    PassState {
        depth_write: false,
        depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
        stencil: StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask: 0, write_mask: VOLUME_BITS }),
        cull: CullKey::FRONT,
        write_mask: [0; 4],
        ..PassState::default()
    }
}

/// Take the dither off under every shadow box `frame` (a Halo 3 frame, all of
/// its stages in order) draws, before the first is applied. The game does it
/// box by box (`c_lightmap_shadows_view` 0x140829CB0), and nothing between two
/// boxes reads the dither.
///
/// Nothing is added to a frame without the dither, whose low bits are clear
/// everywhere, nor to one that has the stage.
pub fn clear_under_shadow_volumes(frame: &mut FrameDesc) {
    let has = |id: StageId| frame.stages.iter().any(|stage: &StageDesc| stage.id == id);
    if !has(StageId::StipplePattern) || has(StageId::ShadowStencil) {
        return;
    }
    let Some(first) = frame.stages.iter().position(|stage| stage.id == StageId::ShadowApply) else { return };
    // A stage for each apply: the box stands in what that stage lays over its
    // material.
    let boxes: Vec<StageDesc> = frame.stages[first..]
        .iter()
        .filter(|stage| stage.id == StageId::ShadowApply)
        .filter_map(|stage| match &stage.kind {
            StageKind::Draw(apply) => Some(StageDesc {
                targets: TargetSet { depth: Some(TargetRef::Depth), ..TargetSet::default() },
                view: stage.view.clone(),
                scissor: stage.scissor,
                ..StageDesc::draw(
                    StageId::ShadowStencil,
                    DrawStage {
                        select: apply.select,
                        entry: VOLUME_STENCIL,
                        parts: apply.parts.clone(),
                        indices: apply.indices.clone(),
                        overrides: apply.overrides.clone(),
                        ..DrawStage::default()
                    },
                )
            }),
            StageKind::FullScreen(_) | StageKind::Copy { .. } | StageKind::Clear | StageKind::Hook(_) => None,
        })
        .collect();
    frame.stages.splice(first..first, boxes);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::rasterizer_stencil_modes::{HALO3_DITHER_BITS, StencilMode, fade_reference};
    use crate::rasterizer::rasterizer_stipple_reach::stencil_test;
    use crate::render::render_stages::{FullScreenShader, StageView, StippleMode};
    use blam_sim::render::render_view::View;

    /// The stencil the six passes leave on the 8×8 tile of a cleared surface,
    /// by their shaders' rule and their own stages.
    fn tile() -> [u32; 64] {
        let stages = pattern_stages();
        std::array::from_fn(|at| {
            let (x, y) = (at as u32 % 8, at as u32 / 8);
            PATTERN_PASSES.into_iter().zip(&stages).fold(0, |stencil, ((block, crossed), stage)| {
                let (x, y) = (x >> block, y >> block);
                let kept = (if crossed { x ^ y } else { y }) & 1 != 0;
                let write = stage.state.as_ref().unwrap().stencil.state().write_mask;
                if kept { (stencil & !write) | (stage.stencil_reference & write) } else { stencil }
            })
        })
    }

    /// Each fade byte keeps two pixels of the 8×8 tile per level, as ODST's
    /// 0–31 dither does; a whole draw keeps them all. Read-only passes keep
    /// the same pixels.
    #[test]
    fn a_fade_byte_keeps_its_share_of_the_tile() {
        let mode = StencilMode::Halo3.key();
        let lit = StencilKey::new(&wgpu::StencilState { write_mask: 0, ..mode.state() });
        let tile = tile();
        let kept = |stencil: StencilKey, reference: u32| tile.iter().filter(|&&pattern| stencil_test(stencil, reference, pattern)).count();
        for byte in 1..=u8::MAX {
            let share = 2 * (usize::from(byte >> 3) + 1);
            for bits in [0, 0x20] {
                let reference = fade_reference(StippleMode::Halo3, byte, bits).unwrap();
                assert_eq!(kept(mode, reference), share, "byte {byte}, bits {bits}");
                assert_eq!(kept(lit, reference), share, "byte {byte}, bits {bits}, read only");
            }
        }
        assert_eq!(kept(mode, 0x1F), 64);
        assert_eq!(kept(mode, 0), 2, "so byte 0 must be left out, not drawn");
        // A lower byte's pixels are among a higher one's.
        for pattern in tile {
            let level = (0..32).find(|&level| stencil_test(mode, level, pattern)).unwrap();
            assert_eq!(level, pattern & HALO3_DITHER_BITS);
        }
    }

    /// A frame without the dither draws whole parts as one with it does.
    #[test]
    fn a_whole_draw_needs_no_dither() {
        let mode = StencilMode::Halo3.key();
        let whole = fade_reference(StippleMode::Halo3, u8::MAX, 0).unwrap();
        assert!(stencil_test(mode, whole, 0) && tile().iter().all(|&pattern| stencil_test(mode, whole, pattern)));
    }

    /// The shader text and the table agree on every pass.
    #[test]
    fn each_shader_draws_its_table_row() {
        let shaders = pattern_shaders();
        for ((block, crossed), shader) in PATTERN_PASSES.into_iter().zip(&shaders) {
            let entry = shader.entry();
            let body = PATTERN_WGSL.split(&format!("fn {entry}(")).nth(1).unwrap().split('}').next().unwrap();
            assert!(body.contains(&format!("(p, {block}u, {crossed})")), "{entry}: {body}");
        }
        naga::front::wgsl::parse_str(PATTERN_WGSL).expect("the pattern's shaders parse");
    }

    #[test]
    fn each_stage_writes_its_own_bit() {
        let (stages, shaders) = (pattern_stages(), pattern_shaders());
        assert_eq!((stages.len(), shaders.len()), (6, 6));
        for ((stage, shader), bit) in stages.iter().zip(&shaders).zip(0..) {
            assert_eq!(stage.id, StageId::StipplePattern);
            assert_eq!(stage.state.as_ref().unwrap().stencil.state().write_mask, 1 << bit);
            let StageKind::FullScreen(full) = &stage.kind else { panic!("the pattern covers the screen") };
            assert!(matches!(full.shader, FullScreenShader::One(id) if id == shader.id()));
        }
    }

    /// No dither is left under a shadow box, so a part of any fade draws
    /// whole there.
    #[test]
    fn shadow_boxes_take_the_dither_off() {
        let left = volume_stencil_state().stencil.state();
        for face in [left.front, left.back] {
            assert_eq!([face.fail_op, face.depth_fail_op, face.pass_op], [wgpu::StencilOperation::Zero; 3]);
        }
        let reference = fade_reference(StippleMode::Halo3, 8, 0).unwrap();
        let tile = tile();
        let kept = |bits: u32| tile.iter().filter(|&&pattern| stencil_test(StencilMode::Halo3.key(), reference, pattern & bits)).count();
        assert_eq!((kept(u32::MAX), kept(!left.write_mask)), (4, 64));
    }

    /// Every box of the frame is drawn before the first is applied, with its
    /// own stage's view. A frame without a shadow, without the dither or with
    /// the stage already in it stays as it is.
    #[test]
    fn the_boxes_go_before_the_first_apply() {
        use StageId::{ShadowApply, ShadowMap, ShadowStencil, StipplePattern, Transparents};
        let stage = |id| StageDesc::draw(id, DrawStage::default());
        let applied = |at: u32| {
            let view = StageView { view: View::default(), visible: None, viewport: Some([at, 0, 1, 1]) };
            StageDesc { view: Some(Arc::new(view)), scissor: Some([at, 1, 1, 1]), ..stage(ShadowApply) }
        };
        let ids = |frame: &FrameDesc| frame.stages.iter().map(|stage| stage.id).collect::<Vec<_>>();
        let with = |stages: Vec<StageDesc>| FrameDesc { stages, ..FrameDesc::default() };

        let mut frame = with(vec![stage(StipplePattern), stage(ShadowMap), applied(4), stage(ShadowMap), applied(9), stage(Transparents)]);
        clear_under_shadow_volumes(&mut frame);
        let expected = [StipplePattern, ShadowMap, ShadowStencil, ShadowStencil, ShadowApply, ShadowMap, ShadowApply, Transparents];
        assert_eq!(ids(&frame), expected);
        for (volume, at) in frame.stages[2..4].iter().zip([4, 9]) {
            let StageKind::Draw(draw) = &volume.kind else { panic!("a box is drawn") };
            assert_eq!(draw.entry, VOLUME_STENCIL);
            assert_eq!(volume.view.as_ref().unwrap().viewport, Some([at, 0, 1, 1]));
            assert_eq!(volume.scissor, Some([at, 1, 1, 1]));
            assert!(volume.targets.color.is_empty() && !volume.depth_read_only && volume.clear.is_none());
        }
        clear_under_shadow_volumes(&mut frame);
        assert_eq!(ids(&frame), expected, "once");

        for stages in [vec![stage(StipplePattern), stage(Transparents)], vec![stage(ShadowMap), applied(4)]] {
            let mut frame = with(stages);
            let before = ids(&frame);
            clear_under_shadow_volumes(&mut frame);
            assert_eq!(ids(&frame), before);
        }
    }
}
