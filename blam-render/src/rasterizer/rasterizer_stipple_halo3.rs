//! Halo 3's stipple fade: the dither each view lays in the stencil, and the
//! fade byte every structure and object draw tests against it. ODST replaced
//! it with a pre-pass (`rasterizer_stipple_odst`).
//!
//! `rasterizer_stipple_initialize` (halo3_sapien 0x140861210) runs right
//! before `render_albedo`. It clears the stencil, then draws six full-screen
//! quads through `stencil_stipple.hlsl`, each writing one stencil bit where
//! its pattern has it (`PATTERN_PASSES`). Nothing here has touched the
//! stencil since the frame's clear, so the six passes alone are drawn.
//!
//! `rasterizer_stipple_set_fade_byte` (0x1408614F0) then draws a part in
//! stencil mode 16 with the reference `(byte >> 3) + flags`. The mode
//! (0x14080B440) keeps the pixels whose low five bits are at most the
//! reference's, and writes the reference's high three. A structure instance
//! calls it for each part (0x1407F4F00), its transparent parts included
//! (0x1407F59F0), and an object for each context it draws (0x14085DD90,
//! transparents 0x14085E7A0). Byte 0 is not drawn at all: level 0 would still
//! keep two pixels of each 8×8 tile.
//!
//! The object shadows, drawn after the static lighting (`c_player_view::render`
//! 0x1407EA350), mark their boxes in the same stencil and take the dither off
//! ([`clear_under_shadow_volumes`]), so a faded transparent part draws whole
//! there.

use std::sync::{Arc, LazyLock};

use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::rasterizer::rasterizer_states::CompareKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_states::StencilKey;
use crate::render::render_lightmap_shadows::SHADOW_APPLY;
use crate::render::render_stages::FrameDesc;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::StageView;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::TargetSet;
use crate::render::render_visibility::VisibleSet;
use crate::render_methods::render_method_submit::EntryName;

/// The stencil bits mode 16 tests: the dither, against the fade.
const DITHER_BITS: u32 = 0x1F;
/// The stencil bits mode 16 writes: what drew the pixel.
pub const FLAG_BITS: u32 = 0xE0;

/// The pattern's quads, from stencil bit 0: each one's block size in pixels
/// as a shift, and whether its bit is `x ^ y` or `y` alone.
const PATTERN_PASSES: [(u32, bool); 6] = [(2, false), (2, true), (1, false), (1, true), (0, false), (0, true)];

/// The name of each of the pattern's stages.
pub const PATTERN_STAGE: &str = "halo3 stipple pattern";
/// The stage the pattern follows: it clears the depth and stencil.
const PATTERN_AFTER: &str = "halo3 clear";

/// Mode 16 (`_stencil_mode_object_rendering`).
pub fn object_rendering_stencil() -> StencilKey {
    let face = wgpu::StencilFaceState {
        compare: wgpu::CompareFunction::GreaterEqual,
        fail_op: wgpu::StencilOperation::Keep,
        depth_fail_op: wgpu::StencilOperation::Keep,
        pass_op: wgpu::StencilOperation::Replace,
    };
    StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask: DITHER_BITS, write_mask: FLAG_BITS })
}

/// Whether a draw under `stencil` tests its fade: mode 16, also where a
/// read-only attachment turned its writes off.
pub(crate) fn tests_fade(stencil: StencilKey) -> bool {
    let state = stencil.state();
    state.front.compare == wgpu::CompareFunction::GreaterEqual && state.read_mask == DITHER_BITS
}

/// The reference `set_fade_byte` draws `byte` with, over `flags`' high bits.
pub const fn fade_value(byte: u8, flags: u32) -> u32 {
    (flags & FLAG_BITS) | (byte >> 3) as u32
}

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

static PATTERN_SOURCE: LazyLock<Arc<str>> = LazyLock::new(|| Arc::from(PATTERN_WGSL));

/// Each pass's fragment stage, from stencil bit 0.
fn pattern_shaders() -> Vec<ShaderStage> {
    (0..PATTERN_PASSES.len())
        .map(|bit| ShaderStage { label: PATTERN_STAGE, source: StageSource::Wgsl(PATTERN_SOURCE.clone()), entry: format!("fs_bit{bit}") })
        .collect()
}

/// A pattern pass writing stencil `bit`: no colour, depth neither tested
/// nor written.
fn pattern_state(bit: u32) -> PassState {
    let face = wgpu::StencilFaceState {
        compare: wgpu::CompareFunction::Always,
        fail_op: wgpu::StencilOperation::Keep,
        depth_fail_op: wgpu::StencilOperation::Keep,
        pass_op: wgpu::StencilOperation::Replace,
    };
    PassState {
        depth_write: false,
        depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
        stencil: StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask: 0, write_mask: 1 << bit }),
        cull: CullKey::NONE,
        write_mask: [0; 4],
        ..PassState::default()
    }
}

/// `rasterizer_stipple_initialize` put into `frame` (a Halo 3 level frame)
/// after its clear, before the decorators that open `render_albedo`.
pub fn insert_pattern(frame: &mut FrameDesc) {
    let Some(clear) = frame.stages.iter().position(|stage| stage.name == PATTERN_AFTER) else { return };
    let shaders = pattern_shaders();
    let stages: Vec<StageDesc> = shaders
        .iter()
        .zip(0..)
        .map(|(shader, bit)| StageDesc {
            name: PATTERN_STAGE,
            kind: StageKind::FullScreen(shader.id()),
            targets: TargetSet { color: Vec::new(), depth: Some(TargetRef::Depth), inputs: Vec::new() },
            state_override: Some(pattern_state(bit)),
            stencil_reference: 0xFF,
            ..StageDesc::default()
        })
        .collect();
    frame.stages.splice(clear + 1..clear + 1, stages);
    frame.shaders.extend(shaders);
}

/// The stencil bits a shadow box writes: the dither and the box's own mark.
const VOLUME_BITS: u32 = 0x7F;

/// A shadow box's stencil draw (`ShadowApplyMaterial`).
pub const VOLUME_STENCIL: EntryName = EntryName("halo3_shadow_volume_stencil");
/// The name of its stage.
pub const VOLUME_STAGE: &str = "halo3 shadow volume stencil";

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

/// Take the dither off under every shadow box `frame` (a Halo 3 level frame)
/// draws, before the first is applied. The game does it box by box
/// (`c_lightmap_shadows_view` 0x140829CB0), and nothing between two boxes
/// reads the dither.
pub fn clear_under_shadow_volumes(frame: &mut FrameDesc) {
    let Some(first) = frame.stages.iter().position(|stage| stage.entry == SHADOW_APPLY) else { return };
    let Some(own) = &frame.stages[first].view else { return };
    let boxes = frame.stages.iter().filter(|stage| stage.entry == SHADOW_APPLY).filter_map(|stage| stage.view.as_ref()?.visible.as_ref());
    let instances = boxes.flat_map(|visible| visible.instances.iter().copied()).collect();
    let stage = StageDesc {
        name: VOLUME_STAGE,
        kind: StageKind::Draw,
        targets: TargetSet { color: Vec::new(), depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: frame.stages[first].select,
        entry: VOLUME_STENCIL,
        view: Some(Arc::new(StageView { view: own.view, visible: Some(VisibleSet { instances, objects: Vec::new() }), viewport: own.viewport })),
        ..StageDesc::default()
    };
    frame.stages.insert(first, stage);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::rasterizer_stipple_reach::stencil_test;
    use crate::render::render::read_only_state;

    /// The stencil the six passes leave at pixel `(x, y)` of a cleared
    /// surface, by their shaders' rule and their own states.
    fn pattern(x: u32, y: u32) -> u32 {
        PATTERN_PASSES.into_iter().zip(0..).fold(0, |stencil, ((block, crossed), bit)| {
            let (x, y) = (x >> block, y >> block);
            let kept = (if crossed { x ^ y } else { y }) & 1 != 0;
            let write = pattern_state(bit).stencil.state().write_mask;
            if kept { (stencil & !write) | (0xFF & write) } else { stencil }
        })
    }

    /// Each fade byte keeps two pixels of the 8×8 tile per level, as ODST's
    /// 0–31 dither does; a whole draw keeps them all. Read-only passes keep
    /// the same pixels.
    #[test]
    fn a_fade_byte_keeps_its_share_of_the_tile() {
        let mode = object_rendering_stencil();
        let lit = read_only_state(PassState { stencil: mode, ..PassState::default() }).stencil;
        assert!(tests_fade(mode) && tests_fade(lit) && lit != mode);
        assert_eq!(lit.state().write_mask, 0);
        let kept = |stencil: StencilKey, byte: u8, flags: u32| {
            (0..64).filter(|at| stencil_test(stencil, fade_value(byte, flags), pattern(at % 8, at / 8))).count()
        };
        for byte in 0..=u8::MAX {
            let share = 2 * (usize::from(byte >> 3) + 1);
            assert_eq!(kept(mode, byte, 0), share, "byte {byte}");
            assert_eq!(kept(lit, byte, 0x20), share, "byte {byte} of an object");
        }
        assert_eq!(kept(mode, u8::MAX, 0), 64);
        assert_eq!(kept(mode, 0, 0), 2, "so byte 0 must be left out, not drawn");
        // A lower byte's pixels are among a higher one's.
        for at in 0..64 {
            let level = (0..32).find(|&level| stencil_test(mode, level, pattern(at % 8, at / 8))).unwrap();
            assert_eq!(level, pattern(at % 8, at / 8) & DITHER_BITS);
        }
    }

    #[test]
    fn the_reference_holds_the_fade_and_the_flags_apart() {
        assert_eq!(fade_value(255, 0), 0x1F);
        assert_eq!(fade_value(255, 0x20), 0x3F);
        assert_eq!(fade_value(127, 0x3F), 0x2F, "a whole draw's level gives way to the byte's");
        assert_eq!([7, 8, 254].map(|byte| fade_value(byte, 0)), [0, 1, 31]);
        for stencil in [StencilKey::NONE, pattern_state(0).stencil] {
            assert!(!tests_fade(stencil));
        }
    }

    /// The shader text and the table agree on every pass.
    #[test]
    fn each_shader_draws_its_table_row() {
        let shaders = pattern_shaders();
        for ((block, crossed), bit) in PATTERN_PASSES.into_iter().zip(0..) {
            let entry = &shaders[bit].entry;
            let body = PATTERN_WGSL.split(&format!("fn {entry}(")).nth(1).unwrap().split('}').next().unwrap();
            assert!(body.contains(&format!("(p, {block}u, {crossed})")), "{entry}: {body}");
        }
        naga::front::wgsl::parse_str(PATTERN_WGSL).expect("the pattern's shaders parse");
    }

    #[test]
    fn the_pattern_follows_the_clear() {
        let stage = |name| StageDesc { name, ..StageDesc::default() };
        let mut frame = FrameDesc { stages: vec![stage(PATTERN_AFTER), stage("halo3 decorators"), stage("halo3 albedo")], ..FrameDesc::default() };
        insert_pattern(&mut frame);
        let names: Vec<&str> = frame.stages.iter().map(|stage| stage.name).collect();
        assert_eq!(names[0], PATTERN_AFTER);
        assert_eq!(names[1..7], [PATTERN_STAGE; 6]);
        assert_eq!(names[7..], ["halo3 decorators", "halo3 albedo"]);
        for (stage, bit) in frame.stages[1..7].iter().zip(0..) {
            let state = stage.state_override.as_ref().unwrap();
            assert_eq!(state.stencil.state().write_mask, 1 << bit);
            assert!(!state.depth_write && stage.targets.color.is_empty() && stage.clear.is_none());
            assert!(matches!(stage.kind, StageKind::FullScreen(id) if id == frame.shaders[bit as usize].id()));
        }
        // A frame with no Halo 3 clear is left as it is.
        let mut other = FrameDesc { stages: vec![stage("another clear")], ..FrameDesc::default() };
        insert_pattern(&mut other);
        assert_eq!((other.stages.len(), other.shaders.len()), (1, 0));
    }

    /// No dither is left under a shadow box, so a part of any fade draws
    /// whole there. One stage draws every box of the frame, before the first
    /// is applied; a frame with no shadow has none.
    #[test]
    fn shadow_boxes_take_the_dither_off() {
        let left = volume_stencil_state().stencil.state();
        for face in [left.front, left.back] {
            assert_eq!([face.fail_op, face.depth_fail_op, face.pass_op], [wgpu::StencilOperation::Zero; 3]);
        }
        let kept = |under: bool| {
            let stencil = |at: u32| pattern(at % 8, at / 8) & if under { !left.write_mask } else { u32::MAX };
            (0..64).filter(|&at| stencil_test(object_rendering_stencil(), fade_value(8, 0), stencil(at))).count()
        };
        assert_eq!((kept(false), kept(true)), (4, 64));

        let stage = |name| StageDesc { name, ..StageDesc::default() };
        let applied = |instance| {
            let visible = Some(VisibleSet { instances: vec![(instance, 1.0)], objects: Vec::new() });
            StageDesc { entry: SHADOW_APPLY, view: Some(Arc::new(StageView { view: Default::default(), visible, viewport: None })), ..stage("apply") }
        };
        let mut frame = FrameDesc { stages: vec![stage("generate"), applied(4), stage("generate"), applied(9), stage("transparents")], ..FrameDesc::default() };
        clear_under_shadow_volumes(&mut frame);
        let names: Vec<&str> = frame.stages.iter().map(|stage| stage.name).collect();
        assert_eq!(names, ["generate", VOLUME_STAGE, "apply", "generate", "apply", "transparents"]);
        let volumes = &frame.stages[1];
        assert_eq!(volumes.entry, VOLUME_STENCIL);
        assert_eq!(volumes.view.as_ref().unwrap().visible.as_ref().unwrap().instances, [(4, 1.0), (9, 1.0)]);
        assert!(volumes.targets.color.is_empty() && !volumes.depth_read_only && volumes.clear.is_none());

        let mut unshadowed = FrameDesc { stages: vec![stage("transparents")], ..FrameDesc::default() };
        clear_under_shadow_volumes(&mut unshadowed);
        assert_eq!(unshadowed.stages.len(), 1);
    }
}
