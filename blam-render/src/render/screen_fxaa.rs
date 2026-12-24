//! The smoothing of edges (FXAA 3.11), the last pass over a level's picture
//! before ODST's vision mode and the screen blur.
//!
//! Halo 3, ODST and Reach use preset 12. Halo 4 and Halo 2 Anniversary use the
//! kit's console variant (explicit shader 212, technique 0).
//!
//! It finds edges by the alpha of the picture, in which the composite left the
//! picture's brightness, and leaves an alpha of 1.

use std::sync::Arc;

use blam_shade::shader_library::engine_shaders::{EngineShaderId, HALO4_FXAA, REACH_FXAA};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_view::View;

use crate::main::preview_load::{LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_render_targets::LDR_FORMAT;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::PassState;
use crate::render::picture_rules::FxaaSource;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_game_frame::{FrameGame, StageList};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{ClearValues, DrawOverrides, StageDesc, TargetDesc, TargetRef, TargetSet, TextureSlot};
use crate::render::screen_postprocess::{ScreenPass, ScreenQuad, corner_layout, corner_mesh, screen_state, turned_copy_pass};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{DrawContext, EntryName, MaterialTexture};
use crate::render_methods::shader_pass::{DrawSlots, ShaderPass, texture_index};

/// The picture as the smoothing reads it.
const SOURCE: TargetRef = TargetRef::Frame(TargetId::Composited);

const SMOOTHING: EntryName = EntryName("fxaa");

/// Reads the picture and writes it again, smoothed.
#[derive(Debug)]
pub struct FxaaPass {
    turned: ScreenPass,
    quad: ScreenQuad,
    picture_slot: TextureSlot,
}

impl FxaaPass {
    pub(crate) fn rebase(&mut self, at: SceneBase) {
        self.quad.rebase(at);
    }

    /// `None` if the level's throttles forbid it, and with a note if the kit's
    /// shader is of no use.
    pub(crate) fn load(cx: &LoadCx<'_>, sink: &mut SceneSink, source: FxaaSource) -> Result<Option<Self>, LoadError> {
        if cx.level.is_some_and(|level| level.throttles.set.flags.disable_fxaa) {
            return Ok(None);
        }
        let materials = cx.materials()?;
        let pass = match source {
            FxaaSource::Engine(shader) => kit_pass(materials, shader),
            FxaaSource::Halo4 => halo4_pass(materials),
        };
        let pass = match pass {
            Ok(pass) => pass,
            Err(why) => {
                cx.note(format!("the picture's edges are not smoothed: {why}"));
                return Ok(None);
            }
        };
        let Some([picture]) = pass.interface().map(|interface| interface.textures.as_slice()) else {
            cx.note("the FXAA program must read one picture");
            return Ok(None);
        };
        let picture_slot = TextureSlot::Index(texture_index(picture));
        let turned = turned_copy_pass();
        cx.sink.stage(turned.stage());
        Ok(Some(Self { turned, quad: ScreenQuad::on(sink, SMOOTHING, pass, corner_mesh), picture_slot }))
    }

    /// `TargetId::Composited`, the picture before the smoothing.
    pub(crate) fn targets(&self, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::full(TargetId::Composited, LDR_FORMAT));
    }

    pub(crate) fn stages<G: FrameGame>(&self, view: &View, slot: G::Slot, out: &mut StageList<G>) {
        out.push(slot, self.turned.draw(StageId::Fxaa, &[TargetRef::Ldr], SOURCE, &[]));
        let targets = TargetSet { color: vec![TargetRef::Ldr], depth: None, inputs: Vec::new() };
        let picture = MaterialTexture::frame(SOURCE, SamplerState::bilinear_clamp());
        let overrides = DrawOverrides { textures: vec![(None, self.picture_slot, picture)], ..DrawOverrides::default() };
        let smoothed = self.quad.draw(StageId::Fxaa, view, targets, &[SOURCE], overrides);
        // Luma has served its purpose. The pass replaces RGB and leaves opacity.
        let clear = ClearValues { color: Some([0.0, 0.0, 0.0, 1.0]), ..ClearValues::default() };
        out.push(slot, StageDesc { clear: Some(clear), ..smoothed });
    }
}

fn kit_pass(cx: &MaterialBuild<'_>, shader: EngineShaderId) -> Result<Arc<ShaderPass>, String> {
    // Halo 3's and ODST's name of the size of a pixel, then Reach's.
    let names: &'static [&'static str] = if shader == REACH_FXAA { &["pixel_size"] } else { &["ps_postprocess_pixel_size"] };
    ShaderPass::engine(cx, shader, 0)?
        .entry(SMOOTHING)
        .layout(corner_layout().id())
        .state(PassState { write_mask: [wgpu::ColorWrites::COLOR.bits() as u8, 0, 0, 0], ..screen_state() })
        .draw_values(
            names,
            Arc::new(|draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>| {
                let [width, height] = draw.view.size.map(|side| 1.0 / side.max(1) as f32);
                slots.set(0, UniformValue::Vec4([width, height, 0.0, 0.0]));
            }),
        )
        .build()
}

fn halo4_pass(cx: &MaterialBuild<'_>) -> Result<Arc<ShaderPass>, String> {
    ShaderPass::engine(cx, HALO4_FXAA, 0)?
        .entry(SMOOTHING)
        .layout(corner_layout().id())
        .state(PassState { write_mask: [wgpu::ColorWrites::COLOR.bits() as u8, 0, 0, 0], ..screen_state() })
        .value("g_externMathValues", UniformValue::Vec4([1.0, -1.0, 0.25, -0.25]))
        .draw_values(
            &["g_innerTapOffsets", "g_outerTapOffsetsOpt"],
            Arc::new(|draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>| {
                // Halo 4 0x1408BCEB9 / 0x1408BCECD: inner taps are half a
                // texel either way; the outer interval is eight texels wide.
                let [x, y] = draw.view.size.map(|side| 1.0 / side.max(1) as f32);
                slots.set(0, UniformValue::Vec4([0.5 * x, 0.5 * y, -0.5 * x, -0.5 * y]));
                slots.set(1, UniformValue::Vec4([8.0 * x, 8.0 * y, -4.0 * x, -4.0 * y]));
            }),
        )
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_frame_slots::Halo4Slot;
    use crate::render::render_stages::Read;
    use crate::render::views::game_views::Halo4Game;

    /// It reads what the picture was, from a second surface, and the picture is
    /// where it was.
    #[test]
    fn the_smoothed_picture_replaces_the_picture() {
        let mut list = StageList::<Halo4Game>::new();
        FxaaPass { turned: turned_copy_pass(), quad: ScreenQuad::placed(0, SMOOTHING), picture_slot: TextureSlot::Index(0) }
            .stages(&View::default(), Halo4Slot::AntiAliasing, &mut list);
        let stages = list.finish();
        assert_eq!(stages.len(), 2);
        assert_eq!(stages[0].targets.inputs, [TargetRef::Ldr]);
        assert_eq!(stages[0].targets.color, [SOURCE]);
        assert_eq!(stages[1].reads, [(SOURCE, Read::Material)]);
        assert_eq!(stages[1].targets.color, [TargetRef::Ldr]);
    }

    /// The kit's own FXAA of Halo 4 and H2A (console FXAA 3.11) on a level
    /// finds its edges by the brightness the composite left in alpha, not by
    /// colour: a pixel whose alpha round it is flat keeps its colour, whatever
    /// colour edges are there, and pixels on a strong alpha edge change.
    /// Opacity comes out 1. A level whose throttles turn the smoothing off is
    /// passed over; one of them must smooth.
    #[test]
    fn the_kits_fxaa_reads_its_edges_from_the_composites_alpha() {
        use blam_sim::game::game_rules::GameRules;
        use blam_tags::game::GameId;

        use crate::harness::world_shot::WorldShot;

        const SIZE: [u32; 2] = [192, 108];
        let (w, h) = (SIZE[0] as usize, SIZE[1] as usize);
        let (mut loaded, mut smoothed) = (0, 0);
        for (game, scenario) in [
            (GameId::Halo4, r"levels\multi\z11_valhalla\z11_valhalla"),
            (GameId::Halo2Amp, r"levels\sway\ca_zanzibar\ca_zanzibar"),
        ] {
            let Some(mut shot) = WorldShot::level(game, scenario, None) else { continue };
            loaded += 1;
            let input = shot.input(shot.opening_camera().view(GameRules::of(Some(game)).camera, SIZE));
            if !shot.frame(&input).stages.stages.iter().any(|stage| stage.id == StageId::Fxaa) {
                eprintln!("{scenario}: its throttles leave the picture unsmoothed");
                continue;
            }
            smoothed += 1;
            // What the smoothing reads: the composite, its rows turned.
            let source = shot.target(&input, TargetId::Composited);
            let picture = shot.draw(&input);
            assert!(picture.stats.errors.is_empty(), "{scenario}: {:?}", picture.stats.errors);
            assert_eq!(picture.size, SIZE);
            assert_eq!(source.len(), w * h * 4);
            let byte = |value: f32| (value * 255.0).round() as i32;
            let before = |x: usize, y: usize| -> [i32; 4] {
                let at = ((h - 1 - y) * w + x) * 4;
                std::array::from_fn(|channel| byte(source[at + channel]))
            };
            let after = |x: usize, y: usize| -> [i32; 4] {
                let at = (y * w + x) * 4;
                std::array::from_fn(|channel| i32::from(picture.ldr[at + channel]))
            };
            let (mut flat, mut colour_edges, mut moved) = (0, 0, 0);
            for y in 1..h - 1 {
                for x in 1..w - 1 {
                    let (mut lo, mut hi) = (255, 0);
                    let (mut rgb_lo, mut rgb_hi) = ([255; 3], [0; 3]);
                    for dy in 0..3 {
                        for dx in 0..3 {
                            let texel = before(x + dx - 1, y + dy - 1);
                            lo = texel[3].min(lo);
                            hi = texel[3].max(hi);
                            for channel in 0..3 {
                                rgb_lo[channel] = texel[channel].min(rgb_lo[channel]);
                                rgb_hi[channel] = texel[channel].max(rgb_hi[channel]);
                            }
                        }
                    }
                    let (was, now) = (before(x, y), after(x, y));
                    assert_eq!(now[3], 255, "{scenario}: ({x}, {y}) is not opaque");
                    let changed = (0..3).any(|channel| (now[channel] - was[channel]).abs() > 1);
                    // Two steps of 255 stay under any edge threshold FXAA has.
                    if hi - lo <= 2 {
                        flat += 1;
                        colour_edges += usize::from((0..3).any(|channel| rgb_hi[channel] - rgb_lo[channel] >= 32));
                        assert!(!changed, "{scenario}: ({x}, {y}) has flat alpha {lo}..{hi} and went from {was:?} to {now:?}");
                    } else if hi - lo >= 64 && changed {
                        moved += 1;
                    }
                }
            }
            eprintln!("{scenario}: {flat} flat pixels ({colour_edges} by a colour edge), {moved} moved on alpha edges");
            assert!(flat > 0, "{scenario}: no pixel has flat alpha");
            assert!(moved > 0, "{scenario}: no pixel on an alpha edge was smoothed");
        }
        assert!(loaded == 0 || smoothed > 0, "no level of the kits smooths its picture");
    }
}
