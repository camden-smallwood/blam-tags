//! Halo CE's camera-relative fog screen, drawn after sorted transparents.
//! Sapien `0x628F80` redraws eligible geometry against retained or cleared
//! depth, then `0x62ADB0` composites with the redraw's coverage: the kit's
//! `fog_screen.psh` on the quad of `convolution.vsh`. The game keeps the
//! coverage in the picture's own alpha, we in a target, so the fog is multiplied
//! by it there and then added to the picture. That addition reads the target
//! through the kit's `color_correction.psh`, whose `c.x` of 0 leaves a color
//! as it is.

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_shade::link_dx9::VERTEX_BANK;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_fog_halo1::{fog_screen_active, fog_screen_eye_density};
use blam_sim::render::render_fog_screen_halo1::FogScreenFrame;
use blam_sim::render::render_view::{View, ViewFrame, view_frame_of};
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_sim::scenario::scenario_level_assembly::LevelAssembly;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::math::real_math::{dot, minus};

use crate::cache::texture_table::TextureTable;
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_render_targets::{DEPTH_CLEAR, LDR_FORMAT};
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::{Filter, PassState, SamplerState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo1Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::DrawableTags;
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::PartKind;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{ClearValues, DrawOrder, DrawOverrides, DrawStage, PassFilter, Select, StageDesc, StageKind, StageView, TargetDesc, TargetRef, TargetSet, ViewIndices};
use crate::render::render_visibility::VisibleSet;
use crate::render::screen_postprocess::ScreenQuad;
use crate::render::screen_postprocess_halo1::{PIXEL_BANK, WHOLE_SCREEN, built, convolution_rows, kit_pass, over_state, placed, screen_rows};
use crate::render::views::game_views::{Halo1Game, Halo1View, Halo1ViewState};
use crate::render::views::render_player_view_halo1::matching_parts;
use crate::render_methods::render_method_submit::{EntryName, MaterialTexture, VertexKind};
use crate::render_methods::render_method_submit_halo1::{FOG_SCREEN_COVERAGE, FOG_SCREEN_DEPTH};

const ENTRY: EntryName = EntryName("ce fog screen");
const FOG_DEPTH: TargetRef = TargetRef::Frame(TargetId::CeFogScreenDepth);
const FOG_COVERAGE: TargetRef = TargetRef::Frame(TargetId::CeFogScreenCoverage);
const FOG_FILE: &str = "shaders\\psh\\fog_screen.psh";
const COPY_FILE: &str = "shaders\\psh\\color_correction.psh";
const ADD: EntryName = EntryName("ce fog screen, added");
const PAGE_NAMES: [&str; 4] = ["s0", "s1", "s2", "s3"];
const DRAW_FIELDS: &[&str] = &[VERTEX_BANK, PIXEL_BANK, "s0", "s1", "s2", "s3"];

/// `convolution.vsh`'s coordinates. The game's quad has its position in place of
/// a texture coordinate, x and y from -1 to 1 with y up; ours has 0 to 1 down
/// from the top, so the rows take the one from the other.
fn fog_vertex_rows(frame: &FogScreenFrame) -> [[f32; 4]; 8] {
    let from_corner = |[x, y, z, w]: [f32; 4]| [2.0 * x, -2.0 * y, z, w - x + y];
    convolution_rows(std::array::from_fn(|layer| [frame.xform_x[layer], frame.xform_y[layer]].map(from_corner)))
}

/// The pixel shader's registers: `constant_color0[2]` (c0, c1) weighs layers 0
/// and 2, `constant_color1[2]` (c2, c3) layers 1 and 3, and c4 is
/// `planar_color`. A layer the fog does not have weighs nothing.
fn fog_constants(frame: &FogScreenFrame) -> [[f32; 4]; 5] {
    let mut rows = [[0.0; 4]; 5];
    for (register, &[r, g, b]) in [0, 2, 1, 3].into_iter().zip(frame.weights.iter().take(frame.layers)) {
        rows[register] = [r, g, b, 0.0];
    }
    let [r, g, b] = frame.color;
    rows[4] = [r, g, b, 1.0];
    rows
}

/// How the fog goes onto a target (`0x62ADB0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Composite {
    /// Over the picture, which shows through by the shader's alpha.
    Picture,
    /// After a redraw, the first half: the color into the coverage target, times
    /// one minus the coverage in its alpha (the game's `INVDESTALPHA`, whose
    /// destination alpha this target holds).
    Uncovered,
    /// The second half: that color added to the picture (the game's `ONE`).
    Added,
}

fn composite_state(composite: Composite) -> PassState {
    use wgpu::BlendFactor::{One, OneMinusDstAlpha, SrcAlpha, Zero};
    let (src_factor, dst_factor) = match composite {
        Composite::Picture => (One, SrcAlpha),
        Composite::Uncovered => (OneMinusDstAlpha, Zero),
        Composite::Added => (One, One),
    };
    let color = wgpu::BlendComponent { src_factor, dst_factor, operation: wgpu::BlendOperation::Add };
    PassState {
        blend: [BlendKey::new(Some(wgpu::BlendState { color, alpha: wgpu::BlendComponent::REPLACE })); 4],
        write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4],
        ..over_state()
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Redraw {
    environment: bool,
    models: bool,
    clear_depth: bool,
}

impl Redraw {
    fn of(frame: &FogScreenFrame, has_models: bool, water: bool) -> Self {
        let environment = !frame.equal_densities && !frame.no_environment_multipass;
        let models = !frame.equal_densities && !frame.no_model_multipass && has_models;
        let clear_depth = (environment || models)
            && (frame.no_environment_multipass || (frame.no_model_multipass && has_models) || water);
        Self { environment, models, clear_depth }
    }

    fn multipass(&self) -> bool {
        self.environment || self.models
    }
}

fn model_in_ramp(camera: ViewFrame, center: [f32; 3], far: f32) -> bool {
    dot(minus(center, camera.eye), camera.forward) < far
}

fn model_groups(cx: &FrameContext<'_>, far: f32, warm: bool) -> VisibleSet {
    let camera = view_frame_of(&cx.input.view);
    let mut instances = Vec::new();
    let mut selected = Vec::new();
    // Collect in the CE view's submission order, before material/state sorting.
    for &(slot, fade) in &cx.visible.set.instances {
        let row = cx.world.instance(slot);
        if !row.tags.intersects(DrawableTags::OBJECT) || row.tags.intersects(DrawableTags::SKY) {
            continue;
        }
        if !warm && !model_in_ramp(camera, cx.world.sphere(slot).center, far) {
            continue;
        }
        let parts = matching_parts(cx.world, cx.visible, slot, |part| {
            part.kind == PartKind::Opaque
                && cx.world.material(part.material).passes.pass(FOG_SCREEN_DEPTH, VertexKind::Skinned).is_some()
        });
        if !parts.is_empty() {
            instances.push((slot, fade));
            selected.push((slot, Arc::from(parts)));
        }
    }
    selected.sort_unstable_by_key(|(slot, _)| *slot);
    VisibleSet::new(instances, selected)
}

pub struct CeFogScreen {
    assembly: Arc<LevelAssembly>,
    maps: Arc<[Vec<MaterialTexture>]>,
    quads: Option<FogQuads>,
}

#[derive(Clone, Copy)]
struct FogQuads {
    fog: ScreenQuad,
    /// Adds the coverage target's color.
    add: ScreenQuad,
}

impl CeFogScreen {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(level) = cx.level else { return Ok(None) };
        let Some(assembly) = level.assembly.halo1() else { return Ok(None) };
        let textures = cx.materials()?.textures;
        let wrap = SamplerState { address: [wgpu::AddressMode::Repeat; 3], filter: Filter::Trilinear, ..SamplerState::LINEAR_CLAMP };
        let maps: Arc<[Vec<MaterialTexture>]> = assembly.fogs.iter().map(|fog| {
            let Some(map) = fog.screen.map.as_ref().filter(|_| fog.screen.layer_count > 0) else { return Vec::new() };
            let Some(header) = cx.tags.noted(cx.tags.runtime::<BitmapHeader>(map, &())) else { return Vec::new() };
            let Some(key) = cx.tags.noted(cx.tags.key(map)) else { return Vec::new() };
            let source = BitmapUse::Tag(key);
            (0..header.images.len()).filter_map(|page| textures.get(cx.tags, &source, page as u32, TextureKind::D2, wrap)).collect()
        }).collect();
        if maps.iter().all(Vec::is_empty) {
            return Ok(Some(Self { assembly: Arc::clone(&level.assembly), maps, quads: None }));
        }
        let black = TextureTable::constant(TextureKind::D2, [0, 0, 0, 255], wrap);
        let without = |maps| Ok(Some(Self { assembly: Arc::clone(&level.assembly), maps, quads: None }));
        let Some(mut pass) = kit_pass(cx, "convolution.vsh", FOG_FILE, "main")? else { return without(maps) };
        let Some(add) = kit_pass(cx, "screen.vsh", COPY_FILE, "main")? else { return without(maps) };
        for name in PAGE_NAMES {
            pass = pass.texture(name, black.clone());
        }
        let pages = Arc::clone(&maps);
        let pass = pass.entry(ENTRY).state(composite_state(Composite::Picture)).draw_values(DRAW_FIELDS, Arc::new(move |draw, slots| {
            let Some(frame) = draw.frame.game.halo1().and_then(|view| view.weather.fog_screen.as_ref()) else { return };
            slots.set(0, UniformValue::Rows(&fog_vertex_rows(frame)));
            slots.set(1, UniformValue::Rows(&fog_constants(frame)));
            for layer in 0..frame.layers {
                if let Some(page) = pages.get(frame.map_index).and_then(|maps| maps.get(frame.bitmaps[layer])) {
                    slots.texture(2 + layer, page.clone());
                }
            }
        }));
        let add = add
            .entry(ADD)
            .state(composite_state(Composite::Added))
            .texture("s0", MaterialTexture::frame(FOG_COVERAGE, SamplerState::point_clamp()))
            .value(VERTEX_BANK, UniformValue::Rows(&screen_rows(WHOLE_SCREEN, 0.0)));
        let (Some(pass), Some(add)) = (built(cx, pass), built(cx, add)) else { return without(maps) };
        let quads = FogQuads {
            fog: placed(sink, ENTRY, Layer::Fog, pass, false),
            add: placed(sink, ADD, Layer::Fog, add, true),
        };
        Ok(Some(Self { assembly: Arc::clone(&level.assembly), maps, quads: Some(quads) }))
    }

    /// The fog onto `to`: the picture, or the coverage target after a redraw.
    fn draw(view: &View, quad: ScreenQuad, composite: Composite) -> StageDesc {
        let (to, reads) = match composite {
            Composite::Picture => (TargetRef::Ldr, &[][..]),
            Composite::Uncovered => (FOG_COVERAGE, &[][..]),
            Composite::Added => (TargetRef::Ldr, &[FOG_COVERAGE][..]),
        };
        let targets = TargetSet { color: vec![to], ..TargetSet::default() };
        let mut stage = quad.draw(StageId::FogScreen, view, targets, reads, DrawOverrides::default());
        if let StageKind::Draw(draw) = &mut stage.kind {
            draw.state_override = Some(composite_state(composite));
        }
        stage
    }

    fn stages_of(cx: &FrameContext<'_>, quads: FogQuads, warm: bool, out: &mut StageList<Halo1Game>) {
        let Some(view) = cx.game.halo1() else { return };
        let frame = view.weather.fog_screen.as_ref();
        if !warm && frame.is_none() {
            return;
        }
        let objects = if warm || cx.input.layers.shown(Layer::Objects) {
            model_groups(cx, frame.map_or(0.0, |fog| fog.gradient[1]), warm)
        } else {
            VisibleSet::default()
        };
        let structure = view.surfaces.as_ref().filter(|_| warm || cx.input.layers.shown(Layer::Structure));
        let water = structure.is_some_and(|runs| runs.water) && cx.input.layers.shown(Layer::Water);
        let redraw = if warm {
            Redraw { environment: true, models: true, clear_depth: false }
        } else if let Some(frame) = frame {
            Redraw::of(frame, !objects.instances.is_empty(), water)
        } else {
            return;
        };
        let multipass = redraw.multipass();
        let mut push = |stage| out.push(Halo1Slot::FogScreen, stage);
        if multipass {
            // Sapien mutates scene depth here. Keep that work in the fog
            // target so later modern stages still see the picture's depth.
            if redraw.clear_depth {
                push(StageDesc {
                    targets: TargetSet { depth: Some(FOG_DEPTH), ..TargetSet::default() },
                    clear: Some(ClearValues { depth: Some(DEPTH_CLEAR), ..ClearValues::default() }),
                    ..StageDesc::clear(StageId::CeFogScreenDepth)
                });
            } else {
                push(StageDesc::copy(StageId::CeFogScreenDepth, TargetRef::Depth, FOG_DEPTH));
            }
            push(StageDesc {
                targets: TargetSet { color: vec![FOG_COVERAGE], ..TargetSet::default() },
                clear: Some(ClearValues { color: Some([0.0; 4]), ..ClearValues::default() }),
                ..StageDesc::clear(StageId::CeFogScreenCoverage)
            });
        }
        let models = redraw.models.then(|| Arc::new(StageView { view: cx.input.view, visible: Some(objects), viewport: None }));
        let surfaces = structure.filter(|_| redraw.environment).map(|runs| runs.indices(FOG_SCREEN_DEPTH));
        for (id, entry) in [
            (StageId::CeFogScreenDepth, FOG_SCREEN_DEPTH),
            (StageId::CeFogScreenCoverage, FOG_SCREEN_COVERAGE),
        ] {
            if let Some(models) = &models {
                push(Self::redraw(id, entry, DrawableTags::OBJECT, Some(Arc::clone(models)), None));
            }
            if let Some(indices) = &surfaces {
                push(Self::redraw(id, entry, DrawableTags::STRUCTURE, None, Some(Arc::clone(indices))));
            }
        }
        // Sapien 0x505690 calls 0x62ADB0 for both local passes. Without a
        // geometry redraw both calls use RGB, ONE / SRCALPHA. With a redraw,
        // the intermediate destination alpha is represented by FOG_COVERAGE.
        if multipass {
            push(Self::draw(&cx.input.view, quads.fog, Composite::Uncovered));
            push(Self::draw(&cx.input.view, quads.add, Composite::Added));
        }
        let over_the_picture = if warm { 1 } else if multipass { 0 } else { 2 };
        for _ in 0..over_the_picture {
            push(Self::draw(&cx.input.view, quads.fog, Composite::Picture));
        }
    }

    fn redraw(id: StageId, entry: EntryName, tags: DrawableTags, view: Option<Arc<StageView>>, indices: Option<Arc<ViewIndices>>) -> StageDesc {
        StageDesc {
            targets: TargetSet { color: vec![FOG_COVERAGE], depth: Some(FOG_DEPTH), ..TargetSet::default() },
            view,
            depth_read_only: entry == FOG_SCREEN_COVERAGE,
            ..StageDesc::draw(id, DrawStage {
                entry, select: Select { tags, pass: PassFilter::Opaque }, order: DrawOrder::AsListed, indices,
                ..DrawStage::default()
            })
        }
    }
}

impl LayerOutput for CeFogScreen {
    fn rebase(&mut self, at: SceneBase) {
        if let Some(FogQuads { fog, add }) = &mut self.quads {
            fog.rebase(at);
            add.rebase(at);
        }
    }
}

impl FrameFeature<Halo1Game> for CeFogScreen {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo1ViewState, out: &mut Halo1View) {
        let Some(assembly) = self.assembly.halo1() else { return };
        let cluster = cx.visible.and_then(|visible| visible.start);
        out.fog = state.light.fog.step(assembly, cluster, &cx.input.view);
        let Some((screen, external)) = assembly.fog_screen(cluster) else { return };
        let Some(index) = assembly.fogs.iter().position(|fog| std::ptr::eq(&fog.screen, screen)) else { return };
        let count = self.maps[index].len();
        let density = fog_screen_eye_density(&out.fog, screen, external);
        if count == 0 || !fog_screen_active(screen, density) {
            return;
        }
        if state.light.fog_screen.last_time.is_some_and(|last| cx.time < last) {
            state.light.fog_screen = Default::default();
        }
        out.weather.fog_screen = state.light.fog_screen.step(screen, &cx.input.view, cx.time, density, count, out.fog.planar.color).map(|mut frame| {
            frame.map_index = index;
            frame
        });
    }

    fn targets(&self, _cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        if self.quads.is_some() {
            out.push(TargetDesc::full(TargetId::CeFogScreenDepth, wgpu::TextureFormat::Depth32Float));
            out.push(TargetDesc::full(TargetId::CeFogScreenCoverage, LDR_FORMAT));
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        if let Some(quads) = self.quads {
            Self::stages_of(cx, quads, false, out);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        if let Some(quads) = self.quads {
            Self::stages_of(cx, quads, true, out);
        }
    }

    fn images(&self, _cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        for page in self.maps.iter().flatten() {
            visit(page.clone(), TextureKind::D2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_stages::Read;
    use crate::render::screen_postprocess_halo1::assert_kit_pass;

    fn frame() -> FogScreenFrame {
        FogScreenFrame {
            map_index: 1, xform_x: [[1.0; 4]; 4], xform_y: [[2.0; 4]; 4], weights: [[0.2, 0.3, 0.4]; 4],
            bitmaps: [0; 4], layers: 2, color: [0.5; 3], gradient: [2.0, 6.0, 0.5], texture_falloff: true,
            no_environment_multipass: false, no_model_multipass: false, equal_densities: false,
        }
    }

    #[test]
    fn the_fog_screen_block_only_weighs_active_layers() {
        let weight = [0.2, 0.3, 0.4, 0.0];
        // Layers 0 and 1 are the first of each pair of registers.
        assert_eq!(fog_constants(&frame()), [weight, [0.0; 4], weight, [0.0; 4], [0.5, 0.5, 0.5, 1.0]]);
    }

    /// The corners of our quad read where the game's, whose coordinate is their
    /// position, do.
    #[test]
    fn the_fog_reads_its_maps_by_the_quads_position() {
        let mut frame = frame();
        frame.xform_x[1] = [0.5, 0.25, 7.0, 3.0];
        let rows = fog_vertex_rows(&frame);
        let at = |[x, y, _, w]: [f32; 4], [u, v]: [f32; 2]| x * u + y * v + w;
        // c15, the third row, is the second layer's x.
        for ([u, v], [x, y]) in [([0.0, 0.0], [-1.0, 1.0]), ([1.0, 0.0], [1.0, 1.0]), ([0.0, 1.0], [-1.0, -1.0]), ([1.0, 1.0], [1.0, -1.0])] {
            assert_eq!(at(rows[2], [u, v]), at(frame.xform_x[1], [x, y]));
        }
    }

    #[test]
    fn the_kits_shaders_have_what_the_fog_sets() {
        assert_kit_pass("convolution.vsh", FOG_FILE, "main", 5, &PAGE_NAMES);
        assert_kit_pass("screen.vsh", COPY_FILE, "main", 1, &["s0"]);
    }

    #[test]
    fn a_large_model_can_straddle_the_cutoff_without_contributing_coverage() {
        let frame = frame();
        let view = View { position: [2.0, 0.0, 0.0], forward: [1.0, 0.0, 0.0], ..View::default() };
        let camera = view_frame_of(&view);
        let far = frame.gradient[1];
        assert!(model_in_ramp(camera, [7.99, 10.0, 0.0], far));
        assert!(!model_in_ramp(camera, [8.0, 0.0, 0.0], far));
        assert!(!model_in_ramp(camera, [8.01, 0.0, 0.0], far));

        // A submitted fragment here, whether model or BSP, is halfway up
        // the ramp. An omitted model does not write it even if it spans here.
        let [x, y, z, w] = frame.gradient_plane(&view);
        assert_eq!(dot([x, y, z], [6.0, 0.0, 0.0]) + w, 0.5);
    }

    #[test]
    fn sapien_multipass_flags_choose_geometry_and_whether_to_clear_depth() {
        let mut frame = frame();
        let plan = |environment, models, clear_depth| Redraw { environment, models, clear_depth };
        assert_eq!(Redraw::of(&frame, true, false), plan(true, true, false));
        assert_eq!(Redraw::of(&frame, true, true), plan(true, true, true));
        frame.no_model_multipass = true;
        assert_eq!(Redraw::of(&frame, true, false), plan(true, false, true));
        assert_eq!(Redraw::of(&frame, false, false), plan(true, false, false));
        frame.no_environment_multipass = true;
        assert_eq!(Redraw::of(&frame, true, true), plan(false, false, false));
        frame.no_model_multipass = false;
        assert_eq!(Redraw::of(&frame, true, false), plan(false, true, true));
        assert_eq!(Redraw::of(&frame, false, false), plan(false, false, false));
        frame.no_environment_multipass = false;
        frame.equal_densities = true;
        assert_eq!(Redraw::of(&frame, true, true), plan(false, false, false));
    }

    #[test]
    fn the_coverage_redraw_tests_the_fog_depth_without_writing_it() {
        let depth = CeFogScreen::redraw(StageId::CeFogScreenDepth, FOG_SCREEN_DEPTH, DrawableTags::OBJECT, None, None);
        let coverage = CeFogScreen::redraw(StageId::CeFogScreenCoverage, FOG_SCREEN_COVERAGE, DrawableTags::OBJECT, None, None);
        assert_eq!(depth.targets, coverage.targets);
        assert_eq!(coverage.targets.depth, Some(FOG_DEPTH));
        assert_eq!(coverage.targets.color, [FOG_COVERAGE]);
        assert!(!depth.depth_read_only);
        assert!(coverage.depth_read_only);

        let stage = |composite| CeFogScreen::draw(&View::default(), ScreenQuad::placed(0, ENTRY), composite);
        let (weighed, added, picture) = (stage(Composite::Uncovered), stage(Composite::Added), stage(Composite::Picture));
        assert_eq!((weighed.targets.color.as_slice(), weighed.targets.depth, weighed.reads.is_empty()), (&[FOG_COVERAGE][..], None, true));
        assert_eq!((added.targets.color.as_slice(), added.reads), (&[TargetRef::Ldr][..], vec![(FOG_COVERAGE, Read::Material)]));
        assert_eq!((picture.targets.color.as_slice(), picture.reads.is_empty()), (&[TargetRef::Ldr][..], true));
    }
}
