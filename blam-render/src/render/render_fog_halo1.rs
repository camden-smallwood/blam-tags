//! Halo CE's camera-relative fog screen, drawn after sorted transparents.
//! Sapien `0x628F80` redraws eligible geometry against retained or cleared
//! depth, then `0x62ADB0` composites with the redraw's coverage.

use std::sync::Arc;

use blam_shade::engine_constants::DRAW_WGSL;
use blam_shade::interface::TextureKind;
use blam_shade::stage::ShaderStage;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_fog_halo1::{fog_screen_active, fog_screen_eye_density};
use blam_sim::render::render_fog_screen_halo1::FogScreenFrame;
use blam_sim::render::render_view::{View, ViewFrame, view_frame_of};
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_sim::scenario::scenario_level_assembly::LevelAssembly;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::{dot, minus};

use crate::cache::texture_table::TextureTable;
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_render_targets::{DEPTH_CLEAR, LDR_FORMAT};
use crate::rasterizer::rasterizer_states::{BlendKey, CullKey};
use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
use crate::rasterizer::{Filter, PassState, SamplerState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo1Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::PartKind;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{ClearValues, DrawOrder, DrawStage, PassFilter, Read, Select, StageDesc, StageView, TargetDesc, TargetRef, TargetSet, ViewIndices};
use crate::render::render_visibility::VisibleSet;
use crate::render::render_volume_meshes::screen_mesh;
use crate::render::views::game_views::{Halo1Game, Halo1View, Halo1ViewState};
use crate::render::views::render_player_view_halo1::matching_parts;
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialTexture, VertexKind};
use crate::render_methods::render_method_submit_halo1::{FOG_SCREEN_COVERAGE, FOG_SCREEN_DEPTH};
use crate::render_methods::shader_pass::ShaderPass;

const ENTRY: EntryName = EntryName("ce fog screen");
const FOG_DEPTH: TargetRef = TargetRef::Frame(TargetId::CeFogScreenDepth);
const FOG_COVERAGE: TargetRef = TargetRef::Frame(TargetId::CeFogScreenCoverage);
const MAX_MODEL_GROUPS: usize = 128;
const PAGE_NAMES: [&str; 4] = ["t0", "t1", "t2", "t3"];
const DRAW_FIELDS: &[&str] = &["fog_screen", "t0", "t1", "t2", "t3"];

const FOG_SCREEN_WGSL: &str = r#"
struct Draw {
    xform_x: array<vec4<f32>, 4>,
    xform_y: array<vec4<f32>, 4>,
    weights: array<vec4<f32>, 4>,
    color: vec4<f32>,
};
@group(3) @binding(3) var<uniform> fog_screen: Draw;
@group(1) @binding(0) var t0: texture_2d<f32>;
@group(1) @binding(1) var s0: sampler;
@group(1) @binding(2) var t1: texture_2d<f32>;
@group(1) @binding(3) var s1: sampler;
@group(1) @binding(4) var t2: texture_2d<f32>;
@group(1) @binding(5) var s2: sampler;
@group(1) @binding(6) var t3: texture_2d<f32>;
@group(1) @binding(7) var s3: sampler;
@group(1) @binding(8) var coverage: texture_2d<f32>;

struct VsIn {
    @location(0) corner: vec3<f32>,
};

@vertex
fn vs_fog_screen(v: VsIn) -> @builtin(position) vec4<f32> {
    return vec4<f32>(v.corner, 1.0);
}

@fragment
fn fs_fog_screen(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(coverage));
    // The view's clip xy (y up on the picture; the stages turn y).
    let ndc = vec2<f32>(frag.x / size.x * 2.0 - 1.0, frag.y / size.y * 2.0 - 1.0);
    // convolution.vsh: the quad's texcoord is its position.
    let tc = vec4<f32>(ndc, 0.0, 1.0);
    let c0 = textureSample(t0, s0, vec2<f32>(dot(tc, fog_screen.xform_x[0]), dot(tc, fog_screen.xform_y[0]))).rgb;
    let c1 = textureSample(t1, s1, vec2<f32>(dot(tc, fog_screen.xform_x[1]), dot(tc, fog_screen.xform_y[1]))).rgb;
    let c2 = textureSample(t2, s2, vec2<f32>(dot(tc, fog_screen.xform_x[2]), dot(tc, fog_screen.xform_y[2]))).rgb;
    let c3 = textureSample(t3, s3, vec2<f32>(dot(tc, fog_screen.xform_x[3]), dot(tc, fog_screen.xform_y[3]))).rgb;
    // psh/fog_screen.psh.
    let transmission = (1.0 - dot(c0, fog_screen.weights[0].xyz))
        * (1.0 - dot(c1, fog_screen.weights[1].xyz))
        * (1.0 - dot(c2, fog_screen.weights[2].xyz))
        * (1.0 - dot(c3, fog_screen.weights[3].xyz));
    let fog = (1.0 - transmission) * fog_screen.color.rgb;
    let alpha = textureLoad(coverage, vec2<i32>(frag.xy), 0).a;
    return vec4<f32>(fog * (1.0 - alpha), transmission);
}
"#;

fn fog_rows(frame: &FogScreenFrame) -> [[f32; 4]; 13] {
    let mut rows = [[0.0; 4]; 13];
    rows[..4].copy_from_slice(&frame.xform_x);
    rows[4..8].copy_from_slice(&frame.xform_y);
    for (row, &[r, g, b]) in rows[8..12].iter_mut().zip(frame.weights.iter().take(frame.layers)) {
        *row = [r, g, b, 0.0];
    }
    let [r, g, b] = frame.color;
    rows[12] = [r, g, b, 1.0];
    rows
}

fn composite_state(multipass: bool) -> PassState {
    let color = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: if multipass { wgpu::BlendFactor::One } else { wgpu::BlendFactor::SrcAlpha },
        operation: wgpu::BlendOperation::Add,
    };
    PassState {
        blend: [BlendKey::new(Some(wgpu::BlendState { color, alpha: wgpu::BlendComponent::REPLACE })); 4],
        write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4],
        cull: CullKey::NONE,
        depth_write: false,
        ..PassState::default()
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
    let mut remaining = if warm { usize::MAX } else { MAX_MODEL_GROUPS };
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
        let mut parts = matching_parts(cx.world, cx.visible, slot, |part| {
            part.kind == PartKind::Opaque
                && cx.world.material(part.material).passes.pass(FOG_SCREEN_DEPTH, VertexKind::Skinned).is_some()
        });
        parts.truncate(remaining);
        if !parts.is_empty() {
            remaining -= parts.len();
            instances.push((slot, fade));
            selected.push((slot, Arc::from(parts)));
        }
        if remaining == 0 {
            break;
        }
    }
    selected.sort_unstable_by_key(|(slot, _)| *slot);
    VisibleSet::new(instances, selected)
}

pub struct CeFogScreen {
    assembly: Arc<LevelAssembly>,
    maps: Arc<[Vec<MaterialTexture>]>,
    instance: Option<u32>,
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
            return Ok(Some(Self { assembly: Arc::clone(&level.assembly), maps, instance: None }));
        }
        let black = TextureTable::constant(TextureKind::D2, [0, 0, 0, 255], wrap);
        let code: Arc<str> = format!("{DRAW_WGSL}\n{FOG_SCREEN_WGSL}").into();
        let vertex = ShaderStage::wgsl("ce fog screen", Arc::clone(&code), "vs_fog_screen");
        let fragment = ShaderStage::wgsl("ce fog screen", code, "fs_fog_screen");
        let mut pass = ShaderPass::wgsl(vertex, Some(fragment), &[TextureKind::D2; 5])
            .entry(ENTRY).layout(position_layout().id()).state(composite_state(true))
            .texture("coverage", MaterialTexture::frame(FOG_COVERAGE, SamplerState::point_clamp()));
        for name in PAGE_NAMES {
            pass = pass.texture(name, black.clone());
        }
        let pages = Arc::clone(&maps);
        let passes = pass.draw_values(DRAW_FIELDS, Arc::new(move |draw, slots| {
            let Some(frame) = draw.frame.game.halo1().and_then(|view| view.weather.fog_screen.as_ref()) else { return };
            slots.set(0, UniformValue::Rows(&fog_rows(frame)));
            for layer in 0..frame.layers {
                if let Some(page) = pages.get(frame.map_index).and_then(|maps| maps.get(frame.bitmaps[layer])) {
                    slots.texture(1 + layer, page.clone());
                }
            }
        })).build().map_err(LoadError::Failed)?;
        let material = sink.material(MaterialEntry { passes, origin: None, wants_scope_camera: false });
        let mesh = sink.mesh(screen_mesh(material));
        let instance = sink.instance(Instance {
            mesh, transform: IDENTITY_TRANSFORM, lighting: Default::default(), cubemap: None,
            fade: Default::default(), cluster: None, tags: DrawableTags::SCREEN, pick: PickId::new(10, 0),
            object: None, parts: Default::default(), layer: Layer::Fog,
        });
        Ok(Some(Self { assembly: Arc::clone(&level.assembly), maps, instance: Some(instance) }))
    }

    fn draw(view: View, instance: u32, multipass: bool) -> StageDesc {
        StageDesc {
            targets: TargetSet { color: vec![TargetRef::Ldr], ..TargetSet::default() },
            reads: vec![(FOG_COVERAGE, Read::Material)],
            view: Some(Arc::new(StageView {
                view, visible: Some(VisibleSet { instances: vec![(instance, 1.0)], ..VisibleSet::default() }), viewport: None,
            })),
            ..StageDesc::draw(StageId::FogScreen, DrawStage {
                entry: ENTRY,
                select: Select { tags: DrawableTags::SCREEN, ..Select::default() },
                state_override: (!multipass).then(|| composite_state(false)),
                ..DrawStage::default()
            })
        }
    }

    fn stages_of(cx: &FrameContext<'_>, instance: u32, warm: bool, out: &mut StageList<Halo1Game>) {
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
        }
        push(StageDesc {
            targets: TargetSet { color: vec![FOG_COVERAGE], ..TargetSet::default() },
            clear: Some(ClearValues { color: Some([0.0; 4]), ..ClearValues::default() }),
            ..StageDesc::clear(StageId::CeFogScreenCoverage)
        });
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
        push(Self::draw(cx.input.view, instance, multipass));
        // Sapien 0x505690 calls 0x62ADB0 for both local passes. Without a
        // geometry redraw both calls use RGB, ONE / SRCALPHA. With a redraw,
        // the intermediate destination alpha is represented by FOG_COVERAGE.
        if warm || !multipass {
            push(Self::draw(cx.input.view, instance, false));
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
        if let Some(instance) = &mut self.instance {
            *instance += at.instance;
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
        if self.instance.is_some() {
            out.push(TargetDesc::full(TargetId::CeFogScreenDepth, wgpu::TextureFormat::Depth32Float));
            out.push(TargetDesc::full(TargetId::CeFogScreenCoverage, LDR_FORMAT));
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        if let Some(instance) = self.instance {
            Self::stages_of(cx, instance, false, out);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        if let Some(instance) = self.instance {
            Self::stages_of(cx, instance, true, out);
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

    fn frame() -> FogScreenFrame {
        FogScreenFrame {
            map_index: 1, xform_x: [[1.0; 4]; 4], xform_y: [[2.0; 4]; 4], weights: [[0.2, 0.3, 0.4]; 4],
            bitmaps: [0; 4], layers: 2, color: [0.5; 3], gradient: [2.0, 6.0, 0.5], texture_falloff: true,
            no_environment_multipass: false, no_model_multipass: false, equal_densities: false,
        }
    }

    #[test]
    fn the_fog_screen_block_only_weighs_active_layers() {
        let rows = fog_rows(&frame());
        assert_eq!(rows[..4], [[1.0; 4]; 4]);
        assert_eq!(rows[4..8], [[2.0; 4]; 4]);
        assert_eq!(rows[8..12], [[0.2, 0.3, 0.4, 0.0], [0.2, 0.3, 0.4, 0.0], [0.0; 4], [0.0; 4]]);
        assert_eq!(rows[12], [0.5, 0.5, 0.5, 1.0]);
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

        let picture = CeFogScreen::draw(View::default(), 0, true);
        assert_eq!(picture.targets.depth, None);
        assert_eq!(picture.reads, [(FOG_COVERAGE, Read::Material)]);
    }
}
