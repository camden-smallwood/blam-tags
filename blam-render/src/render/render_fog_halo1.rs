//! Halo CE's camera-relative fog screen (MCC 0x893D30), drawn after sorted
//! transparents using the depth before transparent water.

use std::sync::Arc;

use blam_shade::engine_constants::DRAW_WGSL;
use blam_shade::interface::TextureKind;
use blam_shade::stage::ShaderStage;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_fog_halo1::{fog_screen_active, fog_screen_eye_density, read_fog_maps};
use blam_sim::render::render_fog_screen_halo1::FogScreenFrame;
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::{BitmapUse, DefaultImage};
use blam_sim::scenario::scenario_level_assembly::LevelAssembly;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

use crate::cache::texture_table::TextureTable;
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_states::{BlendKey, CullKey};
use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
use crate::rasterizer::{Filter, PassState, SamplerState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo1Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawStage, Read, Select, StageDesc, StageView, TargetDesc, TargetRef, TargetSet};
use crate::render::render_visibility::VisibleSet;
use crate::render::render_volume_meshes::screen_mesh;
use crate::render::views::game_views::{Halo1Game, Halo1View, Halo1ViewState};
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialTexture};
use crate::render_methods::shader_pass::ShaderPass;

const ENTRY: EntryName = EntryName("ce fog screen");
const FOG_DEPTH: TargetRef = TargetRef::Frame(TargetId::WaterDepth);
const PAGE_NAMES: [&str; 4] = ["t0", "t1", "t2", "t3"];
const DRAW_FIELDS: &[&str] = &["fog_screen", "t0", "t1", "t2", "t3"];

const FOG_SCREEN_WGSL: &str = r#"
struct Draw {
    depth: vec4<f32>,              // 0
    gradient: vec4<f32>,           // 16: near, 1 / (far - near), density ratio, textured
    xform_x: array<vec4<f32>, 4>,  // 32
    xform_y: array<vec4<f32>, 4>,  // 96
    weights: array<vec4<f32>, 4>,  // 160
    color: vec4<f32>,              // 224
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
@group(1) @binding(8) var density_map: texture_2d<f32>;
@group(1) @binding(9) var density_sampler: sampler;
@group(1) @binding(10) var scene_depth: texture_2d<f32>;

struct VsIn {
    @location(0) corner: vec3<f32>,
};

@vertex
fn vs_fog_screen(v: VsIn) -> @builtin(position) vec4<f32> {
    return vec4<f32>(v.corner, 1.0);
}

@fragment
fn fs_fog_screen(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(scene_depth));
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
    // The ramp psh/fog.psh leaves in destination alpha, from the depth.
    var g = 1.0;
    let z = textureLoad(scene_depth, vec2<i32>(frag.xy), 0).r;
    if (z > 0.0) {
        let k = fog_screen.depth;
        let depth = (k.x + k.y * z) / (k.z + k.w * z);
        let t = clamp((depth - fog_screen.gradient.x) * fog_screen.gradient.y, 0.0, 1.0);
        if (fog_screen.gradient.w > 0.5) {
            let s = textureSampleLevel(density_map, density_sampler, vec2<f32>(t, 0.5), 0.0).b;
            g = mix(fog_screen.gradient.z, 1.0, s);
        } else {
            g = t;
        }
    }
    return vec4<f32>(fog * g, 1.0);
}
"#;

fn fog_rows(view: &View, frame: &FogScreenFrame) -> [[f32; 4]; 15] {
    let mut rows = [[0.0; 4]; 15];
    let [near, far, ratio] = frame.gradient;
    let inv = if far != near { 1.0 / (far - near) } else { 0.0 };
    rows[0] = view.depth_to_distance();
    rows[1] = [near, inv, ratio, f32::from(u8::from(frame.texture_falloff))];
    rows[2..6].copy_from_slice(&frame.xform_x);
    rows[6..10].copy_from_slice(&frame.xform_y);
    for (row, &[r, g, b]) in rows[10..14].iter_mut().zip(frame.weights.iter().take(frame.layers)) {
        *row = [r, g, b, 0.0];
    }
    let [r, g, b] = frame.color;
    rows[14] = [r, g, b, 1.0];
    rows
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
        let density = cx.tags.noted(read_fog_maps(cx.tags)).map(|[_, planar]| planar);
        let density = textures.bitmap(cx.tags, density.as_ref(), DefaultImage::White, TextureKind::D2, SamplerState::LINEAR_CLAMP);
        let black = TextureTable::constant(TextureKind::D2, [0, 0, 0, 255], wrap);
        let add = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
        let state = PassState {
            blend: [BlendKey::new(Some(wgpu::BlendState { color: add, alpha: wgpu::BlendComponent::REPLACE })); 4],
            write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4],
            cull: CullKey::NONE,
            depth_write: false,
            ..PassState::default()
        };
        let code: Arc<str> = format!("{DRAW_WGSL}\n{FOG_SCREEN_WGSL}").into();
        let vertex = ShaderStage::wgsl("ce fog screen", Arc::clone(&code), "vs_fog_screen");
        let fragment = ShaderStage::wgsl("ce fog screen", code, "fs_fog_screen");
        let mut pass = ShaderPass::wgsl(vertex, Some(fragment), &[TextureKind::D2; 6])
            .entry(ENTRY).layout(position_layout().id()).state(state)
            .texture("density_map", density)
            .texture("scene_depth", MaterialTexture::frame(FOG_DEPTH, SamplerState::point_clamp()));
        for name in PAGE_NAMES {
            pass = pass.texture(name, black.clone());
        }
        let pages = Arc::clone(&maps);
        let passes = pass.draw_values(DRAW_FIELDS, Arc::new(move |draw, slots| {
            let Some(frame) = draw.frame.game.halo1().and_then(|view| view.weather.fog_screen.as_ref()) else { return };
            slots.set(0, UniformValue::Rows(&fog_rows(draw.view, frame)));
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

    fn draw(view: View, instance: u32) -> StageDesc {
        StageDesc {
            targets: TargetSet { color: vec![TargetRef::Ldr], ..TargetSet::default() },
            reads: vec![(FOG_DEPTH, Read::Material)],
            view: Some(Arc::new(StageView {
                view, visible: Some(VisibleSet { instances: vec![(instance, 1.0)], ..VisibleSet::default() }), viewport: None,
            })),
            ..StageDesc::draw(StageId::FogScreen, DrawStage { entry: ENTRY, select: Select { tags: DrawableTags::SCREEN, ..Select::default() }, ..DrawStage::default() })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fog_screen_block_only_weighs_active_layers() {
        let frame = FogScreenFrame {
            map_index: 1, xform_x: [[1.0; 4]; 4], xform_y: [[2.0; 4]; 4], weights: [[0.2, 0.3, 0.4]; 4],
            bitmaps: [0; 4], layers: 2, color: [0.5; 3], gradient: [2.0, 6.0, 0.5], texture_falloff: true,
        };
        let view = View::default();
        let rows = fog_rows(&view, &frame);
        assert_eq!(rows[0..2], [view.depth_to_distance(), [2.0, 0.25, 0.5, 1.0]]);
        assert_eq!(rows[10..14], [[0.2, 0.3, 0.4, 0.0], [0.2, 0.3, 0.4, 0.0], [0.0; 4], [0.0; 4]]);
        assert_eq!(rows[14], [0.5, 0.5, 0.5, 1.0]);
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
            out.push(TargetDesc::full(TargetId::WaterDepth, wgpu::TextureFormat::Depth32Float));
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        if let Some(instance) = self.instance
            && cx.game.halo1().is_some_and(|view| view.weather.fog_screen.is_some())
        {
            out.push(Halo1Slot::FrameCopy, StageDesc::copy(StageId::WaterDepthCopy, TargetRef::Depth, FOG_DEPTH));
            out.push(Halo1Slot::FogScreen, Self::draw(cx.input.view, instance));
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        if let Some(instance) = self.instance {
            out.push(Halo1Slot::FrameCopy, StageDesc::copy(StageId::WaterDepthCopy, TargetRef::Depth, FOG_DEPTH));
            out.push(Halo1Slot::FogScreen, Self::draw(cx.input.view, instance));
        }
    }

    fn images(&self, _cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        for page in self.maps.iter().flatten() {
            visit(page.clone(), TextureKind::D2);
        }
    }
}
