//! Pieces that join Halo CE's sorted transparent queue, and the shared ripple
//! picture built before its first water shader draws.

use std::collections::HashMap;
use std::sync::Arc;

use blam_shade::engine_constants::DRAW_WGSL;
use blam_shade::interface::TextureKind;
use blam_shade::stage::ShaderStage;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_water_halo1::{RIPPLE_SIDE, RippleLevel};
use blam_sim::render_methods::halo1_shader::Halo1Shader;
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_tags::TagKey;
use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, transform_point};
use blam_tags_definitions::runtime::TagReference;

use crate::effects::effect_feed::{EffectStage, stage_with_effects};
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
use crate::rasterizer::rasterizer_wgsl::SCREEN_TRIANGLE_WGSL;
use crate::rasterizer::{PassState, SamplerState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo1Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_instance::{DrawableTags, Instance, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::PartKind;
use crate::render::render_plan::posed_point;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_sort::SortKey;
use crate::render::render_stages::{Content, DrawOrder, DrawOverrides, DrawStage, OverrideValue, Select, StageDesc, StageView, TargetDesc, TargetRef, TargetSet};
use crate::render::render_visibility::VisibleSet;
use crate::render::render_volume_meshes::screen_mesh;
use crate::render::views::game_views::Halo1Game;
use crate::render_methods::dx9_material::CE_CARRIED_MAX_LOD;
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry};
use crate::render_methods::render_method_submit_halo1::{TRANSPARENT, TRANSPARENT_WATER};
use crate::render_methods::shader_pass::ShaderPass;

pub(crate) fn ce_effect_stage(effect: Arc<EffectStage>) -> StageDesc {
    let targets = TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() };
    let draw = DrawStage { entry: TRANSPARENT, order: DrawOrder::BackToFront, ..DrawStage::default() };
    stage_with_effects(StageDesc { targets, ..StageDesc::draw(StageId::Transparents, draw) }, effect)
}

const RIPPLE_ENTRY: EntryName = EntryName("ce ripple picture");
pub(crate) const RIPPLE_TARGET: TargetRef = TargetRef::Frame(TargetId::RippleSlope);
const RIPPLE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const MAPS: [&str; 4] = ["ripple0", "ripple1", "ripple2", "ripple3"];
const RIPPLE_WGSL: &str = r#"
struct RippleDraw {
    places: array<vec4<f32>, 4>,
    convolution: vec4<f32>,
};
@group(3) @binding(3) var<uniform> ripple: RippleDraw;
@group(1) @binding(0) var ripple0: texture_2d<f32>;
@group(1) @binding(1) var sample0: sampler;
@group(1) @binding(2) var ripple1: texture_2d<f32>;
@group(1) @binding(3) var sample1: sampler;
@group(1) @binding(4) var ripple2: texture_2d<f32>;
@group(1) @binding(5) var sample2: sampler;
@group(1) @binding(6) var ripple3: texture_2d<f32>;
@group(1) @binding(7) var sample3: sampler;

@fragment
fn fs_ripple(in: ScreenOut) -> @location(0) vec4<f32> {
    let a = ripple.places[0];
    let b = ripple.places[1];
    let c = ripple.places[2];
    let d = ripple.places[3];
    let m0 = textureSample(ripple0, sample0, in.uv * a.x + a.yz);
    let m1 = textureSample(ripple1, sample1, in.uv * b.x + b.yz);
    let m2 = textureSample(ripple2, sample2, in.uv * c.x + c.yz);
    let m3 = textureSample(ripple3, sample3, in.uv * d.x + d.yz);
    let w = ripple.convolution;
    let normal = mix(mix(m0, m1, w.x), mix(m2, m3, w.y), w.z);
    return mix(normal, vec4<f32>(128.0 / 255.0, 128.0 / 255.0, 1.0, w.w), w.w);
}
"#;

/// Every water samples the same picture, chosen from the first visible water
/// shader in the sky/object/structure draw sequence (MCC 0x623200).
pub struct CeRipplePicture {
    sources: HashMap<TagKey, RippleSource>,
    warm_slots: Vec<u32>,
    levels: u8,
}

struct RippleSource {
    slot: u32,
    before_fog: bool,
}

impl CeRipplePicture {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let code: Arc<str> = format!("{DRAW_WGSL}\n{SCREEN_TRIANGLE_WGSL}\n{RIPPLE_WGSL}").into();
        let vertex = ShaderStage::wgsl("ce ripple convolution", Arc::clone(&code), "vs_screen");
        let fragment = ShaderStage::wgsl("ce ripple convolution", code, "fs_ripple");
        let mut feature = Self { sources: HashMap::new(), warm_slots: Vec::new(), levels: 1 };
        let assembly = cx.level.and_then(|level| level.assembly.halo1());
        let sky_models = assembly.into_iter().flat_map(|assembly| &assembly.skies)
            .filter_map(|sky| sky.as_ref()?.model.as_ref());
        let object_models = cx.states.objects().models.iter().map(|model| &model.render_model);
        let mut seen = std::collections::HashSet::new();
        for reference in sky_models.chain(object_models) {
            let Some(key) = cx.tags.noted(cx.tags.key(reference)) else { continue };
            if !seen.insert(key.clone()) {
                continue;
            }
            let Some(model) = cx.tags.noted(cx.tags.tag(&key)) else { continue };
            for part in model.root().elements("shaders") {
                let Some(shader) = part.reference("shader") else { continue };
                let reference = TagReference { group: Some(shader.group), path: shader.name.to_owned() };
                feature.load_water(cx, sink, &reference, &vertex, &fragment)?;
            }
        }
        if let Some(mesh) = cx.object.and_then(|object| object.mesh.as_ref()) {
            for material in &mesh.materials {
                let reference = TagReference { group: Some(material.shader_group), path: material.shader_path.clone() };
                feature.load_water(cx, sink, &reference, &vertex, &fragment)?;
            }
        }
        for material in assembly.into_iter().flat_map(|assembly| &assembly.bsps).flat_map(|bsp| &bsp.materials) {
            if let Some(shader) = &material.shader {
                feature.load_water(cx, sink, shader, &vertex, &fragment)?;
            }
        }
        Ok((!feature.sources.is_empty()).then_some(feature))
    }

    fn load_water(&mut self, cx: &LoadCx<'_>, sink: &mut SceneSink, reference: &TagReference, vertex: &Arc<ShaderStage>, fragment: &Arc<ShaderStage>) -> Result<(), LoadError> {
        if reference.group != Some(u32::from_be_bytes(*b"swat")) {
            return Ok(());
        }
        let Some(key) = cx.tags.noted(cx.tags.key(reference)) else { return Ok(()) };
        if self.sources.contains_key(&key) {
            return Ok(());
        }
        let Some(shader) = cx.tags.noted(cx.tags.runtime::<Halo1Shader>(&key, &())) else { return Ok(()) };
        let Halo1Shader::Water(water) = &*shader else { return Ok(()) };
        if !matches!(water.ripple_maps, BitmapUse::Tag(_) | BitmapUse::Missing(_)) {
            return Ok(());
        }
        let before_fog = water.draw_before_fog;
        self.levels = self.levels.max(water.ripple_levels);
        let textures = cx.materials()?.textures;
        let state = PassState { depth_write: false, cull: CullKey::NONE, ..PassState::opaque() };
        let mut pass = ShaderPass::wgsl(Arc::clone(vertex), Some(Arc::clone(fragment)), &[TextureKind::D2; 4])
            .entry(RIPPLE_ENTRY).layout(position_layout().id()).state(state);
        let mut first_image = None;
        for (name, ripple) in MAPS.into_iter().zip(water.ripples) {
            if let Some(image) = textures.get(cx.tags, &water.ripple_maps, u32::from(ripple.image), TextureKind::D2, SamplerState::wrap()) {
                if name == MAPS[0] {
                    first_image = Some(image.clone());
                }
                pass = pass.texture(name, image);
            }
        }
        let passes = pass.draw_values(&["places", "convolution", "ripple0"], Arc::new(move |draw, slots| {
            let Halo1Shader::Water(water) = &*shader else { return };
            let value = |wanted| draw.overrides.and_then(|overrides| overrides.values.iter().find_map(|(_, name, value)| {
                if *name != wanted {
                    return None;
                }
                match value {
                    OverrideValue::Int(level) => u8::try_from(*level).ok(),
                    OverrideValue::Float(level) => Some(*level as u8),
                    _ => None,
                }
            }));
            // 0x622740 does not set MaxLOD. The reflection setter (0x62428F)
            // leaves it on stage 0, including for the next frame's convolution.
            if let (Some(image), Some(cap)) = (&first_image, value(CE_CARRIED_MAX_LOD)) {
                let mut image = image.clone();
                image.sampler.lod[1] = Some(cap);
                slots.texture(2, image);
            }
            // A mirror and the main view share the target descriptor. For
            // water with fewer levels, keep the final fade at smaller sizes.
            let mip = value("ce_ripple_mip").unwrap_or(0).min(water.ripple_levels - 1);
            let ripple = RippleLevel::new(water, mip, f64::from(draw.frame.time));
            let places = ripple.places.map(|[repeat, u, v]| [repeat, u, v, 0.0]);
            let [a, b, c] = ripple.shares;
            slots.set(0, UniformValue::Rows(&places));
            slots.set(1, UniformValue::Vec4([a, b, c, ripple.flatness]));
        })).build().map_err(LoadError::Failed)?;
        let material = sink.material(MaterialEntry { passes, origin: None, wants_scope_camera: false });
        let mesh = sink.mesh(screen_mesh(material));
        let slot = sink.instance(Instance {
            mesh, transform: IDENTITY_TRANSFORM, lighting: Default::default(), cubemap: None, fade: Default::default(), cluster: None,
            tags: DrawableTags::SCREEN, pick: PickId::new(0, 0), object: None, parts: Default::default(), layer: Layer::Structure,
        });
        self.warm_slots.push(slot);
        self.sources.insert(key, RippleSource { slot, before_fog });
        Ok(())
    }

    fn first_water(&self, cx: &FrameContext<'_>) -> Option<&RippleSource> {
        let view = cx.game.halo1()?;
        let source = |material| self.sources.get(&cx.world.material(material).origin.as_ref()?.shader);
        let mut best: Option<(&RippleSource, SortKey)> = None;
        let mut consider = |slot, part: usize, is_sky: bool| {
            let instance = cx.world.instance(slot);
            let mesh = &cx.world.mesh(instance.mesh).desc;
            let part = mesh.parts.get(part)?;
            let source = source(part.material)?;
            if is_sky {
                return Some(source);
            }
            if part.kind != PartKind::Transparent {
                return None;
            }
            let object = cx.world.object_of(slot);
            let transform = object.map_or(&instance.transform, |object| &object.transform);
            let center = if let Some(point) = part.sort {
                transform_point(transform, posed_point(cx.world.assets.game, &mesh.nodes, object.and_then(|state| state.pose.as_deref()), point.position))
            } else if instance.tags.intersects(DrawableTags::STRUCTURE) {
                transform_point(transform, mesh.bounds.center())
            } else {
                [transform[9], transform[10], transform[11]]
            };
            let mut sort = cx.world.material(part.material).passes.sort();
            sort.offset += part.sort.map_or(0.0, |point| point.farther);
            let sort = SortKey::new(&cx.input.view, &sort, 0, center);
            if best.is_none_or(|(first, previous)| {
                source.before_fog.cmp(&first.before_fog).reverse()
                    .then(sort.layer.cmp(&previous.layer))
                    .then(sort.z_sort.total_cmp(&previous.z_sort)).is_lt()
            }) {
                best = Some((source, sort));
            }
            None
        };
        for &(slot, _) in &cx.visible.set.instances {
            let instance = cx.world.instance(slot);
            let sky = instance.tags.intersects(DrawableTags::SKY);
            if !(sky || instance.tags.intersects(DrawableTags::OBJECT)) {
                continue;
            }
            let chosen = cx.visible.set.parts_of(slot).map(|parts| parts.as_ref()).or_else(|| match &instance.parts {
                PartChoice::All => None,
                PartChoice::Some(parts) => Some(parts.as_ref()),
                PartChoice::None => Some(&[][..]),
            });
            let first = if let Some(parts) = chosen {
                parts.iter().find_map(|&part| consider(slot, usize::from(part), sky))
            } else {
                (0..cx.world.mesh(instance.mesh).desc.parts.len()).find_map(|part| consider(slot, part, sky))
            };
            if first.is_some() {
                return first;
            }
        }
        if cx.input.layers.shown(Layer::Structure) && cx.input.layers.shown(Layer::Water)
            && let Some(surfaces) = &view.surfaces
        {
            for &(slot, part, _) in &surfaces.indices(TRANSPARENT_WATER).runs {
                consider(slot, usize::from(part), false);
            }
        }
        best.map(|(source, _)| source)
    }

    fn stage(&self, cx: &FrameContext<'_>, slot: u32, mip: u8) -> StageDesc {
        let draw = DrawStage {
            entry: RIPPLE_ENTRY,
            select: Select { tags: DrawableTags::SCREEN, ..Select::default() },
            overrides: Some(Arc::new(DrawOverrides {
                values: vec![(None, "ce_ripple_mip", OverrideValue::Int(i32::from(mip)))],
                ..DrawOverrides::default()
            })),
            ..DrawStage::default()
        };
        StageDesc {
            targets: TargetSet { color: vec![RIPPLE_TARGET], ..TargetSet::default() },
            color_mip: mip,
            content: Content::Overwrite,
            view: Some(Arc::new(StageView {
                view: blam_sim::render::render_view::View { size: [RIPPLE_SIDE >> mip; 2], ..cx.input.view },
                visible: Some(VisibleSet { instances: vec![(slot, 1.0)], ..VisibleSet::default() }),
                viewport: None,
            })),
            ..StageDesc::draw(StageId::RippleSlope, draw)
        }
    }
}

impl LayerOutput for CeRipplePicture {
    fn rebase(&mut self, at: SceneBase) {
        for source in self.sources.values_mut() {
            source.slot += at.instance;
        }
        for slot in &mut self.warm_slots {
            *slot += at.instance;
        }
    }
}

impl FrameFeature<Halo1Game> for CeRipplePicture {
    fn targets(&self, _cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::mipmapped(TargetId::RippleSlope, RIPPLE_FORMAT, [RIPPLE_SIDE; 2], self.levels));
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        if let Some(source) = self.first_water(cx) {
            for mip in 0..self.levels {
                out.push(Halo1Slot::Sky, self.stage(cx, source.slot, mip));
            }
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        for (at, &slot) in self.warm_slots.iter().enumerate() {
            // One complete chain is enough to warm the attachment sequence;
            // each other source only needs a stage for its bitmap bindings.
            let levels = if at == 0 { self.levels } else { 1 };
            for mip in 0..levels {
                out.push(Halo1Slot::Sky, self.stage(cx, slot, mip));
            }
        }
    }
}
