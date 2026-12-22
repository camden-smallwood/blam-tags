//! Light volume and liquid corners for levels and object previews.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

use blam_shade::engine_constants::DRAW_WGSL;
use crate::rasterizer::rasterizer_wgsl::TO_CLIP_WGSL;
use blam_shade::interface::TextureKind;
use blam_shade::stage::ShaderStage;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::effects::light_volumes::{LightVolumeDefinition, VolumeQuad};
use blam_sim::effects::liquid_halo2::LiquidDefinition;
use blam_sim::effects::particles::shader::SpriteShader;
use blam_sim::effects::sort_bias::SortBias;
use blam_sim::effects::tag_image::TagImage;
use blam_sim::render::render_exposure::H3_RENDER_EXPOSURE;
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_sim::sky_atm::atmosphere::compute_scattering;
use blam_sim::structures::cluster_partitions::engine_point;
use blam_tags::game::GameId;
use blam_tags::math::real_math::plane_distance;
use blam_tags::render_method::AlphaBlendMode;

use super::common_gpu::{StreamPass, stream_instance};
use super::trail_material::{TrailSource, corner, draw_corners};
use crate::cache::texture_table::TextureTable;
use crate::effects::effect_feed::{CornerRecord, DefinitionId, EffectFeed, EffectMaterial, EffectRecords, EffectStage, EffectStageDraw, EffectView, FeedPart, ParticleFog, stage_with_effects};
use crate::effects::particle_emitter_material::distorts;
use crate::main::preview_load::{LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_game_frame::FrameContext;
use crate::render::render_quad_batches::{QuadLook, QuadSource};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{Read, StageDesc, TargetRef, TargetSet};
use crate::render::render_transparents::{TRANSPARENT_ENTRY, transparents_stage};
use crate::render::render_view_features::{FeatureGame, view_exposures};
use crate::render_methods::gen3_entries::StateRule;
use crate::render_methods::material_build::{MaterialBuild, baked_sampler};
use crate::render_methods::material_pass_rules::Gen3Rules;
use crate::render_methods::render_method_submit::{MaterialTexture, SortLayer, StorageData};
use crate::render_methods::shader_pass::ShaderPass;

pub use super::contrail_gpu::sort_layer_of;

/// Gen3 and Reach volumes already have their colors at this view's exposure.
/// Simulation evaluates the whole profile list; the draw never uses the
/// amount that was visible at load as a capacity limit.
pub(crate) struct VolumeFeed;

impl EffectFeed for VolumeFeed {
    fn gather(&self, view: &EffectView<'_>, seen: &dyn Fn(&FeedPart) -> bool, out: &mut EffectRecords) {
        volume_records(view, seen, out, false);
    }
}

fn volume_records(view: &EffectView<'_>, seen: &dyn Fn(&FeedPart) -> bool, out: &mut EffectRecords, volume_program: bool) {
    let volumes = &view.sim.effects.volumes;
    let mut quads = Vec::new();
    for run in volumes.parts() {
        let LightVolumeDefinition::Later(volume) = &**run.definition else { continue };
        if !matches!(volume.game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach) {
            continue;
        }
        let part = FeedPart {
            key: run.key,
            cluster: run.cluster,
            look: DefinitionId::of(&volume.shader),
            element: TrailSource::Volume.element(),
            bounds: (run.bounds.radius > 0.0).then_some(run.bounds),
            layer: sort_layer_of(volume.shader.sort_layer),
            center: run.bounds.center,
            offset: 0.0,
            bias: volume.sort,
        };
        if !seen(&part) {
            continue;
        }
        quads.clear();
        volumes.quads(run.key, view.view, view.terms.exposure.stops, &mut quads);
        draw_corners(&part, view, out, quads.iter().flat_map(|quad| {
            let mut four = quad_corners(quad);
            if volume_program {
                let center: [f32; 3] = std::array::from_fn(|axis| four.iter().map(|corner| corner.position[axis]).sum::<f32>() * 0.25);
                // Halo 3 keeps the profile's in-scatter separate until after
                // sampling. Reach samples its fog in the vertex program.
                let (extra, extinction) = if volume.game == GameId::HaloReach {
                    (center, [1.0; 3])
                } else if volume.shader.fog && let ParticleFog::Halo3(atmosphere) = &view.terms.fog {
                    let (extinction, inscatter) = compute_scattering(atmosphere, view.view.position, center);
                    (inscatter, extinction)
                } else {
                    ([0.0; 3], [1.0; 3])
                };
                for vertex in &mut four {
                    for (channel, factor) in vertex.color.iter_mut().zip(extinction) {
                        *channel *= factor;
                    }
                    [vertex.black_point, vertex.fade, vertex.palette] = extra;
                }
            }
            [0, 1, 2, 2, 1, 3].map(|at| four[at])
        }));
    }
}

pub(crate) fn volume_looks(definition: &Arc<LightVolumeDefinition>) -> impl Iterator<Item = (TrailSource, Arc<SpriteShader>)> + '_ {
    LightVolumeDefinition::elements(definition).filter_map(|definition| match &**definition {
        LightVolumeDefinition::Later(volume) if matches!(volume.game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach) => {
            Some((TrailSource::Volume, volume.shader.clone()))
        }
        LightVolumeDefinition::Later(_) => None,
        LightVolumeDefinition::Halo2(_) => None,
    })
}

/// Halo 2's glow volumes and liquid arcs use the classic quad material, with
/// one image slot per authored volume or arc.
pub(crate) struct ClassicVolumeFeed;

impl EffectFeed for ClassicVolumeFeed {
    fn gather(&self, view: &EffectView<'_>, seen: &dyn Fn(&FeedPart) -> bool, out: &mut EffectRecords) {
        let volumes = &view.sim.effects.volumes;
        let liquids = &view.sim.effects.liquids;
        let mut quads = Vec::new();
        for run in volumes.parts() {
            let LightVolumeDefinition::Halo2(_) = &**run.definition else { continue };
            let part = classic_part(&run);
            if seen(&part) {
                quads.clear();
                volumes.quads(run.key, view.view, 0.0, &mut quads);
                draw_classic(part, view, out, &quads);
            }
        }
        for run in liquids.parts() {
            let part = classic_part(&run);
            if seen(&part) {
                quads.clear();
                liquids.quads(run.key, view.view, &mut quads);
                draw_classic(part, view, out, &quads);
            }
        }
    }
}

fn classic_part<D: Send + Sync + 'static>(run: &blam_sim::effects::effect_world::RunningPart<'_, D>) -> FeedPart {
    FeedPart {
        key: run.key,
        cluster: run.cluster,
        look: DefinitionId::of(run.definition),
        element: 0,
        bounds: None,
        layer: SortLayer::NORMAL,
        center: run.bounds.center,
        offset: 0.0,
        bias: SortBias::default(),
    }
}

fn draw_classic(mut part: FeedPart, view: &EffectView<'_>, out: &mut EffectRecords, quads: &[VolumeQuad]) {
    for group in quads.chunk_by(|previous, next| previous.image == next.image) {
        part.element = group[0].image;
        draw_corners(&part, view, out, group.iter().flat_map(quad_corners));
    }
}

fn quad_corners(quad: &VolumeQuad) -> [CornerRecord; 4] {
    quad.corners.map(|(position, uv)| corner(position, uv, quad.color))
}

pub(crate) fn classic_volume_looks(build: &MaterialBuild<'_>, definition: &Arc<LightVolumeDefinition>) -> Vec<(DefinitionId, EffectMaterial)> {
    let LightVolumeDefinition::Halo2(volume) = &**definition else { return Vec::new() };
    let id = DefinitionId::of(definition);
    volume.volumes.iter().map(|volume| {
        let blend = if volume.fuzzy { AlphaBlendMode::Additive } else { AlphaBlendMode::PreMultipliedAlpha };
        (id.clone(), classic_look(build, volume.image.as_ref(), blend))
    }).collect()
}

pub(crate) fn liquid_looks(build: &MaterialBuild<'_>, definition: &Arc<LiquidDefinition>) -> Vec<(DefinitionId, EffectMaterial)> {
    let id = DefinitionId::of(definition);
    definition.arcs.iter().map(|arc| (id.clone(), classic_look(build, arc.image.as_ref(), AlphaBlendMode::PreMultipliedAlpha))).collect()
}

fn classic_look(build: &MaterialBuild<'_>, image: Option<&TagImage>, blend: AlphaBlendMode) -> EffectMaterial {
    let sampler = SamplerState::bilinear_clamp();
    let image = image.and_then(|image| {
        let key = build.tags.key(&image.bitmap).ok()?;
        build.textures.get(build.tags, &BitmapUse::Tag(key), image.image, TextureKind::D2, sampler)
    }).unwrap_or_else(|| TextureTable::constant(TextureKind::D2, [0; 4], sampler));
    EffectMaterial::Quads(Arc::new(QuadSource { look: QuadLook::Widget(blend), image, second: None }))
}

const FOG_TABLE: TargetRef = TargetRef::Frame(TargetId::FogTable);

/// Volumes use a bitmap or Reach's disc and fog at the profile center
/// (`lights\light_volume.hlsl`, lines 287–296).
const VOLUME_WGSL: &str = r#"
struct VolumeView {
    depth: vec4<f32>,
    fog_exposure: vec4<f32>,
    fog: array<vec4<f32>, 7>,
};
struct VolumeLook {
    volume_shape: vec4<f32>,
    volume_output: vec4<f32>,
};
@group(3) @binding(1) var<uniform> volume_look: VolumeLook;
@group(3) @binding(3) var<uniform> volume_view: VolumeView;
@group(1) @binding(0) var volume_map: texture_2d<f32>;
@group(1) @binding(1) var volume_sampler: sampler;
@group(1) @binding(2) var scene_depth: texture_depth_2d;
@group(1) @binding(4) var fog_table: texture_2d<f32>;
@group(1) @binding(5) var fog_sampler: sampler;

// CornerRecord is 12 scalar words; words 9..11 hold in-scatter in Halo 3,
// or the profile center from which Reach samples the fog table.
@group(2) @binding(0) var<storage, read> volume_corners: array<f32>;

struct VolumeVertex {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) add: vec3<f32>,
};

fn volume_fog(center: vec3<f32>) -> vec4<f32> {
    let direction = center - view.eye.xyz;
    let distance = length(direction);
    let lut0 = volume_view.fog[0];
    let lut1 = volume_view.fog[1];
    let lut2 = volume_view.fog[2];
    let z_geom = abs(direction.z) + 0.0001;
    let z_table = abs(clamp(center.z, lut0.z, lut0.w) - lut1.z) + 0.0001;
    let x = clamp(sqrt(distance * lut0.y * z_table / z_geom), 0.0, 1.0);
    let y = clamp(exp2(log2(max(center.z - lut0.z, 0.0001)) * lut2.x - lut2.y), 0.0, 1.0);
    let fog = textureSampleLevel(fog_table, fog_sampler, vec2<f32>(x, y), 0.0);
    let light0 = volume_view.fog[4];
    let light1 = volume_view.fog[5];
    let light2 = volume_view.fog[6];
    let scale = clamp((1.0 - fog.a - light2.z) / (1.0 - light2.z), 0.0, 1.0);
    let ratio = clamp(dot(direction / max(distance, 0.000001), light0.xyz) * light0.w + light1.w, 0.0, 1.0);
    let light = light1.xyz * pow(ratio, light2.x);
    return vec4<f32>(fog.rgb * fog.rgb + pow(max(scale, 0.0000001), light2.y) * light, fog.a);
}

@vertex
fn volume_vs(@builtin(vertex_index) vertex: u32) -> VolumeVertex {
    let at = vertex * 12u;
    let p = vec3<f32>(volume_corners[at], volume_corners[at + 1u], volume_corners[at + 2u]);
    let uv = vec2<f32>(volume_corners[at + 3u], volume_corners[at + 4u]);
    let rgba = vec4<f32>(volume_corners[at + 5u], volume_corners[at + 6u], volume_corners[at + 7u], volume_corners[at + 8u]);
    let extra = vec3<f32>(volume_corners[at + 9u], volume_corners[at + 10u], volume_corners[at + 11u]);
    let clip = to_clip(view.view_projection * vec4<f32>(p, 1.0));
    if volume_look.volume_output.x == 0.0 {
        return VolumeVertex(clip, uv, vec4<f32>(rgba.rgb * volume_view.fog_exposure.z, rgba.a), extra * volume_view.fog_exposure.w);
    }
    var fog = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if volume_view.fog_exposure.x != 0.0 {
        fog = volume_fog(extra);
    }
    return VolumeVertex(clip, uv, vec4<f32>(rgba.rgb * fog.a, rgba.a), fog.rgb * volume_view.fog_exposure.y);
}

fn volume_depth(z: f32) -> f32 {
    let terms = volume_view.depth;
    return (terms.x + z * terms.y) / (terms.z + z * terms.w);
}

fn volume_color(i: VolumeVertex) -> vec4<f32> {
    let shape = volume_look.volume_shape;
    var texel = textureSample(volume_map, volume_sampler, i.uv);
    let center = shape.x;
    if center > 0.0 {
        let delta = 2.0 * i.uv - vec2<f32>(1.0);
        let disc = pow(clamp(center - center * dot(delta, delta), 0.0, 1.0), shape.y);
        texel = vec4<f32>(vec3<f32>(disc), 1.0);
    }
    if shape.z > 0.0 {
        let at = clamp(vec2<i32>(i.clip.xy), vec2<i32>(0), vec2<i32>(textureDimensions(scene_depth)) - vec2<i32>(1));
        let behind = volume_depth(textureLoad(scene_depth, at, 0)) - volume_depth(i.clip.z);
        texel.a *= clamp(behind / shape.z, 0.0, 1.0);
    }
    let blended = texel * i.color;
    if shape.w != 0.0 {
        return vec4<f32>(mix(vec3<f32>(1.0), blended.rgb, blended.a), blended.a);
    }
    if volume_look.volume_output.x != 0.0 {
        return vec4<f32>(blended.rgb * blended.a + i.add, 1.0);
    }
    let alpha = select(1.0, blended.a, volume_look.volume_output.y != 0.0);
    return vec4<f32>((blended.rgb + i.add) * alpha, blended.a);
}

@fragment
fn volume_fs(i: VolumeVertex) -> @location(0) vec4<f32> {
    return volume_color(i);
}

struct VolumeTargets {
    @location(0) color: vec4<f32>,
    @location(1) dark: vec4<f32>,
};

@fragment
fn volume_dark_fs(i: VolumeVertex) -> VolumeTargets {
    let color = volume_color(i);
    return VolumeTargets(color, vec4<f32>(color.rgb * volume_look.volume_output.z, color.a));
}
"#;

#[derive(Clone, Default)]
pub(crate) struct VolumeMaterials {
    instances: HashMap<DefinitionId, u32>,
    order: Vec<u32>,
    can_fog: bool,
    dark: bool,
}

impl VolumeMaterials {
    pub(crate) fn load(cx: &LoadCx<'_>, sink: &mut SceneSink, looks: &[(TrailSource, Arc<SpriteShader>)]) -> Result<Self, LoadError> {
        let build = cx.materials()?;
        let wanted: std::collections::HashSet<_> = looks.iter()
            .filter(|(source, _)| *source == TrailSource::Volume)
            .map(|(_, shader)| DefinitionId::of(shader)).collect();
        let dark = matches!(cx.known_game()?, GameId::Halo3 | GameId::Halo3Odst);
        let mut loaded = Self { dark, ..Self::default() };
        for definition in &cx.effects.runnable().volumes {
            for element in LightVolumeDefinition::elements(definition) {
                let LightVolumeDefinition::Later(volume) = &**element else { continue };
                let id = DefinitionId::of(&volume.shader);
                if !wanted.contains(&id) || loaded.instances.contains_key(&id) || distorts(&volume.shader) {
                    continue;
                }
                let pass = volume_pass(build, volume.game, &volume.shader, volume.circular).map_err(LoadError::Failed)?;
                let instance = stream_instance(sink, Arc::new(StreamPass(pass)));
                loaded.instances.insert(id, instance);
                loaded.order.push(instance);
                loaded.can_fog |= volume.shader.reach_fog;
            }
        }
        Ok(loaded)
    }

    pub(crate) fn contains(&self, shader: &Arc<SpriteShader>) -> bool {
        self.instances.contains_key(&DefinitionId::of(shader))
    }

    pub(crate) fn rebase(&mut self, base: SceneBase) {
        for instance in self.instances.values_mut().chain(&mut self.order) {
            *instance += base.instance;
        }
    }

    pub(crate) fn stage<G: FeatureGame>(&self, cx: &FrameContext<'_>, warm: bool) -> Option<StageDesc> {
        if self.order.is_empty() {
            return None;
        }
        let terms = Arc::new(G::effect_terms(cx));
        let view = EffectView { sim: cx.sim, objects: cx.world.objects, time: cx.time, terms: &terms, view: &cx.input.view };
        let mut records = EffectRecords::default();
        let mut draws = Vec::new();
        let mut indices = Vec::new();
        if warm {
            records.corners.resize(3, CornerRecord::default());
            indices.extend(0..3);
            draws.extend(self.order.iter().map(|&instance| EffectStageDraw::new(instance, 0..3, None)));
        } else {
            let frustum = view.view.frustum();
            volume_records(&view, &|part| {
                self.instances.contains_key(&part.look)
                    && part.bounds.is_none_or(|sphere| frustum.iter().all(|plane| plane_distance(plane, sphere.center) >= -sphere.radius))
                    && match (&cx.visible.walk, part.cluster, part.bounds) {
                        (Some(walk), Some(_), Some(sphere)) => cx.visible.clusters.iter().any(|cluster| {
                            walk.region.test_sphere(*cluster, engine_point(sphere.center), sphere.radius)
                        }),
                        (Some(_), Some(cluster), None) => cx.visible.clusters.contains(&cluster),
                        _ => true,
                    }
            }, &mut records, true);
            for draw in records.draws {
                let Some(&instance) = self.instances.get(&draw.look) else { continue };
                let Some(end) = draw.base.checked_add(draw.count) else { continue };
                let start = indices.len() as u32;
                indices.extend(draw.base..end);
                draws.push(EffectStageDraw::new(instance, start..indices.len() as u32, draw.sort));
            }
        }
        if draws.is_empty() {
            return None;
        }
        let mut color = vec![TargetRef::Hdr];
        if self.dark {
            color.push(TargetRef::Frame(TargetId::Dark));
        }
        let targets = TargetSet { color, depth: Some(TargetRef::Depth), inputs: Vec::new() };
        let mut stage = transparents_stage(StageId::Transparents, targets, TRANSPARENT_ENTRY);
        if self.can_fog && matches!(&terms.fog, ParticleFog::Reach(_)) {
            stage.reads.push((FOG_TABLE, Read::Material));
        }
        let storage = StorageData::new(Arc::from(bytemuck::cast_slice(&records.corners)));
        Some(stage_with_effects(stage, Arc::new(EffectStage::new(draws, indices, storage, terms, &cx.input.view))))
    }
}

fn volume_pass(build: &MaterialBuild<'_>, game: GameId, shader: &SpriteShader, circular: Option<[f32; 2]>) -> Result<Arc<ShaderPass>, String> {
    static PROGRAM: LazyLock<[Arc<ShaderStage>; 3]> = LazyLock::new(|| {
        let source = format!("{DRAW_WGSL}{TO_CLIP_WGSL}{VOLUME_WGSL}");
        [
            ShaderStage::wgsl("light volume", source.clone(), "volume_vs"),
            ShaderStage::wgsl("light volume", source.clone(), "volume_fs"),
            ShaderStage::wgsl("light volume", source, "volume_dark_fs"),
        ]
    });
    let reach = game == GameId::HaloReach;
    let mut state = (Gen3Rules::HALO3.states)(StateRule::Effect, shader.blend);
    state.cull = CullKey::NONE;
    state.depth_write = false;
    if reach || shader.ldr_only {
        state.write_mask[1..].fill(0);
    }
    let [center, falloff] = circular.unwrap_or_default();
    let multiply = shader.blend == AlphaBlendMode::Multiply;
    let shape = [center, falloff, shader.depth_fade.unwrap_or(0.0), f32::from(multiply)];
    let dark_scale = if multiply || shader.blend == AlphaBlendMode::DoubleMultiply { 1.0 } else { 1.0 / 128.0 };
    let output = [f32::from(reach), f32::from(shader.blend == AlphaBlendMode::PreMultipliedAlpha), dark_scale, 0.0];
    let fogs = reach && shader.reach_fog;
    let fog_table = MaterialTexture::frame(FOG_TABLE, SamplerState::bilinear_clamp());
    let fragment = PROGRAM[if reach { 1 } else { 2 }].clone();
    let mut pass = ShaderPass::wgsl(PROGRAM[0].clone(), Some(fragment), &[TextureKind::D2; 3])
        .entry(TRANSPARENT_ENTRY)
        .layout(placeholder_layout().id())
        .state(state)
        .value("volume_shape", UniformValue::Vec4(shape))
        .value("volume_output", UniformValue::Vec4(output))
        .texture("scene_depth", MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()))
        .storage("volume_corners", StorageData::new(Arc::from([0u8; 48].as_slice())))
        .draw_values(&["volume_view", "fog_table"], Arc::new(move |draw, slots| {
            // depth 0, fog exposure 16, seven fog rows from byte 32.
            let mut rows = [[0.0; 4]; 9];
            rows[0] = draw.view.depth_to_distance();
            if !reach {
                let exposure = view_exposures(draw.frame);
                let illumination = if multiply { 1.0 } else { exposure.alt_exposure[1] };
                rows[1][2] = illumination / H3_RENDER_EXPOSURE;
                rows[1][3] = exposure.exposure[0];
            }
            if fogs && let Some(ParticleFog::Reach(fog)) = draw.effect.map(|effect| &effect.terms.fog) {
                rows[1] = [1.0, fog.exposure, 0.0, 0.0];
                rows[2..6].copy_from_slice(&fog.lut);
                rows[6..9].copy_from_slice(&fog.light);
                slots.texture(1, fog_table.clone());
            }
            slots.set(0, UniformValue::Rows(&rows));
        }));
    if let Some(map) = &shader.maps[0] {
        let sampler = baked_sampler(map.sampler, Some(game), build.anisotropy_level);
        if let Some(texture) = build.textures.get(build.tags, &map.bitmap, map.image, TextureKind::D2, sampler) {
            build.sink.texture(&texture, TextureKind::D2);
            pass = pass.texture("volume_map", texture);
        }
    }
    pass.build()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classic_volume_keeps_four_corners_and_the_sims_uv_order() {
        let corners = [([0.0; 3], [0.0, 0.0]), ([1.0; 3], [1.0, 0.0]), ([2.0; 3], [0.0, 1.0]), ([3.0; 3], [1.0, 1.0])];
        let color = [1.0, 0.8, 0.4, 0.5];
        let quad = VolumeQuad { corners, color, image: 5 };
        assert_eq!(quad_corners(&quad).map(|corner| (corner.position, corner.uv)), corners);
        assert_eq!(quad_corners(&quad).map(|corner| corner.color), [color; 4]);
    }
}
