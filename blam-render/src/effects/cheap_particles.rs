//! One draw of the world's cheap-particle pool, from the current view.

use std::sync::{Arc, LazyLock};

use blam_shade::engine_constants::DRAW_WGSL;
use blam_shade::interface::TextureKind;
use blam_shade::stage::ShaderStage;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::effects::cheap_particles_reach::{CheapVertex, MOST_PARTICLES};
use blam_sim::render_methods::render_method_forms::DefaultImage;

use super::effect_feed::{EffectStage, EffectStageDraw, stage_with_effects};
use crate::gpu_particle::common_gpu::{StreamPass, stream_instance};
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::rasterizer::rasterizer_states::{BlendKey, PassState};
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render::render_frame_ids::StageId;
use crate::render::render_frame_slots::{Halo4Slot, ReachSlot};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_lights_reach::carrier_shown;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOrder, DrawStage, StageDesc, TargetRef, TargetSet};
use crate::render::render_view_features::{FeatureGame, view_exposures};
use crate::render::views::game_views::{Halo4Game, ReachGame};
use crate::render_methods::render_method_submit::{EntryName, StorageData};
use crate::render_methods::shader_pass::ShaderPass;

#[path = "cheap_particle_collision.rs"]
mod collision;

const ENTRY: EntryName = EntryName("cheap_particles");
const WARM_TRIANGLE: [[f32; 4]; 9] = [[0.0; 4]; 9];
const CORNERS_PER_PARTICLE: usize = 6;

// The three vec4 rows are place, UV/layer and color, at offsets 0, 16 and 32.
const SHADER: &str = r#"
struct CheapCorner {
    place: vec4<f32>,
    uv_layer: vec4<f32>,
    color: vec4<f32>,
};
@group(1) @binding(0) var render_texture: texture_2d_array<f32>;
@group(1) @binding(1) var render_sampler: sampler;
@group(2) @binding(0) var<storage, read> cheap_corners: array<CheapCorner>;
@group(3) @binding(3) var<uniform> cheap_exposure: vec4<f32>;

struct CheapOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) layer: i32,
};

@vertex
fn cheap_vs(@builtin(vertex_index) index: u32) -> CheapOut {
    let corner = cheap_corners[index];
    let clip = view.view_projection * corner.place;
    let layer = clamp(i32(floor(corner.uv_layer.z + 0.5)), 0, i32(textureNumLayers(render_texture)) - 1);
    return CheapOut(clip, corner.uv_layer.xy, corner.color, layer);
}

@fragment
fn cheap_fs(i: CheapOut) -> @location(0) vec4<f32> {
    let texel = textureSampleBias(render_texture, render_sampler, i.uv, i.layer, -0.5) * i.color;
    return vec4<f32>(texel.rgb * mix(cheap_exposure.x, cheap_exposure.y, texel.a), texel.a);
}
"#;

#[derive(Clone)]
pub struct CheapParticles {
    instance: u32,
    collision: Arc<collision::CollisionProgram>,
}

impl CheapParticles {
    pub(crate) fn new(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(image) = cx.effects.cheap.library().and_then(|library| library.render.as_ref()) else { return Ok(None) };
        let sampler = SamplerState { filter: Filter::Trilinear, ..SamplerState::point_clamp() };
        let build = cx.materials()?;
        // TextureTable keys by the kit, tag version and stored image. A closed
        // world's library address can be reused without reusing its texture.
        let texture = build.textures.bitmap(cx.tags, Some(&image.bitmap), DefaultImage::Black, TextureKind::D2Array, sampler);
        build.sink.texture(&texture, TextureKind::D2Array);
        static PROGRAM: LazyLock<[Arc<ShaderStage>; 2]> = LazyLock::new(|| {
            let source: Arc<str> = format!("{DRAW_WGSL}{SHADER}").into();
            ["cheap_vs", "cheap_fs"].map(|entry| ShaderStage::wgsl("cheap particles", source.clone(), entry))
        });
        let pass = ShaderPass::wgsl(PROGRAM[0].clone(), Some(PROGRAM[1].clone()), &[TextureKind::D2Array])
            .entry(ENTRY)
            .layout(placeholder_layout().id())
            .state(PassState::blended(BlendKey::new(Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING))))
            .texture("render_texture", texture)
            .storage("cheap_corners", StorageData::new(Arc::from(bytemuck::cast_slice(&WARM_TRIANGLE))))
            .draw_values(&["cheap_exposure"], Arc::new(|draw, slots| {
                let exposure = view_exposures(draw.frame);
                let lit = exposure.exposure[0];
                let illum = if draw.frame.game.reach().is_some() { lit } else { exposure.alt_exposure[1] };
                slots.set(0, UniformValue::Vec4([lit, illum, 0.0, 0.0]));
            }))
            .build()
            .map_err(LoadError::Failed)?;
        let instance = stream_instance(sink, Arc::new(StreamPass(pass)));
        Ok(Some(Self { instance, collision: Arc::default() }))
    }

    fn stage<G: FeatureGame>(&self, cx: &FrameContext<'_>, rows: &[[f32; 4]]) -> StageDesc {
        let count = (rows.len() / 3) as u32;
        let effect = EffectStage::new(
            vec![EffectStageDraw::new(self.instance, 0..count, None)],
            (0..count).collect(),
            StorageData::new(Arc::from(bytemuck::cast_slice(rows))),
            Arc::new(G::effect_terms(cx)),
            &cx.input.view,
        );
        let draw = DrawStage { entry: ENTRY, order: DrawOrder::AsListed, ..DrawStage::default() };
        let stage = StageDesc {
            targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            depth_read_only: true,
            ..StageDesc::draw(StageId::CheapParticles, draw)
        };
        stage_with_effects(stage, Arc::new(effect))
    }

    fn live<G: FeatureGame>(&self, cx: &FrameContext<'_>) -> Option<StageDesc> {
        let mut corners = Vec::new();
        let objects = cx.world.objects.objects();
        cx.sim.effects.cheap.vertices_shown(&cx.input.view, &|object| carrier_shown(cx.input, objects, object), &mut corners);
        debug_assert!(corners.len() <= MOST_PARTICLES * CORNERS_PER_PARTICLE);
        (!corners.is_empty()).then(|| self.stage::<G>(cx, &corners.into_iter().flat_map(corner_rows).collect::<Vec<_>>()))
    }
}

impl LayerOutput for CheapParticles {
    fn rebase(&mut self, base: SceneBase) {
        self.instance += base.instance;
    }
}

fn corner_rows(corner: CheapVertex) -> [[f32; 4]; 3] {
    let [x, y, z] = corner.place;
    let [u, v, layer] = corner.texcoord;
    [[x, y, z, 1.0], [u, v, layer, 0.0], corner.color]
}

// The cheap pool is outside the sorted transparents (Reach 0x140834490,
// Halo 4 0x140C711C1); the game recipes put it before splashes/distortion.
impl FrameFeature<ReachGame> for CheapParticles {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        if let Some(stage) = self.live::<ReachGame>(cx) {
            out.push(ReachSlot::CheapParticles, stage);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        out.push(ReachSlot::CheapParticles, self.stage::<ReachGame>(cx, &WARM_TRIANGLE));
    }
}

impl FrameFeature<Halo4Game> for CheapParticles {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        if let Some((surface, step)) = cx.sim.effects.cheap.collision_capture(&cx.input.view) {
            // Both opaque targets are ready here; water and transparent
            // depth writes later in the frame do not replace both together.
            out.push(Halo4Slot::StaticLighting, collision::capture_stage(self.collision.clone(), surface.clone(), surface.generation(), step));
        }
        if let Some(stage) = self.live::<Halo4Game>(cx) {
            out.push(Halo4Slot::CheapParticles, stage);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        out.push(Halo4Slot::StaticLighting, StageDesc::hook(StageId::CheapParticles, self.collision.clone()));
        out.push(Halo4Slot::CheapParticles, self.stage::<Halo4Game>(cx, &WARM_TRIANGLE));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_particle_entries_share_the_view_declaration() {
        let text = format!("{DRAW_WGSL}{SHADER}");
        let module = naga::front::wgsl::parse_str(&text).unwrap_or_else(|error| panic!("{}", error.emit_to_string(&text)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module).unwrap();
        assert!(["cheap_vs", "cheap_fs"].iter().all(|&name| module.entry_points.iter().any(|entry| entry.name == name)));
    }

    #[test]
    fn the_texture_layer_is_in_the_third_component_of_the_second_row() {
        let rows = corner_rows(CheapVertex { place: [1.0, 2.0, 3.0], texcoord: [0.25, 0.75, 17.0], color: [0.0, 0.5, 1.0, 0.25] });
        assert_eq!(size_of_val(&rows), 48);
        assert_eq!(rows, [[1.0, 2.0, 3.0, 1.0], [0.25, 0.75, 17.0, 0.0], [0.0, 0.5, 1.0, 0.25]]);
    }
}
