//! Distortion accumulation and resolve for Halo 3 and later.

use std::sync::{Arc, LazyLock};

use blam_tags::game::GameId;
use crate::effects::effect_feed::{DrawSlot, EffectLayer, EffectStage, stage_with_effects, warm_effect_batch};
use crate::effects::particle_emitter::screen_constants;
use crate::effects::particle_emitter_material::ParticleMaterial;
use crate::effects::tracers_halo4::H4Trails;
use crate::gpu_particle::particle_block_halo4::H4Particles;
use crate::gpu_particle::trail_material::TrailLayer;
use crate::main::preview_load::{LayerOutput, SceneBase};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::{Halo3Slot, Halo4Slot, ReachSlot};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_instance::DrawableTags;
use crate::render::render_stages::{Content, DrawOverrides, DrawStage, FullScreenShader, FullScreenStage, OverrideValue, Read, TargetSize};
use crate::render::render_view_features::FeatureGame;
use crate::render::views::game_views::{Halo3Game, Halo4Game, ReachGame};

use blam_shade::stage::ShaderStage;
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, PassState};
use crate::render::render_stages::{ClearValues, StageDesc, StageView, TargetDesc, TargetRef, TargetSet};
use crate::render_methods::render_method_submit::EntryName;

/// The entry point distortion particles answer.
pub const DISTORTION_ENTRY: EntryName = EntryName("fx_distortion");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DistortionRules {
    pub size: TargetSize,
    pub format: wgpu::TextureFormat,
    pub signed: bool,
    pub depth_test: bool,
}

impl DistortionRules {
    // Row 50 in Halo 4 (0x1427842E0) and H2A (0x142788740): view scale
    // (1, 1), DXGI format 24, the 10-bit UNORM buffer.
    pub const HALO4: Self = Self { size: TargetSize::View, format: wgpu::TextureFormat::Rgb10a2Unorm, signed: false, depth_test: false };
}

pub struct Distortion {
    pub rules: DistortionRules,
    particles: Option<EffectLayer>,
    trails: Option<TrailLayer>,
    native_particles: Option<H4Particles>,
    native_trails: Option<H4Trails>,
}

const MAP: TargetRef = TargetRef::Frame(TargetId::Distortion);
const SNAPSHOT: TargetRef = TargetRef::Frame(TargetId::DistortionSource);

impl Distortion {
    pub fn of_layers(rules: DistortionRules, particles: Option<EffectLayer>, trails: Option<TrailLayer>) -> Self {
        Self { rules, particles, trails, native_particles: None, native_trails: None }
    }

    pub fn with_native(mut self, particles: Option<H4Particles>, trails: Option<H4Trails>) -> Self {
        self.rules = DistortionRules::HALO4;
        self.native_particles = particles;
        self.native_trails = trails;
        self
    }

    /// Read by the frame's shader registration at load.
    pub fn shader(&self) -> Arc<ShaderStage> {
        distortion_apply_shader()
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        let format = if self.rules.format == wgpu::TextureFormat::Rg16Unorm && !cx.caps.unorm16 {
            wgpu::TextureFormat::Rg16Float
        } else {
            self.rules.format
        };
        out.push(TargetDesc { id: TargetId::Distortion, format, size: self.rules.size });
        out.push(TargetDesc::full(TargetId::DistortionSource, cx.caps.hdr));
    }

    fn stages<G: FeatureGame>(&self, cx: &FrameContext<'_>, out: &mut StageList<G>, map: G::Slot, apply: G::Slot) {
        let particles = self.particles.as_ref().and_then(|particles| particles.distortion::<G>(cx));
        let trails = self.trails.as_ref().and_then(|trails| trails.distortion::<G>(cx));
        let native_particles = self.native_particles.as_ref().and_then(|particles| particles.distortion(cx));
        let native_trails = self.native_trails.as_ref().and_then(|trails| trails.distortion(cx));
        self.push_stages(cx, out, map, apply, [particles, trails, native_particles, native_trails].into_iter().flatten());
    }

    fn warm<G: FeatureGame>(&self, cx: &FrameContext<'_>, out: &mut StageList<G>, map: G::Slot, apply: G::Slot) {
        // Particles and trails share the map. Both register their materials
        // on effect instances at load, even when no emitter lives yet.
        let instances = cx.world.instances.iter().filter_map(|(slot, instance)| {
            if !instance.tags.intersects(DrawableTags::PARTICLES) {
                return None;
            }
            let material = cx.world.mesh(instance.mesh).desc.parts.first()?.material;
            let passes = cx.world.material(material).passes.as_ref();
            let particle = (passes as &dyn std::any::Any).downcast_ref::<ParticleMaterial>()?;
            (particle.slot() == DrawSlot::Distortion).then_some(slot)
        });
        let effects = warm_effect_batch(&cx.input.view, Arc::new(G::effect_terms(cx)), instances);
        let particles = self.native_particles.as_ref().and_then(|particles| particles.warm_distortion(cx));
        let trails = self.native_trails.as_ref().and_then(|trails| trails.warm_distortion(cx));
        self.push_stages(cx, out, map, apply, [effects, particles, trails].into_iter().flatten());
    }

    fn push_stages<G: FeatureGame>(
        &self,
        cx: &FrameContext<'_>,
        out: &mut StageList<G>,
        map: G::Slot,
        apply: G::Slot,
        records: impl IntoIterator<Item = Arc<EffectStage>>,
    ) {
        let mut records = records.into_iter().peekable();
        if records.peek().is_none() {
            return;
        }
        let native = matches!(cx.world.assets.game, Some(GameId::Halo4 | GameId::Halo2Amp));
        let overrides = native.then(|| {
            // The kit's distortion particle shader multiplies the map's
            // displacement by pixels/unit (z), then divides its result by
            // width and height (xy).
            let [width, height, projection] = screen_constants(&cx.input.view);
            Arc::new(DrawOverrides {
                values: vec![(None, "psDistortionScreenConstants", OverrideValue::Vec4([width, height, projection, 0.0]))],
                ..DrawOverrides::default()
            })
        });
        let draw = DrawStage { entry: DISTORTION_ENTRY, overrides, ..DrawStage::default() };
        // 0x140C73400 clears row 50 to 0.5. Its 10-bit value is the
        // 511/1023 that explicit pass 37 subtracts (0x14277FA98).
        let rest = if native { 511.0 / 1023.0 } else if self.rules.signed { 0.0 } else { 0.5 };
        let mut stage_view = cx.input.view;
        stage_view.size = self.rules.size.at(stage_view.size);
        let mut stage = StageDesc {
            targets: TargetSet { color: vec![MAP], depth: None, inputs: Vec::new() },
            clear: Some(ClearValues { color: Some([rest, rest, 0.0, 0.0]), ..ClearValues::default() }),
            view: Some(Arc::new(StageView { view: stage_view, visible: None, viewport: None })),
            reads: vec![(TargetRef::Depth, Read::Material)],
            ..StageDesc::draw(StageId::DistortionAccumulate, draw)
        };
        for mut records in records {
            // A full-size depth buffer cannot be attached to a half-size
            // target. The particle shader tests the corresponding texel.
            Arc::make_mut(&mut records).distortion_depth_test = self.rules.depth_test;
            stage = stage_with_effects(stage, records);
        }
        out.push(map, stage);
        out.push(apply, StageDesc::copy(StageId::DistortionCopy, TargetRef::Hdr, SNAPSHOT));
        // The centered UNORM encoding rounds 0.5 up one half-step.
        let stored_rest = if self.rules.format == wgpu::TextureFormat::Rg16Unorm && cx.caps.unorm16 {
            32768.0 / 65535.0
        } else {
            rest as f32
        };
        let unfiltered = u8::from(cx.world.assets.game == Some(GameId::HaloReach)) as f32;
        let draw = FullScreenStage {
            shader: FullScreenShader::Pass(self.shader()),
            // H4 explicit 37 converts offsets to pixels at 1/4 of the
            // window's size (0x140C87BD0), then samples in pixel coordinates.
            constants: Some(Arc::from([[stored_rest, unfiltered, if native { 0.25 } else { 1.0 }, 0.0]])),
        };
        out.push(apply, StageDesc {
            targets: TargetSet { color: vec![TargetRef::Hdr], depth: None, inputs: vec![MAP, SNAPSHOT] },
            // A zero offset discards the fragment.
            content: Content::Keep,
            ..StageDesc::full_screen(StageId::DistortionApply, draw)
        });
    }
}

impl LayerOutput for Distortion {
    fn rebase(&mut self, at: SceneBase) {
        if let Some(particles) = &mut self.particles {
            particles.rebase(at);
        }
        if let Some(trails) = &mut self.trails {
            trails.rebase(at);
        }
        if let Some(particles) = &mut self.native_particles {
            particles.rebase(at);
        }
        if let Some(trails) = &mut self.native_trails {
            trails.rebase(at);
        }
    }
}

macro_rules! distortion_feature {
    ($game:ty, $map:expr, $apply:expr) => {
        impl FrameFeature<$game> for Distortion {
            fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
                self.targets(cx, out);
            }

            fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<$game>) {
                self.stages::<$game>(cx, out, $map, $apply);
            }

            fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<$game>) {
                self.warm::<$game>(cx, out, $map, $apply);
            }
        }
    };
}

distortion_feature!(Halo3Game, Halo3Slot::DistortionMap, Halo3Slot::DistortionApply);
distortion_feature!(ReachGame, ReachSlot::DistortionMap, ReachSlot::DistortionApply);
distortion_feature!(Halo4Game, Halo4Slot::DistortionMap, Halo4Slot::DistortionApply);

pub fn distortion_apply_shader() -> Arc<ShaderStage> {
    static APPLY: LazyLock<Arc<ShaderStage>> = LazyLock::new(|| {
        ShaderStage::wgsl("distortion apply", APPLY_WGSL, "fs_distortion_apply")
    });
    APPLY.clone()
}

/// A distortion particle's draw state: added into the target, no depth test
/// or write (`setup_targets_distortion(.., false)`), both faces.
pub(crate) fn distortion_state() -> PassState {
    let add = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
    PassState {
        blend: [BlendKey::new(Some(wgpu::BlendState { color: add, alpha: add })); 4],
        depth_write: false,
        depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
        cull: CullKey::NONE,
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4],
        ..PassState::default()
    }
}

const APPLY_WGSL: &str = r#"
@group(0) @binding(0) var displacement_map: texture_2d<f32>;
@group(0) @binding(1) var scene_copy: texture_2d<f32>;
// Rest offset as stored by the attachment, and point sampling for Reach.
@group(0) @binding(2) var<uniform> rules: vec4<f32>;

// One texel of `map`'s top-left `extent`, clamped inside it, less `rest`.
fn texel(map: texture_2d<f32>, at: vec2<i32>, extent: vec2<i32>, rest: vec4<f32>) -> vec4<f32> {
    return textureLoad(map, clamp(at, vec2<i32>(0), extent - vec2<i32>(1)), 0) - rest;
}

// A bilinear, clamped read of `map`'s top-left `extent` texels at `uv`
// (0..1 across them), each texel less `rest` first, so a field at rest
// reads exactly zero.
fn bilinear(map: texture_2d<f32>, uv: vec2<f32>, extent: vec2<i32>, rest: vec4<f32>) -> vec4<f32> {
    let p = uv * vec2<f32>(extent) - vec2<f32>(0.5);
    let base = floor(p);
    let f = p - base;
    let i = vec2<i32>(base);
    let a = texel(map, i, extent, rest);
    let b = texel(map, i + vec2<i32>(1, 0), extent, rest);
    let c = texel(map, i + vec2<i32>(0, 1), extent, rest);
    let d = texel(map, i + vec2<i32>(1, 1), extent, rest);
    return mix(mix(a, b, vec4<f32>(f.x)), mix(c, d, vec4<f32>(f.x)), vec4<f32>(f.y));
}

@fragment
fn fs_distortion_apply(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let full = vec2<i32>(textureDimensions(scene_copy));
    let uv = frag.xy / vec2<f32>(full);
    let drawn = vec2<i32>(textureDimensions(displacement_map));
    let rest = vec4<f32>(rules.xx, 0.0, 0.0);
    let displacement = bilinear(displacement_map, uv, drawn, rest).xy;
    if (dot(displacement, displacement) <= 0.0) {
        discard;
    }
    // The game's v runs down the frame, these rows up.
    let moved = uv + vec2<f32>(displacement.x, -displacement.y) * rules.z;
    if (rules.y > 0.5) {
        return texel(scene_copy, vec2<i32>(moved * vec2<f32>(full)), full, vec4<f32>(0.0));
    }
    return bilinear(scene_copy, moved, full, vec4<f32>(0.0));
}
"#;
