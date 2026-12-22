//! Reach's object frame after the scene (OF-RE): the camo's bloom source and
//! the frame-end screen blur, as the GL preview's `Gen3State::draw` and
//! `finish_picture` do them, so the GL preview is their pixel oracle.
//!
//! - **The camo's bloom source** (`draw_camo`, `camo_bloom_source`,
//!   `gen3/pipeline/shaders/camo_bloom.frag`): with the bloom and the camo
//!   both on, the GL preview draws the camo a second time, over nothing
//!   (`camo_light`, cleared to 0) under the same state and depth, so that
//!   target holds the light the camo let through from what it hides; the
//!   bloom then takes `max(accumulation − camo light, 0)` as its source
//!   (into `scene_copy`), as the preview's backdrop blooms nowhere else.
//!   Here: [`CAMO_LIGHT`] cleared and the camo's pass drawn into it right
//!   after the camo stage (the same entry, its target the accumulation's
//!   format, so the same pipeline), the source full-screen into
//!   [`BLOOM_SOURCE`] before the bloom chain, and every bloom stage that
//!   read the accumulation reading it instead.
//! - **The blur** (`finish_picture`'s blur, `c_screen_postprocess::
//!   blur_display`, `shaders/blur.frag`, Reach's `Gen3BlurSpace::Encoded`):
//!   when the frame's area screen effects blur (`Gen3ScreenSettings::blur`:
//!   spread and cover), the finished picture is copied (`screen_copy`,
//!   upright) into [`POST_BEHIND`] and a 17 × 17 gaussian of it (weights
//!   `exp(−½|k/4|²)`, taps `k · spread · 8` pixels apart) is blended over
//!   the picture by `cover` (`SRC_ALPHA, ONE_MINUS_SRC_ALPHA`, colour only).
//!   Reach's picture holds the encoded values and the blur works on them
//!   as they are; `behind` is `NEAREST` and wraps (`Sampling::NEAREST`, no
//!   clamp), so a tap reads the texel under it, wrapped, in GL's window rows
//!   (from the bottom: turned here).
//!   The settings are sampled here as the GL frame samples them
//!   (`gen3_screen_settings`, its own onsets).
//!
//! - **The frame-end screen shaders** (S4-SCREEN,
//!   [`crate::render::screen_postprocess_reach`]): each `shader_screen` the sampled
//!   effects carry at the frame's end, drawn after the composite and before
//!   the blur (`Gen3ScreenShader::at_frame_end`, `finish_picture`'s loop);
//!   attached by [`ReachObjectPost::set_screen_shaders`] (the scene builder
//!   has the kit and the translator), placed each bake.
//!
//! The camo light is not leaned by distortions (the object frame applies
//! none).
use std::sync::{Arc, Mutex, PoisonError};

use crate::render::screen_postprocess_reach::is_bloom_stage;
use crate::render::render_lights_reach::screen_triangle;
use crate::render::views::object_view_reach::ReachObjectScene;
use crate::render::screen_postprocess_reach::ReachScreenShaders;
use crate::gpu_particle::light_volume_gpu_reach::position;
use crate::gpu_particle::light_volume_gpu_reach::put_target;
use blam_sim::render::render_view::camera_view_frame;
use blam_sim::effects::effects::EffectOnsets;
use crate::render::render::ModelGpuFrame;
use crate::render::render::frame_caches_off;
use blam_sim::effects::screen_effect::gen3_screen_settings;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_states::VertexLayoutId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_instance::PickId;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_stages::ClearValues;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::FrameDesc;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::TargetDesc;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::TargetSet;

/// The picture copied for the blur (`behind`).
pub const POST_BEHIND: TargetRef = TargetRef::Frame(13);
/// The light the camo let through (`camo_light`).
pub const CAMO_LIGHT: TargetRef = TargetRef::Frame(14);
/// The bloom's source in a frame with camo (`scene_copy`).
pub const BLOOM_SOURCE: TargetRef = TargetRef::Frame(15);
/// The blur's entry, and its triangle's tag (the screen composite's: no
/// other stage asks it for this entry).
pub const BLUR: EntryName = EntryName("reach object blur");
pub const BLUR_TAGS: DrawableTags = DrawableTags::SCREEN;
pub const BLUR_STAGE: &str = "reach object blur";
pub const BLUR_COPY_STAGE: &str = "reach object blur copy";
pub const CAMO_LIGHT_CLEAR_STAGE: &str = "reach object camo light clear";
pub const CAMO_LIGHT_STAGE: &str = "reach object camo light";
pub const BLOOM_SOURCE_STAGE: &str = "reach object camo bloom source";

/// `camo_bloom.frag` in WGSL: the accumulation (input 0) less the camo's
/// light (input 1), not below 0.
pub const BLOOM_SOURCE_WGSL: &str = r#"
@group(0) @binding(0) var input0: texture_2d<f32>;
@group(0) @binding(1) var input1: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<i32>(frag.xy);
    return max(textureLoad(input0, at, 0) - textureLoad(input1, at, 0), vec4<f32>(0.0));
}
"#;

/// The bloom source's fragment stage.
pub fn bloom_source_shader() -> ShaderStage {
    ShaderStage { label: "reach object camo bloom source", source: StageSource::Wgsl(Arc::from(BLOOM_SOURCE_WGSL)), entry: "fs_main".to_owned() }
}

/// `blur.frag` in WGSL, Reach's encoded space (module doc).
pub const BLUR_WGSL: &str = r#"
struct Draw {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    params: vec4<f32>,
    // xy: the spread, z: the cover.
    blur: vec4<f32>,
};
@group(0) @binding(0) var<uniform> draw: Draw;
@group(1) @binding(0) var behind: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
};

@vertex
fn vs_blur(@location(0) position: vec3<f32>) -> VsOut {
    var out: VsOut;
    out.clip = vec4<f32>(position.xy, 0.0, 1.0);
    return out;
}

// The texel GL's nearest, wrapping sample at window place `p` (rows from
// the bottom) reads, in this target's rows.
fn texel_at(p: vec2<f32>, size: vec2<i32>) -> vec2<i32> {
    let at = vec2<i32>(floor(p));
    let wrapped = ((at % size) + size) % size;
    return vec2<i32>(wrapped.x, size.y - 1 - wrapped.y);
}

@fragment
fn fs_blur(i: VsOut) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(behind));
    // `gl_FragCoord` in GL's window rows.
    let frag = vec2<f32>(i.clip.x, f32(size.y) - i.clip.y);
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    for (var y = -8; y <= 8; y++) {
        for (var x = -8; x <= 8; x++) {
            let at = vec2<f32>(f32(x), f32(y)) / 4.0;
            let weight = exp(-0.5 * dot(at, at));
            sum += textureLoad(behind, texel_at(frag + at * draw.blur.xy * 8.0, size), 0).rgb * weight;
            total += weight;
        }
    }
    return vec4<f32>(sum / total, draw.blur.z);
}
"#;

fn blur_stage_source(entry: &str) -> ShaderStage {
    ShaderStage { label: "reach object blur", source: StageSource::Wgsl(Arc::from(BLUR_WGSL)), entry: entry.to_owned() }
}

/// `draw_blur`'s state: `SRC_ALPHA, ONE_MINUS_SRC_ALPHA` into colour (the
/// picture's alpha, its coverage, kept), no depth.
pub fn blur_state() -> PassState {
    let over = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add };
    PassState {
        blend: [BlendKey::new(Some(wgpu::BlendState { color: over, alpha: over })); 4],
        depth_write: false,
        cull: CullKey::NONE,
        write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4],
        ..PassState::default()
    }
}

/// The blur's triangle: this frame's spread and cover.
pub struct ReachBlur {
    values: Mutex<[f32; 4]>,
    layout: VertexLayoutId,
    vertex: ShaderStage,
    fragment: ShaderStage,
}

impl MaterialPasses for ReachBlur {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == BLUR).then(|| PassRef { vertex: self.vertex.id(), fragment: Some(self.fragment.id()), layout: self.layout, interface: None, state: blur_state() })
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if entry == BLUR { vec![MaterialTexture::frame(POST_BEHIND, SamplerState::point_clamp())] } else { Vec::new() }
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let _ = draw;
        if entry != BLUR {
            return Vec::new();
        }
        self.values.lock().unwrap_or_else(PoisonError::into_inner).iter().flat_map(|value| value.to_le_bytes()).collect()
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.vertex, &self.fragment].into_iter().find(|stage| stage.id() == id).cloned()
    }
}

/// The post stages a Reach object frame carries.
pub struct ReachObjectPost {
    /// The blur's triangle and instance, for an object with screen effects.
    blur: Option<(Arc<ReachBlur>, u32)>,
    /// Whether the camo's bloom source is drawn (camo and bloom both on).
    camo_bloom: bool,
    onsets: Mutex<EffectOnsets>,
    visible: Mutex<Vec<(u32, f32)>>,
    frame_end: Mutex<usize>,
    /// The frame-end screen shaders ([`Self::set_screen_shaders`]).
    screen_shaders: Option<ReachScreenShaders>,
    pub notes: Vec<String>,
}

impl ReachObjectPost {
    /// The post stages for `frame`'s object in `built`: the blur where it
    /// has screen effects, the camo's bloom source when `camo_bloom` (the
    /// features' camo and bloom both on). None with neither.
    pub fn build(built: &mut ReachObjectScene, frame: &ModelGpuFrame, camo_bloom: bool, notes: &mut Vec<String>) -> Option<Self> {
        let camo_bloom = camo_bloom && built.materials.iter().any(|(_, material)| material.has_camo());
        let blur = (!frame.preview.gen3.screen_effects.is_empty()).then(|| {
            let scene = &mut built.scene;
            let layout = screen_triangle(MaterialId(0)).layout.id();
            let blur = Arc::new(ReachBlur { values: Mutex::new([0.0; 4]), layout, vertex: blur_stage_source("vs_blur"), fragment: blur_stage_source("fs_blur") });
            let material = MaterialId(scene.materials.len() as u32);
            scene.materials.push(MaterialEntry { passes: blur.clone() });
            scene.meshes.push(MeshEntry { desc: screen_triangle(material) });
            scene.instances.push(Instance {
                mesh: MeshId(scene.meshes.len() as u32 - 1),
                transform: IDENTITY_TRANSFORM,
                lighting: InstanceLighting::None,
                cubemap: None,
                fade: FadeRange::default(),
                cluster: None,
                tags: BLUR_TAGS,
                pick: PickId::NONE,
            });
            (blur, scene.instances.len() as u32 - 1)
        });
        if blur.is_none() && !camo_bloom {
            return None;
        }
        let own = vec![format!("post: blur {}, camo bloom source {camo_bloom}", blur.is_some())];
        notes.extend(own.iter().cloned());
        Some(Self { blur, camo_bloom, onsets: Mutex::new(EffectOnsets::default()), visible: Mutex::new(Vec::new()), frame_end: Mutex::new(0), screen_shaders: None, notes: own })
    }

    /// The frame-end screen shaders it draws
    /// ([`ReachScreenShaders::attach`] over the same scene); their notes
    /// join its own.
    pub fn set_screen_shaders(&mut self, shaders: Option<ReachScreenShaders>) {
        if let Some(own) = &shaders {
            self.notes.extend(own.shaders.notes.iter().cloned());
        }
        self.screen_shaders = shaders;
    }

    /// `frame`'s screen settings sampled (the GL frame's
    /// `gen3_screen_settings`, with onsets of its own), the blur set from
    /// them and the screen shaders placed for their list (globals at
    /// `size`).
    pub fn bake_at(&self, frame: &ModelGpuFrame, size: [u32; 2]) {
        let mut visible = Vec::new();
        if let Some((blur, instance)) = &self.blur {
            let mut onsets = self.onsets.lock().unwrap_or_else(PoisonError::into_inner);
            let values = |object: u8| frame.function_values_of_object(object);
            let view = camera_view_frame(&frame.camera);
            let bones = frame.bones.as_ref().map(|bones| bones.as_slice());
            let (screen, shaders) = gen3_screen_settings(&frame.preview.gen3.screen_effects, values, &mut onsets, bones, &view, frame.time);
            let undrawn = match &self.screen_shaders {
                Some(own) => {
                    own.bake(frame, &shaders, size, screen.stops());
                    visible.extend(own.instances());
                    own.undrawn()
                }
                None => shaders.iter().filter(|shader| shader.at_frame_end()).count(),
            };
            *self.frame_end.lock().unwrap_or_else(PoisonError::into_inner) = undrawn;
            if let Some(([across, down], cover)) = screen.blur() {
                *blur.values.lock().unwrap_or_else(PoisonError::into_inner) = [across, down, cover, 0.0];
                visible.push((*instance, 1.0));
            }
        }
        *self.visible.lock().unwrap_or_else(PoisonError::into_inner) = visible;
    }

    /// What the last bake draws.
    pub fn instances(&self) -> Vec<(u32, f32)> {
        self.visible.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// The frame-end screen shaders the last bake's settings carry that no
    /// screen shader material drew (all of them without
    /// [`Self::set_screen_shaders`]).
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
    pub fn frame_end_shaders(&self) -> usize {
        *self.frame_end.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The post stages into `frame` (module doc): the camo light after the
    /// camo, its source before the bloom (whose stages then read it), and
    /// after the composite the screen shaders' slots, then the active blur's
    /// copy and the blur draw stage.
    pub fn insert_stages(&self, frame: &mut FrameDesc) {
        let first_bloom = frame.stages.iter().position(|stage| is_bloom_stage(stage.name));
        if self.camo_bloom
            && let (Some(camo), Some(_)) = (position(frame, "reach object camo"), first_bloom)
        {
            put_target(frame, CAMO_LIGHT, TargetDesc { name: "reach object camo light", format: wgpu::TextureFormat::Rgba16Float, size: None });
            put_target(frame, BLOOM_SOURCE, TargetDesc { name: "reach object camo bloom source", format: wgpu::TextureFormat::Rgba16Float, size: None });
            let camo_stage = frame.stages[camo].clone();
            frame.stages.splice(camo + 1..camo + 1, [camo_light_clear_stage(), camo_light_stage(&camo_stage)]);
            let shader = bloom_source_shader();
            if let Some(at) = frame.stages.iter().position(|stage| is_bloom_stage(stage.name)) {
                frame.stages.insert(at, bloom_source_stage(shader.id()));
            }
            for stage in frame.stages.iter_mut().filter(|stage| is_bloom_stage(stage.name)) {
                for input in &mut stage.targets.inputs {
                    if *input == TargetRef::Hdr {
                        *input = BLOOM_SOURCE;
                    }
                }
            }
            frame.shaders.push(shader);
        }
        if let Some(at) = position(frame, "composite") {
            // `render_screen_shaders`, then the blur.
            let mut after = at + 1;
            if let Some(own) = &self.screen_shaders {
                after = own.insert_stages(frame, after);
            }
            if let Some((_, instance)) = &self.blur {
                put_target(frame, POST_BEHIND, TargetDesc { name: "reach object blur behind", format: wgpu::TextureFormat::Rgba8Unorm, size: None });
                // The blur draw is the only reader. Keep its stage and target;
                // the copy itself has no pipeline to warm.
                if frame_caches_off("campaign_post")
                    || self.visible.lock().unwrap_or_else(PoisonError::into_inner).iter().any(|(visible, _)| visible == instance)
                {
                    frame.stages.insert(after, blur_copy_stage());
                    after += 1;
                }
                frame.stages.insert(after, blur_stage());
            }
        }
    }
}

/// [`CAMO_LIGHT`] cleared to nothing.
fn camo_light_clear_stage() -> StageDesc {
    StageDesc {
        name: CAMO_LIGHT_CLEAR_STAGE,
        kind: StageKind::Clear,
        targets: TargetSet { color: vec![CAMO_LIGHT], depth: None, inputs: Vec::new() },
        clear: Some(ClearValues { color: Some([0.0; 4]), depth: None, stencil: None }),
        ..StageDesc::default()
    }
}

/// The camo stage again, into [`CAMO_LIGHT`] over the same depth.
fn camo_light_stage(camo: &StageDesc) -> StageDesc {
    StageDesc {
        name: CAMO_LIGHT_STAGE,
        targets: TargetSet { color: vec![CAMO_LIGHT], depth: camo.targets.depth, inputs: Vec::new() },
        clear: None,
        ..camo.clone()
    }
}

/// The bloom's source, full screen.
fn bloom_source_stage(shader: ShaderId) -> StageDesc {
    StageDesc {
        name: BLOOM_SOURCE_STAGE,
        kind: StageKind::FullScreen(shader),
        targets: TargetSet { color: vec![BLOOM_SOURCE], depth: None, inputs: vec![TargetRef::Hdr, CAMO_LIGHT] },
        select: Select { tags: DrawableTags(0), pass: PassFilter::All },
        ..StageDesc::default()
    }
}

/// `screen_copy`: the picture into [`POST_BEHIND`].
fn blur_copy_stage() -> StageDesc {
    StageDesc { name: BLUR_COPY_STAGE, kind: StageKind::Copy { from: TargetRef::Ldr.index(), to: POST_BEHIND.index() }, ..StageDesc::default() }
}

/// The blur over the picture.
fn blur_stage() -> StageDesc {
    StageDesc {
        name: BLUR_STAGE,
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Ldr], depth: None, inputs: Vec::new() },
        select: Select { tags: BLUR_TAGS, pass: PassFilter::All },
        entry: BLUR,
        order: DrawOrder::StateSorted,
        ..StageDesc::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}\n{source}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("the WGSL validates");
    }

    #[test]
    fn the_post_programs_validate() {
        validate(BLUR_WGSL);
        validate(BLOOM_SOURCE_WGSL);
    }

    /// The blur kernel's CPU twin: a tap's texel wraps and its rows turn;
    /// over stripes of 0 and 1 a column's blur is the white share of the
    /// kernel (about a half), the GL test's reading of the encoded space.
    #[test]
    fn the_blur_wraps_and_turns_rows_as_gl_reads_them() {
        let texel_at = |p: [f32; 2], size: [i32; 2]| {
            let at = [p[0].floor() as i32, p[1].floor() as i32];
            let wrapped = [at[0].rem_euclid(size[0]), at[1].rem_euclid(size[1])];
            [wrapped[0], size[1] - 1 - wrapped[1]]
        };
        assert_eq!(texel_at([-0.5, 0.5], [32, 4]), [31, 3], "left of the picture wraps to its right; GL's row 0 is our last");
        assert_eq!(texel_at([3.5, 4.5], [32, 4]), [3, 3], "a row past the top wraps to the bottom");
        let stripes = |x: i32| if x % 2 == 0 { 1.0 } else { 0.0 };
        let (mut sum, mut total) = (0.0f32, 0.0f32);
        for y in -8..=8 {
            for x in -8..=8 {
                let at = [x as f32 / 4.0, y as f32 / 4.0];
                let weight = (-0.5 * (at[0] * at[0] + at[1] * at[1])).exp();
                // Spread 0.5: taps a texel apart.
                let texel = texel_at([16.5 + at[0] * 0.5 * 8.0, 2.5 + at[1] * 0.5 * 8.0], [32, 4]);
                sum += stripes(texel[0]) * weight;
                total += weight;
            }
        }
        let share = sum / total;
        assert!((share - 0.5).abs() < 0.05, "{share}");
    }

    /// With camo and bloom: the camo light after the camo, its source before
    /// the bloom, the bloom stages reading it, the composite still reading
    /// the accumulation; with the blur, the copy and the blur after the
    /// composite. The control: without camo bloom the chain reads the
    /// accumulation.
    #[test]
    fn the_post_stages_take_their_places() {
        let stage = |name, inputs: Vec<TargetRef>| StageDesc { name, targets: TargetSet { inputs, ..TargetSet::default() }, ..StageDesc::default() };
        let base = || FrameDesc {
            stages: vec![
                stage("transparents", Vec::new()),
                stage("reach object camo", Vec::new()),
                stage("reach bloom downsample", vec![TargetRef::Hdr]),
                stage("reach bloom curve", vec![TargetRef::Frame(11)]),
                stage("composite", vec![TargetRef::Hdr, TargetRef::Depth]),
            ],
            ..FrameDesc::default()
        };
        let post = |camo_bloom: bool, blur: bool| ReachObjectPost {
            blur: blur.then(|| {
                (Arc::new(ReachBlur { values: Mutex::new([0.0; 4]), layout: screen_triangle(MaterialId(0)).layout.id(), vertex: blur_stage_source("vs_blur"), fragment: blur_stage_source("fs_blur") }), 0)
            }),
            camo_bloom,
            onsets: Mutex::new(EffectOnsets::default()),
            visible: Mutex::new(if blur { vec![(0, 1.0)] } else { Vec::new() }),
            frame_end: Mutex::new(0),
            screen_shaders: None,
            notes: Vec::new(),
        };
        let mut frame = base();
        post(true, true).insert_stages(&mut frame);
        let names: Vec<_> = frame.stages.iter().map(|stage| stage.name).collect();
        assert_eq!(
            names,
            ["transparents", "reach object camo", CAMO_LIGHT_CLEAR_STAGE, CAMO_LIGHT_STAGE, BLOOM_SOURCE_STAGE, "reach bloom downsample", "reach bloom curve", "composite", BLUR_COPY_STAGE, BLUR_STAGE]
        );
        let find = |frame: &FrameDesc, name: &str| frame.stages.iter().find(|stage| stage.name == name).cloned().unwrap();
        assert_eq!(find(&frame, "reach bloom downsample").targets.inputs, [BLOOM_SOURCE]);
        assert_eq!(find(&frame, "composite").targets.inputs, [TargetRef::Hdr, TargetRef::Depth]);
        assert_eq!(find(&frame, CAMO_LIGHT_STAGE).targets.color, [CAMO_LIGHT]);
        assert_eq!(frame.shaders.len(), 1);
        let TargetRef::Frame(behind) = POST_BEHIND else { unreachable!() };
        assert_eq!(frame.targets[behind as usize].format, wgpu::TextureFormat::Rgba8Unorm, "the copy needs the picture's format");
        let mut plain = base();
        post(false, false).insert_stages(&mut plain);
        assert_eq!(find(&plain, "reach bloom downsample").targets.inputs, [TargetRef::Hdr]);
        assert_eq!(plain.stages.len(), 5);
    }

    /// With screen shaders, their slot's copy, under, draw and encode come
    /// right after the composite, then the blur's copy and draw
    /// (`render_screen_shaders`, then the blur); their targets at the fixed
    /// slots in their formats. The control: without them the blur follows
    /// the composite.
    #[test]
    fn the_screen_shaders_come_before_the_blur() {
        use crate::render::screen_postprocess_reach::SCREEN_SHADER_COPY;
        use crate::render::screen_postprocess_reach::SCREEN_SHADER_LIGHT;
        use crate::render::screen_postprocess::COPY_STAGES;
        use crate::render::screen_postprocess::DRAW_STAGES;
        use crate::render::screen_postprocess::ENCODE_STAGES;
        use crate::render::screen_postprocess::SCREEN_COPY_FORMAT;
        use crate::render::screen_postprocess::SCREEN_LIGHT_FORMAT;
        use crate::render::screen_postprocess::ScreenShaders;
        use crate::render::screen_postprocess::UNDER_STAGES;
        let stage = |name| StageDesc { name, ..StageDesc::default() };
        let base = || FrameDesc { stages: vec![stage("transparents"), stage("composite")], ..FrameDesc::default() };
        let post = |shaders: bool| ReachObjectPost {
            blur: Some((Arc::new(ReachBlur { values: Mutex::new([0.0; 4]), layout: screen_triangle(MaterialId(0)).layout.id(), vertex: blur_stage_source("vs_blur"), fragment: blur_stage_source("fs_blur") }), 0)),
            camo_bloom: false,
            onsets: Mutex::new(EffectOnsets::default()),
            visible: Mutex::new(vec![(0, 1.0)]),
            frame_end: Mutex::new(0),
            screen_shaders: shaders.then(|| ReachScreenShaders { shaders: ScreenShaders::with_slots(1) }),
            notes: Vec::new(),
        };
        let mut frame = base();
        post(true).insert_stages(&mut frame);
        let names: Vec<_> = frame.stages.iter().map(|stage| stage.name).collect();
        assert_eq!(names, ["transparents", "composite", COPY_STAGES[0], UNDER_STAGES[0], DRAW_STAGES[0], ENCODE_STAGES[0], BLUR_COPY_STAGE, BLUR_STAGE]);
        let slot = |target: TargetRef| match target {
            TargetRef::Frame(index) => index as usize,
            other => panic!("{other:?}"),
        };
        assert_eq!(frame.targets[slot(SCREEN_SHADER_COPY)].format, SCREEN_COPY_FORMAT);
        assert_eq!(frame.targets[slot(SCREEN_SHADER_LIGHT)].format, SCREEN_LIGHT_FORMAT);
        assert_eq!(frame.targets[slot(POST_BEHIND)].format, wgpu::TextureFormat::Rgba8Unorm, "the blur's target kept beside them");
        let mut plain = base();
        post(false).insert_stages(&mut plain);
        let names: Vec<_> = plain.stages.iter().map(|stage| stage.name).collect();
        assert_eq!(names, ["transparents", "composite", BLUR_COPY_STAGE, BLUR_STAGE]);
    }

    #[test]
    fn the_blur_copies_only_when_its_instance_is_visible() {
        use crate::render::render::FRAME_PART_OFF;

        let post = ReachObjectPost {
            blur: Some((Arc::new(ReachBlur { values: Mutex::new([0.0; 4]), layout: screen_triangle(MaterialId(0)).layout.id(), vertex: blur_stage_source("vs_blur"), fragment: blur_stage_source("fs_blur") }), 1)),
            camo_bloom: false,
            onsets: Mutex::new(EffectOnsets::default()),
            visible: Mutex::new(vec![(0, 1.0)]),
            frame_end: Mutex::new(0),
            screen_shaders: None,
            notes: Vec::new(),
        };
        let stages = || {
            let mut frame = FrameDesc { stages: vec![StageDesc { name: "composite", ..StageDesc::default() }], ..FrameDesc::default() };
            post.insert_stages(&mut frame);
            let TargetRef::Frame(behind) = POST_BEHIND else { unreachable!() };
            assert_eq!(frame.targets[behind as usize].format, wgpu::TextureFormat::Rgba8Unorm);
            frame.stages.iter().map(|stage| stage.name).collect::<Vec<_>>()
        };
        assert_eq!(stages(), ["composite", BLUR_STAGE]);
        post.visible.lock().unwrap().push((1, 1.0));
        assert_eq!(stages(), ["composite", BLUR_COPY_STAGE, BLUR_STAGE]);
        post.visible.lock().unwrap().clear();
        assert_eq!(stages(), ["composite", BLUR_STAGE]);

        let previous = FRAME_PART_OFF.replace(Some("campaign_post"));
        let baseline = stages();
        FRAME_PART_OFF.set(previous);
        assert_eq!(baseline, ["composite", BLUR_COPY_STAGE, BLUR_STAGE]);
    }

    /// The blur adds over the picture's colour and keeps its alpha.
    #[test]
    fn the_blur_keeps_the_pictures_coverage() {
        assert_eq!(blur_state().write_mask[0], wgpu::ColorWrites::COLOR.bits() as u8);
    }
}
