//! What the passes over the finished scene are made of, and two of them: the
//! light shafts of Halo 3 and the shaders of screen effects.
//!
//! There are two kinds of pass. `ScreenPass` is a fragment text of ours over
//! frame targets and rows of constants: a full-screen stage, without a mesh or
//! a material. `ScreenQuad` is a material on one triangle, for a pass that
//! needs a texture of the tags, a sampler or a shader of the kit.
//!
//! Targets hold the bottom row of the picture first. The games' texture
//! coordinates run from the top down, so a shader of the kit reads a copy of
//! the picture with its rows turned.

use std::fmt::Write as _;
use std::sync::{Arc, LazyLock};

use blam_shade::engine_constants::{DRAW_WGSL, PassScope};
use blam_shade::interface::{TextureKind, TextureOrigin, texture_binding_name};
use blam_shade::stage::ShaderStage;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::effects::screen_effect::{Gen3ScreenShader, ScreenEffectDefinition, ScreenLayer};
use blam_sim::render::camera_fx_settings::{CameraFxValues, LightshaftConstants};
use blam_sim::render::render_view::View;
use blam_sim::render_methods::surface_shader::{SurfaceShader, surface_shader};
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::TagReferenceAt;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::Aabb;
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::{LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{CompareKey, PassState};
use crate::rasterizer::rasterizer_vertex_definitions::{VertexFormat, VertexLayout, attribute, position_layout};
use crate::rasterizer::rasterizer_wgsl::BILINEAR_WGSL;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::ReachSlot;
use crate::render::render_game_frame::{FrameGame, StageList};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshPart};
use crate::render::render_object_model::PrtKind;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{
    Content, DrawOverrides, DrawStage, FullScreenBinding, FullScreenShader, FullScreenStage, OverrideValue, PassFilter, Read, Select, StageDesc, StageKind, StageView, TargetDesc,
    TargetRef, TargetSet, TargetSize, TextureSlot,
};
use crate::render::render_structure::LightKind;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_volume_meshes::screen_mesh;
use crate::render::screen_bloom::{BloomGaussian, gaussian_pass, size_row};
use crate::render::views::game_views::ReachGame;
use crate::render_methods::engine_rows::ExternTexture;
use crate::render_methods::gen3_entries::{EntrySpec, ShaderEntry, StateRule};
use crate::render_methods::gen3_material::{EntryPlan, Gen3Material};
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs, baked_sampler};
use crate::render_methods::render_method_submit::{DrawContext, EntryName, MaterialEntry, MaterialId, MaterialPasses, MaterialTexture, VertexKind};
use crate::render_methods::shader_pass::{DrawSlots, ShaderPass, texture_index};

// ---------------------------------------------------------------------------
// A pass over frame targets

/// A full-screen stage of ours: `input0`, `input1`, ... are the stage's inputs,
/// `rows` its constants, `bilinear(t, uv)` a filtered read of an input. The text
/// has the entry `fs_main(@builtin(position) frag)`.
#[derive(Debug, Clone)]
pub(crate) struct ScreenPass {
    stage: Arc<ShaderStage>,
    rows: usize,
    /// The rows are a read-only storage buffer of any length ([`Self::storage`]).
    storage: bool,
}

impl ScreenPass {
    pub(crate) fn new(label: &'static str, inputs: usize, rows: usize, body: &str) -> Self {
        let block = (rows > 0).then(|| format!("var<uniform> rows: array<vec4<f32>, {rows}>"));
        Self::made(label, inputs, block, body, rows, false)
    }

    /// [`Self::new`] with its rows in a read-only storage buffer, as many as a
    /// draw gives it: for more than a uniform block holds.
    pub(crate) fn storage(label: &'static str, inputs: usize, body: &str) -> Self {
        Self::made(label, inputs, Some("var<storage, read> rows: array<vec4<f32>>".to_owned()), body, 0, true)
    }

    fn made(label: &'static str, inputs: usize, block: Option<String>, body: &str, rows: usize, storage: bool) -> Self {
        let mut source = String::new();
        for i in 0..inputs {
            let _ = writeln!(source, "@group(0) @binding({i}) var input{i}: texture_2d<f32>;");
        }
        if let Some(block) = block {
            let _ = writeln!(source, "@group(0) @binding({inputs}) {block};");
        }
        source.push_str(BILINEAR_WGSL);
        source.push_str(body);
        Self { stage: ShaderStage::wgsl(label, source, "fs_main"), rows, storage }
    }

    /// Whether its rows are a storage buffer.
    pub(crate) fn is_storage(&self) -> bool {
        self.storage
    }

    pub(crate) fn stage(&self) -> &Arc<ShaderStage> {
        &self.stage
    }

    /// A pass whose rows are a storage buffer is named by its id, which the
    /// frame finds among its shaders: the chain that makes it must list it.
    pub(crate) fn shader(&self) -> FullScreenShader {
        if self.storage {
            let id = self.stage.id();
            FullScreenShader::ByHdr { rgba: id, packed: id, binding: FullScreenBinding::Storage }
        } else {
            FullScreenShader::Pass(Arc::clone(&self.stage))
        }
    }

    /// How many rows of constants a draw gives it; any number for a pass whose
    /// rows are a storage buffer.
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// The stage that fills `to` from `inputs`. `rows`: as many as the pass was
    /// made for.
    pub(crate) fn draw(&self, id: StageId, inputs: &[TargetRef], to: TargetRef, rows: &[[f32; 4]]) -> StageDesc {
        debug_assert!(if self.storage { !rows.is_empty() } else { rows.len() == self.rows }, "{}", self.stage.label());
        let constants = (!rows.is_empty()).then(|| Arc::from(rows));
        StageDesc {
            targets: TargetSet { color: vec![to], depth: None, inputs: inputs.to_vec() },
            content: Content::Overwrite,
            ..StageDesc::full_screen(id, FullScreenStage { shader: self.shader(), constants })
        }
    }

    /// [`Self::draw`] over what `to` holds, in the channels and with the blend
    /// of `state`.
    pub(crate) fn draw_over(&self, id: StageId, inputs: &[TargetRef], to: TargetRef, rows: &[[f32; 4]], state: PassState) -> StageDesc {
        StageDesc { content: Content::Keep, state: Some(state), ..self.draw(id, inputs, to, rows) }
    }
}

/// `decode` and `encode`: sRGB to light and back, `encode` clamped to 0..1.
pub(crate) const SRGB_WGSL: &str = r"
fn decode(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

fn encode(light: vec3<f32>) -> vec3<f32> {
    let l = clamp(light, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = l * 12.92;
    let high = 1.055 * pow(l, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(high, low, l <= vec3<f32>(0.0031308));
}
";

/// The picture with its rows turned, for a shader of the kit.
pub(crate) fn turned_copy_pass() -> ScreenPass {
    ScreenPass::new(
        "screen turned copy",
        1,
        0,
        r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<i32>(frag.xy);
    return textureLoad(input0, vec2<i32>(at.x, i32(textureDimensions(input0).y) - 1 - at.y), 0);
}
",
    )
}

// ---------------------------------------------------------------------------
// A pass on a triangle of the scene

/// Every [`ScreenQuad`] of ours answers to it: its stage lists its own instance
/// and no other.
pub(crate) const SCREEN_QUAD: EntryName = EntryName("screen quad");

/// The name of a quad's rows, in the text and in the stage's overrides.
const QUAD_ROWS: &str = "rows";

/// One triangle over the picture with its own material. It stands in the scene
/// like everything that is drawn, but only its own stage lists it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScreenQuad {
    slot: u32,
    entry: EntryName,
}

impl ScreenQuad {
    pub(crate) fn new(sink: &mut SceneSink, entry: EntryName, material: Arc<dyn MaterialPasses>) -> Self {
        Self::on(sink, entry, material, screen_mesh)
    }

    /// [`Self::new`] on a mesh of its own.
    pub(crate) fn on(sink: &mut SceneSink, entry: EntryName, material: Arc<dyn MaterialPasses>, mesh: impl FnOnce(MaterialId) -> MeshDesc) -> Self {
        let material = sink.material(MaterialEntry { passes: material, origin: None, wants_scope_camera: false });
        let mesh = sink.mesh(mesh(material));
        let slot = sink.instance(Instance {
            mesh,
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags: DrawableTags::SCREEN,
            pick: PickId::NONE,
            object: None,
            parts: PartChoice::All,
            layer: Layer::Post,
        });
        Self { slot, entry }
    }

    /// An instance that is in the scene already.
    #[cfg(test)]
    pub(crate) fn placed(slot: u32, entry: EntryName) -> Self {
        Self { slot, entry }
    }

    pub(crate) fn rebase(&mut self, at: SceneBase) {
        self.slot += at.instance;
    }

    /// The stage that draws it into `targets`. `reads`: the frame targets its
    /// material samples.
    pub(crate) fn draw(&self, id: StageId, view: &View, targets: TargetSet, reads: &[TargetRef], overrides: DrawOverrides) -> StageDesc {
        let mut visible = VisibleSet::default();
        visible.instances.push((self.slot, 1.0));
        StageDesc {
            targets,
            reads: reads.iter().map(|&target| (target, Read::Material)).collect(),
            view: Some(Arc::new(StageView { view: *view, visible: Some(visible), viewport: None })),
            ..StageDesc::draw(
                id,
                DrawStage {
                    select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All },
                    entry: self.entry,
                    overrides: Some(Arc::new(overrides)),
                    ..DrawStage::default()
                },
            )
        }
    }
}

/// `rows` for one draw of a quad made of [`quad_pass`].
pub(crate) fn quad_values(rows: Vec<[f32; 4]>) -> DrawOverrides {
    DrawOverrides { values: vec![(None, QUAD_ROWS, OverrideValue::Rows(rows.into()))], ..DrawOverrides::default() }
}

/// What a pass over the picture does unless it says more: every channel, no
/// blend, no depth, nothing culled.
pub(crate) fn screen_state() -> PassState {
    PassState {
        depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4],
        ..PassState::default()
    }
}

/// A material for a [`ScreenQuad`] with a fragment text of ours. The text
/// declares its textures at group 1, texture `i` at binding `2 i` and its
/// sampler after it, and has the entry `fs_main(@builtin(position) frag)`.
/// `rows`, `count` of them, come with each draw ([`quad_values`]); `view` is the
/// stage's.
pub(crate) fn quad_pass(label: &'static str, count: usize, textures: &'static [TextureKind], body: &str) -> ShaderPass {
    let vertex = ShaderStage::wgsl("screen quad", quad_vertex_text(), "vs_quad");
    let fragment = ShaderStage::wgsl(label, quad_text(count, body), "fs_main");
    ShaderPass::wgsl(vertex, Some(fragment), textures)
        .layout(position_layout().id())
        .state(screen_state())
        .draw_values(
            &[QUAD_ROWS],
            Arc::new(|draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>| {
                if let Some((_, _, OverrideValue::Rows(rows))) = draw.overrides.and_then(|overrides| overrides.values.first()) {
                    slots.set(0, UniformValue::Rows(rows));
                }
            }),
        )
}

fn quad_vertex_text() -> String {
    format!(
        r"{DRAW_WGSL}
@vertex
fn vs_quad(@location(0) corner: vec3<f32>) -> @builtin(position) vec4<f32> {{
    return vec4<f32>(corner.xy, 0.0, 1.0);
}}
"
    )
}

fn quad_text(count: usize, body: &str) -> String {
    format!("{DRAW_WGSL}\n@group(3) @binding(3) var<uniform> {QUAD_ROWS}: array<vec4<f32>, {count}>;\n{BILINEAR_WGSL}{body}")
}

// ---------------------------------------------------------------------------
// Light shafts (Halo 3)

/// Halo 3's light shafts (Ares `render_lightshafts`, `screen_postprocess.cpp`):
/// what is bright, near the sun on the screen and far away is taken out of the
/// composite, reduced to a quarter, blurred twice from the sun outward and
/// added to the picture.
///
/// The depth is read raw, as the game's shader reads it.
#[derive(Debug, Clone)]
pub(crate) struct ScreenShafts {
    extract: ScreenPass,
    down: ScreenPass,
    march: ScreenPass,
    add: ScreenPass,
}

/// The composite while shafts follow it.
pub(crate) const SHAFTS_SOURCE: TargetRef = TargetRef::Frame(TargetId::BloomFullScratch);

/// The shafts of a view, if it has any. Sapien leaves them out when
/// `inner_size.z + inner_size.w` is not positive: then even the farthest pixel
/// keeps nothing.
pub(crate) fn shafts_in(values: &CameraFxValues) -> Option<&LightshaftConstants> {
    let shafts = &values.view.as_ref().filter(|_| values.runs_lightshafts())?.lightshafts;
    (shafts.inner_size[2] + shafts.inner_size[3] > 0.0).then_some(shafts)
}

impl ScreenShafts {
    pub(crate) fn new() -> Self {
        let extract = format!(
            r"{SRGB_WGSL}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let p = vec2<i32>(frag.xy);
    let uv = frag.xy / vec2<f32>(textureDimensions(input0));
    let sun = rows[0];
    let inner_size = rows[1];
    var color = decode(textureLoad(input0, p, 0).rgb);
    let depth = textureLoad(input1, p, 0).r;
    var offs = uv - sun.xy;
    let inner = offs * inner_size.xy;
    offs = offs * sun.zw;
    let f = clamp(1.0 - dot(offs, offs), 0.0, 1.0);
    let falloff = f * f;
    let g = clamp(dot(inner, inner), 0.0, 1.0);
    let inner_falloff = clamp(g * g, 0.0, 1.0);
    let lum = dot(color, vec3<f32>(0.299, 0.587, 0.114));
    color = color * clamp((lum - rows[2].x) * 10.0, 0.0, 1.0);
    color = color * clamp(depth * inner_size.z + inner_size.w, 0.0, 1.0);
    color = color * falloff * inner_falloff;
    return vec4<f32>(color, 0.0);
}}
"
        );
        // Sixteen reads from the pixel to the sun. The first blur weighs them by
        // the squares of 1 to 16 (their sum is 1,496), the second alike.
        let march = r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = frag.xy / vec2<f32>(textureDimensions(input0));
    let center = rows[0].xy;
    let scale = rows[0].zw;
    let v = uv - center;
    var blurred = vec3<f32>(0.0);
    for (var i = 0; i < 16; i++) {
        let e = (f32(i) - 15.0) / 16.0;
        let at = center + v * pow(vec2<f32>(1.0) + scale, vec2<f32>(e));
        let mask = clamp(12.0 * at.x * (1.0 - at.x) + 1.0, 0.0, 1.0) * clamp(12.0 * at.y * (1.0 - at.y) + 1.0, 0.0, 1.0);
        let square = f32((i + 1) * (i + 1)) / 1496.0;
        blurred += bilinear(input0, at).rgb * mix(1.0 / 16.0, square, rows[1].w) * mask;
    }
    return vec4<f32>(blurred * rows[1].rgb, 0.0);
}
";
        // The game adds in an sRGB target, so the sum is of light. Its alpha,
        // the luma that FXAA reads, stays the composite's.
        let add = format!(
            r"{SRGB_WGSL}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let picture = textureLoad(input0, vec2<i32>(frag.xy), 0);
    let shafts = bilinear(input1, frag.xy / vec2<f32>(textureDimensions(input0))).rgb;
    return vec4<f32>(encode(decode(picture.rgb) + max(shafts, vec3<f32>(0.0))), picture.a);
}}
"
        );
        Self {
            extract: ScreenPass::new("halo3 light shafts extract", 2, 3, &extract),
            down: gaussian_pass(BloomGaussian::Nine),
            march: ScreenPass::new("halo3 light shafts march", 1, 2, march),
            add: ScreenPass::new("halo3 light shafts add", 2, 0, &add),
        }
    }

    pub(crate) fn shaders(&self) -> [&Arc<ShaderStage>; 4] {
        [&self.extract, &self.down, &self.march, &self.add].map(ScreenPass::stage)
    }

    pub(crate) fn targets(&self, out: &mut Vec<TargetDesc>) {
        let light = wgpu::TextureFormat::Rgba16Float;
        out.extend([
            TargetDesc::full(TargetId::BloomFullScratch, wgpu::TextureFormat::Rgba8Unorm),
            TargetDesc::full(TargetId::BloomFull, light),
            TargetDesc::divided(TargetId::LightShafts, light, 4),
            TargetDesc::divided(TargetId::LightShaftsScratch, light, 4),
        ]);
    }

    /// From [`SHAFTS_SOURCE`] to the picture.
    pub(crate) fn stages<G: FrameGame>(&self, size: [u32; 2], shafts: &LightshaftConstants, slot: G::Slot, out: &mut StageList<G>) {
        let [bright, quarter, scratch] = [TargetId::BloomFull, TargetId::LightShafts, TargetId::LightShaftsScratch].map(TargetRef::Frame);
        let small = TargetSize::Divided(4).at(size);
        let [x, y, scale, _] = shafts.blur_center_scale;
        let [r, g, b] = shafts.tint;
        let second = shafts.second_scale;
        out.push(
            slot,
            self.extract.draw(
                StageId::LightShaftsExtract,
                &[SHAFTS_SOURCE, TargetRef::Depth],
                bright,
                &[shafts.sun_pos, shafts.inner_size, [shafts.intensity_clamp, 0.0, 0.0, 0.0]],
            ),
        );
        out.push(slot, self.down.draw(StageId::LightShaftsDown, &[bright], quarter, &[size_row(small)]));
        out.push(slot, self.march.draw(StageId::LightShaftsMarch, &[quarter], scratch, &[[x, y, scale, scale], [r, g, b, 1.0]]));
        out.push(slot, self.march.draw(StageId::LightShaftsMarch, &[scratch], quarter, &[[x, y, second, second], [1.0, 1.0, 1.0, 0.0]]));
        out.push(slot, self.add.draw(StageId::LightShaftsAdd, &[SHAFTS_SOURCE, quarter], TargetRef::Ldr, &[]));
    }
}

// ---------------------------------------------------------------------------
// The shaders of screen effects

/// The most screen shaders of one frame. Sapien adds one entry for each running
/// element with a share above 0, sorts them by their layer and never asks
/// whether a shader is there twice (ODST Sapien `0x14064D560`).
const MOST_SCREEN_SHADERS: usize = 8;

/// The picture as a screen shader reads it: its bytes, decoded by each read,
/// rows from the top down.
const SHADER_COPY: TargetRef = TargetRef::Frame(TargetId::Resolved);
/// The picture as a screen shader is laid over it: in light, as the games' sRGB
/// surface blends.
const SHADER_LIGHT: TargetRef = TargetRef::Frame(TargetId::BloomFull);
/// Reach uses surface 17 for the `screen shader normal` bitmap mode.
const REACH_NORMAL_COPY: TargetRef = TargetRef::Frame(TargetId::PostSource);

#[derive(Debug)]
struct ReachScreenDraw {
    quad: ScreenQuad,
    state: PassState,
    normals: Vec<(u32, SamplerState)>,
}

/// The full-screen shaders that screen effects ask for (`shader effect` of ODST
/// and Reach, material shaders of Halo 4 and Halo 2 Anniversary).
#[derive(Debug)]
pub struct ScreenShaders {
    copy: ScreenPass,
    under: ScreenPass,
    encode: ScreenPass,
    quads: Vec<(TagReference, ScreenQuad)>,
    pre_transparents: Vec<(TagReference, ReachScreenDraw)>,
    normal_copy: Option<ScreenPass>,
}

/// Whether a shader draws over the finished picture.
fn over_the_picture(layer: ScreenLayer) -> bool {
    match layer {
        ScreenLayer::PreUi | ScreenLayer::PostUi => true,
        ScreenLayer::PreTransparents => false,
    }
}

impl ScreenShaders {
    /// A material for each shader an effect in reach names; `None` without one:
    /// then no frame has a stage for them.
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let game = cx.known_game()?;
        let reach_level = game == GameId::HaloReach && cx.level.is_some();
        let global = cx.level.and_then(|level| level.scenario.settings.area_screen_effect.as_ref())
            .and_then(|reference| cx.tags.noted(cx.tags.runtime::<ScreenEffectDefinition>(reference, &())));
        let mut wanted = Vec::new();
        let screens = global.iter().chain(&cx.effects.runnable().screens);
        for shader in screens.flat_map(|screen| &screen.effects).filter_map(|element| element.shader.as_ref()) {
            if (over_the_picture(shader.layer) || reach_level) && !wanted.contains(&(&shader.shader, shader.layer)) {
                wanted.push((&shader.shader, shader.layer));
            }
        }
        if wanted.is_empty() {
            return Ok(None);
        }
        let Some(entries) = screen_entries(game) else { return Ok(None) };
        let build = cx.materials()?;
        let mut quads = Vec::new();
        let mut pre_transparents = Vec::new();
        for (reference, layer) in wanted {
            let at = reference.group.map(|group| TagReferenceAt { group, name: &reference.path });
            let shader = surface_shader(cx.tags, at);
            let material = Gen3Material::new(build, &shader, entries, LightKind::None, PrtKind::None, SurfaceInputs::default());
            let result = material.and_then(|material| {
                if layer == ScreenLayer::PreTransparents {
                    let entry = material.entry(SCREEN_SHADER, VertexKind::World).ok_or("missing screen entry")?;
                    let normals = reach_normal_bindings(cx, at, build, &material, entry)?;
                    // Sapien `0x140A5BE14` sets color-write mask 7 for the draw.
                    let state = PassState {
                        blend: entry.pass.state.blend,
                        write_mask: [(wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN | wgpu::ColorWrites::BLUE).bits() as u8; 4],
                        ..screen_state()
                    };
                    let quad = ScreenQuad::on(sink, SCREEN_SHADER, material, corner_mesh);
                    pre_transparents.push((reference.clone(), ReachScreenDraw { quad, state, normals }));
                } else {
                    quads.push((reference.clone(), ScreenQuad::on(sink, SCREEN_SHADER, material, corner_mesh)));
                }
                Ok(())
            });
            if let Err(why) = result {
                cx.note(format!("{}: the screen shader is not drawn: {why}", reference.path));
            }
        }
        Ok((!quads.is_empty() || !pre_transparents.is_empty()).then(|| {
            let mut shaders = Self::with_quads(quads);
            shaders.normal_copy = pre_transparents.iter().any(|(_, draw)| !draw.normals.is_empty()).then(turned_copy_pass);
            shaders.pre_transparents = pre_transparents;
            shaders
        }))
    }

    fn with_quads(quads: Vec<(TagReference, ScreenQuad)>) -> Self {
        let [copy, under, encode] = [COPY_TEXT, UNDER_TEXT, ENCODE_TEXT].map(|text| format!("{SRGB_WGSL}{text}"));
        Self {
            copy: ScreenPass::new("screen shader copy", 1, 0, &copy),
            under: ScreenPass::new("screen shader under", 1, 0, &under),
            encode: ScreenPass::new("screen shader encode", 2, 0, &encode),
            quads,
            pre_transparents: Vec::new(),
            normal_copy: None,
        }
    }

    pub(crate) fn shaders(&self) -> impl Iterator<Item = &Arc<ShaderStage>> {
        [&self.copy, &self.under, &self.encode].into_iter().chain(&self.normal_copy).map(ScreenPass::stage)
    }

    /// The quads to draw for `shaders`, in their order. A shader that is there
    /// twice draws twice.
    pub(crate) fn chosen(&self, shaders: &[Gen3ScreenShader]) -> Vec<ScreenQuad> {
        shaders
            .iter()
            .filter(|shader| over_the_picture(shader.layer) && shader.alpha > 0.0)
            .take(MOST_SCREEN_SHADERS)
            .filter_map(|shader| self.quads.iter().find(|(reference, _)| *reference == shader.shader).map(|(_, quad)| *quad))
            .collect()
    }

    pub(crate) fn rebase(&mut self, at: SceneBase) {
        for (_, quad) in &mut self.quads {
            quad.rebase(at);
        }
        for (_, draw) in &mut self.pre_transparents {
            draw.quad.rebase(at);
        }
    }

    pub(crate) fn targets(&self, out: &mut Vec<TargetDesc>) {
        if self.quads.is_empty() {
            return;
        }
        out.extend([
            TargetDesc::full(TargetId::Resolved, wgpu::TextureFormat::Rgba8UnormSrgb),
            TargetDesc::full(TargetId::BloomFull, wgpu::TextureFormat::Rgba16Float),
        ]);
    }

    pub(crate) fn stages<G: FrameGame>(&self, view: &View, quads: &[ScreenQuad], slot: G::Slot, out: &mut StageList<G>) {
        for quad in quads {
            out.push(slot, self.copy.draw(StageId::ScreenShaders, &[TargetRef::Ldr], SHADER_COPY, &[]));
            out.push(slot, self.under.draw(StageId::ScreenShaders, &[TargetRef::Ldr], SHADER_LIGHT, &[]));
            let targets = TargetSet { color: vec![SHADER_LIGHT], depth: None, inputs: Vec::new() };
            out.push(slot, quad.draw(StageId::ScreenShaders, view, targets, &[SHADER_COPY], shader_overrides()));
            out.push(slot, self.encode.draw(StageId::ScreenShaders, &[SHADER_LIGHT, SHADER_COPY], TargetRef::Ldr, &[]));
        }
    }

    fn chosen_pre_transparents<'a>(&'a self, shaders: &'a [Gen3ScreenShader]) -> impl Iterator<Item = &'a ReachScreenDraw> {
        shaders.iter()
            .filter(|shader| shader.layer == ScreenLayer::PreTransparents && shader.alpha > 0.0)
            .take(MOST_SCREEN_SHADERS)
            .filter_map(|shader| self.pre_transparents.iter().find(|(reference, _)| *reference == shader.shader).map(|(_, draw)| draw))
    }

    pub(crate) fn pre_transparent_targets(&self, shaders: &[Gen3ScreenShader], out: &mut Vec<TargetDesc>) {
        if self.chosen_pre_transparents(shaders).any(|draw| !draw.normals.is_empty()) {
            out.push(TargetDesc::full(TargetId::PostSource, wgpu::TextureFormat::Rgb10a2Unorm));
        }
    }

    pub(crate) fn pre_transparent_stages(&self, view: &View, shaders: &[Gen3ScreenShader], out: &mut StageList<ReachGame>) {
        let slot = ReachSlot::PreTransparentScreenEffects;
        let id = StageId::ScreenShaders;
        let mut copy = self.normal_copy.as_ref();
        for draw in self.chosen_pre_transparents(shaders) {
            let mut overrides = shader_coordinates();
            let mut reads = &[][..];
            if !draw.normals.is_empty() {
                if let Some(copy) = copy.take() {
                    out.push(slot, copy.draw(id, &[TargetRef::Frame(TargetId::Normal)], REACH_NORMAL_COPY, &[]));
                }
                reads = &[REACH_NORMAL_COPY];
                overrides.textures.extend(draw.normals.iter().map(|&(index, sampler)| {
                    (None, TextureSlot::Index(index), MaterialTexture::frame(REACH_NORMAL_COPY, sampler))
                }));
            }
            let targets = TargetSet { color: vec![TargetRef::Hdr], depth: None, inputs: Vec::new() };
            let mut stage = draw.quad.draw(id, view, targets, reads, overrides);
            if let StageKind::Draw(stage) = &mut stage.kind {
                stage.state_override = Some(draw.state.clone());
            }
            out.push(slot, stage);
        }
    }
}

/// Reach's bitmap RTT modes are distinct from shader externs. Its material
/// submit (Sapien `0x140B5B780`) binds 7 to the normals and 8 to a stencil view
/// of surface 9. The latter is not a material texture our frame can bind.
/// Check only the bitmaps actually read by this entry; tags can carry old
/// parameters from an earlier choice of options.
fn reach_normal_bindings(
    cx: &LoadCx<'_>, at: Option<TagReferenceAt<'_>>, build: &MaterialBuild<'_>, material: &Gen3Material,
    entry: &EntryPlan,
) -> Result<Vec<(u32, SamplerState)>, String> {
    let at = at.ok_or("missing Reach screen shader reference")?;
    let tag = cx.tags.tag(at).map_err(|error| error.to_string())?;
    let root = tag.root();
    let parameters = root.elements("render_method/parameters");
    let SurfaceShader::Method(method) = material.finished() else { return Err("expected a Reach screen render method".into()) };
    let interface = entry.pass.interface.as_deref().ok_or("missing screen shader bindings")?;
    let mut normals = Vec::new();
    for binding in &interface.textures {
        let (origin, name) = texture_binding_name(&binding.name);
        if origin != TextureOrigin::UserParameter {
            continue;
        }
        let Some(parameter) = method.method.parameters.iter().find(|parameter| &*parameter.parameter_name == name) else { continue };
        if parameter.bitmap_flags & 0x10 == 0 {
            continue;
        }
        let authored = parameters.iter().find(|parameter| parameter.string_id("parameter name") == name)
            .ok_or_else(|| format!("{name}: inherited screen bitmap RTT mode is unavailable"))?;
        match authored.int("bitmap extern RTT mode") {
            0 => {}
            7 => {
                let bitmap = method.parameter(name).and_then(|parameter| parameter.bitmap.as_ref()).ok_or("missing screen normal sampler")?;
                let sampler = baked_sampler(bitmap.sampler, Some(GameId::HaloReach), build.anisotropy_level);
                normals.push((texture_index(binding), sampler));
            }
            8 => return Err(format!("{name}: the pre-transparents shader needs a stencil texture")),
            mode => return Err(format!("{name}: bitmap RTT mode {mode} is unavailable before transparents")),
        }
    }
    Ok(normals)
}

/// The corners already carry the texture coordinates of the whole picture.
fn shader_coordinates() -> DrawOverrides {
    const TRANSFORMS: [&str; 5] = [
        "screenspace_sampler_xform",
        "screenspace_to_pixelspace_xform_vs",
        "screenspace_xform_vs",
        "k_vs_screen_screenspace_to_pixel_xform",
        "k_vs_screen_screenspace_xform",
    ];
    DrawOverrides {
        values: TRANSFORMS.iter().map(|name| (None, *name, OverrideValue::Vec4([1.0, 1.0, 0.0, 0.0]))).collect(),
        ..DrawOverrides::default()
    }
}

fn shader_overrides() -> DrawOverrides {
    let picture = MaterialTexture::frame(SHADER_COPY, SamplerState::bilinear_clamp());
    DrawOverrides {
        textures: vec![
            (None, TextureSlot::Role(ExternTexture::SceneColor), picture.clone()),
            (None, TextureSlot::Role(ExternTexture::SceneCopy), picture),
        ],
        ..shader_coordinates()
    }
}

/// The picture turned over and decoded, so that the sRGB target stores its bytes
/// again.
const COPY_TEXT: &str = r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<i32>(frag.xy);
    let picture = textureLoad(input0, vec2<i32>(at.x, i32(textureDimensions(input0).y) - 1 - at.y), 0);
    return vec4<f32>(decode(picture.rgb), picture.a);
}
";

const UNDER_TEXT: &str = r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let picture = textureLoad(input0, vec2<i32>(frag.xy), 0);
    return vec4<f32>(decode(picture.rgb), picture.a);
}
";

const ENCODE_TEXT: &str = r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<i32>(frag.xy);
    let light = textureLoad(input0, at, 0);
    let luma = textureLoad(input1, vec2<i32>(at.x, i32(textureDimensions(input1).y) - 1 - at.y), 0).a;
    return vec4<f32>(encode(light.rgb), luma);
}
";

const SCREEN_SHADER: EntryName = EntryName("screen shader");

/// The one pass of a screen shader: `default` of a render method, `_default` of
/// a material shader.
fn screen_entries(game: GameId) -> Option<&'static [EntrySpec]> {
    fn entry(shader: ShaderEntry) -> [EntrySpec; 1] {
        [EntrySpec {
            entry: SCREEN_SHADER,
            shader,
            vertex: VertexKind::World,
            layout: corner_layout().id(),
            when: |_| true,
            state: StateRule::Blend,
            scope: PassScope::Screen,
        }]
    }
    static METHOD: LazyLock<[EntrySpec; 1]> = LazyLock::new(|| entry(ShaderEntry::Method { entry: "default", own_albedo: false }));
    static TECHNIQUE: LazyLock<[EntrySpec; 1]> = LazyLock::new(|| entry(ShaderEntry::Technique { name: "_default", vertex_from: None }));
    match game {
        GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 => None,
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => Some(METHOD.as_slice()),
        GameId::Halo4 | GameId::Halo2Amp => Some(TECHNIQUE.as_slice()),
    }
}

/// Clip position and texture coordinate, top down, of a triangle over the
/// picture. The kit's vertex stage takes both as they are.
const SCREEN_CORNERS: [([f32; 2], [f32; 2]); 3] = [([-1.0, -1.0], [0.0, 1.0]), ([3.0, -1.0], [2.0, 1.0]), ([-1.0, 3.0], [0.0, -1.0])];

/// A vertex with everything a kit's screen shader may declare, whatever vertex
/// type it is translated for: the position (offset 0), the texture coordinate
/// (16), a color (24), and one zero (40) for all the rest. 56 bytes.
pub(crate) fn corner_layout() -> VertexLayout {
    let mut attributes = vec![
        attribute("POSITION0", VertexFormat::Float32x4, 0),
        attribute("TEXCOORD0", VertexFormat::Float32x2, 16),
        attribute("COLOR0", VertexFormat::Float32x4, 24),
    ];
    for semantic in ["NORMAL0", "TANGENT0", "BINORMAL0", "BLENDINDICES0", "BLENDWEIGHT0"] {
        attributes.push(attribute(semantic, VertexFormat::Float32x4, 40));
    }
    VertexLayout { stride: 56, attributes }
}

/// The triangle for a shader of the kit that brings its own vertex stage.
pub(crate) fn corner_mesh(material: MaterialId) -> MeshDesc {
    let mut vertices: Vec<u8> = Vec::with_capacity(3 * 56);
    for ([x, y], [u, v]) in SCREEN_CORNERS {
        let vertex = [x, y, 0.0, 1.0, u, v, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        vertices.extend(vertex.iter().flat_map(|value: &f32| value.to_le_bytes()));
    }
    let bounds = Aabb::from_points(SCREEN_CORNERS.iter().map(|([x, y], _)| [*x, *y, 0.0]));
    MeshDesc::new(corner_layout(), vertices, vec![0u32, 1, 2], vec![MeshPart::new(0, 3, material)], bounds)
}

/// For the tests of every file that writes a [`ScreenPass`] or a [`quad_pass`]:
/// naga reads the text and finds nothing wrong with it.
#[cfg(test)]
pub(crate) fn assert_wgsl(source: &str) {
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|error| panic!("{error:?}\n{source}"));
}

/// The text of a quad's fragment stage, as [`quad_pass`] makes it.
#[cfg(test)]
pub(crate) fn assert_quad_wgsl(count: usize, body: &str) {
    assert_wgsl(&quad_text(count, body));
}

#[cfg(test)]
impl ScreenPass {
    pub(crate) fn assert_valid(&self) {
        assert_wgsl(self.stage.source().text());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screen_pass_survives_without_a_frame_shader_table() {
        let pass = turned_copy_pass();
        let program = Arc::downgrade(pass.stage());
        let draw = pass.draw(StageId::Composite, &[TargetRef::Hdr], TargetRef::Ldr, &[]);
        drop(pass);
        let crate::render::render_stages::StageKind::FullScreen(stage) = draw.kind else { panic!("full-screen pass") };
        let FullScreenShader::Pass(shader) = stage.shader else { panic!("retained program") };
        assert!(Arc::ptr_eq(&shader, &program.upgrade().unwrap()));
    }

    #[test]
    fn every_text_is_valid() {
        let shafts = ScreenShafts::new();
        let shaders = ScreenShaders::with_quads(Vec::new());
        for pass in [&shafts.extract, &shafts.down, &shafts.march, &shafts.add, &shaders.copy, &shaders.under, &shaders.encode, &turned_copy_pass()] {
            pass.assert_valid();
        }
        assert_wgsl(&quad_vertex_text());
    }

    /// `decode` and `encode` in Rust, to 8 bits.
    #[test]
    fn the_srgb_round_trip_keeps_every_byte() {
        let decode = |c: f32| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
        let encode = |l: f32| if l <= 0.003_130_8 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
        for byte in 0..=255u8 {
            let back = encode(decode(f32::from(byte) / 255.0));
            assert_eq!((back * 255.0).round() as u8, byte);
        }
    }

    /// Interpolated over the triangle, the texture coordinate at a corner of the
    /// picture is that corner's, `v` 0 at the top.
    #[test]
    fn the_triangle_carries_the_texture_coordinates_of_the_picture() {
        let at = |x: f32, y: f32| {
            // Corners 1 and 2 stand 4 units along x and y from corner 0.
            let (s, t) = ((x + 1.0) / 4.0, (y + 1.0) / 4.0);
            let [a, b, c] = SCREEN_CORNERS.map(|(_, uv)| uv);
            [0, 1].map(|i| a[i] + (b[i] - a[i]) * s + (c[i] - a[i]) * t)
        };
        assert_eq!(at(-1.0, 1.0), [0.0, 0.0]);
        assert_eq!(at(1.0, 1.0), [1.0, 0.0]);
        assert_eq!(at(-1.0, -1.0), [0.0, 1.0]);
        assert_eq!(at(1.0, -1.0), [1.0, 1.0]);
    }

    fn shader(path: &str, layer: ScreenLayer, alpha: f32) -> Gen3ScreenShader {
        Gen3ScreenShader { shader: TagReference { group: Some(u32::from_be_bytes(*b"rmss")), path: path.to_owned() }, alpha, layer, order: 0 }
    }

    #[test]
    fn a_shader_listed_twice_draws_twice_and_eight_at_most() {
        let named = |path: &str| shader(path, ScreenLayer::PreUi, 1.0).shader;
        let shaders = ScreenShaders::with_quads(vec![(named("a"), ScreenQuad::placed(3, SCREEN_SHADER)), (named("b"), ScreenQuad::placed(5, SCREEN_SHADER))]);
        let slots = |list: &[Gen3ScreenShader]| shaders.chosen(list).iter().map(|quad| quad.slot).collect::<Vec<_>>();
        let [a, b] = ["a", "b"].map(|path| shader(path, ScreenLayer::PreUi, 1.0));
        assert_eq!(slots(&[a.clone(), b.clone(), a.clone()]), [3, 5, 3]);
        assert_eq!(slots(&vec![a; 12]).len(), 8);
        assert_eq!(slots(&[shader("a", ScreenLayer::PreUi, 0.0), shader("c", ScreenLayer::PostUi, 1.0), b]), [5]);
        assert!(slots(&[shader("a", ScreenLayer::PreTransparents, 1.0)]).is_empty());
    }

    #[test]
    fn reach_screen_shaders_share_one_normal_copy_and_draw_into_hdr() {
        let early = shader("a", ScreenLayer::PreTransparents, 1.0);
        let mut shaders = ScreenShaders::with_quads(Vec::new());
        shaders.normal_copy = Some(turned_copy_pass());
        shaders.pre_transparents.push((early.shader.clone(), ReachScreenDraw {
            quad: ScreenQuad::placed(3, SCREEN_SHADER),
            state: screen_state(),
            normals: vec![(0, SamplerState::point_clamp())],
        }));
        let inactive = [shader("a", ScreenLayer::PreUi, 1.0), shader("a", ScreenLayer::PreTransparents, 0.0)];
        let mut targets = Vec::new();
        shaders.pre_transparent_targets(&inactive, &mut targets);
        let mut out = StageList::new();
        shaders.pre_transparent_stages(&View::default(), &inactive, &mut out);
        assert!(targets.is_empty() && out.finish().is_empty());

        let sample = [inactive[0].clone(), early.clone(), early];
        shaders.pre_transparent_targets(&sample, &mut targets);
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].id, TargetId::PostSource);
        let mut out = StageList::new();
        shaders.pre_transparent_stages(&View::default(), &sample, &mut out);
        let stages = out.finish();
        let [copy, first, second] = stages.as_slice() else { panic!("one copy followed by two draws") };
        assert_eq!(copy.targets.inputs, [TargetRef::Frame(TargetId::Normal)]);
        assert_eq!(copy.targets.color, [REACH_NORMAL_COPY]);
        for draw in [first, second] {
            assert_eq!(draw.targets.color, [TargetRef::Hdr]);
            assert_eq!(draw.reads, [(REACH_NORMAL_COPY, Read::Material)]);
            assert!(draw.targets.depth.is_none());
        }
    }
}
