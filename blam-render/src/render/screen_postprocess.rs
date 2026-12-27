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

use blam_shade::engine_constants::PassScope;
use blam_shade::interface::{TextureOrigin, texture_binding_name};
use blam_shade::shader_library::engine_shaders::{EngineShaderId, HALO3_COPY, HALO3_DOWNSAMPLE_4X4_GAUSSIAN, HALO3_LIGHTSHAFTS, HALO3_RADIAL_BLUR};
use blam_shade::stage::ShaderStage;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::effects::screen_effect::{Gen3ScreenShader, ScreenEffectDefinition, ScreenLayer};
use blam_sim::render::camera_fx_settings::{CameraFxValues, LightshaftConstants};
use blam_sim::render::render_view::{View, mat_mul};
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_sim::render_methods::render_method_types::Gen3Value;
use blam_sim::render_methods::surface_shader::{SurfaceShader, surface_shader};
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::TagReferenceAt;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::Aabb;
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::{LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, PassState};
use crate::rasterizer::rasterizer_vertex_definitions::{VertexFormat, VertexLayout, attribute};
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
    Content, DrawOverrides, DrawStage, FullScreenShader, FullScreenStage, OverrideValue, PassFilter, Read, Select, StageDesc, StageKind, StageView, TargetDesc,
    TargetRef, TargetSet, TextureSlot,
};
use crate::render::render_structure::LightKind;
use crate::render::render_visibility::VisibleSet;
use crate::render::views::game_views::ReachGame;
use crate::render_methods::engine_rows::ExternTexture;
use crate::render_methods::gen3_entries::{EntrySpec, ShaderEntry, StateRule};
use crate::render_methods::gen3_material::{EntryPlan, Gen3Material};
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs, baked_sampler};
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialId, MaterialPasses, MaterialTexture, VertexKind};
use crate::render_methods::shader_pass::{ShaderPass, texture_index};
use crate::sky_atm::atmosphere_fog_reach::shader_matrix;

// ---------------------------------------------------------------------------
// A pass over frame targets

/// A full-screen stage of ours: `input0`, `input1`, ... are the stage's inputs,
/// `rows` its constants, `bilinear(t, uv)` a filtered read of an input. The text
/// has the entry `fs_main(@builtin(position) frag)`.
#[derive(Debug, Clone)]
pub(crate) struct ScreenPass {
    stage: Arc<ShaderStage>,
    rows: usize,
}

impl ScreenPass {
    pub(crate) fn new(label: &'static str, inputs: usize, rows: usize, body: &str) -> Self {
        let mut source = String::new();
        for i in 0..inputs {
            let _ = writeln!(source, "@group(0) @binding({i}) var input{i}: texture_2d<f32>;");
        }
        if rows > 0 {
            let _ = writeln!(source, "@group(0) @binding({inputs}) var<uniform> rows: array<vec4<f32>, {rows}>;");
        }
        source.push_str(BILINEAR_WGSL);
        source.push_str(body);
        Self { stage: ShaderStage::wgsl(label, source, "fs_main"), rows }
    }

    pub(crate) fn stage(&self) -> &Arc<ShaderStage> {
        &self.stage
    }

    pub(crate) fn shader(&self) -> FullScreenShader {
        FullScreenShader::Pass(Arc::clone(&self.stage))
    }

    /// The stage that fills `to` from `inputs`. `rows`: as many as the pass was
    /// made for.
    pub(crate) fn draw(&self, id: StageId, inputs: &[TargetRef], to: TargetRef, rows: &[[f32; 4]]) -> StageDesc {
        debug_assert!(rows.len() == self.rows, "{}", self.stage.label());
        let constants = (!rows.is_empty()).then(|| Arc::from(rows));
        StageDesc {
            targets: TargetSet { color: vec![to], depth: None, inputs: inputs.to_vec() },
            content: Content::Overwrite,
            ..StageDesc::full_screen(id, FullScreenStage { shader: self.shader(), constants })
        }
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

/// The picture with its rows turned, for a shader of the kit whose own vertex
/// stage or pixel position wants the top row first. Ours: the games store that
/// row first.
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

/// One triangle over the picture with its own material. It stands in the scene
/// like everything that is drawn, but only its own stage lists it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScreenQuad {
    slot: u32,
    entry: EntryName,
}

impl ScreenQuad {
    pub(crate) fn on(sink: &mut SceneSink, entry: EntryName, material: Arc<dyn MaterialPasses>, mesh: impl FnOnce(MaterialId) -> MeshDesc) -> Self {
        Self::in_layer(sink, entry, Layer::Post, material, mesh)
    }

    /// [`Self::on`] for a game whose picture has no [`Layer::Post`]: `layer` is
    /// the feature's.
    pub(crate) fn in_layer(
        sink: &mut SceneSink, entry: EntryName, layer: Layer, material: Arc<dyn MaterialPasses>, mesh: impl FnOnce(MaterialId) -> MeshDesc,
    ) -> Self {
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
            layer,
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

    /// `stage`, which lists the quad of an earlier one, with this quad listed
    /// too: the stage's entry says which of them it draws.
    pub(crate) fn beside(&self, mut stage: StageDesc) -> StageDesc {
        if let Some(visible) = stage.view.as_mut().and_then(|view| Arc::make_mut(view).visible.as_mut()) {
            visible.instances.push((self.slot, 1.0));
        }
        stage
    }
}

/// The start of a pass with the kit's shader `row`, for a [`ScreenQuad`] on
/// [`corner_mesh`]: every channel, no blend, no depth. `entry` is the quad's.
pub(crate) fn kit_pass(cx: &MaterialBuild<'_>, entry: EntryName, row: EngineShaderId) -> Result<ShaderPass, String> {
    Ok(ShaderPass::engine(cx, row, 0)?.entry(entry).layout(corner_layout().id()).state(screen_state()))
}

/// The frame target that a shader of the kit reads as `name`, for one draw.
pub(crate) fn frame_input(name: &'static str, target: TargetRef, sampler: SamplerState) -> (Option<u32>, TextureSlot, MaterialTexture) {
    (None, TextureSlot::Name(name), MaterialTexture::frame(target, sampler))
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

// ---------------------------------------------------------------------------
// Light shafts (Halo 3)

/// Halo 3's light shafts (Sapien `0x140845240`): what is bright, near the sun on
/// the screen and far away is taken out of the composite (explicit shader 97),
/// reduced to a quarter (49), blurred twice from the sun outward (98) and added
/// to the composite (51).
///
/// The depth is read raw, as the game's shader reads it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScreenShafts {
    extract: ScreenQuad,
    down: ScreenQuad,
    blur: ScreenQuad,
    add: ScreenQuad,
}

const SHAFTS: EntryName = EntryName("halo3 light shafts");

/// The composite of Halo 3 and ODST: light in a surface that stores it as sRGB.
pub(crate) const COMPOSITE_LIGHT: TargetRef = TargetRef::Frame(TargetId::BloomFullScratch);

/// The weights of the sixteen reads from a pixel to the sun: in the first blur
/// the squares of 1 to 16 over their sum, in the second all alike.
fn shaft_weights(squares: bool) -> [[f32; 4]; 4] {
    std::array::from_fn(|row| {
        std::array::from_fn(|lane| {
            let at = (row * 4 + lane + 1) as f32;
            if squares { at * at / 1496.0 } else { 1.0 / 16.0 }
        })
    })
}

/// The shafts of a view, if it has any. Sapien leaves them out when
/// `inner_size.z + inner_size.w` is not positive: then even the farthest pixel
/// keeps nothing.
pub(crate) fn shafts_in(values: &CameraFxValues) -> Option<&LightshaftConstants> {
    let shafts = &values.view.as_ref().filter(|_| values.runs_lightshafts())?.lightshafts;
    (shafts.inner_size[2] + shafts.inner_size[3] > 0.0).then_some(shafts)
}

impl ScreenShafts {
    /// `None`, with a note, if the kit lacks one of the shaders.
    pub(crate) fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let materials = cx.materials()?;
        let passes = [HALO3_LIGHTSHAFTS, HALO3_DOWNSAMPLE_4X4_GAUSSIAN, HALO3_RADIAL_BLUR, HALO3_COPY].map(|row| {
            let pass = kit_pass(materials, SHAFTS, row)?;
            let pass = if row == HALO3_COPY { pass.state(shafts_added()).value("ps_postprocess_scale", UniformValue::Vec4([1.0; 4])) } else { pass };
            pass.build()
        });
        let [extract, down, blur, add] = match passes {
            [Ok(extract), Ok(down), Ok(blur), Ok(add)] => [extract, down, blur, add].map(|pass| ScreenQuad::on(sink, SHAFTS, pass, corner_mesh)),
            passes => {
                let why = passes.into_iter().find_map(Result::err).unwrap_or_default();
                cx.note(format!("the picture has no light shafts: {why}"));
                return Ok(None);
            }
        };
        Ok(Some(Self { extract, down, blur, add }))
    }

    pub(crate) fn rebase(&mut self, at: SceneBase) {
        for quad in [&mut self.extract, &mut self.down, &mut self.blur, &mut self.add] {
            quad.rebase(at);
        }
    }

    /// [`COMPOSITE_LIGHT`] is the composite's.
    pub(crate) fn targets(&self, out: &mut Vec<TargetDesc>) {
        let light = wgpu::TextureFormat::Rgba16Float;
        out.extend([
            TargetDesc::full(TargetId::BloomFull, light),
            TargetDesc::divided(TargetId::LightShafts, light, 4),
            TargetDesc::divided(TargetId::LightShaftsScratch, light, 4),
        ]);
    }

    /// From [`COMPOSITE_LIGHT`] onto it.
    pub(crate) fn stages<G: FrameGame>(&self, view: &View, size: [u32; 2], shafts: &LightshaftConstants, slot: G::Slot, out: &mut StageList<G>) {
        let [bright, quarter, scratch] = [TargetId::BloomFull, TargetId::LightShafts, TargetId::LightShaftsScratch].map(TargetRef::Frame);
        let linear = SamplerState::bilinear_clamp();
        let row = |name, row| (None, name, OverrideValue::Vec4(row));
        let mut fill = |quad: &ScreenQuad, id, inputs: &[(&'static str, TargetRef, SamplerState)], to, content, values| {
            let overrides = DrawOverrides {
                values,
                textures: inputs.iter().map(|&(name, target, sampler)| frame_input(name, target, sampler)).collect(),
                ..DrawOverrides::default()
            };
            let reads: Vec<_> = inputs.iter().map(|(_, target, _)| *target).collect();
            let targets = TargetSet { color: vec![to], ..TargetSet::default() };
            out.push(slot, StageDesc { content, ..quad.draw(id, view, targets, &reads, overrides) });
        };

        let inputs = [("color_sampler", COMPOSITE_LIGHT, linear), ("depth_sampler", TargetRef::Depth, SamplerState::point_clamp())];
        let values = vec![
            row("g_tint", [1.0, 1.0, 1.0, shafts.intensity_clamp]),
            row("g_sun_pos", shafts.sun_pos),
            row("g_inner_size", shafts.inner_size),
        ];
        fill(&self.extract, StageId::LightShaftsExtract, &inputs, bright, Content::Overwrite, values);

        let [width, height] = size.map(|side| side.max(1) as f32);
        let values = vec![row("ps_postprocess_pixel_size", [width.recip(), height.recip(), width, height])];
        fill(&self.down, StageId::LightShaftsDown, &[("source_sampler", bright, linear)], quarter, Content::Overwrite, values);

        let [x, y, first, _] = shafts.blur_center_scale;
        let [r, g, b] = shafts.tint;
        for (from, to, scale, tint, squares) in
            [(quarter, scratch, first, [r, g, b, 1.0], true), (scratch, quarter, shafts.second_scale, [1.0; 4], false)]
        {
            let [w0, w1, w2, w3] = shaft_weights(squares);
            let values = vec![
                row("g_tint", tint),
                row("g_center_scale", [x, y, scale, scale]),
                row("BLUR_WEIGHTS0", w0),
                row("BLUR_WEIGHTS1", w1),
                row("BLUR_WEIGHTS2", w2),
                row("BLUR_WEIGHTS3", w3),
            ];
            fill(&self.blur, StageId::LightShaftsMarch, &[("color_sampler", from, linear)], to, Content::Overwrite, values);
        }

        fill(&self.add, StageId::LightShaftsAdd, &[("source_sampler", quarter, linear)], COMPOSITE_LIGHT, Content::Keep, Vec::new());
    }
}

/// Added in light. The alpha, the luma that the smoothing reads, stays the
/// composite's.
fn shafts_added() -> PassState {
    let add = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
    PassState {
        blend: [BlendKey::new(Some(wgpu::BlendState { color: add, alpha: add })); 4],
        write_mask: [wgpu::ColorWrites::COLOR.bits() as u8, 0, 0, 0],
        ..screen_state()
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
/// The scene's normals as a screen shader reads them, rows from the top down:
/// Reach's surface 17, Halo 4's and Halo 2 Anniversary's 14.
const NORMAL_COPY: TargetRef = TargetRef::Frame(TargetId::TurnedNormal);

#[derive(Debug)]
struct ReachScreenDraw {
    quad: ScreenQuad,
    state: PassState,
    reads: ReachTargetReads,
}

/// The frame's targets that a pre-transparents shader reads as its bitmaps.
#[derive(Debug, Default)]
struct ReachTargetReads {
    normals: Vec<(u32, SamplerState)>,
    stencil: Option<StencilRead>,
}

/// `stencil_map`: its texture, and its transform for rows stored bottom first.
#[derive(Debug, Clone, Copy)]
struct StencilRead {
    index: u32,
    transform: [f32; 4],
}

const STENCIL_MAP: &str = "stencil_map";
const STENCIL_TRANSFORM: &str = "UserParameter_stencil_map_xform";

impl ReachTargetReads {
    fn targets(&self) -> Vec<TargetRef> {
        let normals = (!self.normals.is_empty()).then_some(NORMAL_COPY);
        normals.into_iter().chain(self.stencil.map(|_| TargetRef::Depth)).collect()
    }

    fn overrides(&self, view: &View) -> DrawOverrides {
        let mut overrides = shader_coordinates(view);
        overrides.textures.extend(self.normals.iter().map(|&(index, sampler)| {
            (None, TextureSlot::Index(index), MaterialTexture::frame(NORMAL_COPY, sampler))
        }));
        if let Some(StencilRead { index, transform }) = self.stencil {
            overrides.textures.push((None, TextureSlot::Index(index), MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp())));
            overrides.values.push((None, STENCIL_TRANSFORM, OverrideValue::Vec4(transform)));
        }
        overrides
    }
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
    /// Whether one of `quads` reads the scene's normals.
    quads_read_normals: bool,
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
        let mut quads_read_normals = false;
        let mut pre_transparents = Vec::new();
        for (reference, layer) in wanted {
            let at = reference.group.map(|group| TagReferenceAt { group, name: &reference.path });
            let shader = surface_shader(cx.tags, at);
            let material = Gen3Material::new(build, &shader, entries, LightKind::None, PrtKind::None, SurfaceInputs::default());
            let result = material.and_then(|material| {
                if layer == ScreenLayer::PreTransparents {
                    let entry = material.entry(SCREEN_SHADER, VertexKind::World).ok_or("missing screen entry")?;
                    let reads = reach_target_reads(at, build, &material, entry)?;
                    // Sapien `0x140A5BE14` sets color-write mask 7 for the draw.
                    let state = PassState {
                        blend: entry.pass.state.blend,
                        write_mask: [(wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN | wgpu::ColorWrites::BLUE).bits() as u8; 4],
                        ..screen_state()
                    };
                    let quad = ScreenQuad::on(sink, SCREEN_SHADER, material, corner_mesh);
                    pre_transparents.push((reference.clone(), ReachScreenDraw { quad, state, reads }));
                } else {
                    quads_read_normals |= reads_normals(&shader);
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
            let early = pre_transparents.iter().any(|(_, draw)| !draw.reads.normals.is_empty());
            shaders.normal_copy = (early || quads_read_normals).then(turned_copy_pass);
            shaders.quads_read_normals = quads_read_normals;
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
            quads_read_normals: false,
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
        if self.quads_read_normals {
            out.push(TargetDesc::full(TargetId::TurnedNormal, wgpu::TextureFormat::Rgb10a2Unorm));
        }
    }

    pub(crate) fn stages<G: FrameGame>(&self, view: &View, quads: &[ScreenQuad], slot: G::Slot, out: &mut StageList<G>) {
        let normals = self.normal_copy.as_ref().filter(|_| self.quads_read_normals && !quads.is_empty());
        let mut reads = vec![SHADER_COPY];
        if let Some(copy) = normals {
            out.push(slot, copy.draw(StageId::ScreenShaders, &[TargetRef::Frame(TargetId::Normal)], NORMAL_COPY, &[]));
            reads.push(NORMAL_COPY);
        }
        for quad in quads {
            out.push(slot, self.copy.draw(StageId::ScreenShaders, &[TargetRef::Ldr], SHADER_COPY, &[]));
            out.push(slot, self.under.draw(StageId::ScreenShaders, &[TargetRef::Ldr], SHADER_LIGHT, &[]));
            let targets = TargetSet { color: vec![SHADER_LIGHT], depth: None, inputs: Vec::new() };
            out.push(slot, quad.draw(StageId::ScreenShaders, view, targets, &reads, shader_overrides(view, normals.is_some())));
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
        if self.chosen_pre_transparents(shaders).any(|draw| !draw.reads.normals.is_empty()) {
            out.push(TargetDesc::full(TargetId::TurnedNormal, wgpu::TextureFormat::Rgb10a2Unorm));
        }
    }

    pub(crate) fn pre_transparent_stages(&self, view: &View, shaders: &[Gen3ScreenShader], out: &mut StageList<ReachGame>) {
        let slot = ReachSlot::PreTransparentScreenEffects;
        let id = StageId::ScreenShaders;
        let mut copy = self.normal_copy.as_ref();
        for draw in self.chosen_pre_transparents(shaders) {
            if !draw.reads.normals.is_empty()
                && let Some(copy) = copy.take()
            {
                out.push(slot, copy.draw(id, &[TargetRef::Frame(TargetId::Normal)], NORMAL_COPY, &[]));
            }
            let targets = TargetSet { color: vec![TargetRef::Hdr], depth: None, inputs: Vec::new() };
            let mut stage = draw.quad.draw(id, view, targets, &draw.reads.targets(), draw.reads.overrides(view));
            if let StageKind::Draw(stage) = &mut stage.kind {
                stage.state_override = Some(draw.state.clone());
            }
            out.push(slot, stage);
        }
    }
}

/// Reach's bitmap RTT modes are distinct from shader externs. Its material
/// submit (Sapien `0x140B5B780`) binds 7 to the normals and 8 to a stencil view
/// of surface 9, the scene's depth and stencil. Night vision keeps the pixels
/// whose stencil has bit 6, which the draws of a scope target set (`0x140BB2720`).
/// The shader fetches the stencil by a coordinate that runs from the top down,
/// so its transform here turns it to our rows.
fn reach_target_reads(
    at: Option<TagReferenceAt<'_>>, build: &MaterialBuild<'_>, material: &Gen3Material, entry: &EntryPlan,
) -> Result<ReachTargetReads, String> {
    let SurfaceShader::Method(method) = material.finished() else { return Err("expected a Reach screen render method".into()) };
    let mut reads = ReachTargetReads::default();
    for (name, index, mode) in reach_bitmap_modes(at, build, material, entry)? {
        let parameter = method.parameter(&name);
        match mode {
            7 => {
                let bitmap = parameter.and_then(|parameter| parameter.bitmap.as_ref()).ok_or("missing screen normal sampler")?;
                reads.normals.push((index, baked_sampler(bitmap.sampler, Some(GameId::HaloReach), build.anisotropy_level)));
            }
            8 if name == STENCIL_MAP => {
                let still = parameter.filter(|parameter| parameter.animations.is_empty()).map(|parameter| &parameter.value);
                let Some(Gen3Value::Floats([x, y, u, v])) = still else { return Err(format!("{name}: the transform of the stencil moves")) };
                reads.stencil = Some(StencilRead { index, transform: [*x, -y, *u, 1.0 - v] });
            }
            mode => return Err(format!("{name}: bitmap RTT mode {mode} is unavailable before transparents")),
        }
    }
    Ok(reads)
}

/// The bitmaps of a Reach screen shader that the engine binds: name, texture
/// and RTT mode. Only those that this entry reads; tags can carry old
/// parameters from an earlier choice of options.
fn reach_bitmap_modes(
    at: Option<TagReferenceAt<'_>>, build: &MaterialBuild<'_>, material: &Gen3Material, entry: &EntryPlan,
) -> Result<Vec<(String, u32, i64)>, String> {
    let at = at.ok_or("missing Reach screen shader reference")?;
    let tag = build.tags.tag(at).map_err(|error| error.to_string())?;
    let root = tag.root();
    let parameters = root.elements("render_method/parameters");
    let SurfaceShader::Method(method) = material.finished() else { return Err("expected a Reach screen render method".into()) };
    let interface = entry.pass.interface.as_deref().ok_or("missing screen shader bindings")?;
    let mut modes = Vec::new();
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
        let mode = authored.int("bitmap extern RTT mode");
        if mode != 0 {
            modes.push((name.to_owned(), texture_index(binding), mode));
        }
    }
    Ok(modes)
}

/// The corners already carry the texture coordinates of the whole picture, so
/// the transforms of ODST (`screenspace_sampler_xform`, Sapien `0x1408CD4B0`)
/// and Reach (all others, Sapien `0x140A5BB80`) keep them. Reach alone has a
/// pixel space: the pixels of the picture from its top left corner.
fn shader_coordinates(view: &View) -> DrawOverrides {
    const WHOLE: [f32; 4] = [1.0, 1.0, 0.0, 0.0];
    let [width, height] = view.size.map(|side| side as f32);
    let pixels = [width, height, -0.4999, -0.4999];
    let rows = [
        ("screenspace_sampler_xform", WHOLE),
        ("screenspace_xform_vs", WHOLE),
        ("inv_screenspace_xform", WHOLE),
        ("screenspace_to_pixelspace_xform_vs", pixels),
        ("screenspace_to_pixelspace_xform", pixels),
    ];
    let mut values: Vec<_> = rows.into_iter().map(|(name, row)| (None, name, OverrideValue::Vec4(row))).collect();
    values.push((None, "pixel_to_world_relative", OverrideValue::Matrix(pixel_to_world_relative(view))));
    DrawOverrides { values, ..DrawOverrides::default() }
}

/// Reach's matrix from a pixel, counted from the top, and a depth to the world
/// less the eye (Sapien `0x140BC4FA0`). [`View::relative_world`] counts from the
/// bottom row, the first our targets store.
fn pixel_to_world_relative(view: &View) -> [f32; 16] {
    let height = view.size[1] as f32;
    let from_the_top = [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, height, 0.0, 1.0]];
    shader_matrix(&mat_mul(&view.relative_world(), &from_the_top))
}

/// `normals`: the frame has [`NORMAL_COPY`].
fn shader_overrides(view: &View, normals: bool) -> DrawOverrides {
    let picture = MaterialTexture::frame(SHADER_COPY, SamplerState::bilinear_clamp());
    let mut textures = vec![
        (None, TextureSlot::Role(ExternTexture::SceneColor), picture.clone()),
        (None, TextureSlot::Role(ExternTexture::SceneCopy), picture),
    ];
    if normals {
        textures.push((None, TextureSlot::Role(ExternTexture::Normal), MaterialTexture::frame(NORMAL_COPY, SamplerState::point_clamp())));
    }
    DrawOverrides { textures, ..shader_coordinates(view) }
}

/// Whether a material shows the scene's normals in place of a bitmap
/// (`bitmap extern mode` 2 of Halo 4 and Halo 2 Anniversary).
fn reads_normals(shader: &SurfaceShader) -> bool {
    let SurfaceShader::Material(form) = shader else { return false };
    form.parameters.iter().filter_map(|parameter| parameter.bitmap.as_ref()).any(|bitmap| matches!(bitmap.bitmap, BitmapUse::Extern(ExternTexture::Normal)))
}

// Ours, as are the two after it: the games blend a screen shader into the sRGB
// view of the picture itself.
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
        GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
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
    mesh_of_corners(SCREEN_CORNERS, material)
}

/// [`corner_mesh`] for a pass that reads the frame's targets as they are
/// stored, bottom row first: `v` is 0 at that row.
pub(crate) fn stored_corner_mesh(material: MaterialId) -> MeshDesc {
    mesh_of_corners(SCREEN_CORNERS.map(|(at, [u, v])| (at, [u, 1.0 - v])), material)
}

fn mesh_of_corners(corners: [([f32; 2], [f32; 2]); 3], material: MaterialId) -> MeshDesc {
    let mut vertices: Vec<u8> = Vec::with_capacity(3 * 56);
    for ([x, y], [u, v]) in corners {
        let vertex = [x, y, 0.0, 1.0, u, v, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        vertices.extend(vertex.iter().flat_map(|value: &f32| value.to_le_bytes()));
    }
    let bounds = Aabb::from_points(corners.iter().map(|([x, y], _)| [*x, *y, 0.0]));
    MeshDesc::new(corner_layout(), vertices, vec![0u32, 1, 2], vec![MeshPart::new(0, 3, material)], bounds)
}

/// For the tests of every file that writes a [`ScreenPass`]:
/// naga reads the text and finds nothing wrong with it.
#[cfg(test)]
pub(crate) fn assert_wgsl(source: &str) {
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|error| panic!("{error:?}\n{source}"));
}

/// The shader `row` translates from the kit of `game` and names all these
/// members and textures. Without the kit it says nothing.
#[cfg(test)]
pub(crate) fn assert_kit_pass(game: GameId, row: EngineShaderId, members: &[&str], textures: &[&str]) {
    use crate::render_methods::shader_pass::named_texture;
    use blam_shade::shader_library::{PassRequest, ShaderLibrary, ShaderLibraryConfig};

    let Some(kit) = blam_sim::tag_files::test_kits::kit(game) else { return };
    let tags = kit.tags();
    let session = ShaderLibrary::new(ShaderLibraryConfig::default()).session(blam_sim::render_methods::shader_files::TagShaderFiles::new(&tags));
    let file = row.row().file;
    let pass = session.pass(&PassRequest::Engine { shader: row, case: 0 }).unwrap_or_else(|fault| panic!("{game:?} {file}: {fault:?}"));
    for name in members {
        assert!(pass.interface.members().any(|(_, member)| member.name == *name), "{game:?} {file}: no member {name}");
    }
    for name in textures {
        // Halo 4's samplers add an ending to the name of the texture.
        let there = ["", "Texture", "_texture"].iter().any(|end| named_texture(&pass.interface, &format!("{name}{end}")).is_some());
        assert!(there, "{game:?} {file}: no texture {name}");
    }
}

#[cfg(test)]
impl ScreenPass {
    pub(crate) fn assert_valid(&self) {
        assert_wgsl(self.stage.source().text());
    }
}

#[cfg(test)]
mod tests {
    use blam_shade::interface::BlockLifetime;
    use blam_sim::render::render_view::{look_along, reversed_projection};
    use blam_sim::tag_files::test_kits::{kit_tags, tags_under};

    use super::*;
    use crate::gpu_particle::particle_emitter_gpu_halo4::tests::Bench;
    use crate::render::render_frame_slots::Halo4Slot;
    use crate::render::views::game_views::Halo4Game;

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
        let shaders = ScreenShaders::with_quads(Vec::new());
        for pass in [&shaders.copy, &shaders.under, &shaders.encode, &turned_copy_pass()] {
            pass.assert_valid();
        }
    }

    #[test]
    fn both_blurs_of_the_light_shafts_keep_the_light() {
        for squares in [true, false] {
            let weights = shaft_weights(squares);
            assert!((weights.iter().flatten().sum::<f32>() - 1.0).abs() < 1e-5);
            assert_eq!(weights[0][0] < weights[3][3], squares);
        }
    }

    /// The kit's shaders name what the stages of the shafts give them.
    #[test]
    fn the_kit_has_the_light_shafts() {
        assert_kit_pass(GameId::Halo3, HALO3_LIGHTSHAFTS, &["g_tint", "g_sun_pos", "g_inner_size"], &["color_sampler", "depth_sampler"]);
        assert_kit_pass(GameId::Halo3, HALO3_DOWNSAMPLE_4X4_GAUSSIAN, &["ps_postprocess_pixel_size"], &["source_sampler"]);
        let blur = ["g_tint", "g_center_scale", "BLUR_WEIGHTS0", "BLUR_WEIGHTS1", "BLUR_WEIGHTS2", "BLUR_WEIGHTS3"];
        assert_kit_pass(GameId::Halo3, HALO3_RADIAL_BLUR, &blur, &["color_sampler"]);
        assert_kit_pass(GameId::Halo3, HALO3_COPY, &["ps_postprocess_scale"], &["source_sampler"]);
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
            reads: ReachTargetReads { normals: vec![(0, SamplerState::point_clamp())], stencil: None },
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
        assert_eq!(targets[0].id, TargetId::TurnedNormal);
        let mut out = StageList::new();
        shaders.pre_transparent_stages(&View::default(), &sample, &mut out);
        let stages = out.finish();
        let [copy, first, second] = stages.as_slice() else { panic!("one copy followed by two draws") };
        assert_eq!(copy.targets.inputs, [TargetRef::Frame(TargetId::Normal)]);
        assert_eq!(copy.targets.color, [NORMAL_COPY]);
        for draw in [first, second] {
            assert_eq!(draw.targets.color, [TargetRef::Hdr]);
            assert_eq!(draw.reads, [(NORMAL_COPY, Read::Material)]);
            assert!(draw.targets.depth.is_none());
        }
    }

    /// Halo 4 binds its normals (surface 14) to a screen material that asks for
    /// them, and copies the picture before each draw (Sapien `0x140B459B0`).
    #[test]
    fn a_screen_material_reads_the_normals_only_where_one_asks() {
        let named = shader("a", ScreenLayer::PreUi, 1.0).shader;
        let quad = ScreenQuad::placed(3, SCREEN_SHADER);
        for normals in [false, true] {
            let mut shaders = ScreenShaders::with_quads(vec![(named.clone(), quad)]);
            shaders.quads_read_normals = normals;
            shaders.normal_copy = normals.then(turned_copy_pass);
            let mut targets = Vec::new();
            shaders.targets(&mut targets);
            assert_eq!(targets.iter().any(|target| target.id == TargetId::TurnedNormal), normals);
            let mut out = StageList::<Halo4Game>::new();
            shaders.stages(&View::default(), &[quad, quad], Halo4Slot::AntiAliasing, &mut out);
            let stages = out.finish();
            assert_eq!(stages.iter().filter(|stage| stage.targets.color == [NORMAL_COPY]).count(), usize::from(normals), "one copy");
            assert_eq!(stages.iter().filter(|stage| stage.targets.color == [SHADER_COPY]).count(), 2, "the picture before each draw");
            let draws: Vec<_> = stages.iter().filter(|stage| matches!(stage.kind, StageKind::Draw(_))).collect();
            assert!(draws.len() == 2 && draws.iter().all(|draw| draw.reads.contains(&(NORMAL_COPY, Read::Material)) == normals));
        }
    }

    /// What `mul(v, transpose(m))` makes of the matrix: the rays of the picture's
    /// corners, the first pixel at its top left.
    #[test]
    fn reach_pixels_count_from_the_top_left_in_the_world_matrix() {
        let (position, forward) = ([100.0, 200.0, 30.0], [1.0, 0.0, 0.0]);
        let view = View {
            position,
            view: look_along(position, forward, [0.0, 0.0, 1.0]),
            projection: reversed_projection(0.8, 1.5, 0.0078125, Some(10240.0)),
            size: [1200, 800],
            forward,
            ..View::default()
        };
        let matrix = pixel_to_world_relative(&view);
        let ray = |x: f32, y: f32| {
            let pixel = [x, y, 0.2, 1.0];
            let world: [f32; 3] = std::array::from_fn(|row| (0..4).map(|lane| matrix[row * 4 + lane] * pixel[lane]).sum());
            assert!(world[0] > 0.0, "ahead of the eye");
            [world[1] / world[0], world[2] / world[0]]
        };
        // Along +x with z up, the left of the picture is +y.
        let up = (0.8f32 * 0.5).tan();
        let left = up * 1.5;
        for ((x, y), want) in [((0.0, 0.0), [left, up]), ((1200.0, 0.0), [-left, up]), ((0.0, 800.0), [left, -up]), ((600.0, 400.0), [0.0, 0.0])] {
            let got = ray(x, y);
            assert!(got.iter().zip(want).all(|(got, want)| (got - want).abs() < 1e-3), "({x}, {y}): {got:?}, not {want:?}");
        }
    }

    #[test]
    fn a_shader_that_tests_the_stencil_reads_the_scenes_and_keeps_it_unattached() {
        let night = shader("night", ScreenLayer::PreTransparents, 1.0);
        let mut shaders = ScreenShaders::with_quads(Vec::new());
        shaders.pre_transparents.push((night.shader.clone(), ReachScreenDraw {
            quad: ScreenQuad::placed(3, SCREEN_SHADER),
            state: screen_state(),
            reads: ReachTargetReads { normals: Vec::new(), stencil: Some(StencilRead { index: 2, transform: [1.0, -1.0, 0.0, 1.0] }) },
        }));
        let mut out = StageList::new();
        shaders.pre_transparent_stages(&View::default(), &[night], &mut out);
        let stages = out.finish();
        let [draw] = stages.as_slice() else { panic!("one draw and no copy of the normals") };
        assert_eq!(draw.reads, [(TargetRef::Depth, Read::Material)]);
        assert!(draw.targets.depth.is_none());
        let StageKind::Draw(stage) = &draw.kind else { panic!("a draw") };
        let overrides = stage.overrides.as_ref().expect("the shader's values");
        assert!(overrides.textures.iter().any(|(_, slot, _)| *slot == TextureSlot::Index(2)));
        assert!(overrides.values.contains(&(None, STENCIL_TRANSFORM, OverrideValue::Vec4([1.0, -1.0, 0.0, 1.0]))));
    }

    /// Every constant that a `shader_screen` of the kits reads has a value: the
    /// shader's own, or the stage's that draws its layer. So has every bitmap
    /// that Reach's engine binds. Halo 3's kit has no such shader.
    #[test]
    fn every_kit_screen_shader_gets_all_it_reads() {
        for game in [GameId::Halo3Odst, GameId::HaloReach] {
            let Some(bench) = Bench::of(game) else { continue };
            let root = kit_tags(game);
            let paths = tags_under(&root, &root, "shader_screen");
            assert!(!paths.is_empty(), "{game:?} has screen shaders");
            let entries = screen_entries(game).expect("a game with screen shaders");
            let view = View { size: [1200, 800], ..View::default() };
            let (mut missing, mut in_the_world, mut by_stencil) = (Vec::new(), Vec::new(), Vec::new());
            bench.with(|build| {
                for path in &paths {
                    let at = Some(TagReferenceAt { group: u32::from_be_bytes(*b"rmss"), name: path });
                    let shader = surface_shader(build.tags, at);
                    let material = Gen3Material::new(build, &shader, entries, LightKind::None, PrtKind::None, SurfaceInputs::default())
                        .unwrap_or_else(|why| panic!("{game:?} {path}: {why}"));
                    let entry = material.entry(SCREEN_SHADER, VertexKind::World).expect("the one entry");
                    let early = build.tags.tag((b"rmss", path.as_str())).expect("the shader's tag").root().option("render layer") == "pre-transparents";
                    let overrides = if early {
                        let reads = reach_target_reads(at, build, &material, entry).unwrap_or_else(|why| panic!("{game:?} {path}: {why}"));
                        if reads.stencil.is_some() {
                            by_stencil.push(path.clone());
                        }
                        reads.overrides(&view)
                    } else {
                        if game == GameId::HaloReach {
                            let modes = reach_bitmap_modes(at, build, &material, entry).unwrap_or_else(|why| panic!("{path}: {why}"));
                            // Only the stage before the transparents has these two.
                            missing.extend(modes.iter().filter(|(.., mode)| matches!(mode, 7 | 8)).map(|(name, ..)| format!("{path}: {name}")));
                        }
                        shader_overrides(&view, false)
                    };
                    let SurfaceShader::Method(method) = &shader else { panic!("{path}: no render method") };
                    // The text hands these to every overlay function, and only
                    // the `detail` ones read them.
                    let unread = |name: &str| {
                        let overlay = ["UserParameter_detail_fade_", "UserParameter_detail_multiplier_"].iter().find_map(|start| name.strip_prefix(start));
                        overlay.is_some_and(|overlay| matches!(method.option(&format!("overlay_{overlay}")), Some("none" | "tint_add_color")))
                    };
                    let interface = entry.pass.interface.as_deref().expect("a translated pass");
                    for (lifetime, member) in interface.members() {
                        if member.name == "pixel_to_world_relative" {
                            in_the_world.push(path.clone());
                        }
                        // The view's block is the frame's to fill.
                        if lifetime == BlockLifetime::View || entry.gives(&member.name) || overrides.values.iter().any(|(_, name, _)| *name == member.name) || unread(&member.name) {
                            continue;
                        }
                        missing.push(format!("{path}: {}", member.name));
                    }
                }
            });
            assert!(missing.is_empty(), "{game:?} leaves these at 0: {missing:#?}");
            let ends = |paths: &[String]| paths.iter().filter_map(|path| path.rsplit('\\').next()).map(str::to_owned).collect::<Vec<_>>();
            if game == GameId::HaloReach {
                assert_eq!(ends(&in_the_world), ["night_vision_elite", "night_vision", "sniper_vision"]);
                assert_eq!(ends(&by_stencil), ["night_vision_elite", "night_vision"]);
            } else {
                assert!(in_the_world.is_empty() && by_stencil.is_empty());
            }
        }
    }
}
