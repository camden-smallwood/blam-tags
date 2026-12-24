//! ODST's VISR (`vision_mode_render`, tag_test `0x14059BF10`): the outlines a
//! `vision_mode` tag draws over the finished picture, each kind of object in its
//! own color, and the ping that runs out over the world. Explicit shader 91,
//! `hud_camera_nightvision`; the settings and the numbers it reads are
//! [`VisionMode`]'s and [`VisrConstants`]'.
//!
//! - When: after the scene's own end of the picture, while the screen effects'
//!   `vision mode` is above 0 (Sapien `0x14064F740`), or by the viewer's switch.
//! - Outlines: the Laplacian of the depth over its four neighbors, as a share of
//!   the depth between them. Where it is positive the class's `overlapping
//!   dimming factor` takes from it.
//! - Classes: the stencil says what stands at a pixel, `(stencil + 32) >> 6`.
//!   The view starts it at 254, which is the last class, and the objects of the
//!   other classes are drawn into it again (`0x14089E4F0`, `0x14089F5F0`).
//!   Structure and instanced geometry stay in the last class.
//! - Blend: the class's alpha is only what it takes from the picture, so a class
//!   of alpha 0 still adds its color.
//!
//! Left out: the ping's sound and the fade with the HUD.

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::models::models::LoadedObject;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::render::render_hud_camera_view_odst::{NOTHING_CLASS, vision_class};
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::DefaultImage;
use blam_sim::scenario::scenario_level_assembly::GameAssembly;
use blam_sim::scenario::scenario_level_assembly_odst::{VisionMode, VisrCamera, VisrClass, VisrConstants, visr_constants};
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::main::screenshot::picture_window;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, PassState, StencilKey};
use crate::rasterizer::rasterizer_stencil_modes::{OdstStencilMode, stencil_mode};
use crate::render::render_frame_ids::StageId;
use crate::render::render_frame_slots::Halo3Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::DrawableTags;
use crate::render::render_layer_filter::Layer;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{ClearValues, DrawStage, OverrideValue, PassFilter, Select, StageDesc, StageView, TargetRef, TargetSet};
use crate::render::render_view_features::{FeatureGame, VisrView};
use crate::render::render_visibility::VisibleSet;
use crate::render::screen_postprocess::{SCREEN_QUAD, ScreenQuad, quad_pass, quad_values, screen_state};
use crate::render::views::game_views::{Halo3Game, Halo3View, Halo3ViewState};
use crate::render_methods::gen3_entries::ALBEDO;
use crate::render_methods::material_build::request_ahead;
use crate::render_methods::render_method_submit::{DrawContext, MaterialTexture};
use crate::render_methods::shader_pass::DrawSlots;

/// The stencil a view starts with: structure, scenery, whatever is no object of
/// a class of its own.
const WORLD_STENCIL: u32 = 254;

/// The classes an object can be in; the one after them is the world's.
const OBJECT_CLASSES: usize = NOTHING_CLASS;

/// The vision mode of one world.
pub struct Visr {
    mode: VisionMode,
    camera: VisrCamera,
    classes: Classes,
    quad: ScreenQuad,
}

/// What an object is to the player.
enum Classes {
    /// By `Level::objects` index.
    Level(Vec<VisrClass>),
    /// An object shown alone: every pixel is of its class, and no stencil tells
    /// them apart.
    Lone(usize),
}

impl Visr {
    /// `None` outside ODST, and where no vision mode is named.
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        if cx.known_game()? != GameId::Halo3Odst {
            return Ok(None);
        }
        let Some((mode, camera, classes)) = settings(cx) else { return Ok(None) };
        let build = cx.materials()?;
        let mask = mode.mask_bitmap.as_ref().map(|path| TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: path.clone() });
        let mask = build.textures.bitmap(cx.tags, mask.as_ref(), DefaultImage::White, TextureKind::D2, SamplerState::wrap());
        let stencil = match classes {
            Classes::Level(_) => own_class_only(),
            Classes::Lone(_) => StencilKey::NONE,
        };
        let pass = quad_pass("odst visr", SHADER_ROWS, &[TextureKind::D2, TextureKind::D2], VISR_TEXT)
            .draw_values(&["rows"], Arc::new(write_rows))
            .entry(SCREEN_QUAD)
            .state(visr_state(stencil))
            .texture("depth", MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()))
            .texture("mask", mask)
            .build()
            .map_err(LoadError::Failed)?;
        request_ahead(cx.sink, &*pass);
        Ok(Some(Self { mode, camera, classes, quad: ScreenQuad::new(sink, SCREEN_QUAD, pass) }))
    }

    /// The colors of `class` where the stencil has it.
    fn outlines(&self, view: &View, constants: &VisrConstants, class: usize) -> StageDesc {
        let depth = match self.classes {
            Classes::Level(_) => Some(TargetRef::Depth),
            Classes::Lone(_) => None,
        };
        let targets = TargetSet { color: vec![TargetRef::Ldr], depth, inputs: Vec::new() };
        let rows = quad_values(visr_rows(view, constants, class));
        StageDesc {
            stencil_reference: stencil_of(class),
            depth_read_only: depth.is_some(),
            state: Some(visr_state(if depth.is_some() { own_class_only() } else { StencilKey::NONE })),
            ..self.quad.draw(StageId::Visr, view, targets, &[TargetRef::Depth], rows)
        }
    }

    fn draw(&self, cx: &FrameContext<'_>, constants: &VisrConstants, out: &mut StageList<Halo3Game>) {
        let view = &cx.input.view;
        let classes = match &self.classes {
            Classes::Level(classes) => classes,
            Classes::Lone(class) => {
                out.push(Halo3Slot::Visr, self.outlines(view, &constants.for_class(*class), *class));
                return;
            }
        };
        out.push(
            Halo3Slot::Visr,
            StageDesc {
                targets: only_depth(),
                clear: Some(ClearValues { stencil: Some(WORLD_STENCIL), ..ClearValues::default() }),
                ..StageDesc::clear(StageId::Clear)
            },
        );
        let seen = seen_by_class(cx, classes);
        let there: Vec<usize> = (0..OBJECT_CLASSES).filter(|class| !seen[*class].instances.is_empty()).collect();
        for (class, visible) in seen.into_iter().enumerate().filter(|(_, visible)| !visible.instances.is_empty()) {
            out.push(Halo3Slot::Visr, mark(view, class, visible));
        }
        for class in there.into_iter().chain([NOTHING_CLASS]) {
            out.push(Halo3Slot::Visr, self.outlines(view, constants, class));
        }
    }
}

/// The level's own, or the globals' for an object shown alone. The camera of a
/// level flies; an object is looked at as on foot.
fn settings(cx: &LoadCx<'_>) -> Option<(VisionMode, VisrCamera, Classes)> {
    match (cx.level, cx.object) {
        (Some(level), _) => match &level.assembly.own {
            GameAssembly::Odst(own) => {
                let mode = own.vision_mode.as_ref()?.settings.clone();
                Some((mode, VisrCamera::Flying, Classes::Level(own.visr_classes.clone())))
            }
            GameAssembly::None
            | GameAssembly::Halo1(_)
            | GameAssembly::Halo2(_)
            | GameAssembly::Halo3(_)
            | GameAssembly::Reach(_)
            | GameAssembly::Halo4(_) => None,
        },
        (None, Some(object)) => Some((VisionMode::read(cx.tags)?, VisrCamera::OnFoot, Classes::Lone(class_of(cx, object)))),
        (None, None) => None,
    }
}

fn class_of(cx: &LoadCx<'_>, object: &LoadedObject) -> usize {
    let tag = object.objects.definition_of(ObjectIndex(0)).and_then(|definition| cx.tags.noted(cx.tags.tag(&definition.tag)));
    tag.map_or(NOTHING_CLASS, |tag| vision_class(&tag))
}

/// What the stencil holds where an object of `class` stands (`class * 63.75`).
fn stencil_of(class: usize) -> u32 {
    if class < OBJECT_CLASSES { class as u32 * 255 / 4 } else { WORLD_STENCIL }
}

fn own_class_only() -> StencilKey {
    let face = wgpu::StencilFaceState { compare: wgpu::CompareFunction::Equal, ..wgpu::StencilFaceState::IGNORE };
    StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask: 0xFF, write_mask: 0 })
}

/// `_alpha_blend_multiply_add`, mode 7 (`0x14090C8E0`, set around the pass by
/// `c_hud_camera_view::render`, `0x14093D7D0`). The picture keeps its alpha.
fn visr_state(stencil: StencilKey) -> PassState {
    let component = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    };
    PassState {
        blend: [BlendKey::new(Some(wgpu::BlendState { color: component, alpha: component })); 4],
        write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4],
        stencil,
        ..screen_state()
    }
}

fn only_depth() -> TargetSet {
    TargetSet { depth: Some(TargetRef::Depth), ..TargetSet::default() }
}

/// The visible objects of each class. What a placed object carries is of its
/// class. An object placed since the level was loaded has none yet and counts as
/// the world.
fn seen_by_class(cx: &FrameContext<'_>, classes: &[VisrClass]) -> [VisibleSet; OBJECT_CLASSES] {
    let objects = cx.world.objects.objects();
    let mut seen: [VisibleSet; OBJECT_CLASSES] = Default::default();
    for &(slot, fade) in &cx.visible.set.instances {
        let created = cx.world.instance(slot).object.and_then(|object| objects.created_with(object));
        let class = created.and_then(|created| classes.get(created as usize).copied().flatten());
        let Some(set) = class.and_then(|class| seen.get_mut(usize::from(class))) else { continue };
        set.instances.push((slot, fade));
        if let Some(parts) = cx.visible.set.parts_of(slot) {
            set.parts.push((slot, Arc::clone(parts)));
        }
    }
    for set in &mut seen {
        set.parts.sort_unstable_by_key(|(slot, _)| *slot);
    }
    seen
}

/// Writes `class` into the stencil wherever its objects are what one sees.
fn mark(view: &View, class: usize, visible: VisibleSet) -> StageDesc {
    let state = PassState { stencil: stencil_mode(OdstStencilMode::ObjectRendering), ..PassState::default() };
    StageDesc {
        targets: only_depth(),
        stencil_reference: stencil_of(class),
        view: Some(Arc::new(StageView { view: *view, visible: Some(visible), viewport: None })),
        ..StageDesc::draw(
            StageId::Visr,
            DrawStage {
                select: Select { tags: DrawableTags::OBJECT, pass: PassFilter::Opaque },
                entry: ALBEDO,
                state_override: Some(state),
                ..DrawStage::default()
            },
        )
    }
}

impl FrameFeature<Halo3Game> for Visr {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo3ViewState, out: &mut Halo3View) {
        if !cx.input.layers.shown(Layer::Post) {
            state.visr_ping = Ping::default();
            return;
        }
        let switched_on = cx.input.studio.as_ref().map_or(cx.input.layers.visr, |studio| studio.switches.visr);
        let screens = &cx.sim.effects.screens;
        let amount = if switched_on {
            1.0
        } else if screens.is_empty() {
            0.0
        } else {
            screens.sample(&cx.input.view).settings.vision().clamp(0.0, 1.0)
        };
        if amount <= 0.0 {
            state.visr_ping = Ping::default();
            return;
        }
        let seconds = state.visr_ping.seconds(cx.time);
        // While the world stands still the first ping would never leave the
        // camera, and nothing would show.
        let phase = if seconds == 0.0 && cx.dt == 0.0 { self.mode.ping(self.camera).settled_phase() } else { self.mode.phase(self.camera, seconds) };
        out.visr = Some(VisrView { constants: visr_constants(&self.mode, self.camera, phase, amount), previous_phase: phase });
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        if let Some(visr) = Halo3Game::view_of(cx.game).and_then(|view| view.visr.as_ref()) {
            self.draw(cx, &visr.constants, out);
        }
    }

    /// A vision mode that is off asks for the outlines alone. The pipelines that
    /// mark the objects are as many again as those of the objects, and until
    /// they are there the picture without them stays.
    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        if !cx.input.layers.shown(Layer::Post) {
            return;
        }
        match Halo3Game::view_of(cx.game).and_then(|view| view.visr.as_ref()) {
            Some(visr) => self.draw(cx, &visr.constants, out),
            None => out.push(Halo3Slot::Visr, self.outlines(&cx.input.view, &VisrConstants::read(&self.mode, self.camera, 0.0, 1.0), NOTHING_CLASS)),
        }
    }
}

impl LayerOutput for Visr {
    fn rebase(&mut self, at: SceneBase) {
        self.quad.rebase(at);
    }
}

/// One pane's activation. A slow frame or a hidden pane is not a toggle.
#[derive(Debug, Default)]
pub(crate) struct Ping {
    since: Option<f64>,
    seen: f64,
}

impl Ping {
    fn seconds(&mut self, now: f64) -> f64 {
        if now < self.seen {
            self.since = None;
        }
        self.seen = now;
        now - *self.since.get_or_insert(now)
    }
}

/// Four rows of the matrix from `(pixel, depth)` to the world less the eye, the
/// four numbers that turn a depth into a distance, the game's planes and the
/// falloff, the ping, and the two colors of the class.
const ROWS: usize = 9;

/// The shader's rows: the stage's, then the part of the whole picture the draw
/// is ([`picture_window`]).
const SHADER_ROWS: usize = ROWS + 1;

/// The stage's rows as the draw needs them: from (pixel, depth) by the camera
/// it draws with, which a still's tile has of its own, and the window by which
/// the mask lies over the whole picture rather than over each tile.
fn write_rows(draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>) {
    let Some((_, _, OverrideValue::Rows(rows))) = draw.overrides.and_then(|overrides| overrides.values.first()) else { return };
    let Ok(rows) = <[[f32; 4]; ROWS]>::try_from(&rows[..]) else { return };
    slots.set(0, UniformValue::Rows(&drawn_rows(rows, draw.view, picture_window(draw.overrides))));
}

fn drawn_rows(mut rows: [[f32; 4]; ROWS], view: &View, window: [f32; 4]) -> [[f32; 4]; SHADER_ROWS] {
    rows[..4].copy_from_slice(&view.relative_world());
    let mut drawn = [[0.0; 4]; SHADER_ROWS];
    drawn[..ROWS].copy_from_slice(&rows);
    drawn[ROWS] = window;
    drawn
}

fn visr_rows(view: &View, constants: &VisrConstants, class: usize) -> Vec<[f32; 4]> {
    let rules = CameraRules::ODST;
    let [a, b, c, d] = view.relative_world();
    let planes = [rules.near, rules.far.unwrap_or(f32::MAX), constants.falloff[0], 0.0];
    let [color, ping_color] = constants.colors[class.min(NOTHING_CLASS)];
    vec![a, b, c, d, view.depth_to_distance(), planes, constants.ping, color, ping_color]
}

/// `hud_camera_nightvision.hlsl` for one class. The depth is brought to the
/// game's own planes first, so that a view with others gives the same outlines.
const VISR_TEXT: &str = r"
@group(1) @binding(0) var depth: texture_2d<f32>;
@group(1) @binding(2) var mask: texture_2d<f32>;
@group(1) @binding(3) var mask_sampler: sampler;

fn stored_depth(at: vec2<i32>) -> f32 {
    let size = vec2<i32>(textureDimensions(depth));
    return textureLoad(depth, clamp(at, vec2<i32>(0), size - vec2<i32>(1)), 0).r;
}

// 0 where nothing drew.
fn game_depth(at: vec2<i32>) -> f32 {
    let stored = stored_depth(at);
    if (stored <= 0.0) {
        return 0.0;
    }
    let k = rows[4];
    let along = (k.x + k.y * stored) / (k.z + k.w * stored);
    let near = rows[5].x;
    let far = rows[5].y;
    return near * (far - along) / (along * (far - near));
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<i32>(frag.xy);
    // Where the pixel is in the whole picture: a still's tile is a part of it.
    let window = rows[9];
    let place = window.xy + frag.xy / vec2<f32>(textureDimensions(depth)) * window.zw;
    let stored = stored_depth(at);
    var cover = textureSampleLevel(mask, mask_sampler, vec2<f32>(place.x, 1.0 - place.y), 0.0).r;
    let middle = game_depth(at);
    if (middle <= 0.0 || cover <= 0.0) {
        discard;
    }
    let laplacian = vec2<f32>(
        game_depth(at + vec2<i32>(1, 0)) + game_depth(at - vec2<i32>(1, 0)) - 2.0 * middle,
        game_depth(at + vec2<i32>(0, 1)) + game_depth(at - vec2<i32>(0, 1)) - 2.0 * middle);
    var gradient = clamp(length(laplacian) / middle, 0.0, 1.0);
    if (gradient <= 1.0 / 255.0) {
        discard;
    }
    let color = rows[7];
    let ping_color = rows[8];
    if (laplacian.x + laplacian.y > 0.0) {
        gradient = gradient * ping_color.a;
    }
    let point = mat4x4<f32>(rows[0], rows[1], rows[2], rows[3]) * vec4<f32>(frag.xy, stored, 1.0);
    let away = length(point.xyz / point.w);
    let ping = rows[6];
    cover = cover * exp2(-pow(away * rows[5].z, 8.0)) * step(away, ping.y);
    let boost = pow(clamp(1.0 + ping.z * (ping.x - away), 0.0, 1.0), 4.0) * step(away, ping.x);
    return vec4<f32>(gradient * (color.rgb + ping_color.rgb * boost), color.a) * cover;
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::screen_postprocess::assert_quad_wgsl;

    #[test]
    fn the_text_is_valid() {
        assert_quad_wgsl(SHADER_ROWS, VISR_TEXT);
        assert_eq!(visr_rows(&View::default(), &VisrConstants::read(&VisionMode::default(), VisrCamera::Flying, 0.0, 1.0), 9).len(), ROWS);
    }

    /// The mask lies over the whole picture: a still's tile reads its own part
    /// of it (the row after the stage's), and the rows from (pixel, depth) are
    /// the tile's camera's. On screen the window is the whole picture.
    #[test]
    fn a_tile_reads_its_part_of_the_mask() {
        let constants = VisrConstants::read(&VisionMode::default(), VisrCamera::Flying, 0.0, 1.0);
        let whole = View { size: [200, 100], ..View::default() };
        let rows = <[[f32; 4]; ROWS]>::try_from(&visr_rows(&whole, &constants, 0)[..]).unwrap();
        assert_eq!(drawn_rows(rows, &whole, picture_window(None))[..ROWS], rows, "on screen the rows are the stage's");
        assert_eq!(drawn_rows(rows, &whole, picture_window(None))[ROWS], [0.0, 0.0, 1.0, 1.0]);
        let tile = View { size: [100, 50], ..whole };
        let window = [0.5, 0.5, 0.5, 0.5];
        let drawn = drawn_rows(rows, &tile, window);
        assert_eq!(drawn[ROWS], window);
        assert_eq!(drawn[..4], tile.relative_world(), "the tile's own camera");
        assert_eq!(drawn[4..ROWS], rows[4..], "the rest as the stage has them");
    }

    /// The stencil of a class reads as that class.
    #[test]
    fn the_stencil_gives_the_class_back() {
        for class in 0..=NOTHING_CLASS {
            assert_eq!((stencil_of(class) + 32) >> 6, class as u32);
        }
    }

    /// Every class of the kit's `default_vision_mode` has alpha 0 and must still
    /// add its color.
    #[test]
    fn a_class_without_alpha_adds_its_color() {
        let state = visr_state(StencilKey::NONE);
        let color = state.blend[0].state().expect("a blend").color;
        assert_eq!((color.src_factor, color.dst_factor), (wgpu::BlendFactor::One, wgpu::BlendFactor::OneMinusSrcAlpha));
    }

    #[test]
    fn the_ping_starts_when_the_mode_comes_on() {
        let mut a = Halo3ViewState::default();
        let mut b = Halo3ViewState::default();
        assert_eq!(a.visr_ping.seconds(100.0), 0.0);
        assert_eq!(a.visr_ping.seconds(100.25), 0.25);
        assert_eq!(b.visr_ping.seconds(100.25), 0.0);
        assert_eq!(a.visr_ping.seconds(105.0), 5.0);
        a.visr_ping = Ping::default();
        assert_eq!(a.visr_ping.seconds(105.1), 0.0);
        assert_eq!(b.visr_ping.seconds(105.25), 5.0);
        assert_eq!(b.visr_ping.seconds(103.0), 0.0, "clock rewound");
    }

    /// With `BLAM_TEST_ODSTEK` and a GPU: VISR over ODST's Rookie on its page,
    /// switched on as the page's switch does: the outline adds light at the
    /// biped's edges and darkens nothing (every class of the kit's vision mode
    /// has alpha 0). The control: off draws the plain picture, the same before
    /// and after VISR was on.
    #[test]
    fn visr_outlines_an_odst_object_only_while_on() {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::game::game_rules::GameRules;
        use blam_tags::game::GameId;

        let game = GameId::Halo3Odst;
        let Some(mut shot) = WorldShot::object(game, (b"bipd", r"objects\characters\odst\odst")) else { return };
        shot.advance_to(3.0);
        let view = shot.opening_camera().view(GameRules::of(Some(game)).camera, [320, 240]);
        let off_input = shot.input(view);
        let mut on_input = shot.input(view);
        Arc::make_mut(on_input.studio.as_mut().expect("an object's page")).switches.visr = true;
        let off = shot.draw(&off_input);
        let visr = shot.draw(&on_input);
        assert!(visr.stats.errors.is_empty(), "{:?}", visr.stats.errors);
        assert!(visr.frame.stages.stages.iter().any(|stage| stage.id == StageId::Visr), "VISR has its stage while on");
        let again = shot.draw(&off_input);
        assert!(!again.frame.stages.stages.iter().any(|stage| stage.id == StageId::Visr), "control: no VISR stage while off");
        assert!(off.ldr == again.ldr, "off draws the plain picture after VISR was on");
        let mut changed = 0;
        for (before, after) in off.ldr.as_chunks::<4>().0.iter().zip(visr.ldr.as_chunks::<4>().0) {
            if before[..3] != after[..3] {
                changed += 1;
                assert!((0..3).all(|k| after[k] >= before[k]), "VISR darkened {before:?} to {after:?}");
            }
        }
        assert!(changed > 200, "VISR outlined {changed} pixels");
    }
}
