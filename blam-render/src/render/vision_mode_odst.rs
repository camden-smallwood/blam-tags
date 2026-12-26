//! ODST's VISR (`vision_mode_render`, tag_test `0x14059BF10`): the outlines a
//! `vision_mode` tag draws over the finished picture, each kind of object in its
//! own color, and the ping that runs out over the world. Explicit shader 91,
//! `hud_camera_nightvision`, or 94, its `_screenshot`, which has a wider filter
//! and can place its mask over a tile ([`VISR_STILL`]); the settings and the
//! numbers they read are [`VisionMode`]'s and [`VisrConstants`]'.
//!
//! - When: after the scene's own end of the picture, while the screen effects'
//!   `vision mode` is above 0 (Sapien `0x14064F740`), or by the viewer's switch.
//! - Outlines: the Laplacian of the depth over its four neighbors, as a share of
//!   the depth between them. Where it is positive the class's `overlapping
//!   dimming factor` takes from it.
//! - Classes: the stencil says what stands at a pixel, `(stencil + 32) >> 6`.
//!   The view starts it at 254, which is the last class, and the objects of the
//!   other classes are drawn into it again (`0x14089E4F0`, `0x14089F5F0`).
//!   Structure and instanced geometry stay in the last class. One draw over the
//!   picture reads depth and stencil and colors every class. An object shown
//!   alone has the whole view cleared to its own class.
//! - Blend: the class's alpha is only what it takes from the picture, so a class
//!   of alpha 0 still adds its color.
//!
//! Left out: the ping's sound and the fade with the HUD.

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::engine_shaders::{HALO3_HUD_CAMERA_NIGHTVISION, HALO3_HUD_CAMERA_NIGHTVISION_SCREENSHOT};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::models::models::LoadedObject;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::render::render_hud_camera_view_odst::{NOTHING_CLASS, vision_class};
use blam_sim::render::render_view::{Mat4, View, mat_mul};
use blam_sim::render_methods::render_method_forms::DefaultImage;
use blam_sim::scenario::scenario_level_assembly::GameAssembly;
use blam_sim::scenario::scenario_level_assembly_odst::{VisionMode, VisrCamera, VisrClass, VisrConstants, visr_constants};
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, PassState};
use crate::rasterizer::rasterizer_stencil_modes::{OdstStencilMode, stencil_mode};
use crate::render::render_frame_ids::StageId;
use crate::render::render_frame_slots::Halo3Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::DrawableTags;
use crate::render::render_layer_filter::Layer;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{
    ClearValues, DrawOverrides, DrawStage, OverrideValue, PassFilter, Select, StageDesc, StageView, TargetRef, TargetSet,
};
use crate::render::render_view_features::{FeatureGame, VisrView};
use crate::render::render_visibility::VisibleSet;
use crate::render::screen_postprocess::{ScreenQuad, corner_mesh, kit_pass, screen_state};
use crate::render::views::game_views::{Halo3Game, Halo3View, Halo3ViewState};
use crate::render_methods::gen3_entries::ALBEDO;
use crate::render_methods::render_method_submit::{DrawContext, EntryName, MaterialTexture};
use crate::render_methods::shader_pass::DrawSlots;
use crate::sky_atm::atmosphere_fog_reach::shader_matrix;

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
    still: ScreenQuad,
}

pub(crate) const VISR: EntryName = EntryName("odst visr");
/// The same for a still that is wide or drawn in tiles, whose maker asks for it
/// in the place of [`VISR`].
pub(crate) const VISR_STILL: EntryName = EntryName("odst visr still");

/// What an object is to the player.
enum Classes {
    /// By `Level::objects` index.
    Level(Vec<VisrClass>),
    /// An object shown alone: every pixel is of its class.
    Lone(usize),
}

impl Visr {
    /// `None` outside ODST and where no vision mode is named, and with a note if
    /// the kit lacks the shader.
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        if cx.known_game()? != GameId::Halo3Odst {
            return Ok(None);
        }
        let Some((mode, camera, classes)) = settings(cx) else { return Ok(None) };
        let build = cx.materials()?;
        let mask = mode.mask_bitmap.as_ref().map(|path| TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: path.clone() });
        let mask = build.textures.bitmap(cx.tags, mask.as_ref(), DefaultImage::White, TextureKind::D2, SamplerState::wrap());
        let made = [(VISR, HALO3_HUD_CAMERA_NIGHTVISION), (VISR_STILL, HALO3_HUD_CAMERA_NIGHTVISION_SCREENSHOT)].map(|(entry, shader)| {
            let depth = || MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp());
            kit_pass(build, entry, shader)?
                .state(visr_state())
                .texture("depth_sampler", depth())
                .texture("stencil_texture", depth())
                .texture("mask_sampler", mask.clone())
                .draw_values(&NAMES, Arc::new(write_visr))
                .build()
        });
        match made {
            [Ok(quad), Ok(still)] => Ok(Some(Self {
                mode,
                camera,
                classes,
                quad: ScreenQuad::on(sink, VISR, quad, corner_mesh),
                still: ScreenQuad::on(sink, VISR_STILL, still, corner_mesh),
            })),
            [Err(why), _] | [_, Err(why)] => {
                cx.note(format!("the VISR is not drawn: {why}"));
                Ok(None)
            }
        }
    }

    /// The outlines and the ping over the finished picture.
    fn outlines(&self, view: &View, constants: &VisrConstants) -> StageDesc {
        let targets = TargetSet { color: vec![TargetRef::Ldr], ..TargetSet::default() };
        let numbers = (None, NUMBERS, OverrideValue::Rows(visr_rows(constants).into()));
        let numbers = DrawOverrides { values: vec![numbers], ..DrawOverrides::default() };
        self.still.beside(self.quad.draw(StageId::Visr, view, targets, &[TargetRef::Depth], numbers))
    }

    fn draw(&self, cx: &FrameContext<'_>, constants: &VisrConstants, out: &mut StageList<Halo3Game>) {
        let view = &cx.input.view;
        match &self.classes {
            Classes::Level(classes) => {
                out.push(Halo3Slot::Visr, every_pixel_of(NOTHING_CLASS));
                for (class, visible) in seen_by_class(cx, classes).into_iter().enumerate().filter(|(_, visible)| !visible.instances.is_empty()) {
                    out.push(Halo3Slot::Visr, mark(view, class, visible));
                }
            }
            Classes::Lone(class) => out.push(Halo3Slot::Visr, every_pixel_of(*class)),
        }
        out.push(Halo3Slot::Visr, self.outlines(view, constants));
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

/// Clears the stencil to `class`.
fn every_pixel_of(class: usize) -> StageDesc {
    StageDesc {
        targets: only_depth(),
        clear: Some(ClearValues { stencil: Some(stencil_of(class)), ..ClearValues::default() }),
        ..StageDesc::clear(StageId::Clear)
    }
}

/// `_alpha_blend_multiply_add`, mode 7 (`0x14090C8E0`, set by the view's
/// render, `0x14089F5F0`). The picture keeps its alpha.
fn visr_state() -> PassState {
    let component = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    };
    PassState {
        blend: [BlendKey::new(Some(wgpu::BlendState { color: component, alpha: component })); 4],
        write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4],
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
            None => out.push(Halo3Slot::Visr, self.outlines(&cx.input.view, &VisrConstants::read(&self.mode, self.camera, 0.0, 1.0))),
        }
    }
}

impl LayerOutput for Visr {
    fn rebase(&mut self, at: SceneBase) {
        self.quad.rebase(at);
        self.still.rebase(at);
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

/// The stage's numbers. The shader has no member of this name: each draw works
/// its constants out of them for the camera it draws with, which a still's tile
/// has of its own.
const NUMBERS: &str = "visr";

/// The falloff, the ping, and the two colors of each class (`colors[5][2]`).
const ROWS: usize = 12;

const NAMES: [&str; 4] = ["screen_to_world", "falloff", "ping", "colors"];

fn visr_rows(constants: &VisrConstants) -> [[f32; 4]; ROWS] {
    let mut rows = [[0.0; 4]; ROWS];
    let given = [constants.falloff, constants.ping].into_iter().chain(constants.colors.iter().flatten().copied());
    for (row, value) in rows.iter_mut().zip(given) {
        *row = value;
    }
    rows
}

/// From the shader's `(texture coordinate, depth)` to the world less the eye.
/// Both the coordinate and the view's pixels count the stored rows.
fn screen_to_world(view: &View) -> Mat4 {
    let [width, height] = view.size.map(|side| side.max(1) as f32);
    let to_pixel = [[width, 0.0, 0.0, 0.0], [0.0, height, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    mat_mul(&view.relative_world(), &to_pixel)
}

fn write_visr(draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>) {
    let given = draw.overrides.and_then(|overrides| overrides.values.iter().find(|(_, name, _)| *name == NUMBERS));
    let Some((_, _, OverrideValue::Rows(rows))) = given else { return };
    let Some(([falloff, ping], colors)) = rows.split_first_chunk() else { return };
    let Ok(colors) = <&[[f32; 4]; ROWS - 2]>::try_from(colors) else { return };
    slots.set(0, UniformValue::Matrix(&shader_matrix(&screen_to_world(draw.view))));
    slots.set(1, UniformValue::Vec4(*falloff));
    slots.set(2, UniformValue::Vec4(*ping));
    slots.set(3, UniformValue::Rows(colors));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::screen_postprocess::assert_kit_pass;

    #[test]
    fn the_kit_names_what_the_visr_sets() {
        for shader in [HALO3_HUD_CAMERA_NIGHTVISION, HALO3_HUD_CAMERA_NIGHTVISION_SCREENSHOT] {
            assert_kit_pass(GameId::Halo3Odst, shader, &NAMES, &["depth_sampler", "stencil_texture", "mask_sampler"]);
        }
    }

    /// The shader's place is that of the stored pixel, and a still's tile has its
    /// own camera's.
    #[test]
    fn the_shader_finds_the_world_behind_a_stored_pixel() {
        use blam_sim::render::render_view::mat_vec;
        let whole = View { size: [200, 100], ..View::default() };
        for view in [whole, View { size: [100, 50], ..whole }] {
            let [width, height] = view.size.map(|side| side as f32);
            let place = mat_vec(&screen_to_world(&view), [0.25, 0.9, 0.5, 1.0]);
            let stored = mat_vec(&view.relative_world(), [0.25 * width, 0.9 * height, 0.5, 1.0]);
            assert!(place.iter().zip(stored).all(|(a, b)| (a - b).abs() <= 1e-4 * (1.0 + b.abs())), "{place:?} {stored:?}");
        }
    }

    /// The shader multiplies by the transpose from the right, so what it gets is
    /// the products of the uploaded columns with the place.
    #[test]
    fn the_shader_gets_the_matrix_by_its_rows() {
        use blam_sim::render::render_view::{look_along, mat_vec, reversed_projection};
        let (position, forward) = ([8.0, -3.0, 4.0], [0.6, 0.8, 0.0]);
        let view = View {
            position,
            forward,
            view: look_along(position, forward, [0.0, 0.0, 1.0]),
            projection: reversed_projection(1.2, 2.0, 0.05, None),
            size: [200, 100],
            ..View::default()
        };
        let matrix = screen_to_world(&view);
        let place = [0.25, 0.9, 0.05, 1.0];
        let uploaded = shader_matrix(&matrix);
        let read: Vec<f32> = uploaded.as_chunks::<4>().0.iter().map(|column| column.iter().zip(place).map(|(a, b)| a * b).sum()).collect();
        assert!(read.iter().zip(mat_vec(&matrix, place)).all(|(a, b)| (a - b).abs() <= 1e-4 * (1.0 + b.abs())), "{read:?}");
        // By its columns the place would be another.
        assert_ne!(uploaded.as_slice(), matrix.as_flattened());
    }

    /// The stencil of a class reads as that class.
    #[test]
    fn the_stencil_gives_the_class_back() {
        for class in 0..=NOTHING_CLASS {
            assert_eq!((stencil_of(class) + 32) >> 6, class as u32);
        }
    }

    /// The colors stand by class, each with its ping color after it.
    #[test]
    fn the_colors_stand_by_class() {
        let mut constants = VisrConstants::read(&VisionMode::default(), VisrCamera::OnFoot, 0.0, 1.0);
        for (class, colors) in constants.colors.iter_mut().enumerate() {
            *colors = [[class as f32, 0.0, 0.0, 0.0], [class as f32, 1.0, 0.0, 0.0]];
        }
        let rows = visr_rows(&constants);
        assert_eq!([rows[0], rows[1]], [constants.falloff, constants.ping]);
        for class in 0..=NOTHING_CLASS {
            assert_eq!([rows[2 + 2 * class], rows[3 + 2 * class]], constants.colors[class]);
        }
    }

    /// Every class of the kit's `default_vision_mode` has alpha 0 and must still
    /// add its color.
    #[test]
    fn a_class_without_alpha_adds_its_color() {
        let state = visr_state();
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
