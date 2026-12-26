//! The picture in a scope's glass (`tron_effect`): the edges of the depth in the
//! middle of the view, and in green what the stencil marks as a
//! [`DrawableTags::SCOPE_TARGET`]. The kit's shader 60, `sniper_scope`, draws it
//! at the end of `render_albedo` (Halo 3 Sapien `0x140861530`, ODST
//! `0x1408E4D00`, Reach `0x140BDD1E0`).
//!
//! It shows on the live screens of scopes, of the Ghost's dashboard and of the
//! Gauss turret: any shader with the flag `calculate Z camera` asks for it while
//! it is drawn, and reads it as
//! [`ExternTexture::ScopeCamera`](crate::render_methods::engine_rows::ExternTexture::ScopeCamera).
//! ODST and Reach draw it in the frame after (ODST `0x140885D60`, Reach
//! `0x140BAFF90` and `0x140B4B770`).
//!
//! Halo 4 and Halo 2 Anniversary have the pass too (`0x140C9BB00`), but only the
//! weapon in a player's hands asks for it (`0x140C7D150`, a flag of the first
//! person passes `0x140C45DB0`; Halo 2 Anniversary `0x140C7B7C0`). Without a
//! player the glass shows its own bitmap (`0x140C279A0`), so there is none here.
//!
//! [`DrawableTags::SCOPE_TARGET`]: crate::render::render_instance::DrawableTags::SCOPE_TARGET

use std::marker::PhantomData;
use std::sync::Arc;

use blam_shade::shader_library::engine_shaders::{EngineShaderId, HALO3_SNIPER_SCOPE, REACH_SNIPER_SCOPE};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_view::View;
use blam_tags::game::GameId;

use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render::render_debug_structure::DebugColor;
use crate::render::render_frame_graph::GraphCaps;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::{Halo3Slot, ReachSlot};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::{Instance, PartChoice};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshEntry, PartKind};
use crate::render::render_scene::Scene;
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{ClearValues, Content, DrawOverrides, StageDesc, StageKind, TargetDesc, TargetRef, TargetSet};
use crate::render::render_view_features::FeatureGame;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_world::WorldRef;
use crate::render::screen_postprocess::{ScreenQuad, corner_mesh, kit_pass};
use crate::render::views::game_views::{Halo3Game, Halo3View, Halo3ViewState, ReachGame, ReachView, ReachViewState};
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialTexture};

pub(crate) const SCOPE_SCREEN: TargetRef = TargetRef::Frame(TargetId::ScopeScreen);

/// The window's shape, which is not quite that of Reach's surface.
const SCOPE_ASPECT: f32 = 1.8;
/// What the games multiply the edges and the living with.
const SCOPE_SCALE: [f32; 4] = [500.0, 1000.0, 500.0, 1.0];
/// The longest side that every device takes a viewport of. Only a view about
/// twelve times as wide as high, or seven times as high as wide, would need
/// more; it gets no picture.
const VIEWPORT_LIMIT: f32 = 8192.0;

const SCOPE: EntryName = EntryName("scope screen");

/// What a game draws the picture with, and onto what.
pub(crate) struct ScopeRules {
    shader: EngineShaderId,
    /// The shader's name for [`SCOPE_SCALE`].
    scale: &'static str,
    size: [u32; 2],
    format: wgpu::TextureFormat,
}

/// A game whose editor draws the picture.
pub(crate) trait ScopeGame: FeatureGame {
    const RULES: ScopeRules;
    /// Before the first pass that can read the picture.
    const CLEAR: Self::Slot;
    const SCREEN: Self::Slot;

    fn picture(view: &Self::View) -> Option<&ScopePicture>;
    fn picture_mut(view: &mut Self::View) -> &mut Option<ScopePicture>;
    fn request(state: &mut Self::ViewState) -> &mut ScopeRequest;
}

/// ODST too.
impl ScopeGame for Halo3Game {
    const RULES: ScopeRules =
        ScopeRules { shader: HALO3_SNIPER_SCOPE, scale: "ps_postprocess_scale", size: [576, 320], format: wgpu::TextureFormat::Rg16Unorm };
    const CLEAR: Halo3Slot = Halo3Slot::Clear;
    const SCREEN: Halo3Slot = Halo3Slot::ScopeScreen;

    fn picture(view: &Halo3View) -> Option<&ScopePicture> {
        view.scope_screen.as_ref()
    }
    fn picture_mut(view: &mut Halo3View) -> &mut Option<ScopePicture> {
        &mut view.scope_screen
    }
    fn request(state: &mut Halo3ViewState) -> &mut ScopeRequest {
        &mut state.scope_request
    }
}

impl ScopeGame for ReachGame {
    /// The surface is number 55 of the table at `0x1423D2670`.
    const RULES: ScopeRules =
        ScopeRules { shader: REACH_SNIPER_SCOPE, scale: "scale", size: [480, 270], format: wgpu::TextureFormat::Rg8Unorm };
    const CLEAR: ReachSlot = ReachSlot::Clear;
    const SCREEN: ReachSlot = ReachSlot::ScopeScreen;

    fn picture(view: &ReachView) -> Option<&ScopePicture> {
        view.scope_screen.as_ref()
    }
    fn picture_mut(view: &mut ReachView) -> &mut Option<ScopePicture> {
        &mut view.scope_screen
    }
    fn request(state: &mut ReachViewState) -> &mut ScopeRequest {
        &mut state.scope_request
    }
}

/// The picture of one view.
pub(crate) struct ScopePicture {
    /// A part drawn before the picture reads it, so it is cleared first.
    opaque_reader: bool,
}

/// The current request of a game that draws the picture a frame later, and the
/// one collected for the following picture.
#[derive(Default)]
pub(crate) struct ScopeRequest {
    frame: Option<u64>,
    active: bool,
    pending: bool,
}

impl ScopeRequest {
    fn collect(&mut self, frame: u64, requested: bool) -> bool {
        if self.frame != Some(frame) {
            self.active = self.pending;
            self.frame = Some(frame);
        }
        self.pending = requested;
        self.active
    }
}

/// The part of a view of `size` pixels that a scope shows, `[x, y, width,
/// height]` from the top left: the middle half each way, made as wide as the
/// picture by cutting the longer side
/// (`c_tron_effect::resolve_and_process_z_camera`, MCC `0x1806F9760`; Reach
/// `0x140BDD4C0`).
fn scope_window(size: [u32; 2]) -> [f32; 4] {
    let [width, height] = size.map(|side| side.max(1) as i32);
    let middle_half = |side: i32| {
        let (middle, quarter) = (side as f32 * 0.5, (side / 4) as f32);
        ((middle - quarter) as i32, (middle + quarter) as i32)
    };
    let ((mut x0, mut x1), (mut y0, mut y1)) = (middle_half(width), middle_half(height));
    let aspect = width as f32 / height as f32;
    if aspect > SCOPE_ASPECT + 0.001 {
        let wanted = ((y1 - y0) as f32 * SCOPE_ASPECT + 0.5).floor() as i32;
        let cut = (x1 - x0 - wanted) / 2;
        (x0, x1) = (x0 + cut, x1 - cut);
    } else if aspect < SCOPE_ASPECT - 0.001 {
        let wanted = ((x1 - x0) as f32 * (1.0 / SCOPE_ASPECT) + 0.5).floor() as i32;
        let cut = (y1 - y0 - wanted) / 2;
        (y0, y1) = (y0 + cut, y1 - cut);
    }
    [x0 as f32, y0 as f32, (x1 - x0) as f32, (y1 - y0) as f32]
}

/// Where the corners of the whole view lie, in pixels of a picture of `picture`
/// that shows only the window. The games give the quad the window as its
/// texture coordinates; the depth and the stencil stay whole. `None`: past
/// [`VIEWPORT_LIMIT`].
fn view_corners(view: [u32; 2], picture: [u32; 2]) -> Option<[f32; 4]> {
    let [x, y, width, height] = scope_window(view);
    let view = view.map(|side| side.max(1) as f32);
    // Targets hold the bottom row first.
    let bottom = view[1] - y - height;
    let texel = [picture[0] as f32 / width.max(1.0), picture[1] as f32 / height.max(1.0)];
    let corners = [-x * texel[0], -bottom * texel[1], view[0] * texel[0], view[1] * texel[1]];
    corners.iter().all(|edge| edge.abs() <= VIEWPORT_LIMIT).then_some(corners)
}

pub(crate) struct ScopeScreen<G> {
    /// The picture is drawn in the frame after the one that asked.
    is_delayed: bool,
    /// `None`, with a note, if the kit lacks the shader.
    quad: Option<ScreenQuad>,
    asking: Vec<(u32, Arc<[ScopePart]>)>,
    game: PhantomData<fn() -> G>,
}

/// A mesh part that asks for the picture.
struct ScopePart {
    index: u16,
    kind: PartKind,
}

impl<G: ScopeGame> ScopeScreen<G> {
    /// `scene`: all layers merged, every id final.
    pub(crate) fn load(cx: &LoadCx<'_>, scene: &mut Scene) -> Result<Self, LoadError> {
        let is_delayed = cx.known_game()? != GameId::Halo3;
        let asking = asking((0u32..).zip(&scene.instances), &scene.meshes, &scene.materials);
        // An edit can place one in a level that had none.
        if asking.is_empty() && cx.level.is_none() {
            return Ok(Self { is_delayed, quad: None, asking, game: PhantomData });
        }
        let pass = kit_pass(cx.materials()?, SCOPE, G::RULES.shader).and_then(|pass| {
            let depth = || MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp());
            pass.texture("source_sampler", depth())
                .texture("stencil_texture", depth())
                .value(G::RULES.scale, UniformValue::Vec4(SCOPE_SCALE))
                .build()
        });
        let quad = match pass {
            Ok(pass) => Some(SceneSink::over(scene, |sink| Ok(ScreenQuad::on(sink, SCOPE, pass, corner_mesh)))?),
            Err(why) => {
                cx.note(format!("the glass of scopes stays dark: {why}"));
                None
            }
        };
        Ok(Self { is_delayed, quad, asking, game: PhantomData })
    }

    fn visible(&self, world: WorldRef<'_>, visible: &VisibleSet, transparents: bool) -> Option<ScopePicture> {
        let mut picture = None;
        for (slot, parts) in self.asking.iter().filter(|(slot, _)| visible.contains(*slot)) {
            let selected = visible.parts_of(*slot);
            let rest = &world.instance(*slot).parts;
            for part in parts.iter().filter(|part| {
                (transparents || part.kind == PartKind::Opaque)
                    && selected.map_or_else(|| match rest {
                        PartChoice::All => true,
                        PartChoice::Some(indices) => indices.contains(&part.index),
                        PartChoice::None => false,
                    }, |indices| indices.contains(&part.index))
            }) {
                if part.kind == PartKind::Opaque {
                    return Some(ScopePicture { opaque_reader: true });
                }
                picture = Some(ScopePicture { opaque_reader: false });
            }
        }
        picture
    }
}

/// The picture's target, if one of `stages` draws it.
pub(crate) fn scope_target<G: ScopeGame>(stages: &[StageDesc], caps: &GraphCaps) -> Option<TargetDesc> {
    let is_drawn = stages.iter().any(|stage| stage.id == StageId::ScopeScreen && matches!(stage.kind, StageKind::Draw(_)));
    let format = match G::RULES.format {
        wgpu::TextureFormat::Rg16Unorm if !caps.unorm16 => wgpu::TextureFormat::Rg16Float,
        format => format,
    };
    is_drawn.then(|| TargetDesc::sized(TargetId::ScopeScreen, format, G::RULES.size))
}

/// The instances that show the picture, by slot.
fn asking<'a>(
    rows: impl Iterator<Item = (u32, &'a Instance)>,
    meshes: &[MeshEntry],
    materials: &[MaterialEntry],
) -> Vec<(u32, Arc<[ScopePart]>)> {
    let of_mesh: Vec<Arc<[ScopePart]>> = meshes.iter().map(|mesh| {
        mesh.desc.parts.iter().enumerate().filter_map(|(index, part)| {
            let index = u16::try_from(index).ok()?;
            materials.get(part.material.0 as usize)?.wants_scope_camera.then_some(ScopePart { index, kind: part.kind })
        }).collect()
    }).collect();
    rows.filter_map(|(slot, row)| {
        let parts = of_mesh.get(row.mesh.0 as usize)?;
        (!parts.is_empty()).then(|| (slot, parts.clone()))
    }).collect()
}

fn push_scope_screen<G: ScopeGame>(quad: &ScreenQuad, view: &View, is_opaque: bool, out: &mut StageList<G>) {
    let Some(corners) = view_corners(view.size, G::RULES.size) else { return };
    let targets = TargetSet { color: vec![SCOPE_SCREEN], ..TargetSet::default() };
    if is_opaque {
        out.push(
            G::CLEAR,
            StageDesc {
                targets: targets.clone(),
                clear: Some(ClearValues { color: Some([0.0; 4]), depth: None, stencil: None }),
                ..StageDesc::clear(StageId::ScopeScreen)
            },
        );
    }
    let picture = quad.draw(StageId::ScopeScreen, view, targets, &[TargetRef::Depth], DrawOverrides::default());
    out.push(G::SCREEN, StageDesc { content: Content::Overwrite, corners: Some(corners), ..picture });
}

impl<G: ScopeGame> FrameFeature<G> for ScopeScreen<G> {
    fn view(&self, cx: &ViewContext<'_>, state: &mut G::ViewState, out: &mut G::View) {
        let game_picture = cx.input.color.is_none_or(|color| color == DebugColor::Game);
        let current = cx.visible.filter(|_| game_picture)
            .and_then(|visible| self.visible(cx.world, &visible.set, cx.input.layers.shown(Layer::Transparents)));
        *G::picture_mut(out) = if self.is_delayed {
            G::request(state).collect(cx.input.app_frame, current.is_some())
                .then(|| ScopePicture { opaque_reader: current.is_some_and(|picture| picture.opaque_reader) })
        } else {
            current
        };
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<G>) {
        if let Some((quad, picture)) = self.quad.as_ref().zip(G::view_of(cx.game).and_then(G::picture)) {
            push_scope_screen(quad, &cx.input.view, picture.opaque_reader, out);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<G>) {
        if let Some(quad) = self.quad.as_ref().filter(|_| !self.asking.is_empty()) {
            push_scope_screen(quad, &cx.input.view, true, out);
        }
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        if !edit.moved_only {
            self.asking = asking(cx.world.instances.iter(), &cx.world.assets.meshes, &cx.world.assets.materials);
        }
    }
}

/// The stages of a scope's picture, cleared first.
#[cfg(test)]
pub(crate) fn test_scope_stages<G: ScopeGame>() -> StageList<G> {
    let mut out = StageList::new();
    push_scope_screen(&ScreenQuad::placed(0, SCOPE), &View { size: [576, 320], ..View::default() }, true, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::screen_postprocess::assert_kit_pass;

    /// The window has the shape of the picture whatever the view's is.
    #[test]
    fn a_scope_shows_the_middle_of_the_view() {
        assert_eq!(scope_window([1800, 1000]), [450.0, 250.0, 900.0, 500.0]);
        // Too wide: 270 rows ask for 486 columns.
        assert_eq!(scope_window([1920, 540]), [717.0, 135.0, 486.0, 270.0]);
        // Too high: 500 columns ask for 278 rows.
        assert_eq!(scope_window([1000, 1000]), [250.0, 361.0, 500.0, 278.0]);
    }

    /// The first and the last pixel edge of the picture lie on the edges of the
    /// window, whose rows count from the bottom of the stored view.
    #[test]
    fn the_picture_spans_the_window() {
        for view in [[1800, 1000], [1920, 540], [1001, 1003]] {
            let picture = Halo3Game::RULES.size;
            let [x, y, width, height] = scope_window(view);
            let bottom = view[1] as f32 - y - height;
            let [left, low, wide, high] = view_corners(view, picture).expect("an ordinary view");
            let across = |edge: f32| (edge - left) / wide * view[0] as f32;
            let up = |edge: f32| (edge - low) / high * view[1] as f32;
            let found = [across(0.0), across(picture[0] as f32), up(0.0), up(picture[1] as f32)];
            for (found, wanted) in found.into_iter().zip([x, x + width, bottom, bottom + height]) {
                assert!((found - wanted).abs() < 0.01, "{view:?}: {found}, not {wanted}");
            }
        }
        assert_eq!(view_corners([4000, 20], Halo3Game::RULES.size), None, "no device takes that viewport");
    }

    #[test]
    fn a_delayed_request_moves_once_per_view_frame() {
        let mut view = ScopeRequest::default();
        let mut other_view = ScopeRequest::default();
        assert!(!view.collect(10, true));
        assert!(!view.collect(10, true), "rebuilding the same frame must not advance the request");
        assert!(view.collect(11, false), "the previous frame requested it");
        assert!(!other_view.collect(11, false), "another camera has no request");
        assert!(view.collect(11, false));
        assert!(!view.collect(12, false), "there was no request in the previous frame");
    }

    #[test]
    fn the_kits_have_the_picture_of_a_scope() {
        for (game, rules) in [(GameId::Halo3, Halo3Game::RULES), (GameId::Halo3Odst, Halo3Game::RULES), (GameId::HaloReach, ReachGame::RULES)] {
            assert_kit_pass(game, rules.shader, &[rules.scale], &["source_sampler", "stencil_texture"]);
        }
    }
}
