//! Textured quads that are made anew every frame: lens flares, sprites,
//! widgets, antennas and weather, of Halo CE and Halo 2 above all.
//!
//! A feature lists its quads, one [`QuadRecord`] each, in a [`QuadList`] of the
//! view. The list is one storage buffer; the vertex stage makes four corners of
//! a record, so nothing is repeated for a corner and nothing is cut by a fixed
//! number of slots. Quads whose corners are free (particle sprites, light
//! volumes, antennas) come as four `CornerRecord`s
//! ([`QuadProgram::reading_corners`]).
//!
//! [`QuadProgram`] holds the materials: one for each look and image that a
//! world can show, made at load. A draw is a range of the view's index list
//! ([`ViewIndices`](crate::render::render_stages::ViewIndices)) with six
//! indices a quad ([`quad_indices`]), on an instance of [`quad_mesh`].

use std::ops::Range;
use std::sync::{Arc, LazyLock, OnceLock};

use blam_shade::engine_constants::DRAW_WGSL;
use blam_shade::interface::{BlockLifetime, TextureKind};
use blam_shade::stage::ShaderStage;
use blam_sim::bitmaps::bitmap_group_halo1::{Anchor, CeSecondaryMap};
use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::effects::lens_flares::{FlareInput, FlareMath, FlarePass, FlareQuad, FlareSprite, LensFlareDefinition};
use blam_sim::render::render_blend_halo1::FramebufferBlend;
use blam_sim::render::render_view::{View, reversed_projection, view_frame_of};
use blam_sim::tag_files::tag_options_halo1::FadeMode;
use blam_tags::math::real_math::Aabb;
use blam_tags::render_method::AlphaBlendMode;

use crate::cache::texture_cache::TextureKey;
use crate::cache::texture_table::TextureTable;
use crate::effects::weather::WeatherDraw;
use crate::main::preview_load::{LayerOutput, SceneBase};
use crate::rasterizer::rasterizer_occlusion_queries::FlarePatch;
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, PassState, StencilKey};
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::rasterizer::rasterizer_wgsl::{TO_CLIP_WGSL, block};
use crate::render::render_frame_ids::TargetId;
use crate::render::render_mesh::{MeshDesc, MeshPart, PartKind};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_sort::SortKey;
use crate::render::render_stages::TargetRef;
use crate::render::views::render_view_frame::GameView;
use crate::render_methods::gen3_entries::StateRule;
use crate::render_methods::material_pass_rules::Gen3Rules;
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialId, MaterialPasses, MaterialTexture, PassRef, StorageData, VertexKind,
};
use crate::render_methods::shader_pass::ShaderPass;

// ---------------------------------------------------------------------------
// Records

/// One quad, one record: 96 bytes, expanded in the vertex stage.
///
/// A flare ([`QuadLook::Flare`]) has no registration and no axis; the count of
/// what hides it stands in their place ([`QuadRecord::counted`]).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct QuadRecord {
    /// In the world.
    pub center: [f32; 3],
    /// Radians, clockwise as the camera sees it.
    pub rotation: f32,
    /// Half width and half height, world units.
    pub half: [f32; 2],
    /// The point of the quad that lies on `center`, in halves from its middle:
    /// x to the right, y up.
    pub registration: [f32; 2],
    /// Map coordinates of the left, top, right and bottom edge.
    pub uv: [f32; 4],
    pub color: [f32; 4],
    /// Flares: how much of the map, raised to the power in the last value, is
    /// added to each channel; a power of 0 adds nothing. Others: the color of
    /// the upper edge with [`Self::TWO_ENDS`].
    pub tint: [f32; 4],
    /// The direction of [`Self::PARALLEL`], [`Self::PERPENDICULAR`] and
    /// [`Self::STREAK`].
    pub axis: [f32; 3],
    /// One of the shapes, and flags.
    pub kind: u32,
}

impl QuadRecord {
    /// Faces the camera; sized, then turned.
    pub const FACING: u32 = 0;
    /// Faces the camera; a unit square turned, then stretched to its size: how
    /// Halo CE's lens flares are laid out (MCC `0x8620E0`, `0x862470`).
    pub const TURNED_THEN_SIZED: u32 = 1;
    /// Its width runs along `axis`, its height square to that and to the way
    /// from the eye (`parallel to direction`).
    pub const PARALLEL: u32 = 2;
    /// Lies across `axis` (`perpendicular to direction`).
    pub const PERPENDICULAR: u32 = 3;
    /// Its height runs along `axis`, its width square to that and to the
    /// camera's forward (Halo 2's rain, M `0x6AACA0`).
    pub const STREAK: u32 = 4;

    /// The upper edge has the color `tint`.
    pub const TWO_ENDS: u32 = 1 << 8;
    /// A flare that is half its size when it is hidden.
    pub const GROWS: u32 = 1 << 9;
    /// A flare whose brightness follows the outer count alone (Halo 2's `not
    /// affected by inner occlusion`).
    pub const OUTER_ONLY: u32 = 1 << 10;
    const HALO2_FLARE: u32 = 1 << 11;
    const LATER_FLARE: u32 = 1 << 12;
    const SIDEWAYS: u32 = 1 << 13;
    const SIDEWAYS_GREEN: u32 = 1 << 14;
    const GROWS_AGAIN: u32 = 1 << 15;
    const HALO1_FLARE: u32 = 1 << 16;

    /// The shape's bits of `kind`.
    const SHAPES: u32 = 0xF;

    /// Converts an evaluated reflection to the shared quad layout. Animation,
    /// including the corona turn and the cone fade, belongs to the definition.
    pub(crate) fn flare(sprite: &FlareSprite, definition: &LensFlareDefinition, counts: FlareTexels) -> Self {
        let (shape, rotation, head_down) = match definition.rules.quad {
            FlareQuad::SizedThenTurned => (Self::FACING, sprite.rotation, false),
            FlareQuad::SizedThenTurnedHeadDown => (Self::FACING, sprite.rotation, true),
            FlareQuad::TurnedThenSized => (Self::TURNED_THEN_SIZED, -sprite.rotation, false),
            FlareQuad::TurnedBackThenSized => (Self::TURNED_THEN_SIZED, sprite.rotation, false),
        };
        let [red, green, blue] = sprite.color;
        let tint = match (sprite.highlight, sprite.tint) {
            (Some(factor), _) => [(1.0 - red) * factor, (1.0 - green) * factor, (1.0 - blue) * factor, 6.0],
            (None, Some([factor, power])) => [factor, factor, factor, power],
            (None, None) => [0.0; 4],
        };
        let mut kind = shape | match definition.rules.math {
            FlareMath::Halo1 => Self::HALO1_FLARE,
            FlareMath::Halo2 => Self::HALO2_FLARE,
            FlareMath::Later => Self::LATER_FLARE,
        };
        if let Some(reflection) = definition.reflections.get(usize::from(sprite.reflection)) {
            if reflection.flags.radius_by_occlusion {
                kind |= Self::GROWS;
                if definition.rules.radius_scalings > 1 {
                    kind |= Self::GROWS_AGAIN;
                }
            }
            if reflection.flags.not_affected_by_inner_occlusion {
                kind |= Self::OUTER_ONLY;
            }
            kind |= match reflection.pass {
                FlarePass::Upright => 0,
                FlarePass::Legacy => Self::SIDEWAYS,
                FlarePass::SidewaysGreen => Self::SIDEWAYS | Self::SIDEWAYS_GREEN,
            };
        }
        Self {
            center: sprite.center,
            rotation,
            half: sprite.extent,
            registration: [0.0; 2],
            uv: if head_down { [0.0, 1.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0, 1.0] },
            color: [red, green, blue, sprite.alpha],
            tint,
            axis: [0.0; 3],
            kind,
        }
        .counted(counts)
    }

    /// A flare's quad whose brightness, and with [`Self::GROWS`] its size,
    /// follows `counts`. Hidden wholly by either count it is not drawn.
    pub fn counted(mut self, counts: FlareTexels) -> Self {
        let texel = |at: Option<u32>| at.map_or(-1.0, |at| at as f32);
        self.axis = [texel(counts.texels[0]), texel(counts.texels[1]), 0.0];
        self.registration = counts.expected;
        self
    }
}

/// Where the counts of a flare stand in [`TargetId::FlareCounts`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlareTexels {
    /// Of the outer patch and of Halo 2's inner one, counted row by row.
    /// `None`: there is no such patch, or it is not tested.
    pub texels: [Option<u32>; 2],
    /// What the texel holds when nothing hides the patch: 1 when it holds a
    /// share already.
    pub expected: [f32; 2],
}

impl FlareTexels {
    /// Never hidden.
    pub const UNTESTED: Self = Self { texels: [None; 2], expected: [1.0; 2] };
}

/// Camera-facing depth patches, retaining all their corners even off screen.
pub(crate) fn flare_patches(definition: &LensFlareDefinition, input: &FlareInput, view: &View) -> [Option<FlarePatch>; 2] {
    let camera = view_frame_of(view);
    definition.patches(input, view).map(|square| {
        let square = square?;
        let corners = [(-1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (1.0, -1.0)].map(|(x, y)| {
            std::array::from_fn(|axis| square.center[axis] + square.radius * (x * camera.right[axis] + y * camera.up[axis]))
        });
        Some(FlarePatch::from_world(view, corners))
    })
}

/// Image of a quad: index into `QuadProgram`'s images, which are uploaded at
/// load for every look a world can run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QuadImage(pub u32);

/// How a quad blends, tests and samples. A look that a game's list does not
/// name is a compile error, not a default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuadLook {
    /// Halo CE sprites, contrails, weather (`CeSpriteLook`): the `effect`
    /// shader. `second`: the second map's anchor if it has one.
    /// `writes_depth`: each pixel is tested at a depth of its own, which only a
    /// `zsprite` map moves; nothing is ever written into the depth buffer.
    /// `fades` is worked out here for a [`QuadRecord`] that does not face the
    /// camera; a `CornerRecord` brings its fade.
    Halo1 { blend: FramebufferBlend, nonlinear_tint: bool, second: Option<Anchor>, fades: FadeMode, writes_depth: bool },
    /// Halo CE glows, light volumes and lightning; `additive` or alpha blend.
    Halo1Plain { additive: bool },
    /// Halo 2's sprites, contrails, liquids and light volumes, and widgets of
    /// the later games, under the widgets' depth state.
    Widget(AlphaBlendMode),
    /// `SRC_ALPHA, ONE` into color.
    Flare { depth_tested: bool },
    /// `SRC_ALPHA, ONE_MINUS_SRC_ALPHA` into color only.
    Antenna,
}

/// Quads of equal key that follow each other are one draw. Compared once per
/// quad with the last batch, never hashed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuadKey {
    pub look: QuadLook,
    pub image: QuadImage,
    pub second: Option<QuadImage>,
}

/// The same before it is loaded: what a feature gives for a definition
/// (`EffectMaterial::Quads`).
#[derive(Debug, Clone)]
pub struct QuadSource {
    pub look: QuadLook,
    pub image: MaterialTexture,
    pub second: Option<MaterialTexture>,
}

/// Quads of one look and one image; runs are cut by key, never by a fixed
/// number of slots.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadBatch {
    pub key: QuadKey,
    pub sort: SortKey,
    pub first: u32,
    pub count: u32,
}

/// The quads of one view. Whoever fills it hands it on as an `Arc`; from then
/// on it is read only.
#[derive(Default)]
pub struct QuadList {
    pub records: Vec<QuadRecord>,
    pub batches: Vec<QuadBatch>,
    /// The records as the stages bind them: one buffer for all draws of the
    /// view.
    data: OnceLock<StorageData>,
}

impl QuadList {
    /// Quads that follow each other with one key and one place in the order are
    /// one batch.
    pub fn push(&mut self, key: QuadKey, sort: SortKey, quad: QuadRecord) {
        self.data.take();
        let first = self.records.len() as u32;
        self.records.push(quad);
        match self.batches.last_mut() {
            Some(last) if last.key == key && last.sort == sort => last.count += 1,
            Some(_) | None => self.batches.push(QuadBatch { key, sort, first, count: 1 }),
        }
    }

    fn storage(&self) -> StorageData {
        if self.records.is_empty() {
            return NO_QUADS.clone();
        }
        self.data.get_or_init(|| StorageData::new(Arc::from(bytemuck::cast_slice::<QuadRecord, u8>(&self.records)))).clone()
    }
}

/// One record that draws nothing: a stage always has something to bind.
static NO_QUADS: LazyLock<StorageData> = LazyLock::new(|| StorageData::new(Arc::from([0u8; size_of::<QuadRecord>()].as_slice())));

/// Two triangles of the corners left bottom, right bottom, left top, right top.
const TRIANGLES: [u32; 6] = [0, 1, 2, 2, 1, 3];

/// The indices of `quads` of a list, six each, for the view's index list.
pub fn quad_indices(quads: Range<u32>) -> impl Iterator<Item = u32> {
    quads.flat_map(|quad| TRIANGLES.map(|corner| quad * 4 + corner))
}

/// What an instance shows that draws the quads of `material`: a mesh with
/// nothing of its own. A stage without an index list of the view draws nothing
/// of it.
pub fn quad_mesh(material: MaterialId) -> MeshDesc {
    let part = MeshPart { kind: PartKind::Transparent, ..MeshPart::new(0, 0, material) };
    MeshDesc::new(placeholder_layout(), vec![0u8; 16], TRIANGLES.to_vec(), vec![part], Aabb::default())
}

// ---------------------------------------------------------------------------
// The program

/// What a draw reads: the storage of the quads, and a weight on their alpha.
pub struct QuadsNow {
    pub quads: StorageData,
    pub weight: f32,
}

/// Finds the quads of a key in a view.
pub type QuadsOf = dyn Fn(&DrawContext<'_>, &QuadKey) -> Option<QuadsNow> + Send + Sync;

#[derive(Clone)]
enum QuadReads {
    /// The lists of the view: its flares for [`QuadLook::Flare`], else the
    /// weather that shows the key.
    View,
    Corners(Arc<QuadsOf>),
}

/// Program and states by look; reads `QuadRecord`s, or four `CornerRecord`s a
/// quad where the corners are free. Two entries: color only, and color with a
/// depth of the pixel's own (`QuadLook::Halo1`'s `writes_depth`).
pub struct QuadProgram {
    reads: QuadReads,
    images: Vec<QuadPicture>,
    materials: Vec<(QuadKey, MaterialId)>,
}

/// An image and how it is sampled; a second map also with how it moves.
struct QuadPicture {
    texture: TextureKey,
    sampler: SamplerState,
    moves: Option<Arc<CeSecondaryMap>>,
}

impl Default for QuadProgram {
    fn default() -> Self {
        Self::new()
    }
}

impl QuadProgram {
    /// Reads the [`QuadList`]s of the view: its flares, and for other looks the
    /// first list of its weather that has quads of the key.
    pub fn new() -> Self {
        Self { reads: QuadReads::View, images: Vec::new(), materials: Vec::new() }
    }

    /// Reads four `CornerRecord`s a quad, in the order left bottom, right
    /// bottom, left top, right top, from the storage that `corners` finds.
    pub fn reading_corners(corners: Arc<QuadsOf>) -> Self {
        Self { reads: QuadReads::Corners(corners), images: Vec::new(), materials: Vec::new() }
    }

    /// At load, for every look and image that can come; the same source again
    /// gives the same key.
    pub fn key(&mut self, sink: &mut SceneSink, source: &QuadSource) -> QuadKey {
        self.keyed(sink, source, None)
    }

    /// [`Self::key`] of a Halo CE sprite whose second map moves with the clock,
    /// as `map` says.
    pub fn key_with_second_map(&mut self, sink: &mut SceneSink, source: &QuadSource, map: &Arc<CeSecondaryMap>) -> QuadKey {
        self.keyed(sink, source, Some(map))
    }

    fn keyed(&mut self, sink: &mut SceneSink, source: &QuadSource, map: Option<&Arc<CeSecondaryMap>>) -> QuadKey {
        let image = self.image(&source.image, None);
        let second = source.second.as_ref().map(|second| self.image(second, map));
        let key = QuadKey { look: source.look, image, second };
        if self.material(key).is_none() {
            let passes = Arc::new(QuadMaterial::new(key, source, map.cloned(), self.reads.clone()));
            let material = sink.material(MaterialEntry { passes, origin: None, wants_scope_camera: false });
            self.materials.push((key, material));
        }
        key
    }

    pub fn material(&self, key: QuadKey) -> Option<MaterialId> {
        self.materials.iter().find(|(known, _)| *known == key).map(|(_, material)| *material)
    }

    fn image(&mut self, texture: &MaterialTexture, moves: Option<&Arc<CeSecondaryMap>>) -> QuadImage {
        let same = |known: &QuadPicture| known.texture == texture.key && known.sampler == texture.sampler && known.moves.as_ref() == moves;
        let at = self.images.iter().position(same).unwrap_or_else(|| {
            self.images.push(QuadPicture { texture: texture.key.clone(), sampler: texture.sampler, moves: moves.cloned() });
            self.images.len() - 1
        });
        QuadImage(at as u32)
    }
}

impl LayerOutput for QuadProgram {
    fn rebase(&mut self, at: SceneBase) {
        for (_, material) in &mut self.materials {
            material.0 += at.material;
        }
    }
}

/// The view's own list with the quads of `key`.
fn view_quads(game: &GameView, key: &QuadKey) -> Option<QuadsNow> {
    let whole = |list: &QuadList| QuadsNow { quads: list.storage(), weight: 1.0 };
    let of_weather = |feeds: &[WeatherDraw]| {
        feeds.iter().find_map(|draw| match draw {
            WeatherDraw::Quads { feed, weight } if feed.batches.iter().any(|batch| batch.key == *key) => {
                Some(QuadsNow { quads: feed.storage(), weight: *weight })
            }
            WeatherDraw::Quads { .. } | WeatherDraw::System { .. } | WeatherDraw::Rain { .. } => None,
        })
    };
    let flares = matches!(key.look, QuadLook::Flare { .. });
    match game {
        GameView::Halo1(view) if flares => Some(whole(&view.flares.flares.quads)),
        GameView::Halo2(view) if flares => Some(whole(&view.flares.flares.quads)),
        GameView::Halo3(view) if flares => Some(whole(&view.flares.quads)),
        GameView::Reach(view) if flares => Some(whole(&view.flares.quads)),
        GameView::Halo4(view) if flares => Some(whole(&view.flares.quads)),
        GameView::Halo1(view) => of_weather(&view.weather.feeds),
        GameView::Halo2(view) => of_weather(&view.weather.feeds),
        // Their weather is particle systems and Reach's rain.
        GameView::Halo3(_) | GameView::Reach(_) | GameView::Halo4(_) => None,
    }
}

/// The entry the pass is listed under; it draws for whatever entry a stage
/// asks.
const QUADS: EntryName = EntryName("quads");

struct QuadMaterial {
    key: QuadKey,
    reads: QuadReads,
    pass: Arc<ShaderPass>,
    second_map: Option<Arc<CeSecondaryMap>>,
}

impl QuadMaterial {
    fn new(key: QuadKey, source: &QuadSource, second_map: Option<Arc<CeSecondaryMap>>, reads: QuadReads) -> Self {
        let stages = &*STAGES;
        let (fragment, second) = match key.look {
            QuadLook::Halo1 { second, writes_depth, .. } => {
                let white = || TextureTable::constant(TextureKind::D2, [255; 4], SamplerState::LINEAR_CLAMP);
                let own_depth = writes_depth || second == Some(Anchor::Zsprite);
                let map = source.second.clone().unwrap_or_else(white);
                (if own_depth { &stages.effect_depth } else { &stages.effect }, Some(map))
            }
            QuadLook::Halo1Plain { .. } | QuadLook::Widget(_) | QuadLook::Antenna => (&stages.plain, None),
            QuadLook::Flare { .. } => {
                let counts = MaterialTexture::frame(TargetRef::Frame(TargetId::FlareCounts), SamplerState::point_clamp());
                (&stages.flare, Some(counts))
            }
        };
        let vertex = match (&reads, key.look) {
            (QuadReads::Corners(_), _) => &stages.corners,
            (QuadReads::View, QuadLook::Flare { .. }) => &stages.flares,
            (QuadReads::View, QuadLook::Halo1 { .. } | QuadLook::Halo1Plain { .. } | QuadLook::Widget(_) | QuadLook::Antenna) => &stages.quads,
        };
        let kinds: &'static [TextureKind] = if second.is_some() { &[TextureKind::D2, TextureKind::D2] } else { &[TextureKind::D2] };
        let buffer = match &reads {
            QuadReads::View => "quads",
            QuadReads::Corners(_) => "corners",
        };
        let mut pass = ShaderPass::wgsl(Arc::clone(vertex), Some(Arc::clone(fragment)), kinds)
            .layout(placeholder_layout().id())
            .state(quad_state(key.look))
            .texture("map", source.image.clone())
            .storage(buffer, NO_QUADS.clone());
        if let Some(image) = second {
            pass = pass.texture("second", image);
        }
        let pass = pass.build().expect("the shared quad shader's own bindings");
        Self { key, reads, pass, second_map }
    }

    /// The `Look` block of the stages: 64 bytes.
    fn look(&self, weight: f32, time: f64) -> [f32; 16] {
        let (blend, nonlinear, second, fades) = match self.key.look {
            QuadLook::Halo1 { blend, nonlinear_tint, second, fades, .. } => (blend.shader_number(), nonlinear_tint, second, fades),
            QuadLook::Halo1Plain { .. } | QuadLook::Widget(_) | QuadLook::Flare { .. } | QuadLook::Antenna => (0, false, None, FadeMode::None),
        };
        let fades = match fades {
            FadeMode::None => 0.0,
            FadeMode::WhenPerpendicular => 1.0,
            FadeMode::WhenParallel => 2.0,
        };
        // Without a map of its own that moves, the second lies as the first.
        let (rows, scale) = match &self.second_map {
            Some(map) => {
                let drawn = map.draw(time, 1.0);
                (drawn.rows, drawn.radius)
            }
            None => ([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], 1.0),
        };
        let mode = second.map_or(0, Anchor::shader_mode);
        let mut values = [0.0; 16];
        values[..4].copy_from_slice(&[blend as f32, f32::from(u8::from(nonlinear)), mode as f32, fades]);
        values[4..8].copy_from_slice(&rows[0]);
        values[8..12].copy_from_slice(&rows[1]);
        values[12..14].copy_from_slice(&[weight, scale]);
        if matches!(self.key.look, QuadLook::Flare { .. }) {
            let (near, far) = CameraRules::HALO1.flare_planes;
            let projection = reversed_projection(1.0, 1.0, near, far);
            values[14..].copy_from_slice(&[-projection[2][2], projection[3][2]]);
        }
        if second == Some(Anchor::Zsprite) {
            values[14] = ZSPRITE_NEAR;
        }
        values
    }
}

impl MaterialPasses for QuadMaterial {
    fn revision(&self) -> u64 {
        self.pass.revision()
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        self.pass.pass(entry, vertex)
    }

    fn facts(&self, entry: EntryName) -> EntryFacts {
        EntryFacts { animates: true, instanced: false, ..self.pass.facts(entry) }
    }

    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        self.pass.bind(entry, draw, out);
        let now = match &self.reads {
            QuadReads::View => view_quads(&draw.frame.game, &self.key),
            QuadReads::Corners(find) => find(draw, &self.key),
        };
        let QuadsNow { quads, weight } = now.unwrap_or_else(|| QuadsNow { quads: NO_QUADS.clone(), weight: 0.0 });
        out.storage(0, &quads);
        let look = block(&self.look(weight, f64::from(draw.frame.time)));
        out.block(BlockLifetime::Material, look.len() as u32, &mut |bytes: &mut [u8]| bytes.copy_from_slice(&look));
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        self.pass.images(visit);
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        if let Some(pass) = self.pass.pass(QUADS, VertexKind::World) {
            visit(QUADS, VertexKind::World, &pass);
        }
    }
}

// ---------------------------------------------------------------------------
// States

/// Depth is tested at or nearer and never written, and no side is culled.
fn quad_state(look: QuadLook) -> PassState {
    use wgpu::BlendFactor as Factor;
    let color_only = [wgpu::ColorWrites::COLOR.bits() as u8; 4];
    let into_color = |blend: wgpu::BlendComponent| PassState { write_mask: color_only, ..PassState::blended(both(blend)) };
    match look {
        QuadLook::Halo1 { blend, .. } => into_color(framebuffer_blend(blend)),
        QuadLook::Halo1Plain { additive } => into_color(added(Factor::SrcAlpha, if additive { Factor::One } else { Factor::OneMinusSrcAlpha })),
        // Every later game blends these modes alike, Halo 2's among them.
        QuadLook::Widget(mode) => {
            let surface = (Gen3Rules::HALO3.states)(StateRule::Blend, mode);
            PassState { depth_write: false, stencil: StencilKey::NONE, cull: CullKey::NONE, ..surface }
        }
        QuadLook::Flare { depth_tested } => {
            let test = if depth_tested { wgpu::CompareFunction::GreaterEqual } else { wgpu::CompareFunction::Always };
            PassState { depth_compare: CompareKey::new(test), ..into_color(added(Factor::SrcAlpha, Factor::One)) }
        }
        QuadLook::Antenna => into_color(added(Factor::SrcAlpha, Factor::OneMinusSrcAlpha)),
    }
}

fn both(component: wgpu::BlendComponent) -> BlendKey {
    BlendKey::new(Some(wgpu::BlendState { color: component, alpha: component }))
}

fn added(source: wgpu::BlendFactor, target: wgpu::BlendFactor) -> wgpu::BlendComponent {
    wgpu::BlendComponent { src_factor: source, dst_factor: target, operation: wgpu::BlendOperation::Add }
}

/// Halo CE's `srcblend_table`, `destblend_table` and `blendop_table`.
fn framebuffer_blend(blend: FramebufferBlend) -> wgpu::BlendComponent {
    use wgpu::BlendFactor as Factor;
    let ones = |operation| wgpu::BlendComponent { operation, ..added(Factor::One, Factor::One) };
    match blend {
        FramebufferBlend::AlphaBlend => added(Factor::SrcAlpha, Factor::OneMinusSrcAlpha),
        FramebufferBlend::Multiply => added(Factor::Dst, Factor::Zero),
        FramebufferBlend::DoubleMultiply => added(Factor::Dst, Factor::Src),
        FramebufferBlend::Add => ones(wgpu::BlendOperation::Add),
        FramebufferBlend::Subtract => ones(wgpu::BlendOperation::ReverseSubtract),
        FramebufferBlend::ComponentMin => ones(wgpu::BlendOperation::Min),
        FramebufferBlend::ComponentMax => ones(wgpu::BlendOperation::Max),
        FramebufferBlend::AlphaMultiplyAdd => added(Factor::One, Factor::OneMinusSrcAlpha),
    }
}

// ---------------------------------------------------------------------------
// Stages

struct QuadStages {
    quads: Arc<ShaderStage>,
    flares: Arc<ShaderStage>,
    corners: Arc<ShaderStage>,
    plain: Arc<ShaderStage>,
    flare: Arc<ShaderStage>,
    effect: Arc<ShaderStage>,
    effect_depth: Arc<ShaderStage>,
}

static STAGES: LazyLock<QuadStages> = LazyLock::new(|| {
    let records: Arc<str> = records_wgsl().into();
    let corners: Arc<str> = corners_wgsl().into();
    let fragments: Arc<str> = fragments_wgsl().into();
    QuadStages {
        quads: ShaderStage::wgsl("quads", Arc::clone(&records), "vs_quad"),
        flares: ShaderStage::wgsl("flare quads", records, "vs_flare"),
        corners: ShaderStage::wgsl("quad corners", corners, "vs_corner"),
        plain: ShaderStage::wgsl("plain quads", Arc::clone(&fragments), "fs_plain"),
        flare: ShaderStage::wgsl("flare quads", Arc::clone(&fragments), "fs_flare"),
        effect: ShaderStage::wgsl("halo 1 sprites", Arc::clone(&fragments), "fs_effect"),
        effect_depth: ShaderStage::wgsl("halo 1 sprites, own depth", fragments, "fs_effect_depth"),
    }
});

/// Where a zsprite's radius stops: CE Sapien's transparent geometry draw
/// (0x754C93 to 0x754D64) sets `C_ZSPRITE_PARAMS` to {q, -q·far, radius ×
/// `zsprite radius scale` (0 is 1), near + 0.01}, and `effect_zsprite.vsh`
/// shortens a radius that reaches past that plane to the corner's distance
/// from it.
const ZSPRITE_NEAR: f32 = CameraRules::HALO1.near + 0.01;

/// `Look` is [`QuadMaterial::look`]: offsets 0, 16, 32, 48, 64 bytes.
const LOOK_WGSL: &str = r"
struct Look {
    // Halo CE's framebuffer blend, 1 for a nonlinear tint, the second map's
    // mode (0 none, 1 over the quad, 2 over the screen, 3 zsprite), the fade
    // (0 none, 1 when perpendicular, 2 when parallel).
    effect: vec4<f32>,
    // The second map's coordinates.
    row_u: vec4<f32>,
    row_v: vec4<f32>,
    // The weight on alpha, the scale of a zsprite's radius, and CE's two
    // flare depth coefficients; a zsprite's near plane in z.
    shown: vec4<f32>,
};
@group(3) @binding(1) var<uniform> look: Look;

struct QuadOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    // The corner in the zsprite map, or the flare's fragment mode in x.
    @location(2) unit: vec2<f32>,
    // Before the last step's turn of y.
    @location(3) clip: vec4<f32>,
    @location(4) @interpolate(flat) tint: vec4<f32>,
    // How far a zsprite's green moves a pixel toward the eye: the corner's own
    // radius, interpolated as `effect_zsprite.vsh`'s T2 and T3 are.
    @location(5) toward: f32,
};

// `effect_zsprite.vsh`: a radius that reaches the near plane (`look.shown.z`)
// from a corner `distance` away is that distance instead.
fn zsprite_radius(radius: f32, distance: f32) -> f32 {
    let room = distance - look.shown.z;
    return select(radius, room, radius >= room);
}
";

const VERTEX_WGSL: &str = r"
fn hidden_corner() -> QuadOut {
    var out: QuadOut;
    out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    return out;
}

// Corner 0 left bottom, 1 right bottom, 2 left top, 3 right top.
fn zsprite_unit(index: u32) -> vec2<f32> {
    return vec2<f32>(f32((index >> 1u) & 1u), f32(index & 1u));
}

fn unit_or_same(v: vec3<f32>) -> vec3<f32> {
    let size = length(v);
    if (size < 0.0001) {
        return v;
    }
    return v / size;
}
";

/// `QuadRecord` by the offsets of the Rust one: 0, 12, 16, 24, 32, 48, 64, 80,
/// 92, 96 bytes.
const RECORDS_WGSL: &str = r"
struct QuadRecord {
    center: vec3<f32>,
    rotation: f32,
    reach: vec2<f32>,
    registration: vec2<f32>,
    uv: vec4<f32>,
    color: vec4<f32>,
    tint: vec4<f32>,
    axis: vec3<f32>,
    kind: u32,
};
@group(2) @binding(0) var<storage, read> quads: array<QuadRecord>;
// This binding is the count texture when drawing flares.
@group(1) @binding(2) var second: texture_2d<f32>;

struct Axes {
    right: vec3<f32>,
    up: vec3<f32>,
    ahead: vec3<f32>,
    // Clip units a world unit along right and up.
    scale: vec2<f32>,
};

fn camera_axes() -> Axes {
    let m = view.view_projection;
    let x = vec3<f32>(m[0].x, m[1].x, m[2].x);
    let y = vec3<f32>(m[0].y, m[1].y, m[2].y);
    let scale = vec2<f32>(length(x), length(y));
    return Axes(x / scale.x, y / scale.y, normalize(vec3<f32>(m[0].w, m[1].w, m[2].w)), scale);
}

// -1 or 1, y up.
fn corner_of(index: u32) -> vec2<f32> {
    return vec2<f32>(f32(index & 1u), f32((index >> 1u) & 1u)) * 2.0 - vec2<f32>(1.0);
}

fn corner_uv(uv: vec4<f32>, corner: vec2<f32>) -> vec2<f32> {
    return mix(uv.xw, uv.zy, corner * 0.5 + vec2<f32>(0.5));
}

fn clockwise(p: vec2<f32>, angle: f32) -> vec2<f32> {
    let s = sin(angle);
    let c = cos(angle);
    return vec2<f32>(p.x * c + p.y * s, p.y * c - p.x * s);
}

// From the center to the point `p` of the unit square, along right and up.
fn offset_of(q: QuadRecord, p: vec2<f32>) -> vec2<f32> {
    if ((q.kind & SHAPES) == TURNED_THEN_SIZED) {
        return clockwise(p, q.rotation) * q.reach;
    }
    return clockwise(p * q.reach, q.rotation);
}

@vertex
fn vs_quad(@builtin(vertex_index) index: u32) -> QuadOut {
    let at = index / 4u;
    if (at >= arrayLength(&quads)) {
        return hidden_corner();
    }
    let q = quads[at];
    let corner = corner_of(index);
    let axes = camera_axes();
    let to_quad = unit_or_same(q.center - view.eye.xyz);
    let shape = q.kind & SHAPES;
    var across = axes.right;
    var up = axes.up;
    if (shape == PARALLEL) {
        across = unit_or_same(q.axis);
        up = unit_or_same(cross(to_quad, across));
    } else if (shape == PERPENDICULAR) {
        let along = unit_or_same(q.axis);
        var aside = vec3<f32>(0.0, 0.0, 1.0);
        if (along.z * along.z > 0.99) {
            aside = vec3<f32>(0.0, 1.0, 0.0);
        }
        across = unit_or_same(cross(along, aside));
        up = cross(across, along);
    } else if (shape == STREAK) {
        up = unit_or_same(q.axis);
        across = unit_or_same(cross(up, axes.ahead));
    }
    var seen = look.shown.x;
    if (look.effect.w > 0.5 && (shape == PARALLEL || shape == PERPENDICULAR)) {
        let facing = abs(dot(to_quad, unit_or_same(cross(across, up))));
        seen *= select(facing, 1.0 - facing, look.effect.w > 1.5);
    }
    let offset = offset_of(q, corner - q.registration);
    var color = q.color;
    if ((q.kind & TWO_ENDS) != 0u && corner.y > 0.0) {
        color = q.tint;
    }
    var out: QuadOut;
    out.clip = view.view_projection * vec4<f32>(q.center + across * offset.x + up * offset.y, 1.0);
    out.position = to_clip(out.clip);
    out.uv = corner_uv(q.uv, corner);
    out.color = vec4<f32>(color.rgb, color.a * seen);
    out.unit = zsprite_unit(index);
    out.toward = zsprite_radius(q.reach.x * look.shown.y, out.clip.w);
    return out;
}

// The share of a patch that the depth does not hide.
fn counted(texel: f32, expected: f32) -> f32 {
    if (texel < 0.0) {
        return 1.0;
    }
    let size = textureDimensions(second);
    let at = u32(texel);
    let passed = textureLoad(second, vec2<u32>(at % size.x, at / size.x), 0).x;
    return clamp(passed / max(expected, 0.0001), 0.0, 1.0);
}

// All corners take the depth of the center.
@vertex
fn vs_flare(@builtin(vertex_index) index: u32) -> QuadOut {
    let at = index / 4u;
    if (at >= arrayLength(&quads)) {
        return hidden_corner();
    }
    let q = quads[at];
    let outer = counted(q.axis.x, q.registration.x);
    let share = outer * counted(q.axis.y, q.registration.y);
    var middle = view.view_projection * vec4<f32>(q.center, 1.0);
    let later = (q.kind & LATER_FLARE) != 0u;
    // CE uses its own flare planes (0x62CB57), although the counter measures
    // visibility against the picture's projection. Later games draw their
    // reflections in screen space.
    if ((q.kind & HALO1_FLARE) != 0u) {
        middle.z = look.shown.z * middle.w + look.shown.w;
    } else if (later) {
        middle.z = 0.0;
    }
    let lit = select(share, outer, (q.kind & OUTER_ONLY) != 0u);
    if (lit <= 0.0 || middle.w <= 0.0 || any(q.reach == vec2<f32>(0.0))) {
        return hidden_corner();
    }
    let corner = corner_of(index);
    let axes = camera_axes();
    var offset = offset_of(q, corner) * axes.scale;
    if ((q.kind & GROWS) != 0u) {
        offset *= share * 0.5 + 0.5;
    }
    if ((q.kind & GROWS_AGAIN) != 0u) {
        offset *= share;
    }
    var out: QuadOut;
    out.clip = middle + vec4<f32>(offset, 0.0, 0.0);
    out.position = to_clip(out.clip);
    let sideways = (q.kind & SIDEWAYS) != 0u;
    out.uv = select(corner_uv(q.uv, corner), (corner.yx + vec2<f32>(1.0)) * 0.5, sideways);
    let brightness = q.color.a * lit;
    out.color = vec4<f32>(q.color.rgb, select(clamp(brightness, 0.0, 1.0), brightness, later));
    out.tint = q.tint;
    var mode = select(0.0, 1.0, (q.kind & HALO2_FLARE) != 0u);
    if (later) {
        mode = select(2.0, select(3.0, 4.0, (q.kind & SIDEWAYS_GREEN) != 0u), sideways);
    }
    out.unit = vec2<f32>(mode, 0.0);
    return out;
}
";

/// `CornerRecord` as floats: position 0, uv 3, color 5, black point 9, fade 10.
const CORNERS_WGSL: &str = r"
@group(2) @binding(0) var<storage, read> corners: array<f32>;

const CORNER_FLOATS: u32 = 12u;

@vertex
fn vs_corner(@builtin(vertex_index) index: u32) -> QuadOut {
    let at = index * CORNER_FLOATS;
    if (at + CORNER_FLOATS > arrayLength(&corners)) {
        return hidden_corner();
    }
    let place = vec3<f32>(corners[at], corners[at + 1u], corners[at + 2u]);
    var out: QuadOut;
    out.clip = view.view_projection * vec4<f32>(place, 1.0);
    out.position = to_clip(out.clip);
    out.uv = vec2<f32>(corners[at + 3u], corners[at + 4u]);
    out.color = vec4<f32>(corners[at + 5u], corners[at + 6u], corners[at + 7u], corners[at + 8u] * corners[at + 10u] * look.shown.x);
    out.unit = zsprite_unit(index);
    out.toward = zsprite_radius(corners[at + 9u] * look.shown.y, out.clip.w);
    return out;
}
";

const FRAGMENTS_WGSL: &str = r"
@group(1) @binding(0) var map: texture_2d<f32>;
@group(1) @binding(1) var map_sampler: sampler;
@group(1) @binding(2) var second: texture_2d<f32>;
@group(1) @binding(3) var second_sampler: sampler;

@fragment
fn fs_plain(i: QuadOut) -> @location(0) vec4<f32> {
    return i.color * textureSample(map, map_sampler, i.uv);
}

// Halo CE fx/widget_sprite.psh main_T0_P0, and Halo 2's flare.
@fragment
fn fs_flare(i: QuadOut) -> @location(0) vec4<f32> {
    let t = textureSample(map, map_sampler, i.uv);
    var rgb = i.color.rgb * t.rgb;
    let mode = i.unit.x;
    if (mode > 1.5) {
        // DefaultPS is additive after applying brightness. Use alpha one
        // to get the same blend with the classic flares' shared state.
        let power = i.tint.w;
        var hot = vec3<f32>(pow(t.g, power));
        if (mode > 3.5) {
            hot = vec3<f32>(pow(max(t.g, 1e-5), power));
        } else if (mode > 2.5) {
            hot = pow(t.rgb, vec3<f32>(power)) * t.rgb;
        }
        // The view's exposure is already folded into both colors.
        return vec4<f32>((rgb + hot * i.tint.rgb) * i.color.a, 1.0);
    }
    if (i.tint.w > 0.0) {
        rgb += i.tint.rgb * pow(t.rgb, vec3<f32>(i.tint.w));
    }
    // Halo 2's translated lens_flare.flare takes alpha from the reflection
    // alone; Halo CE's widget_sprite multiplies it by the bitmap's alpha.
    return vec4<f32>(rgb, i.color.a * select(t.a, 1.0, mode > 0.5));
}

struct Sprite {
    color: vec4<f32>,
    // The second map.
    over: vec4<f32>,
};

// Halo CE's effect shader. sub_85F3B0 draws min with the multiply shader, and
// subtract and max with the add one.
fn effect_sprite(i: QuadOut) -> Sprite {
    let mode = i32(look.effect.z + 0.5);
    let t0 = textureSample(map, map_sampler, i.uv);
    var at = vec4<f32>(i.uv, 0.0, 1.0);
    if (mode == 2) {
        at = vec4<f32>(i.clip.xy / i.clip.w, 1.0, 1.0);
    }
    var over_uv = vec2<f32>(dot(at, look.row_u), dot(at, look.row_v));
    if (mode == 3) {
        over_uv = i.unit;
    }
    let t1 = textureSample(second, second_sampler, over_uv);
    let c = i.color;
    let square = t0.rgb * t0.rgb;
    var r0 = vec4<f32>(t0.rgb * c.rgb, t0.a);
    if (look.effect.y > 0.5) {
        r0 = vec4<f32>(mix(square * square, t0.rgb, c.rgb), t0.a);
    }
    if (mode == 1 || mode == 2) {
        r0 = r0 * t1;
    }
    let blend = i32(look.effect.x + 0.5);
    if (blend == 0) {
        r0.a = r0.a * c.a;
    } else if (blend == 1 || blend == 5) {
        r0 = vec4<f32>(mix(vec3<f32>(1.0), r0.rgb, c.a), r0.a);
    } else if (blend == 2) {
        r0 = vec4<f32>(mix(vec3<f32>(0.5), r0.rgb, c.a), r0.a);
    } else if (blend == 3 || blend == 4 || blend == 6) {
        r0 = vec4<f32>(r0.rgb * c.a, r0.a);
    } else if (blend == 7) {
        r0 = r0 * c.a;
    }
    return Sprite(r0, t1);
}

@fragment
fn fs_effect(i: QuadOut) -> @location(0) vec4<f32> {
    let sprite = effect_sprite(i);
    return sprite.color;
}

struct EffectOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

// A zsprite's green says how far toward the eye the pixel stands: the depth of
// the point its radius times green nearer (`eff_common.h`, `oDepth = z / w`).
@fragment
fn fs_effect_depth(i: QuadOut) -> EffectOut {
    let sprite = effect_sprite(i);
    var out: EffectOut;
    out.color = sprite.color;
    out.depth = i.position.z;
    if (look.effect.z > 2.5) {
        let m = view.view_projection;
        let ahead = normalize(vec3<f32>(m[0].w, m[1].w, m[2].w));
        // What a world unit away from the eye adds to clip z and w.
        let rate = m * vec4<f32>(ahead, 0.0);
        let toward = i.toward * sprite.over.g;
        out.depth = clamp((i.clip.z - toward * rate.z) / (i.clip.w - toward * rate.w), 0.0, 1.0);
    }
    return out;
}
";

/// The numbers of `kind`, for the text of the stages.
fn kinds_wgsl() -> String {
    [
        ("SHAPES", QuadRecord::SHAPES),
        ("TURNED_THEN_SIZED", QuadRecord::TURNED_THEN_SIZED),
        ("PARALLEL", QuadRecord::PARALLEL),
        ("PERPENDICULAR", QuadRecord::PERPENDICULAR),
        ("STREAK", QuadRecord::STREAK),
        ("TWO_ENDS", QuadRecord::TWO_ENDS),
        ("GROWS", QuadRecord::GROWS),
        ("OUTER_ONLY", QuadRecord::OUTER_ONLY),
        ("HALO2_FLARE", QuadRecord::HALO2_FLARE),
        ("LATER_FLARE", QuadRecord::LATER_FLARE),
        ("SIDEWAYS", QuadRecord::SIDEWAYS),
        ("SIDEWAYS_GREEN", QuadRecord::SIDEWAYS_GREEN),
        ("GROWS_AGAIN", QuadRecord::GROWS_AGAIN),
        ("HALO1_FLARE", QuadRecord::HALO1_FLARE),
    ]
    .map(|(name, value)| format!("const {name}: u32 = {value}u;\n"))
    .concat()
}

fn records_wgsl() -> String {
    format!("{DRAW_WGSL}{TO_CLIP_WGSL}{LOOK_WGSL}{VERTEX_WGSL}{}{RECORDS_WGSL}", kinds_wgsl())
}

fn corners_wgsl() -> String {
    format!("{DRAW_WGSL}{TO_CLIP_WGSL}{LOOK_WGSL}{VERTEX_WGSL}{CORNERS_WGSL}")
}

fn fragments_wgsl() -> String {
    format!("{DRAW_WGSL}{LOOK_WGSL}{FRAGMENTS_WGSL}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::effects::lens_flares::{FlareReflection, FlareRules};
    use crate::render_methods::render_method_submit::SortLayer;
    use std::mem::offset_of;

    /// Light volumes and the later games' antennas blend as `gen3_set_blend`
    /// under the widgets' depth state: additive keeps the target's alpha,
    /// alpha blend writes it, tested at or nearer, never written, no face
    /// culled. A dx9 antenna (Halo CE, Halo 2 without a spring) lays source
    /// alpha over its inverse into color only, under the same depth state.
    #[test]
    fn volume_and_antenna_quads_take_the_widget_states() {
        let additive = quad_state(QuadLook::Widget(AlphaBlendMode::Additive));
        let alpha = quad_state(QuadLook::Widget(AlphaBlendMode::AlphaBlend));
        assert_eq!(additive.write_mask[0], wgpu::ColorWrites::COLOR.bits() as u8, "additive keeps the target's alpha");
        assert_eq!(alpha.write_mask[0], wgpu::ColorWrites::ALL.bits() as u8, "alpha blend writes it");
        let antenna = quad_state(QuadLook::Antenna);
        for state in [&additive, &alpha, &antenna] {
            assert!(!state.depth_write);
            assert_eq!(state.depth_compare, CompareKey::new(wgpu::CompareFunction::GreaterEqual));
            assert_eq!(state.cull, CullKey::NONE);
        }
        let over = added(wgpu::BlendFactor::SrcAlpha, wgpu::BlendFactor::OneMinusSrcAlpha);
        assert_eq!(antenna.blend[0], both(over));
        assert_eq!(antenna.write_mask[0], wgpu::ColorWrites::COLOR.bits() as u8);
        assert_ne!(antenna.write_mask[0], alpha.write_mask[0], "the control: gen3's alpha blend writes alpha");
        let opaque = quad_state(QuadLook::Widget(AlphaBlendMode::Opaque));
        assert!(!opaque.depth_write, "the widgets' state writes no depth, whatever the blend");
    }

    /// The vertex stage reads the records by these offsets.
    #[test]
    fn a_record_is_laid_out_as_the_stage_reads_it() {
        assert_eq!(size_of::<QuadRecord>(), 96);
        let offsets = [
            offset_of!(QuadRecord, center),
            offset_of!(QuadRecord, rotation),
            offset_of!(QuadRecord, half),
            offset_of!(QuadRecord, registration),
            offset_of!(QuadRecord, uv),
            offset_of!(QuadRecord, color),
            offset_of!(QuadRecord, tint),
            offset_of!(QuadRecord, axis),
            offset_of!(QuadRecord, kind),
        ];
        assert_eq!(offsets, [0, 12, 16, 24, 32, 48, 64, 80, 92]);
        let module = naga::front::wgsl::parse_str(&records_wgsl()).expect("the text parses");
        let (_, record) = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("QuadRecord")).expect("the stage has the record");
        let naga::TypeInner::Struct { members, span } = &record.inner else { panic!("a struct") };
        assert_eq!(members.iter().map(|member| member.offset as usize).collect::<Vec<_>>(), offsets);
        assert_eq!(*span, 96);
    }

    #[test]
    fn every_text_is_a_valid_module() {
        for source in [records_wgsl(), corners_wgsl(), fragments_wgsl()] {
            let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{e:?}"));
        }
    }

    #[test]
    fn runs_are_cut_where_the_key_or_the_place_changes() {
        let key = |image| QuadKey { look: QuadLook::Antenna, image: QuadImage(image), second: None };
        let sort = |z_sort| SortKey { layer: SortLayer::NORMAL, region: 0, z_sort };
        let quad = <QuadRecord as bytemuck::Zeroable>::zeroed();
        let mut list = QuadList::default();
        for (image, z_sort) in [(0, -2.0), (0, -2.0), (1, -2.0), (0, -2.0), (0, -1.0)] {
            list.push(key(image), sort(z_sort), quad);
        }
        let runs: Vec<_> = list.batches.iter().map(|batch| (batch.key.image.0, batch.first, batch.count)).collect();
        assert_eq!(runs, [(0, 0, 2), (1, 2, 1), (0, 3, 1), (0, 4, 1)]);
        assert_eq!(quad_indices(1..2).collect::<Vec<_>>(), [4, 5, 6, 6, 5, 7]);
    }

    #[test]
    fn classic_flare_records_keep_their_game_specific_axes_and_colors() {
        let sprite = FlareSprite {
            center: [4.0, 3.0, 2.0],
            extent: [2.0, -3.0],
            rotation: 0.5,
            color: [0.25, 0.5, 1.0],
            alpha: 0.5,
            image: 0,
            highlight: Some(0.5),
            tint: None,
            depth_tested: false,
            reflection: 0,
        };
        let mut reflection = FlareReflection::bare();
        reflection.flags.not_affected_by_inner_occlusion = true;
        reflection.flags.radius_by_occlusion = true;
        let lens = LensFlareDefinition::bare(&FlareRules::HALO2, vec![reflection]);
        let counts = FlareTexels { texels: [Some(19), Some(20)], expected: [1.0; 2] };
        let halo2 = QuadRecord::flare(&sprite, &lens, counts);
        assert_eq!(halo2.kind, QuadRecord::HALO2_FLARE | QuadRecord::GROWS | QuadRecord::OUTER_ONLY);
        assert_eq!(halo2.uv, [0.0, 1.0, 1.0, 0.0]);
        assert_eq!(halo2.half, [2.0, -3.0]);
        assert_eq!(halo2.axis, [19.0, 20.0, 0.0]);
        assert_eq!(halo2.tint, [0.375, 0.25, 0.0, 6.0]);

        let lens = LensFlareDefinition::bare(&FlareRules::HALO1, vec![FlareReflection::bare()]);
        let halo1 = QuadRecord::flare(&FlareSprite { highlight: None, tint: Some([0.5, 6.0]), ..sprite }, &lens, FlareTexels::UNTESTED);
        assert_eq!(halo1.kind, QuadRecord::HALO1_FLARE | QuadRecord::TURNED_THEN_SIZED);
        assert_eq!(halo1.rotation, sprite.rotation);
        assert_eq!(halo1.uv, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(halo1.tint, [0.5, 0.5, 0.5, 6.0]);
    }

    #[test]
    fn later_reflections_keep_their_pass_and_second_radius_scaling() {
        let mut reflection = FlareReflection::bare();
        reflection.pass = FlarePass::SidewaysGreen;
        reflection.flags.radius_by_occlusion = true;
        let sprite = FlareSprite {
            center: [5.0, 0.0, 0.0],
            extent: [2.0, 3.0],
            rotation: 0.0,
            color: [1.0; 3],
            alpha: 2.0,
            image: 0,
            highlight: None,
            tint: Some([0.5, 4.0]),
            depth_tested: false,
            reflection: 0,
        };
        let lens = LensFlareDefinition::bare(&FlareRules::REACH, vec![reflection]);
        let quad = QuadRecord::flare(&sprite, &lens, FlareTexels::UNTESTED);
        let flags = QuadRecord::LATER_FLARE | QuadRecord::SIDEWAYS | QuadRecord::SIDEWAYS_GREEN | QuadRecord::GROWS | QuadRecord::GROWS_AGAIN;
        assert_eq!(quad.kind & !QuadRecord::SHAPES, flags);
        assert_eq!(quad.color[3], 2.0);
    }

    /// A flare adds `SRC_ALPHA, ONE` into color alone, never writes depth and
    /// culls nothing; the depth hides it only when it says so (Halo 2's
    /// `occluded by solid objects`).
    #[test]
    fn flare_quads_add_into_color_and_test_depth_when_asked() {
        let open = quad_state(QuadLook::Flare { depth_tested: false });
        let tested = quad_state(QuadLook::Flare { depth_tested: true });
        assert_eq!(open.depth_compare, CompareKey::new(wgpu::CompareFunction::Always));
        assert_eq!(tested.depth_compare, CompareKey::new(wgpu::CompareFunction::GreaterEqual));
        for state in [&open, &tested] {
            assert_eq!(state.blend[0], both(added(wgpu::BlendFactor::SrcAlpha, wgpu::BlendFactor::One)));
            assert_eq!(state.write_mask[0], wgpu::ColorWrites::COLOR.bits() as u8, "alpha stays as it is");
            assert!(!state.depth_write);
            assert_eq!(state.cull, CullKey::NONE);
        }
    }

    /// CE Sapien's transparent geometry draw (0x754C93 to 0x754D64) gives a
    /// zsprite's vertex stage the frame's near plane plus 0.01 for its radius
    /// to stop at (`effect_zsprite.vsh`); a sprite whose second map lies over
    /// the screen leaves the slot alone.
    #[test]
    fn a_zsprite_stops_its_radius_short_of_the_near_plane() {
        let look = |second| {
            let look = QuadLook::Halo1 { blend: FramebufferBlend::AlphaBlend, nonlinear_tint: false, second, fades: FadeMode::None, writes_depth: false };
            let white = TextureTable::constant(TextureKind::D2, [255; 4], SamplerState::LINEAR_CLAMP);
            let source = QuadSource { look, image: white.clone(), second: Some(white) };
            let key = QuadKey { look, image: QuadImage(0), second: Some(QuadImage(1)) };
            QuadMaterial::new(key, &source, None, QuadReads::View).look(1.0, 0.0)
        };
        assert_eq!(look(Some(Anchor::Zsprite))[14], CameraRules::HALO1.near + 0.01);
        assert_eq!(look(Some(Anchor::WithScreenSpace))[14], 0.0, "the control");
    }

    /// Halo CE's sprite groups: tested at or nearer, never written, no face
    /// culled, color only; `add` adds one to one, and a light volume adds or
    /// lays itself over by its `additive` flag.
    #[test]
    fn the_sprite_state_is_the_group_state() {
        let sprite = |blend| quad_state(QuadLook::Halo1 { blend, nonlinear_tint: false, second: None, fades: FadeMode::None, writes_depth: false });
        let add = sprite(FramebufferBlend::Add);
        assert_eq!(add.depth_compare, CompareKey::new(wgpu::CompareFunction::GreaterEqual));
        assert!(!add.depth_write);
        assert_eq!(add.cull, CullKey::NONE);
        assert_eq!(add.write_mask[0], wgpu::ColorWrites::COLOR.bits() as u8);
        assert_eq!(add.blend[0], both(added(wgpu::BlendFactor::One, wgpu::BlendFactor::One)));
        assert_ne!(add.blend, sprite(FramebufferBlend::AlphaBlend).blend, "the control: another blend");
        let additive = quad_state(QuadLook::Halo1Plain { additive: true });
        let over = quad_state(QuadLook::Halo1Plain { additive: false });
        assert_eq!(additive.blend[0], both(added(wgpu::BlendFactor::SrcAlpha, wgpu::BlendFactor::One)));
        assert_eq!(over.blend[0], both(added(wgpu::BlendFactor::SrcAlpha, wgpu::BlendFactor::OneMinusSrcAlpha)));
    }

    /// A Halo 2 flare's quad carries the reflection's color and alpha and the
    /// highlight its map runs to white by; the map's own alpha takes no part
    /// (the translated `lens_flare.flare`). A dark reflection has alpha 0.
    #[test]
    fn a_halo2_flare_quad_carries_its_color_alpha_and_highlight() {
        let sprite = FlareSprite {
            center: [0.0; 3],
            extent: [1.0; 2],
            rotation: 0.0,
            color: [1.0, 0.5, 0.25],
            alpha: 0.5,
            image: 0,
            highlight: Some(0.75),
            tint: None,
            depth_tested: false,
            reflection: 0,
        };
        let lens = LensFlareDefinition::bare(&FlareRules::HALO2, vec![FlareReflection::bare()]);
        let quad = QuadRecord::flare(&sprite, &lens, FlareTexels::UNTESTED);
        assert_eq!(quad.color, [1.0, 0.5, 0.25, 0.5]);
        assert_eq!(quad.tint, [0.0, 0.375, 0.5625, 6.0]);
        assert_eq!(quad.kind & QuadRecord::HALO2_FLARE, QuadRecord::HALO2_FLARE);
        let dark = QuadRecord::flare(&FlareSprite { alpha: 0.0, ..sprite }, &lens, FlareTexels::UNTESTED);
        assert_eq!(dark.color[3], 0.0);
        assert!(fragments_wgsl().contains("i.color.a * select(t.a, 1.0, mode > 0.5)"), "Halo 2's alpha is the reflection's alone");
    }

    #[test]
    fn the_quad_list_can_hold_more_than_the_old_slot_limit() {
        let mut list = QuadList::default();
        let quad = <QuadRecord as bytemuck::Zeroable>::zeroed();
        let sort = SortKey { layer: SortLayer::NORMAL, region: 0, z_sort: 0.0 };
        for image in 0..80 {
            list.push(QuadKey { look: QuadLook::Antenna, image: QuadImage(image), second: None }, sort, quad);
        }
        assert_eq!((list.records.len(), list.batches.len()), (80, 80));
        assert_eq!(list.batches[79].first, 79);
    }
}
