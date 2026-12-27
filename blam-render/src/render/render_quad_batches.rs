//! Textured quads that are made anew every frame: lens flares, sprites,
//! widgets, antennas and weather, each drawn by the shaders of the user's kit.
//!
//! A feature lists its quads, one [`QuadRecord`] each, in a [`QuadList`] of the
//! view. As in the games the CPU works out the corners, once a view, and the
//! list is one storage buffer for all of its draws, so nothing is cut by a fixed
//! number of slots. Quads whose corners are free (particle sprites, light
//! volumes, antennas) come as four [`CornerRecord`]s from the start
//! ([`QuadProgram::reading_corners`]).
//!
//! The kits' vertex shaders read a vertex stream. A few statements in front of
//! their `main` take its place and pick the corner by the vertex index
//! ([`VertexFeed`], and [`BlobFeed`] before Halo 2's built-in pixel shaders).
//! There are two such texts for all games: [`CORNER_CODE`] for the corners and
//! [`flare_code`] for a flare, whose quad also follows its occlusion count.
//!
//! [`QuadShaders`] makes the pass of a look, [`QuadProgram`] holds the
//! materials: one for each look and image that a world can show, made at load. A
//! draw is a range of the view's index list
//! ([`ViewIndices`](crate::render::render_stages::ViewIndices)) with six
//! indices a quad ([`quad_indices`]), on an instance of [`quad_mesh`].

use std::fmt::Write as _;
use std::ops::Range;
use std::sync::{Arc, LazyLock, OnceLock};

use blam_shade::dxbc::{Library, Role};
use blam_shade::engine_constants::{ConstantFamily, PassScope};
use blam_shade::interface::{
    BlockLifetime, SamplerBinding, StorageBinding, TEXTURE_GROUP, TRANSLATED_BINDINGS, TextureBinding, TextureKind, UniformBlock, WgpuInterface, remap,
    sampler_binding, texture_binding,
};
use blam_shade::link_dx9::VERTEX_BANK;
use blam_shade::shader_library::engine_shaders::{
    HALO3_LENS_FLARE, HALO3_TRANSPARENT, HALO4_LENS_FLARE, HALO4_TRANSPARENT, REACH_LENS_FLARE, REACH_TRANSPARENT,
};
use blam_shade::shader_library::{Halo1Vertex, PassRequest, ShaderSources, TranslatedPass};
use blam_shade::stage::ShaderStage;
use blam_shade::translate::blob_vertex_halo2::{BlobFeed, BlobVertexShader};
use blam_shade::uniform_writer::{UniformValue, UniformWriter};
use blam_shade::vertex_feed::{FEED_BUFFER, VertexFeed, constants_from_stage};
use blam_sim::bitmaps::bitmap_group_halo1::{Anchor, CeSecondaryMap};
use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::effects::lens_flares::{FlareInput, FlareMath, FlarePass, FlareQuad, FlareSprite, LensFlareDefinition};
use blam_sim::render::render_blend_halo1::FramebufferBlend;
use blam_sim::render::render_view::{View, mat_row, reversed_projection, view_frame_of};
use blam_sim::render_methods::shader_files::TagShaderFiles;
use blam_sim::tag_files::tag_options_halo1::FadeMode;
use blam_tags::game::GameId;
use blam_tags::math::real_math::{Aabb, cross, length, minus, plus_scaled, unit_unless_under_1e_4};
use blam_tags::render_method::AlphaBlendMode;

use crate::cache::texture_cache::TextureKey;
use crate::cache::texture_table::TextureTable;
use crate::decorators::decorators_halo2::view_constant_rows;
use crate::effects::effect_feed::{CornerRecord, ParticleFog};
use crate::effects::weather::WeatherDraw;
use crate::main::preview_load::{LayerOutput, SceneBase};
use crate::objects::antennas::facing_share;
use crate::rasterizer::rasterizer_occlusion_queries::FlarePatch;
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, PassState, StencilKey};
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render::render_frame_ids::TargetId;
use crate::render::render_mesh::{MeshDesc, MeshPart, PartKind};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_sort::SortKey;
use crate::render::render_speartest::SpeartestSprite;
use crate::render::render_stages::TargetRef;
use crate::render::screen_postprocess_halo2::{BlobRecipe, BlobValues, BlobVertex, H2BlobMaterial, kit_vertex};
use crate::render::views::render_view_frame::GameView;
use crate::render_methods::gen3_entries::StateRule;
use crate::render_methods::material_build::{MaterialBuild, fault_text};
use crate::render_methods::material_pass_rules::Gen3Rules;
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialId, MaterialPasses, MaterialTexture, PassRef, StorageData, VertexKind, next_revision,
};
use crate::render_methods::shader_pass::{ShaderPass, named_texture};

// ---------------------------------------------------------------------------
// Records

/// One quad, one record: 96 bytes, expanded once a view ([`QuadList`]; Halo 2's
/// weather expands it in front of its vertex shader).
///
/// A flare ([`QuadLook::Flare`]) has no registration and no axis; the counts of
/// what hides it stand in the place of the axis ([`QuadRecord::counted`]).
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
    /// A flare that does not face the camera: `half` leads from its middle to
    /// its right edge and `registration` to its top edge, along the camera's
    /// right and up ([`FlareSprite::world_axes`]).
    pub const SPANNED: u32 = 5;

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
        let (shape, rotation, half, registration) = match sprite.world_axes {
            Some([right, top]) => (Self::SPANNED, 0.0, right, top),
            None => (shape, rotation, sprite.extent, [0.0; 2]),
        };
        let [red, green, blue] = sprite.color;
        let tint = match (sprite.highlight, sprite.tint) {
            // Halo 2's shader takes the color off the highlight itself.
            (Some(factor), _) => [factor, factor, factor, 6.0],
            (None, Some([factor, power])) => [factor, factor, factor, power],
            (None, None) => [0.0; 4],
        };
        let mut kind = shape | match definition.rules.math {
            FlareMath::Halo1 => Self::HALO1_FLARE,
            FlareMath::Halo2 => Self::HALO2_FLARE,
            FlareMath::Later => Self::LATER_FLARE,
            FlareMath::Speartest => 0,
        };
        let mut uv = if head_down { [0.0, 1.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0, 1.0] };
        if let Some(reflection) = definition.reflections.get(usize::from(sprite.reflection)) {
            if let Some(frame) = &reflection.frame {
                uv = frame.uv;
            }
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
            half,
            registration,
            uv,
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
        self
    }
}

/// Where the counts of a flare stand in [`TargetId::FlareCounts`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlareTexels {
    /// Of the outer patch and of Halo 2's inner one, counted row by row.
    /// `None`: there is no such patch, or it is not tested.
    pub texels: [Option<u32>; 2],
}

impl FlareTexels {
    /// Never hidden.
    pub const UNTESTED: Self = Self { texels: [None; 2] };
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
    /// Halo CE sprites, contrails, glows, lightning and weather
    /// (`CeSpriteLook`): `effect*.vsh` + `eff_*.psh` ([`effect_files`]).
    /// `second`: the second map's anchor if it has one. With a `zsprite` map
    /// each pixel is tested at a depth of its own; nothing is ever written into
    /// the depth buffer. `fades` is worked out here for a [`QuadRecord`] that
    /// does not face the camera; a [`CornerRecord`] brings its fade.
    Halo1 { blend: FramebufferBlend, nonlinear_tint: bool, second: Option<Anchor>, fades: FadeMode },
    /// Halo CE's light volumes (CE Sapien `0x738840`): `widget.vsh` +
    /// `widget_sprite.psh`, bound at `0x61B1E0`; `additive` or alpha blend.
    Halo1Plain { additive: bool },
    /// The antennas of Halo 3 and later: `transparent`, which ODST's
    /// `draw_textured_transparent_quad` binds at `0x1408B3720`. Under the
    /// widgets' depth state.
    Widget(AlphaBlendMode),
    /// Added into color. Halo CE draws its flares as widgets too (CE Sapien
    /// `0x62CB00`), Halo 2 with `lens_flare` and the built-in `lens_flare.flare`
    /// (Sapien `0xA98030`), the later games with their explicit `lens_flare`
    /// ([`FlareRules`](blam_sim::effects::lens_flares::FlareRules) has the
    /// addresses).
    Flare { depth_tested: bool },
    /// `SRC_ALPHA, ONE_MINUS_SRC_ALPHA` into color only: Halo CE (CE Sapien
    /// `0x735620`) with its `effect` shader, Halo 2 (Sapien `0xA67710`) with
    /// `effect` + the built-in `widget.additive_simple`.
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

/// The same before it is listed: what a feature gives for a definition
/// (`EffectMaterial::Quads`), with the pass that draws it
/// ([`QuadShaders::source`]).
#[derive(Clone)]
pub struct QuadSource {
    pub look: QuadLook,
    pub image: MaterialTexture,
    pub second: Option<MaterialTexture>,
    /// Answers for [`QUADS`].
    passes: Arc<dyn MaterialPasses>,
    /// The draw's block of a Halo CE pass, whose registers follow the view.
    registers: Option<UniformBlock>,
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
    /// The corners as the stages bind them, one buffer for all draws, and the
    /// view they were worked out for.
    data: OnceLock<(View, StorageData)>,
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

    /// The corners as `view` sees them. A list belongs to one view; for another
    /// one (a mirror's) they are worked out again.
    fn storage(&self, view: &View) -> StorageData {
        if self.records.is_empty() {
            return NO_QUADS.clone();
        }
        let (seen_from, data) = self.data.get_or_init(|| (*view, self.corners(view)));
        if seen_from == view { data.clone() } else { self.corners(view) }
    }

    fn corners(&self, view: &View) -> StorageData {
        let axes = CameraAxes::of(view);
        let mut bytes = Vec::with_capacity(self.records.len() * size_of::<FlareCorners>().max(4 * size_of::<CornerRecord>()));
        for batch in &self.batches {
            let first = batch.first as usize;
            for quad in self.records.get(first..first + batch.count as usize).unwrap_or_default() {
                match batch.key.look {
                    QuadLook::Flare { .. } => bytes.extend_from_slice(bytemuck::bytes_of(&flare_corners(quad, &axes))),
                    QuadLook::Halo1 { fades, .. } => bytes.extend_from_slice(bytemuck::bytes_of(&sprite_corners(quad, &axes, fades))),
                    QuadLook::Halo1Plain { .. } | QuadLook::Widget(_) | QuadLook::Antenna => {
                        bytes.extend_from_slice(bytemuck::bytes_of(&sprite_corners(quad, &axes, FadeMode::None)));
                    }
                }
            }
        }
        StorageData::new(bytes.into())
    }
}

/// One quad that covers nothing: a stage always has something to bind.
static NO_QUADS: LazyLock<StorageData> = LazyLock::new(|| StorageData::new(Arc::from([0u8; 4 * size_of::<CornerRecord>()])));

/// The rows of `view`'s clip matrix, as a register bank holds them.
pub(crate) fn clip_rows(view: &View) -> [[f32; 4]; 4] {
    let clip = view.view_projection();
    std::array::from_fn(|row| mat_row(&clip, row))
}

/// Where the corners of a view's quads go.
struct CameraAxes {
    eye: [f32; 3],
    rows: [[f32; 4]; 4],
    right: [f32; 3],
    up: [f32; 3],
    ahead: [f32; 3],
    /// Clip units of a world unit along `right` and `up`.
    scale: [f32; 2],
}

impl CameraAxes {
    fn of(view: &View) -> Self {
        let rows = clip_rows(view);
        let [x, y, _, w] = rows.map(|[x, y, z, _]| [x, y, z]);
        Self {
            eye: view.position,
            rows,
            right: unit_unless_under_1e_4(x),
            up: unit_unless_under_1e_4(y),
            ahead: unit_unless_under_1e_4(w),
            scale: [length(x), length(y)],
        }
    }

    fn clip(&self, [x, y, z]: [f32; 3]) -> [f32; 4] {
        self.rows.map(|row| row[0] * x + row[1] * y + row[2] * z + row[3])
    }
}

/// The corners left bottom, right bottom, left top, right top, y up.
const CORNERS: [[f32; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]];

fn corner_uv([left, top, right, bottom]: [f32; 4], [x, y]: [f32; 2]) -> [f32; 2] {
    [if x > 0.0 { right } else { left }, if y > 0.0 { top } else { bottom }]
}

fn clockwise([x, y]: [f32; 2], angle: f32) -> [f32; 2] {
    let (sin, cos) = angle.sin_cos();
    [x * cos + y * sin, y * cos - x * sin]
}

impl QuadRecord {
    /// From the center to the point `p` of the unit square, along right and up.
    fn offset_of(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        let [half_x, half_y] = self.half;
        match self.kind & Self::SHAPES {
            Self::TURNED_THEN_SIZED => {
                let [x, y] = clockwise([x, y], self.rotation);
                [x * half_x, y * half_y]
            }
            Self::SPANNED => {
                let [top_x, top_y] = self.registration;
                [x * half_x + y * top_x, x * half_y + y * top_y]
            }
            _ => clockwise([x * half_x, y * half_y], self.rotation),
        }
    }
}

/// A sprite's corners in the world. The radius that a `zsprite` map would move
/// it by stands where particles of later games have their black point.
fn sprite_corners(quad: &QuadRecord, axes: &CameraAxes, fades: FadeMode) -> [CornerRecord; 4] {
    let to_quad = unit_unless_under_1e_4(minus(quad.center, axes.eye));
    let axis = unit_unless_under_1e_4(quad.axis);
    let (across, up) = match quad.kind & QuadRecord::SHAPES {
        QuadRecord::PARALLEL => (axis, unit_unless_under_1e_4(cross(to_quad, axis))),
        QuadRecord::PERPENDICULAR => {
            let aside = if axis[2] * axis[2] > 0.99 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
            let across = unit_unless_under_1e_4(cross(axis, aside));
            (across, cross(across, axis))
        }
        QuadRecord::STREAK => (unit_unless_under_1e_4(cross(axis, axes.ahead)), axis),
        _ => (axes.right, axes.up),
    };
    let fade = match quad.kind & QuadRecord::SHAPES {
        QuadRecord::PARALLEL | QuadRecord::PERPENDICULAR => facing_share(fades, cross(across, up), to_quad),
        _ => 1.0,
    };
    CORNERS.map(|[x, y]| {
        let [right, above] = quad.offset_of([x - quad.registration[0], y - quad.registration[1]]);
        CornerRecord {
            position: plus_scaled(plus_scaled(quad.center, across, right), up, above),
            uv: corner_uv(quad.uv, [x, y]),
            color: if quad.kind & QuadRecord::TWO_ENDS != 0 && y > 0.0 { quad.tint } else { quad.color },
            black_point: quad.half[0],
            fade,
            ..CornerRecord::default()
        }
    })
}

/// A flare's quad as [`flare_code`] reads it: 8 rows. The places are those of
/// the target, -1 to 1 with y up: all corners stand at the depth of the middle.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct FlareCorners {
    /// How far each corner stands from the middle, and its map coordinates.
    corners: [[f32; 4]; 4],
    middle: [f32; 4],
    color: [f32; 4],
    tint: [f32; 4],
    /// The texels of [`QuadRecord::counted`].
    counts: [f32; 2],
    kind: u32,
    unused: u32,
}

fn flare_corners(quad: &QuadRecord, axes: &CameraAxes) -> FlareCorners {
    let [x, y, mut z, w] = axes.clip(quad.center);
    if quad.kind & QuadRecord::HALO1_FLARE != 0 {
        // CE uses its own flare planes (0x62CB57), although the counter measures
        // visibility against the picture's projection.
        let (near, far) = CameraRules::HALO1.flare_planes;
        let projection = reversed_projection(1.0, 1.0, near, far);
        z = -projection[2][2] * w + projection[3][2];
    }
    // Of a spanned one a 0 says that an edge is level or upright.
    let shown = w > 0.0 && (quad.kind & QuadRecord::SHAPES == QuadRecord::SPANNED || !quad.half.contains(&0.0));
    let corner = |[x, y]: [f32; 2]| {
        let [right, above] = quad.offset_of([x, y]);
        let [u, v] = if quad.kind & QuadRecord::SIDEWAYS != 0 { [(y + 1.0) * 0.5, (x + 1.0) * 0.5] } else { corner_uv(quad.uv, [x, y]) };
        [right * axes.scale[0] / w, above * axes.scale[1] / w, u, v]
    };
    FlareCorners {
        corners: if shown { CORNERS.map(corner) } else { [[0.0; 4]; 4] },
        middle: if shown { [x / w, y / w, z / w, 1.0] } else { OUTSIDE },
        color: quad.color,
        tint: quad.tint,
        counts: [quad.axis[0], quad.axis[1]],
        kind: quad.kind,
        unused: 0,
    }
}

/// A place that no target shows.
const OUTSIDE: [f32; 4] = [2.0, 2.0, 2.0, 1.0];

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

#[derive(Debug, Clone, Copy)]
enum QuadReads {
    /// The lists of the view: its flares for [`QuadLook::Flare`], else the
    /// weather that shows the key.
    View,
    /// The corners of the effect stage of a draw.
    Stage,
}

/// The materials of the quads of one feature.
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

    /// Reads four [`CornerRecord`]s a quad, in the order left bottom, right
    /// bottom, left top, right top, from the effect stage of a draw.
    pub fn reading_corners() -> Self {
        Self { reads: QuadReads::Stage, images: Vec::new(), materials: Vec::new() }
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
            let passes = Arc::new(QuadMaterial {
                revision: next_revision(),
                key,
                reads: self.reads,
                passes: Arc::clone(&source.passes),
                registers: source.registers.clone(),
                second_map: map.cloned(),
            });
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
fn view_quads(draw: &DrawContext<'_>, key: &QuadKey) -> Option<StorageData> {
    let whole = |list: &QuadList| list.storage(draw.view);
    let of_weather = |feeds: &[WeatherDraw]| {
        feeds.iter().find_map(|draw| match draw {
            WeatherDraw::Quads { feed } if feed.batches.iter().any(|batch| batch.key == *key) => Some(whole(feed)),
            WeatherDraw::Quads { .. } | WeatherDraw::System { .. } | WeatherDraw::Rain { .. } => None,
        })
    };
    let flares = matches!(key.look, QuadLook::Flare { .. });
    match &draw.frame.game {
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
    revision: u64,
    key: QuadKey,
    reads: QuadReads,
    passes: Arc<dyn MaterialPasses>,
    registers: Option<UniformBlock>,
    second_map: Option<Arc<CeSecondaryMap>>,
}

impl MaterialPasses for QuadMaterial {
    fn revision(&self) -> u64 {
        self.revision
    }

    fn pass(&self, _: EntryName, vertex: VertexKind) -> Option<PassRef> {
        self.passes.pass(QUADS, vertex)
    }

    fn facts(&self, _: EntryName) -> EntryFacts {
        // The view's quads are other ones every frame.
        EntryFacts { animates: true, instanced: false, ..self.passes.facts(QUADS) }
    }

    fn bind(&self, _: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        self.passes.bind(QUADS, draw, out);
        let now = match self.reads {
            QuadReads::View => view_quads(draw, &self.key),
            QuadReads::Stage => draw.effect.map(|effect| effect.storage.clone()),
        };
        out.storage(0, now.as_ref().unwrap_or(&*NO_QUADS));
    }

    fn bind_draw(&self, _: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        let Some(block) = &self.registers else { return self.passes.bind_draw(QUADS, draw, out) };
        out.block(BlockLifetime::Draw, block.size, &mut |bytes: &mut [u8]| {
            let mut registers = UniformWriter::new(block, bytes);
            for (first, rows) in halo1_registers(self.key.look, draw.view, self.second_map.as_deref(), f64::from(draw.frame.time)) {
                for (register, row) in (first..).zip(rows) {
                    registers.write_register(VERTEX_BANK, register, row);
                }
            }
        });
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        self.passes.images(visit);
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        if let Some(pass) = self.passes.pass(QUADS, VertexKind::World) {
            visit(QUADS, VertexKind::World, &pass);
        }
    }
}

// ---------------------------------------------------------------------------
// States

/// Depth is tested at or nearer and never written, and no side is culled.
fn quad_state(look: QuadLook, game: GameId) -> PassState {
    use wgpu::BlendFactor as Factor;
    let color_only = [wgpu::ColorWrites::COLOR.bits() as u8; 4];
    let into_color = |blend: wgpu::BlendComponent| PassState { write_mask: color_only, ..PassState::blended(both(blend)) };
    match look {
        QuadLook::Halo1 { blend, .. } => into_color(framebuffer_blend(blend)),
        QuadLook::Halo1Plain { additive } => into_color(added(Factor::SrcAlpha, if additive { Factor::One } else { Factor::OneMinusSrcAlpha })),
        // Every later game blends these modes alike.
        QuadLook::Widget(mode) => {
            let surface = (Gen3Rules::HALO3.states)(StateRule::Blend, mode);
            PassState { depth_write: false, stencil: StencilKey::NONE, cull: CullKey::NONE, ..surface }
        }
        QuadLook::Flare { depth_tested } => {
            let test = if depth_tested { wgpu::CompareFunction::GreaterEqual } else { wgpu::CompareFunction::Always };
            // The later games' shaders have put the brightness on the color.
            let source = if matches!(game, GameId::HaloCe | GameId::Halo2) { Factor::SrcAlpha } else { Factor::One };
            PassState { depth_compare: CompareKey::new(test), ..into_color(added(source, Factor::One)) }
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
// Shaders

/// The texture with the shares of the flares' patches, in the kits' vertex
/// stages.
const COUNTS: &str = "feed_counts";

/// The free places through which Halo 2's flare gives its pixel shader c16 and
/// c17 (`blam_shade::dxbc::wgsl::varying_location` stops short of them).
const HALO2_FLARE_PLACES: [(u32, u32); 2] = [(16, 14), (17, 15)];

/// A [`CornerRecord`]: `feed_place`, `feed_uv`, `feed_color` (its alpha with the
/// fade) and `feed_radius`; and `feed_unit`, the corner in a `zsprite` map.
const CORNER_CODE: &str = "\
    int feed_row = int(gl_VertexIndex) * 3;
    vec4 feed_first = uintBitsToFloat(feed_buffer[feed_row]);
    vec4 feed_second = uintBitsToFloat(feed_buffer[feed_row + 1]);
    vec4 feed_third = uintBitsToFloat(feed_buffer[feed_row + 2]);
    vec4 feed_place = vec4(feed_first.xyz, 1.0);
    vec4 feed_uv = vec4(feed_first.w, feed_second.x, 0.0, 1.0);
    vec4 feed_color = vec4(feed_second.yzw, feed_third.x * feed_third.z);
    float feed_radius = feed_third.y;
    vec4 feed_unit = vec4(float((int(gl_VertexIndex) >> 1) & 1), float(int(gl_VertexIndex) & 1), 0.0, 1.0);
";

/// The share of a patch that the depth does not hide.
const FLARE_FUNCTIONS: &str = "\
float feed_share_of(float texel) {
    if (texel < 0.0) {
        return 1.0;
    }
    ivec2 size = textureSize(feed_counts, 0);
    int at = int(texel);
    return clamp(texelFetch(feed_counts, ivec2(at % size.x, at / size.x), 0).x, 0.0, 1.0);
}
";

/// [`FlareCorners`]: `feed_place`, `feed_uv`, `feed_color` (its alpha with the
/// share that is seen), `feed_tint` and `feed_kind`. The count is on the GPU,
/// so this much of the game's work on the CPU is done here.
fn flare_code() -> String {
    format!(
        "\
    int feed_quad = int(gl_VertexIndex) / 4 * 8;
    vec4 feed_corner = uintBitsToFloat(feed_buffer[feed_quad + int(gl_VertexIndex) % 4]);
    vec4 feed_middle = uintBitsToFloat(feed_buffer[feed_quad + 4]);
    vec4 feed_color = uintBitsToFloat(feed_buffer[feed_quad + 5]);
    vec4 feed_tint = uintBitsToFloat(feed_buffer[feed_quad + 6]);
    uvec4 feed_last = feed_buffer[feed_quad + 7];
    uint feed_kind = feed_last.z;
    float feed_outer = feed_share_of(uintBitsToFloat(feed_last.x));
    float feed_share = feed_outer * feed_share_of(uintBitsToFloat(feed_last.y));
    float feed_lit = (feed_kind & {outer_only}u) != 0u ? feed_outer : feed_share;
    float feed_size = 1.0;
    if ((feed_kind & {grows}u) != 0u) {{
        feed_size = feed_share * 0.5 + 0.5;
    }}
    if ((feed_kind & {grows_again}u) != 0u) {{
        feed_size = feed_size * feed_share;
    }}
    vec4 feed_place = vec4(feed_middle.xy + feed_corner.xy * feed_size, feed_middle.z, 1.0);
    if (feed_lit <= 0.0) {{
        feed_place = vec4(2.0, 2.0, 2.0, 1.0);
    }}
    vec4 feed_uv = vec4(feed_corner.zw, 0.0, 1.0);
    feed_color.w = feed_color.w * feed_lit;
    if ((feed_kind & {later}u) == 0u) {{
        feed_color.w = clamp(feed_color.w, 0.0, 1.0);
    }}
",
        outer_only = QuadRecord::OUTER_ONLY,
        grows = QuadRecord::GROWS,
        grows_again = QuadRecord::GROWS_AGAIN,
        later = QuadRecord::LATER_FLARE,
    )
}

// The rows that the two texts spell out.
const _: () = assert!(size_of::<CornerRecord>() == 3 * 16 && size_of::<FlareCorners>() == 8 * 16);

/// The two files of a Halo CE sprite, which `0x753E10` picks by its blend, tint
/// and second map: `subtract` and `component max` draw with the `add` shader,
/// `component min` with the `multiply` one.
fn effect_files(blend: FramebufferBlend, nonlinear_tint: bool, second: Option<Anchor>) -> (&'static str, String) {
    let tint = if nonlinear_tint { "nlin" } else { "normal" };
    let blend = match blend {
        FramebufferBlend::AlphaBlend => "alpha_blend",
        FramebufferBlend::Multiply | FramebufferBlend::ComponentMin => "mul",
        FramebufferBlend::DoubleMultiply => "double_mul",
        FramebufferBlend::Add | FramebufferBlend::Subtract | FramebufferBlend::ComponentMax => "add",
        FramebufferBlend::AlphaMultiplyAdd => "mul_add",
    };
    let (vertex, maps, depth) = match second {
        None => ("effect.vsh", "", ""),
        Some(Anchor::WithPrimary) => ("effect_multitexture.vsh", "multitex_", ""),
        Some(Anchor::WithScreenSpace) => ("effect_multitexture_screenspace.vsh", "multitex_", ""),
        Some(Anchor::Zsprite) => ("effect_zsprite.vsh", "", "_z"),
    };
    (vertex, format!(r"shaders\fx\eff_{maps}{tint}_tint_{blend}{depth}.psh"))
}

/// Where a zsprite's radius stops: CE Sapien's transparent geometry draw
/// (0x754C93 to 0x754D64) sets `C_ZSPRITE_PARAMS` to {q, -q·far, radius ×
/// `zsprite radius scale` (0 is 1), near + 0.01}, and `effect_zsprite.vsh`
/// shortens a radius that reaches past that plane to the corner's distance
/// from it.
const ZSPRITE_NEAR: f32 = CameraRules::HALO1.near + 0.01;

const IDENTITY: [[f32; 4]; 4] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// The registers of `effect*.vsh` and `widget.vsh`
/// (`rasterizer_dx9_vsh_constants.h`), each list from its first one on. The fog
/// (c6 to c9) stays 0: a corner's alpha has it already.
fn halo1_registers(look: QuadLook, view: &View, map: Option<&CeSecondaryMap>, time: f64) -> Vec<(u32, Vec<[f32; 4]>)> {
    const VIEWPROJ: u32 = 0;
    const SCREENPROJ: u32 = 13;
    const TEXTURE1_XFORM: u32 = 15;
    const ZSPRITE: u32 = 18;
    const INVERSE: u32 = 26;
    let clip = clip_rows(view);
    match look {
        // Its corners are places of the target.
        QuadLook::Flare { .. } => vec![(SCREENPROJ, IDENTITY.to_vec())],
        QuadLook::Halo1Plain { .. } => vec![(SCREENPROJ, clip.to_vec())],
        QuadLook::Halo1 { .. } | QuadLook::Widget(_) | QuadLook::Antenna => {
            let mut registers = vec![(VIEWPROJ, clip.to_vec()), (INVERSE, IDENTITY[..3].to_vec())];
            if let QuadLook::Halo1 { second: Some(anchor), .. } = look {
                // Without a map of its own that moves, the second lies as the
                // first.
                let (rows, scale) = map.map_or(([IDENTITY[0], IDENTITY[1]], 1.0), |map| {
                    let drawn = map.draw(time, 1.0);
                    (drawn.rows, drawn.radius)
                });
                if anchor == Anchor::Zsprite {
                    // Depth is `q + k / w` in our projection; clip w is the
                    // distance along the camera.
                    let projection = &view.projection;
                    let q = projection[2][2] / projection[2][3];
                    registers.push((ZSPRITE, vec![[q, projection[3][2], scale, ZSPRITE_NEAR], clip[3]]));
                } else {
                    registers.push((TEXTURE1_XFORM, rows.to_vec()));
                }
            }
            registers
        }
    }
}

/// What draws a look, before it has an image.
enum QuadShader {
    /// Both stages with their corners from the buffer.
    Pass {
        what: String,
        pass: Arc<TranslatedPass>,
        /// The shader's name of the image.
        image: &'static str,
        /// Constants that are the same for every quad.
        values: Vec<(&'static str, [f32; 4])>,
    },
    /// A built-in pixel shader of Halo 2.
    Blob { library: Arc<Library>, role: Role, vertex: Box<BlobVertexShader>, values: BlobValues },
    /// The 1999 Halo CE, which has no shaders.
    Speartest,
}

/// The kit's shaders for the quads of one load, each made once.
pub struct QuadShaders<'a> {
    build: &'a MaterialBuild<'a>,
    /// `None`: the kit does not have it, and the user was told.
    made: Vec<(QuadLook, Option<QuadShader>)>,
}

impl<'a> QuadShaders<'a> {
    pub fn new(build: &'a MaterialBuild<'a>) -> Self {
        Self { build, made: Vec::new() }
    }

    /// `look` with its pictures. `None`: the kit lacks a file of its shader. A
    /// note names it, and these quads are left out.
    pub fn source(&mut self, look: QuadLook, image: MaterialTexture, second: Option<MaterialTexture>) -> Option<Arc<QuadSource>> {
        let build = self.build;
        let at = self.made.iter().position(|(known, _)| *known == look).unwrap_or_else(|| {
            let shader = QuadShader::of(build, look).map_err(|why| build.tags.note(why)).ok().flatten();
            self.made.push((look, shader));
            self.made.len() - 1
        });
        let shader = self.made[at].1.as_ref()?;
        shader.source(build, look, image, second).map_err(|why| build.tags.note(why)).ok().map(Arc::new)
    }
}

impl QuadShader {
    /// `None`: a file is missing that has its note already.
    fn of(build: &MaterialBuild<'_>, look: QuadLook) -> Result<Option<Self>, String> {
        match build.game {
            GameId::HaloCe => Self::halo1(build, look).map(Some),
            GameId::Halo2 => H2BlobMaterial::library_of(build.tags).map(|library| Self::halo2(build, look, library)).transpose(),
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => Self::later(build, look).map(Some),
            GameId::HaloCeSpeartest if matches!(look, QuadLook::Flare { .. } | QuadLook::Halo1 { .. } | QuadLook::Halo1Plain { .. } | QuadLook::Antenna) => Ok(Some(Self::Speartest)),
            GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => Err(format!("{}: no shader is known for its antennas and flares", build.game)),
        }
    }

    fn halo1(build: &MaterialBuild<'_>, look: QuadLook) -> Result<Self, String> {
        let request = halo1_request(look);
        let pass = build.shaders.pass(&request).map_err(|fault| fault_text(&fault))?;
        Ok(Self::Pass { what: format!("{look:?}"), pass: Arc::new(halo1_fed(&pass, look)?), image: "s0", values: Vec::new() })
    }

    fn halo2(build: &MaterialBuild<'_>, look: QuadLook, library: Arc<Library>) -> Result<Self, String> {
        let sources = TagShaderFiles::new(build.tags);
        Ok(match look {
            QuadLook::Flare { .. } => {
                let vertex = halo2_flare_vertex(&*sources)?;
                let pass = Arc::new(halo2_flare(&library, &vertex)?);
                Self::Pass { what: Role::LensFlare.name().to_owned(), pass, image: "map", values: Vec::new() }
            }
            QuadLook::Widget(_) | QuadLook::Antenna | QuadLook::Halo1 { .. } | QuadLook::Halo1Plain { .. } => Self::Blob {
                library,
                role: Role::WidgetAdditiveSimple,
                vertex: Box::new(kit_vertex(&*sources, "effect", &SPRITE_FEED)?),
                values: Arc::new(|draw, rows| {
                    rows.view(draw.view);
                    // `effect` always fogs the alpha, and the draw (`0xA67710`)
                    // leaves c12 to c15 as the fog pass of the view set them
                    // (`0xA9C4B0`).
                    rows.register(4, &view_constant_rows(draw.view));
                    if let Some(ParticleFog::Halo2(fog)) = draw.effect.map(|effect| &effect.terms.fog) {
                        rows.register(12, &fog.atmosphere);
                    }
                    // The corners stand in the world already (mode 1 of
                    // `0xA9E220`).
                    rows.register(174, &IDENTITY[..3]);
                }),
            },
        })
    }

    fn later(build: &MaterialBuild<'_>, look: QuadLook) -> Result<Self, String> {
        let flare = matches!(look, QuadLook::Flare { .. });
        let shader = match (build.game, flare) {
            (GameId::HaloReach, true) => REACH_LENS_FLARE,
            (GameId::HaloReach, false) => REACH_TRANSPARENT,
            (GameId::Halo4 | GameId::Halo2Amp, true) => HALO4_LENS_FLARE,
            (GameId::Halo4 | GameId::Halo2Amp, false) => HALO4_TRANSPARENT,
            (_, true) => HALO3_LENS_FLARE,
            (_, false) => HALO3_TRANSPARENT,
        };
        let pass = build.shaders.pass(&PassRequest::Engine { shader, case: 0 }).map_err(|fault| fault_text(&fault))?;
        let file = shader.row().file;
        let named = |name: &&&str| named_texture(&pass.interface, name).is_some();
        let image = LATER_IMAGE_NAMES.iter().find(named).copied().ok_or_else(|| format!("{file}: it samples no image that is known"))?;
        let fed = if flare { later_flare(&pass, build.game)? } else { later_antenna(&pass)? };
        let values = if flare { flare_values(&fed) } else { Vec::new() };
        Ok(Self::Pass { what: file.to_owned(), pass: Arc::new(fed), image, values })
    }

    fn source(&self, build: &MaterialBuild<'_>, look: QuadLook, image: MaterialTexture, second: Option<MaterialTexture>) -> Result<QuadSource, String> {
        let layout = placeholder_layout().id();
        let state = quad_state(look, build.game);
        let mut registers = None;
        let passes: Arc<dyn MaterialPasses> = match self {
            Self::Pass { what, pass, image: name, values } => {
                let mut made = ShaderPass::linked(build, what.clone(), Arc::clone(pass)).layout(layout).state(state).texture(name, image.clone());
                made = made.storage(FEED_BUFFER, NO_QUADS.clone());
                for &(name, value) in values {
                    made = made.value(name, UniformValue::Vec4(value));
                }
                if matches!(look, QuadLook::Flare { .. }) {
                    made = made.texture(COUNTS, MaterialTexture::frame(TargetRef::Frame(TargetId::FlareCounts), SamplerState::point_clamp()));
                }
                if matches!(look, QuadLook::Halo1 { second: Some(_), .. }) {
                    let white = || TextureTable::constant(TextureKind::D2, [255; 4], SamplerState::LINEAR_CLAMP);
                    made = made.texture("s1", second.clone().unwrap_or_else(white));
                }
                if build.game == GameId::HaloCe {
                    registers = pass.interface.block(BlockLifetime::Draw).cloned();
                }
                made.build()?
            }
            Self::Blob { library, role, vertex, values } => {
                let recipe = BlobRecipe {
                    entry: QUADS,
                    vertex: BlobVertex::Kit { shader: vertex, layout },
                    state,
                    blend_constant: None,
                    texture: &|_| image.clone(),
                    constants: &[],
                    values: Arc::clone(values),
                };
                H2BlobMaterial::new(library, *role, recipe)?
            }
            Self::Speartest => Arc::new(SpeartestSprite::new(look, layout, state, image.clone())),
        };
        Ok(QuadSource { look, image, second, passes, registers })
    }
}

/// What the later games' two shaders call their image. Halo 4's samplers add an
/// ending to it.
const LATER_IMAGE_NAMES: [&str; 7] = [
    "basemap_sampler", "source_sampler", "source_samplerTexture", "source_sampler_texture", "sourceSampler", "sourceSamplerTexture", "sourceSampler_texture",
];

/// The kit's files for a look of Halo CE.
fn halo1_request(look: QuadLook) -> PassRequest {
    let (vertex, file, entry) = match look {
        QuadLook::Flare { .. } | QuadLook::Halo1Plain { .. } => ("widget.vsh", r"shaders\fx\widget_sprite.psh".to_owned(), "main_T0_P0"),
        QuadLook::Halo1 { blend, nonlinear_tint, second, .. } => {
            let (vertex, file) = effect_files(blend, nonlinear_tint, second);
            (vertex, file, "main")
        }
        // An antenna is a plain `effect` sprite (its look stands at 0xA17B90).
        QuadLook::Antenna | QuadLook::Widget(_) => {
            let (vertex, file) = effect_files(FramebufferBlend::AlphaBlend, false, None);
            (vertex, file, "main")
        }
    };
    PassRequest::Halo1 { vertex: Halo1Vertex::Kit(vertex.to_owned()), file, entry: entry.to_owned(), alpha_reference: None }
}

fn halo1_fed(pass: &TranslatedPass, look: QuadLook) -> Result<TranslatedPass, String> {
    if matches!(look, QuadLook::Flare { .. }) {
        let inputs = [("POSITION0", "feed_place"), ("COLOR0", "feed_color"), ("COLOR1", "vec4(feed_tint.xyz, 0.0)"), ("TEXCOORD0", "feed_uv")];
        let feed = VertexFeed { textures: &[COUNTS], functions: FLARE_FUNCTIONS, code: &flare_code(), inputs: &inputs, ..VertexFeed::default() };
        return feed.apply(pass);
    }
    // The second color of a light volume is white.
    let inputs =
        [("POSITION0", "feed_place"), ("COLOR0", "feed_color"), ("COLOR1", "vec4(1.0)"), ("TEXCOORD0", "feed_uv"), ("TEXCOORD1", "feed_unit")];
    // Sprites of one draw differ in their radius.
    let zsprite: &[(u32, &str)] = match look {
        QuadLook::Halo1 { second: Some(Anchor::Zsprite), .. } => &[(18, "draw_vertex_c[18] * vec4(1.0, 1.0, feed_radius, 1.0)")],
        _ => &[],
    };
    VertexFeed { code: CORNER_CODE, inputs: &inputs, registers: zsprite, ..VertexFeed::default() }.apply(pass)
}

/// The corners in front of Halo 2's `effect`.
const SPRITE_FEED: BlobFeed<'static> = BlobFeed {
    attributes: &[],
    rows: 0,
    buffer: true,
    functions: "",
    code: CORNER_CODE,
    inputs: &[("POSITION0", "feed_place"), ("COLOR0", "feed_color"), ("TEXCOORD0", "feed_uv")],
    registers: &[],
};

/// `lens_flare` in front of `lens_flare.flare`, whose c16 (color) and c17 (the
/// highlight's factor) the game sets for each reflection (`0xA98030`).
fn halo2_flare_vertex(sources: &dyn ShaderSources) -> Result<BlobVertexShader, String> {
    let mut functions = format!("layout(set = {TEXTURE_GROUP}, binding = {}) uniform texture2D {COUNTS};\n", texture_binding(1));
    let mut code = flare_code();
    for ((row, place), value) in HALO2_FLARE_PLACES.into_iter().zip(["feed_color", "vec4(feed_tint.x)"]) {
        let _ = writeln!(functions, "layout(location = {place}) flat out vec4 feed_c{row};");
        let _ = writeln!(code, "    feed_c{row} = {value};");
    }
    functions.push_str(FLARE_FUNCTIONS);
    let inputs = [("POSITION0", "feed_place"), ("COLOR0", "feed_color"), ("TEXCOORD0", "feed_uv")];
    kit_vertex(sources, "lens_flare", &BlobFeed { buffer: true, functions: &functions, code: &code, inputs: &inputs, ..BlobFeed::default() })
}

fn halo2_flare(library: &Library, vertex: &BlobVertexShader) -> Result<TranslatedPass, String> {
    let role = Role::LensFlare;
    let (_, translation) = library.translate(role, &TRANSLATED_BINDINGS).map_err(|error| error.to_string())?;
    let (text, slots) = remap(&translation)?;
    if slots.len() != 1 {
        return Err(format!("{}: {} textures", role.name(), slots.len()));
    }
    let text = constants_from_stage(&text, &HALO2_FLARE_PLACES).map_err(|why| format!("{}: {why}", role.name()))?;
    let texture = |name: &str, place| TextureBinding { name: name.to_owned(), kind: TextureKind::D2, binding: texture_binding(place), sampler_slot: place };
    let mut interface = WgpuInterface {
        textures: vec![texture("map", 0), texture(COUNTS, 1)],
        samplers: vec![SamplerBinding { slot: 0, binding: sampler_binding(0) }],
        buffers: vec![StorageBinding { name: FEED_BUFFER.to_owned(), binding: 0 }],
        ..WgpuInterface::default()
    };
    // Registers that only matter to a corner in the world: they read 0.
    let registers = vertex.registers().len() as u32;
    if registers > 0 {
        interface.blocks[BlockLifetime::Draw as usize] = Some(UniformBlock { size: registers * 16, members: Vec::new() });
    }
    Ok(TranslatedPass {
        vertex: vertex.stage(0),
        fragment: Some(ShaderStage::wgsl(role.name(), text, "ps_main")),
        interface: Arc::new(interface),
        family: ConstantFamily::Dx9,
        scope: PassScope::Screen,
        unknown: Box::default(),
        registers: Box::default(),
        samplers: Box::default(),
    })
}

fn later_antenna(pass: &TranslatedPass) -> Result<TranslatedPass, String> {
    let inputs = [("POSITION0", "feed_place"), ("COLOR0", "feed_color"), ("TEXCOORD0", "feed_uv")];
    VertexFeed { code: CORNER_CODE, inputs: &inputs, ..VertexFeed::default() }.apply(pass)
}

/// `lens_flare` of Halo 3 and later. The game draws one quad after the other
/// and gives each its center, turn and size; these corners have them already,
/// so the shader's own are the identity ([`flare_values`]). The tint's alpha and
/// the brightness multiply each other: the brightness has both.
fn later_flare(pass: &TranslatedPass, game: GameId) -> Result<TranslatedPass, String> {
    // Reach's `default_vs` gives y the corner's x and x its y.
    let place = if game == GameId::HaloReach { "feed_place.yxzw" } else { "feed_place" };
    let modulation = "vec4(feed_tint.x, feed_tint.w, feed_color.w, 0.0)";
    let tint = "vec4(feed_color.xyz, 1.0)";
    let legacy =
        format!("vec4((feed_kind & {}u) == {}u ? 1.0 : 0.0)", QuadRecord::SIDEWAYS | QuadRecord::SIDEWAYS_GREEN, QuadRecord::SIDEWAYS);
    let feed = VertexFeed {
        textures: &[COUNTS],
        functions: FLARE_FUNCTIONS,
        code: &flare_code(),
        inputs: &[("POSITION0", place), ("TEXCOORD0", "feed_uv")],
        registers: &[],
        constants: &[
            ("modulation_factor", modulation),
            ("modulationFactor", modulation),
            ("tint_color", tint),
            ("tintColor", tint),
            // Halo 3 alone asks; ODST always draws that way.
            ("legacy_h3_flares", legacy.as_str()),
        ],
    };
    feed.apply(pass)
}

/// The constants of [`later_flare`] that are the same for every quad, by the
/// names `pass` has. The others (the offset's bounds, the mirror) are 0. The
/// exposure is the view's own.
fn flare_values(pass: &TranslatedPass) -> Vec<(&'static str, [f32; 4])> {
    let known = [
        ("flare_scale", [1.0; 4]),
        ("flareScale", [1.0; 4]),
        ("transformed_axes", [1.0, 0.0, 0.0, 1.0]),
        ("transformedAxes", [1.0, 0.0, 0.0, 1.0]),
        ("ps_postprocess_scale", [1.0; 4]),
        ("scale", [1.0; 4]),
        ("ps_scale", [1.0; 4]),
    ];
    let set = |name: &str| {
        pass.interface.members().any(|(lifetime, member)| member.name == name && matches!(lifetime, BlockLifetime::Material | BlockLifetime::Draw))
    };
    known.into_iter().filter(|(name, _)| set(name)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_shade::hlsl::emit::Stage;
    use blam_shade::hlsl::naga_check::naga_check;
    use blam_sim::effects::lens_flares::{FlareReflection, FlareRules};
    use blam_sim::render::render_view::look_along;
    use crate::gpu_particle::particle_emitter_gpu_halo4::tests::Bench;
    use crate::render_methods::render_method_submit::SortLayer;
    use std::mem::offset_of;

    /// Light volumes and the later games' antennas blend as `gen3_set_blend`
    /// under the widgets' depth state: additive keeps the target's alpha,
    /// alpha blend writes it, tested at or nearer, never written, no face
    /// culled. A dx9 antenna (Halo CE, Halo 2) lays source
    /// alpha over its inverse into color only, under the same depth state.
    #[test]
    fn volume_and_antenna_quads_take_the_widget_states() {
        let additive = quad_state(QuadLook::Widget(AlphaBlendMode::Additive), GameId::Halo3);
        let alpha = quad_state(QuadLook::Widget(AlphaBlendMode::AlphaBlend), GameId::Halo3);
        assert_eq!(additive.write_mask[0], wgpu::ColorWrites::COLOR.bits() as u8, "additive keeps the target's alpha");
        assert_eq!(alpha.write_mask[0], wgpu::ColorWrites::ALL.bits() as u8, "alpha blend writes it");
        let antenna = quad_state(QuadLook::Antenna, GameId::Halo2);
        for state in [&additive, &alpha, &antenna] {
            assert!(!state.depth_write);
            assert_eq!(state.depth_compare, CompareKey::new(wgpu::CompareFunction::GreaterEqual));
            assert_eq!(state.cull, CullKey::NONE);
        }
        let over = added(wgpu::BlendFactor::SrcAlpha, wgpu::BlendFactor::OneMinusSrcAlpha);
        assert_eq!(antenna.blend[0], both(over));
        assert_eq!(antenna.write_mask[0], wgpu::ColorWrites::COLOR.bits() as u8);
        assert_ne!(antenna.write_mask[0], alpha.write_mask[0], "the control: gen3's alpha blend writes alpha");
        let opaque = quad_state(QuadLook::Widget(AlphaBlendMode::Opaque), GameId::Halo3);
        assert!(!opaque.depth_write, "the widgets' state writes no depth, whatever the blend");
    }

    /// Halo 2's weather reads the records by these offsets.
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
            world_axes: None,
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
        let counts = FlareTexels { texels: [Some(19), Some(20)] };
        let halo2 = QuadRecord::flare(&sprite, &lens, counts);
        assert_eq!(halo2.kind, QuadRecord::HALO2_FLARE | QuadRecord::GROWS | QuadRecord::OUTER_ONLY);
        assert_eq!(halo2.uv, [0.0, 1.0, 1.0, 0.0]);
        assert_eq!(halo2.half, [2.0, -3.0]);
        assert_eq!(halo2.axis, [19.0, 20.0, 0.0]);
        assert_eq!(halo2.tint, [0.5, 0.5, 0.5, 6.0]);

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
            world_axes: None,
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

    /// A flare adds into color alone, never writes depth and culls nothing; its
    /// alpha weighs it in Halo CE and Halo 2, while the later games' shader has
    /// done so. The depth hides it only when it says so (Halo 2's `occluded by
    /// solid objects`).
    #[test]
    fn flare_quads_add_into_color_and_test_depth_when_asked() {
        let flare = |depth_tested, game| quad_state(QuadLook::Flare { depth_tested }, game);
        let (open, tested, later) = (flare(false, GameId::Halo2), flare(true, GameId::Halo2), flare(false, GameId::HaloReach));
        assert_eq!(open.depth_compare, CompareKey::new(wgpu::CompareFunction::Always));
        assert_eq!(tested.depth_compare, CompareKey::new(wgpu::CompareFunction::GreaterEqual));
        for (state, source) in [(&open, wgpu::BlendFactor::SrcAlpha), (&tested, wgpu::BlendFactor::SrcAlpha), (&later, wgpu::BlendFactor::One)] {
            assert_eq!(state.blend[0], both(added(source, wgpu::BlendFactor::One)));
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
        let registers = |second| {
            let look = QuadLook::Halo1 { blend: FramebufferBlend::AlphaBlend, nonlinear_tint: false, second: Some(second), fades: FadeMode::None };
            halo1_registers(look, &camera(&CameraRules::HALO1), None, 0.0)
        };
        let row = |second, register| registers(second).into_iter().find(|(first, _)| *first == register).map(|(_, rows)| rows);
        let zsprite = row(Anchor::Zsprite, 18).expect("C_ZSPRITE_PARAMS");
        assert_eq!(zsprite[0][3], CameraRules::HALO1.near + 0.01);
        assert_eq!(zsprite[1], clip_rows(&camera(&CameraRules::HALO1))[3], "the camera's plane");
        assert_eq!(row(Anchor::WithScreenSpace, 18), None, "the control");
    }

    /// Halo CE's sprite groups: tested at or nearer, never written, no face
    /// culled, color only; `add` adds one to one, and a light volume adds or
    /// lays itself over by its `additive` flag.
    #[test]
    fn the_sprite_state_is_the_group_state() {
        let sprite = |blend| quad_state(QuadLook::Halo1 { blend, nonlinear_tint: false, second: None, fades: FadeMode::None }, GameId::HaloCe);
        let add = sprite(FramebufferBlend::Add);
        assert_eq!(add.depth_compare, CompareKey::new(wgpu::CompareFunction::GreaterEqual));
        assert!(!add.depth_write);
        assert_eq!(add.cull, CullKey::NONE);
        assert_eq!(add.write_mask[0], wgpu::ColorWrites::COLOR.bits() as u8);
        assert_eq!(add.blend[0], both(added(wgpu::BlendFactor::One, wgpu::BlendFactor::One)));
        assert_ne!(add.blend, sprite(FramebufferBlend::AlphaBlend).blend, "the control: another blend");
        let additive = quad_state(QuadLook::Halo1Plain { additive: true }, GameId::HaloCe);
        let over = quad_state(QuadLook::Halo1Plain { additive: false }, GameId::HaloCe);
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
            world_axes: None,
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
        assert_eq!(quad.tint, [0.75, 0.75, 0.75, 6.0]);
        assert_eq!(quad.kind & QuadRecord::HALO2_FLARE, QuadRecord::HALO2_FLARE);
        let dark = QuadRecord::flare(&FlareSprite { alpha: 0.0, ..sprite }, &lens, FlareTexels::UNTESTED);
        assert_eq!(dark.color[3], 0.0);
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

    fn camera(rules: &CameraRules) -> View {
        let (forward, up) = ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        View {
            view: look_along([0.0; 3], forward, up),
            projection: reversed_projection(1.0, 1.5, rules.near, rules.far),
            forward,
            ..View::default()
        }
    }

    fn near(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4)
    }

    /// Looking along x, right is -y and up is z. A turn goes clockwise, and the
    /// registration point is what lies on the center.
    #[test]
    fn a_sprites_corners_face_the_camera() {
        let axes = CameraAxes::of(&camera(&CameraRules::HALO1));
        let quad = QuadRecord {
            center: [10.0, 0.0, 0.0], half: [2.0, 1.0], uv: [0.0, 0.25, 0.5, 1.0], color: [0.5; 4], ..<QuadRecord as bytemuck::Zeroable>::zeroed()
        };
        let [left_bottom, right_bottom, left_top, right_top] = sprite_corners(&quad, &axes, FadeMode::WhenPerpendicular);
        for (corner, place, uv) in [
            (left_bottom, [10.0, 2.0, -1.0], [0.0, 1.0]),
            (right_bottom, [10.0, -2.0, -1.0], [0.5, 1.0]),
            (left_top, [10.0, 2.0, 1.0], [0.0, 0.25]),
            (right_top, [10.0, -2.0, 1.0], [0.5, 0.25]),
        ] {
            assert!(near(&corner.position, &place) && near(&corner.uv, &uv), "{corner:?}");
            assert_eq!(corner.fade, 1.0, "it faces the camera");
        }
        let turned = sprite_corners(&QuadRecord { rotation: std::f32::consts::FRAC_PI_2, ..quad }, &axes, FadeMode::None);
        assert!(near(&turned[2].position, &[10.0, -1.0, 2.0]), "left top goes to the right top: {:?}", turned[2]);
        let held = sprite_corners(&QuadRecord { registration: [-1.0, 1.0], ..quad }, &axes, FadeMode::None);
        assert!(near(&held[2].position, &quad.center), "{:?}", held[2]);
    }

    /// A sprite that lies in the view's direction is gone when it `fades when
    /// perpendicular`, and a streak has the color of either end.
    #[test]
    fn a_sprite_on_an_axis_fades_and_a_streak_has_two_ends() {
        let axes = CameraAxes::of(&camera(&CameraRules::HALO1));
        let quad = QuadRecord {
            center: [10.0, 0.0, 0.0], half: [1.0; 2], axis: [0.0, 0.0, 1.0], kind: QuadRecord::PERPENDICULAR, ..<QuadRecord as bytemuck::Zeroable>::zeroed()
        };
        let share = |fades| sprite_corners(&quad, &axes, fades)[0].fade;
        assert!(near(&[share(FadeMode::None), share(FadeMode::WhenPerpendicular), share(FadeMode::WhenParallel)], &[1.0, 0.0, 1.0]));
        let streak = QuadRecord { kind: QuadRecord::STREAK | QuadRecord::TWO_ENDS, color: [0.25; 4], tint: [0.75; 4], ..quad };
        let corners = sprite_corners(&streak, &axes, FadeMode::None);
        assert_eq!(corners.map(|corner| corner.color[0]), [0.25, 0.25, 0.75, 0.75]);
        assert!(corners[2].position[2] > corners[0].position[2], "its axis is up");
    }

    /// The corners of a flare are those of the same quad in the world, and one
    /// behind the camera covers nothing.
    #[test]
    fn a_flares_corners_are_the_projected_ones() {
        let view = camera(&CameraRules::HALO2);
        let axes = CameraAxes::of(&view);
        let quad = QuadRecord { center: [8.0, 1.0, -0.5], half: [0.5, 0.25], rotation: 0.3, ..<QuadRecord as bytemuck::Zeroable>::zeroed() };
        let flare = flare_corners(&quad, &axes);
        for (corner, world) in flare.corners.into_iter().zip(sprite_corners(&quad, &axes, FadeMode::None)) {
            let [x, y, _, w] = view.clip(world.position);
            assert!(near(&[flare.middle[0] + corner[0], flare.middle[1] + corner[1]], &[x / w, y / w]), "{corner:?}");
        }
        let behind = flare_corners(&QuadRecord { center: [-8.0, 0.0, 0.0], ..quad }, &axes);
        assert_eq!((behind.corners, behind.middle), ([[0.0; 4]; 4], OUTSIDE));
    }

    /// A flare in the world is spanned by the two ways its sprite gives, also
    /// where one of them is level.
    #[test]
    fn a_flare_in_the_world_is_spanned_by_its_axes() {
        let axes = CameraAxes::of(&camera(&CameraRules::HALO2));
        let sprite = FlareSprite {
            center: [8.0, 0.0, 0.0],
            extent: [3.0; 2],
            rotation: 0.7,
            world_axes: Some([[0.5, 0.0], [0.1, 0.25]]),
            color: [1.0; 3],
            alpha: 1.0,
            image: 0,
            highlight: None,
            tint: None,
            depth_tested: false,
            reflection: 0,
        };
        let lens = LensFlareDefinition::bare(&FlareRules::HALO4, vec![FlareReflection::bare()]);
        let quad = QuadRecord::flare(&sprite, &lens, FlareTexels::UNTESTED);
        assert_eq!(CORNERS.map(|corner| quad.offset_of(corner)), [[-0.6, -0.25], [0.4, -0.25], [-0.4, 0.25], [0.6, 0.25]]);
        let flare = flare_corners(&quad, &axes);
        assert_ne!(flare.middle, OUTSIDE);
        assert!(near(&flare.corners[3][..2], &[0.6 * axes.scale[0] / 8.0, 0.25 * axes.scale[1] / 8.0]), "{:?}", flare.corners[3]);
    }

    /// The corners belong to the view they were worked out for.
    #[test]
    fn another_view_gets_corners_of_its_own() {
        let mut list = QuadList::default();
        assert_eq!(list.storage(&View::default()).bytes.len(), 4 * size_of::<CornerRecord>(), "never empty");
        let sort = SortKey { layer: SortLayer::NORMAL, region: 0, z_sort: 0.0 };
        let quad = QuadRecord { center: [5.0, 0.0, 0.0], half: [1.0; 2], ..<QuadRecord as bytemuck::Zeroable>::zeroed() };
        list.push(QuadKey { look: QuadLook::Antenna, image: QuadImage(0), second: None }, sort, quad);
        let front = camera(&CameraRules::HALO1);
        let above = View { view: look_along([0.0; 3], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]), ..front };
        let [first, again, other] = [&front, &front, &above].map(|view| list.storage(view));
        assert_eq!(first.bytes, again.bytes);
        assert_ne!(first.bytes, other.bytes);
    }

    /// Every look of `game` with the kit's shaders: both stages are valid, no
    /// vertex stream is read, and the image is there under its name.
    fn assert_kit_looks(game: GameId, looks: &[QuadLook]) {
        let Some(bench) = Bench::of(game) else { return };
        let root = blam_tags::test_kits::game_kit_tags(game).and_then(|tags| Some(tags.parent()?.to_path_buf()));
        if game == GameId::Halo2 && !root.is_some_and(|root| root.join("halo2_tag_test.exe").is_file()) {
            eprintln!("{game}: skipped (no halo2_tag_test.exe)");
            return;
        }
        let white = TextureTable::constant(TextureKind::D2, [255; 4], SamplerState::LINEAR_CLAMP);
        bench.with(|build| {
            let mut shaders = QuadShaders::new(build);
            for &look in looks {
                let source = shaders.source(look, white.clone(), None);
                let source = source.unwrap_or_else(|| panic!("{game} {look:?}: {:?}", bench.tags.report().notes()));
                let pass = source.passes.pass(QUADS, VertexKind::World).expect("a pass");
                let interface = pass.interface.as_deref().expect("an interface");
                assert!(interface.attributes.is_empty() && interface.buffers.len() == 1, "{game} {look:?}");
                let counts = usize::from(matches!(look, QuadLook::Flare { .. }));
                let second = usize::from(matches!(look, QuadLook::Halo1 { second: Some(_), .. }));
                assert!(interface.textures.len() > counts + second, "{game} {look:?}: {:?}", interface.textures);
                let text = pass.vertex.source().text();
                naga_check(text, Stage::Vertex).unwrap_or_else(|why| panic!("{game} {look:?}: {why}\n{text}"));
                let fragment = pass.fragment.as_ref().expect("a pixel stage");
                let text = fragment.source().text();
                if fragment.entry() == "ps_main" {
                    naga::front::wgsl::parse_str(text).unwrap_or_else(|error| panic!("{game} {look:?}: {}", error.emit_to_string(text)));
                } else {
                    naga_check(text, Stage::Pixel).unwrap_or_else(|why| panic!("{game} {look:?}: {why}\n{text}"));
                }
                if game == GameId::HaloCe {
                    let block = source.registers.as_ref().expect("the registers of a draw");
                    let bank = block.members.iter().find(|member| member.name == VERTEX_BANK).expect("the vertex shader's");
                    let last = halo1_registers(look, &View::default(), None, 0.0).iter().map(|(first, rows)| first + rows.len() as u32).max();
                    assert!(last.is_some_and(|last| last <= bank.count), "{look:?}: {last:?} of {}", bank.count);
                }
            }
        });
    }

    #[test]
    fn halo_ces_quads_draw_with_the_kits_shaders() {
        let mut looks = vec![QuadLook::Flare { depth_tested: false }, QuadLook::Antenna, QuadLook::Halo1Plain { additive: true }];
        for second in [None, Some(Anchor::WithPrimary), Some(Anchor::WithScreenSpace), Some(Anchor::Zsprite)] {
            for (blend, _) in FramebufferBlend::NAMED {
                for nonlinear_tint in [false, true] {
                    looks.push(QuadLook::Halo1 { blend, nonlinear_tint, second, fades: FadeMode::None });
                }
            }
        }
        assert_kit_looks(GameId::HaloCe, &looks);
    }

    #[test]
    fn halo_2s_flares_and_antennas_draw_with_the_kits_shaders() {
        assert_kit_looks(GameId::Halo2, &[QuadLook::Flare { depth_tested: false }, QuadLook::Flare { depth_tested: true }, QuadLook::Antenna]);
    }

    #[test]
    fn later_flares_and_antennas_draw_with_the_kits_shaders() {
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            assert_kit_looks(game, &[QuadLook::Flare { depth_tested: false }, QuadLook::Widget(AlphaBlendMode::AlphaBlend)]);
        }
    }

    /// What the later games set for each reflection reaches the pixel stage with
    /// the quad, and the rest is the identity.
    #[test]
    fn a_later_flare_takes_its_constants_from_its_quad() {
        for (game, row, own) in [
            (GameId::Halo3, HALO3_LENS_FLARE, ["modulation_factor", "tint_color"]),
            (GameId::HaloReach, REACH_LENS_FLARE, ["modulation_factor", "tint_color"]),
            (GameId::Halo4, HALO4_LENS_FLARE, ["modulationFactor", "tintColor"]),
        ] {
            let Some(bench) = Bench::of(game) else { continue };
            bench.with(|build| {
                let pass = build.shaders.pass(&PassRequest::Engine { shader: row, case: 0 }).unwrap_or_else(|fault| panic!("{}", fault_text(&fault)));
                let fed = later_flare(&pass, game).unwrap_or_else(|why| panic!("{game}: {why}"));
                let has = |name: &str| fed.interface.members().any(|(_, member)| member.name == name);
                for name in own {
                    assert!(!has(name) && has(&format!("feed_unused_{name}")), "{game}: {name}");
                }
                assert!(flare_values(&fed).len() >= 2, "{game}: its size and its brightness");
            });
        }
    }
}
