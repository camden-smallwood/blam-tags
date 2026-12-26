//! Halo 2's passes over the picture, and the pixel shaders the user's kit holds
//! only in compiled form.
//!
//! Fog, bloom, weather plates and decals of Halo 2 have no shader source in the
//! kit: their Direct3D 11 blobs stand in its executables. `blam_shade::dxbc`
//! finds them by [`Role`] and writes them as WGSL. [`H2BlobMaterial`] draws one
//! behind the vertex shader the game binds for the pass, a `vertex_shader` tag of
//! the kit ([`kit_vertex`]).
//!
//! - **Bindings.** [`remap`] puts the shader's textures and samplers at the
//!   standard places and its one constant buffer into the draw's block. The
//!   registers of the vertex shader ([`BlobRows::register`]) stand in the same
//!   block, behind the pixel shader's rows and those of the feed.
//! - **Vertex side of a pass over the picture**
//!   (`rasterizer_fullscreen_pass_draw`, M `0x945310`): global vertex shader
//!   `24 + n`, which is `screen_<n>_stage` for a pass of `n` texture coordinates
//!   ([`screen_vertex`]). Its four vertices are the corners `c` in {0, 1}, with
//!   white as their color, and each texture coordinate is an affine function of
//!   the corner, `a c.x + b c.y + k` ([`ScreenCoord`]): the corner itself, half a
//!   texel beside it, or a constant (the fog's scale and offset of the depth).
//! - **Draws.** The passes of a feature are the parts of one [`BlobQuad`]. It
//!   stands in the scene, and only the stages the quad makes list it.
//!
//! ## Bloom
//!
//! [`Halo2Bloom`] is `rasterizer_postprocess_scene` (M `0x90CCA0`), the same for
//! a level and a lone object: the threshold reads the picture into a surface of
//! 480 lines, two copies take it down to 240 and 120 lines, four blurs of four
//! taps go back and forth between two surfaces of 120 lines, and the composite
//! adds the last one to the picture. Before it stands render layer 17
//! (`SELFIBLOOMINATION`): shaders with a `bloom` layer write a mask into the
//! picture's alpha, which was cleared to 0, and the threshold takes that glow
//! too.
//!
//! ## Depth as a color
//!
//! The fog and the weather plates do not read the depth buffer. The game's
//! surface shaders write the distance over far less near (`0x801EE5`) as three
//! digits of base 256 into a second target, white where nothing is drawn. It is
//! bound for layers 1, 3 and 5 alone (`0x801E60`, `0x80213F`, `0xA90A10`), and
//! there beside the picture alone, so not in layer 1, which fills the texaccum
//! target (M `0x9222C0`): what is drawn later takes the fog of what lies behind
//! it. [`with_depth_digits`] binds it to those stages.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, LazyLock, Mutex, OnceLock, PoisonError};

use blam_shade::dxbc::container::{Checksum, stored_checksum};
use blam_shade::dxbc::scan::cached;
use blam_shade::dxbc::{Library, Role};
use blam_shade::engine_constants::ConstantFamily;
use blam_shade::interface::{
    BlockLifetime, SamplerBinding, StorageBinding, TRANSLATED_BINDINGS, TextureBinding, TextureKind, UniformBlock, WgpuInterface, remap,
    sampler_binding, texture_binding,
};
use blam_shade::shader_library::ShaderSources;
use blam_shade::stage::ShaderStage;
use blam_shade::translate::blob_vertex_halo2::{BlobFeed, BlobVertexShader};
use blam_sim::bitmaps::bitmap_images::{ImageTexels, MadeImage};
use blam_sim::render::render_view::View;
use blam_sim::render_methods::shader_files::TagShaderFiles;
use blam_sim::scenario::scenario_fog_halo2::{RENDER_GAMMA_AT_RESET, bloom_parameters, gamma};
use blam_sim::scenario::scenario_level_assembly::LevelAssembly;
use blam_sim::tag_files::Tags;
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::Aabb;

use crate::cache::texture_table::TextureTable;
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_render_targets::LDR_FORMAT;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, PassState, VertexLayoutId};
use crate::rasterizer::rasterizer_vertex_definitions::screen_quad_layout;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo2Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshPart};
use crate::render::render_patchy_fog_halo2::view_fog;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{
    ClearValues, Content, DrawOrder, DrawStage, PassFilter, Read, Select, StageDesc, StageView, TargetDesc, TargetRef, TargetSet,
};
use crate::render::render_studio::StudioInput;
use crate::render::render_view_features::H2Bloom;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_world::WorldRef;
use crate::render::views::game_views::{Halo2Game, Halo2View, Halo2ViewState};
use crate::render::views::render_player_view_halo2::entries::SELFIBLOOMINATION;
use crate::render_methods::material_build::fault_text;
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialPasses, MaterialTexture, ObjectRows, Pass, PassRef, PassRows, Sharing, StorageData, VertexKind,
    ViewVariant, next_revision,
};

// ---------------------------------------------------------------------------
// A pass over the picture: its vertex side

/// The texture coordinates a pass over the picture writes (`TEXCOORD0..7`).
const SCREEN_COORDS: usize = 8;

/// One texture coordinate of a pass over the picture: `a c.x + b c.y + k`, w 1,
/// for the corner `c` in {0, 1}.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ScreenCoord {
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub k: [f32; 3],
}

impl ScreenCoord {
    /// The corner itself (M `0x9459E0`).
    pub const fn screen() -> Self {
        Self { a: [1.0, 0.0, 0.0], b: [0.0, 1.0, 0.0], k: [0.0; 3] }
    }

    /// Half a texel of a surface beside the corner, as the game writes it (M
    /// `0x9457A0`).
    pub fn half_texel([width, height]: [u32; 2]) -> Self {
        Self { k: [0.5 / width.max(1) as f32, 0.5 / height.max(1) as f32, 0.0], ..Self::screen() }
    }

    /// The same half texel in our surfaces. The game's rows run from the top
    /// down, so its half row goes toward the bottom of the picture; ours begin
    /// at the bottom, and the same half row is -0.5 in v.
    pub fn half_texel_turned([width, height]: [u32; 2]) -> Self {
        Self { k: [0.5 / width.max(1) as f32, -0.5 / height.max(1) as f32, 0.0], ..Self::screen() }
    }

    /// The same value at every corner.
    pub const fn constant(k: [f32; 3]) -> Self {
        Self { a: [0.0; 3], b: [0.0; 3], k }
    }

    #[cfg(test)]
    pub(super) fn at(self, [x, y]: [f32; 2]) -> [f32; 3] {
        std::array::from_fn(|axis| self.a[axis] * x + self.b[axis] * y + self.k[axis])
    }
}

/// What the vertex stage of a pass over the picture reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScreenVertex {
    pub coords: [ScreenCoord; SCREEN_COORDS],
    /// Where the pass is tested against the depth buffer: 0 is the far plane.
    pub depth: f32,
}

impl Default for ScreenVertex {
    /// Every coordinate the corner itself, at the far plane.
    fn default() -> Self {
        Self { coords: [ScreenCoord::screen(); SCREEN_COORDS], depth: 0.0 }
    }
}

impl ScreenVertex {
    /// Three rows for each coordinate, then one with the depth.
    const ROWS: usize = SCREEN_COORDS * 3 + 1;
    #[cfg(test)]
    const BYTES: usize = Self::ROWS * 16;

    /// Rows `3 n`, `3 n + 1` and `3 n + 2` hold `a`, `b` and `k` of coordinate
    /// `n`, row 24 the depth.
    fn rows(&self) -> [[f32; 4]; Self::ROWS] {
        let mut rows = [[0.0; 4]; Self::ROWS];
        for (rows, coord) in rows.as_chunks_mut::<3>().0.iter_mut().zip(&self.coords) {
            for (row, [x, y, z]) in rows.iter_mut().zip([coord.a, coord.b, coord.k]) {
                *row = [x, y, z, 0.0];
            }
        }
        rows[Self::ROWS - 1][0] = self.depth;
        rows
    }
}

/// The corner as the vertices of `rasterizer_fullscreen_pass_draw` have it. The
/// game works the coordinates out on the CPU; here they are [`ScreenVertex::rows`].
/// Our rows run from the bottom of the picture up, so y grows with the corner.
const SCREEN_FEED: BlobFeed<'static> = BlobFeed {
    attributes: &[("POSITION0", 0)],
    rows: ScreenVertex::ROWS as u32,
    buffer: false,
    functions: "\
vec4 screen_coord(int n) {
    vec2 corner = mesh_POSITION0.xy;
    return vec4(feed_rows[n * 3].xyz * corner.x + feed_rows[n * 3 + 1].xyz * corner.y + feed_rows[n * 3 + 2].xyz, 1.0);
}
",
    code: "",
    inputs: &[
        ("POSITION0", "vec4(mesh_POSITION0.xy * 2.0 - 1.0, feed_rows[24].x, 1.0)"),
        ("COLOR0", "vec4(1.0)"),
        ("TEXCOORD0", "screen_coord(0)"),
        ("TEXCOORD1", "screen_coord(1)"),
        ("TEXCOORD2", "screen_coord(2)"),
        ("TEXCOORD3", "screen_coord(3)"),
        ("TEXCOORD4", "screen_coord(4)"),
        ("TEXCOORD5", "screen_coord(5)"),
        ("TEXCOORD6", "screen_coord(6)"),
    ],
    registers: &[],
};

/// The kit's vertex shader `name` of `rasterizer\vertex_shaders_dx9`, fed by
/// `feed`. An error names the tag.
pub fn kit_vertex(sources: &dyn ShaderSources, name: &str, feed: &BlobFeed<'_>) -> Result<BlobVertexShader, String> {
    BlobVertexShader::load(sources, &format!(r"rasterizer\vertex_shaders_dx9\{name}"), feed).map_err(|fault| fault_text(&fault))
}

/// The vertex shader of a pass over the picture with `coords` texture
/// coordinates, 0 to 7.
pub fn screen_vertex(sources: &dyn ShaderSources, coords: usize) -> Result<BlobVertexShader, String> {
    kit_vertex(sources, &format!("screen_{coords}_stage"), &SCREEN_FEED)
}

/// The state of a pass over the picture: every channel, no depth written,
/// nothing culled.
pub fn screen_state(blend: BlendKey, compare: wgpu::CompareFunction) -> PassState {
    PassState { depth_compare: CompareKey::new(compare), cull: CullKey::NONE, ..PassState::blended(blend) }
}

// ---------------------------------------------------------------------------
// A kit shader as a material

/// What stands before a kit pixel shader.
pub enum BlobVertex<'a> {
    /// The game's pass over the picture ([`screen_vertex`]). It is drawn on a
    /// [`BlobQuad`] and takes a [`ScreenVertex`] ([`BlobRows::screen`]).
    Screen(&'a BlobVertexShader),
    /// Any vertex shader of the kit ([`kit_vertex`]), for meshes of `layout`.
    Kit { shader: &'a BlobVertexShader, layout: VertexLayoutId },
}

/// Writes the values of one draw.
pub type BlobValues = Arc<dyn Fn(&DrawContext<'_>, &mut BlobRows<'_>) + Send + Sync>;
pub(super) type BlobStorage = Arc<dyn Fn(&DrawContext<'_>) -> StorageData + Send + Sync>;

/// How a kit pixel shader is drawn.
pub struct BlobRecipe<'a> {
    pub entry: EntryName,
    pub vertex: BlobVertex<'a>,
    pub state: PassState,
    pub blend_constant: Option<[f64; 4]>,
    /// The picture of each slot `t<n>` that the shader samples.
    pub texture: &'a dyn Fn(u32) -> MaterialTexture,
    /// The shader's own names of the constants `values` writes, by place.
    pub constants: &'a [&'a str],
    pub values: BlobValues,
}

/// One pixel shader of the kit's executables behind a vertex shader of its tags.
pub struct H2BlobMaterial {
    revision: u64,
    entry: EntryName,
    pass: PassRef,
    /// In binding order.
    textures: Vec<MaterialTexture>,
    texture_slots: Vec<u32>,
    blend_constant: Option<[f64; 4]>,
    /// Bytes of the draw's block, and how many of them are the pixel shader's.
    size: u32,
    pixel_bytes: usize,
    /// Rows of the vertex feed, and the registers behind them.
    feed_rows: usize,
    registers: Box<[u32]>,
    constants: Box<[ConstantPlace]>,
    values: BlobValues,
    storage: Option<BlobStorage>,
}

/// Where a constant stands in the pixel shader's rows.
#[derive(Debug, Clone, Copy)]
struct ConstantPlace {
    offset: usize,
    /// Floats in a row, and in the whole constant.
    columns: usize,
    floats: usize,
}

/// The block of one draw, to be filled. It starts as zeros.
pub struct BlobRows<'a> {
    constants: &'a [ConstantPlace],
    pixel: &'a mut [u8],
    vertex: &'a mut [u8],
    feed_rows: usize,
    registers: &'a [u32],
}

impl BlobRows<'_> {
    /// The floats of the recipe's constant `place`, each element of an array on
    /// a row of its own.
    pub fn constant(&mut self, place: usize, value: &[f32]) {
        let Some(at) = self.constants.get(place) else { return };
        for (i, value) in value.iter().take(at.floats).enumerate() {
            let byte = at.offset + 16 * (i / at.columns) + 4 * (i % at.columns);
            if let Some(bytes) = self.pixel.get_mut(byte..byte + 4) {
                bytes.copy_from_slice(&value.to_le_bytes());
            }
        }
    }

    /// Rows of the vertex shader's feed, from its row `first` on.
    pub fn vertex(&mut self, first: usize, rows: &[[f32; 4]]) {
        let Some(bytes) = self.vertex.get_mut(first * 16..) else { return };
        for (bytes, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(rows.as_flattened()) {
            *bytes = value.to_le_bytes();
        }
    }

    /// Registers of the vertex shader from `c<first>` on. One that the shader
    /// does not read is dropped.
    pub fn register(&mut self, first: u32, rows: &[[f32; 4]]) {
        for (register, row) in (first..).zip(rows) {
            if let Some(at) = self.registers.iter().position(|&known| known == register) {
                self.vertex(self.feed_rows + at, &[*row]);
            }
        }
    }

    /// What every vertex shader of the kit that draws in the world has of the
    /// view: the rows of its clip matrix in c0 to c3, and in c10 how depth
    /// follows from w, here for our reversed depth.
    pub fn view(&mut self, view: &View) {
        let clip = view.view_projection();
        self.register(0, &std::array::from_fn::<_, 4, _>(|row| std::array::from_fn(|column| clip[column][row])));
        self.register(10, &[depth_of_w(view)]);
    }

    /// The whole of [`BlobVertex::Screen`]'s part.
    pub fn screen(&mut self, vertex: &ScreenVertex) {
        self.vertex(0, &vertex.rows());
    }
}

/// `c[10]`: depth in clip space is `z + w * oPos.w`, for a view in perspective.
fn depth_of_w(view: &View) -> [f32; 4] {
    let projection = &view.projection;
    [0.0, 0.0, projection[3][2], projection[2][2] / projection[2][3]]
}

/// A translated pixel shader, the same for every material that draws it.
struct BlobShader {
    fragment: Arc<ShaderStage>,
    /// The slot `t<n>` of each texture, in binding order.
    slots: Vec<u32>,
    /// Rows of its constants that it reads, 0 for none.
    rows: u32,
    /// Name and place of each constant that is not a matrix.
    constants: Vec<(String, ConstantPlace)>,
}

/// Every shader translated so far, by role and the blob's own checksum: two
/// kits may hold different ones.
type BlobShaderCell = Arc<OnceLock<Result<Arc<BlobShader>, String>>>;
type BlobShaders = HashMap<(Role, Option<Checksum>), BlobShaderCell>;

impl BlobShader {
    fn of(library: &Library, role: Role) -> Result<Arc<Self>, String> {
        static TRANSLATED: LazyLock<Mutex<BlobShaders>> = LazyLock::new(Mutex::default);
        let key = (role, library.get(role).and_then(|found| stored_checksum(&found.bytes)));
        let cell = Arc::clone(TRANSLATED.lock().unwrap_or_else(PoisonError::into_inner).entry(key).or_default());
        cell.get_or_init(|| Self::translate(library, role).map(Arc::new).map_err(|why| format!("{}: {why}", role.name()))).clone()
    }

    fn translate(library: &Library, role: Role) -> Result<Self, String> {
        let (shader, translation) = library.translate(role, &TRANSLATED_BINDINGS).map_err(|error| error.to_string())?;
        if translation.entry != "ps_main" {
            return Err("not a pixel shader".to_owned());
        }
        let (text, slots) = remap(&translation)?;
        let rows = translation.constant_buffers.first().map_or(0, |buffer| buffer.rows);
        let variables = shader.reflection.constant_buffer_at(0).map(|buffer| buffer.variables.as_slice()).unwrap_or_default();
        let constants = variables.iter().filter(|variable| variable.class <= 1 && variable.rows <= 1).map(|variable| {
            let columns = usize::from(variable.columns.max(1));
            let place = ConstantPlace { offset: variable.offset as usize, columns, floats: columns * usize::from(variable.elements.max(1)) };
            (variable.name.clone(), place)
        });
        Ok(Self { fragment: ShaderStage::wgsl(role.name(), text, "ps_main"), slots, rows, constants: constants.collect() })
    }
}

impl H2BlobMaterial {
    pub(super) fn texture_index(&self, slot: u32) -> Option<u32> {
        self.texture_slots.iter().position(|&known| known == slot).map(|index| index as u32)
    }

    /// [`Self::library_of`] the kit that `cx` loads from.
    pub fn library(cx: &LoadCx<'_>) -> Option<Arc<Library>> {
        Self::library_of(cx.tags)
    }

    /// The shaders built into the kit's tools. Without `halo2_tag_test.exe` the
    /// user is told what is missing, once for everything that asks.
    pub fn library_of(tags: &Tags) -> Option<Arc<Library>> {
        let exe = tags.kit().kit_path("halo2_tag_test.exe").filter(|exe| exe.is_file());
        if exe.is_none() {
            tags.note("halo2_tag_test.exe is not beside the tags: Halo 2's fog, weather, decals, light volumes, liquids, contrails, lens flares, antennas, bloom, gamma, sun glow, shadow blur and alpha clears are drawn with its shaders and are left out");
        }
        exe.as_deref().and_then(Path::parent).map(cached)
    }

    /// The shader of `role`, drawn as `recipe` says. An error names the role.
    pub fn new(library: &Library, role: Role, recipe: BlobRecipe<'_>) -> Result<Arc<Self>, String> {
        Self::create(library, role, recipe, None)
    }

    pub(super) fn with_storage(library: &Library, role: Role, recipe: BlobRecipe<'_>, storage: BlobStorage) -> Result<Arc<Self>, String> {
        Self::create(library, role, recipe, Some(storage))
    }

    fn create(library: &Library, role: Role, recipe: BlobRecipe<'_>, storage: Option<BlobStorage>) -> Result<Arc<Self>, String> {
        let shader = BlobShader::of(library, role)?;
        let constants = recipe.constants.iter().map(|name| {
            let known = shader.constants.iter().find(|(known, _)| known == name);
            known.map(|(_, place)| *place).ok_or_else(|| format!("{}: it has no constant `{name}`", role.name()))
        });
        let constants = constants.collect::<Result<Box<[_]>, _>>()?;
        let (kit, layout) = match recipe.vertex {
            BlobVertex::Screen(kit) => (kit, screen_quad_layout().id()),
            BlobVertex::Kit { shader, layout } => (shader, layout),
        };
        let registers: Box<[u32]> = kit.registers().into();
        let size = (shader.rows + kit.feed_rows() + registers.len() as u32) * 16;
        let places = 0..shader.slots.len() as u32;
        let mut interface = WgpuInterface {
            textures: places
                .clone()
                .zip(&shader.slots)
                .map(|(k, slot)| TextureBinding { name: format!("t{slot}"), kind: TextureKind::D2, binding: texture_binding(k), sampler_slot: k })
                .collect(),
            samplers: places.map(|k| SamplerBinding { slot: k, binding: sampler_binding(k) }).collect(),
            attributes: kit.attributes().to_vec(),
            ..WgpuInterface::default()
        };
        if size > 0 {
            interface.blocks[BlockLifetime::Draw as usize] = Some(UniformBlock { size, members: Vec::new() });
        }
        if kit.reads_buffer() {
            interface.buffers.push(StorageBinding { name: "quads".to_owned(), binding: 0 });
        }
        let pass = Pass {
            vertex: kit.stage(shader.rows),
            fragment: Some(Arc::clone(&shader.fragment)),
            layout,
            interface: Some(Arc::new(interface)),
            state: recipe.state,
            rows: PassRows { family: ConstantFamily::Dx9, object: ObjectRows::None },
        };
        Ok(Arc::new(Self {
            revision: next_revision(),
            entry: recipe.entry,
            pass: Arc::new(pass),
            textures: shader.slots.iter().map(|slot| (recipe.texture)(*slot)).collect(),
            texture_slots: shader.slots.clone(),
            blend_constant: recipe.blend_constant,
            size,
            pixel_bytes: shader.rows as usize * 16,
            feed_rows: kit.feed_rows() as usize,
            registers,
            constants,
            values: recipe.values,
            storage,
        }))
    }
}

impl MaterialPasses for H2BlobMaterial {
    fn revision(&self) -> u64 {
        self.revision
    }

    fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        (entry == self.entry).then(|| Arc::clone(&self.pass))
    }

    fn facts(&self, _entry: EntryName) -> EntryFacts {
        EntryFacts { sharing: Sharing::Stage, animates: false, variant: ViewVariant::default(), copies_frame: None, instanced: false }
    }

    fn bind(&self, _entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        for (index, texture) in (0u32..).zip(&self.textures) {
            out.texture(index, texture, TextureKind::D2);
        }
        if let Some(constant) = self.blend_constant {
            out.blend_constant(constant);
        }
        if let Some(storage) = &self.storage {
            out.storage(0, &storage(draw));
        }
    }

    fn bind_draw(&self, _entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        if self.size == 0 {
            return;
        }
        out.block(BlockLifetime::Draw, self.size, &mut |bytes: &mut [u8]| {
            let (pixel, vertex) = bytes.split_at_mut(self.pixel_bytes.min(bytes.len()));
            let mut rows = BlobRows { constants: &self.constants, pixel, vertex, feed_rows: self.feed_rows, registers: &self.registers };
            (self.values)(draw, &mut rows);
        });
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        for texture in &self.textures {
            visit(texture, TextureKind::D2);
        }
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        visit(self.entry, VertexKind::World, &self.pass);
    }
}

// ---------------------------------------------------------------------------
// The quad

/// The picture's four corners in the scene, one part for each pass of a
/// feature. Every pass answers an entry of its own, and only the stages made
/// here list the quad.
#[derive(Debug)]
pub struct BlobQuad {
    slot: u32,
}

impl BlobQuad {
    /// `passes` take the layout [`screen_quad_layout`]. `layer`: the feature's.
    pub fn new(sink: &mut SceneSink, layer: Layer, passes: Vec<Arc<dyn MaterialPasses>>) -> Self {
        let parts = passes.into_iter().map(|passes| {
            let material = sink.material(MaterialEntry { passes, origin: None, wants_scope_camera: false });
            MeshPart::new(0, 6, material)
        });
        let parts = parts.collect();
        let corners: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let vertices: Vec<u8> = corners.as_flattened().iter().flat_map(|value| value.to_le_bytes()).collect();
        let bounds = Aabb { min: [0.0; 3], max: [1.0, 1.0, 0.0] };
        let mesh = sink.mesh(MeshDesc::new(screen_quad_layout(), vertices, vec![0u32, 1, 2, 2, 1, 3], parts, bounds));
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
        Self { slot }
    }

    /// The stage that draws the pass of `entry` into `targets`. `reads`: the
    /// frame's targets its material samples.
    pub fn stage(&self, id: StageId, entry: EntryName, view: &View, targets: TargetSet, reads: &[TargetRef]) -> StageDesc {
        self.stage_within(id, entry, view, None, targets, reads)
    }

    /// [`Self::stage`] into the rectangle `viewport` of its targets.
    pub fn stage_within(
        &self,
        id: StageId,
        entry: EntryName,
        view: &View,
        viewport: Option<[u32; 4]>,
        targets: TargetSet,
        reads: &[TargetRef],
    ) -> StageDesc {
        let mut visible = VisibleSet::default();
        visible.instances.push((self.slot, 1.0));
        let view = View { size: viewport.map_or(view.size, |[_, _, width, height]| [width, height]), ..*view };
        StageDesc {
            targets,
            reads: reads.iter().map(|&target| (target, Read::Material)).collect(),
            view: Some(Arc::new(StageView { view, visible: Some(visible), viewport })),
            ..StageDesc::draw(id, DrawStage { select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All }, entry, ..DrawStage::default() })
        }
    }
}

impl LayerOutput for BlobQuad {
    fn rebase(&mut self, at: SceneBase) {
        self.slot += at.instance;
    }
}

/// One color target, no depth.
pub(super) fn into_color(color: TargetRef) -> TargetSet {
    TargetSet { color: vec![color], depth: None, inputs: Vec::new() }
}

/// The picture with its depth.
pub(super) fn into_picture() -> TargetSet {
    TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() }
}

/// Whether a part of what is in view answers `entry`.
pub(super) fn in_view(world: WorldRef<'_>, visible: &VisibleSet, entry: EntryName, tags: DrawableTags) -> bool {
    let kinds = [VertexKind::World, VertexKind::Rigid, VertexKind::Skinned];
    visible.instances.iter().any(|&(slot, fade)| {
        let instance = world.instance(slot);
        if fade <= 0.0 || !instance.tags.intersects(tags) {
            return false;
        }
        let parts = &world.mesh(instance.mesh).desc.parts;
        let answers = |part: &MeshPart| {
            part.index_count != 0 && world.assets.materials.get(part.material.0 as usize).is_some_and(|material| {
                kinds.into_iter().any(|kind| material.passes.pass(entry, kind).is_some())
            })
        };
        let chosen = visible.parts_of(slot).map(|parts| parts.as_ref()).or_else(|| match &instance.parts {
            PartChoice::All => None,
            PartChoice::Some(parts) => Some(parts.as_ref()),
            PartChoice::None => Some(&[]),
        });
        match chosen {
            Some(chosen) => chosen.iter().filter_map(|part| parts.get(usize::from(*part))).any(answers),
            None => parts.iter().any(answers),
        }
    })
}

// ---------------------------------------------------------------------------
// Alpha clear

/// Alpha to 0 before the bloom layer.
const ALPHA_CLEAR: EntryName = EntryName("h2 bloom alpha clear");

/// The quad of the masked clear: its color stands in its vertices.
const CLEAR_FEED: BlobFeed<'static> = BlobFeed {
    attributes: &[("POSITION0", 0)],
    rows: 1,
    buffer: false,
    functions: "",
    code: "",
    inputs: &[
        ("POSITION0", "vec4(mesh_POSITION0.xy * 2.0 - 1.0, 0.0, 1.0)"),
        ("TEXCOORD0", "vec4(mesh_POSITION0.xy, 0.0, 1.0)"),
        ("COLOR0", "feed_rows[0]"),
    ],
    registers: &[],
};

/// The clear of single channels (H2 Sapien `0xA69110`, flags 2 to 16): Direct3D
/// clears only whole colors, so the game draws a quad with global vertex shader
/// 10, `lens_flare`, and the pixel shader that gives back the vertex color. This
/// one writes `alpha` into the picture's alpha and leaves its color, over a
/// [`BlobQuad`].
pub fn alpha_clear(library: &Library, sources: &dyn ShaderSources, entry: EntryName, alpha: f32) -> Result<Arc<H2BlobMaterial>, String> {
    let vertex = kit_vertex(sources, "lens_flare", &CLEAR_FEED)?;
    H2BlobMaterial::new(library, Role::VertexColor, BlobRecipe {
        entry,
        vertex: BlobVertex::Kit { shader: &vertex, layout: screen_quad_layout().id() },
        state: alpha_clear_state(),
        blend_constant: None,
        texture: &|_| depth_digits(),
        constants: &[],
        values: Arc::new(move |_: &DrawContext<'_>, out: &mut BlobRows<'_>| out.vertex(0, &[[1.0, 1.0, 1.0, alpha]])),
    })
}

/// Alpha only, not blended, no depth, nothing culled.
fn alpha_clear_state() -> PassState {
    PassState { write_mask: [wgpu::ColorWrites::ALPHA.bits() as u8, 0, 0, 0], ..screen_state(BlendKey::NONE, wgpu::CompareFunction::Always) }
}

// ---------------------------------------------------------------------------
// Depth as a color

const DEPTH_DIGITS: TargetRef = TargetRef::Frame(TargetId::DepthAsColor);

/// The distances along the camera's axis that the depth buffer holds as 1 and
/// as 0: the view's near and far plane.
pub(crate) fn view_planes(view: &View) -> [f32; 2] {
    let [a, b, c, d] = view.depth_to_distance();
    [(a + b) / (c + d), a / c]
}

/// The digits as the kit's shaders read them.
pub(super) fn depth_digits() -> MaterialTexture {
    MaterialTexture::frame(DEPTH_DIGITS, SamplerState::point_clamp())
}

pub(super) fn depth_digits_target() -> TargetDesc {
    TargetDesc::full(TargetId::DepthAsColor, TARGET_FORMAT)
}

/// Before the first of them: white, as far as the digits go (M `0x69E1E0`).
pub(super) fn depth_digits_clear() -> StageDesc {
    StageDesc {
        targets: TargetSet { color: vec![DEPTH_DIGITS], ..TargetSet::default() },
        clear: Some(ClearValues { color: Some([1.0; 4]), depth: None, stencil: None }),
        ..StageDesc::clear(StageId::DepthAsColor)
    }
}

/// `stage`, which draws render layer 3 or 5 onto the picture, with the digits
/// as its second target (M `0x9222C0`). What it draws cannot read them.
pub(crate) fn with_depth_digits(mut stage: StageDesc) -> StageDesc {
    stage.targets.color.push(DEPTH_DIGITS);
    stage.reads.retain(|(target, _)| *target != DEPTH_DIGITS);
    stage
}

// ---------------------------------------------------------------------------
// The gradient of the fog

/// `rasterizer\gradients.bitmap`'s ramp: `255 (1 - cos(pi i / 15)) / 2`.
const GRADIENT_RAMP: [u8; 16] = [0, 3, 11, 24, 42, 64, 88, 114, 141, 167, 191, 213, 231, 244, 252, 255];

/// `GLOBAL gradient separate`, the first picture of that bitmap: the ramp of u
/// in its color, of v in its alpha. Linear and clamped.
pub(super) fn gradient_texture(textures: &TextureTable) -> MaterialTexture {
    static GRADIENT: LazyLock<Arc<MadeImage>> = LazyLock::new(|| Arc::new(MadeImage::flat(16, 16, ImageTexels::Linear, gradient())));
    textures.made(&GRADIENT, SamplerState::LINEAR_CLAMP)
}

fn gradient() -> Vec<u8> {
    GRADIENT_RAMP.iter().flat_map(|&v| GRADIENT_RAMP.iter().flat_map(move |&u| [u, u, u, v])).collect()
}

// ---------------------------------------------------------------------------
// Bloom

/// The format of Halo 2's surfaces.
pub(super) const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

const BLOOM_THRESHOLD: EntryName = EntryName("h2 bloom threshold");
const BLOOM_COPIES: [EntryName; 2] = [EntryName("h2 bloom copy 1"), EntryName("h2 bloom copy 2")];
const BLOOM_BLURS: [EntryName; 4] =
    [EntryName("h2 bloom blur 1"), EntryName("h2 bloom blur 2"), EntryName("h2 bloom blur 3"), EntryName("h2 bloom blur 4")];
const BLOOM_COMPOSITE: EntryName = EntryName("h2 bloom composite");
const BLOOM_SOURCES: DrawableTags = DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE)
    .union(DrawableTags::OBJECT).union(DrawableTags::SHIELD).union(DrawableTags::DECORATOR);

/// Lines of the surfaces: the threshold's, the first copy's, and the two the
/// blurs go between.
const LINES: [u32; 3] = [480, 240, 120];

/// What a pass of the chain does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BloomStep {
    Threshold,
    Copy,
    /// With its number: each blur reaches farther than the one before.
    Blur(i32),
    Composite,
}

/// A pass of the chain: the surface it samples and the one it draws into.
struct BloomPass {
    id: StageId,
    entry: EntryName,
    step: BloomStep,
    from: TargetRef,
    to: TargetRef,
}

/// The chain in drawing order.
fn bloom_passes() -> [BloomPass; 8] {
    let [full, half, small, scratch] =
        [TargetId::BloomFull, TargetId::BloomHalf, TargetId::BloomSmall, TargetId::BloomSmallScratch].map(TargetRef::Frame);
    let pass = |id, entry, step, from, to| BloomPass { id, entry, step, from, to };
    [
        pass(StageId::BloomThreshold, BLOOM_THRESHOLD, BloomStep::Threshold, TargetRef::Ldr, full),
        pass(StageId::BloomDown, BLOOM_COPIES[0], BloomStep::Copy, full, half),
        pass(StageId::BloomDown, BLOOM_COPIES[1], BloomStep::Copy, half, small),
        pass(StageId::BloomBlurAcross, BLOOM_BLURS[0], BloomStep::Blur(0), small, scratch),
        pass(StageId::BloomBlurDown, BLOOM_BLURS[1], BloomStep::Blur(1), scratch, small),
        pass(StageId::BloomBlurAcross, BLOOM_BLURS[2], BloomStep::Blur(2), small, scratch),
        pass(StageId::BloomBlurDown, BLOOM_BLURS[3], BloomStep::Blur(3), scratch, small),
        pass(StageId::BloomAdd, BLOOM_COMPOSITE, BloomStep::Composite, small, TargetRef::Ldr),
    ]
}

/// A bloom surface of `lines` lines, as wide for its height as the picture
/// (`rasterizer_targets_allocate`, M `0x9464F0`), the width cut to a whole
/// number.
fn bloom_size([width, height]: [u32; 2], lines: u32) -> [u32; 2] {
    let width = u64::from(lines) * u64::from(width) / u64::from(height.max(1));
    [(width as u32).max(1), lines]
}

/// The threshold's `constants`, `(F, 0, 0.125, threshold)`, and `tex_size`, how
/// far its taps stand apart: a quarter of the texels of a picture of this
/// `size` that one texel of the smallest surface covers.
fn threshold_constants(bloom: &H2Bloom, size: [u32; 2]) -> ([f32; 4], [f32; 2]) {
    let small = bloom_size(size, LINES[2]);
    let offset = |side: u32, small: u32| (side / small.max(1)) as f32 * 0.25 / side.max(1) as f32;
    ([bloom.intensity[1], 0.0, 0.125, bloom.threshold], [offset(size[0], small[0]), offset(size[1], small[1])])
}

/// The composite's `brightness` and `bloom_alpha_flag`.
fn composite_constants(bloom: &H2Bloom) -> ([f32; 4], [f32; 1]) {
    let [brightness, mask] = bloom.intensity;
    let [r, g, b] = bloom.tint.map(|tint| tint * brightness);
    ([r, g, b, 1.0], [mask])
}

/// Four taps of blur `pass` on a surface of this `size`
/// (`rasterizer_blur_target`, M `0x938F30`, mode 1): `(x, y, color weight, alpha
/// weight)`, half a texel out and a quarter farther with each pass. The color is
/// the mean of the taps, the alpha 1.4 times it.
fn blur_kernel([width, height]: [u32; 2], pass: i32) -> [[f32; 4]; 4] {
    let scale = 0.5 * 1.25f32.powi(pass);
    let (dx, dy) = (scale / width.max(1) as f32, scale / height.max(1) as f32);
    [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]].map(|[x, y]: [f32; 2]| [x * dx, y * dy, 0.25, 0.7])
}

/// The threshold and the composite are drawn by
/// `rasterizer_fullscreen_pass_to_target` (M `0x944F70`) with the picture's
/// bounds, whatever the size of their target, and read half a texel of the
/// picture beside the corner. The copies (M `0x90C150`) and the blurs (M
/// `0x945140`) read at the corner itself.
fn beside_the_corner(size: [u32; 2]) -> ScreenVertex {
    let mut vertex = ScreenVertex::default();
    vertex.coords[0] = ScreenCoord::half_texel_turned(size);
    vertex
}

fn bloom_of(draw: &DrawContext<'_>) -> H2Bloom {
    draw.frame.game.halo2().map(|view| view.bloom).unwrap_or_default()
}

impl BloomStep {
    fn role(self) -> Role {
        match self {
            Self::Threshold => Role::BloomThreshold,
            Self::Copy => Role::ScreenCopy,
            Self::Blur(_) => Role::BloomBlur4,
            Self::Composite => Role::BloomComposite,
        }
    }

    fn state(self) -> PassState {
        match self {
            Self::Threshold | Self::Copy | Self::Blur(_) => screen_state(BlendKey::NONE, wgpu::CompareFunction::Always),
            Self::Composite => composite_state(),
        }
    }

    fn constants(self) -> &'static [&'static str] {
        match self {
            Self::Threshold => &["constants", "tex_size"],
            Self::Copy => &[],
            Self::Blur(_) => &["filter_kernel"],
            Self::Composite => &["brightness", "bloom_alpha_flag"],
        }
    }

    /// The constants in the order of [`Self::constants`], and the vertex side.
    fn values(self) -> BlobValues {
        match self {
            Self::Threshold => Arc::new(|draw: &DrawContext<'_>, out: &mut BlobRows<'_>| {
                let (constants, taps) = threshold_constants(&bloom_of(draw), draw.view.size);
                out.constant(0, &constants);
                out.constant(1, &taps);
                out.screen(&beside_the_corner(draw.view.size));
            }),
            Self::Copy => Arc::new(|_: &DrawContext<'_>, out: &mut BlobRows<'_>| out.screen(&ScreenVertex::default())),
            Self::Blur(pass) => Arc::new(move |draw: &DrawContext<'_>, out: &mut BlobRows<'_>| {
                out.constant(0, blur_kernel(bloom_size(draw.view.size, LINES[2]), pass).as_flattened());
                out.screen(&ScreenVertex::default());
            }),
            Self::Composite => Arc::new(|draw: &DrawContext<'_>, out: &mut BlobRows<'_>| {
                let (brightness, mask) = composite_constants(&bloom_of(draw));
                out.constant(0, &brightness);
                out.constant(1, &mask);
                out.screen(&beside_the_corner(draw.view.size));
            }),
        }
    }
}

/// `target + source (1 - target)` into the color; the picture's alpha stays.
fn composite_state() -> PassState {
    let component =
        wgpu::BlendComponent { src_factor: wgpu::BlendFactor::OneMinusDst, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
    let blend = BlendKey::new(Some(wgpu::BlendState { color: component, alpha: component }));
    PassState { write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4], ..screen_state(blend, wgpu::CompareFunction::Always) }
}

const GAMMA: EntryName = EntryName("h2 gamma");

/// The picture as the gamma pass reads it.
const GAMMA_SOURCE: TargetRef = TargetRef::Frame(TargetId::GammaSource);

/// The gamma `rasterizer_gamma_brightness_pass` draws with (H2 Sapien
/// `0xAA2D90`): below 0.1 it is 1 (`0xAA2F25`).
fn pass_gamma(gamma: f32) -> f32 {
    if gamma < 0.1 { 1.0 } else { gamma }
}

/// The gamma pass's `gamma_bright`: the display's gamma plus the view's less 1,
/// and the display's brightness (H2 Sapien `0xAA2F2D`, `0xAA2F37`). A
/// preview's display has gamma 1 and brightness 0.
fn gamma_constants(gamma: f32) -> [f32; 2] {
    [1.0 + (pass_gamma(gamma) - 1.0), 0.0]
}

/// The gamma pass: the picture read whole, point sampled, and written back.
fn gamma_material(library: &Library, sources: &dyn ShaderSources) -> Result<Arc<dyn MaterialPasses>, String> {
    let vertex = screen_vertex(sources, 1)?;
    let recipe = BlobRecipe {
        entry: GAMMA,
        vertex: BlobVertex::Screen(&vertex),
        state: screen_state(BlendKey::NONE, wgpu::CompareFunction::Always),
        blend_constant: None,
        texture: &|_| MaterialTexture::frame(GAMMA_SOURCE, SamplerState::point_clamp()),
        constants: &["gamma_bright"],
        values: Arc::new(|draw: &DrawContext<'_>, out: &mut BlobRows<'_>| {
            out.constant(0, &gamma_constants(bloom_of(draw).gamma));
            out.screen(&ScreenVertex::default());
        }),
    };
    let pass: Arc<dyn MaterialPasses> = H2BlobMaterial::new(library, Role::ScreenGamma, recipe)?;
    Ok(pass)
}

/// Halo 2's bloom of a level or a lone object, with the layer that feeds it,
/// and the gamma pass at the end of the frame.
///
/// [`H2Bloom`] of the view: `threshold`, `intensity` = the composite's
/// brightness and 1 while something of layer 17 is in view, `tint` =
/// white, `passes` = the blurs, `gamma` = the fog's override of it.
pub struct Halo2Bloom {
    quad: BlobQuad,
    /// `None`: the kit has no gamma pass.
    gamma: Option<BlobQuad>,
    assembly: Option<Arc<LevelAssembly>>,
}

impl Halo2Bloom {
    /// `None`: the kit does not have every shader of the chain.
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(library) = H2BlobMaterial::library(cx) else { return Ok(None) };
        let sources = TagShaderFiles::new(cx.tags);
        match Self::materials(&library, &*sources) {
            Ok(passes) => {
                let gamma = match gamma_material(&library, &*sources) {
                    Ok(pass) => Some(BlobQuad::new(sink, Layer::Post, vec![pass])),
                    Err(why) => {
                        cx.note(format!("Halo 2's gamma pass is left out: {why}"));
                        None
                    }
                };
                Ok(Some(Self {
                    quad: BlobQuad::new(sink, Layer::Post, passes),
                    gamma,
                    assembly: cx.level.map(|level| Arc::clone(&level.assembly)),
                }))
            }
            Err(why) => {
                cx.note(format!("Halo 2's bloom is left out: {why}"));
                Ok(None)
            }
        }
    }

    fn materials(library: &Library, sources: &dyn ShaderSources) -> Result<Vec<Arc<dyn MaterialPasses>>, String> {
        let mut passes: Vec<Arc<dyn MaterialPasses>> = vec![alpha_clear(library, sources, ALPHA_CLEAR, 0.0)?];
        let vertex = screen_vertex(sources, 1)?;
        for BloomPass { entry, step, from, .. } in bloom_passes() {
            let recipe = BlobRecipe {
                entry,
                vertex: BlobVertex::Screen(&vertex),
                state: step.state(),
                blend_constant: None,
                texture: &|_| MaterialTexture::frame(from, SamplerState::LINEAR_CLAMP),
                constants: step.constants(),
                values: step.values(),
            };
            passes.push(H2BlobMaterial::new(library, step.role(), recipe)?);
        }
        Ok(passes)
    }

    /// The bloom layer goes behind the late patchy fog and before the flares
    /// (`0x801E60`): this feature is the last of the frame.
    fn layer_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        let clear = self.quad.stage(StageId::BloomSource, ALPHA_CLEAR, &cx.input.view, into_color(TargetRef::Ldr), &[]);
        out.push(Halo2Slot::PatchyFog, clear);
        let layer = DrawStage {
            select: Select { tags: BLOOM_SOURCES, pass: PassFilter::All },
            entry: SELFIBLOOMINATION,
            order: DrawOrder::BackToFront,
            ..DrawStage::default()
        };
        out.push(Halo2Slot::PatchyFog, StageDesc { targets: into_picture(), ..StageDesc::draw(StageId::BloomSource, layer) });
    }

    fn chain_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        for BloomPass { id, entry, from, to, .. } in bloom_passes() {
            let content = if to == TargetRef::Ldr { Content::Keep } else { Content::Overwrite };
            out.push(Halo2Slot::Bloom, StageDesc { content, ..self.quad.stage(id, entry, &cx.input.view, into_color(to), &[from]) });
        }
    }

    /// The gamma pass after the bloom, the sun and the screen effects (H2
    /// Sapien `0xA6B08F` in the frame's end, `gamma_brightness`). At gamma 1
    /// it gives back the picture it read, so it is left out then.
    fn gamma_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>, warm: bool) {
        let Some(quad) = &self.gamma else { return };
        if !warm && cx.game.halo2().is_none_or(|view| pass_gamma(view.bloom.gamma) == 1.0) {
            return;
        }
        out.push(Halo2Slot::Gamma, StageDesc::copy(StageId::Gamma, TargetRef::Ldr, GAMMA_SOURCE));
        let pass = quad.stage(StageId::Gamma, GAMMA, &cx.input.view, into_color(TargetRef::Ldr), &[GAMMA_SOURCE]);
        out.push(Halo2Slot::Gamma, StageDesc { content: Content::Keep, ..pass });
    }
}

/// The page of a lone object has a switch for it.
fn wanted(studio: Option<&StudioInput>) -> bool {
    studio.is_none_or(|studio| studio.switches.bloom)
}

impl FrameFeature<Halo2Game> for Halo2Bloom {
    fn view(&self, cx: &ViewContext<'_>, _state: &mut Halo2ViewState, out: &mut Halo2View) {
        // The fog's own record, or the same worked out again while fog is hidden.
        let own = if out.fog.render.is_none() { self.assembly.as_deref().and_then(|assembly| view_fog(cx, assembly)) } else { None };
        let fog = out.fog.render.as_deref().or(own.as_ref());
        let overridden = fog.map(|fog| fog.bloom).unwrap_or_default();
        let (threshold, brightness) = bloom_parameters(&overridden);
        let mask = cx.visible.is_some_and(|visible| {
            in_view(cx.world, &visible.set, SELFIBLOOMINATION, BLOOM_SOURCES)
        });
        out.bloom = H2Bloom {
            threshold,
            intensity: [brightness, f32::from(u8::from(mask))],
            tint: [1.0; 3],
            passes: BLOOM_BLURS.len() as u8,
            gamma: gamma(&overridden, RENDER_GAMMA_AT_RESET),
        };
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        let sized = |id, lines| TargetDesc::sized(id, TARGET_FORMAT, bloom_size(cx.input.view.size, lines));
        out.extend([
            sized(TargetId::BloomFull, LINES[0]),
            sized(TargetId::BloomHalf, LINES[1]),
            sized(TargetId::BloomSmall, LINES[2]),
            sized(TargetId::BloomSmallScratch, LINES[2]),
        ]);
        if self.gamma.is_some() {
            out.push(TargetDesc::full(TargetId::GammaSource, LDR_FORMAT));
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        if wanted(cx.input.studio.as_deref()) {
            if cx.game.halo2().is_some_and(|view| view.bloom.intensity[1] > 0.0) {
                self.layer_stages(cx, out);
            }
            self.chain_stages(cx, out);
        }
        self.gamma_stages(cx, out, false);
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        self.layer_stages(cx, out);
        self.chain_stages(cx, out);
        self.gamma_stages(cx, out, true);
    }
}

impl LayerOutput for Halo2Bloom {
    fn rebase(&mut self, at: SceneBase) {
        self.quad.rebase(at);
        if let Some(gamma) = &mut self.gamma {
            gamma.rebase(at);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_shade::stage::StageSource;
    use blam_sim::render::render_view::{look_along, reversed_projection};
    use blam_tags::game::GameId;

    fn validate(stage: &ShaderStage) {
        let StageSource::Wgsl(text) = stage.source() else { panic!("{}: WGSL", stage.label()) };
        let module = naga::front::wgsl::parse_str(text).unwrap_or_else(|error| panic!("{}\n{text}", error.emit_to_string(text)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|error| panic!("{}: {error:?}", stage.label()));
    }

    /// Three rows a coordinate, the depth last. The turned half texel moves u
    /// as the game's does and v the other way.
    #[test]
    fn the_vertex_side_is_affine_in_the_corner() {
        let mut vertex = ScreenVertex { depth: 0.25, ..ScreenVertex::default() };
        vertex.coords[1] = ScreenCoord::constant([2.0, 0.0, -0.5]);
        vertex.coords[2] = ScreenCoord::half_texel([100, 50]);
        vertex.coords[3] = ScreenCoord::half_texel_turned([100, 50]);
        let rows = vertex.rows();
        assert_eq!(rows[..3], [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0; 4]]);
        assert_eq!(rows[3..6], [[0.0; 4], [0.0; 4], [2.0, 0.0, -0.5, 0.0]]);
        assert_eq!((rows[8], rows[11]), ([0.005, 0.01, 0.0, 0.0], [0.005, -0.01, 0.0, 0.0]));
        assert_eq!((rows.len() * 16, rows[24][0]), (ScreenVertex::BYTES, 0.25));
    }

    /// The digits are cleared to white and stand beside the picture, where the
    /// stage cannot read them.
    #[test]
    fn the_depth_digits_are_the_second_target() {
        let clear = depth_digits_clear();
        assert_eq!(clear.targets.color, [DEPTH_DIGITS]);
        assert_eq!(clear.clear.and_then(|clear| clear.color), Some([1.0; 4]));
        let reads = vec![(DEPTH_DIGITS, Read::Material), (TargetRef::Frame(TargetId::TexAccum), Read::Material)];
        let stage = StageDesc { targets: into_picture(), reads, ..StageDesc::draw(StageId::Lightmap, DrawStage::default()) };
        let stage = with_depth_digits(stage);
        assert_eq!(stage.targets.color, [TargetRef::Ldr, DEPTH_DIGITS]);
        assert_eq!(stage.reads, [(TargetRef::Frame(TargetId::TexAccum), Read::Material)]);
    }

    /// Alpha alone and no depth test.
    #[test]
    fn an_alpha_clear_writes_alpha_only() {
        let state = alpha_clear_state();
        assert_eq!(state.write_mask, [wgpu::ColorWrites::ALPHA.bits() as u8, 0, 0, 0]);
        assert_eq!(state.depth_compare.function(), wgpu::CompareFunction::Always);
        assert!(!state.depth_write && state.blend[0].state().is_none());
    }

    /// The depth a vertex shader of the kit works out from w is the view's own.
    #[test]
    fn depth_follows_from_w() {
        for far in [None, Some(1024.0)] {
            let view = View { projection: reversed_projection(1.0, 1.5, 0.06, far), ..View::default() };
            let [_, _, z, w] = depth_of_w(&view);
            for distance in [0.06f32, 1.0, 300.0] {
                // A point straight ahead: view z is -distance, clip w the distance.
                let clip = view.projection[2][2] * -distance + view.projection[3][2];
                assert!((clip - (z + w * distance)).abs() < 1e-4, "{far:?} {distance}");
            }
        }
    }

    /// A constant's elements stand on rows of their own, and nothing is written
    /// past what it holds.
    #[test]
    fn constants_take_the_places_of_the_shader() {
        let constants = [ConstantPlace { offset: 16, columns: 3, floats: 6 }, ConstantPlace { offset: 4, columns: 1, floats: 1 }];
        let (mut pixel, mut vertex) = ([0u8; 48], [0u8; 64]);
        let mut rows = BlobRows { constants: &constants, pixel: &mut pixel, vertex: &mut vertex, feed_rows: 2, registers: &[7, 3] };
        rows.constant(0, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        rows.constant(1, &[9.0, 8.0]);
        rows.constant(2, &[5.0]);
        rows.vertex(1, &[[1.0, 2.0, 3.0, 4.0]]);
        rows.register(2, &[[9.0; 4], [6.0; 4], [9.0; 4]]);
        let floats = |bytes: &[u8]| bytes.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect::<Vec<_>>();
        assert_eq!(floats(&pixel), [0.0, 9.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0]);
        assert_eq!(floats(&vertex), [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 6.0, 6.0, 6.0, 6.0]);
    }

    #[test]
    fn a_view_knows_its_planes() {
        let forward = [1.0, 0.0, 0.0];
        let looking = look_along([3.0, 4.0, 5.0], forward, [0.0, 0.0, 1.0]);
        let projection = reversed_projection(1.0, 1.5, 0.06, Some(1024.0));
        let view = View { position: [3.0, 4.0, 5.0], view: looking, projection, forward, ..View::default() };
        let [near, far] = view_planes(&view);
        assert!((near - 0.06).abs() < 1e-3 && (far - 1024.0).abs() < 1.0, "{near} {far}");
    }

    /// The ramp runs with u in the color and with v in the alpha.
    #[test]
    fn the_gradient_holds_the_ramp() {
        let bytes = gradient();
        assert_eq!((bytes.len(), bytes[0], bytes[15 * 4], bytes[15 * 16 * 4 + 3], bytes[5 * 4 + 1]), (1024, 0, 255, 255, 64));
    }

    /// No pass samples what it draws into, each reads what the one before it
    /// wrote, and the last adds to the color of the picture.
    #[test]
    fn the_bloom_chain_ends_in_the_picture() {
        let passes = bloom_passes();
        assert!(passes.iter().all(|pass| pass.from != pass.to));
        assert!(passes.windows(2).all(|pair| pair[0].to == pair[1].from));
        assert_eq!((passes[0].from, passes[7].to), (TargetRef::Ldr, TargetRef::Ldr));
        assert_eq!(composite_state().write_mask[0], wgpu::ColorWrites::COLOR.bits() as u8);
        assert_eq!(LINES.map(|lines| bloom_size([1280, 720], lines)), [[853, 480], [426, 240], [213, 120]]);
    }

    /// The numbers of `rasterizer_postprocess_scene` without an override.
    #[test]
    fn the_bloom_constants_are_the_games() {
        let (threshold, brightness) = bloom_parameters(&Default::default());
        let bloom = H2Bloom { threshold, intensity: [brightness, 1.0], tint: [1.0; 3], passes: 4, gamma: 1.0 };
        let (constants, taps) = threshold_constants(&bloom, [1280, 720]);
        assert_eq!(constants, [1.0, 0.0, 0.125, 0.9]);
        // Six texels of the picture to one of 213 by 120.
        assert_eq!(taps, [6.0 * 0.25 / 1280.0, 6.0 * 0.25 / 720.0]);
        assert_eq!(composite_constants(&bloom), ([0.375, 0.375, 0.375, 1.0], [1.0]));
        assert_eq!(blur_kernel([200, 100], 0)[0], [-0.0025, -0.005, 0.25, 0.7]);
        assert!((blur_kernel([200, 100], 2)[3][0] - 0.0025 * 1.5625).abs() < 1e-7);
    }

    /// The gamma pass's constants (H2 Sapien `rasterizer_gamma_brightness_pass`
    /// 0xAA2D90) at a preview's display: the fog's gamma as it is, 1 for one
    /// under 0.1; at 1 the pass is left out. The override's own lerp is
    /// `scenario_fog_halo2::gamma`.
    #[test]
    fn the_gamma_pass_takes_the_fogs_gamma() {
        assert_eq!(gamma_constants(1.0), [1.0, 0.0]);
        assert_eq!(gamma_constants(1.5), [1.5, 0.0]);
        assert_eq!(gamma_constants(0.05), [1.0, 0.0]);
        assert_eq!(gamma_constants(H2Bloom::default().gamma), [1.0, 0.0], "a view the bloom has not seen");
        let overridden = blam_sim::scenario::scenario_fog_halo2::BloomOverride { amount: 0.5, gamma_power: 2.0, ..Default::default() };
        assert_eq!(gamma(&overridden, RENDER_GAMMA_AT_RESET), 1.5);
        assert_ne!(pass_gamma(gamma(&overridden, RENDER_GAMMA_AT_RESET)), 1.0, "drawn");
        assert_eq!(pass_gamma(gamma(&Default::default(), RENDER_GAMMA_AT_RESET)), 1.0, "control: no override, left out");
    }

    /// Every shader the passes over the picture use is found in the user's kit,
    /// takes the standard places and validates.
    #[test]
    fn the_kits_shaders_bind_and_validate() {
        let root = blam_tags::test_kits::game_kit_tags(GameId::Halo2).and_then(|tags| Some(tags.parent()?.to_path_buf()));
        let Some(root) = root.filter(|root| root.join("halo2_tag_test.exe").is_file()) else {
            eprintln!("the_kits_shaders_bind_and_validate: skipped (no Halo 2 kit executables)");
            return;
        };
        let library = cached(&root);
        let Some(kit) = blam_sim::tag_files::test_kits::kit(GameId::Halo2) else { return };
        let sources = TagShaderFiles::new(&kit.tags());
        let roles = [
            Role::FogAtmospheric,
            Role::FogSky,
            Role::FogPatchyLayersUnion,
            Role::FogPatchyLayersSeparate,
            Role::FogPatchyComposite,
            Role::FogPatchyCompositeLayerDepths,
            Role::WeatherRainSnow,
            Role::BloomThreshold,
            Role::ScreenCopy,
            Role::BloomBlur4,
            Role::BloomComposite,
            Role::ScreenGamma,
        ];
        assert_eq!(gamma_material(&library, &*sources).err(), None, "the gamma pass builds");
        for role in roles {
            let shader = BlobShader::of(&library, role).unwrap_or_else(|why| panic!("{why}"));
            validate(&shader.fragment);
            assert!(Arc::ptr_eq(&shader, &BlobShader::of(&library, role).expect("translated")), "translated once");
        }
        assert_eq!(Halo2Bloom::materials(&library, &*sources).map(|passes| passes.len()), Ok(9));
        let vertex = screen_vertex(&*sources, 1).unwrap_or_else(|why| panic!("{why}"));
        let recipe = BlobRecipe {
            entry: BLOOM_THRESHOLD,
            vertex: BlobVertex::Screen(&vertex),
            state: BloomStep::Threshold.state(),
            blend_constant: None,
            texture: &|_| depth_digits(),
            constants: &["no such constant"],
            values: BloomStep::Copy.values(),
        };
        assert!(H2BlobMaterial::new(&library, Role::BloomThreshold, recipe).is_err());
    }

    /// The kit's vertex shaders of the passes over the picture translate, stand
    /// in naga and hand on as many texture coordinates as their name says. The
    /// control: a shader the kit does not have is an error that names it.
    #[test]
    fn the_kits_screen_vertex_shaders_validate() {
        use blam_shade::hlsl::emit::Stage;
        use blam_shade::hlsl::naga_check::naga_check;

        let Some(kit) = blam_sim::tag_files::test_kits::kit(GameId::Halo2) else { return };
        let sources = TagShaderFiles::new(&kit.tags());
        let check = |shader: &BlobVertexShader| {
            for rows in [0, 3] {
                let stage = shader.stage(rows);
                let text = stage.source().text();
                naga_check(text, Stage::Vertex).unwrap_or_else(|why| panic!("{why}\n{text}"));
            }
            shader.stage(0).source().text().to_string()
        };
        for coords in 0..=7 {
            let shader = screen_vertex(&*sources, coords).unwrap_or_else(|why| panic!("{why}"));
            let text = check(&shader);
            assert_eq!(text.matches("= screen_coord(").count(), coords, "screen_{coords}_stage: {text}");
        }
        let text = check(&kit_vertex(&*sources, "lens_flare", &CLEAR_FEED).unwrap_or_else(|why| panic!("{why}")));
        assert!(text.contains("a_COLOR0 = feed_rows[0];") && text.contains("layout(location = 1) out vec4 v_COLOR0;"), "{text}");
        let missing = kit_vertex(&*sources, "no_such_shader", &CLEAR_FEED).expect_err("no such tag");
        assert!(missing.contains("no_such_shader"), "{missing}");
    }

    /// The bloom layer comes after the sorted transparents, the shields among
    /// them, and before the chain (`0x801E60`): alpha cleared on the screen
    /// quad, then the layer, then threshold, copies, blurs and the add onto the
    /// picture, in a row. The monitor's shaders have a bloom layer; the Chief's
    /// have none, so his page has the chain without the layer (the control).
    #[test]
    fn the_bloom_follows_the_shields() {
        use blam_sim::game::game_rules::GameRules;

        use crate::harness::world_shot::WorldShot;

        let tools = blam_tags::test_kits::game_kit_tags(GameId::Halo2).and_then(|tags| Some(tags.parent()?.join("halo2_tag_test.exe")));
        let chain = bloom_passes().map(|pass| pass.id);
        for (path, layer) in [(r"objects\characters\monitor\monitor", true), (r"objects\characters\masterchief\masterchief", false)] {
            let Some(mut shot) = WorldShot::object(GameId::Halo2, (b"bipd", path)) else { return };
            if !tools.as_ref().is_some_and(|exe| exe.is_file()) {
                eprintln!("the_bloom_follows_the_shields: skipped (no Halo 2 kit executables: no bloom chain)");
                return;
            }
            let input = shot.input(shot.opening_camera().view(GameRules::of(Some(GameId::Halo2)).camera, [320, 240]));
            let frame = shot.frame(&input);
            let ids: Vec<StageId> = frame.stages.stages.iter().map(|stage| stage.id).collect();
            let start = ids.iter().position(|&id| id == StageId::BloomThreshold).unwrap_or_else(|| panic!("{path}: no bloom chain in {ids:?}"));
            assert_eq!(ids[start..(start + chain.len()).min(ids.len())], chain[..], "{path}");
            let transparents = ids.iter().rposition(|&id| id == StageId::Transparents).unwrap_or_else(|| panic!("{path}: no transparents in {ids:?}"));
            let source: Vec<usize> = ids.iter().enumerate().filter(|(_, id)| **id == StageId::BloomSource).map(|(at, _)| at).collect();
            if layer {
                assert_eq!(source.len(), 2, "{path}: the alpha clear and the layer, {ids:?}");
                assert!(transparents < source[0] && source[0] + 1 == source[1] && source[1] < start, "{path}: {ids:?}");
            } else {
                assert!(source.is_empty(), "{path}: no bloom layer, {ids:?}");
            }
        }
    }

    /// The chain drawn by the kit's own programs on the monitor's page: its add
    /// (`target + source (1 - target)`) brightens pixels and darkens none. The
    /// control: the same frame without the chain.
    #[test]
    fn the_bloom_brightens_the_page_and_darkens_nothing() {
        use blam_sim::game::game_rules::GameRules;

        use crate::harness::world_shot::WorldShot;

        let path = r"objects\characters\monitor\monitor";
        let Some(mut shot) = WorldShot::object(GameId::Halo2, (b"bipd", path)) else { return };
        let tools = blam_tags::test_kits::game_kit_tags(GameId::Halo2).and_then(|tags| Some(tags.parent()?.join("halo2_tag_test.exe")));
        if !tools.is_some_and(|exe| exe.is_file()) {
            eprintln!("the_bloom_brightens_the_page_and_darkens_nothing: skipped (no Halo 2 kit executables: no bloom chain)");
            return;
        }
        let input = shot.input(shot.opening_camera().view(GameRules::of(Some(GameId::Halo2)).camera, [320, 240]));
        let chain = bloom_passes().map(|pass| pass.id);
        let bloomed = shot.draw(&input);
        assert!(bloomed.stats.errors.is_empty(), "{:?}", bloomed.stats.errors);
        assert!(bloomed.frame.stages.stages.iter().any(|stage| stage.id == StageId::BloomAdd), "the page draws its bloom");
        let plain = shot.draw_changed(&input, |frame| frame.stages.stages.retain(|stage| !chain.contains(&stage.id)));
        let (mut brighter, mut darker) = (0, 0);
        for (with, without) in bloomed.ldr.as_chunks::<4>().0.iter().zip(plain.ldr.as_chunks::<4>().0) {
            for channel in 0..3 {
                let step = i32::from(with[channel]) - i32::from(without[channel]);
                brighter += usize::from(step >= 4);
                darker += usize::from(step < -1);
            }
        }
        assert!(brighter > 100, "the bloom brightens {brighter} channels");
        assert_eq!(darker, 0, "the bloom darkens {darker} channels");
    }

    /// The kit's own gamma blob on the monitor's page: at the preview's gamma
    /// of 1 it gives back the picture it read (within a step: `exp2(log2)`),
    /// which is why the frame leaves it out then; the control, a gamma of 2,
    /// darkens the page, so the pass draws and its constant reaches it. The
    /// warm frame lays the pass whatever the gamma, and gives its stages.
    #[test]
    fn the_kit_gamma_pass_keeps_the_picture_at_rest() {
        use blam_sim::game::game_rules::GameRules;

        use crate::harness::world_shot::{Picture, WorldShot, graph_caps, new_view};
        use crate::render::views::render_view_frame::{GameView, ViewFrame};

        let path = r"objects\characters\monitor\monitor";
        let Some(mut shot) = WorldShot::object(GameId::Halo2, (b"bipd", path)) else { return };
        let tools = blam_tags::test_kits::game_kit_tags(GameId::Halo2).and_then(|tags| Some(tags.parent()?.join("halo2_tag_test.exe")));
        if !tools.is_some_and(|exe| exe.is_file()) {
            eprintln!("the_kit_gamma_pass_keeps_the_picture_at_rest: skipped (no Halo 2 kit executables: no gamma pass)");
            return;
        }
        let input = shot.input(shot.opening_camera().view(GameRules::of(Some(GameId::Halo2)).camera, [320, 240]));
        let gamma: Vec<StageDesc> = {
            let world = &shot.preview.world;
            let warm = world.warm_frame(&mut new_view(world), &input, &graph_caps(world, input.view.size)).expect("a warm frame");
            warm.frame.stages.stages.iter().filter(|stage| stage.id == StageId::Gamma).cloned().collect()
        };
        assert_eq!(gamma.len(), 2, "the copy and the pass");
        let plain = shot.draw(&input);
        assert!(plain.stats.errors.is_empty(), "{:?}", plain.stats.errors);
        assert!(plain.frame.stages.stages.iter().all(|stage| stage.id != StageId::Gamma), "at gamma 1 the pass is left out");
        let with_gamma = |value: f32| {
            let stages = gamma.clone();
            move |frame: &mut ViewFrame| {
                frame.stages.stages.extend(stages);
                if let GameView::Halo2(view) = &mut frame.game {
                    view.bloom.gamma = value;
                }
            }
        };
        let rest = shot.draw_changed(&input, with_gamma(1.0));
        assert!(rest.stats.errors.is_empty(), "{:?}", rest.stats.errors);
        let channels = |picture: &Picture| picture.ldr.as_chunks::<4>().0.iter().flat_map(|pixel| pixel[..3].to_vec()).collect::<Vec<u8>>();
        let (before, kept) = (channels(&plain), channels(&rest));
        let moved = before.iter().zip(&kept).filter(|(a, b)| a.abs_diff(**b) > 1).count();
        assert_eq!(moved, 0, "at gamma 1 the pass keeps the picture");
        let control = channels(&shot.draw_changed(&input, with_gamma(2.0)));
        let darker = before.iter().zip(&control).filter(|(a, b)| (64..=230).contains(*a) && b.saturating_add(8) <= **a).count();
        assert!(darker > 100, "control: a gamma of 2 darkens {darker} mid-tone channels");
    }
}
