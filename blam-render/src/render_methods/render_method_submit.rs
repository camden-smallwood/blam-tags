//! What a material is to the renderer: the passes it draws with and what they
//! bind.
//!
//! A material is something that can be drawn: a tag's shader
//! ([`Gen3Material`](crate::render_methods::gen3_material::Gen3Material),
//! [`Dx9Material`](crate::render_methods::dx9_material::Dx9Material)), one
//! shader of the engine or of our own
//! ([`ShaderPass`](crate::render_methods::shader_pass::ShaderPass)), or another
//! material with some answers changed
//! ([`Dressed`](crate::render_methods::dressed::Dressed)). None of them ever
//! changes: an edit makes another one with another [`revision`].
//!
//! What a pass reads comes in blocks by how long their values live
//! ([`BlockLifetime`](blam_shade::interface::BlockLifetime)). A material writes
//! the `Material` block and what only one draw knows, the `Draw` block. The
//! rows of the view and of the object are the executor's
//! ([`engine_rows`](crate::render_methods::engine_rows)), and so are the kept
//! copies of all of them.
//!
//! [`revision`]: MaterialPasses::revision

use std::any::Any;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};

use blam_shade::engine_constants::ConstantFamily;
use blam_shade::interface::{TextureKind, WgpuInterface};
use blam_shade::stage::ShaderStage;
use blam_sim::render::render_view::View;

use crate::cache::texture_cache::{TextureFault, TextureKey, TextureLevels, TextureSource};
use crate::rasterizer::rasterizer::{DeviceBound, Gpu};
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{PassState, VertexLayoutId};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_mesh::{MeshId, SortPlane};
use crate::render::render_stages::{CopyWhen, DrawOverrides, TargetRef};
use crate::render::render_world::WorldRef;
use crate::render::views::render_view_frame::ViewFrame;
use crate::render_methods::material_refresh::MaterialOrigin;

/// A material's index in
/// [`LevelAssets::materials`](crate::render::render_world::LevelAssets::materials).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MaterialId(pub u32);

/// What a stage asks a material to draw (`albedo`, `static_per_pixel`, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EntryName(pub &'static str);

/// A vertex type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VertexKind {
    World,
    Rigid,
    Skinned,
    /// A skinned mesh of Halo 4 or Halo 2 Anniversary while its face moves. The
    /// game chooses it for each object, mesh and frame, for every entry alike
    /// (Halo 4 Sapien 0x140C7B240, 0x140C7A060, drawn by 0x140C7CF10).
    SkinnedBlendshaped,
}

/// A pipeline's two stages, vertex layout and state. Made once and shared by
/// every material that asks for the same one
/// ([`PassStore`](crate::render_methods::material_build::PassStore)).
#[derive(Debug, PartialEq)]
pub struct Pass {
    pub vertex: Arc<ShaderStage>,
    pub fragment: Option<Arc<ShaderStage>>,
    pub layout: VertexLayoutId,
    /// `None`: our own WGSL with the plain layout (its textures come in
    /// binding order).
    pub interface: Option<Arc<WgpuInterface>>,
    pub state: PassState,
    pub rows: PassRows,
}

pub type PassRef = Arc<Pass>;

/// Which kept rows the pass reads besides its own blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PassRows {
    pub family: ConstantFamily,
    /// Whether it declares an Object block, and with how many nodes.
    pub object: ObjectRows,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ObjectRows {
    None,
    Rigid,
    Skinned,
}

/// How far what a material binds for an entry (textures, storage, `Material`
/// block, stencil reference, blend constant) is the same.
///
/// A value that an object function animates, or a clock with a phase for each
/// copy, makes the `Material` block [`Sharing::Object`]: it is kept by
/// (material, entry, instance) and written again when the object's values or,
/// with [`EntryFacts::animates`], the clock move. One material therefore serves
/// every object that shows the shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Sharing {
    /// All draws of the material in one stage: `bind` is called once for a run
    /// of them and must not read `draw.instance`, `draw.mesh` or `draw.part`.
    Stage,
    /// All draws of one instance.
    Object,
    /// Every draw.
    Draw,
}

/// How one entry of a material behaves, asked once with the pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EntryFacts {
    pub sharing: Sharing,
    /// The `Material` block depends on the clock: it is written each frame.
    /// Otherwise once.
    pub animates: bool,
    /// The View row's variant (fog off, a custom fog setting).
    pub variant: ViewVariant,
    /// The pass samples the picture as it stands just before it draws, and how
    /// often that copy is made. Halo 2 has three cases:
    ///
    /// - `GLOBAL particle distortion` (23): [`CopyWhen::EachDraw`]. The pass
    ///   set-up 0xA7E160 copies without a condition (0xA7D3D0), so a ripple
    ///   bends the ripples behind it too.
    /// - `GLOBAL active camo` (17): [`CopyWhen::EachGroup`], before each
    ///   camouflaged object (0x81F1B0) and each group of a hologram
    ///   (0x81F4E0).
    /// - `GLOBAL water refraction` (20): [`CopyWhen::Once`], at its first user
    ///   (0x811790), and only where the BSP has a water definition.
    pub copies_frame: Option<CopyWhen>,
    /// Instances may be merged into one instanced draw: our own WGSL that reads
    /// the instance record, never a translated pass.
    pub instanced: bool,
}

/// Index of a View row inside one stage view.
///
/// Halo 3 and ODST: 0 the view's fog, 1 no fog, 2 + n the custom setting n (a
/// setting that is not there falls to 0). Reach: 0 and 1. Halo 4 and Halo 2
/// Anniversary: 0 fog, 1 no fog.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ViewVariant(pub u16);

/// A transparent's sort layer: lower layers draw first. Halo 3 onwards
/// use `e_transparent_sort_layer` (Ares `render/render_transparents.h:14`:
/// 1 pre, 2 normal, 3 post); Halo 2's node layers are 0 to 3 (0x6BD3F0).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SortLayer(pub u8);

impl SortLayer {
    pub const PRE: SortLayer = SortLayer(1);
    pub const NORMAL: SortLayer = SortLayer(2);
    pub const POST: SortLayer = SortLayer(3);
}

/// What the material says about its place in the order of the transparents.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialSort {
    pub layer: SortLayer,
    /// World units, **positive is farther** (drawn earlier), in every game: the
    /// games add a shader's `sort bias` to the distance of its element
    /// (`add_element`'s `offset`, Ares `render_transparents.cpp:160`).
    pub offset: f32,
}

impl Default for MaterialSort {
    fn default() -> Self {
        Self { layer: SortLayer::NORMAL, offset: 0.0 }
    }
}

/// What one draw is.
#[derive(Clone, Copy)]
pub struct DrawContext<'a> {
    pub stage: StageId,
    /// The view the stage draws from (a shadow's light camera), not always
    /// `frame.view`.
    pub view: &'a View,
    pub world: WorldRef<'a>,
    /// Time, exposure, fog and lights of the frame.
    pub frame: &'a ViewFrame,
    /// The instance the draw's first record places.
    pub instance: u32,
    /// Every instance the draw places, in record order (instance `first + k`
    /// of the draw is `instances[k]`). Exactly one unless the entry is
    /// [`EntryFacts::instanced`].
    pub instances: &'a [u32],
    pub mesh: MeshId,
    pub part: u32,
    pub pass: &'a PassRef,
    /// The stage's. A material asks its [`role`](DrawOverrides::role) before
    /// its own answer for a texture the engine binds; what the list gives by
    /// name the executor lays over what the material bound.
    pub overrides: Option<&'a DrawOverrides>,
    pub effect: Option<&'a crate::effects::effect_feed::EffectStage>,
    pub effect_draw: Option<&'a crate::effects::effect_feed::EffectStageDraw>,
    /// The CE device's vertex constant bank and sampler state at this draw.
    /// There is no submitted state during warm-up or a size-only query.
    pub ce_carry: Option<&'a crate::render_methods::dx9_material::CeCarryState>,
}

/// Something that can be drawn. Immutable: no method changes it, no field is
/// behind a lock.
pub trait MaterialPasses: Any + Send + Sync {
    /// A number no other material of the process has ([`next_revision`]); what
    /// the executor keeps is filed under it.
    fn revision(&self) -> u64;

    /// The same answer for the material's life. `None`: the material is not in
    /// this entry, or does not know its name.
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef>;

    fn facts(&self, entry: EntryName) -> EntryFacts;

    /// Fixed frame inputs specific to this entry. A material can write a
    /// texture in one layer and sample it in another. Called on resolution,
    /// before deciding which attachments can be transient.
    fn frame_inputs(&self, _entry: EntryName, _visit: &mut dyn FnMut(TargetRef)) {}

    /// The view's textures this entry binds (`engine_rows::view_texture`),
    /// which are the frame's targets where the frame has them. Unlike
    /// [`Self::frame_inputs`], one counts as sampled only where the stage
    /// declares it.
    fn view_inputs(&self, _entry: EntryName, _visit: &mut dyn FnMut(blam_sim::render_methods::render_method_forms::ExternTexture)) {}

    /// Writes made by this pass to CE's carried state, before it draws.
    fn ce_carry_writes(&self, _entry: EntryName, _draw: &DrawContext<'_>) -> crate::render_methods::dx9_material::CeCarryWrites {
        crate::render_methods::dx9_material::CeCarryWrites::default()
    }

    /// A possible writer must keep its authored submission boundary.
    /// If false, `ce_carry_writes` must return no writes for every draw of this entry.
    fn may_write_ce_carry(&self, _entry: EntryName) -> bool {
        false
    }

    /// Whether this pass reads the carried vertex bank.
    fn reads_ce_vertex_bank(&self, _entry: EntryName) -> bool {
        false
    }

    /// Whether the entry's back-face culling is the view's own, which an object
    /// page's Render Backfaces turns off ([`DrawStage::back_faces`]). A cull
    /// the shader asks for itself (a two-sided pair, a `CCW` pass) is not.
    ///
    /// [`DrawStage::back_faces`]: crate::render::render_stages::DrawStage::back_faces
    fn culls_by_frame(&self, _entry: EntryName) -> bool {
        false
    }

    /// Whether the surface has two sides in its game and draws both even in a
    /// stage that culls for every material of it
    /// ([`DrawStage::state_override`]).
    ///
    /// [`DrawStage::state_override`]: crate::render::render_stages::DrawStage::state_override
    fn two_sided(&self) -> bool {
        false
    }

    /// Which bound sampler is CE hardware stage 0. Native passes use slot
    /// zero; translated passes can compact a later hardware slot into it.
    fn ce_stage0_sampler(&self, _entry: EntryName) -> Option<u32> {
        Some(0)
    }

    /// Writes textures, storage, the `Material` block and fixed state. Called
    /// when the scope of [`EntryFacts::sharing`] begins, for a kept block only
    /// if it is not kept.
    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>);

    /// The `Draw` block and what changes with every draw (scissor).
    fn bind_draw(&self, _entry: EntryName, _draw: &DrawContext<'_>, _out: &mut BindingWriter<'_>) {}

    /// True only if `bind_draw` emits nothing for this entry and pass, in any draw context.
    /// A pass without a `Draw` block can still emit state or refuse a draw.
    fn draw_callback_is_noop(&self, _entry: EntryName, _pass: &PassRef) -> bool {
        false
    }

    /// Index range of what lives now, for a stream written every frame
    /// (particles, strips, flares). `None`: the whole part.
    fn live_indices(&self, _entry: EntryName, _draw: &DrawContext<'_>) -> Option<Range<u32>> {
        None
    }

    /// Every image any entry may bind, animated frames too, for preloading.
    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind));

    /// The images `entry` binds: [`Self::images`], unless the material tells
    /// its entries' images apart. A material that answers for fewer entries
    /// than the one it wraps (a queue's [`Dressed`]) must, or a frame target
    /// of an entry it dropped counts as read by one it kept.
    ///
    /// [`Dressed`]: crate::render_methods::dressed::Dressed
    fn entry_images(&self, _entry: EntryName, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        self.images(visit);
    }

    /// Every pass, for preloading (`entry` and vertex kinds the material was
    /// built for).
    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef));

    fn sort(&self) -> MaterialSort {
        MaterialSort::default()
    }

    /// Where the element sorts in this view instead of its part's point (Halo
    /// 3's patchy fog, `queue_patchy_fog`): point and plane.
    fn view_sort(&self, _view: &View) -> Option<([f32; 3], SortPlane)> {
        None
    }
}

/// A number no material of the process had before.
pub fn next_revision() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// A texture a pass samples, in binding order (texture `i` at
/// [`texture_binding`](blam_shade::interface::texture_binding)`(i)`).
#[derive(Clone)]
pub struct MaterialTexture {
    pub key: TextureKey,
    pub sampler: SamplerState,
    /// Where its pixels come from, again after an eviction.
    pub source: Arc<dyn TextureSource>,
}

/// The name in a [`MaterialTexture::frame`] key. No tag path has angle
/// brackets, so no bitmap's key is ever one.
const FRAME_TARGET: &str = "<frame target>";

/// Every frame target by the key of its texture. A key does not say what it
/// was made of, so the way back is a table; its hash is already in the key.
static FRAME_TARGETS: LazyLock<HashMap<TextureKey, TargetRef>> = LazyLock::new(|| {
    [TargetRef::Hdr, TargetRef::Ldr, TargetRef::Depth]
        .into_iter()
        .chain(TargetId::ALL.iter().map(|&id| TargetRef::Frame(id)))
        .map(|target| (frame_target_key(target), target))
        .collect()
});

fn frame_target_key(target: TargetRef) -> TextureKey {
    TextureKey::of_made(FRAME_TARGET, u64::from(target.index()))
}

/// A frame target's stand-in source: the executor binds the target itself
/// and never loads it.
#[derive(Debug)]
struct FrameTargetSource;

impl TextureSource for FrameTargetSource {
    fn load(&self) -> Result<TextureLevels, TextureFault> {
        Err(TextureFault::Unreadable("a frame target is bound by the executor, not loaded".to_owned()))
    }

    fn bytes(&self) -> usize {
        0
    }
}

impl MaterialTexture {
    /// One of the frame's own targets sampled as this texture: the scene
    /// copy, the depth buffer, an albedo or normal target. The executor
    /// binds that target's texture for the stage being drawn; depth formats
    /// bind their depth aspect. Targets that cannot be filtered (depth,
    /// 32-bit float without `FLOAT32_FILTERABLE`) are bound unfilterable
    /// with a point sampler, whatever `sampler`'s filter. A stage must not
    /// sample a target it renders to, nor its depth target unless it is
    /// [`depth_read_only`](crate::render::render_stages::StageDesc::depth_read_only).
    pub fn frame(target: TargetRef, sampler: SamplerState) -> Self {
        Self { key: frame_target_key(target), sampler, source: Arc::new(FrameTargetSource) }
    }

    /// The frame target this texture names, if it is one.
    pub fn frame_target(&self) -> Option<TargetRef> {
        FRAME_TARGETS.get(&self.key).copied()
    }
}

impl std::fmt::Debug for MaterialTexture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MaterialTexture").field("key", &self.key).field("sampler", &self.sampler).finish()
    }
}

/// One storage buffer's contents, and the GPU buffer made from them the
/// first time a draw binds it (kept here, so a material's buffer uploads
/// once). A world outlives the device it first drew on when the host loses
/// its device and makes a new one, so the buffer is made again for each
/// device that draws ([`DeviceBound`]).
#[derive(Clone)]
pub struct StorageData {
    pub bytes: Arc<[u8]>,
    /// The size of a buffer that a shader fills; it has no [`Self::bytes`].
    filled: Option<u64>,
    gpu: Arc<DeviceBound<wgpu::Buffer>>,
}

impl std::fmt::Debug for StorageData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StorageData").field("bytes", &self.bytes.len()).field("uploaded", &self.gpu.is_made()).finish()
    }
}

impl StorageData {
    /// Identity shared by clones of this storage allocation. Only a key
    /// while the source is retained and for the current render device.
    pub(crate) fn allocation_id(&self) -> usize {
        Arc::as_ptr(&self.gpu) as usize
    }

    pub fn new(bytes: Arc<[u8]>) -> Self {
        Self { bytes, filled: None, gpu: Arc::default() }
    }

    /// A buffer of `size` bytes, whole words, that a compute shader fills. It
    /// is on the card alone, zero at first.
    pub(crate) fn filled_by_a_shader(size: u64) -> Self {
        Self { bytes: Arc::default(), filled: Some(size), gpu: Arc::default() }
    }

    pub(crate) fn is_filled_by_a_shader(&self) -> bool {
        self.filled.is_some()
    }

    /// The bytes as a storage buffer, padded to whole words (at least one):
    /// made on `gpu`'s device the first time that device asks.
    pub fn buffer(&self, gpu: &Gpu) -> Arc<wgpu::Buffer> {
        self.gpu.get_or_make(gpu, || {
            if let Some(size) = self.filled {
                return gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("shader-filled storage"),
                    size,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
            }
            // buffer_with_contents already pads partial words. Only the
            // zero-length case needs extra bytes to make a valid binding.
            let bytes = if self.bytes.is_empty() { &[0u8; 4][..] } else { &self.bytes };
            gpu.buffer_with_contents("material storage", bytes, wgpu::BufferUsages::STORAGE)
        })
    }
}

/// `materials[i]` of a world.
#[derive(Clone)]
pub struct MaterialEntry {
    pub passes: Arc<dyn MaterialPasses>,
    /// What an edit of that shader tag replaces it by. `None`: made of no tag.
    pub origin: Option<MaterialOrigin>,
    /// The shader has the flag `calculate Z camera` (Halo 3, ODST,
    /// Reach): while it is drawn, the stage that makes
    /// [`ExternTexture::ScopeCamera`](crate::render_methods::engine_rows::ExternTexture::ScopeCamera)
    /// runs, in ODST and Reach in the next frame.
    pub wants_scope_camera: bool,
}
