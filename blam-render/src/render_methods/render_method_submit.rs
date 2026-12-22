//! Materials and the passes they draw with. Phase 1 has only
//! [`PlainMaterial`](crate::render::render_plain::PlainMaterial);
//! each game implements [`MaterialPasses`] in Phase 2. Owned by B-2.
//!
//! Halo 3's object materials on the wgpu renderer (B-5,
//! docs/scenario-preview-build.md section 5): a render method's passes
//! translated by S-2's [`Halo3Shaders`] with the emitter's wgpu back end, and
//! everything they read, resolved as the GL preview resolves it for the same
//! material, so the GL preview stays the pixel oracle.
//!
//! What a material draws is the GL preview's rule (`gen3::materials::prepare`,
//! `compile_passes`): an opaque method with an `albedo` entry draws it into the
//! albedo targets, then its lit entry (the first of `static_sh`,
//! `static_per_vertex`, `default`, else `albedo`; `default` for a decal) into
//! the accumulation; a blended one draws only its lit entry, with its own
//! albedo (`maybe_calc_albedo`, S-2). Objects draw on the skinned vertex type,
//! as the GL preview draws every object part (`Gen3Sources::pass`,
//! `VERTEX_SKINNED`); the pose and the object's placement reach the vertex
//! stage through `Nodes`, never through the renderer's instance records.
//!
//! Three things the executor does not do for a translated pass are done here,
//! in the pass's own text and data, so nothing shared changes:
//!
//! - **The per-draw header.** The executor puts its 96-byte header
//!   ([`HEADER_BYTES`]) before a material's uniforms in one block. The
//!   translated block (`hlsl_Params`) is re-declared with three header
//!   members first ([`patch_stage`]); 96 is a multiple of 16, so every std140
//!   member moves by exactly 96 and [`Halo3Material::uniforms`] writes the
//!   block at the offsets the interface reports.
//! - **Clip space.** The translated stage writes Direct3D clip space from
//!   `View_Projection`. Every stage of the renderer turns y over (FrontFace
//!   `Cw`, finding 7), and depth is reversed; the fix-ups follow each write
//!   of `gl_Position`, so varyings computed from the clip position stay as
//!   the GL preview's (whose matrix the object view uploads unchanged).
//!
//! The lit passes read the albedo pass's targets (`albedo_texture`,
//! `normal_texture`) as the frame's targets 0 and 1
//! ([`MaterialTexture::frame`]). Every answer is per draw
//! ([`MaterialPasses::draw_uniforms`], [`MaterialPasses::draw_textures`]),
//! so one material serves every object drawing its render method: the
//! object view sets the GL preview's exact values once a frame
//! ([`Halo3Material::set_object`]); a level draw takes the view, the
//! instance's placement and its probe ([`Halo3Material::set_lights`]).

use crate::rasterizer::rasterizer_vertex_definitions::skinned_layout;
use crate::host::RenderLoader as _;
use blam_tags::math::color_math::{linear_to_srgb, srgb_to_linear};
use std::sync::Arc;
use crate::rasterizer::rasterizer::{DeviceBound, Gpu};

use crate::render::render_scene::Scene;
use crate::render::render_mesh::MeshId;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::cache::texture_cache::OwnedTexture;
use crate::cache::texture_cache::TextureKey;
use crate::cache::texture_cache::TextureSource;
use blam_sim::render::render_view::View;
use crate::rasterizer::PassState;
use crate::rasterizer::SamplerState;
use crate::rasterizer::ShaderId;
use crate::rasterizer::VertexLayoutId;
use crate::render::render_stages::TargetRef;
use blam_shade::interface::WgpuInterface;

/// A material's index in [`Scene::materials`](crate::render::render_scene::Scene::materials).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MaterialId(pub u32);

/// A render-method entry point (`albedo`, `static_per_pixel`, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EntryName(pub &'static str);

/// A vertex type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VertexKind {
    World,
    Rigid,
    Skinned,
}

/// A pass: shader pair, interface and state.
#[derive(Debug, Clone)]
pub struct PassRef {
    pub vertex: ShaderId,
    pub fragment: Option<ShaderId>,
    pub layout: VertexLayoutId,
    pub interface: Option<Arc<WgpuInterface>>,
    pub state: PassState,
}

/// A transparent's sort layer: lower layers draw first. Halo 3 onwards
/// use `e_transparent_sort_layer` (Ares `render/render_transparents.h:14`:
/// 1 pre, 2 normal, 3 post); Halo 2's node layers are 0 to 3 (1-h2-level
/// §2.5, `M 0x6BD3F0`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SortLayer(pub u8);

impl SortLayer {
    pub const PRE: SortLayer = SortLayer(1);
    pub const NORMAL: SortLayer = SortLayer(2);
    pub const POST: SortLayer = SortLayer(3);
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

/// The tag of a [`MaterialTexture::frame`] key. No tag path has angle
/// brackets, so no bitmap's key is ever one.
pub const FRAME_TARGET_TAG: &str = "<frame target>";

/// A frame target's stand-in source: the executor binds the target itself
/// and never loads it.
struct FrameTargetSource;

impl TextureSource for FrameTargetSource {
    fn load(&self) -> Result<OwnedTexture, String> {
        Err("a frame target is bound by the executor, not loaded".to_owned())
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
    /// [`depth_read_only`](crate::render::StageDesc::depth_read_only):
    /// those bind white and say why in `FrameStats::errors`.
    pub fn frame(target: TargetRef, sampler: SamplerState) -> Self {
        Self { key: TextureKey::new(FRAME_TARGET_TAG, target.index()), sampler, source: Arc::new(FrameTargetSource) }
    }

    /// The frame target this texture names, if it is one.
    pub fn frame_target(&self) -> Option<TargetRef> {
        (&*self.key.tag == FRAME_TARGET_TAG).then(|| TargetRef::from_index(self.key.image))
    }
}

impl std::fmt::Debug for MaterialTexture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MaterialTexture").field("key", &self.key).field("sampler", &self.sampler).finish()
    }
}

/// What one draw is: what a material's per-draw answers
/// ([`MaterialPasses::draw_block`], [`MaterialPasses::draw_textures`],
/// [`MaterialPasses::draw_uniforms`]) can read, so one material can serve
/// many objects and instances.
#[derive(Clone, Copy)]
pub struct DrawContext<'a> {
    /// The stage's name.
    pub stage: &'static str,
    /// The view the stage draws from: the frame's, or the stage's own
    /// ([`StageView`](crate::render::StageView)).
    pub view: &'a View,
    pub scene: &'a Scene,
    /// The scene instance the draw's first record places.
    pub instance: u32,
    /// Every scene instance the draw places, in record order (instance
    /// `first + k` of the draw is `instances[k]`). Exactly one when the
    /// material answers `false` to [`MaterialPasses::merges_instances`].
    pub instances: &'a [u32],
    pub mesh: MeshId,
    pub part: u32,
    /// The pass drawn (its interface lays out the block).
    pub pass: &'a PassRef,
}

/// What a material draws for each entry point and vertex type.
pub trait MaterialPasses: Send + Sync {
    /// Alternative images a frame-index animation may switch to while a
    /// level is visible. Used only for the initial private loading targets.
    fn animated_images(&self, _visit: &mut dyn FnMut(MaterialTexture, InterfaceTextureKind)) {}

    /// The pass for `entry` on `vertex`, or `None` where the material has
    /// none.
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef>;

    /// The passes [`Self::pass`] answers `entry` with in other frames, where
    /// it follows the view (which side of the water the camera is on). Only
    /// a loading card asks, so that the change draws at once. None from a
    /// material that promises one pipeline ([`Self::shares_stage_bindings`]).
    fn other_passes(&self, _entry: EntryName, _vertex: VertexKind) -> Vec<PassRef> {
        Vec::new()
    }

    /// The sampler LOD bias of each of its own textures, by the uniform its
    /// passes bind it as (`<uniform>_lod_bias`, `TranslateOptions::lod_bias`):
    /// what its writers put in those members. Empty for a material whose
    /// passes take no bias. Read by the level walk test
    /// (`debug_frame::lod_bias_walk`).
    #[cfg_attr(not(test), allow(dead_code))]
    fn lod_biases(&self) -> Vec<(String, blam_sim::bitmaps::bitmap_images::LodBias)> {
        Vec::new()
    }

    /// The textures `entry`'s pass samples, in binding order.
    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        let _ = entry;
        Vec::new()
    }

    /// The material's part of `entry`'s uniform block (std140), placed
    /// after the renderer's per-draw header.
    fn uniforms(&self, entry: EntryName) -> Vec<u8> {
        let _ = entry;
        Vec::new()
    }

    /// Whether draws of `entry` may merge instances into one instanced
    /// draw: `false` where the block or textures hold a per-instance value
    /// (a node matrix, a probe); then every instance is its own draw and
    /// [`DrawContext::instances`] holds just that one.
    fn merges_instances(&self, entry: EntryName) -> bool {
        let _ = entry;
        true
    }

    /// Within one stage, every streamless draw of this material uses the
    /// same pipeline, textures, storage, stencil reference and blend constant.
    /// Uniforms and mesh ranges are still resolved per draw.
    fn shares_stage_bindings(&self, _entry: EntryName) -> bool {
        false
    }

    /// The imposter's geometry is already in world space. Joining runs
    /// retains only the first instance record, so the shader and all its
    /// inputs must be independent of the instance, part, and fade.
    fn shares_imposter_parameters(&self, _entry: EntryName) -> bool {
        false
    }

    /// Bytes per vertex when the shader indexes binding 0 directly by
    /// vertex index and collapses all out-of-bounds vertices to one point.
    /// Only for triangle-list placeholders; the default draws the full mesh.
    fn corner_stride(&self, _entry: EntryName) -> Option<usize> {
        None
    }

    /// A screen effect may restrict rasterization to pixels it can affect.
    /// The executor intersects this with the stage bounds; the shader still
    /// receives the original full-size viewport and pixel coordinates.
    fn screen_scissor(&self, _draw: &DrawContext<'_>, _uniforms: &[u8]) -> Option<[u32; 4]> {
        None
    }

    /// The pass's whole uniform block for one draw, in place of the
    /// renderer's header + [`Self::draw_uniforms`]: game passes, whose block
    /// is the shader's own (its interface's layout).
    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        let _ = (entry, draw);
        None
    }

    /// A shader stage one of this material's passes names, for the
    /// renderer to register the first time it is needed.
    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        let _ = id;
        None
    }

    /// The textures one draw of `entry` samples, in binding order; what the
    /// executor binds. By default [`Self::textures`].
    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        let _ = draw;
        self.textures(entry)
    }

    /// The material's part of one draw's uniform block (std140, after the
    /// per-draw header); what the executor writes. By default
    /// [`Self::uniforms`].
    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let _ = draw;
        self.uniforms(entry)
    }

    /// The read-only storage buffers one draw of `entry` binds in the
    /// storage group (`STORAGE_GROUP`), buffer `i` at binding `i`: a
    /// translated pass's `ByteAddressBuffer`s in its interface's order
    /// (`WgpuInterface::buffers`), or a WGSL pass's own. None by default; a
    /// pass whose interface names more than the material gives is not
    /// drawn (an error in the frame's stats).
    fn draw_storage(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<StorageData> {
        let _ = (entry, draw);
        Vec::new()
    }

    /// The blend constant `entry`'s draws blend with
    /// (`BlendFactor::Constant`, e.g. a decal's `to_constant` alpha); `None`
    /// takes the stage's ([`StageDesc::blend_constant`](crate::render::StageDesc::blend_constant)).
    fn blend_constant(&self, entry: EntryName) -> Option<[f64; 4]> {
        let _ = entry;
        None
    }

    /// A per-draw stencil reference for `entry` (Halo 4's decorator LOD
    /// fade); `None` takes the stage's.
    fn stencil_reference(&self, entry: EntryName) -> Option<u32> {
        let _ = entry;
        None
    }

    /// The bones (three rows a node, bind-relative) scene instance
    /// `instance`'s vertices drawn by this material are skinned by now (the
    /// scene's view time), for CPU readers of the drawn shape (picking);
    /// `None` for the bind pose.
    fn pose(&self, scene: &crate::render::render_scene::Scene, instance: u32) -> Option<std::sync::Arc<Vec<[f32; 4]>>> {
        let _ = (scene, instance);
        None
    }

    /// The layer its transparent parts sort in.
    fn sort_layer(&self) -> SortLayer {
        SortLayer::NORMAL
    }

    /// The render method's sort offset: subtracted from the sort depth
    /// (`add_element`'s `offset`, Ares `render_transparents.cpp:160`).
    fn sort_offset(&self) -> f32 {
        0.0
    }

    /// Where the element sorts for `view` when the engine queues it each
    /// view at a place and plane of its own (Halo 3's patchy fog,
    /// `queue_patchy_fog`): that point, with offset 0, and that plane for the
    /// plane split, in place of its part's sort point. `None` (the default):
    /// the part's sort point.
    fn view_sort(&self, view: &View) -> Option<([f32; 3], crate::render::render_mesh::SortPlane)> {
        let _ = view;
        None
    }
}

/// One storage buffer's contents, and the GPU buffer made from them the
/// first time a draw binds it (kept here, so a material's buffer uploads
/// once). A scene outlives the device it first drew on when the host loses
/// its device and makes a new one, so the buffer is made again for each
/// device that draws ([`DeviceBound`]).
#[derive(Clone)]
pub struct StorageData {
    pub bytes: Arc<[u8]>,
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
        Self { bytes, gpu: Arc::default() }
    }

    /// The bytes as a storage buffer, padded to whole words (at least one):
    /// made on `gpu`'s device the first time that device asks.
    pub fn buffer(&self, gpu: &Gpu) -> Arc<wgpu::Buffer> {
        self.gpu.get_or_make(gpu, || {
            // buffer_with_contents already pads partial words. Only the
            // zero-length case needs extra bytes to make a valid binding.
            let bytes = if self.bytes.is_empty() { &[0u8; 4][..] } else { &self.bytes };
            gpu.buffer_with_contents("material storage", bytes, wgpu::BufferUsages::STORAGE)
        })
    }
}

/// A scene's material.
pub struct MaterialEntry {
    pub passes: Arc<dyn MaterialPasses>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_textures_name_their_target_and_bitmaps_do_not() {
        for target in [TargetRef::Depth, TargetRef::Ldr, TargetRef::Frame(0), TargetRef::Frame(3)] {
            let texture = MaterialTexture::frame(target, SamplerState::point_clamp());
            assert_eq!(texture.frame_target(), Some(target));
            assert!(texture.source.load().is_err(), "a frame target is never loaded");
        }
        let bitmap = MaterialTexture {
            key: TextureKey::new("levels\\test\\bitmaps\\rock", 3),
            sampler: SamplerState::wrap(),
            source: Arc::new(FrameTargetSource),
        };
        assert_eq!(bitmap.frame_target(), None, "a bitmap's key is not a frame target");
        // B-8's stand-in for a frame texture nobody gave is not one either.
        let missing = MaterialTexture { key: TextureKey::new("<frame:depth_buffer>", 0), ..bitmap };
        assert_eq!(missing.frame_target(), None);
    }

    /// `buffer` bound as a read-only storage buffer on `gpu`'s device: the
    /// first validation error, if any.
    fn bind_storage(gpu: &Gpu, buffer: &wgpu::Buffer) -> Result<(), wgpu::Error> {
        crate::rasterizer::rasterizer_errors::with_error_scope(gpu, || {
            let layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("storage test"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                }],
            });
            let _group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("storage test"),
                layout: &layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }],
            });
        })
    }

    /// A scene's storage outlives its device when the host loses it: on
    /// the new device it is made again and binds there. The buffer made on
    /// the first device, which the storage used to keep for good, does not
    /// bind on the new one (the control: what a scene drawn after a device
    /// reset bound before: a validation error, or on the new device's own
    /// instance a panic in wgpu).
    #[test]
    fn storage_is_made_again_on_a_new_device() {
        let name = "storage_is_made_again_on_a_new_device";
        let Some(old) = crate::harness::device::own_gpu_for(name) else { return };
        let Some(new) = crate::harness::device::own_gpu_for(name) else { return };
        let data = StorageData::new(Arc::from(vec![1u8, 2, 3, 4, 5, 6, 7, 8]));
        let first = data.buffer(&old);
        assert!(Arc::ptr_eq(&first, &data.buffer(&old)), "made once for a device");
        assert!(bind_storage(&old, &first).is_ok(), "it binds where it was made");
        // On another instance, as eframe makes one for the new device,
        // wgpu does not even find the old buffer, and panics.
        let stale = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| bind_storage(&new, &first)));
        assert!(!matches!(stale, Ok(Ok(()))), "control: the old device's buffer does not bind on the new one");
        crate::harness::device::lose_device(&old);
        let again = data.buffer(&new);
        assert!(!Arc::ptr_eq(&first, &again), "made again for the new device");
        assert!(Arc::ptr_eq(&again, &data.buffer(&new)), "and once");
        assert_eq!(again.size(), 8);
        bind_storage(&new, &again).expect("the storage binds on the new device");
    }
}

// ---- from Baboon model_preview/passes.rs ----

// The passes a preview's object features draw through, compiled by the
// preview once the load has read them: Reach's `light_apply` screen-space
// light passes, Halo 4's light passes and its lens flare pass. They are the
// renderer's (decision ii: compiled passes leave the load's outputs), so
// they sit beside the load's [`LoadedRenderModel`], not in it.

use std::collections::BTreeMap;

use blam_shade::shader_compiler::shader_compiler_gen3::Gen3Pass;

use blam_sim::models::models::LoadedRenderModel;
use blam_sim::render::render_layers_dx9::DX9_LAYER_COUNT;
use blam_sim::render_methods::material_resolve::textures::MaterialTextures;
use crate::render_methods::render_method_submit_dx9::Dx9DrawPass;
// `Gen3Material` (a translated gen3 material's passes) joins this module from
// Baboon's gen3/shaders/material.rs (its pass half).
use blam_sim::tag_files::tag_loader::TagLoader;

/// One material as a resolve leaves it: what its shader describes
/// ([`MaterialTextures`], the engine's, which it derefs to) and the passes
/// compiled from that shader, which are the renderer's.
#[derive(Debug, Clone, Default)]
pub struct ResolvedMaterial {
    /// The material's slots, detail composition and what its resolve noted.
    pub description: MaterialTextures,
    /// The dx9 passes by `Dx9Layer`, drawn in place of the slots; empty
    /// for other games and outside a loose kit, whose `.psh` sources they need.
    pub dx9_layers: [Vec<Dx9DrawPass>; DX9_LAYER_COUNT],
    /// `dx9_layers` as this material's own shader resolved them, before
    /// `finish_dx9_layers` shared an object's overlay and damage passes
    /// among its materials: what sharing them again starts from when one
    /// material is resolved anew (`resolve_model_materials`).
    pub own_dx9_layers: [Vec<Dx9DrawPass>; DX9_LAYER_COUNT],
    /// Where a Halo 2 shader's flags sort it among the transparents
    /// ([`shader_sort_layer`](blam_sim::render::render_primitive_halo2::shader_sort_layer)).
    pub h2_sort_layer: Option<u8>,
    /// A gen3 game's own shader, translated from the kit's source.
    pub gen3: Option<Arc<Gen3Material>>,
}

impl std::ops::Deref for ResolvedMaterial {
    type Target = MaterialTextures;

    fn deref(&self) -> &MaterialTextures {
        &self.description
    }
}

impl std::ops::DerefMut for ResolvedMaterial {
    fn deref_mut(&mut self) -> &mut MaterialTextures {
        &mut self.description
    }
}

impl From<MaterialTextures> for ResolvedMaterial {
    fn from(description: MaterialTextures) -> Self {
        Self { description, ..Default::default() }
    }
}

impl ResolvedMaterial {
    /// A material that resolved to nothing, and why.
    pub fn failed(error: impl Into<String>) -> Self {
        MaterialTextures::failed(error).into()
    }

    /// Whether the game's own passes draw this material with no face culled:
    /// its translated gen3 material's rule ([`Gen3Material::draws_both_sides`]),
    /// or a dx9 pass that culls nothing or draws the far side (Halo CE's
    /// `two-sided`, drawn as one unculled pass or a back-and-front pair).
    /// Only with Game Shaders on: the slots' own draw culls every material
    /// alike.
    pub fn draws_both_sides(
        &self,
        game_shaders: bool,
        group: Option<u32>,
        decorators_two_sided: bool,
    ) -> bool {
        use crate::render_methods::render_method_submit_dx9::Dx9Cull;
        if !game_shaders {
            return false;
        }
        self.gen3
            .as_ref()
            .is_some_and(|material| material.draws_both_sides(group, decorators_two_sided))
            || self
                .dx9_layers
                .iter()
                .flatten()
                .any(|pass| matches!(pass.cull, Dx9Cull::None | Dx9Cull::Front))
    }
}

/// The passes [`compile_object_passes`] compiled for one preview.
#[derive(Debug, Clone, Default)]
pub struct ObjectPasses {
    /// Reach's `light_apply`, `_frustum`, `_specular` and
    /// `_frustum_specular`, by `combo` (frustum 1, specular 2), for its
    /// screen-space lights.
    pub reach_light_passes: Vec<Option<Arc<Gen3Pass>>>,
    /// Halo 4's explicit 187 and 204's screen-space passes, by (physically
    /// correct, technique).
    pub h4_light_passes: BTreeMap<(bool, usize), Arc<Gen3Pass>>,
    /// Halo 4's explicit 46, which draws its lens flares.
    pub h4_flare_pass: Option<Arc<Gen3Pass>>,
}

/// The passes `preview`'s lights and flares draw through, compiled once for
/// the whole load: Reach's when it has a light, Halo 4's for each light's
/// technique, and Halo 4's flare pass when it has a flare. A pass that does
/// not translate is noted on `reader` and left out.
pub fn compile_object_passes(reader: &TagLoader, preview: &LoadedRenderModel) -> ObjectPasses {
    let mut passes = ObjectPasses::default();
    crate::render::render_lights_halo4::read_h4_light_passes(reader, preview, &mut passes.h4_light_passes);
    if !preview.h4.flares.is_empty() {
        // `rasterizer_globals`' explicit 46; both stages are usually the one
        // effect, parsed once a load either way.
        let flare_pass = || {
            use crate::rasterizer::rasterizer_shader_definitions_halo4::{h4_explicit_path, h4_program};
            use blam_shade::shader_compiler::global_shaders_halo4::{LENS_FLARE, h4_flare_pass};
            use blam_shade::shader_compiler::material_shader_halo4::ExplicitStage;
            let vertex = h4_program(reader, &h4_explicit_path(reader, LENS_FLARE, ExplicitStage::Vertex)?)?;
            let pixel = h4_program(reader, &h4_explicit_path(reader, LENS_FLARE, ExplicitStage::Pixel)?)?;
            h4_flare_pass(&vertex, &pixel, blam_sim::models::render_models::SKINNING_NODE_LIMIT)
        };
        passes.h4_flare_pass = flare_pass()
            .map_err(|error| reader.note(format!("Halo 4 lens flare pass not translated: {error}")))
            .ok()
            .map(Arc::new);
    }
    passes.reach_light_passes = crate::render::render_lights_reach::read_reach_light_passes(reader, preview);
    passes
}

use crate::rasterizer::rasterizer_textures::StoredBlocksTexture as _;
use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use blam_sim::sky_atm::atmosphere::AtmosphereConstants;
use crate::render::views::render_player_view::Fog;
use crate::render::views::render_player_view::Halo3LevelState;
use crate::render::views::render_player_view::Halo3ViewGlobals;
use blam_sim::render::render_objects_static_lighting::Halo3ObjectLight;

use blam_tags::bitmap::SubresourceOrder;
use blam_tags::render_method::{BitmapAddressMode, BitmapFilterMode, RenderMethod};

use crate::rasterizer::rasterizer_shader_definitions::Halo3Shaders;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Vertex;
use blam_sim::bitmaps::bitmap_images::Image;
use blam_sim::bitmaps::bitmap_images::ImageTexels;
use blam_sim::bitmaps::bitmap_images::Sampler;
use blam_sim::objects::object_functions::FunctionValues;
use blam_sim::render::parameter_animation_gen3::Gen3Animated;
use blam_tags::render_method::AlphaBlendMode;
use blam_tags::render_method::RenderMethodDefinition;

use blam_sim::render_methods::render_method_types::Gen3Texture;
use blam_sim::render_methods::render_method_types::Gen3Value;
use blam_sim::render_methods::render_method_types::SCENE_LDR_TEXTURE;
use crate::rasterizer::rasterizer_shader_definitions::ShaderCache;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use blam_sim::render::render_view::DepthConvention;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_states::DepthBiasKey;
use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
use crate::rasterizer::rasterizer_shader_definitions_odst::{STIPPLE_ENTRY, stipple_state};
use crate::rasterizer::rasterizer_stipple_halo3::object_rendering_stencil;
use crate::rasterizer::rasterizer_stipple_odst::STIPPLE;
use crate::rasterizer::rasterizer_textures::TextureKind;

use crate::rasterizer::rasterizer_vertex_definitions::VertexAttribute;
use crate::rasterizer::rasterizer_vertex_definitions::VertexFormat;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use crate::render::render_mesh::StreamKind;
use crate::render::render_mesh::layout_id_with;
use crate::render::render_instance::InstanceLighting;
use crate::render::render_mesh::StreamDesc;
use crate::rasterizer::rasterizer_vertex_definitions::StreamStep;
use crate::render::render::HEADER_BYTES;
use blam_shade::hlsl::emit::Stage;
use blam_shade::interface::{TextureBinding, TextureKind as InterfaceTextureKind, UniformBlock, UniformMember, ValueType};
#[cfg(test)]
use crate::render::screen_postprocess::PostChainOf as _;

/// The albedo pass: into the albedo and normal targets, laying depth.
pub const ALBEDO: EntryName = EntryName("albedo");
/// The material's lit pass, whichever entry lights it (see the module doc):
/// opaque parts into the accumulation after the albedo pass, blended parts
/// among the transparents.
pub const LIT: EntryName = EntryName("halo3_object_lit");

/// The frame target the lit passes read as `albedo_texture` (the object
/// frame's and the level frame's target 0).
pub const ALBEDO_TARGET: TargetRef = TargetRef::Frame(0);
/// The frame target they read as `normal_texture` (target 1).
pub const NORMAL_TARGET: TargetRef = TargetRef::Frame(1);

/// A pre-lighting decal's pass (`render_albedo_decals`): its `default`
/// entry over the albedo target, after the albedo pass, before the lights.
pub const DECAL: EntryName = EntryName("halo3_albedo_decal");

/// Where the `dynamic_light` pass is kept; a frame draws it through
/// [`DYNAMIC_LIGHTS`], one entry per light.
const DYNAMIC_LIGHT: EntryName = EntryName("halo3_dynamic_light");

/// The most object lights a frame draws one at a time.
pub const MAX_DYNAMIC_LIGHTS: usize = 16;

/// The `dynamic_light` pass lit by the frame's light `i`
/// ([`Halo3ObjectValues::lights`]): `submit_visibility_and_render`'s
/// additive pass per light (the GL preview's `h3::light_pass`). One entry
/// per light, so one material answers each light's stage with its own rows.
pub const DYNAMIC_LIGHTS: [EntryName; MAX_DYNAMIC_LIGHTS] = [
    EntryName("halo3_dynamic_light_0"),
    EntryName("halo3_dynamic_light_1"),
    EntryName("halo3_dynamic_light_2"),
    EntryName("halo3_dynamic_light_3"),
    EntryName("halo3_dynamic_light_4"),
    EntryName("halo3_dynamic_light_5"),
    EntryName("halo3_dynamic_light_6"),
    EntryName("halo3_dynamic_light_7"),
    EntryName("halo3_dynamic_light_8"),
    EntryName("halo3_dynamic_light_9"),
    EntryName("halo3_dynamic_light_10"),
    EntryName("halo3_dynamic_light_11"),
    EntryName("halo3_dynamic_light_12"),
    EntryName("halo3_dynamic_light_13"),
    EntryName("halo3_dynamic_light_14"),
    EntryName("halo3_dynamic_light_15"),
];

/// The sampler the `dynamic_light` pass reads the light's gel through
/// (`draw_pass`: `state.light.gel`).
const GEL_TEXTURE: &str = "UserParameterTexture_dynamic_light_gel_texture";

/// An opaque method's PRT lit passes (`compile_passes`' `prt` slots:
/// `static_prt_ambient`, `_linear`, `_quadratic`), which a part draws in
/// place of its lit pass where its mesh's `PRT vertex type` names one
/// (`gen3_lit_pass`, `render_mesh_part_default`). A part reaches them
/// through [`Halo3PrtPart`], which answers [`LIT`] with its slot's pass.
pub const PRT_ENTRIES: [EntryName; 3] =
    [EntryName("halo3_static_prt_ambient"), EntryName("halo3_static_prt_linear"), EntryName("halo3_static_prt_quadratic")];

/// The render-method entry each of [`PRT_ENTRIES`] translates.
const PRT_SOURCES: [&str; 3] = ["static_prt_ambient", "static_prt_linear", "static_prt_quadratic"];

/// The `active_camo` pass (`render_active_camo_object_context`): every part
/// of a material with the entry, over what the object hides.
pub const ACTIVE_CAMO: EntryName = EntryName("halo3_active_camo");

/// A blended part's lit pass when the GL preview's blended sort puts it
/// ahead of the camo (`blended_transparents`: the camo is one element of
/// the far-to-near sort, at the object's origin): drawn before the camo,
/// which then lays what the object hides over it ([`Halo3CamoSortedPart`]).
pub const LIT_BEHIND_CAMO: EntryName = EntryName("halo3_lit_behind_camo");

/// The shield impact (`render_object_shield_impact`, `shield_impact.hlsl`):
/// every part of a material that takes it, extruded along its normals and
/// added over the scene, while its object's shield shows
/// ([`Halo3ShieldDraw`]). The material answers it with its procedural-UV
/// pass where the winning settings ask for that (ODST).
pub const SHIELD_IMPACT: EntryName = EntryName("halo3_shield_impact");

/// The shield's procedural-UV pass, kept under its own name; drawn through
/// [`SHIELD_IMPACT`].
const SHIELD_IMPACT_PROCEDURAL: EntryName = EntryName("halo3_shield_impact_procedural_uv");

/// What a material builds beyond the plain look's albedo and lit passes
/// (SW-H3; the level and the plain object frame build neither).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Halo3MaterialExtras {
    /// Decal methods: a pre-lighting decal's [`DECAL`] pass, a post-lighting
    /// one's lit pass among the others (`static_lighting`'s partition),
    /// biased as `_z_buffer_mode_decals`. Without, a decal is refused.
    pub decals: bool,
    /// An opaque method's `dynamic_light` pass ([`DYNAMIC_LIGHTS`]), as
    /// `compile_passes` builds it.
    pub dynamic_light: bool,
    /// The self shadow's caster and apply passes
    /// ([`crate::render::render_lightmap_shadows::SELF_SHADOW_GENERATE`] and `_APPLY`), which
    /// every gen3 material takes (`finish_dx9_layers`' shadow passes).
    pub self_shadow: bool,
    /// The PRT passes ([`PRT_ENTRIES`], SW-H3c). Every pass of the material
    /// then reads the mesh with the PRT stream beside it
    /// ([`prt_layout_id`]), so set it only for a mesh that carries one
    /// ([`crate::render::views::object_view::halo3_object_scene_with`] sets it from the
    /// frame).
    pub prt: bool,
    /// The `active_camo` pass ([`ACTIVE_CAMO`], SW-H3c).
    pub camo: bool,
    /// The shield impact's passes ([`SHIELD_IMPACT`], S2-H3), for a
    /// material the GL preview gives the shield (`takes_shield_impact`:
    /// Halo 3's every part but a decal's).
    pub shield: bool,
    /// The parts draw from a mesh flagged `mesh has vertex color`: the lit
    /// pass is `static_per_vertex_color` (`vert_color · albedo`, no
    /// probe), every pass reading the vertex colour stream beside the
    /// vertex ([`vertex_color_layout_id`]). Both object static-lighting
    /// draws (`render_static_lighting` and
    /// `render_transparent_object_mesh_part`) ask for
    /// `_entry_point_static_lighting_prt_quadratic`, which
    /// `render_mesh_part` turns into `_entry_point_vertex_color_lighting`
    /// for such a mesh (Ares `render/render_objects.cpp:1045, 1247`,
    /// `render/render_mesh.cpp:534-538`).
    pub vertex_color: bool,
    /// The fade's pre-pass
    /// ([`STIPPLE`])
    /// of an opaque method whose definition lists `stipple`, which only
    /// ODST's do: a level's objects fade with distance.
    pub stipple: bool,
}

impl Halo3MaterialExtras {
    /// Everything the featured object frame draws (the object view's
    /// materials; the scene turns `prt` off where the frame shows none).
    pub const FEATURED: Self = Self { decals: true, dynamic_light: true, self_shadow: true, prt: true, camo: true, shield: true, vertex_color: false, stipple: false };
}

/// The vertex colour stream beside the skinned vertex: `float3 vert_color :
/// TEXCOORD3` of `static_per_vertex_color_vs` (Halo 3 `entry_points.fx`),
/// three floats a vertex.
pub fn vertex_color_stream_layout() -> VertexLayout {
    let at = crate::rasterizer::rasterizer_vertex_definitions::location;
    VertexLayout { stride: VERTEX_COLOR_STRIDE, attributes: vec![VertexAttribute { location: at("TEXCOORD3"), format: VertexFormat::Float32x3, offset: 0 }] }
}

/// Bytes of one vertex colour stream vertex.
pub const VERTEX_COLOR_STRIDE: u32 = 12;

/// The vertex colour stream as a mesh binds it (`bytes`:
/// [`VERTEX_COLOR_STRIDE`] a vertex, parallel to the mesh's vertices).
pub fn vertex_color_stream(bytes: Option<Arc<[u8]>>) -> StreamDesc {
    StreamDesc { kind: Some(StreamKind::VertexColor), layout: vertex_color_stream_layout(), bytes, step: Some(StreamStep::Vertex) }
}

/// The layout id of the skinned vertex with the vertex colour stream
/// beside it: every pass of a material built with
/// [`Halo3MaterialExtras::vertex_color`].
pub fn vertex_color_layout_id() -> VertexLayoutId {
    layout_id_with(&skinned_layout(), [&vertex_color_stream(None)])
}

/// The PRT stream beside the skinned vertex, as `Gen3PrtStream` uploads it:
/// nine floats a vertex (`[f32; COEFFICIENTS]`, 36 bytes), read as
/// `BLENDWEIGHT1` (four from the first, for the linear shader's
/// `prt_c0_c3`), `BLENDWEIGHT2` and `BLENDWEIGHT3` (three each, 12 and 24
/// bytes in), the GL preview's `PRT_ATTRIBUTES` at the wgpu back end's
/// fixed locations.
pub fn prt_stream_layout() -> VertexLayout {
    let at = crate::rasterizer::rasterizer_vertex_definitions::location;
    VertexLayout {
        stride: PRT_STRIDE,
        attributes: vec![
            VertexAttribute { location: at("BLENDWEIGHT1"), format: VertexFormat::Float32x4, offset: 0 },
            VertexAttribute { location: at("BLENDWEIGHT2"), format: VertexFormat::Float32x3, offset: 12 },
            VertexAttribute { location: at("BLENDWEIGHT3"), format: VertexFormat::Float32x3, offset: 24 },
        ],
    }
}

/// Bytes of one PRT stream vertex: nine floats.
pub const PRT_STRIDE: u32 = 36;

/// The PRT stream as a mesh binds it, per vertex beside the skinned vertex
/// (`bytes`: [`PRT_STRIDE`] a vertex, parallel to the mesh's vertices).
pub fn prt_stream(bytes: Option<Arc<[u8]>>) -> StreamDesc {
    StreamDesc { kind: Some(StreamKind::Prt), layout: prt_stream_layout(), bytes, step: Some(StreamStep::Vertex) }
}

/// The layout id of the skinned vertex with the PRT stream bound beside it:
/// what every pass of a material built with [`Halo3MaterialExtras::prt`]
/// names (the executor skips a pass whose layout is not its mesh's).
pub fn prt_layout_id() -> VertexLayoutId {
    layout_id_with(&skinned_layout(), [&prt_stream(None)])
}

/// One object light as a `dynamic_light` pass reads it (the GL preview's
/// `PassLight`): `simple_lights`' first light, `Shadow_Projection` (a plain
/// column matrix into the gel's 0 to 1), and the gel.
#[derive(Debug, Clone)]
pub struct Halo3PassLight {
    pub rows: [[f32; 4]; 5],
    pub projection: [f32; 16],
    pub gel: Option<Arc<Image>>,
}

/// The header members put first in a translated block: the executor's
/// view-projection, eye and params (`stages/executor.rs`, `header`).
const HEADER_MEMBERS: &str = "    mat4 baboon_draw_view_projection;\n    vec4 baboon_draw_eye;\n    vec4 baboon_draw_params;\n";
const _: () = assert!(HEADER_BYTES == 64 + 16 + 16, "HEADER_MEMBERS must cover the executor's header exactly");

/// The line that opens a translated block (`core::hlsl::wgpu`, `declare`).
pub(crate) const BLOCK_OPENING: &str = "layout(std140, set = 0, binding = 0) uniform hlsl_Params {";

/// `stage` (a linked wgpu stage's GLSL) as the renderer draws it: the header
/// members first in its block, and in a vertex stage each write of
/// `gl_Position` followed by the y turn and, under `GlFixup`, the reversed
/// depth fix-up (`z = (w - z) / 2`: the GL preview's matrix puts near at
/// `-w`). A vertex stage with no `gl_Position` write is refused.
pub fn patch_stage(stage: &str, kind: Stage, depth: DepthConvention) -> Result<String, String> {
    let mut out = String::with_capacity(stage.len() + 256);
    let mut positions = 0;
    let mut blocks = 0;
    for line in stage.split_inclusive('\n') {
        out.push_str(line);
        let trimmed = line.trim();
        if trimmed == BLOCK_OPENING {
            out.push_str(HEADER_MEMBERS);
            blocks += 1;
        } else if kind == Stage::Vertex && trimmed.starts_with("gl_Position = ") && trimmed.ends_with(';') {
            if !line.ends_with('\n') {
                out.push('\n');
            }
            out.push_str("    gl_Position.y = -gl_Position.y;\n");
            if depth == DepthConvention::GlFixup {
                out.push_str("    gl_Position.z = (gl_Position.w - gl_Position.z) * 0.5;\n");
            }
            positions += 1;
        }
    }
    if blocks > 1 {
        return Err(format!("{blocks} uniform blocks in one stage"));
    }
    if kind == Stage::Vertex && positions == 0 {
        return Err("a vertex stage that never writes gl_Position".to_owned());
    }
    Ok(if kind == Stage::Pixel && !blam_shade::interface::f17_off("ddy") { screen_y_derivatives_as_dx11(&out) } else { out })
}

/// `text` (a pixel stage) with its `dFdy` turned to DirectX 11's `ddy`.
/// [`patch_stage`] turns `gl_Position.y`, so the picture is drawn
/// upside down (the blit turns it upright) and a pixel's window y runs the
/// other way from the game's: `dFdy` is `−ddy`. Where the sign matters the
/// sources take a cross product of the two: `foliage.fx`'s
/// `calc_normal_from_position` (`−normalize(cross(ddx, ddy))`), whose
/// geometric normal picks a card's front or back lighting; turned, every
/// lit foliage face took its back face's light (Reach's pines near black,
/// F17). Every gen3+ wgpu stage goes through [`patch_stage`], so Halo 3,
/// ODST, Reach and Halo 4 all take it; the GL preview draws upright and
/// keeps its own.
pub fn screen_y_derivatives_as_dx11(text: &str) -> String {
    if !text.contains("dFdy(") {
        return text.to_owned();
    }
    let turned = text.replace("dFdy(", "hlsl_ddy(");
    let helpers = "float hlsl_ddy(float v) { return -dFdy(v); }\nvec2 hlsl_ddy(vec2 v) { return -dFdy(v); }\nvec3 hlsl_ddy(vec3 v) { return -dFdy(v); }\nvec4 hlsl_ddy(vec4 v) { return -dFdy(v); }\n";
    // After the leading directives (`#version`, `#extension`), before any
    // declaration that could call it.
    let mut at = 0;
    for line in turned.split_inclusive('\n') {
        if !line.trim_start().starts_with('#') {
            break;
        }
        at += line.len();
    }
    let mut out = String::with_capacity(turned.len() + helpers.len());
    out.push_str(&turned[..at]);
    out.push_str(helpers);
    out.push_str(&turned[at..]);
    out
}



/// The semantics [`skinned_layout`] feeds, with the types a stage may read
/// them as.
const SKINNED_SEMANTICS: [(&str, &[ValueType]); 7] = [
    ("POSITION0", &[ValueType::Vec3, ValueType::Vec4]),
    ("NORMAL0", &[ValueType::Vec3, ValueType::Vec4]),
    ("TEXCOORD0", &[ValueType::Vec2, ValueType::Vec3, ValueType::Vec4]),
    ("TANGENT0", &[ValueType::Vec3, ValueType::Vec4]),
    ("BINORMAL0", &[ValueType::Vec3, ValueType::Vec4]),
    ("BLENDINDICES0", &[ValueType::Vec4]),
    ("BLENDWEIGHT0", &[ValueType::Vec4]),
];

/// The semantics [`prt_stream_layout`] adds, with the types a stage may read
/// them as (`static_prt_ambient_vs` reads its one coefficient as a `float`,
/// the linear one four, the quadratic three of each: the stream's first
/// attribute is four wide, a narrower input takes its first).
const PRT_SEMANTICS: [(&str, &[ValueType]); 3] = [
    ("BLENDWEIGHT1", &[ValueType::Float, ValueType::Vec2, ValueType::Vec3, ValueType::Vec4]),
    ("BLENDWEIGHT2", &[ValueType::Float, ValueType::Vec2, ValueType::Vec3]),
    ("BLENDWEIGHT3", &[ValueType::Float, ValueType::Vec2, ValueType::Vec3]),
];

/// Why a pass's attributes cannot be fed from [`skinned_layout`] (with the
/// PRT stream beside it when `prt`), if they cannot.
#[cfg(test)]
fn attributes_fed(interface: &WgpuInterface, prt: bool) -> Result<(), String> {
    attributes_fed_with(interface, prt, false)
}

/// The semantic [`vertex_color_stream_layout`] adds.
const VERTEX_COLOR_SEMANTICS: [(&str, &[ValueType]); 1] = [("TEXCOORD3", &[ValueType::Vec3])];

/// [`attributes_fed`], with the vertex colour stream beside the vertex when
/// `vertex_color`.
fn attributes_fed_with(interface: &WgpuInterface, prt: bool, vertex_color: bool) -> Result<(), String> {
    let prt_semantics: &[(&str, &[ValueType])] = if prt { &PRT_SEMANTICS } else { &[] };
    let color_semantics: &[(&str, &[ValueType])] = if vertex_color { &VERTEX_COLOR_SEMANTICS } else { &[] };
    for attribute in &interface.attributes {
        let Some((_, types)) = SKINNED_SEMANTICS.iter().chain(prt_semantics).chain(color_semantics).find(|(semantic, _)| *semantic == attribute.semantic) else {
            return Err(format!("it reads {}, which the skinned vertex has not", attribute.semantic));
        };
        if !types.contains(&attribute.ty) {
            return Err(format!("it reads {} as {:?}", attribute.semantic, attribute.ty));
        }
    }
    Ok(())
}

/// `gen3_blend_state` (`gen3/pipeline/blend.rs`), as `set_alpha_blend_mode_no_cache`
/// sets it: colour and alpha components.
pub(crate) fn blend_state(blend: AlphaBlendMode) -> Option<wgpu::BlendState> {
    use wgpu::BlendFactor as F;
    let component = |src, dst| wgpu::BlendComponent { src_factor: src, dst_factor: dst, operation: wgpu::BlendOperation::Add };
    let pair = |color: wgpu::BlendComponent, alpha: wgpu::BlendComponent| Some(wgpu::BlendState { color, alpha });
    match blend {
        // Halo 4's own modes: no gen3 render method bakes one (Halo 4's
        // materials draw through `h4_blend`, which maps them onto these).
        AlphaBlendMode::Opaque
        | AlphaBlendMode::MotionBlurStatic
        | AlphaBlendMode::MotionBlurInhibit
        | AlphaBlendMode::ApplyShadowIntoShadowMask
        | AlphaBlendMode::AlphaBlendConstant
        | AlphaBlendMode::OverdrawApply
        | AlphaBlendMode::WetScreenEffect
        | AlphaBlendMode::Minimum
        | AlphaBlendMode::RevSubtract
        | AlphaBlendMode::ForgeLightmap
        | AlphaBlendMode::ForgeLightmapInv
        | AlphaBlendMode::ReplaceAllChannels
        | AlphaBlendMode::AlphaBlendMax
        | AlphaBlendMode::OpaqueAlphaBlend
        | AlphaBlendMode::AlphaBlendAdditiveTransparent => None,
        AlphaBlendMode::Additive => pair(component(F::One, F::One), component(F::One, F::One)),
        AlphaBlendMode::Multiply => pair(component(F::Dst, F::Zero), component(F::DstAlpha, F::Zero)),
        AlphaBlendMode::AlphaBlend => pair(component(F::SrcAlpha, F::OneMinusSrcAlpha), component(F::SrcAlpha, F::OneMinusSrcAlpha)),
        AlphaBlendMode::InvAlphaBlend => pair(component(F::OneMinusSrcAlpha, F::SrcAlpha), component(F::OneMinusSrcAlpha, F::SrcAlpha)),
        AlphaBlendMode::DoubleMultiply => pair(component(F::Dst, F::Src), component(F::DstAlpha, F::SrcAlpha)),
        AlphaBlendMode::PreMultipliedAlpha | AlphaBlendMode::MultiplyAdd => {
            pair(component(F::One, F::OneMinusSrcAlpha), component(F::One, F::OneMinusSrcAlpha))
        }
        AlphaBlendMode::Maximum => {
            let max = wgpu::BlendComponent { src_factor: F::One, dst_factor: F::One, operation: wgpu::BlendOperation::Max };
            pair(max, max)
        }
        AlphaBlendMode::AddSrcTimesDstAlpha => pair(component(F::DstAlpha, F::One), component(F::DstAlpha, F::One)),
        AlphaBlendMode::AddSrcTimesSrcAlpha | AlphaBlendMode::AddSrcTimesSrcAlphaAccumAlpha => {
            pair(component(F::SrcAlpha, F::One), component(F::SrcAlpha, F::One))
        }
    }
}

/// `gen3_adds_light`: modes that only add keep the target's alpha
/// (`gen3_set_blend` masks it).
fn adds_light(blend: AlphaBlendMode) -> bool {
    matches!(
        blend,
        AlphaBlendMode::Additive
            | AlphaBlendMode::Maximum
            | AlphaBlendMode::AddSrcTimesDstAlpha
            | AlphaBlendMode::AddSrcTimesSrcAlpha
            | AlphaBlendMode::AddSrcTimesSrcAlphaAccumAlpha
    )
}

/// The state a material's pass draws under: the albedo and the opaque lit
/// pass as `albedo_pass` and `static_lighting` set GL (no blend, depth
/// tested `LEQUAL`, reversed here, and written, every channel); a blended lit
/// pass as `blended_material_state` with its mode (depth tested, not
/// written). Back faces are culled unless `two_sided` (`gen3_set_cull`).
pub fn pass_state(entry: EntryName, blend: AlphaBlendMode, two_sided: bool) -> PassState {
    let cull = if two_sided { CullKey::NONE } else { CullKey::BACK };
    let all = wgpu::ColorWrites::ALL.bits() as u8;
    if entry == ALBEDO || blend == AlphaBlendMode::Opaque {
        return PassState { cull, ..PassState::opaque() };
    }
    let mask = if adds_light(blend) { wgpu::ColorWrites::COLOR.bits() as u8 } else { all };
    PassState { cull, write_mask: [mask; 4], ..PassState::blended(BlendKey::new(blend_state(blend))) }
}

/// The stencil reference an object's albedo pass writes:
/// `render_object_context` (MCC halo3.dll `0x1802B4BB8`, `0x1802B4C3D`) calls
/// `set_stencil_mode_with_value` (`0x1802782FC`) with mode 16
/// `_stencil_mode_object_rendering` and the value `0x20 + (alpha >> 3)`. The
/// 0x20 keeps decals off the object (the decals' mode 10 is `NOT_EQUAL 32`
/// over bit 32), and an unfaded object's alpha is 255, which gives 31. A
/// faded draw's own byte takes the 31's place
/// (`rasterizer_stipple_halo3::fade_value`).
/// The game adds 0x80 for a first-person object and 0x40 for one site's
/// flag. A level object has neither, so neither is modelled.
pub const OBJECT_ALBEDO_STENCIL_VALUE: u32 = 0x20 + (255 >> 3);

/// `_z_buffer_mode_decals`' pull toward the eye on the renderer's reversed
/// float depth (the level decals' constant, `decals::DECAL_FLOAT_BIAS`;
/// the GL preview's `polygon_offset(-0.5, -0.000005 · 2^24)` has no float
/// equivalent), slope 0.5 toward the eye.
pub fn decal_bias() -> DepthBiasKey {
    DepthBiasKey::new(crate::effects::decals::DECAL_FLOAT_BIAS, 0.5)
}

/// A pre-lighting decal's state, as `albedo_decals` sets GL for Halo 3:
/// the method's blend (`gen3_set_blend`) into the albedo target with every
/// channel written (`keeps_mask` is Reach's alone), the normal target masked
/// whole (`color_mask_draw_buffer(1, false, ..)`: only Halo 4's normal decals
/// write it), depth tested and not written, biased, culled as the model is.
pub fn decal_pass_state(blend: AlphaBlendMode, two_sided: bool) -> PassState {
    let cull = if two_sided { CullKey::NONE } else { CullKey::BACK };
    PassState {
        blend: [BlendKey::new(blend_state(blend)), BlendKey::NONE, BlendKey::NONE, BlendKey::NONE],
        depth_write: false,
        cull,
        bias: decal_bias(),
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8, 0, 0, 0],
        ..PassState::default()
    }
}

/// A light's `dynamic_light` pass, as `dynamic_lights` sets GL: `ONE, ONE`
/// on colour and alpha, every channel written, depth tested and not written.
pub fn dynamic_light_state(two_sided: bool) -> PassState {
    let cull = if two_sided { CullKey::NONE } else { CullKey::BACK };
    let add = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
    PassState {
        cull,
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4],
        ..PassState::blended(BlendKey::new(Some(wgpu::BlendState { color: add, alpha: add })))
    }
}

/// The shield impact's state (`shield_impact`: `gen3_set_blend(Additive)`
/// over the blended parts' state): `ONE, ONE` with the target's alpha kept,
/// depth tested and not written, culled as the frame culls.
pub fn shield_pass_state(two_sided: bool) -> PassState {
    pass_state(LIT, AlphaBlendMode::Additive, two_sided)
}

/// The camo pass, as `camo_state(false, ..)` sets GL for Halo 3 (whose
/// `Gen3Game::camo` is `active_camo.then_some(false)`: never the opaque
/// kind): `blended_material_state` with `SRC_ALPHA, ONE_MINUS_SRC_ALPHA`
/// on colour and alpha (`blend_func` sets both), every channel written,
/// depth tested (`LEQUAL`, reversed here) and not written, culled as the
/// model is (`render_active_camo_object_context`, halo3.dll 0x1806E4150).
pub fn camo_pass_state(two_sided: bool) -> PassState {
    let cull = if two_sided { CullKey::NONE } else { CullKey::BACK };
    PassState { cull, write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4], ..PassState::blended(BlendKey::new(blend_state(AlphaBlendMode::AlphaBlend))) }
}

/// `gen3_lit_pass`'s slot for a part whose mesh baked `kind`: ambient,
/// linear and quadratic are [`PRT_ENTRIES`] 0, 1 and 2; none draws the lit
/// pass.
pub fn prt_slot(kind: blam_sim::geometry::geometry_definitions::Gen3PrtKind) -> Option<usize> {
    use blam_sim::geometry::geometry_definitions::Gen3PrtKind;
    match kind {
        Gen3PrtKind::Ambient => Some(0),
        Gen3PrtKind::Linear => Some(1),
        Gen3PrtKind::Quadratic => Some(2),
        Gen3PrtKind::None => None,
    }
}

/// The text the GL preview's `pass_of` clamps after (`PRT_RAVI`): a
/// vertex's occlusion ratio, which only dims.
const PRT_RAVI: &str = "v_TEXCOORD7 = hlsl_result.prt_ravi_diff;";

/// `pass_of`'s `PRT_RAVI` patch on a translated vertex stage: the ratio
/// clamped to 1 right after it is written (the GL preview's own: the default
/// probe is lit nearly from one side, so on knobbly geometry a ratio of 100
/// would interpolate across pixels that are properly lit).
pub fn clamp_prt_ravi(stage: &str) -> String {
    stage.replace(PRT_RAVI, "v_TEXCOORD7 = hlsl_result.prt_ravi_diff;\n    v_TEXCOORD7.x = min(v_TEXCOORD7.x, 1.0);")
}

/// The camo pixel stage's read of what it hides, as the emitter writes
/// `active_camo_fx`'s `float3 true_scene_color= ldr_color;` (both back ends
/// alike: `Emitter::convert` truncates the same way).
const TRUE_SCENE_COLOR: &str = "vec3 l_true_scene_color = l_ldr_color.xyz;";

/// The camo pixel stage as the GL preview draws it (`gen3::shaders::pass`'s
/// `pass_of`, its `TRUE_SCENE_COLOR` patch): the game's camo reads the frame
/// ahead of its tone curve, the preview's copy of what lies behind has been
/// through it, so the read is the curve undone, the root of `1.5x - 0.5x³`.
/// A stage without the read is refused (a miss would draw the camo a curve
/// brighter than the oracle, silently).
pub fn undo_camo_tone_curve(stage: &str) -> Result<String, String> {
    if !stage.contains(TRUE_SCENE_COLOR) {
        return Err(format!("the camo stage has no `{TRUE_SCENE_COLOR}` to undo the tone curve on"));
    }
    Ok(stage.replace(TRUE_SCENE_COLOR, "vec3 l_true_scene_color = 2.0 * sin(asin(clamp(l_ldr_color.xyz, 0.0, 1.0)) / 3.0);"))
}

/// `k_ps_active_camo_factor` as `render_object_context` sets it (Ares
/// `render/render_objects.cpp` 1481-1486: the camo's strength, then
/// `g_screenspace_scale_x` and `_y`), fully on at unit scale. The GL
/// preview turns the third over (`[1, 1, -1, 0]`) because its screen runs
/// up; a wgpu pixel stage's screen runs down, as the game's does (the
/// emitter reads `gl_FragCoord`, top-left in wgpu, and `behind` is stored
/// top row first), so the game's own value stands.
pub const ACTIVE_CAMO_FACTOR: [f32; 4] = [1.0, 1.0, 1.0, 0.0];

/// The pass `entry` keeps its translation under, and the frame light it
/// draws (a [`DYNAMIC_LIGHTS`] entry), if any.
fn kept_entry(entry: EntryName) -> (EntryName, Option<usize>) {
    match DYNAMIC_LIGHTS.iter().position(|known| *known == entry) {
        Some(light) => (DYNAMIC_LIGHT, Some(light)),
        None => (entry, None),
    }
}

/// The GL preview's sampler for a texture (`gen3_apply_sampler`, and
/// `upload_image_linear` where the bake names none: a flat map wraps as its
/// image says, a cube clamps, a volume repeats, all trilinear).
pub fn sampler_state(texture: &Gen3Texture) -> SamplerState {
    match texture.sampler {
        Some(sampler) => baked_sampler(sampler),
        None => {
            let wrap = |repeat: bool| if repeat { wgpu::AddressMode::Repeat } else { wgpu::AddressMode::ClampToEdge };
            let address = match &*texture.image {
                Image::Flat(image) => [wrap(image.repeat_x), wrap(image.repeat_y), wgpu::AddressMode::Repeat],
                Image::Cube { .. } => [wgpu::AddressMode::ClampToEdge; 3],
                Image::Volume { .. } => [wgpu::AddressMode::Repeat; 3],
            };
            SamplerState { address, filter: Filter::Trilinear, anisotropy: 1, border: None, lod: [None; 2] }
        }
    }
}

/// `gen3_apply_sampler`: the border is transparent black; anisotropic
/// filters are trilinear with a limit; the third axis takes the first's
/// address.
pub fn baked_sampler(sampler: Sampler) -> SamplerState {
    let address = |mode| match mode {
        BitmapAddressMode::Clamp => wgpu::AddressMode::ClampToEdge,
        BitmapAddressMode::Mirror => wgpu::AddressMode::MirrorRepeat,
        BitmapAddressMode::BlackBorder => wgpu::AddressMode::ClampToBorder,
        _ => wgpu::AddressMode::Repeat,
    };
    let (filter, anisotropy) = match sampler.filter {
        BitmapFilterMode::Point => (Filter::Point, 1),
        BitmapFilterMode::Bilinear | BitmapFilterMode::LightprobeTextureArray => (Filter::Bilinear, 1),
        BitmapFilterMode::Anisotropic2Expensive => (Filter::Anisotropic, 2),
        BitmapFilterMode::Anisotropic3Expensive => (Filter::Anisotropic, 3),
        BitmapFilterMode::Anisotropic4Expensive => (Filter::Anisotropic, 4),
        _ => (Filter::Trilinear, 1),
    };
    let [u, v] = sampler.address.map(address);
    let border = [u, v].contains(&wgpu::AddressMode::ClampToBorder).then_some([0.0; 4]);
    SamplerState { address: [u, v, u], filter, anisotropy, border, lod: sampler.mips }
}

/// The next level of an RGBA8 image, `width` by `height`: each texel the
/// mean of the up to four it covers, as `glGenerateMipmap` box-filters,
/// sRGB texels in linear light and signed ones (already as two's complement
/// bytes) as signed values.
pub fn next_level(rgba: &[u8], width: usize, height: usize, texels: ImageTexels) -> (Vec<u8>, usize, usize) {
    let (w, h) = ((width / 2).max(1), (height / 2).max(1));
    let mut out = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let xs = [(2 * x).min(width - 1), (2 * x + 1).min(width - 1)];
            let ys = [(2 * y).min(height - 1), (2 * y + 1).min(height - 1)];
            for channel in 0..4 {
                let samples = ys.iter().flat_map(|&sy| xs.iter().map(move |&sx| rgba[(sy * width + sx) * 4 + channel]));
                let value = match texels {
                    ImageTexels::Srgb if channel < 3 => (linear_to_srgb(samples.map(|byte| srgb_to_linear(f32::from(byte) / 255.0)).sum::<f32>() / 4.0) * 255.0).round() as u8,
                    ImageTexels::Signed => {
                        let sum: f32 = samples.map(|byte| f32::from(byte as i8)).sum();
                        ((sum / 4.0).round().clamp(-128.0, 127.0) as i8) as u8
                    }
                    _ => {
                        let sum: u32 = samples.map(u32::from).sum();
                        ((sum + 2) / 4) as u8
                    }
                };
                out[(y * w + x) * 4 + channel] = value;
            }
        }
    }
    (out, w, h)
}

/// The engine's signed texels, biased by 128 in the decode, back as two's
/// complement bytes (`gl/texture.rs`, `signed_bytes`).
fn texel_bytes(rgba: &[u8], texels: ImageTexels) -> Vec<u8> {
    match texels {
        ImageTexels::Signed => rgba.iter().map(|byte| byte.wrapping_sub(128)).collect(),
        _ => rgba.to_vec(),
    }
}

/// `image` and its levels as one chain of RGBA8 bytes: the stored levels
/// (MIP-RULE: already cut to the whole ones), else, for an image no bitmap
/// stores, a generated chain to 1×1.
fn chain(rgba: &[u8], width: usize, height: usize, stored: Option<Vec<&[u8]>>, texels: ImageTexels) -> (Vec<u8>, u32) {
    let mut bytes = texel_bytes(rgba, texels);
    let mut mips = 1;
    match stored {
        Some(levels) => {
            for level in levels {
                bytes.extend(texel_bytes(level, texels));
                mips += 1;
            }
        }
        None => {
            let (mut level, mut w, mut h) = (texel_bytes(rgba, texels), width, height);
            while w > 1 || h > 1 {
                let (next, nw, nh) = next_level(&level, w, h, texels);
                bytes.extend_from_slice(&next);
                (level, w, h) = (next, nw, nh);
                mips += 1;
            }
        }
    }
    (bytes, mips)
}

/// The wgpu format a decoded image's texels upload as (`gl_format`).
fn texel_format(texels: ImageTexels) -> wgpu::TextureFormat {
    match texels {
        ImageTexels::Linear => wgpu::TextureFormat::Rgba8Unorm,
        ImageTexels::Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
        ImageTexels::Signed => wgpu::TextureFormat::Rgba8Snorm,
    }
}

/// Where upload storage puts DirectX cube face `f`: the game's slots
/// (`gpu/texture.rs`, `CUBE_FACE_SLOTS`), so storage holds +X +Y -X -Y +Z -Z.
const CUBE_STORAGE_ORDER: [usize; 6] = [0, 2, 1, 3, 4, 5];

/// A decoded map, uploaded as the GL preview uploads it (`upload_image_linear`).
struct ImageSource {
    image: Arc<Image>,
    texels: ImageTexels,
    mips: Option<Arc<[Image]>>,
}

impl TextureSource for ImageSource {
    fn load(&self) -> Result<OwnedTexture, String> {
        if !self.image.whole() {
            return Err("an image short of its size".to_owned());
        }
        // MIP-RULE: the levels the bitmap stores (the loader's, else its
        // decode's), up to one cut short, as `upload_image_linear` takes
        // them; a generated chain only for an image no bitmap stores.
        let levels = crate::rasterizer::rasterizer_textures::upload_levels(&self.image, self.mips.as_deref());
        let stored = levels.as_deref();
        let format = texel_format(self.texels);
        match &*self.image {
            Image::Flat(image) => {
                let levels = stored.map(|mips| {
                    mips.iter().filter_map(|mip| if let Image::Flat(mip) = mip { Some(mip.rgba.as_slice()) } else { None }).collect()
                });
                let (bytes, mips) = chain(&image.rgba, image.width, image.height, levels, self.texels);
                Ok(OwnedTexture::Raw {
                    format,
                    kind: TextureKind::D2,
                    width: image.width as u32,
                    height: image.height as u32,
                    mips,
                    order: SubresourceOrder::ChainMajor,
                    bytes,
                })
            }
            Image::Cube { size, faces } => {
                let mut bytes = Vec::new();
                let mut mips = 1;
                for face in CUBE_STORAGE_ORDER {
                    let levels = stored.map(|levels| {
                        levels
                            .iter()
                            .filter_map(|mip| if let Image::Cube { faces, .. } = mip { Some(faces[face].as_slice()) } else { None })
                            .collect()
                    });
                    let (face_bytes, face_mips) = chain(&faces[face], *size, *size, levels, self.texels);
                    bytes.extend(face_bytes);
                    mips = face_mips;
                }
                let side = *size as u32;
                Ok(OwnedTexture::Raw { format, kind: TextureKind::Cube, width: side, height: side, mips, order: SubresourceOrder::ChainMajor, bytes })
            }
            // A volume's stored levels (MIP-RULE), as GL uploads them; one
            // level for a volume no bitmap stores (its generated chain is not
            // ported: noise maps drawn near their own size).
            Image::Volume { width, height, depth, rgba } => {
                let mut bytes = texel_bytes(&rgba[..width * height * depth * 4], self.texels);
                let mut mips = 1;
                for level in stored.unwrap_or_default() {
                    if let Image::Volume { width, height, depth, rgba } = level {
                        bytes.extend(texel_bytes(&rgba[..width * height * depth * 4], self.texels));
                        mips += 1;
                    }
                }
                Ok(OwnedTexture::Raw {
                    format,
                    kind: TextureKind::D3(*depth as u32),
                    width: *width as u32,
                    height: *height as u32,
                    mips,
                    order: SubresourceOrder::ChainMajor,
                    bytes,
                })
            }
        }
    }
}

/// A game bitmap's stored blocks
/// ([`blam_sim::bitmaps::bitmap_stored::StoredBlocks`]) as a
/// binding views them, uploaded as stored: `upload_texture` takes them
/// natively, or decodes them where the device cannot sample the format.
/// Holds the registered blocks its key names by address.
pub struct StoredBlocksSource {
    blocks: blam_sim::bitmaps::bitmap_stored::StoredBlocks,
    _keyed: Arc<blam_sim::bitmaps::bitmap_stored::StoredBlocks>,
    /// Bound to a cube sampler, a flat image reads zero.
    empty_cube: bool,
    /// Bound to a flat sampler, a cube reads its first face.
    first_face: bool,
}

/// `image`'s stored blocks as a texture read as `texels` mean it: its key
/// and source, where its decode came from a game bitmap (a flat, or a cube
/// or volume where `cube` allows), the image's texels never decoded on the
/// CPU.
pub fn stored_blocks_texture(image: &Image, texels: ImageTexels, cube: bool) -> Option<(TextureKey, Arc<dyn TextureSource>)> {
    stored_blocks_for_binding(image, texels, cube, None)
}

/// [`stored_blocks_texture`] for a sampler that declares `binding`. The games
/// bind the bitmap's own view, whatever the shader declares (halo3.dll
/// 0x18028827C; Reach Sapien 0x140B5B160; Halo 4 Sapien 0x140C762B0; H2AMP
/// Sapien 0x140C74930). What the two shapes named here then read is
/// `BitmapSource`'s rule for the BSP materials; any other pair is the texture
/// cache's (`get_or_upload_noting`).
fn stored_blocks_for_binding(image: &Image, texels: ImageTexels, cube: bool, binding: Option<InterfaceTextureKind>) -> Option<(TextureKey, Arc<dyn TextureSource>)> {
    let registered = blam_sim::bitmaps::bitmap_stored::stored_blocks(image).filter(|blocks| cube || (!blocks.cube && blocks.depth.is_none()))?;
    // A 2D use of the same image (ODST hub_panels' detail_map) must keep its
    // stored blocks and key.
    let empty_cube = binding == Some(InterfaceTextureKind::Cube) && !registered.cube && registered.depth.is_none() && registered.array.is_none();
    let first_face = binding == Some(InterfaceTextureKind::D2) && registered.cube;
    let suffix = if empty_cube { ":empty-cube" } else if first_face { ":face0" } else { "" };
    let key = TextureKey::new(&format!("<blocks {:x}>\\{texels:?}{suffix}", Arc::as_ptr(&registered) as usize), 0);
    let source = StoredBlocksSource { blocks: registered.viewed_as(texels), _keyed: registered, empty_cube, first_face };
    Some((key, Arc::new(source)))
}

impl TextureSource for StoredBlocksSource {
    fn load(&self) -> Result<OwnedTexture, String> {
        if self.empty_cube {
            return crate::render::views::render_player_view::mismatched_bitmap(&self.blocks.path, TextureKind::D2, InterfaceTextureKind::Cube);
        }
        if self.first_face {
            // ODST sc150's skyscraper_glass binds a cube to the flat, fisheye
            // sampler. Like the BSP path, upload only its +X mip chain.
            return crate::rasterizer::rasterizer_textures::flat_cube_face(&self.blocks);
        }
        self.blocks.load()
    }

    /// The bitmap and image its key names only by address.
    fn describe(&self) -> Option<String> {
        Some(format!("{} #{}", self.blocks.path, self.blocks.index))
    }
}

/// One texel of `rgba` in every layer of `kind`: what a sampler reads where
/// its map is not drawn (`SamplerFallbacks`: white flat, black cube, volume
/// and array).
struct SolidSource {
    kind: InterfaceTextureKind,
}

impl SolidSource {
    fn rgba(kind: InterfaceTextureKind) -> [u8; 4] {
        match kind {
            InterfaceTextureKind::D2 => [255; 4],
            _ => [0, 0, 0, 255],
        }
    }
}

impl TextureSource for SolidSource {
    fn load(&self) -> Result<OwnedTexture, String> {
        let kind = match self.kind {
            InterfaceTextureKind::D2 => TextureKind::D2,
            InterfaceTextureKind::D2Array => TextureKind::D2Array(1),
            InterfaceTextureKind::Cube => TextureKind::Cube,
            InterfaceTextureKind::D3 => TextureKind::D3(1),
        };
        let bytes = Self::rgba(self.kind).repeat(kind.layers() as usize);
        Ok(OwnedTexture::Raw {
            format: wgpu::TextureFormat::Rgba8Unorm,
            kind,
            width: 1,
            height: 1,
            mips: 1,
            order: SubresourceOrder::ChainMajor,
            bytes,
        })
    }
}

/// A texture as a pass binds it: its key, where its pixels come from, and
/// the sampler state it asks for.
pub type BoundTexture = (TextureKey, Arc<dyn TextureSource>, SamplerState);

/// The texture a pass's sampler `name` reads, the GL preview's way
/// (`draw_pass`'s texture loop): the albedo pass's targets, the material's
/// own map (the image an animation picks, as `uploaded_key` does) as a
/// sampler of `kind` reads it (`gen3_texture_for_binding`), or the fallback
/// for its kind.
pub fn material_texture(gen3: &Gen3Material, name: &str, kind: InterfaceTextureKind, frame: Option<usize>) -> BoundTexture {
    let target = match name {
        "albedo_texture" | "ps_view_albedo" => Some(ALBEDO_TARGET),
        "normal_texture" | "ps_view_normal" => Some(NORMAL_TARGET),
        _ => None,
    };
    if let Some(target) = target {
        let texture = MaterialTexture::frame(target, SamplerState::point_clamp());
        return (texture.key, texture.source, texture.sampler);
    }
    if let Some(texture) = gen3.textures.iter().find(|texture| texture.uniform == name) {
        return gen3_texture_for_binding(texture, frame, Some(kind));
    }
    let key = TextureKey::new(&format!("<halo3 solid {kind:?}>"), 0);
    let sampler = SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Point, anisotropy: 1, border: None, lod: [None; 2] };
    (key, Arc::new(SolidSource { kind }), sampler)
}

/// [`material_texture`] for Reach's and Halo 4's materials, whose array
/// parameters are bound apart: any other array binding reads the black array
/// (`TextureKind::FlatArray => black_array`).
pub(crate) fn bound_texture(gen3: &Gen3Material, name: &str, kind: InterfaceTextureKind, frame: Option<usize>) -> BoundTexture {
    // No uniform and no frame target is named "": the fallback of `kind`.
    material_texture(gen3, if kind == InterfaceTextureKind::D2Array { "" } else { name }, kind, frame)
}

/// [`MaterialPasses::animated_images`] of `gen3`: every image of each
/// texture a `FrameIndex` function animates (no other holds frames), as
/// `bound` binds it wherever one of its passes' `interfaces` reads it.
pub(crate) fn visit_frame_images<'a>(
    gen3: &Gen3Material,
    interfaces: impl Iterator<Item = &'a WgpuInterface>,
    bound: impl Fn(&TextureBinding, usize) -> MaterialTexture,
    visit: &mut dyn FnMut(MaterialTexture, InterfaceTextureKind),
) {
    let mut seen = std::collections::HashSet::new();
    for binding in interfaces.flat_map(|interface| &interface.textures) {
        let Some(texture) = gen3.textures.iter().find(|texture| texture.uniform == binding.name) else { continue };
        if !texture.frames.is_empty() && seen.insert((&binding.name, binding.kind)) {
            for image in 0..texture.frames.len() {
                visit(bound(binding, image), binding.kind);
            }
        }
    }
}

/// The level stages whose draws may sample the scene depth: the two
/// transparent sorts, which hold it read-only (`level_frame::halo3_frame`).
const DEPTH_READ_ONLY_STAGES: [&str; 2] = [crate::render::views::render_player_view::SKY_TRANSPARENTS_STAGE, "halo3 transparents"];

/// Whether a draw in `stage` from `view` binds the scene depth for the soft
/// fade: a transparent sort of the level, drawn by the free camera, whose
/// depth (`near / distance`, no far plane, near [`FLYING_CAMERA_NEAR`]) is the
/// form `common.fx`'s patched `z_to_w` reads ([`INCLUDE_PATCHES`]).
///
/// [`FLYING_CAMERA_NEAR`]: blam_sim::camera::flying_camera::FLYING_CAMERA_NEAR
/// [`INCLUDE_PATCHES`]: blam_shade::shader_compiler::shader_include_gen3::INCLUDE_PATCHES
pub fn soft_fade_reads_depth(stage: &str, view: &View) -> bool {
    use blam_sim::camera::flying_camera::FLYING_CAMERA_NEAR;
    let p = &view.projection;
    DEPTH_READ_ONLY_STAGES.contains(&stage)
        && direct_depth_decode(view).is_some()
        && p[2][2] == 0.0
        && (p[3][2] - FLYING_CAMERA_NEAR).abs() <= FLYING_CAMERA_NEAR * 1e-5
}

/// How the frame's depth `d` turns back into the distance along the view
/// for `view`, when its matrix writes depth itself ([`DepthConvention::Direct`])
/// with a perspective w (`w = −z_view`): `(a, b)` with `1 / distance = a +
/// b·d`. The matrix writes `d = −A + B / distance` (`A` = `[2][2]`, `B` =
/// `[3][2]`), so `a = A / B`, `b = 1 / B`; the free camera's reversed
/// projection with no far plane gives `(0, 1 / near)`. `None` for the GL
/// form or a matrix of another shape. Reach's `depth constants` extern and
/// Halo 4's `psDepthConstants` are written from it.
pub fn direct_depth_decode(view: &View) -> Option<(f32, f32)> {
    let p = &view.projection;
    let perspective = p[2][3] == -1.0 && p[3][3] == 0.0 && p[0][3] == 0.0 && p[1][3] == 0.0;
    let b = p[3][2];
    (view.depth == DepthConvention::Direct && perspective && b.abs() > 1e-12).then(|| (p[2][2] / b, 1.0 / b))
}

/// `textures` (a pass's, one per `bindings`, in that order) with the soft fade's `depth_map`
/// on the scene depth, as the game binds it while it draws transparents
/// (`apply_soft_fade_on` samples it at the pixel: `use_soft_z` fades a
/// surface by how far in front of the depth it lies). Left unbound it was
/// the white placeholder, depth 1, the near plane, so every `use_soft_z`
/// surface faded out whole: s3d_lockout's lightning, storm clouds and
/// smoke. A material with a bitmap of its own by that name keeps it.
pub fn bind_soft_fade_depth<'a>(bindings: impl IntoIterator<Item = &'a TextureBinding>, own: &[Gen3Texture], textures: &mut [MaterialTexture]) {
    use blam_shade::shader_compiler::shader_include_gen3::SOFT_FADE_DEPTH;
    if own.iter().any(|texture| texture.uniform == SOFT_FADE_DEPTH) {
        return;
    }
    for (binding, texture) in bindings.into_iter().zip(textures.iter_mut()) {
        if binding.name == SOFT_FADE_DEPTH && binding.kind == InterfaceTextureKind::D2 {
            *texture = MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp());
        }
    }
}

/// `texture` as a pass binds it, at image `frame` of its frames (an
/// animation's pick; `None` the image itself, with its stored levels).
pub fn gen3_texture(texture: &Gen3Texture, frame: Option<usize>) -> BoundTexture {
    gen3_texture_for_binding(texture, frame, None)
}

/// [`gen3_texture`] for a sampler that declares `binding`, where the pass is
/// known: a bitmap of another shape binds its own view all the same, and
/// reads what [`stored_blocks_for_binding`] says.
pub(crate) fn gen3_texture_for_binding(texture: &Gen3Texture, frame: Option<usize>, binding: Option<InterfaceTextureKind>) -> BoundTexture {
    let index = frame.filter(|at| *at < texture.frames.len());
    let image = index.map_or_else(|| texture.image.clone(), |at| texture.frames[at].clone());
    // A chosen image has no stored levels of its own here.
    let mips = if index.is_some() { None } else { texture.mips.clone() };
    // A game bitmap goes up as its stored blocks, at full size with every
    // level, as the engines upload it (H4-WARTHOG); the decode is for what
    // has none.
    if let Some((key, source)) = stored_blocks_for_binding(&image, texture.texels, true, binding) {
        return (key, source, sampler_state(texture));
    }
    let key = TextureKey::new(
        &format!("<halo3 image {:x}>\\{:?}{}", Arc::as_ptr(&image) as usize, texture.texels, if mips.is_some() { " stored" } else { "" }),
        index.unwrap_or(0) as u32,
    );
    let source: Arc<dyn TextureSource> = Arc::new(ImageSource { image, texels: texture.texels, mips });
    (key, source, sampler_state(texture))
}

/// The shield noise `settings` binds at sampler `binding`, as `draw_pass`
/// finds it: by the source name, a `LocalTexture_` prefix stripped
/// (`LOCAL_SAMPLER_2D(shield_impact_noise_texture1, 0)` translates as
/// `LocalTexture_shield_impact_noise_texture1`).
pub fn shield_noise<'a>(settings: &'a blam_sim::render_methods::render_method_types::Gen3ShieldSettings, binding: &str) -> Option<&'a Gen3Texture> {
    let bare = crate::render::render::explicit_sampler_name(binding);
    settings.textures.iter().find(|texture| texture.uniform == bare)
}

/// A light's gel as the GL preview uploads it (`upload_image_linear` of
/// the gel, sRGB, no stored levels, no bake sampler: wrapped as the image
/// says, trilinear over a generated chain).
fn gel_texture(gel: &Arc<Image>) -> BoundTexture {
    let key = TextureKey::new(&format!("<halo3 gel {:x}>", Arc::as_ptr(gel) as usize), 0);
    let wrap = |repeat: bool| if repeat { wgpu::AddressMode::Repeat } else { wgpu::AddressMode::ClampToEdge };
    let address = match &**gel {
        Image::Flat(image) => [wrap(image.repeat_x), wrap(image.repeat_y), wgpu::AddressMode::Repeat],
        Image::Cube { .. } => [wgpu::AddressMode::ClampToEdge; 3],
        Image::Volume { .. } => [wgpu::AddressMode::Repeat; 3],
    };
    let sampler = SamplerState { address, filter: Filter::Trilinear, anisotropy: 1, border: None, lod: [None; 2] };
    // A gel from a game bitmap goes up as its stored levels, as the game
    // creates every bitmap texture (MIP-RULE; H4-WARTHOG).
    if let Some((key, source)) = stored_blocks_texture(gel, ImageTexels::Srgb, true) {
        return (key, source, sampler);
    }
    (key, Arc::new(ImageSource { image: Arc::clone(gel), texels: ImageTexels::Srgb, mips: None }), sampler)
}

/// The sampler states a material's textures share slots by (S-2's
/// `states`): each texture of the material named with the id of its state,
/// the same id for equal states. Textures the material has not (the frame's
/// targets, fallbacks) are left out and get slots of their own.
pub fn sampler_groups(gen3: &Gen3Material) -> Vec<(String, u32)> {
    let mut states: Vec<SamplerState> = Vec::new();
    gen3.textures
        .iter()
        .map(|texture| {
            let state = sampler_state(texture);
            let id = states.iter().position(|known| *known == state).unwrap_or_else(|| {
                states.push(state);
                states.len() - 1
            });
            (texture.uniform.clone(), id as u32)
        })
        .collect()
}

/// A value one member of a block takes.
#[derive(Debug, Clone, PartialEq)]
pub enum MemberValue {
    Value(Gen3Value),
    /// A 4×4 matrix in the GL preview's upload order (`uniform_matrix_4_f32_slice`
    /// with no transpose): column-major, as std140 keeps a `mat4`.
    Matrix([f32; 16]),
}

fn put(bytes: &mut [u8], at: usize, word: [u8; 4]) {
    if let Some(slot) = bytes.get_mut(at..at + 4) {
        slot.copy_from_slice(&word);
    }
}

/// `value` written into `bytes` at `member`'s place, as the GL preview's
/// `set_value` would set it: floats into float members, an integer into a
/// float (converted), int or uint scalar, a float into an int scalar
/// (truncated), rows into an array of `vec4` (or into the `.x` of a widened
/// scalar array). A pairing `set_value` ignores is left zero.
pub fn write_member(bytes: &mut [u8], member: &UniformMember, value: &MemberValue) {
    let at = member.offset as usize;
    let float = |bytes: &mut [u8], at: usize, value: f32| put(bytes, at, value.to_le_bytes());
    match (member.ty, value) {
        (ValueType::Mat4, MemberValue::Matrix(m)) => {
            #[cfg(target_endian = "little")]
            if let Some(dst) = bytes.get_mut(at..at + 64) {
                dst.copy_from_slice(bytemuck::bytes_of(m));
                return;
            }
            for (i, v) in m.iter().enumerate() {
                float(bytes, at + i * 4, *v);
            }
        }
        (ty, MemberValue::Value(Gen3Value::FloatArray(rows))) if member.count > 1 || matches!(ty, ValueType::Vec4) => {
            let width = match ty {
                ValueType::Float => 1,
                ValueType::Vec2 => 2,
                ValueType::Vec3 => 3,
                ValueType::Vec4 => 4,
                _ => return,
            };
            let stride = member.stride.max(16) as usize;
            #[cfg(target_endian = "little")]
            if width == 4 && stride == 16 {
                let data = bytemuck::cast_slice::<_, u8>(&rows[..rows.len().min(member.count as usize)]);
                if let Some(dst) = bytes.get_mut(at..at + data.len()) {
                    dst.copy_from_slice(data);
                    return;
                }
            }
            for (i, row) in rows.iter().take(member.count as usize).enumerate() {
                for (c, v) in row.iter().take(width).enumerate() {
                    float(bytes, at + i * stride + c * 4, *v);
                }
            }
        }
        (ValueType::Float, MemberValue::Value(Gen3Value::Floats(v))) => float(bytes, at, v[0]),
        (ValueType::Vec2, MemberValue::Value(Gen3Value::Floats(v))) => (0..2).for_each(|c| float(bytes, at + c * 4, v[c])),
        (ValueType::Vec3, MemberValue::Value(Gen3Value::Floats(v))) => (0..3).for_each(|c| float(bytes, at + c * 4, v[c])),
        (ValueType::Vec4, MemberValue::Value(Gen3Value::Floats(v))) => (0..4).for_each(|c| float(bytes, at + c * 4, v[c])),
        (ValueType::Float, MemberValue::Value(Gen3Value::Integer(v))) => float(bytes, at, *v as f32),
        (ValueType::UInt, MemberValue::Value(Gen3Value::Integer(v))) => put(bytes, at, (*v as u32).to_le_bytes()),
        (ValueType::Int, MemberValue::Value(Gen3Value::Integer(v))) => put(bytes, at, v.to_le_bytes()),
        (ValueType::UInt, MemberValue::Value(Gen3Value::Floats(v))) => put(bytes, at, (v[0] as i32 as u32).to_le_bytes()),
        (ValueType::Int, MemberValue::Value(Gen3Value::Floats(v))) => put(bytes, at, (v[0] as i32).to_le_bytes()),
        _ => {}
    }
}

/// The node rows a block's `Nodes` (`count` rows, three a node) holds: the
/// pose's rows, each node placed by `transform` (the object's, a 4×3
/// column-major matrix; `None` where it stands at the origin), up to the
/// spare node, which stays at `transform` for geometry on no node (the GL
/// preview's `nodes`, and its `STILL_NODE_SLOT` patch).
pub fn node_rows(count: usize, pose: &[[f32; 4]], transform: Option<&[f32; 12]>) -> Vec<[f32; 4]> {
    let nodes = count / 3;
    let mut rows = vec![[0.0f32; 4]; nodes * 3];
    for node in 0..nodes {
        for row in 0..3 {
            rows[node * 3 + row][row] = 1.0;
        }
    }
    let spare = nodes.saturating_sub(1) * 3;
    let length = pose.len().min(spare);
    rows[..length].copy_from_slice(&pose[..length]);
    if let Some(t) = transform {
        // A row of the node's 3×4 matrix maps local to its parent; world =
        // T · node, rows of T from its columns.
        // All unused nodes have identical input. Compute one transformed
        // identity (including the spare), then repeat its exact bytes.
        let unique = (length.div_ceil(3) + 1).min(nodes);
        for node in rows[..unique * 3].chunks_mut(3) {
            let original = [node[0], node[1], node[2]];
            for (r, out) in node.iter_mut().enumerate() {
                let tr = [t[r], t[3 + r], t[6 + r], t[9 + r]];
                for (c, value) in out.iter_mut().enumerate() {
                    let translation = if c == 3 { tr[3] } else { 0.0 };
                    *value = tr[0] * original[0][c] + tr[1] * original[1][c] + tr[2] * original[2][c] + translation;
                }
            }
        }
        if unique < nodes {
            let first = (unique - 1) * 3;
            let identity = [rows[first], rows[first + 1], rows[first + 2]];
            rows[unique * 3..].as_chunks_mut::<3>().0.fill(identity);
        }
    }
    rows
}

/// What one object's passes read this frame: the engine's globals by
/// uniform name, the camera's matrices as the GL preview uploads them, and
/// the object's own state.
#[derive(Debug, Clone, Default)]
pub struct Halo3ObjectValues {
    /// `View_Projection`: the GL preview's `view_projection(camera)`, or a
    /// level view's matrix (whose depth convention the material was built
    /// for).
    pub view_projection: [f32; 16],
    /// `View`: forward, left, up and the eye in its columns (`view_matrix`).
    pub view: [f32; 16],
    pub camera_to_world: [f32; 16],
    /// The pose, three rows a node; empty for the bind pose.
    pub pose: Vec<[f32; 4]>,
    /// The object's placement (4×3, column major); `None` at the origin.
    pub transform: Option<[f32; 12]>,
    pub change_colors: [[f32; 3]; 4],
    /// The engine's globals (`plain_frame_values`) by uniform name, for the
    /// names [`Halo3Material::uniform_names`] gives.
    pub globals: HashMap<String, Gen3Value>,
    /// `bound_sphere`: centre and radius.
    pub bound_sphere: [f32; 4],
    pub time: f32,
    /// The object owning the material (0 the opened one), for animations.
    pub owner: u8,
    /// The owner's function values, which animations read.
    pub functions: Option<FunctionValues>,
    /// The frame's object lights, lit this frame, in the order the
    /// [`DYNAMIC_LIGHTS`] entries draw them (empty: none).
    pub lights: Arc<[Halo3PassLight]>,
    /// The frame's self shadow, which the self shadow passes read (`None`:
    /// off).
    pub self_shadow: Option<crate::render::render_lightmap_shadows::Halo3SelfShadow>,
    /// The frame target holding what the object hides (`Gen3Targets::behind`,
    /// copied before the object drew), which `scene_ldr_texture` and a
    /// material's screen maps read (`draw_pass`'s texture loop): the camo
    /// frame's (SW-H3c); `None` binds the plain fallback.
    pub behind: Option<TargetRef>,
    /// The shield impact this material's object draws this frame, if its
    /// shield shows (`shield_impact`'s per-object rule); `None`: no shield.
    pub shield: Option<Halo3ShieldDraw>,
}

/// What a material's shield impact pass reads beyond the frame's values
/// (`ShieldImpactDraw`, `draw_pass`'s shield values): the settings that win
/// (the object's model's own, else the global ones the material carries),
/// `shield_dynamic_quantities` (`gen3_shield_quantities`) and the object's
/// posed `bound_sphere` (`gen3_bound_sphere`; `None` keeps the preview's).
#[derive(Debug, Clone)]
pub struct Halo3ShieldDraw {
    pub settings: Arc<blam_sim::render_methods::render_method_types::Gen3ShieldSettings>,
    pub quantities: [f32; 4],
    pub bound: Option<[f32; 4]>,
}

/// What a level object's draws read beyond the view and the probe (B-7's
/// `LevelObject`): its change colours (the permutation it was given),
/// its world bounding sphere (`bound_sphere`), and its function values at
/// rest, which the render method's animations read by name: every name its
/// definition's functions make or read, evaluated as the game does
/// (`Halo3LevelObjects::function_values_at_rest`, Halo 3's exporters), and
/// a device's `position` and `power`. A name its functions never reach
/// (one a shader alone reads straight from the type) reads 0
/// `[not followed: the type's exporters are not listed into the map]`.
#[derive(Debug, Clone)]
pub struct Halo3LevelObjectState {
    pub change_colors: [[f32; 3]; 4],
    pub bound_sphere: [f32; 4],
    pub functions: Option<FunctionValues>,
    /// A turning gear machine's pose on the scene clock
    /// (`device_animation`); none draws the default pose.
    pub animation: Option<Arc<blam_sim::devices::devices::DeviceAnimation>>,
    /// Its functions on the scene clock, when they move
    /// ([`Self::functions_at`]).
    pub live: Option<Arc<blam_sim::objects::object_functions::live::LiveObject>>,
}

impl Halo3LevelObjectState {
    /// Each of `objects`' values, by object index.
    pub fn of(objects: &crate::render::render_objects::Halo3LevelObjects) -> Arc<[Self]> {
        Self::of_animated(objects, &[])
    }

    /// [`Self::of`], each object posed by its entry of `animations` (by
    /// object index; past its end, none).
    pub fn of_animated(objects: &crate::render::render_objects::Halo3LevelObjects, animations: &[Option<Arc<blam_sim::devices::devices::DeviceAnimation>>]) -> Arc<[Self]> {
        objects
            .objects
            .iter()
            .enumerate()
            .map(|(index, o)| {
                let c = o.sphere.center;
                let definition = objects.definition_of(index);
                let own = definition.is_some_and(|d| d.functions.is_some());
                let device = blam_sim::devices::devices::DeviceFunctions::of(objects, index);
                let functions = match (&device, o.device) {
                    (Some(device), Some(d)) => Some(device.values_at(d.position, blam_sim::objects::lights::OBJECT_FUNCTION_TIME)),
                    _ => own.then(|| objects.function_values_at_rest(index, &[], blam_sim::objects::lights::OBJECT_FUNCTION_TIME)),
                };
                Self {
                    change_colors: o.change_colors,
                    bound_sphere: [c[0], c[1], c[2], o.sphere.radius],
                    functions,
                    live: objects.live.get(index).cloned(),
                    animation: animations.get(index).cloned().flatten(),
                }
            })
            .collect()
    }
}

impl Halo3LevelObjectState {
    /// The object's function values at scene time `time`: those that move
    /// then (a turning gear's, loose equipment's, a periodic function's),
    /// else the rest values.
    pub fn functions_at(&self, time: f32) -> Option<FunctionValues> {
        match &self.live {
            Some(live) => Some(FunctionValues::clone(&live.values_at(time))),
            None => self.functions.clone(),
        }
    }

    /// The function values a draw of `pick` reads at scene time `time` from
    /// the level's `objects` ([`Self::functions_at`] of the object it names);
    /// none without a table, for a draw that is no object's, or for an
    /// object with no functions (Reach's and Halo 4's level materials).
    pub fn functions_for(objects: Option<&[Self]>, pick: Option<crate::render::render_instance::PickId>, time: f32) -> Option<FunctionValues> {
        objects.and_then(|objects| Self::for_pick(objects, pick).functions_at(time))
    }

    /// The values of the object `pick` names, else the default (a draw
    /// that is no object's, or past the table).
    pub fn for_pick(objects: &[Self], pick: Option<crate::render::render_instance::PickId>) -> Self {
        match pick.map(|p| p.decode()) {
            Some(crate::render::render_picking::Picked::Object(index)) => objects.get(index as usize).cloned().unwrap_or_default(),
            _ => Self::default(),
        }
    }
}

impl Default for Halo3LevelObjectState {
    /// White change colours, a unit sphere at the origin, no functions
    /// (what a draw with no object takes).
    fn default() -> Self {
        Self { change_colors: [[1.0; 3]; 4], bound_sphere: [0.0, 0.0, 0.0, 1.0], functions: None, animation: None, live: None }
    }
}

/// `View`: forward, left, up and the eye in its columns, rowed for HLSL
/// (`gen3::pipeline::uniforms::view_matrix`); and `Camera_To_World`: right,
/// up, backward and the eye (`camera_to_world`), from `forward`, `up` and
/// `eye`.
pub fn camera_matrices(forward: [f32; 3], up: [f32; 3], eye: [f32; 3]) -> ([f32; 16], [f32; 16]) {
    // forward × up is right (y × z = x in the preview's frame).
    let right = [forward[1] * up[2] - forward[2] * up[1], forward[2] * up[0] - forward[0] * up[2], forward[0] * up[1] - forward[1] * up[0]];
    let columns = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
        let mut matrix = [0.0; 16];
        for row in 0..3 {
            matrix[row * 4] = a[row];
            matrix[row * 4 + 1] = b[row];
            matrix[row * 4 + 2] = c[row];
            matrix[row * 4 + 3] = eye[row];
        }
        matrix[15] = 1.0;
        matrix
    };
    let left = right.map(|x| -x);
    let backward = forward.map(|x| -x);
    (columns(forward, left, up), columns(right, up, backward))
}

/// What the engine's globals hold for an object in a level drawn from
/// `view`, by uniform name: `frame_value`'s constants (`gen3/pipeline/
/// uniforms.rs`, Halo 3's), the eye and target size from the view, and the
/// probe's lighting constants and dominant light (`light`; the GL preview's
/// defaults without one).
pub fn level_global(name: &str, view: &View, light: Option<&Halo3ObjectLight>) -> Option<Gen3Value> {
    let floats = |value: [f32; 4]| Some(Gen3Value::Floats(value));
    if let Some(index) = name
        .strip_prefix("p_lighting_constant_")
        .or_else(|| name.strip_prefix("v_lighting_constant_"))
        .and_then(|index| index.parse::<usize>().ok())
    {
        return light.and_then(|light| light.constants.get(index).copied()).and_then(floats);
    }
    let [width, height] = view.size.map(|side| side.max(1) as f32);
    let eye = view.position;
    match name {
        "v_always_true" | "p_shader_pc_specular_enabled" | "actually_calc_albedo" | "pixel_kill_enabled" => Some(Gen3Value::Integer(1)),
        "Position_Compression_Scale" | "fade" => floats([1.0; 4]),
        "screenspace_xform" | "UV_Compression_Scale_Offset" | "ps_global_viewport_res_multipliers" => floats([1.0, 1.0, 0.0, 0.0]),
        // `DOMINANT_DIRECTION` and `DOMINANT_INTENSITY` where no probe lights it.
        "k_ps_dominant_light_direction" => {
            floats(light.map_or([0.0, 0.0, -1.0, 1.0], |l| [l.sample.dominant_direction[0], l.sample.dominant_direction[1], l.sample.dominant_direction[2], 1.0]))
        }
        "k_ps_dominant_light_intensity" => {
            floats(light.map_or([1.0; 4], |l| [l.sample.dominant_intensity[0], l.sample.dominant_intensity[1], l.sample.dominant_intensity[2], 1.0]))
        }
        "Camera_Position_PS" => floats([eye[0], eye[1], eye[2], 0.0]),
        "g_exposure" => floats([blam_sim::render::render_exposure::H3_RENDER_EXPOSURE, 128.0, 1.0, 1.0]),
        "g_alt_exposure" => floats([1.0, blam_sim::render::render_exposure::H3_RENDER_EXPOSURE, 0.0, 0.0]),
        "v_atmosphere_constant_1" => floats([0.0, 0.0, 0.0, -1.0]),
        "dynamic_environment_blend" => floats([1.0, 0.0, 0.0, 0.0]),
        "sprite" => floats([0.0, 0.0, 1.0, 1.0]),
        "simple_light_count" | "dynamic_light_shadowing" => Some(Gen3Value::Integer(0)),
        "ps_global_viewport_res" | "ps_global_render_resolution" | "texture_size" => floats([width, height, 0.0, 0.0]),
        "ps_global_render_pixel_size" => floats([1.0 / width, 1.0 / height, 0.0, 0.0]),
        "ps_global_viewport_bounds_uv" => floats([0.0, 0.0, 1.0, 1.0]),
        "k_ps_active_camo_factor" => floats(ACTIVE_CAMO_FACTOR),
        _ => None,
    }
}

/// What a level view gives an object draw over [`level_global`], by
/// uniform name: the seven `v_atmosphere_constant_*` (`atmosphere`, the
/// constants its render method fogs with: `Halo3LevelState::fog_constants`)
/// and the view's camera fx exposure (`g_exposure`, `g_alt_exposure` and
/// their `v_` twins, which the structure's draws read too:
/// `level_frame::halo3_global`). The game keeps one set of these per view
/// for every render method; without them an object (and the sky object)
/// drew unfogged at the fixed exposure.
pub fn level_view_value(name: &str, globals: &Halo3ViewGlobals, atmosphere: &AtmosphereConstants) -> Option<Gen3Value> {
    if let Some(n) = name.strip_prefix("v_atmosphere_constant_") {
        let index = if n == "extra" { 6 } else { n.parse::<usize>().ok()? };
        return atmosphere.get(index).copied().map(Gen3Value::Floats);
    }
    match name {
        "g_exposure" | "v_exposure" => Some(Gen3Value::Floats(globals.camera_fx.g_exposure())),
        "g_alt_exposure" | "v_alt_exposure" => Some(Gen3Value::Floats(globals.camera_fx.g_alt_exposure())),
        // `simple_lights.fx`: the view's simple lights, over `level_global`'s none.
        "simple_light_count" => Some(Gen3Value::Integer(globals.simple_lights.count as i32)),
        "simple_lights" => Some(Gen3Value::FloatArray(globals.simple_lights.rows.to_vec())),
        _ => None,
    }
}

/// One entry's pass and what it reads.
struct EntryPass {
    entry: EntryName,
    pass: PassRef,
    interface: Arc<WgpuInterface>,
    fixed_textures: Option<Halo3FixedTextures>,
}

struct Halo3FixedTextures {
    bindings: Vec<usize>,
    textures: Mutex<Option<(u64, Vec<MaterialTexture>)>>,
    reads_behind: bool,
    reads_gel: bool,
    soft_fade_slots: Vec<usize>,
}

impl Halo3FixedTextures {
    fn new(gen3: &Gen3Material, interface: &WgpuInterface) -> Option<Self> {
        use blam_shade::shader_compiler::shader_include_gen3::SOFT_FADE_DEPTH;

        let mut bindings: Vec<_> = (0..interface.textures.len()).collect();
        bindings.sort_by_key(|&index| interface.textures[index].binding);
        let mut reads_behind = false;
        let mut reads_gel = false;
        let mut soft_fade_slots = Vec::new();
        let owns_depth = gen3.textures.iter().any(|texture| texture.uniform == SOFT_FADE_DEPTH);
        for (slot, &index) in bindings.iter().enumerate() {
            let binding = &interface.textures[index];
            let name = &binding.name;
            let has_frames = gen3.textures.iter().find(|texture| texture.uniform == *name).is_some_and(|texture| !texture.frames.is_empty());
            if has_frames && gen3.animations.iter().any(|animation| animation.writes == Gen3Animated::Frame && animation.uniform == *name) {
                return None;
            }
            reads_behind |= name == SCENE_LDR_TEXTURE || gen3.screen_maps.iter().any(|map| name.ends_with(map.as_str()));
            reads_gel |= name == GEL_TEXTURE;
            if !owns_depth && name == SOFT_FADE_DEPTH && binding.kind == InterfaceTextureKind::D2 {
                soft_fade_slots.push(slot);
            }
        }
        Some(Self { bindings, textures: Mutex::new(None), reads_behind, reads_gel, soft_fade_slots })
    }

    fn resolve(&self, gen3: &Gen3Material, interface: &WgpuInterface) -> Vec<MaterialTexture> {
        let mut cached = self.textures.lock().unwrap_or_else(PoisonError::into_inner);
        // The plans are fixed, but the bitmap registry (and its test control)
        // can change which key and source the same image resolves to.
        let generation = blam_sim::bitmaps::bitmap_stored::stored_blocks_generation();
        if let Some((_, textures)) = cached.as_ref().filter(|(known, _)| *known == generation) {
            return textures.clone();
        }
        let textures: Vec<_> = self.bindings.iter().map(|&index| {
            let binding = &interface.textures[index];
            let (key, source, sampler) = material_texture(gen3, &binding.name, binding.kind, None);
            MaterialTexture { key, source, sampler }
        }).collect();
        *cached = Some((generation, textures.clone()));
        textures
    }
}


/// A Halo 3 render method drawn on an object, with the GL preview's
/// resolved material (values, maps, change colours, animations).
pub struct Halo3Material {
    gen3: Arc<Gen3Material>,
    passes: Vec<EntryPass>,
    stages: Vec<ShaderStage>,
    /// The object view's values for this frame ([`Self::set_object`]);
    /// `None` in a level, whose draws take their own.
    object: Mutex<Option<Arc<Halo3ObjectValues>>>,
    /// The level's object probes, by `InstanceLighting::Probe` index.
    lights: Mutex<Option<Arc<[Halo3ObjectLight]>>>,
    /// The level's per-object values, by the object index a draw's
    /// instance names (`PickId::object`).
    objects: Mutex<Option<Arc<[Halo3LevelObjectState]>>>,
    /// Translated entries by name, for reports.
    entries: Vec<(EntryName, String)>,
    /// The self shadow's passes, if built ([`Halo3MaterialExtras::self_shadow`]).
    self_shadow: Option<crate::render::render_lightmap_shadows::SelfShadowPasses>,
    /// The self shadow's caster through the method's own alpha-tested
    /// `shadow_generate` ([`super::self_shadow::patch_self_shadow_generate`]),
    /// in place of the self shadow's depth-only caster.
    self_shadow_own: Option<EntryPass>,
    /// Why each PRT or camo pass asked for was left out.
    skipped: Vec<String>,
    /// The parts' node maps, by (mesh, part), where the object's skeleton
    /// passes what `Nodes` holds (`object_frame`'s split): a part's vertices
    /// index its map's slots, and its draw takes those nodes' rows.
    node_maps: Mutex<Option<Arc<Halo3NodeMaps>>>,
    /// How its render method fogs (`shader flags`; [`Fog::of`]).
    fog: Fog,
    /// The level whose view's per-view values (atmosphere, exposure) its
    /// draws take ([`Self::set_level`]); `None` outside a level.
    level: Mutex<Option<Arc<Halo3LevelState>>>,
    /// The level-object global names are the union of the translated passes.
    level_uniform_names: Vec<String>,
}

/// Each part's node map, by (mesh, part): slot `k` is model node `map[k]`.
pub type Halo3NodeMaps = HashMap<(u32, u32), Arc<[usize]>>;

/// `pose` (three rows a model node) as a part's map lays its slots out:
/// slot `k` takes model node `map[k]`'s rows, identity where the pose has
/// none (as `node_rows` leaves a node past the pose).
pub fn mapped_pose(pose: &[[f32; 4]], map: &[usize]) -> Vec<[f32; 4]> {
    const STILL: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    map.iter().flat_map(|&node| pose.get(node * 3..node * 3 + 3).map_or(STILL, |rows| [rows[0], rows[1], rows[2]])).collect()
}

impl std::fmt::Debug for Halo3Material {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Halo3Material").field("entries", &self.entries).field("blend", &self.gen3.blend).finish()
    }
}

/// Tests' before/after shots: set, materials built after it cast their self
/// shadow through the depth-only caster, as before the own pass.
#[cfg(any(test, feature = "test-support"))]
pub static SELF_SHADOW_OWN_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The entry the GL preview lights a method with (`compile_passes`): the
/// first of `static_sh`, `static_per_vertex` and `default` the definition
/// has, else `albedo`; `default` for a decal.
/// The render-method entry a vertex-coloured mesh's lit pass translates
/// (`_entry_point_vertex_color_lighting`'s name, Ares
/// `render/render_mesh.cpp:141`).
pub const VERTEX_COLOR_ENTRY_SOURCE: &str = "static_per_vertex_color";

pub fn lit_entry(definition: &RenderMethodDefinition) -> Option<&'static str> {
    if definition.is_decal() {
        return Some("default");
    }
    ["static_sh", "static_per_vertex", "default", "albedo"]
        .into_iter()
        .find(|entry| definition.entry_points.iter().any(|known| known == entry))
}

impl Halo3Material {

    /// `Self::new`, with the passes `extras` asks for as `compile_passes`
    /// builds them: a decal's `default` entry (as [`DECAL`] before the
    /// lights, or as its lit pass after them: `render_pass`), and an opaque
    /// method's `dynamic_light` entry ([`DYNAMIC_LIGHTS`]).
    pub fn new_with(
        shaders: &mut Halo3Shaders,
        method: &RenderMethod,
        gen3: Arc<Gen3Material>,
        depth: DepthConvention,
        two_sided: bool,
        extras: Halo3MaterialExtras,
    ) -> Result<Self, String> {
        let definition = shaders
            .definition(&method.definition_path)
            .ok_or_else(|| format!("{} did not read", method.definition_path))?;
        let options: Vec<usize> = method.options.iter().map(|option| (*option).max(0) as usize).collect();
        if definition.name == "screen" {
            return Err("a screen shader draws over the picture, which the object frame does not".to_owned());
        }
        let decal = definition.is_decal();
        if decal && !extras.decals {
            return Err("a decal draws into the albedo target (`render_albedo_decals`), which this frame does not".to_owned());
        }
        let lit = if extras.vertex_color {
            // `_entry_point_vertex_color_lighting` (`render_mesh_part`'s remap).
            VERTEX_COLOR_ENTRY_SOURCE
        } else {
            lit_entry(&definition).ok_or_else(|| format!("{} has no lit entry", definition.path))?
        };
        if extras.vertex_color && !definition.entry_points.iter().any(|known| known == lit) {
            return Err(format!("{} has no {lit} entry, which a vertex-coloured mesh draws", definition.path));
        }
        let opaque = gen3.blend == AlphaBlendMode::Opaque;
        let has = |entry: &str| definition.entry_points.iter().any(|known| known == entry);
        let mut wanted: Vec<(EntryName, &str, PassState)> = Vec::new();
        if opaque && has("albedo") {
            let state = PassState { stencil: object_rendering_stencil(), ..pass_state(ALBEDO, gen3.blend, two_sided) };
            wanted.push((ALBEDO, "albedo", state));
        }
        if decal && !blam_sim::render_methods::render_method_definitions::RenderMethodOptions::new(&definition, &options).after_lighting() {
            // `render_albedo_decals` draws the lit pass over the albedo.
            wanted.push((DECAL, lit, decal_pass_state(gen3.blend, two_sided)));
        } else {
            let mut state = pass_state(LIT, gen3.blend, two_sided);
            // A post-lighting decal that blends draws among the
            // transparents with the decals' offset (`blended_transparents`);
            // an opaque one with the opaque parts, unbiased.
            if decal && !opaque {
                state.bias = decal_bias();
            }
            wanted.push((LIT, lit, state));
        }
        if extras.dynamic_light && opaque && has("dynamic_light") {
            wanted.push((DYNAMIC_LIGHT, "dynamic_light", dynamic_light_state(two_sided)));
        }
        if extras.prt && opaque {
            // `compile_passes`' `prt` slots: an opaque method's entries, lit
            // as its lit pass is (`static_lighting` draws them in its place).
            for (entry, source) in PRT_ENTRIES.into_iter().zip(PRT_SOURCES) {
                if has(source) {
                    wanted.push((entry, source, pass_state(LIT, gen3.blend, two_sided)));
                }
            }
        }
        if extras.camo && has("active_camo") {
            // `compile_passes` builds it for any method with the entry,
            // blended ones too (`draw_camo_batches` draws every part).
            wanted.push((ACTIVE_CAMO, "active_camo", camo_pass_state(two_sided)));
        }
        // The method's own `shadow_generate` (entry 10), which
        // `c_object_renderer::render_shadows_generate` (halo3.dll
        // 0x1802B485C; ODST atlas_tag_test 0x140978700) draws every caster
        // part with: built where it alpha-tests (its pixel stage clips), the
        // rest drawing the same depth through the shared caster
        // (`shadows::ShadowGenerateMaterial`).
        if opaque && !decal && has("shadow_generate") && crate::render::render_lightmap_shadows::alpha_tested(&definition, &options) {
            wanted.push((crate::render::render_lightmap_shadows::SHADOW_GENERATE, "shadow_generate", crate::render::render_lightmap_shadows::shadow_generate_state()));
        }
        if extras.stipple && opaque && !decal && has(STIPPLE_ENTRY) {
            wanted.push((STIPPLE, STIPPLE_ENTRY, stipple_state()));
        }
        let groups = sampler_groups(&gen3);
        let states: Vec<(&str, u32)> = groups.iter().map(|(name, id)| (name.as_str(), *id)).collect();
        let layout = if extras.vertex_color {
            vertex_color_layout_id()
        } else if extras.prt {
            prt_layout_id()
        } else {
            skinned_layout().id()
        };
        let mut passes = Vec::new();
        let mut stages = Vec::new();
        let mut entries = Vec::new();
        let mut skipped = Vec::new();
        for (entry, name, state) in wanted {
            let prt = PRT_ENTRIES.contains(&entry);
            let mut own_stages = Vec::new();
            let build = || -> Result<EntryPass, String> {
                let translated = if entry == STIPPLE {
                    shaders.stipple_pass(&definition, &options, Halo3Vertex::Skinned, &states)
                } else {
                    shaders.method_pass(&definition, &options, name, Halo3Vertex::Skinned, &states)
                }?;
                let interface = translated.interface.clone().ok_or_else(|| format!("{name}: a pass without an interface"))?;
                attributes_fed_with(&interface, extras.prt, extras.vertex_color).map_err(|why| format!("{} {name}: {why}", definition.path))?;
                let mut stage_of = |id, kind: Stage| -> Result<_, String> {
                    let kept = shaders.stage(id).ok_or_else(|| format!("{name}: a stage S-2 did not keep"))?;
                    let mut text = patch_stage(&kept.source, kind, depth).map_err(|why| format!("{} {name}: {why}", definition.path))?;
                    if prt && kind == Stage::Vertex {
                        text = clamp_prt_ravi(&text);
                    }
                    if entry == ACTIVE_CAMO && kind == Stage::Pixel {
                        text = undo_camo_tone_curve(&text).map_err(|why| format!("{} {name}: {why}", definition.path))?;
                    }
                    let stage = ShaderStage {
                        label: "halo3 object",
                        source: StageSource::Glsl { source: Arc::from(text), fragment: kind == Stage::Pixel },
                        entry: "main".to_owned(),
                    };
                    let id = stage.id();
                    own_stages.push(stage);
                    Ok(id)
                };
                let vertex = stage_of(translated.vertex, Stage::Vertex)?;
                let fragment = translated.fragment.map(|id| stage_of(id, Stage::Pixel)).transpose()?;
                let pass = PassRef { vertex, fragment, layout, interface: Some(interface.clone()), state };
                let fixed_textures = Halo3FixedTextures::new(&gen3, &interface);
                Ok(EntryPass { entry, pass, interface, fixed_textures })
            };
            match build() {
                Ok(pass) => {
                    passes.push(pass);
                    stages.append(&mut own_stages);
                    entries.push((entry, name.to_owned()));
                }
                // The PRT and camo passes are SW-H3c's additions: one that
                // does not translate leaves the part to its lit pass (and the
                // camo undrawn), noted, rather than the whole material out.
                Err(why) if prt || entry == ACTIVE_CAMO || entry == STIPPLE || entry == crate::render::render_lightmap_shadows::SHADOW_GENERATE => skipped.push(why),
                Err(why) => return Err(why),
            }
        }
        // `render_object_shield_impact`'s passes, for a material the GL
        // preview gave the shield (`gen3_shield`): `shield_impact`, and
        // `shield_impact_procedural_uv` where the kit has it (ODST).
        if extras.shield && gen3.shield.is_some() {
            for (entry, file) in [(SHIELD_IMPACT, "shield_impact"), (SHIELD_IMPACT_PROCEDURAL, "shield_impact_procedural_uv")] {
                let mut own_stages = Vec::new();
                let mut build = || -> Result<EntryPass, String> {
                    let translated = shaders.object_explicit(file, &[])?;
                    let interface = translated.interface.clone().ok_or_else(|| format!("{file}: a pass without an interface"))?;
                    attributes_fed_with(&interface, extras.prt, extras.vertex_color).map_err(|why| format!("{file}: {why}"))?;
                    let mut stage_of = |id, kind: Stage| -> Result<_, String> {
                        let kept = shaders.stage(id).ok_or_else(|| format!("{file}: a stage S-2 did not keep"))?;
                        let text = patch_stage(&kept.source, kind, depth).map_err(|why| format!("{file}: {why}"))?;
                        let stage = ShaderStage {
                            label: "halo3 shield impact",
                            source: StageSource::Glsl { source: Arc::from(text), fragment: kind == Stage::Pixel },
                            entry: "main".to_owned(),
                        };
                        let id = stage.id();
                        own_stages.push(stage);
                        Ok(id)
                    };
                    let vertex = stage_of(translated.vertex, Stage::Vertex)?;
                    let fragment = translated.fragment.map(|id| stage_of(id, Stage::Pixel)).transpose()?;
                    let pass = PassRef { vertex, fragment, layout, interface: Some(interface.clone()), state: shield_pass_state(two_sided) };
                    Ok(EntryPass { entry, pass, interface, fixed_textures: None })
                };
                match build() {
                    Ok(pass) => {
                        passes.push(pass);
                        stages.append(&mut own_stages);
                        entries.push((entry, file.to_owned()));
                    }
                    // Halo 3's kit has no procedural pass: only ODST's settings ask for it.
                    Err(_) if entry == SHIELD_IMPACT_PROCEDURAL => {}
                    Err(why) => skipped.push(why),
                }
            }
        }
        let self_shadow = extras.self_shadow.then(|| crate::render::render_lightmap_shadows::SelfShadowPasses::new(depth, two_sided).with_layout(layout));
        if let Some(own) = &self_shadow {
            stages.extend(own.stages().into_iter().cloned());
        }
        // The self shadow's caster is the object's shadow generate (entry
        // 10, the method's own `shadow_generate`): where the method built
        // its alpha-tested pass, the self shadow casts through it too.
        let mut self_shadow_own = None;
        #[cfg(any(test, feature = "test-support"))]
        let own_off = SELF_SHADOW_OWN_OFF.load(std::sync::atomic::Ordering::Relaxed);
        #[cfg(not(any(test, feature = "test-support")))]
        let own_off = false;
        if self_shadow.is_some() && !own_off && passes.iter().any(|pass: &EntryPass| pass.entry == crate::render::render_lightmap_shadows::SHADOW_GENERATE) {
            let mut build = || -> Result<(EntryPass, Vec<ShaderStage>), String> {
                let translated = shaders.method_pass(&definition, &options, "shadow_generate", Halo3Vertex::Skinned, &states)?;
                let interface = translated.interface.clone().ok_or("shadow_generate: a pass without an interface")?;
                let kept = shaders.stage(translated.vertex).ok_or("shadow_generate: a stage S-2 did not keep")?;
                let vertex_text = crate::render::render_lightmap_shadows::patch_self_shadow_generate(&kept.source)?;
                let fragment_id = translated.fragment.ok_or("shadow_generate: no pixel stage")?;
                let kept = shaders.stage(fragment_id).ok_or("shadow_generate: a stage S-2 did not keep")?;
                let fragment_text = patch_stage(&kept.source, Stage::Pixel, depth)?;
                let stage = |text: String, fragment: bool| ShaderStage { label: "halo3 self shadow own", source: StageSource::Glsl { source: Arc::from(text), fragment }, entry: "main".to_owned() };
                let (vertex, fragment) = (stage(vertex_text, false), stage(fragment_text, true));
                let pass = PassRef {
                    vertex: vertex.id(),
                    fragment: Some(fragment.id()),
                    layout,
                    interface: Some(interface.clone()),
                    state: crate::render::render_lightmap_shadows::self_shadow_generate_state(two_sided),
                };
                let fixed_textures = Halo3FixedTextures::new(&gen3, &interface);
                Ok((EntryPass { entry: crate::render::render_lightmap_shadows::SELF_SHADOW_GENERATE, pass, interface, fixed_textures }, vec![vertex, fragment]))
            };
            match build() {
                Ok((pass, own_stages)) => {
                    stages.extend(own_stages);
                    self_shadow_own = Some(pass);
                }
                Err(why) => skipped.push(format!("{} self shadow shadow_generate: {why}", definition.path)),
            }
        }
        let mut material = Self {
            gen3,
            passes,
            stages,
            object: Mutex::new(None),
            lights: Mutex::new(None),
            objects: Mutex::new(None),
            entries,
            self_shadow,
            self_shadow_own,
            skipped,
            node_maps: Mutex::new(None),
            fog: Fog::of(method),
            level: Mutex::new(None),
            level_uniform_names: Vec::new(),
        };
        material.level_uniform_names = material.uniform_names().into_iter().map(str::to_owned).collect();
        Ok(material)
    }

    /// Whether it draws as a pre-lighting decal ([`DECAL`]).
    pub fn decal(&self) -> bool {
        self.entry_pass(DECAL).is_some()
    }

    /// Whether it draws the object's lights ([`DYNAMIC_LIGHTS`]).
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
    pub fn lights_dynamically(&self) -> bool {
        self.entry_pass(DYNAMIC_LIGHT).is_some()
    }

    /// Whether its self shadow casts through its own `shadow_generate`.
    #[cfg(test)]
    pub fn casts_own_self_shadow(&self) -> bool {
        self.self_shadow_own.is_some()
    }

    /// Whether it draws the self shadow's passes.
    pub fn casts_self_shadow(&self) -> bool {
        self.self_shadow.is_some()
    }

    /// Whether it draws the camo pass ([`ACTIVE_CAMO`]).
    pub fn draws_camo(&self) -> bool {
        self.entry_pass(ACTIVE_CAMO).is_some()
    }

    /// Whether it draws the shield impact ([`SHIELD_IMPACT`]).
    pub fn draws_shield(&self) -> bool {
        self.entry_pass(SHIELD_IMPACT).is_some()
    }

    /// The global shield settings the GL preview gave it (`gen3_shield`),
    /// which an object's own model's override replaces.
    pub fn shield_settings(&self) -> Option<&Arc<blam_sim::render_methods::render_method_types::Gen3ShieldSettings>> {
        self.gen3.shield.as_ref().map(|shield| &shield.settings)
    }

    /// The pass [`SHIELD_IMPACT`] draws with `values`: none unless the
    /// object's shield shows; the procedural-UV pass where its settings
    /// ask for it and the material has one (`shield_impact`'s choice).
    fn shield_entry(&self, values: Option<&Halo3ObjectValues>) -> Option<EntryName> {
        let shield = values?.shield.as_ref()?;
        let procedural = shield.settings.procedural && self.entry_pass(SHIELD_IMPACT_PROCEDURAL).is_some();
        let entry = if procedural { SHIELD_IMPACT_PROCEDURAL } else { SHIELD_IMPACT };
        self.entry_pass(entry).map(|_| entry)
    }

    /// The object view's values for this frame, if set.
    fn object_values(&self) -> Option<Arc<Halo3ObjectValues>> {
        self.object.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// The PRT entry its parts of PRT slot `slot` draw in place of [`LIT`]
    /// (`gen3_lit_pass`: the slot's pass where the method built one).
    pub fn prt_entry(&self, slot: usize) -> Option<EntryName> {
        let entry = *PRT_ENTRIES.get(slot)?;
        self.entry_pass(entry).map(|_| entry)
    }

    /// Why each PRT or camo pass asked for was left out (the part then
    /// draws its lit pass; the camo, nothing).
    pub fn skipped(&self) -> &[String] {
        &self.skipped
    }

    /// The material's stages into `cache`, which must hold them before a
    /// frame draws the material.
    pub fn register(&self, cache: &mut ShaderCache) {
        for stage in &self.stages {
            cache.register(stage.clone());
        }
    }

    /// Whether its parts draw among the transparents.
    pub fn blended(&self) -> bool {
        self.gen3.blend != AlphaBlendMode::Opaque
    }

    /// Its sort layer as the GL preview's blended sort reads it
    /// (`layered_distance(material.sort_layer, ..)`).
    pub fn gl_sort_layer(&self) -> blam_sim::render::render_quads::GlobalSortLayer {
        self.gen3.sort_layer
    }

    /// The entries it draws, with the render-method entry each translates.
    #[cfg(any(test, feature = "test-support"))]
    pub fn entries(&self) -> &[(EntryName, String)] {
        &self.entries
    }

    /// Every uniform its passes read, by name: what
    /// [`Halo3ObjectValues::globals`] should answer.
    pub fn uniform_names(&self) -> Vec<&str> {
        if !self.level_uniform_names.is_empty() && !crate::render::render::frame_caches_off("campaign_names") {
            return self.level_uniform_names.iter().map(String::as_str).collect();
        }
        let mut names: Vec<&str> = self
            .passes
            .iter()
            .filter_map(|pass| pass.interface.block.as_ref())
            .flat_map(|block| block.members.iter().map(|member| member.name.as_str()))
            .collect();
        names.sort_unstable();
        names.dedup();
        names
    }

    /// The node slots its passes' `Nodes` hold, if any reads them: the last
    /// is the spare node, for vertices with no weight.
    pub fn node_slots(&self) -> Option<usize> {
        self.passes
            .iter()
            .filter_map(|pass| pass.interface.block.as_ref())
            .flat_map(|block| block.members.iter())
            .find(|member| member.name == "Nodes")
            .map(|member| member.count as usize / 3)
    }

    /// `name`'s value, in `draw_pass`'s order: the camera's matrices and the
    /// nodes first, the light a `dynamic_light` pass draws (`light`), then the
    /// object's change colour, the engine's globals, the material's own
    /// value, and its animations over whichever won.
    fn value(&self, name: &str, values: &Halo3ObjectValues, light: Option<&Halo3PassLight>, shield: Option<&Halo3ShieldDraw>) -> Option<MemberValue> {
        // The shield impact's draw: its settings' values, its quantities and
        // the object's sphere over whatever else would answer (`draw_pass`
        // sets them after the others).
        if let Some(shield) = shield {
            if let Some(value) = shield.settings.values.get(name) {
                return Some(MemberValue::Value(value.clone()));
            }
            match name {
                "shield_dynamic_quantities" => return Some(MemberValue::Value(Gen3Value::Floats(shield.quantities))),
                "bound_sphere" => return Some(MemberValue::Value(Gen3Value::Floats(shield.bound.unwrap_or(values.bound_sphere)))),
                _ => {}
            }
        }
        match (name, light) {
            // `draw_pass`: the light's rows, else nothing (Halo 3 has no
            // inline lights in the object view).
            ("simple_lights", Some(light)) => return Some(MemberValue::Value(Gen3Value::FloatArray(light.rows.to_vec()))),
            ("simple_lights", None) => return None,
            ("Shadow_Projection", Some(light)) => return Some(MemberValue::Matrix(light.projection)),
            ("Shadow_Projection", None) => return None,
            // The dynamic pass borrows this constant for its gel's xform.
            ("p_lighting_constant_4", Some(_)) => return Some(MemberValue::Value(Gen3Value::Floats([1.0, 1.0, 0.0, 0.0]))),
            _ => {}
        }
        match name {
            "View_Projection" => return Some(MemberValue::Matrix(values.view_projection)),
            "View" => return Some(MemberValue::Matrix(values.view)),
            "Camera_To_World" => return Some(MemberValue::Matrix(values.camera_to_world)),
            "bound_sphere" => return Some(MemberValue::Value(Gen3Value::Floats(values.bound_sphere))),
            _ => {}
        }
        let change_color = self.gen3.change_colors.iter().find(|(uniform, _)| uniform == name).map(|(_, channel)| {
            let [r, g, b] = values.change_colors.get(*channel).copied().unwrap_or([1.0; 3]);
            Gen3Value::Floats([r, g, b, 1.0])
        });
        // The `tree animation timer` extern, from the draw's time.
        let tree = (name == crate::render_methods::render_method_submit_reach::TREE_ANIMATION_COEFF)
            .then(|| Gen3Value::Floats([blam_sim::render::parameter_animation_gen3::halo3_tree_animation_timer(values.time), 0.0, 0.0, 0.0]));
        let mut value = change_color
            .or(tree)
            .or_else(|| values.globals.get(name).cloned())
            .or_else(|| self.gen3.values.get(name).cloned())
            .or_else(|| blam_sim::render_methods::render_method_query::unbound_xform(name));
        for animation in self.gen3.animations.iter().filter(|animation| animation.uniform == name) {
            let mut slot = match value {
                Some(Gen3Value::Floats(slot)) => slot,
                _ => [0.0; 4],
            };
            animation.apply(&mut slot, values.time, u16::from(values.owner), values.functions.as_ref());
            value = Some(Gen3Value::Floats(slot));
        }
        value.map(MemberValue::Value)
    }

    /// `block` as this material fills it for `values`, lit by `light`.
    fn block_bytes(&self, block: &UniformBlock, values: &Halo3ObjectValues, light: Option<&Halo3PassLight>, shield: Option<&Halo3ShieldDraw>) -> Vec<u8> {
        let mut bytes = vec![0u8; block.size as usize];
        for member in &block.members {
            if member.name == "Nodes" {
                let rows = node_rows(member.count as usize, &values.pose, values.transform.as_ref());
                write_member(&mut bytes, member, &MemberValue::Value(Gen3Value::FloatArray(rows)));
                continue;
            }
            if let Some(value) = self.value(&member.name, values, light, shield) {
                write_member(&mut bytes, member, &value);
            }
        }
        bytes
    }

    /// The object view's values for this frame: every draw of the material
    /// takes them as they are (the GL preview's matrices, pose, globals and
    /// functions), whatever its view or instance.
    pub fn set_object(&self, values: Halo3ObjectValues) {
        *self.object.lock().unwrap_or_else(PoisonError::into_inner) = Some(Arc::new(values));
    }

    /// The parts' node maps (`object_frame`'s split); `None`: the
    /// vertices name the skeleton's nodes themselves.
    pub fn set_node_maps(&self, maps: Option<Arc<Halo3NodeMaps>>) {
        *self.node_maps.lock().unwrap_or_else(PoisonError::into_inner) = maps;
    }

    /// [`Self::draw_values`] with the pose laid out by the drawn part's
    /// node map, if it has one.
    fn mapped_values(&self, draw: &DrawContext<'_>) -> Arc<Halo3ObjectValues> {
        let values = self.draw_values(draw);
        let maps = self.node_maps.lock().unwrap_or_else(PoisonError::into_inner).clone();
        match maps.as_deref().and_then(|maps| maps.get(&(draw.mesh.0, draw.part))) {
            Some(map) => Arc::new(Halo3ObjectValues { pose: mapped_pose(&values.pose, map), ..(*values).clone() }),
            None => values,
        }
    }

    /// A level's object probes (B-7's `Halo3LevelObjects::lights`): a draw
    /// whose instance is lit by `InstanceLighting::Probe(i)` reads light `i`.
    pub fn set_lights(&self, lights: Arc<[Halo3ObjectLight]>) {
        *self.lights.lock().unwrap_or_else(PoisonError::into_inner) = Some(lights);
    }

    /// The level whose per-view values its draws take: the view's
    /// atmosphere constants as its render method fogs ([`Fog`]; the game
    /// sets them for every render method alike,
    /// `render_method_submit_volatile_per_shader`) and the view's camera fx
    /// exposure ([`level_view_value`]), over [`level_global`]'s stand-ins.
    pub fn set_level(&self, state: Arc<Halo3LevelState>) {
        *self.level.lock().unwrap_or_else(PoisonError::into_inner) = Some(state);
    }

    /// A level's per-object values (by object index, as the draws'
    /// instances name their object through `PickId::object`): each draw of
    /// an object takes its change colours, bounding sphere and function
    /// values.
    pub fn set_objects(&self, objects: Arc<[Halo3LevelObjectState]>) {
        *self.objects.lock().unwrap_or_else(PoisonError::into_inner) = Some(objects);
    }

    /// What one draw reads: the object view's values if set, else the
    /// level's from the draw's view, its instance's placement and probe,
    /// and its object's own values.
    fn draw_values(&self, draw: &DrawContext<'_>) -> Arc<Halo3ObjectValues> {
        if let Some(object) = self.object.lock().unwrap_or_else(PoisonError::into_inner).clone() {
            return object;
        }
        let lights = self.lights.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let instance = draw.scene.instances.get(draw.instance as usize);
        let light = match instance.map(|instance| instance.lighting) {
            Some(InstanceLighting::Probe(index)) => lights.as_deref().and_then(|lights| lights.get(index as usize)),
            _ => None,
        };
        let view = draw.view;
        let vp = view.view_projection();
        let view_projection: [f32; 16] = std::array::from_fn(|i| vp[i / 4][i % 4]);
        // World to camera, OpenGL's way: its rows are right, up and backward.
        let row = |r: usize| [view.view[0][r], view.view[1][r], view.view[2][r]];
        let (view_matrix, camera_to_world) = camera_matrices(view.forward, row(1), view.position);
        let level = self.level.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let fogged = level.as_deref().map(|state| {
            let globals = state.view();
            let atmosphere = state.fog_constants(self.fog, &globals);
            (globals, atmosphere)
        });
        // The chocolate mountain's scale follows the view's render exposure
        // (`m_render_exposure`); a light without a minimum is unchanged.
        let mountain_light = match (light, fogged.as_ref()) {
            (Some(l), Some((globals, _))) if l.mountain_min_luminance > 0.0 => Some(Halo3ObjectLight { constants: l.constants_at(globals.camera_fx.render_exposure()), ..*l }),
            _ => None,
        };
        let light = mountain_light.as_ref().or(light);
        let global = |name: &str| {
            let value = fogged.as_ref().and_then(|(globals, atmosphere)| level_view_value(name, globals, atmosphere));
            value.or_else(|| level_global(name, view, light)).map(|value| (name.to_owned(), value))
        };
        let globals = if crate::render::render::frame_caches_off("campaign_h3") {
            self.uniform_names().into_iter().filter_map(global).collect()
        } else {
            self.level_uniform_names.iter().map(String::as_str).filter_map(global).collect()
        };
        let objects = self.objects.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let own = Halo3LevelObjectState::for_pick(objects.as_deref().unwrap_or(&[]), instance.map(|i| i.pick));
        // A turning gear's pose at the view's time; else the default pose.
        let pose = own.animation.as_ref().map(|a| a.rows_at(draw.scene.constants.view.time).to_vec()).unwrap_or_default();
        Arc::new(Halo3ObjectValues {
            view_projection,
            view: view_matrix,
            camera_to_world,
            pose,
            transform: instance.and_then(|_| draw.scene.placed(draw.instance)),
            change_colors: own.change_colors,
            globals,
            bound_sphere: own.bound_sphere,
            time: draw.scene.constants.view.time,
            owner: 0,
            functions: own.functions_at(draw.scene.constants.view.time),
            lights: Arc::from([]),
            self_shadow: None,
            behind: None,
            shield: None,
        })
    }

    /// `interface`'s textures in binding order, each with the sampler of the
    /// slot its position names (the executor binds texture `i`'s sampler at
    /// sampler binding `i`, which the shader reads as slot `i`).
    fn pass_textures(&self, interface: &WgpuInterface, values: &Halo3ObjectValues, light: Option<&Halo3PassLight>, shield: Option<&Halo3ShieldDraw>) -> Vec<MaterialTexture> {
        let mut bindings: Vec<_> = interface.textures.iter().collect();
        bindings.sort_by_key(|binding| binding.binding);
        let resolved: Vec<(BoundTexture, u32)> = bindings
            .iter()
            .map(|binding| {
                if binding.name == GEL_TEXTURE
                    && let Some(gel) = light.and_then(|light| light.gel.as_ref())
                {
                    return (gel_texture(gel), binding.sampler_slot);
                }
                // The shield's noise, from the settings that win (`draw_pass`:
                // an object's own override binds its own noise). The shader
                // declares it `LOCAL_SAMPLER_2D(shield_impact_noise_texture1, 0)`,
                // which the translator names `LocalTexture_shield_impact_noise_texture1`;
                // `draw_pass` strips that prefix to find the settings' map
                // (switch-failures-3: matched unstripped, both noises bound the
                // solid placeholder, and the plasma came out flat).
                if let Some(noise) = shield.and_then(|shield| shield_noise(&shield.settings, &binding.name)) {
                    return (gen3_texture(noise, None), binding.sampler_slot);
                }
                // `draw_pass`: `scene_ldr_texture` and the material's screen
                // maps read `behind`. A screen map samples with its own
                // parameter's sampler, as the game sets it before binding the
                // extern; `scene_ldr_texture` clamped and bilinear (Ares
                // `submit_extern_texture`).
                if let Some(behind) = values.behind
                    && (binding.name == SCENE_LDR_TEXTURE || self.gen3.screen_maps.iter().any(|map| binding.name.ends_with(map.as_str())))
                {
                    let sampler = crate::render::screen_postprocess::picture_sampler(&self.gen3.textures, &binding.name);
                    let texture = MaterialTexture::frame(behind, sampler);
                    return ((texture.key, texture.source, texture.sampler), binding.sampler_slot);
                }
                let frame = self.animated_frame(&binding.name, values);
                (material_texture(&self.gen3, &binding.name, binding.kind, frame), binding.sampler_slot)
            })
            .collect();
        resolved
            .iter()
            
            .map(|((key, source, own), _)| {
                // Each texture its own state: the executor binds a slot with
                // its first member's, and a slot groups only equal states.
                MaterialTexture { key: key.clone(), sampler: *own, source: source.clone() }
            })
            .collect()
    }

    /// The image a `FrameIndex` animation picks for `uniform` (`uploaded_key`).
    fn animated_frame(&self, uniform: &str, values: &Halo3ObjectValues) -> Option<usize> {
        let count = self.gen3.textures.iter().find(|texture| texture.uniform == uniform).map_or(0, |texture| texture.frames.len());
        if count == 0 {
            return None;
        }
        self.gen3
            .animations
            .iter()
            .find(|animation| animation.writes == Gen3Animated::Frame && animation.uniform == uniform)
            .map(|animation| animation.frame(count, values.time, u16::from(values.owner), values.functions.as_ref()))
    }

    /// The pass `entry` draws (a [`DYNAMIC_LIGHTS`] entry: the
    /// `dynamic_light` pass).
    fn entry_pass(&self, entry: EntryName) -> Option<&EntryPass> {
        let (kept, _) = kept_entry(entry);
        self.passes.iter().find(|pass| pass.entry == kept)
    }

    /// The frame light `entry` draws, among `values`' lights.
    fn entry_light(entry: EntryName, values: &Halo3ObjectValues) -> Option<Halo3PassLight> {
        kept_entry(entry).1.and_then(|light| values.lights.get(light).cloned())
    }

    /// `None` where this draw has a value-dependent override that the
    /// regular texture resolver must still apply.
    fn fixed_draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<MaterialTexture>> {
        if crate::render::render::frame_caches_off("campaign_h3") {
            return None;
        }
        let own_shadow = entry == crate::render::render_lightmap_shadows::SELF_SHADOW_GENERATE;
        let pass = if own_shadow { self.self_shadow_own.as_ref() } else { self.entry_pass(entry) }?;
        let fixed = pass.fixed_textures.as_ref()?;
        // The own shadow's path never substitutes a light gel or depth.
        let (_, light) = kept_entry(entry);
        let reads_gel = fixed.reads_gel && !own_shadow && light.is_some();
        let reads_depth = !own_shadow && !fixed.soft_fade_slots.is_empty() && soft_fade_reads_depth(draw.stage, draw.view);
        let object = if reads_gel || reads_depth || fixed.reads_behind { self.object_values() } else { None };
        let has_behind = fixed.reads_behind && object.as_ref().is_some_and(|object| object.behind.is_some());
        let has_gel = reads_gel && light.and_then(|i| object.as_ref()?.lights.get(i)).is_some_and(|light| light.gel.is_some());
        if has_behind || has_gel {
            return None;
        }
        let mut textures = fixed.resolve(&self.gen3, &pass.interface);
        if reads_depth && object.is_none() {
            let depth = MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp());
            for &slot in &fixed.soft_fade_slots {
                textures[slot].clone_from(&depth);
            }
        }
        Some(textures)
    }
}

impl MaterialPasses for Halo3Material {
    fn animated_images(&self, visit: &mut dyn FnMut(MaterialTexture, InterfaceTextureKind)) {
        let bound = |binding: &TextureBinding, image: usize| {
            let (key, source, sampler) = material_texture(&self.gen3, &binding.name, binding.kind, Some(image));
            MaterialTexture { key, sampler, source }
        };
        visit_frame_images(&self.gen3, self.passes.iter().map(|pass| &*pass.interface), bound, visit);
    }

    /// The entry's pass on the skinned vertex, whatever `vertex` the
    /// executor names: an object's mesh is the skinned vertex.
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        if entry == crate::render::render_lightmap_shadows::SELF_SHADOW_GENERATE
            && let Some(own) = &self.self_shadow_own
        {
            return Some(own.pass.clone());
        }
        if crate::render::render_lightmap_shadows::SelfShadowPasses::answers(entry) {
            return self.self_shadow.as_ref().and_then(|own| own.pass(entry));
        }
        if entry == SHIELD_IMPACT {
            let entry = self.shield_entry(self.object_values().as_deref())?;
            return self.entry_pass(entry).map(|pass| pass.pass.clone());
        }
        self.entry_pass(entry).map(|pass| pass.pass.clone())
    }

    /// Never: every draw's block holds its own instance's nodes and probe.
    fn merges_instances(&self, entry: EntryName) -> bool {
        let _ = entry;
        false
    }

    fn shares_stage_bindings(&self, entry: EntryName) -> bool {
        if crate::render::render::frame_caches_off("campaign_h3")
            || !(matches!(entry, ALBEDO | LIT | DECAL) || PRT_ENTRIES.contains(&entry))
        {
            return false;
        }
        // The skinned pass and stencil reference are fixed for this entry.
        // Node maps, transforms and probes affect only the block, which
        // the executor still writes for each draw.
        self.entry_pass(entry).and_then(|pass| pass.fixed_textures.as_ref()).is_some_and(|fixed| {
            !fixed.reads_behind && !fixed.reads_gel && fixed.soft_fade_slots.is_empty()
        })
    }

    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        if let Some(textures) = self.fixed_draw_textures(entry, draw) {
            return textures;
        }
        if entry == crate::render::render_lightmap_shadows::SELF_SHADOW_GENERATE
            && let Some(own) = &self.self_shadow_own
        {
            return self.pass_textures(&own.interface, &self.draw_values(draw), None, None);
        }
        if crate::render::render_lightmap_shadows::SelfShadowPasses::answers(entry) {
            return crate::render::render_lightmap_shadows::SelfShadowPasses::textures(entry);
        }
        let values = self.draw_values(draw);
        let (entry, shield) = if entry == SHIELD_IMPACT {
            let Some(own) = self.shield_entry(Some(&*values)) else { return Vec::new() };
            (own, values.shield.as_ref())
        } else {
            (entry, None)
        };
        let Some(pass) = self.entry_pass(entry) else { return Vec::new() };
        let light = Self::entry_light(entry, &values);
        let mut textures = self.pass_textures(&pass.interface, &values, light.as_ref(), shield);
        let level = self.object.lock().unwrap_or_else(PoisonError::into_inner).is_none();
        if level && soft_fade_reads_depth(draw.stage, draw.view) {
            // In binding order, as `pass_textures` lists them.
            let mut bindings: Vec<_> = pass.interface.textures.iter().collect();
            bindings.sort_by_key(|binding| binding.binding);
            bind_soft_fade_depth(bindings, &self.gen3.textures, &mut textures);
        }
        textures
    }

    /// The pass's block after the executor's header (which the patched
    /// block declares first).
    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        if entry == crate::render::render_lightmap_shadows::SELF_SHADOW_GENERATE
            && let Some(own) = &self.self_shadow_own
        {
            // Drawn from the light: the shadow matrix in the camera's place.
            let values = self.mapped_values(draw);
            let Some(block) = own.interface.block.as_ref() else { return Vec::new() };
            let Some(matrix) = values.self_shadow.as_ref().map(|shadow| shadow.matrix) else { return Vec::new() };
            let values = Halo3ObjectValues { view_projection: matrix, ..(*values).clone() };
            return self.block_bytes(block, &values, None, None);
        }
        if crate::render::render_lightmap_shadows::SelfShadowPasses::answers(entry) {
            return crate::render::render_lightmap_shadows::SelfShadowPasses::uniforms(&self.mapped_values(draw));
        }
        let values = self.mapped_values(draw);
        let (entry, shield) = if entry == SHIELD_IMPACT {
            let Some(own) = self.shield_entry(Some(&*values)) else { return Vec::new() };
            (own, values.shield.as_ref())
        } else {
            (entry, None)
        };
        let Some(block) = self.entry_pass(entry).and_then(|pass| pass.interface.block.as_ref()) else { return Vec::new() };
        let light = Self::entry_light(entry, &values);
        self.block_bytes(block, &values, light.as_ref(), shield)
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.stages.iter().find(|stage| stage.id() == id).cloned()
    }

    /// The albedo pass writes [`OBJECT_ALBEDO_STENCIL_VALUE`]
    /// (mode 16, [`object_rendering_stencil`]).
    fn stencil_reference(&self, entry: EntryName) -> Option<u32> {
        (entry == ALBEDO).then_some(OBJECT_ALBEDO_STENCIL_VALUE)
    }

    fn sort_layer(&self) -> SortLayer {
        SortLayer(self.gen3.sort_layer as u8)
    }
}

/// A material as the parts of one PRT slot draw it (`gen3_lit_pass`): the
/// lit entry answered with the slot's PRT pass, every other entry as the
/// material answers it. The scene gives such parts their own material entry
/// over the same [`Halo3Material`], so one bake reaches both.
pub struct Halo3PrtPart {
    pub material: Arc<Halo3Material>,
    /// The slot's entry ([`PRT_ENTRIES`]), which the material has.
    pub entry: EntryName,
}

impl Halo3PrtPart {
    /// What a part of PRT slot `slot` draws for `entry`.
    #[cfg(test)]
    pub fn answers(entry: EntryName, slot: usize) -> EntryName {
        if entry == LIT { PRT_ENTRIES.get(slot).copied().unwrap_or(LIT) } else { entry }
    }

    fn mapped(&self, entry: EntryName) -> EntryName {
        if entry == LIT { self.entry } else { entry }
    }
}

impl MaterialPasses for Halo3PrtPart {
    fn animated_images(&self, visit: &mut dyn FnMut(MaterialTexture, InterfaceTextureKind)) {
        self.material.animated_images(visit);
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        self.material.pass(self.mapped(entry), vertex)
    }

    fn merges_instances(&self, entry: EntryName) -> bool {
        self.material.merges_instances(self.mapped(entry))
    }

    fn shares_stage_bindings(&self, entry: EntryName) -> bool {
        self.material.shares_stage_bindings(self.mapped(entry))
    }

    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        self.material.draw_textures(self.mapped(entry), draw)
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        self.material.draw_uniforms(self.mapped(entry), draw)
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.material.stage(id)
    }

    fn sort_layer(&self) -> SortLayer {
        self.material.sort_layer()
    }
}

/// A blended part of an object that draws camo, as the GL preview's blended
/// sort places it against the camo element (`blended_transparents`,
/// `camo_sort_distance`): a part the sort draws ahead of the camo answers
/// [`LIT_BEHIND_CAMO`] with its lit pass and [`LIT`] with nothing; a part
/// drawn after answers [`LIT`] alone. Every other entry is the material's.
/// The object view sets which each frame ([`Self::set_behind`]), as the
/// view turns.
pub struct Halo3CamoSortedPart {
    pub material: Arc<Halo3Material>,
    behind: std::sync::atomic::AtomicBool,
}

impl Halo3CamoSortedPart {
    /// The part of `material`, drawn after the camo until set otherwise.
    pub fn new(material: Arc<Halo3Material>) -> Self {
        Self { material, behind: std::sync::atomic::AtomicBool::new(false) }
    }

    /// Whether the part draws ahead of the camo this frame.
    pub fn set_behind(&self, behind: bool) {
        self.behind.store(behind, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn behind(&self) -> bool {
        self.behind.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The material's entry `entry` draws, if this part draws it this frame.
    pub fn mapped(&self, entry: EntryName) -> Option<EntryName> {
        camo_sorted_entry(entry, self.behind())
    }
}

/// What a camo-sorted part draws for `entry`: its lit pass under [`LIT`]
/// when drawn after the camo, under [`LIT_BEHIND_CAMO`] when `behind` (ahead
/// of it), never both; any other entry as it is.
pub fn camo_sorted_entry(entry: EntryName, behind: bool) -> Option<EntryName> {
    if entry == LIT {
        (!behind).then_some(LIT)
    } else if entry == LIT_BEHIND_CAMO {
        behind.then_some(LIT)
    } else {
        Some(entry)
    }
}

impl MaterialPasses for Halo3CamoSortedPart {
    fn animated_images(&self, visit: &mut dyn FnMut(MaterialTexture, InterfaceTextureKind)) {
        self.material.animated_images(visit);
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        self.mapped(entry).and_then(|entry| self.material.pass(entry, vertex))
    }

    fn merges_instances(&self, entry: EntryName) -> bool {
        self.material.merges_instances(self.mapped(entry).unwrap_or(entry))
    }

    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        self.mapped(entry).map_or_else(Vec::new, |entry| self.material.draw_textures(entry, draw))
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        self.mapped(entry).map_or_else(Vec::new, |entry| self.material.draw_uniforms(entry, draw))
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.material.stage(id)
    }

    fn sort_layer(&self) -> SortLayer {
        self.material.sort_layer()
    }
}

#[cfg(test)]
mod tests_halo3 {
    use super::*;

    const STAGE: &str = "#version 450 core\ninvariant gl_Position;\n// wgpu bindings\nlayout(std140, set = 0, binding = 0) uniform hlsl_Params {\n    mat4 View_Projection;\n};\n// end of wgpu bindings\nvoid main() {\n    gl_Position = hlsl_result.p;\n}\n";

    /// The header goes first in the block, and every `gl_Position` write is
    /// followed by the y turn, and the depth fix-up only under `GlFixup`; a
    /// pixel stage keeps its position writes (it has none) and a vertex stage
    /// without one is refused.
    #[test]
    fn a_stage_gains_the_header_and_its_clip_fixups() {
        let object = patch_stage(STAGE, Stage::Vertex, DepthConvention::GlFixup).unwrap();
        let block = object.find(BLOCK_OPENING).unwrap();
        let header = object.find("mat4 baboon_draw_view_projection;").unwrap();
        let first = object.find("mat4 View_Projection;").unwrap();
        assert!(block < header && header < first, "{object}");
        let write = object.find("gl_Position = hlsl_result.p;").unwrap();
        let flip = object.find("gl_Position.y = -gl_Position.y;").unwrap();
        let depth = object.find("gl_Position.z = (gl_Position.w - gl_Position.z) * 0.5;").unwrap();
        assert!(write < flip && flip < depth);
        let level = patch_stage(STAGE, Stage::Vertex, DepthConvention::Direct).unwrap();
        assert!(level.contains("gl_Position.y = -gl_Position.y;") && !level.contains("gl_Position.z ="));
        let pixel = patch_stage(STAGE, Stage::Pixel, DepthConvention::GlFixup).unwrap();
        assert!(pixel.contains(HEADER_MEMBERS) && !pixel.contains("gl_Position.y"));
        let without = STAGE.replace("gl_Position = hlsl_result.p;", "hlsl_result.p = vec4(0.0);");
        assert!(patch_stage(&without, Stage::Vertex, DepthConvention::GlFixup).is_err(), "no position write, no stage");
    }

    /// A reversed GL-form point maps into wgpu's 0..1 with near at 1, as the
    /// fix-up the patch appends computes it.
    #[test]
    fn the_fixup_reverses_gl_depth() {
        let fix = |z: f32, w: f32| (w - z) * 0.5 / w;
        assert_eq!(fix(-2.0, 2.0), 1.0, "near (z = -w) is 1");
        assert_eq!(fix(2.0, 2.0), 0.0, "far (z = w) is 0");
        assert!(fix(0.0, 2.0) > fix(1.0, 2.0), "nearer is greater");
    }

    /// Each level object's values come from its own entry: a device's
    /// position and power by name, its change colours and world sphere; a
    /// draw naming another kind (a structure instance) or an object past
    /// the table takes the default.
    #[test]
    fn a_level_draw_takes_its_own_objects_values() {
        use crate::render::render_objects::Halo3LevelObjects;
        use blam_sim::objects::object_placement::LevelObject;
        use blam_sim::devices::devices::DeviceRest;
        use crate::render::render_instance::PickId;
        use blam_tags::math::real_math::BoundingSphere;
        let object = |colour: f32, device: Option<DeviceRest>| LevelObject {
            created: 0,
            placement: 0,
            kind: blam_sim::objects::object_placement::ObjectType::Machine,
            definition: None,
            model: None,
            name: None,
            variant: String::new(),
            permutations: Vec::new(),
            change_colors: [[colour, 0.0, 0.0], [1.0; 3], [1.0; 3], [1.0; 3]],
            transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            sphere: BoundingSphere { center: [colour, 2.0, 3.0], radius: 4.0 },
            parent: None,
            root: 0,
            bsps: blam_sim::scenario::scenario_constants::BspMask::EMPTY,
            cluster: None,
            device,
            light: 0,
            casts_shadow: false,
            cubemap: None,
            fade: Default::default(),
            pose: None,
        };
        let objects = Halo3LevelObjects::from_list(blam_sim::objects::object_placement::LevelObjects {
            objects: vec![object(0.25, None), object(0.5, Some(DeviceRest { position: 0.75, power: 1.0, reversed: false }))],
            ..Default::default()
        });
        let states = Halo3LevelObjectState::of(&objects);
        let second = Halo3LevelObjectState::for_pick(&states, Some(PickId::object(1)));
        assert_eq!(second.change_colors[0], [0.5, 0.0, 0.0]);
        assert_eq!(second.bound_sphere, [0.5, 2.0, 3.0, 4.0]);
        let functions = second.functions.expect("a device's values");
        assert_eq!((functions["position"], functions["power"]), (0.75, 1.0));
        assert!(Halo3LevelObjectState::for_pick(&states, Some(PickId::object(0))).functions.is_none(), "no device, no functions");
        let structure = Halo3LevelObjectState::for_pick(&states, Some(PickId::instance(1)));
        assert_eq!(structure.change_colors, [[1.0; 3]; 4], "a structure instance 1 is not object 1");
        assert_eq!(Halo3LevelObjectState::for_pick(&states, Some(PickId::object(7))).bound_sphere, [0.0, 0.0, 0.0, 1.0]);
    }

    fn member(name: &str, ty: ValueType, offset: u32, count: u32) -> UniformMember {
        UniformMember { name: name.to_owned(), ty, offset, stride: if count > 1 { 16 } else { 0 }, count }
    }

    fn word(bytes: &[u8], at: usize) -> [u8; 4] {
        bytes[at..at + 4].try_into().unwrap()
    }

    /// Members land at their offsets in their types, as `set_value` sets
    /// them; a pairing it ignores stays zero.
    #[test]
    fn members_are_written_as_set_value_sets_them() {
        let mut bytes = vec![0u8; 256];
        write_member(&mut bytes, &member("a", ValueType::Vec3, 16, 1), &MemberValue::Value(Gen3Value::Floats([1.0, 2.0, 3.0, 4.0])));
        assert_eq!(f32::from_le_bytes(word(&bytes, 24)), 3.0);
        assert_eq!(word(&bytes, 28), [0; 4], "a vec3 writes three floats");
        write_member(&mut bytes, &member("b", ValueType::UInt, 0, 1), &MemberValue::Value(Gen3Value::Integer(1)));
        assert_eq!(u32::from_le_bytes(word(&bytes, 0)), 1);
        write_member(&mut bytes, &member("c", ValueType::Float, 4, 1), &MemberValue::Value(Gen3Value::Integer(3)));
        assert_eq!(f32::from_le_bytes(word(&bytes, 4)), 3.0);
        let matrix: [f32; 16] = std::array::from_fn(|i| i as f32);
        write_member(&mut bytes, &member("m", ValueType::Mat4, 64, 1), &MemberValue::Matrix(matrix));
        assert_eq!(f32::from_le_bytes(word(&bytes, 64 + 4 * 13)), 13.0, "column-major, in upload order");
        let rows = vec![[1.0; 4], [2.0; 4], [3.0; 4]];
        write_member(&mut bytes, &member("r", ValueType::Float, 128, 2), &MemberValue::Value(Gen3Value::FloatArray(rows)));
        assert_eq!(f32::from_le_bytes(word(&bytes, 144)), 2.0, "a widened scalar array: each element's x at stride 16");
        assert_eq!(word(&bytes, 148), [0; 4]);
        assert_eq!(word(&bytes, 160), [0; 4], "only `count` elements");
        let before = bytes.clone();
        write_member(&mut bytes, &member("v", ValueType::Vec4, 192, 1), &MemberValue::Value(Gen3Value::Integer(7)));
        assert_eq!(bytes, before, "an integer into a vec4 is ignored, as set_value ignores it");
    }

    /// A part's node map lays the pose out by slot: slot `k` takes model
    /// node `map[k]`'s three rows, identity for a node past the pose, and
    /// `node_rows` then keeps the spare still. The control: the unmapped
    /// pose puts node 0 first.
    #[test]
    fn a_node_map_lays_the_pose_out_by_slot() {
        let pose: Vec<[f32; 4]> = (0..6).map(|row| [row as f32; 4]).collect();
        let mapped = mapped_pose(&pose, &[1, 0, 7]);
        assert_eq!(mapped.len(), 9);
        assert_eq!((mapped[0], mapped[2]), ([3.0; 4], [5.0; 4]), "slot 0 is node 1");
        assert_eq!(mapped[3], [0.0; 4], "slot 1 is node 0");
        assert_eq!((mapped[6], mapped[8]), ([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]), "a node past the pose stands still");
        let rows = node_rows(12, &mapped, None);
        assert_eq!(rows[0], [3.0; 4]);
        assert_eq!(rows[9], [1.0, 0.0, 0.0, 0.0], "the spare is still");
        assert_ne!(node_rows(12, &pose, None)[0], rows[0], "the control: unmapped, slot 0 is node 0");
    }

    /// Node rows: identity everywhere, the pose up to the spare, the spare
    /// kept identity; a placement moves every node and the spare with it.
    #[test]
    fn node_rows_keep_a_still_spare_and_take_the_placement() {
        let pose = vec![[2.0, 0.0, 0.0, 5.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0]];
        let rows = node_rows(9, &pose, None);
        assert_eq!(rows.len(), 9);
        assert_eq!(rows[0], [2.0, 0.0, 0.0, 5.0]);
        assert_eq!(rows[6], [1.0, 0.0, 0.0, 0.0], "the spare node is still");
        let long: Vec<[f32; 4]> = vec![[9.0; 4]; 30];
        assert_eq!(node_rows(9, &long, None)[6], [1.0, 0.0, 0.0, 0.0], "a pose past the spare does not reach it");
        let mut moved = [0.0f32; 12];
        moved[0] = 1.0;
        moved[4] = 1.0;
        moved[8] = 1.0;
        moved[9] = 10.0;
        let placed = node_rows(9, &pose, Some(&moved));
        assert_eq!(placed[0], [2.0, 0.0, 0.0, 15.0], "translated by the placement");
        assert_eq!(placed[6], [1.0, 0.0, 0.0, 10.0], "the spare goes with the object");
    }

    /// MIP-RULE: a gen3 map loads exactly the levels its bitmap stores, as
    /// `upload_image_linear` takes them: none for a bitmap built without
    /// mips (one level at any distance, the elite's eyes), a volume's stored
    /// levels too (before, one level whatever it stored), and a flat's
    /// registered ones where the loader gave none. The control: an image no
    /// bitmap stores generates its chain.
    #[test]
    fn a_gen3_map_loads_its_stored_levels_only() {
        use blam_sim::bitmaps::bitmap_texels::TextureImage;
        use blam_sim::bitmaps::bitmap_stored::register_flat_levels;
        let flat = |rgba: Arc<blam_sim::bitmaps::bitmap_texels::Texels>, side: usize| Image::Flat(TextureImage { rgba, width: side, height: side, repeat_x: true, repeat_y: true, scale: [1.0, 1.0] });
        let load = |image: Image, mips: Option<Arc<[Image]>>| match (ImageSource { image: Arc::new(image), texels: ImageTexels::Linear, mips }).load().unwrap() {
            OwnedTexture::Raw { mips, bytes, .. } => (mips, bytes),
            OwnedTexture::Bitmap { .. } => panic!("raw"),
        };
        assert_eq!(load(flat(Arc::new(vec![7u8; 64].into()), 4), Some(Arc::from(Vec::new()))).0, 1, "built without mips");
        let volume = Image::volume_of(2, 2, 2, vec![100u8; 32]);
        let stored: Arc<[Image]> = Arc::from(vec![Image::volume_of(1, 1, 1, vec![3u8; 4])]);
        let (mips, bytes) = load(volume, Some(stored));
        assert_eq!((mips, &bytes[32..]), (2, &[3u8; 4][..]), "a volume's stored level");
        let registered = Arc::new(vec![7u8; 64].into());
        register_flat_levels(&registered, Arc::from(vec![flat(Arc::new(vec![1u8; 16].into()), 2), flat(Arc::new(vec![2u8; 4].into()), 1)]));
        let (mips, bytes) = load(flat(Arc::clone(&registered), 4), None);
        assert_eq!((mips, &bytes[64..80]), (3, &[1u8; 16][..]), "the decode's registered levels");
        // The control.
        assert_eq!(load(flat(Arc::new(vec![7u8; 64].into()), 4), None).0, 3, "no bitmap stores it: generated");
    }

    /// A level averages its four texels; sRGB texels in linear light (two
    /// texels of 0 and 255 average to 188, not 128) and signed texels as
    /// signed values.
    #[test]
    fn levels_average_in_the_texels_space() {
        let rgba = [0, 0, 0, 255, 255, 255, 255, 255, 0, 0, 0, 255, 255, 255, 255, 255];
        let (linear, w, h) = next_level(&rgba, 2, 2, ImageTexels::Linear);
        assert_eq!((w, h), (1, 1));
        assert_eq!(linear[0], 128);
        let (srgb, ..) = next_level(&rgba, 2, 2, ImageTexels::Srgb);
        assert_eq!(srgb[0], 188);
        assert_eq!(srgb[3], 255, "alpha is linear");
        let signed = [0x80, 0x7f, 0, 0, 0x80, 0x7f, 0, 0, 0x7f, 0x7f, 0, 0, 0x7f, 0x7f, 0, 0];
        let (out, ..) = next_level(&signed, 2, 2, ImageTexels::Signed);
        // -128, -128, 127, 127: -0.5, rounded half away from zero as
        // `f32::round` does (GL leaves a signed level's rounding to the driver).
        assert_eq!(out[0] as i8, -1);
        assert_eq!(out[1] as i8, 127);
        let (odd, w, h) = next_level(&[10; 12], 3, 1, ImageTexels::Linear);
        assert_eq!((w, h, odd.len()), (1, 1, 4));
    }

    /// A pixel stage's `dFdy` reads DirectX's `ddy` (negated: the picture is
    /// drawn turned), declared after the directives and before its first
    /// use; a stage with no `dFdy` is left alone (the control).
    #[test]
    fn screen_y_derivatives_turn_to_dx11() {
        let stage = "#version 450 core\n#extension GL_EXT_x : enable\nlayout(location = 0) in vec3 p;\nvec3 n() { return cross(dFdx(p), dFdy(p)); }\nvoid main() { float y = dFdy(p.x); }\n";
        let turned = screen_y_derivatives_as_dx11(stage);
        assert!(turned.starts_with("#version 450 core\n#extension GL_EXT_x : enable\nfloat hlsl_ddy(float v) { return -dFdy(v); }\n"), "{turned}");
        assert!(turned.contains("cross(dFdx(p), hlsl_ddy(p))") && turned.contains("float y = hlsl_ddy(p.x);"), "{turned}");
        assert_eq!(turned.matches("dFdy(").count(), 4, "only the helpers call it");
        assert!(turned.find("vec4 hlsl_ddy").unwrap() < turned.find("layout(location").unwrap());
        let plain = "#version 450 core\nvoid main() { float x = dFdx(1.0); }\n";
        assert_eq!(screen_y_derivatives_as_dx11(plain), plain);
        // `patch_stage` turns a pixel stage's and leaves a vertex stage's.
        let pixel = patch_stage(stage, Stage::Pixel, DepthConvention::Direct).unwrap();
        assert!(pixel.contains("hlsl_ddy(p)"), "{pixel}");
        let vertex_stage = "#version 450 core\nvoid main() {\n    gl_Position = vec4(dFdy(1.0));\n}\n";
        assert!(patch_stage(vertex_stage, Stage::Vertex, DepthConvention::Direct).unwrap().contains("vec4(dFdy(1.0))"));
    }

    /// The bake's sampler, as `gen3_apply_sampler` sets GL.
    #[test]
    fn baked_samplers_follow_gen3_apply_sampler() {
        let state = baked_sampler(Sampler { address: [BitmapAddressMode::BlackBorder, BitmapAddressMode::Mirror], filter: BitmapFilterMode::Anisotropic4Expensive, mips: [None; 2] });
        assert_eq!(state.address, [wgpu::AddressMode::ClampToBorder, wgpu::AddressMode::MirrorRepeat, wgpu::AddressMode::ClampToBorder]);
        assert_eq!((state.filter, state.anisotropy, state.border), (Filter::Anisotropic, 4, Some([0.0; 4])));
        let point = baked_sampler(Sampler { address: [BitmapAddressMode::Clamp; 2], filter: BitmapFilterMode::Point, mips: [None; 2] });
        assert_eq!((point.filter, point.border), (Filter::Point, None));
    }

    /// Storage order of a cube's faces is the game's slots: face f at slot
    /// `CUBE_FACE_SLOTS[f]`.
    #[test]
    fn cube_faces_are_stored_in_the_games_slots() {
        let slots = [0usize, 2, 1, 3, 4, 5];
        for (slot, face) in CUBE_STORAGE_ORDER.iter().enumerate() {
            assert_eq!(slots[*face], slot);
        }
    }

    /// A mode that only adds keeps the target's alpha, an alpha blend writes
    /// it; opaque and albedo passes blend nothing and write depth.
    #[test]
    fn pass_states_follow_the_gl_blend() {
        let additive = pass_state(LIT, AlphaBlendMode::Additive, false);
        assert_eq!(additive.write_mask[0], wgpu::ColorWrites::COLOR.bits() as u8);
        assert!(!additive.depth_write && additive.blend[0] != BlendKey::NONE);
        let alpha = pass_state(LIT, AlphaBlendMode::AlphaBlend, true);
        assert_eq!((alpha.write_mask[0], alpha.cull), (wgpu::ColorWrites::ALL.bits() as u8, CullKey::NONE));
        let opaque = pass_state(LIT, AlphaBlendMode::Opaque, false);
        assert!(opaque.depth_write && opaque.blend[0] == BlendKey::NONE && opaque.cull == CullKey::BACK);
        assert_eq!(pass_state(ALBEDO, AlphaBlendMode::Opaque, false), opaque);
    }

    fn pass_light(x: f32) -> Halo3PassLight {
        Halo3PassLight { rows: [[x, 0.0, 0.0, 0.0]; 5], projection: [0.0; 16], gel: None }
    }

    /// Every light entry draws the one `dynamic_light` pass with its own
    /// light of the frame; a light past the frame's, or any other entry,
    /// draws none.
    #[test]
    fn light_entries_share_the_dynamic_pass() {
        assert_eq!(kept_entry(DYNAMIC_LIGHTS[3]), (DYNAMIC_LIGHT, Some(3)));
        assert_eq!(kept_entry(LIT), (LIT, None));
        assert_eq!(kept_entry(DECAL), (DECAL, None));
        let values = Halo3ObjectValues { lights: Arc::from(vec![pass_light(1.0), pass_light(2.0)]), ..Default::default() };
        assert_eq!(Halo3Material::entry_light(DYNAMIC_LIGHTS[1], &values).map(|light| light.rows[0][0]), Some(2.0));
        assert!(Halo3Material::entry_light(DYNAMIC_LIGHTS[2], &values).is_none(), "past the frame's lights");
        assert!(Halo3Material::entry_light(LIT, &values).is_none());
        let names: std::collections::HashSet<_> = DYNAMIC_LIGHTS.iter().map(|entry| entry.0).collect();
        assert_eq!(names.len(), MAX_DYNAMIC_LIGHTS, "one name a light");
    }

    /// A pre-lighting decal blends into the albedo target alone (every
    /// channel), writes no depth and is pulled toward the eye; an opaque one
    /// overwrites; a light's pass adds on colour and alpha without depth.
    #[test]
    fn decal_and_light_states_follow_the_gl_preview() {
        let all = wgpu::ColorWrites::ALL.bits() as u8;
        let decal = decal_pass_state(AlphaBlendMode::AlphaBlend, false);
        assert_eq!(decal.write_mask, [all, 0, 0, 0]);
        assert!(!decal.depth_write && decal.bias == decal_bias() && decal.bias != DepthBiasKey::NONE);
        assert!(decal.blend[0] != BlendKey::NONE && decal.blend[1] == BlendKey::NONE && decal.cull == CullKey::BACK);
        let opaque = decal_pass_state(AlphaBlendMode::Opaque, true);
        assert!(opaque.blend[0] == BlendKey::NONE && opaque.cull == CullKey::NONE);
        let light = dynamic_light_state(false);
        let add = light.blend[0].state().expect("a blend");
        assert_eq!((add.color.src_factor, add.color.dst_factor, add.alpha.dst_factor), (wgpu::BlendFactor::One, wgpu::BlendFactor::One, wgpu::BlendFactor::One));
        assert!(!light.depth_write && light.write_mask == [all; 4]);
        assert_eq!(light.bias, DepthBiasKey::NONE, "the control: only decals are biased");
    }

    /// `View` and `Camera_To_World` from a camera looking down +y with +z up:
    /// left is -x (as `view_matrix` unrotates it), right +x, backward -y.
    #[test]
    fn camera_matrices_follow_the_gl_preview() {
        let (view, to_world) = camera_matrices([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 2.0, 3.0]);
        let column = |m: &[f32; 16], c: usize| [m[c], m[4 + c], m[8 + c]];
        assert_eq!(column(&view, 1), [-1.0, 0.0, 0.0], "left");
        assert_eq!(column(&view, 3), [1.0, 2.0, 3.0], "the eye");
        assert_eq!(column(&to_world, 0), [1.0, 0.0, 0.0], "right");
        assert_eq!(column(&to_world, 2), [0.0, -1.0, 0.0], "backward");
    }

    /// A level draw's globals: a probe's lighting constants and dominant
    /// light where the instance has one; the GL preview's default dominant
    /// light and no constants where it has none; the frame's constants either way.
    #[test]
    fn level_globals_take_the_probe() {
        let light = Halo3ObjectLight::new(blam_sim::geometry::geometry_sampling::Sh9Light::default_sample());
        let view = View { size: [800, 600], position: [1.0, 2.0, 3.0], ..View::default() };
        assert_eq!(level_global("p_lighting_constant_3", &view, Some(&light)), Some(Gen3Value::Floats(light.constants[3])));
        assert_eq!(level_global("p_lighting_constant_3", &view, None), None);
        let d = light.sample.dominant_direction;
        assert_eq!(level_global("k_ps_dominant_light_direction", &view, Some(&light)), Some(Gen3Value::Floats([d[0], d[1], d[2], 1.0])));
        assert_eq!(level_global("k_ps_dominant_light_direction", &view, None), Some(Gen3Value::Floats([0.0, 0.0, -1.0, 1.0])));
        assert_eq!(level_global("v_always_true", &view, None), Some(Gen3Value::Integer(1)));
        assert_eq!(level_global("ps_global_viewport_res", &view, None), Some(Gen3Value::Floats([800.0, 600.0, 0.0, 0.0])));
        assert_eq!(level_global("Camera_Position_PS", &view, None), Some(Gen3Value::Floats([1.0, 2.0, 3.0, 0.0])));
    }

    /// F10-SKYATM: in a level an object draw takes the view's atmosphere
    /// constants (as its method fogs) and the camera fx exposure, where
    /// `level_global` alone answers "disabled" and the fixed exposure; any
    /// other name is left to `level_global`.
    #[test]
    fn a_level_view_fogs_and_exposes_object_draws() {
        use blam_sim::render::camera_fx_settings::CameraFxValues;
        let mut atmosphere = blam_sim::sky_atm::atmosphere::DISABLED;
        for (i, c) in atmosphere.iter_mut().enumerate() {
            *c = [i as f32 + 0.5; 4];
        }
        let globals = Halo3ViewGlobals::default();
        for (name, index) in [("v_atmosphere_constant_0", 0), ("v_atmosphere_constant_1", 1), ("v_atmosphere_constant_5", 5), ("v_atmosphere_constant_extra", 6)] {
            assert_eq!(level_view_value(name, &globals, &atmosphere), Some(Gen3Value::Floats(atmosphere[index])), "{name}");
        }
        assert_eq!(level_global("v_atmosphere_constant_1", &View::default(), None), Some(Gen3Value::Floats([0.0, 0.0, 0.0, -1.0])), "the control: unfogged alone");
        assert_eq!(level_view_value("g_exposure", &globals, &atmosphere), Some(Gen3Value::Floats(CameraFxValues::default().g_exposure())));
        assert_eq!(level_view_value("v_alt_exposure", &globals, &atmosphere), Some(Gen3Value::Floats(CameraFxValues::default().g_alt_exposure())));
        assert_eq!(level_view_value("v_atmosphere_constant_9", &globals, &atmosphere), None);
        assert_eq!(level_view_value("Camera_Position_PS", &globals, &atmosphere), None);
    }

    /// The skinned layout packs its seven attributes in 88 bytes at the fixed
    /// locations, and a pass reading an attribute it lacks is refused.
    #[test]
    fn the_skinned_layout_feeds_the_skinned_vertex_only() {
        let layout = skinned_layout();
        let sum: u32 = layout.attributes.iter().map(|a| a.format.size()).sum();
        assert_eq!(sum, layout.stride);
        assert_eq!(layout.attributes[0].location, 0, "POSITION0 is location 0");
        let attribute = |semantic: &str, ty| blam_shade::interface::Attribute { semantic: semantic.to_owned(), location: 0, ty };
        let fed = WgpuInterface { attributes: vec![attribute("POSITION0", ValueType::Vec3), attribute("BLENDINDICES0", ValueType::Vec4)], ..Default::default() };
        assert!(attributes_fed(&fed, false).is_ok());
        let colour = WgpuInterface { attributes: vec![attribute("COLOR0", ValueType::Vec4)], ..Default::default() };
        assert!(attributes_fed(&colour, false).is_err());
        let uint_indices = WgpuInterface { attributes: vec![attribute("BLENDINDICES0", ValueType::UVec4)], ..Default::default() };
        assert!(attributes_fed(&uint_indices, false).is_err(), "integer indices would need an integer stream");
        // The PRT coefficients only with the stream beside the vertex.
        let prt = WgpuInterface { attributes: vec![attribute("POSITION0", ValueType::Vec3), attribute("BLENDWEIGHT1", ValueType::Float)], ..Default::default() };
        assert!(attributes_fed(&prt, true).is_ok());
        assert!(attributes_fed(&prt, false).is_err(), "the control: no stream, no coefficients");
    }

    /// The PRT stream follows `Gen3PrtStream`: nine floats a vertex, the
    /// first attribute four wide at 0, the others three wide 12 and 24 bytes
    /// in, at the back end's `BLENDWEIGHT1..3` locations, none of them the
    /// skinned vertex's; with it bound the layout id differs from the bare
    /// vertex's (the executor would skip a pass naming the wrong one).
    #[test]
    fn the_prt_stream_follows_gen3_prt_stream() {
        let layout = prt_stream_layout();
        assert_eq!(layout.stride as usize, std::mem::size_of::<[f32; blam_sim::geometry::geometry_definitions::COEFFICIENTS]>());
        let offsets: Vec<u32> = layout.attributes.iter().map(|a| a.offset).collect();
        assert_eq!(offsets, [0, 12, 24]);
        assert_eq!(layout.attributes[0].format, VertexFormat::Float32x4);
        let at = |semantic: &str| blam_shade::hlsl::wgpu_layout::attribute_location(semantic).unwrap();
        assert_eq!(layout.attributes.iter().map(|a| a.location).collect::<Vec<_>>(), [at("BLENDWEIGHT1"), at("BLENDWEIGHT2"), at("BLENDWEIGHT3")]);
        let skinned: Vec<u32> = skinned_layout().attributes.iter().map(|a| a.location).collect();
        assert!(layout.attributes.iter().all(|a| !skinned.contains(&a.location)));
        assert!(layout.attributes.iter().all(|a| a.offset + a.format.size() <= layout.stride));
        assert_ne!(prt_layout_id(), skinned_layout().id());
        assert_eq!(prt_layout_id(), layout_id_with(&skinned_layout(), [&prt_stream(Some(Arc::from(vec![0u8; 36])))]));
    }

    /// The camo stage undoes the tone curve on what it hides, as the GL
    /// preview's `pass_of` does: the root of `1.5x - 0.5x³` (0.5 reads back
    /// from 0.6875), and a stage without the read is refused. The control:
    /// the unpatched read would take 0.6875 as is. The level's globals hand
    /// the camo the game's factor ([`ACTIVE_CAMO_FACTOR`]).
    #[test]
    fn camo_reads_behind_ahead_of_the_tone_curve() {
        let stage = "#version 450 core\nvoid main() {\n    vec3 l_true_scene_color = l_ldr_color.xyz;\n}\n";
        let patched = undo_camo_tone_curve(stage).unwrap();
        assert!(patched.contains("2.0 * sin(asin(clamp(l_ldr_color.xyz, 0.0, 1.0)) / 3.0)"), "{patched}");
        assert!(!patched.contains(TRUE_SCENE_COLOR));
        for light in [0.25f64, 0.5, 0.9] {
            let curved = 1.5 * light - 0.5 * light.powi(3);
            let undone = 2.0 * (curved.asin() / 3.0).sin();
            assert!((undone - light).abs() < 1e-9, "{light}: {undone}");
            assert!((curved - light).abs() > 0.05, "the control: the curve moves {light}");
        }
        assert!(undo_camo_tone_curve("#version 450 core\nvoid main() {}\n").is_err());
        assert_eq!(level_global("k_ps_active_camo_factor", &View::default(), None), Some(Gen3Value::Floats(ACTIVE_CAMO_FACTOR)));
    }

    /// The camo pass blends `SRC_ALPHA, ONE_MINUS_SRC_ALPHA` on colour and
    /// alpha, tests depth without writing it and culls as the model does
    /// (`camo_state(false, ..)`); the PRT passes take the lit pass's state.
    #[test]
    fn camo_and_prt_states_follow_the_gl_preview() {
        let camo = camo_pass_state(false);
        assert!(!camo.depth_write);
        assert_eq!(camo.cull, CullKey::BACK);
        assert_eq!(camo.blend[0], BlendKey::new(blend_state(AlphaBlendMode::AlphaBlend)));
        assert_eq!(camo.write_mask[0], wgpu::ColorWrites::ALL.bits() as u8);
        assert_eq!(camo_pass_state(true).cull, CullKey::NONE);
        assert_ne!(camo.blend[0], pass_state(LIT, AlphaBlendMode::Opaque, false).blend[0], "the control: the lit pass does not blend");
    }

    /// The shield impact adds (`gen3_set_blend(Additive)`: `ONE, ONE`, the
    /// target's alpha kept), depth tested and not written, culled as the
    /// frame culls. The control: the camo's alpha blend is another state.
    #[test]
    fn the_shield_adds_over_the_scene() {
        let shield = shield_pass_state(false);
        assert!(!shield.depth_write);
        assert_eq!(shield.blend[0], BlendKey::new(blend_state(AlphaBlendMode::Additive)));
        assert_eq!(shield.write_mask[0], wgpu::ColorWrites::COLOR.bits() as u8);
        assert_eq!(shield.cull, CullKey::BACK);
        assert_eq!(shield_pass_state(true).cull, CullKey::NONE);
        assert_ne!(shield.blend[0], camo_pass_state(false).blend[0]);
    }

    /// The shield's noise binds by its source name: the translator's
    /// `LocalTexture_shield_impact_noise_texture1` finds the settings'
    /// `shield_impact_noise_texture1`, as `draw_pass` strips the prefix
    /// (switch-failures-3: unstripped, both noises bound the solid
    /// placeholder). The control: another sampler finds nothing, and each
    /// noise finds its own map.
    #[test]
    fn the_shield_noise_binds_by_its_source_name() {
        use blam_sim::render_methods::render_method_types::Gen3ShieldSettings;
        use blam_sim::bitmaps::bitmap_texels::TextureImage;
        let image = |width| {
            Arc::new(Image::Flat(TextureImage { rgba: Arc::new(vec![0; 4 * width].into()), width, height: 1, repeat_x: true, repeat_y: true, scale: [1.0, 1.0] }))
        };
        let settings = Gen3ShieldSettings {
            procedural: false,
            values: Default::default(),
            textures: vec![Gen3Texture::plain("shield_impact_noise_texture1", image(1)), Gen3Texture::plain("shield_impact_noise_texture2", image(2))],
        };
        let found = |binding: &str| shield_noise(&settings, binding).map(|texture| texture.uniform.as_str());
        assert_eq!(found("LocalTexture_shield_impact_noise_texture1"), Some("shield_impact_noise_texture1"));
        assert_eq!(found("LocalTexture_shield_impact_noise_texture2"), Some("shield_impact_noise_texture2"));
        assert_eq!(found("shield_impact_noise_texture2"), Some("shield_impact_noise_texture2"));
        assert_eq!(found("LocalTexture_albedo_texture"), None, "the control: a map the settings do not hold");
    }

    /// A blended part split against the camo answers its lit pass under
    /// one entry only: [`LIT`] after the camo, [`LIT_BEHIND_CAMO`] ahead of
    /// it, every other entry as it is (the material decides those). The
    /// control: two distinct entries, so the stages cannot both draw it.
    #[test]
    fn a_camo_sorted_part_draws_its_lit_pass_once() {
        let mapped = |behind: bool, entry| camo_sorted_entry(entry, behind);
        assert_eq!(mapped(false, LIT), Some(LIT));
        assert_eq!(mapped(false, LIT_BEHIND_CAMO), None);
        assert_eq!(mapped(true, LIT), None);
        assert_eq!(mapped(true, LIT_BEHIND_CAMO), Some(LIT));
        assert_eq!(mapped(true, ACTIVE_CAMO), Some(ACTIVE_CAMO));
        assert_ne!(LIT, LIT_BEHIND_CAMO, "the control: two entries");
    }

    /// `pass_of`'s clamp follows the occlusion ratio's write and leaves a
    /// stage without one as it was.
    #[test]
    fn the_prt_ratio_is_clamped_as_the_gl_preview_clamps_it() {
        let stage = "void main() {\n    v_TEXCOORD7 = hlsl_result.prt_ravi_diff;\n}\n";
        let clamped = clamp_prt_ravi(stage);
        assert!(clamped.contains("v_TEXCOORD7 = hlsl_result.prt_ravi_diff;\n    v_TEXCOORD7.x = min(v_TEXCOORD7.x, 1.0);"), "{clamped}");
        assert_eq!(clamp_prt_ravi("void main() {}\n"), "void main() {}\n");
    }

    /// A PRT part answers the lit entry with its slot's pass and every other
    /// entry as its material does; its slot follows `gen3_lit_pass`.
    #[test]
    fn prt_slots_follow_gen3_lit_pass() {
        use blam_sim::geometry::geometry_definitions::Gen3PrtKind;
        assert_eq!(prt_slot(Gen3PrtKind::Ambient), Some(0));
        assert_eq!(prt_slot(Gen3PrtKind::Linear), Some(1));
        assert_eq!(prt_slot(Gen3PrtKind::Quadratic), Some(2));
        assert_eq!(prt_slot(Gen3PrtKind::None), None);
        assert_eq!(Halo3PrtPart::answers(LIT, 1), PRT_ENTRIES[1]);
        assert_eq!(Halo3PrtPart::answers(ALBEDO, 1), ALBEDO);
        assert_eq!(Halo3PrtPart::answers(ACTIVE_CAMO, 2), ACTIVE_CAMO);
    }

    /// The soft fade reads the scene depth only where the level holds it
    /// read-only and the free camera drew it: both transparent sorts of the
    /// level frame, which `halo3_frame` makes depth read-only. Controls: the
    /// lit opaque stage (it writes depth) and an orbit view (GL form) bind
    /// nothing.
    #[test]
    fn the_soft_fade_reads_depth_in_the_level_transparents_only() {
        use crate::render::views::render_player_view::halo3_frame;
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::render::camera_fx_settings::CameraFxValues;
        let frame = halo3_frame(&CameraFxValues::default().post_chain(), &[], &[]);
        for name in DEPTH_READ_ONLY_STAGES {
            let stage = frame.stages.iter().find(|s| s.name == name).unwrap_or_else(|| panic!("{name}"));
            assert!(stage.depth_read_only, "{name} must hold the depth read-only to sample it");
        }
        let free = FlyingCamera::default().view([64, 32]);
        assert!(soft_fade_reads_depth(DEPTH_READ_ONLY_STAGES[0], &free));
        assert!(soft_fade_reads_depth(DEPTH_READ_ONLY_STAGES[1], &free));
        assert!(!soft_fade_reads_depth("halo3 static lighting", &free), "control: a depth-writing stage");
        let orbit = View { depth: DepthConvention::GlFixup, ..free };
        assert!(!soft_fade_reads_depth(DEPTH_READ_ONLY_STAGES[0], &orbit), "control: another depth form");
    }

    /// Only `depth_map` moves onto the depth target; the pass's other
    /// textures (the control) stay as they were.
    #[test]
    fn only_the_soft_fade_map_binds_the_depth() {
        use blam_shade::shader_compiler::shader_include_gen3::SOFT_FADE_DEPTH;
        let binding = |name: &str, binding: u32| TextureBinding { name: name.to_owned(), kind: InterfaceTextureKind::D2, binding, sampler_slot: binding };
        // Listed out of binding order: textures follow the binding order.
        let interface = WgpuInterface { textures: vec![binding(SOFT_FADE_DEPTH, 1), binding("UserParameterTexture_base_map", 0)], ..Default::default() };
        let placeholder = |name: &str| material_texture_placeholder(name);
        let mut textures = vec![placeholder("base"), placeholder("depth")];
        let mut bindings: Vec<_> = interface.textures.iter().collect();
        bindings.sort_by_key(|binding| binding.binding);
        bind_soft_fade_depth(bindings, &[], &mut textures);
        assert_eq!(textures[0].frame_target(), None, "control: base_map keeps its texture");
        assert_eq!(textures[1].frame_target(), Some(TargetRef::Depth));
    }

    /// A level method lists its textures in its interface's order, not by
    /// binding: the depth lands on `depth_map`'s place in the list given.
    /// Control: the same list read in binding order would put it on
    /// `base_map`.
    #[test]
    fn the_depth_follows_the_order_the_textures_are_listed_in() {
        use blam_shade::shader_compiler::shader_include_gen3::SOFT_FADE_DEPTH;
        let binding = |name: &str, binding: u32| TextureBinding { name: name.to_owned(), kind: InterfaceTextureKind::D2, binding, sampler_slot: binding };
        let listed = [binding(SOFT_FADE_DEPTH, 1), binding("UserParameterTexture_base_map", 0)];
        let mut textures = vec![material_texture_placeholder("depth"), material_texture_placeholder("base")];
        bind_soft_fade_depth(&listed, &[], &mut textures);
        assert_eq!(textures[0].frame_target(), Some(TargetRef::Depth));
        assert_eq!(textures[1].frame_target(), None, "control: base_map keeps its texture");
    }

    fn material_texture_placeholder(name: &str) -> MaterialTexture {
        let (key, source, sampler) = (TextureKey::new(name, 0), Arc::new(SolidSource { kind: InterfaceTextureKind::D2 }) as Arc<dyn TextureSource>, SamplerState::point_clamp());
        MaterialTexture { key, source, sampler }
    }
}

// ---- from Baboon app/model_preview/gen3/materials/prepare.rs

use crate::rasterizer::rasterizer_shader_definitions::compile_passes;
// A material prepared for draw: its passes compiled, their values, textures and animations bound.

use crate::rasterizer::rasterizer_shader_definitions::ResolveCaches;
use blam_sim::render_methods::material_resolve::binding::Values;
use blam_sim::bitmaps::bitmap_images::read_gen3_bitmap;
use blam_sim::render_methods::render_method_query::gen3_extern_bitmap;
use blam_sim::render_methods::render_method_query::gen3_extern_change_color;
use blam_sim::render_methods::render_method_query::gen3_parameter_value;
use blam_sim::render_methods::render_method_query::gen3_xform;


use blam_sim::render::parameter_animation_gen3::Gen3Animation;
use blam_sim::render::parameter_animation_gen3::Gen3Clock;
use blam_tags::render_method::dialect::RenderMethodDialect;
use blam_tags::bitmap::SamplerKind;
use blam_shade::hlsl::parse::TextureKind as ParsedTextureKind;
use blam_sim::tag_files::tag_fields::elements;
use blam_tags::render_method::{
    ParameterSource, RenderMethodAnimatedParameterType, RenderMethodBitmapExternMode,
    RenderMethodParameterType, ResolvedValue,
};

/// The postprocess's `flags` bit `render_method_update_postprocess` sets for a
/// single-pass method; the field is a plain integer, with no option names.
pub const POSTPROCESS_SINGLE_PASS: i32 = 1 << 0;

/// The first of these a family has is what lights its objects.
pub const LIT_ENTRIES: [&str; 3] = ["static_sh", "static_per_vertex", "default"];

pub fn prepare_gen3_material(
    reader: &TagLoader,
    values: &Values<'_>,
    caches: &mut ResolveCaches,
) -> Result<Gen3Material, String> {
    let method = values.method;
    let compiled = compile_passes(reader, method, caches)?;
    let mut material = Gen3Material {
        dialect: compiled.dialect.into(),
        albedo: compiled.albedo,
        lit: compiled.lit,
        screen_maps: screen_maps(method),
        decal: compiled.decal,
        decal_modulates_specular: compiled.decal_modulates_specular,
        after_lighting: compiled.after_lighting,
        sort_layer: values.sort_layer,
        prt: compiled.prt,
        camo: compiled.camo,
        shadow_generate: compiled.shadow_generate,
        dynamic_light: compiled.dynamic_light,
        blend: compiled.blend,
        values: Default::default(),
        textures: Vec::new(),
        change_colors: Vec::new(),
        animations: Vec::new(),
        shield: None,
        fringe: None,
        decorator: false,
    };
    if takes_shield_impact(
        compiled.blend,
        compiled.decal,
        reader.render_rules().sim.render_method_dialect == RenderMethodDialect::Halo3,
    ) {
        material.shield = gen3_shield(reader, caches);
    }
    // A level load translates nothing here (LOAD-PERF E3): the level's own
    // passes bind their textures and values by name from what this binds,
    // which is every parameter the method's options declare rather than
    // those a translation of each entry reflects.
    let passes = if blam_shade::hlsl::program_memo::reflection_only() {
        vec![Arc::new(parameter_pass(reader, values))]
    } else {
        material_passes(&material)
    };
    let clock = animation_clock(reader, compiled.screen);
    material.animations = parameter_animations(method, clock);
    for pass in &passes {
        bind_pass_values(values, pass, &mut material);
        bind_pass_textures(reader, values, pass, &mut material);
        if reader.render_rules().gen3.environment_maps {
            default_environment_maps(reader, pass, &mut material);
        }
    }
    if reader.render_rules().sim.render_method_dialect == RenderMethodDialect::Reach {
        keep_postprocess_lod_biases(reader, values, &mut material);
    }
    Ok(material)
}

/// Reach's samplers' LOD bias for every texture of the method's
/// postprocess, its own bitmaps, its options' and its externs alike: the
/// bake gives each postprocess texture, one per name in its template's
/// `textures`, a mode (Reach tool 0x1411623C0) and the submit sets it
/// before binding the bitmap or the extern (haloreach.dll 0x1802637F4).
/// A sampler the template does not name takes no bias from the method,
/// whichever passes read it: a re-render light's `shadow_depth_map_1`
/// (the fixed sampler the light binds its map to, named by none of the
/// kit's 1192 Reach templates) or a water's own bump maps where its
/// template's compile left them out. A translation's reflection and a
/// level load's untranslated pass therefore keep the same biases.
fn keep_postprocess_lod_biases(reader: &TagLoader, values: &Values<'_>, material: &mut Gen3Material) {
    let Some(template) = method_template_path(reader, values.method).and_then(|path| reader.render_method_template(&path)) else {
        return;
    };
    for name in &template.textures {
        let uniform = format!("UserParameterTexture_{name}");
        let bound = parameter_bitmap(values, &uniform).map(|(path, _, _)| path).unwrap_or_default();
        let bias = reach_lod_bias(reader, values.method, name, &bound);
        blam_sim::render_methods::render_method_types::keep_lod_bias(&mut material.values, &uniform, bias);
    }
}

/// The template `method` binds through: its postprocess's `shader
/// template`, else (a method the tool has not baked) the one the tool
/// names for its options, `<definition>_templates\_<o0>_<o1>_…` with
/// one option per category of the definition (`canonical_template_path`'s
/// padding).
fn method_template_path(reader: &TagLoader, method: &RenderMethod) -> Option<String> {
    if let Some(path) = method.postprocess_definition.as_ref().map(|baked| &baked.template_path).filter(|path| !path.is_empty()) {
        return Some(path.clone());
    }
    let definition = reader.render_method_definition(&method.definition_path)?;
    let mut options = method.options.clone();
    options.resize(definition.categories.len().max(options.len()), 0);
    let joined: String = options.iter().map(|option| format!("_{option}")).collect();
    Some(format!("{}_templates\\{joined}", method.definition_path))
}

/// Every user parameter the resolved method declares, as a translation
/// names them (`UserParameter_<n>`, a bitmap's `UserParameter_<n>_xform`
/// and `UserParameterTexture_<n>`), in the options' order, as one pass with
/// no text (LOAD-PERF E3). A texture's shape is its bitmap's (a cube map or
/// a volume), which a sampler of the kit's sources declares alike. With
/// `environment_maps` (Reach), the rasterizer's two dynamic cube maps too,
/// which [`default_environment_maps`] binds by name.
pub fn parameter_pass(reader: &TagLoader, values: &Values<'_>) -> Gen3Pass {
    use blam_shade::hlsl::parse::{Scalar, Type};
    let mut uniforms = Vec::new();
    let mut textures = Vec::new();
    for parameter in values.resolved.map_or(&[][..], |resolved| resolved.parameters.as_slice()) {
        let name = &parameter.name;
        if parameter.parameter_type == RenderMethodParameterType::Bitmap {
            let uniform = format!("UserParameterTexture_{name}");
            let kind = bitmap_shape(reader, values, &uniform);
            textures.push((uniform, kind));
            uniforms.push((format!("UserParameter_{name}_xform"), Type::Vector(Scalar::Float, 4)));
        } else {
            uniforms.push((format!("UserParameter_{name}"), Type::Vector(Scalar::Float, 4)));
        }
    }
    // The material's own parameters the options do not declare (a water's
    // bump maps, scaled by its own animated parameters): their transform,
    // as [`gen3_xform`] reads it from the material (the textures bind
    // only through the options, as a translation's did).
    for parameter in &values.method.parameters {
        let xform = format!("UserParameter_{}_xform", parameter.parameter_name);
        let bitmap = parameter.parameter_type.is_none_or(|kind| kind.get() == RenderMethodParameterType::Bitmap);
        if bitmap && !uniforms.iter().any(|(name, _)| *name == xform) {
            uniforms.push((xform, Type::Vector(Scalar::Float, 4)));
        }
    }
    if reader.render_rules().gen3.environment_maps {
        for name in ["GlobalTexture_dynamic_environment_map_0", "GlobalTexture_dynamic_environment_map_1"] {
            textures.push((name.to_owned(), ParsedTextureKind::Cube));
        }
    }
    Gen3Pass { fullscreen: false, vertex: String::new(), pixel: String::new(), uniforms, textures }
}

/// The shape of the bitmap a user texture `uniform` binds: a cube map, a
/// volume, else flat.
pub fn bitmap_shape(reader: &TagLoader, values: &Values<'_>, uniform: &str) -> ParsedTextureKind {
    parameter_bitmap(values, uniform).map_or(ParsedTextureKind::Flat, |(path, index, _)| stored_shape(reader, &path, index))
}

/// The shape of image `index` of the bitmap at `path`, as [`bitmap_shape`]
/// tells them apart.
fn stored_shape(reader: &TagLoader, path: &str, index: i16) -> ParsedTextureKind {
    let Ok(tag) = reader.load(path, "bitmap", *b"bitm") else { return ParsedTextureKind::Flat };
    let images = elements(tag.root(), "bitmaps*");
    let Some(image) = images.get((index.max(0) as usize).min(images.len().saturating_sub(1))) else { return ParsedTextureKind::Flat };
    match image.field("type") {
        Some(kind) if kind.enum_is("cube map") => ParsedTextureKind::Cube,
        Some(kind) if kind.enum_is("3D texture") => ParsedTextureKind::Volume,
        _ => ParsedTextureKind::Flat,
    }
}

/// Whether a material's parts take the shield impact pass. Halo 3's and
/// ODST's `submit_object_mesh_parts` (Ares `render_objects.cpp` 540-562)
/// adds every lit part, opaque or transparent, decals left out, at
/// `_transparent_sort_layer_post`; elsewhere only an opaque one.
pub fn takes_shield_impact(blend: AlphaBlendMode, decal: bool, halo3: bool) -> bool {
    if halo3 {
        !decal
    } else {
        blend == AlphaBlendMode::Opaque
    }
}

/// The parameters whose bitmaps the screen supplies.
pub fn screen_maps(method: &RenderMethod) -> Vec<String> {
    method
        .parameters
        .iter()
        .filter(|parameter| {
            parameter.bitmap_extern_mode == Some(RenderMethodBitmapExternMode::Screen)
        })
        .map(|parameter| parameter.parameter_name.clone())
        .collect()
}

/// Every pass the material draws through, the lit pass last.
pub fn material_passes(material: &Gen3Material) -> Vec<Arc<Gen3Pass>> {
    material
        .albedo
        .iter()
        .chain(&material.camo)
        .chain(&material.shadow_generate)
        .chain(&material.dynamic_light)
        .chain(material.prt.iter().flatten())
        .cloned()
        .chain([Arc::clone(&material.lit)])
        .collect()
}

/// Which clock the material's animated parameters run by.
pub fn animation_clock(reader: &TagLoader, screen: bool) -> Gen3Clock {
    let rules = reader.render_rules().gen3;
    if screen {
        rules.screen_clock
    } else {
        rules.clock
    }
}

/// Each animated parameter that moves, as the uniform it writes.
pub fn parameter_animations(method: &RenderMethod, clock: Gen3Clock) -> Vec<Gen3Animation> {
    let mut animations = Vec::new();
    for parameter in &method.parameters {
        let uniform = match parameter.parameter_type.map(|kind| kind.get()) {
            Some(RenderMethodParameterType::Bitmap) => {
                format!("UserParameter_{}_xform", parameter.parameter_name)
            }
            _ => format!("UserParameter_{}", parameter.parameter_name),
        };
        for animated in &parameter.animated_parameters {
            let (Some(kind), Some(function)) =
                (animated.parameter_type, animated.function.as_ref())
            else {
                continue;
            };
            let writes = match kind.get() {
                RenderMethodAnimatedParameterType::Color => Gen3Animated::Color,
                RenderMethodAnimatedParameterType::ScaleUniform => Gen3Animated::ScaleUniform,
                RenderMethodAnimatedParameterType::Value
                | RenderMethodAnimatedParameterType::ScaleX => Gen3Animated::First,
                RenderMethodAnimatedParameterType::ScaleY => Gen3Animated::Second,
                RenderMethodAnimatedParameterType::TranslationX => Gen3Animated::Third,
                RenderMethodAnimatedParameterType::TranslationY
                | RenderMethodAnimatedParameterType::Alpha => Gen3Animated::Fourth,
                RenderMethodAnimatedParameterType::FrameIndex => Gen3Animated::Frame,
            };
            if function.as_constant().is_some() && animated.input_name.is_empty() {
                continue;
            }
            let uniform = match writes {
                Gen3Animated::Frame => format!("UserParameterTexture_{}", parameter.parameter_name),
                _ => uniform.clone(),
            };
            animations.push(Gen3Animation {
                uniform,
                writes,
                function: function.clone(),
                input: animated.input_name.clone(),
                range: animated.range_name.clone(),
                // `sub_140C4F690`: a period of about 0 is 1.
                period: if animated.time_period_in_seconds.abs() < 0.0001 {
                    1.0
                } else {
                    animated.time_period_in_seconds
                },
                clock,
            });
        }
    }
    animations
}

/// The values `pass`'s user parameters take: an extern's change color or
/// debug tint, a bitmap's transform, or the parameter's own value.
pub fn bind_pass_values(values: &Values<'_>, pass: &Gen3Pass, material: &mut Gen3Material) {
    for (uniform, _) in &pass.uniforms {
        let Some(name) = uniform.strip_prefix("UserParameter_") else {
            continue;
        };
        if let Some(ParameterSource::Extern(source)) = values
            .resolved
            .and_then(|resolved| resolved.find(name))
            .map(|found| &found.source)
        {
            let source: &'static str = source.into();
            if let Some(channel) = gen3_extern_change_color(source) {
                material.change_colors.push((uniform.clone(), channel));
            } else if source == "debug tint" {
                material
                    .values
                    .insert(uniform.clone(), Gen3Value::Floats([1.0, 1.0, 1.0, 0.0]));
            }
            continue;
        }
        let value = match name.strip_suffix("_xform") {
            Some(map) => Some(Gen3Value::Floats(gen3_xform(values, map))),
            None => gen3_parameter_value(values, name),
        };
        if let Some(value) = value {
            material.values.insert(uniform.clone(), value);
        }
    }
}

/// The bitmaps `pass`'s user textures bind, each once, with an animated one's
/// frames.
pub fn bind_pass_textures(
    reader: &TagLoader,
    values: &Values<'_>,
    pass: &Gen3Pass,
    material: &mut Gen3Material,
) {
    for (uniform, kind) in &pass.textures {
        if material
            .textures
            .iter()
            .any(|known| known.uniform == *uniform)
        {
            continue;
        }
        let animated = material.animations.iter().any(|animation| {
            animation.writes == Gen3Animated::Frame && animation.uniform == *uniform
        });
        if let Some(texture) = parameter_texture(reader, values, uniform, *kind, animated) {
            material.textures.push(texture);
        }
    }
}

/// The bitmap a user texture `uniform` (`UserParameterTexture_<name>`, the
/// DX11 compile's name for `PARAM_SAMPLER_*(<name>)`) binds: the resolved
/// method's parameter (its own value, else its option's or
/// `global_shader_options`' default bitmap), or an extern's bitmap. `None`
/// for any other name, or a parameter that binds no bitmap.
pub fn parameter_texture(
    reader: &TagLoader,
    values: &Values<'_>,
    uniform: &str,
    kind: ParsedTextureKind,
    animated: bool,
) -> Option<Gen3Texture> {
    let (path, index, sampler) = parameter_bitmap(values, uniform)?;
    let index = constant_frame_index(reader, values.method, uniform, &path).unwrap_or(index);
    // The stored filter mode as this game's renderer samples it.
    let sampler = sampler.map(|sampler| sampler.sampled_by(reader.source().game()));
    let (kind, (image, texels, mips)) = read_bound_bitmap(reader, &path, index, kind)?;
    let frames = if animated {
        let tag = reader.load(&path, "bitmap", *b"bitm").ok();
        let count = tag
            .as_ref()
            .map_or(0, |tag| elements(tag.root(), "bitmaps*").len());
        (0..count)
            .filter_map(|at| read_gen3_bitmap(reader, &path, at as i16, kind))
            .map(|(image, _, _)| image)
            .collect()
    } else {
        Vec::new()
    };
    Some(Gen3Texture {
        uniform: uniform.to_owned(),
        image,
        texels,
        mips,
        sampler,
        frames,
        lod_bias: blam_sim::bitmaps::bitmap_images::LodBias::NONE,
    })
}

/// The shape a sampler of `kind` reads its bitmap in: a cube or volume as
/// one, everything else as a 2D image.
fn sampler_kind(kind: ParsedTextureKind) -> SamplerKind {
    match kind {
        ParsedTextureKind::Cube => SamplerKind::Cube,
        ParsedTextureKind::Volume => SamplerKind::Volume,
        _ => SamplerKind::Texture2D,
    }
}

/// Image `index` of the bitmap at `path` for a sampler that declares `kind`,
/// and the kind it was read as. A bitmap that does not read as `kind` (a flat
/// map named for a cube sampler) is read in its own shape, for
/// [`gen3_texture_for_binding`] to bind as the games do. So is a volume for a
/// 2D sampler, though its first slice would read: the games bind the volume
/// itself. `None` only for a bitmap that does not read at all.
pub(crate) fn read_bound_bitmap(reader: &TagLoader, path: &str, index: i16, kind: ParsedTextureKind) -> Option<(SamplerKind, blam_sim::bitmaps::bitmap_images::Gen3Bitmap)> {
    let read = |kind| {
        let kind = sampler_kind(kind);
        Some((kind, read_gen3_bitmap(reader, path, index, kind)?))
    };
    let stored = stored_shape(reader, path, index);
    if stored == ParsedTextureKind::Volume {
        return read(stored);
    }
    read(kind).or_else(|| read(stored))
}

/// The image a constant `FrameIndex` function picks of `uniform`'s bitmap at
/// `path`. The per-node submit (Halo 3's
/// `render_method_submit_volatile_per_node`; Reach Sapien 0x140B5B160)
/// evaluates every such function against the bitmap's image count, a constant
/// one too. Loose shaders can author this choice without a baked texture
/// table. Halo 4's materials pick theirs when they are resolved.
pub(crate) fn constant_frame_index(reader: &TagLoader, method: &RenderMethod, uniform: &str, path: &str) -> Option<i16> {
    use blam_tags::game::GameId;

    if !matches!(reader.source().game(), Some(GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach)) {
        return None;
    }
    let name = uniform.strip_prefix("UserParameterTexture_")?;
    let parameter = method.parameters.iter().find(|parameter| parameter.parameter_name == name)?;
    let frame = parameter.animated_parameters.iter().find(|animated| {
        animated.parameter_type.is_some_and(|kind| kind.get() == RenderMethodAnimatedParameterType::FrameIndex)
            && animated.function.is_some()
    })?;
    let value = frame.function.as_ref()?.as_constant()?;
    let tag = reader.load(path, "bitmap", *b"bitm").ok()?;
    let count = elements(tag.root(), "bitmaps*").len();
    if count == 0 {
        return None;
    }
    let selected = ((value % count as f32).floor() as usize).min(count - 1);
    Some(i16::try_from(selected).unwrap_or(i16::MAX))
}

/// Reach's LOD bias mode for parameter `name`'s texture bound to `bitmap`:
/// the material bake (Reach tool 0x1411623C0) packs the parameter's
/// `bitmap sharpen mode` when it names a bitmap of its own and sets flag
/// 0x20, else 10 (bias −0.5); the submit (haloreach.dll 0x1802637F4) moves
/// a self-illum bitmap's (usage 5) by the window height
/// ([`LodBias::at`](blam_sim::bitmaps::bitmap_images::LodBias::at)).
pub fn reach_lod_bias(reader: &TagLoader, method: &RenderMethod, name: &str, bitmap: &str) -> blam_sim::bitmaps::bitmap_images::LodBias {
    let own = method.parameters.iter().find(|parameter| parameter.parameter_name == name && !parameter.bitmap_path.is_empty());
    reach_lod_bias_with(reader, own.map(|parameter| (parameter.bitmap_flags, parameter.bitmap_sharpen_mode)), bitmap)
}

pub use blam_sim::bitmaps::bitmap_images::reach_lod_bias_with;

/// The bitmap (path, image, the sampler its parameter bakes) a user texture
/// `uniform` names, as [`parameter_texture`] reads it.
pub fn parameter_bitmap(values: &Values<'_>, uniform: &str) -> Option<(String, i16, Option<Sampler>)> {
    let name = uniform.strip_prefix("UserParameterTexture_")?;
    let found = values.resolved.and_then(|resolved| resolved.find(name));
    match found.map(|found| &found.source) {
        // With no render target live behind an extern mode, as here,
        // the bitmap binds: `render_method_submit_volatile_per_shader`.
        Some(ParameterSource::Inline(ResolvedValue::Bitmap(binding))) => Some((
            binding.bitmap_path.clone(),
            binding.bitmap_index,
            Some(Sampler {
                address: [binding.address_mode_x, binding.address_mode_y],
                filter: binding.filter_mode,
                mips: [None; 2],
            }),
        )),
        Some(ParameterSource::Extern(extern_source)) => {
            Some((gen3_extern_bitmap(extern_source.into())?.to_owned(), 0, None))
        }
        _ => None,
    }
}

/// `method`'s resolved parameter values, as [`prepare_gen3_material`]'s
/// resolve gives them (its definition's options and
/// `global_shader_options` defaults over the method's own).
pub fn resolved_method(reader: &TagLoader, method: &RenderMethod) -> Option<blam_tags::render_method::ResolvedRenderMethod> {
    let definition = reader.render_method_definition(&method.definition_path)?;
    Some(blam_tags::render_method::ResolvedRenderMethod::resolve(method, &definition, |path| {
        reader.render_method_option(path).map(|option| (*option).clone())
    }))
}

/// The bitmap each user texture in `uniforms` names for `method`
/// (`(uniform, path, image, sampler)`), unread: for a binding the GL
/// preview's images cannot hold (a 2D array), which the caller binds by
/// path.
pub fn parameter_bitmaps(
    reader: &TagLoader,
    method: &RenderMethod,
    uniforms: &[String],
) -> Vec<(String, String, i16, Option<Sampler>)> {
    let Some(resolved) = resolved_method(reader, method) else { return Vec::new() };
    let values = Values {
        resolved: Some(&resolved),
        method,
        sort_layer: blam_sim::render::render_quads::GlobalSortLayer::Normal,
    };
    uniforms
        .iter()
        .filter_map(|uniform| {
            parameter_bitmap(&values, uniform).map(|(path, index, sampler)| (uniform.clone(), path, index, sampler.map(|sampler| sampler.sampled_by(reader.source().game()))))
        })
        .collect()
}

/// What `method` gives a user texture `uniform` to bind, as
/// `render_method_submit` reads its postprocess textures (Ares
/// `render_method_submit.cpp`, the pass's bitmap loop): a bitmap by
/// reference, an extern the engine fills at draw time, or nothing (no value
/// and no default: a `NONE` reference with no extern, which binds nothing).
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParameterBinding {
    Bitmap { path: String, index: i16 },
    Extern(String),
    Nothing,
}

/// [`ParameterBinding`] of `uniform` (`UserParameterTexture_<name>`) for
/// `method`; `None` when the name is not a user texture or the method's
/// definition does not read.
#[cfg(test)]
pub fn parameter_binding(
    reader: &TagLoader,
    method: &RenderMethod,
    uniform: &str,
) -> Option<ParameterBinding> {
    let name = uniform.strip_prefix("UserParameterTexture_")?;
    let resolved = resolved_method(reader, method)?;
    Some(match resolved.find(name).map(|found| &found.source) {
        Some(ParameterSource::Inline(ResolvedValue::Bitmap(binding))) if !binding.bitmap_path.is_empty() => {
            ParameterBinding::Bitmap { path: binding.bitmap_path.clone(), index: binding.bitmap_index }
        }
        Some(ParameterSource::Extern(extern_source)) => {
            let source: &'static str = extern_source.into();
            match gen3_extern_bitmap(source) {
                // An extern the engine fills from a fixed bitmap.
                Some(path) => ParameterBinding::Bitmap { path: path.to_owned(), index: 0 },
                None => ParameterBinding::Extern(source.to_owned()),
            }
        }
        _ => ParameterBinding::Nothing,
    })
}

/// The user textures in `uniforms` that a pass translated apart from the
/// material's own passes reads (a level part's `static_per_vertex` reads
/// `g_direction_lut`, which no object entry does), bound as
/// [`prepare_gen3_material`] binds its passes': from `method` resolved
/// over its definition, `global_shader_options` included. Names that are
/// not user textures, or that bind no bitmap, are left out.
pub fn parameter_textures(
    reader: &TagLoader,
    method: &RenderMethod,
    uniforms: &[(String, ParsedTextureKind)],
    animations: &[Gen3Animation],
) -> Vec<Gen3Texture> {
    let Some(resolved) = resolved_method(reader, method) else {
        return Vec::new();
    };
    let values = Values {
        resolved: Some(&resolved),
        method,
        sort_layer: blam_sim::render::render_quads::GlobalSortLayer::Normal,
    };
    uniforms
        .iter()
        .filter_map(|(uniform, kind)| {
            let animated = animations.iter().any(|animation| {
                animation.writes == Gen3Animated::Frame && animation.uniform == *uniform
            });
            parameter_texture(reader, &values, uniform, *kind, animated)
        })
        .collect()
}

#[cfg(test)]
mod tests_prepare {
    use super::*;

    /// A constant frame-index function picks its bitmap's image in each game
    /// that submits render methods: the assault rifle's cinematic digit and
    /// Reach's armed detonation charge. The control: image 0, which the
    /// parameter's own index names.
    #[test]
    fn a_constant_frame_index_picks_the_bitmaps_image() {
        use blam_tags::game::GameId;

        const DIGIT: (&str, &str) = (r"objects\weapons\rifle\assault_rifle\shaders\ones_cinematic", r"objects\weapons\rifle\battle_rifle\bitmaps\numbers_plate");
        const CHARGE: (&str, &str) = (
            r"objects\props\human\unsc\detonation_charges\shaders\detonation_charge_lcd_activated",
            r"objects\props\human\unsc\detonation_charges\bitmaps\detonation_charge_lcd",
        );
        for (game, (path, bitmap), map, selected) in [
            (GameId::Halo3, DIGIT, "self_illum_map", 1),
            (GameId::Halo3Odst, DIGIT, "self_illum_map", 2),
            // Its options draw no `base_map`, though it still names one.
            (GameId::HaloReach, CHARGE, "self_illum_map", 1),
        ] {
            let Some(source) = blam_sim::tag_files::test_kits::kit_source(game) else { continue };
            let reader = crate::host::loader(&crate::host::test_host(), &source);
            let tag = reader.load(path, "shader", *b"rmsh").unwrap();
            let method = RenderMethod::from_tag(&tag).unwrap();
            let resolved = resolved_method(&reader, &method).unwrap();
            let values = Values { resolved: Some(&resolved), method: &method, sort_layer: blam_sim::render::render_quads::GlobalSortLayer::Normal };
            let uniform = format!("UserParameterTexture_{map}");
            let texture = parameter_texture(&reader, &values, &uniform, ParsedTextureKind::Flat, false).unwrap();
            let image = |index| read_gen3_bitmap(&reader, bitmap, index, SamplerKind::Texture2D).unwrap().0;
            assert!(Arc::ptr_eq(&texture.image, &image(selected)), "{game:?} {map}: image {selected}");
            assert!(!Arc::ptr_eq(&texture.image, &image(0)), "{game:?} {map}: control, image 0");
            assert!(texture.frames.is_empty(), "{game:?} {map}: a constant image choice needs no animation frames");
        }
    }

    /// WP16-a-S3-03: Halo 3 gives the shield impact to a transparent part
    /// as well as an opaque one, never to a decal; the other games keep it
    /// to opaque parts.
    #[test]
    fn halo_3_shields_every_lit_part_but_a_decal() {
        assert!(takes_shield_impact(AlphaBlendMode::AlphaBlend, false, true));
        assert!(takes_shield_impact(AlphaBlendMode::Additive, false, true));
        assert!(takes_shield_impact(AlphaBlendMode::Opaque, false, true));
        assert!(!takes_shield_impact(AlphaBlendMode::Opaque, true, true));
        assert!(!takes_shield_impact(AlphaBlendMode::AlphaBlend, false, false));
        assert!(takes_shield_impact(AlphaBlendMode::Opaque, false, false));
    }
}

#[cfg(test)]
mod reach_lod_bias_tests {
    use super::*;

    /// With the Reach kit: the headset's `base_map` sets flag 0x20 with a
    /// sharpen mode of 12, so its texture samples at −1. The controls: a
    /// parameter of the shader without the flag, and one the shader does not
    /// name (the option's default bitmap), take the bake's mode 10 (−0.5).
    #[test]
    fn reach_textures_take_mode_10_unless_the_shader_sharpens_them() {
        let Some(source) = blam_sim::tag_files::test_kits::kit_source(blam_tags::game::GameId::HaloReach) else { return };
        let reader = crate::host::loader(&crate::host::test_host(), &source);
        let path = "objects\\cinematics\\headset\\shaders\\headset";
        let tag = reader.load(path, "shader", *b"rmsh").expect("the headset shader reads");
        let method = RenderMethod::from_tag(&tag).expect("a render method");
        let sharpened = method.parameters.iter().find(|p| p.parameter_name == "base_map").expect("base_map");
        assert!(sharpened.bitmap_flags & 0x20 != 0, "base_map sets the sharpen flag");
        let base = reach_lod_bias(&reader, &method, "base_map", &sharpened.bitmap_path);
        assert_eq!((base.mode, base.at(1080)), (12, -1.0), "the shader's own sharpen mode");
        let plain = method.parameters.iter().find(|p| p.bitmap_flags & 0x20 == 0 && !p.bitmap_path.is_empty());
        if let Some(plain) = plain {
            let bias = reach_lod_bias(&reader, &method, &plain.parameter_name, &plain.bitmap_path);
            assert_eq!(bias.mode, 10, "control: {} without the flag", plain.parameter_name);
        }
        let unnamed = reach_lod_bias(&reader, &method, "no_such_parameter", "shaders\\default_bitmaps\\bitmaps\\default_diff");
        assert_eq!((unnamed.mode, unnamed.at(720)), (10, -0.5), "control: the option's default bitmap");
    }
}

// ---- from Baboon app/model_preview/gen3/materials/resolve.rs

// A gen3 material's default environment maps, bound to its pass. Resolving
// the render method is the engine's (`render_method_types`).


// A render method's resolve (Reach's version update and reference shader,
// an embedded method, a resolved map) is the engine's.
pub use blam_sim::render_methods::render_method_types::{
    read_resolved_map, reference_shader, resolve_embedded_method, shader_version_update,
};

/// Reach's cube maps are the rasterizer's own, not a shader's externs. With no
/// level, `render_method_submit_dynamic_cubemap` (MCC `sub_140817F70`) binds
/// `rasterizer_globals`' default bitmap 2 to both, clamped, trilinear.
pub fn default_environment_maps(
    reader: &TagLoader,
    pass: &Gen3Pass,
    material: &mut Gen3Material,
) {
    const DEFAULT_CUBE: &str = "shaders\\default_bitmaps\\bitmaps\\default_dynamic_cube_map";
    for (uniform, _) in &pass.textures {
        let wanted = matches!(
            uniform.as_str(),
            "GlobalTexture_dynamic_environment_map_0" | "GlobalTexture_dynamic_environment_map_1"
        );
        if !wanted
            || material
                .textures
                .iter()
                .any(|known| known.uniform == *uniform)
        {
            continue;
        }
        let Some((image, texels, mips)) =
            read_gen3_bitmap(reader, DEFAULT_CUBE, 0, SamplerKind::Cube)
        else {
            continue;
        };
        let sampler = Sampler {
            address: [BitmapAddressMode::Clamp; 2],
            filter: BitmapFilterMode::Trilinear,
            mips: [None; 2],
        };
        material.textures.push(Gen3Texture::sampled(uniform.clone(), image, texels, mips, Some(sampler)));
    }
}

// ---- from Baboon app/model_preview/gen3/materials/shield.rs

// The global shield settings a gen3 material falls back on (the settings'
// read is the engine's: `render_shield_reach::read_shield_settings`).

use blam_sim::render_methods::render_method_types::Gen3Shield;

/// The global settings a model that names none of its own uses (the wgpu
/// draw translates `shield_impact.hlsl` itself).
pub fn gen3_shield(
    reader: &TagLoader,
    caches: &mut ResolveCaches,
) -> Option<Arc<Gen3Shield>> {
    caches
        .gen3_shield
        .get_or_try(|| {
            blam_sim::render::render_shield_reach::read_shield_settings(reader, "globals\\global_shield_impact_settings")
                .map(|settings| Arc::new(Gen3Shield { settings }))
        })
        .cloned()
}

// ---- from Baboon app/model_preview/gen3/shaders/material.rs

// A material's passes and what they bind: textures, values and the shield.

use blam_tags::render_method::dialect::Gen3Dialect;
use blam_sim::render_methods::render_method_types::{Gen3MaterialDialect, Gen3MaterialExtension, Gen3Values};

/// A shader's passes and everything they read.
#[derive(Debug)]
pub struct Gen3Material {
    /// Whose frame lights it, with Halo 4's per-draw functions and hologram
    /// rig: read through [`Gen3Material::dialect`] and [`Gen3Material::h4`].
    pub dialect: Gen3MaterialDialect,
    pub albedo: Option<Arc<Gen3Pass>>,
    pub lit: Arc<Gen3Pass>,
    /// Halo 4's `opaque_alpha_blend` draws twice: `lit` with the opaque
    /// objects, then this, blended among the transparents.
    pub fringe: Option<Arc<Gen3Pass>>,
    /// ODST's maps bound to the picture itself, by extern mode.
    pub screen_maps: Vec<String>,
    /// A decal family: `lit` is its `default`, drawn into the albedo target
    /// unless its `render_pass` puts it after the lights.
    pub decal: bool,
    /// A Reach decal whose `specular` is `modulate`: only those write the
    /// albedo target's alpha, which holds the specular mask.
    pub decal_modulates_specular: bool,
    pub after_lighting: bool,
    /// `sort layer`, for what blends.
    pub sort_layer: blam_sim::render::render_quads::GlobalSortLayer,
    /// `static_prt_ambient`, `_linear` and `_quadratic`.
    pub prt: [Option<Arc<Gen3Pass>>; 3],
    pub camo: Option<Arc<Gen3Pass>>,
    /// Reach's `shadow_generate`, for its own shadow map.
    pub shadow_generate: Option<Arc<Gen3Pass>>,
    pub dynamic_light: Option<Arc<Gen3Pass>>,
    pub blend: AlphaBlendMode,
    pub values: Gen3Values,
    pub textures: Vec<Gen3Texture>,
    /// Uniforms holding the object's change colors, and which channel.
    pub change_colors: Vec<(String, usize)>,
    pub animations: Vec<Gen3Animation>,
    pub shield: Option<Arc<Gen3Shield>>,
    /// A decorator set's: `lit` is drawn instanced, a type's mesh once per
    /// placement of the set (`model_preview::decorators`).
    pub decorator: bool,
}

impl Gen3Material {
    /// Whose frame lights it.
    pub fn dialect(&self) -> Gen3Dialect {
        match self.dialect {
            Gen3MaterialDialect::Halo3 => Gen3Dialect::Halo3,
            Gen3MaterialDialect::Reach => Gen3Dialect::Reach,
            Gen3MaterialDialect::Halo4(_) => Gen3Dialect::Halo4,
        }
    }

    /// Whether the game draws this material's own passes with no face culled,
    /// for a material of shader group `group`: Reach's foliage (see
    /// `reach_draws_two_sided`), and a decorator set's when the set renders
    /// two-sided (`decorators_two_sided`). The renderer's cull and Inspect's
    /// pick both follow this, so a face drawn from behind is picked from
    /// behind.
    pub fn draws_both_sides(&self, group: Option<u32>, decorators_two_sided: bool) -> bool {
        let foliage = group == Some(u32::from_be_bytes(*b"rmfl"));
        (self.dialect() == Gen3Dialect::Reach && foliage) || (self.decorator && decorators_two_sided)
    }

    /// Whether a pass it draws among the transparents reads the scene behind
    /// it: `scene_ldr_texture` (Cortana, water) or one of ODST's screen maps.
    #[cfg(test)]
    pub fn samples_scene_behind(&self) -> bool {
        std::iter::once(&self.lit)
            .chain(self.fringe.as_ref())
            .any(|pass| {
                pass.textures.iter().any(|(name, _)| {
                    name == SCENE_LDR_TEXTURE
                        || self.screen_maps.iter().any(|map| name.ends_with(map.as_str()))
                })
            })
    }

    /// The game's own extension, if its materials carry one.
    pub fn extension(&self) -> Option<&dyn Gen3MaterialExtension> {
        match &self.dialect {
            Gen3MaterialDialect::Halo4(extension) => Some(&**extension),
            Gen3MaterialDialect::Halo3 | Gen3MaterialDialect::Reach => None,
        }
    }

    /// The extension to fill in, while the material is still its reader's
    /// alone.
    pub fn extension_mut(&mut self) -> Option<&mut dyn Gen3MaterialExtension> {
        match &mut self.dialect {
            Gen3MaterialDialect::Halo4(extension) => Arc::get_mut(extension),
            Gen3MaterialDialect::Halo3 | Gen3MaterialDialect::Reach => None,
        }
    }
}

#[cfg(test)]
mod scene_tests {
    use super::{
        Gen3Material, InterfaceTextureKind, OwnedTexture, RenderMethod, TextureKind as UploadKind, Values, bind_pass_textures,
        material_texture, parameter_pass, resolved_method,
    };
    use blam_tags::render_method::AlphaBlendMode;
    use blam_shade::shader_compiler::shader_compiler_gen3::Gen3Pass;
    use blam_shade::hlsl::parse::TextureKind;
    use blam_sim::render_methods::render_method_types::{Gen3MaterialDialect, SCENE_LDR_TEXTURE};
    use blam_tags::TagFile;
    use blam_tags::game::GameId;
    use blam_tags::tag_files::tag_fields::TagFieldData;
    use blam_tags::tag_files::tag_files_sync::TagFileStamp;
    use blam_tags::tag_files::{TagFileName, TagFilesBackend, TagFilesError};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    fn material(textures: &[&str], screen_maps: &[&str]) -> Gen3Material {
        let pass = Arc::new(Gen3Pass {
            fullscreen: false,
            vertex: String::new(),
            pixel: String::new(),
            uniforms: Vec::new(),
            textures: textures
                .iter()
                .map(|name| ((*name).to_owned(), TextureKind::Flat))
                .collect(),
        });
        Gen3Material {
            dialect: Gen3MaterialDialect::Reach,
            albedo: None,
            lit: pass,
            screen_maps: screen_maps.iter().map(|map| (*map).to_owned()).collect(),
            decal: false,
            decal_modulates_specular: false,
            after_lighting: false,
            sort_layer: blam_sim::render::render_quads::GlobalSortLayer::Invalid,
            prt: [None, None, None],
            camo: None,
            shadow_generate: None,
            dynamic_light: None,
            blend: AlphaBlendMode::AlphaBlend,
            values: Default::default(),
            textures: Vec::new(),
            change_colors: Vec::new(),
            animations: Vec::new(),
            shield: None,
            fringe: None,
            decorator: false,
        }
    }

    /// Every image an index can pick is listed, once for each kind of
    /// binding that reads it. A still texture lists none.
    #[test]
    fn a_frame_index_lists_every_image_it_can_pick() {
        use super::{MaterialTexture, visit_frame_images};
        use blam_shade::interface::{TextureBinding, WgpuInterface};
        use blam_sim::bitmaps::bitmap_images::{Image, ImageTexels};
        use blam_sim::render_methods::render_method_types::Gen3Texture;

        let image = || Arc::new(Image::volume_of(1, 1, 1, vec![0; 4]));
        let texture = |name: &str| Gen3Texture::sampled(name, image(), ImageTexels::Linear, None, None);
        let mut framed = texture("framed");
        framed.frames = vec![image(), image(), image()];
        let gen3 = Gen3Material { textures: vec![texture("still"), framed], ..material(&[], &[]) };
        let interface = |kind| WgpuInterface {
            textures: ["still", "framed", "unbound"].into_iter().zip(0..)
                .map(|(name, binding)| TextureBinding { name: name.to_owned(), kind, binding, sampler_slot: binding })
                .collect(),
            ..Default::default()
        };
        let passes = [InterfaceTextureKind::D2, InterfaceTextureKind::D2, InterfaceTextureKind::Cube].map(interface);
        let bound = |binding: &TextureBinding, image: usize| {
            let (key, source, sampler) = material_texture(&gen3, &binding.name, binding.kind, Some(image));
            MaterialTexture { key, sampler, source }
        };
        let mut listed = Vec::new();
        visit_frame_images(&gen3, passes.iter(), bound, &mut |texture, kind| listed.push((kind, texture.key.image)));
        let expected: Vec<_> = [InterfaceTextureKind::D2, InterfaceTextureKind::Cube].into_iter()
            .flat_map(|kind| (0..3).map(move |image| (kind, image)))
            .collect();
        assert_eq!(listed, expected);
    }

    #[test]
    fn a_material_reading_the_scene_ldr_texture_or_a_screen_map_wants_the_scene_copied() {
        assert!(material(&[SCENE_LDR_TEXTURE], &[]).samples_scene_behind());
        assert!(material(&["p_lighting_screen_map"], &["screen_map"]).samples_scene_behind());
        assert!(
            !material(&["base_map", "albedo_texture"], &[]).samples_scene_behind(),
            "a material reading only its own maps needs no copy"
        );
    }

    #[test]
    fn halo3_prepared_object_textures_match_legacy_binding_order_and_overrides() {
        use super::{
            ALBEDO, ALBEDO_TARGET, DrawContext, EntryPass, Halo3FixedTextures, Halo3Material,
            Halo3ObjectValues, LIT, MaterialPasses, PassRef, PassState, ShaderId, TargetRef,
            VertexLayoutId, WgpuInterface,
        };
        use blam_shade::interface::TextureBinding;
        use crate::render::{render::FRAME_PART_OFF, render_mesh::MeshId, render_scene::Scene};

        let mut gen3 = material(&[], &[]);
        gen3.dialect = Gen3MaterialDialect::Halo3;
        let pass = |entry, first: &str| {
            let binding = |name: &str, binding| TextureBinding {
                name: name.to_owned(), kind: InterfaceTextureKind::D2, binding, sampler_slot: 0,
            };
            let interface = Arc::new(WgpuInterface {
                textures: vec![binding("albedo_texture", 3), binding(first, 1)],
                ..Default::default()
            });
            let fixed_textures = Halo3FixedTextures::new(&gen3, &interface);
            let pass = PassRef {
                vertex: ShaderId(0), fragment: None, layout: VertexLayoutId(0), state: PassState::opaque(),
                interface: Some(interface.clone()),
            };
            EntryPass { entry, pass, interface, fixed_textures }
        };
        let passes = vec![pass(ALBEDO, "missing_bitmap"), pass(LIT, SCENE_LDR_TEXTURE)];
        let object = Halo3Material {
            gen3: Arc::new(gen3), passes, stages: Vec::new(), object: Default::default(),
            lights: Default::default(), objects: Default::default(), entries: Vec::new(),
            self_shadow: None, self_shadow_own: None, skipped: Vec::new(), node_maps: Default::default(),
            fog: Default::default(), level: Default::default(), level_uniform_names: Vec::new(),
        };
        let view = Default::default();
        let scene = Scene::default();
        let check = |entry| {
            let draw = DrawContext {
                stage: "test", view: &view, scene: &scene, instance: 0, instances: &[0],
                mesh: MeshId(0), part: 0, pass: &object.entry_pass(entry).unwrap().pass,
            };
            let before = FRAME_PART_OFF.replace(Some("campaign_h3"));
            let legacy = object.draw_textures(entry, &draw);
            assert!(!object.shares_stage_bindings(entry));
            FRAME_PART_OFF.set(before);
            let prepared = object.draw_textures(entry, &draw);
            assert_eq!(legacy.len(), prepared.len());
            for (a, b) in legacy.iter().zip(&prepared) {
                assert_eq!((&a.key, a.sampler, a.frame_target()), (&b.key, b.sampler, b.frame_target()));
            }
            assert_eq!(prepared[1].frame_target(), Some(ALBEDO_TARGET));
            prepared[0].frame_target()
        };
        assert_eq!(check(LIT), None);
        object.set_object(Halo3ObjectValues { behind: Some(TargetRef::Frame(7)), ..Default::default() });
        assert_eq!(check(LIT), Some(TargetRef::Frame(7)));
        assert_eq!(check(ALBEDO), None);
        assert!(!object.shares_stage_bindings(LIT));
    }

    /// A game's tags where every name is one bitmap.
    struct BitmapBackend(GameId, Arc<TagFile>);

    impl TagFilesBackend for BitmapBackend {
        fn game(&self) -> Option<GameId> { Some(self.0) }
        fn root_directory_path(&self) -> &Path { Path::new("") }
        fn load_from_backend(&self, _: &TagFileName) -> Result<Arc<TagFile>, TagFilesError> { Ok(self.1.clone()) }
        fn tag_file_exists(&self, _: &TagFileName) -> bool { true }
        fn tag_file_read_only(&self, _: &TagFileName) -> bool { true }
        fn tag_file_stamp(&self, _: &TagFileName) -> Option<TagFileStamp> { None }
        fn tag_file_path(&self, _: &TagFileName) -> Option<PathBuf> { None }
        fn tag_file_name_from_path(&self, _: &Path) -> Option<TagFileName> { None }
    }

    /// Bitmap format options, at the same place in every later game's list.
    const A8: i16 = 0;
    const A8R8G8B8: i16 = 11;

    impl BitmapBackend {
        /// One 1×1 image of `format`: a 3D texture of `slices`, or a 2D
        /// texture with none.
        fn new(game: GameId, format: i16, slices: Option<i8>, pixels: Vec<u8>) -> Self {
            let mut tag = TagFile::new(blam_tags::test_kits::definition(&format!("{}/bitmap.json", game.as_str()))).unwrap();
            {
                let mut root = tag.root_mut();
                root.field_mut("processed pixel data").unwrap().set(TagFieldData::Data(pixels)).unwrap();
                let mut field = root.field_mut("bitmaps").unwrap();
                let mut block = field.as_block_mut().unwrap();
                let index = block.add_element();
                let mut bitmap = block.element_mut(index).unwrap();
                let shape = i8::from(slices.is_some());
                // Reach made the enum a byte.
                let shape = if matches!(game, GameId::Halo3 | GameId::Halo3Odst) {
                    TagFieldData::ShortEnum { value: shape.into(), name: None }
                } else {
                    TagFieldData::CharEnum { value: shape, name: None }
                };
                for (name, value) in [
                    ("type", shape),
                    ("width", TagFieldData::ShortInteger(1)),
                    ("height", TagFieldData::ShortInteger(1)),
                    ("depth", TagFieldData::CharInteger(slices.unwrap_or(1))),
                    ("format", TagFieldData::ShortEnum { value: format, name: None }),
                    ("pixels offset", TagFieldData::LongInteger(0)),
                    ("mipmap count", TagFieldData::CharInteger(0)),
                ] {
                    bitmap.field_mut(name).unwrap().set(value).unwrap();
                }
            }
            Self(game, Arc::new(tag))
        }
    }

    /// A volume named for a 2D sampler is bound whole in every game: its
    /// stored texels, or its decode where the format is recolored (a8). No
    /// 2D view fits it, so the sampler reads zero (`TextureCache`), not the
    /// first slice. The control: a flat bitmap of the format goes up flat.
    #[test]
    fn a_volume_named_for_a_flat_sampler_stays_a_volume() {
        use super::{SamplerKind, gen3_texture_for_binding, read_bound_bitmap};
        use blam_sim::game::game_rules::SimRules;
        use blam_sim::render_methods::render_method_types::Gen3Texture;
        use blam_sim::tag_files::tag_loader::TagLoader;

        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            for (format, size) in [(A8, 1), (A8R8G8B8, 4)] {
                for (slices, read_as, uploaded_as) in [(Some(2), SamplerKind::Volume, UploadKind::D3(2)), (None, SamplerKind::Texture2D, UploadKind::D2)] {
                    let backend = BitmapBackend::new(game, format, slices, vec![9; if slices.is_some() { 2 * size } else { size }]);
                    let reader = TagLoader::new(Arc::new(backend), "", SimRules::of_game(Some(game)), true);
                    let (kind, (image, texels, mips)) = read_bound_bitmap(&reader, "map", 0, TextureKind::Flat).expect("the bitmap reads");
                    let texture = Gen3Texture::sampled("map", image, texels, mips, None);
                    let (_, source, _) = gen3_texture_for_binding(&texture, None, Some(InterfaceTextureKind::D2));
                    let uploaded = match source.load().expect("the bitmap loads") {
                        OwnedTexture::Raw { kind, .. } | OwnedTexture::Bitmap { kind, .. } => kind,
                    };
                    assert_eq!((kind, uploaded), (read_as, uploaded_as), "{game:?}, format {format}");
                }
            }
        }
    }

    #[test]
    fn halo3_fixed_textures_follow_stored_block_replacements() {
        use super::Halo3FixedTextures;
        use blam_shade::interface::{TextureBinding, WgpuInterface};
        use blam_sim::bitmaps::bitmap_images::Image;
        use blam_sim::bitmaps::bitmap_stored::{BLOCKS_OFF, BlocksView, StoredBlocks, forget_stored_blocks, register_stored_blocks};
        use blam_sim::bitmaps::bitmap_texels::TextureImage;
        use blam_sim::render_methods::render_method_types::Gen3Texture;
        use blam_sim::tag_files::tag_loader::TagReread;
        use blam_tags::bitmap::{BitmapFormat, SubresourceOrder};

        let image = Arc::new(Image::Flat(TextureImage {
            rgba: Arc::new(vec![3; 4].into()),
            width: 1,
            height: 1,
            repeat_x: true,
            repeat_y: true,
            scale: [1.0, 1.0],
        }));
        let register = |pixel| {
            let backend = BitmapBackend::new(GameId::Halo3, A8R8G8B8, None, vec![pixel; 4]);
            register_stored_blocks(&image, Arc::new(StoredBlocks {
                reread: TagReread::new(Arc::new(backend), None),
                path: "test_bitmap".to_owned(),
                index: 0,
                format: BitmapFormat::A8r8g8b8,
                cube: false,
                depth: None,
                array: None,
                width: 1,
                height: 1,
                mips: 1,
                order: SubresourceOrder::ChainMajor,
                view: BlocksView::Native { srgb: false },
            }));
        };
        let mut gen3 = material(&[], &[]);
        gen3.dialect = Gen3MaterialDialect::Halo3;
        gen3.textures.push(Gen3Texture::plain("base_map", image.clone()));
        let interface = WgpuInterface {
            textures: vec![TextureBinding {
                name: "base_map".to_owned(), kind: InterfaceTextureKind::D2, binding: 0, sampler_slot: 0,
            }],
            ..Default::default()
        };
        let fixed = Halo3FixedTextures::new(&gen3, &interface).unwrap();
        let check = |pixel| {
            let textures = fixed.resolve(&gen3, &interface);
            let (key, _, sampler) = material_texture(&gen3, "base_map", InterfaceTextureKind::D2, None);
            assert_eq!(textures[0].key, key);
            assert_eq!(textures[0].sampler, sampler);
            let bytes = match textures[0].source.load().unwrap() {
                OwnedTexture::Raw { bytes, .. } | OwnedTexture::Bitmap { bytes, .. } => bytes,
            };
            assert_eq!(bytes, vec![pixel; 4]);
            key
        };
        let decode = check(3);
        register(7);
        let first = check(7);
        assert_ne!(first, decode);
        register(13);
        let second = check(13);
        assert_ne!(second, first);
        let previous = BLOCKS_OFF.replace(true);
        let disabled = check(3);
        BLOCKS_OFF.set(previous);
        assert_eq!(disabled, decode);
        assert_eq!(check(13), second);
        forget_stored_blocks(&image);
        assert_eq!(check(3), decode);
    }

    /// Every game binds a bitmap's own view, whatever shape the shader
    /// declares: a flat map reads zero as a cube, and a cube its first face
    /// as a flat map. The controls: a sampler of the map's own shape takes
    /// its stored blocks whole, and a name with no map the solid.
    #[test]
    fn a_map_of_another_shape_binds_its_own_view_in_every_dialect() {
        use super::bound_texture;
        use blam_sim::bitmaps::bitmap_images::Image;
        use blam_sim::bitmaps::bitmap_stored::{BlocksView, StoredBlocks, register_stored_blocks};
        use blam_sim::bitmaps::bitmap_texels::{Texels, TextureImage};
        use blam_sim::render_methods::material_submit_halo4::H4Submit;
        use blam_sim::render_methods::render_method_types::Gen3Texture;

        let texels = || Arc::new(Texels::from(vec![3; 4]));
        let map = |name: &str, image: Image| {
            let cube = matches!(image, Image::Cube { .. });
            let image = Arc::new(image);
            register_stored_blocks(&image, Arc::new(StoredBlocks {
                reread: blam_sim::tag_files::tag_loader::TagReread::new(Arc::new(blam_tags::tag_file_backends::TagSource::SingleFile { path: std::path::PathBuf::from("t") }), None),
                path: name.to_owned(),
                index: 0,
                format: blam_tags::bitmap::BitmapFormat::A8r8g8b8,
                cube,
                depth: None,
                array: None,
                width: 1,
                height: 1,
                mips: 1,
                order: blam_tags::bitmap::SubresourceOrder::ChainMajor,
                view: BlocksView::Native { srgb: false },
            }));
            Gen3Texture::plain(name, image)
        };
        let halo4 = H4Submit::new(blam_tags::material::BakedMaterial::default(), 0, 0, None);
        for dialect in [Gen3MaterialDialect::Halo3, Gen3MaterialDialect::Reach, Gen3MaterialDialect::Halo4(Arc::new(halo4))] {
            let game = match dialect {
                Gen3MaterialDialect::Halo3 => "Halo 3",
                Gen3MaterialDialect::Reach => "Reach",
                Gen3MaterialDialect::Halo4(_) => "Halo 4",
            };
            let flat = Image::Flat(TextureImage { rgba: texels(), width: 1, height: 1, repeat_x: true, repeat_y: true, scale: [1.0, 1.0] });
            let cube = Image::Cube { size: 1, faces: std::array::from_fn(|_| texels()) };
            let gen3 = Gen3Material { dialect, textures: vec![map("flat", flat), map("cube", cube)], ..material(&[], &[]) };
            let tag = |name: &str, kind| bound_texture(&gen3, name, kind, None).0.tag;
            let (zero_key, zero, _) = bound_texture(&gen3, "flat", InterfaceTextureKind::Cube, None);
            assert!(zero_key.tag.ends_with(":empty-cube"), "{game}: {zero_key:?}");
            let OwnedTexture::Raw { kind, bytes, .. } = zero.load().expect("the zero cube") else { panic!("{game}: a zero cube") };
            assert_eq!((kind, bytes), (UploadKind::Cube, vec![0; 24]), "{game}");
            let face = tag("cube", InterfaceTextureKind::D2);
            assert!(face.starts_with("<blocks") && face.ends_with(":face0"), "{game}: {face}");
            for (name, kind) in [("flat", InterfaceTextureKind::D2), ("cube", InterfaceTextureKind::Cube)] {
                let own = tag(name, kind);
                assert!(own.starts_with("<blocks") && !own.contains(':'), "{game}: control, {name} on its own sampler: {own}");
            }
            for (name, kind) in [("none", InterfaceTextureKind::Cube), ("flat", InterfaceTextureKind::D2Array)] {
                let solid = tag(name, kind);
                assert!(solid.starts_with("<halo3 solid"), "{game}: control, {name} as {kind:?}: {solid}");
            }
        }
    }

    #[test]
    fn odst_sc150_flat_environment_reads_only_the_positive_x_mip_chain() {
        let Some(source) = blam_sim::tag_files::test_kits::kit_source(blam_tags::game::GameId::Halo3Odst) else { return };
        let reader = crate::host::loader(&crate::host::test_host(), &source);
        let tag = reader.load(r"levels\atlas\sc150\sky\shaders\skyscraper_glass", "shader", *b"rmsh").unwrap();
        let method = RenderMethod::from_tag(&tag).unwrap();
        let resolved = resolved_method(&reader, &method).unwrap();
        let values = Values { resolved: Some(&resolved), method: &method, sort_layer: blam_sim::render::render_quads::GlobalSortLayer::Normal };
        let mut material = material(&[], &[]);
        material.dialect = Gen3MaterialDialect::Halo3;
        bind_pass_textures(&reader, &values, &parameter_pass(&reader, &values), &mut material);
        let name = "UserParameterTexture_flat_environment_map";
        let (flat_key, flat, sampler) = material_texture(&material, name, InterfaceTextureKind::D2, None);
        let (cube_key, cube, cube_sampler) = material_texture(&material, name, InterfaceTextureKind::Cube, None);
        assert_ne!(flat_key, cube_key);
        assert_eq!(sampler, cube_sampler);
        let data = |texture: OwnedTexture, expected_kind| match texture {
            OwnedTexture::Bitmap { format, kind, width, height, mips, srgb, order, bytes } => {
                assert_eq!((kind, width, height, mips), (expected_kind, 256, 256, 5));
                (format, srgb, order, bytes)
            }
            _ => panic!("expected native blocks"),
        };
        let (format, srgb, order, face) = data(flat.load().unwrap(), UploadKind::D2);
        let (cube_format, cube_srgb, cube_order, all) = data(cube.load().unwrap(), UploadKind::Cube);
        assert_eq!((format, srgb, order), (cube_format, cube_srgb, blam_tags::bitmap::SubresourceOrder::ChainMajor));
        let mut expected = Vec::new();
        for mip in 0..5 {
            let at = blam_tags::bitmap::subresource_offset(format, 256, 256, 5, 6, cube_order, 0, mip) as usize;
            let size = format.level_bytes(256 >> mip, 256 >> mip) as usize;
            expected.extend_from_slice(&all[at..at + size]);
        }
        assert!(face == expected);
    }

    #[test]
    fn odst_hub_panels_object_material_binds_zero_cube_and_keeps_detail_map() {
        use crate::render::views::render_player_view::kind_mismatches;

        let Some(source) = blam_sim::tag_files::test_kits::kit_source(blam_tags::game::GameId::Halo3Odst) else { return };
        let reader = crate::host::loader(&crate::host::test_host(), &source);
        let tag = reader.load(r"levels\atlas\shared\shaders\metals\hub_panels", "shader", *b"rmsh").expect("the stock hub_panels shader reads");
        let method = RenderMethod::from_tag(&tag).expect("a render method");
        let resolved = resolved_method(&reader, &method).expect("the shader's options resolve");
        let values = Values { resolved: Some(&resolved), method: &method, sort_layer: blam_sim::render::render_quads::GlobalSortLayer::Normal };

        // Scenario objects collect the authored maps during the reflection-only
        // load. The later lit shader declares the environment sampler as Cube.
        let mut material = material(&[], &[]);
        material.dialect = Gen3MaterialDialect::Halo3;
        let reflection = parameter_pass(&reader, &values);
        bind_pass_textures(&reader, &values, &reflection, &mut material);
        let path = r"levels\atlas\shared\default\bitmaps\d_metal_hub_detail";
        let environment = "UserParameterTexture_environment_map";
        assert!(reflection.textures.iter().any(|(name, kind)| name == environment && *kind == TextureKind::Flat));

        let (cube_key, cube, sampler) = material_texture(&material, environment, InterfaceTextureKind::Cube, None);
        let (flat_key, flat, flat_sampler) = material_texture(&material, environment, InterfaceTextureKind::D2, None);
        assert_eq!(sampler, flat_sampler, "binding the zero cube preserves the shader's sampler");
        assert_ne!(cube_key, flat_key, "uploading the cube cannot fill the 2D texture's cache entry");
        let description = format!("{path} #0");
        assert_eq!(flat.describe().as_deref(), Some(description.as_str()));
        assert_eq!(cube.describe().as_deref(), Some(description.as_str()));
        let OwnedTexture::Raw { kind, width, height, bytes, .. } = cube.load().expect("the cube binding loads") else {
            panic!("the environment sampler must get a zero cube");
        };
        assert_eq!((kind, width, height, bytes), (UploadKind::Cube, 1, 1, vec![0; 24]));
        assert!(kind_mismatches().iter().any(|(p, stored, bound)| p == path && stored == "D2" && bound == "Cube"));

        let (_, detail, _) = material_texture(&material, "UserParameterTexture_detail_map", InterfaceTextureKind::D2, None);
        assert_eq!(detail.describe().as_deref(), Some(description.as_str()));
        let OwnedTexture::Bitmap { kind, width, height, .. } = detail.load().expect("the same bitmap loads as a detail map") else {
            panic!("the detail sampler must keep the stored 2D image");
        };
        assert_eq!(kind, UploadKind::D2);
        assert!(width > 1 && height > 1);
    }
}
