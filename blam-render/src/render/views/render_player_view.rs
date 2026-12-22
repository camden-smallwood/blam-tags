//! Halo 3's level frame on the wgpu renderer: the stage table of the
//! digest's §2 as data, the structure's materials (the kit's own render
//! methods, translated by S-2), the per-draw blocks they read, the vertex
//! records they draw, and the slots other layers (placements, decals,
//! water, decorators, transparents) add their stages to. Owned by B-6.
//!
//! The frame (`c_player_view::render`, MCC `0x180285378`; 1-h3-level.md
//! §1.2), as [`halo3_frame`] lays it out:
//!
//! | # | Stage | Targets | Draws |
//! |---|---|---|---|
//! | 0 | clear | HDR, albedo, normal, dark, depth | — |
//! | 1 | albedo (`render_albedo` `0x180284D34`) | albedo + normal, depth written | structure, instances, objects, sky: entry `albedo`; then [`Halo3Slot::Albedo`] (decorators, decals pass 0) |
//! | 4 | static lighting (`render_static_lighting` `0x180284A08`) | HDR + dark, depth read | the same, each part's lit entry ([`STATIC_LIGHTING`]); then [`Halo3Slot::StaticLighting`] (decals pass 1) |
//! | 5–6 | shadows, lights | layers' | [`Halo3Slot::Shadows`], [`Halo3Slot::Lights`] |
//! | 8 | water | layers' | [`Halo3Slot::Water`] |
//! | 10 | transparents (`render_transparents` `0x180283B84`) | HDR + dark | [`Halo3Slot::Transparents`], then the sorted transparent parts ([`TRANSPARENT`]), then [`Halo3Slot::AfterTransparents`] (flares, patchy fog) |
//! | 1b | SSAO (`render_ssao`, only with the console's `ssao_enable`) | bloom source, bloom b, albedo (multiply) | `camera_fx::SsaoChain` |
//! | 16 | post (`postprocess_player_view`) | frame targets → LDR | `camera_fx::PostChain` (the grading LUT in the composite) |
//! | 16b | lightshafts (when the tag enables them) | composite → albedo, bloom source/a, scene copy → LDR | `camera_fx::LightshaftChain` |
//!
//! Choices a reader should know:
//! - An opaque method's lit passes read the albedo stage's targets back
//!   (`albedo_texture`, `normal_texture`: [`albedo_stage_texture`]), as the
//!   game does; that is how the post-albedo decals reach the picture. Only
//!   blended methods compute their own albedo (`maybe_calc_albedo` with
//!   `actually_calc_albedo` = 1).
//! - Light has two targets, as in the games. The main one (`accum_LDR`,
//!   [`TargetRef::Hdr`]) is 8-bit sRGB in both (halo3_sapien `0x140810950`,
//!   ODST Sapien `0x14089AC90`) and holds the lit pass's RT0 (`E·L`) clamped
//!   at 1 on every write, blends included; the picture is made from it. The
//!   dark one (`accum_HDR`, [`DARK_TARGET`]) holds RT1 (`E·L/128`), so what
//!   is brighter than 1 reaches the bloom and the exposure through it.
//!   Every pass that adds light writes and blends both.
//! - Each frame target has its own format ([`frame_targets`]): B-2 shares a
//!   frame's targets by format.
//! - Vertices are decompressed floats ([`base_layout`]): the passes see
//!   identity compression (`Position_Compression_Scale` 1, offset 0,
//!   `UV_Compression_Scale_Offset` (1, 1, 0, 0)), and a rigid draw's node 0
//!   is its instance's matrix.
//! - `View_Projection` is the camera's with y turned over (B-2's plain
//!   shaders turn clip y the same way: the clip space keeps OpenGL's
//!   orientation under `FrontFace::Cw`) and, under direct depth, no GL z
//!   fix-up.
//!
//! Halo 3's player view of a level (Ares `render/views/render_player_view`). Flocks: boids appended to the level's objects as creatures.

use crate::host::RenderLoader as _;
use blam_sim::render::render_blend::RenderMethodDefinitionBlend;
use blam_sim::bitmaps::bitmap_images::LodBias;
use blam_sim::render_methods::render_method_types::LOD_BIAS_SUFFIX;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, RwLock};

use blam_sim::scenario::scenario_lightmap::PerVertexBlock;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::scenario::scenario_level_assembly::Halo3LevelAssembly;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::bitmap::{BitmapCurve, BitmapType, SubresourceOrder};
use blam_tags::game::GameId;
use blam_tags::math::RealPoint2d;
use blam_tags::render_method::{
    BitmapAddressMode, BitmapFilterMode, GlobalRenderMethodFlags, GlobalSortLayer, ParameterSource,
    RenderMethod, RenderMethodAnimatedParameterType, ResolvedRenderMethod, ResolvedValue,
};

use blam_sim::sky_atm::atmosphere::{self, AtmosphereConstants, LevelAtmosphere};
use crate::render::screen_postprocess::PostChain;
use crate::render::screen_postprocess::PostShader;
use blam_sim::render::camera_fx_settings::{CameraFxLayer, CameraFxValues, PaletteOverride, SsaoConsole, camera_fx_values};
use crate::cubemaps::cubemap::CubemapSource;
use crate::cubemaps::cubemap::cubemap_sampler;
use blam_sim::cubemaps::cubemap::{CubemapChoice, Halo3Cubemaps};
use blam_sim::render::lighting_interface::{Halo3Lighting, PerPixelLightmap, ProbeLighting};
use crate::rasterizer::rasterizer_shader_definitions::Halo3Shaders;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Vertex;
use blam_sim::sky_atm::atmosphere::{SkyLight, camera_bsp_sun, sky_lights};
use blam_sim::scenario::scenario_sky::visible_sky;
use crate::render_methods::render_method_submit::parameter_animations;
use blam_sim::render::parameter_animation_gen3::Gen3Animated;
use blam_sim::render::parameter_animation_gen3::Gen3Animation;
use blam_tags::render_method::AlphaBlendMode;
use blam_tags::render_method::RenderMethodDefinition;
use blam_sim::tag_files::tag_loader::TagLoader;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::cache::texture_cache::OwnedTexture;
use crate::cache::texture_cache::TextureKey;
use crate::cache::texture_cache::TextureSource;
use blam_sim::render::render_view::View;
use blam_sim::render::render_view::{DepthConvention, Mat4};
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_render_targets::DEPTH_CLEAR;
use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_states::StencilKey;
use crate::rasterizer::rasterizer_stipple_halo3::object_rendering_stencil;
use crate::rasterizer::rasterizer_stipple_odst::{self, ALBEDO_FADED, STATIC_LIGHTING_FADED, STIPPLE};
use crate::rasterizer::rasterizer_textures::TextureKind;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::SortLayer;
use crate::rasterizer::rasterizer_vertex_definitions::VertexAttribute;
use crate::rasterizer::rasterizer_vertex_definitions::VertexFormat;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_objects::ObjectInstance;
use crate::render_methods::render_method_submit::PassRef;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_stages::TargetRef;
use crate::render::render_plain::PlainMaterial;
use crate::render::render_stages::ClearValues;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::FrameDesc;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::TargetDesc;
use crate::render::render_stages::TargetSet;
use blam_shade::hlsl::emit::Stage;
use blam_shade::interface::{TextureKind as InterfaceTextureKind, UniformMember, ValueType, WgpuInterface};
use blam_tags::tag_file_backends::TagSource;
#[cfg(test)]
use crate::render::screen_postprocess::PostChainOf as _;

// ---------------------------------------------------------------------------
// Entries, slots, layers

/// Stage 1's entry: depth and the albedo/normal targets.
pub const ALBEDO: EntryName = EntryName("albedo");
/// Stage 4's entry: each material answers with the Halo 3 entry its part
/// draws its static lighting with (`static_per_pixel` rewritten per part,
/// `render_cluster_mesh_part` / `render_instance_mesh_part`).
pub const STATIC_LIGHTING: EntryName = EntryName("halo3_static_lighting");
/// Stage 10's entry for transparent parts: the same rewritten
/// `static_per_pixel` (`render_cluster_parts` callbacks, MCC `0x1802800D8`).
pub const TRANSPARENT: EntryName = EntryName("halo3_transparent");
/// The sky object's transparent parts' entry: their own sort, drawn first
/// in the transparents (`submit_and_render_sky(_render_sky_transparents)`
/// at the start of `c_player_view::render_transparents`, Ares
/// `render_player_view.cpp:746`, before the misc transparents, the effects
/// and the scene's sort). Only the sky's materials answer it, and they do
/// not answer [`TRANSPARENT`].
pub const SKY_TRANSPARENT: EntryName = EntryName("halo3_sky_transparent");

/// The stage drawing the sky's transparents ([`SKY_TRANSPARENT`]).
pub const SKY_TRANSPARENTS_STAGE: &str = "halo3 sky transparents";

/// What the default stages draw.
pub const SCENE_DRAWABLES: DrawableTags =
    DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE).union(DrawableTags::OBJECT).union(DrawableTags::SKY);

/// The stage of the shared transparent sort ([`TRANSPARENT`]).
pub const TRANSPARENTS_STAGE: &str = "halo3 transparents";

/// What the shared transparent sort draws: the scene's transparent parts,
/// patchy fog (tagged sky) and the level's effects. The engine adds every
/// particle emitter, beam, light volume and contrail to the same
/// `c_transparency_renderer` as the structure, object and patchy fog
/// elements, at its own sort point and its shader's sort layer (Ares
/// `particle_emitter.cpp:486`, `beams.cpp:877`, `light_volumes.cpp:873`,
/// `contrails.cpp:1065`); `render_effects(_effect_pass_transparent)` only
/// queues them before `sort` and `render` (`render_transparents`, MCC
/// `0x18068B3B0`, Ares `render_player_view.cpp:748`). Drawn in a stage
/// of their own before the sort, every effect lay under patchy fog
/// (guardian's man cannon beam, cut where the scene behind was far).
/// Their materials answer [`TRANSPARENT`] through
/// `halo3_compose::SortedEffect`.
pub const TRANSPARENTS_SELECT: DrawableTags = SCENE_DRAWABLES.union(DrawableTags::PARTICLES);

/// The frame's own targets.
pub const ALBEDO_TARGET: TargetRef = TargetRef::Frame(0);
pub const NORMAL_TARGET: TargetRef = TargetRef::Frame(1);
/// The lit pass's RT1, `E·L/128` (`accum_HDR`), in each game's own format
/// (`frame_targets`; ODST's [`super::render_player_view_odst::odst_frame`]).
pub const DARK_TARGET: TargetRef = TargetRef::Frame(2);
pub const BLOOM_SOURCE: TargetRef = TargetRef::Frame(3);
pub const BLOOM_A: TargetRef = TargetRef::Frame(4);
pub const BLOOM_B: TargetRef = TargetRef::Frame(5);
/// The copy of the lit colour water samples (`post_LDR`, 1-h3 B.2), in
/// the HDR target's format.
pub const SCENE_COPY: TargetRef = TargetRef::Frame(6);
/// The exposure surface (`aux_exposure_*`: 1 × 1, `R16G16B16A16F`), which
/// the meter reads back (`camera_fx::exposure_stage`, `super::exposure`).
pub const EXPOSURE_TARGET: TargetRef = TargetRef::Frame(7);
/// [`EXPOSURE_TARGET`]'s name, by which a frame's readers find it.
pub const EXPOSURE_TARGET_NAME: &str = "halo3 exposure";
/// `aux_small` and `aux_small2`: a quarter of the screen each way,
/// `R16G16B16A16F` (Ares `rasterizer_render_targets.cpp`): the small bloom
/// level, then the lightshafts' downsample and blurs.
pub const AUX_SMALL: TargetRef = TargetRef::Frame(8);
pub const AUX_SMALL2: TargetRef = TargetRef::Frame(9);
/// The threshold's small level, in the bloom source's format
/// (`R32G32B32A32F`: the HDR range the full-size form kept).
pub const AUX_SMALL_SOURCE: TargetRef = TargetRef::Frame(10);
/// `aux_tiny`, `aux_tiny2` (a sixteenth) and `aux_mini`, `aux_mini2` (a
/// sixty-fourth), `R16G16B16A16F`.
pub const AUX_TINY: TargetRef = TargetRef::Frame(11);
pub const AUX_TINY2: TargetRef = TargetRef::Frame(12);
pub const AUX_MINI: TargetRef = TargetRef::Frame(13);
pub const AUX_MINI2: TargetRef = TargetRef::Frame(14);
/// The last of the frame's own targets (the rig's come after it).
pub const LAST_FRAME_TARGET: TargetRef = AUX_MINI2;

/// `small` when the lightshafts run on the quarter surfaces, else `full`.
fn small_or(small: bool, small_target: TargetRef, full: TargetRef) -> TargetRef {
    if small { small_target } else { full }
}

/// Where a layer's stages go in the frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Halo3Slot {
    /// Before the structure's albedo: decorators, the albedo stage's first
    /// draw (`c_structure_renderer::render_decorators`, MCC `0x18027F8B4`).
    AlbedoFirst,
    /// After the structure's albedo: decals pass 0.
    Albedo,
    /// After the structure's static lighting: decals pass 1.
    StaticLighting,
    /// Object shadows (stage 5).
    Shadows,
    /// Expensive lights (stage 6).
    Lights,
    /// Water (stage 8).
    Water,
    /// Before the sorted transparents: sky transparents, effects.
    Transparents,
    /// After them: lens flares, patchy fog.
    AfterTransparents,
}

/// What a layer (B-7's placements, B-8's water, decals, decorators, ...)
/// adds to the level. Mesh ids in `instances` and material ids in the
/// meshes' parts are the layer's own, from 0; [`Halo3Scene::add_layer`]
/// moves them past the scene's.
#[derive(Default)]
pub struct Halo3Layer {
    pub name: &'static str,
    pub meshes: Vec<MeshEntry>,
    pub materials: Vec<MaterialEntry>,
    pub instances: Vec<Instance>,
    pub objects: Vec<ObjectInstance>,
    pub stages: Vec<(Halo3Slot, StageDesc)>,
    /// Stages the layer's full-screen stages name.
    pub shaders: Vec<ShaderStage>,
    /// The layer's instances that move with the clock (layer-local
    /// indices; the scene's [`Scene::moving`] once added).
    ///
    /// [`Scene::moving`]: crate::render::render_scene::Scene::moving
    pub moving: std::collections::HashMap<u32, std::sync::Arc<dyn crate::render::render_scene::InstanceMotion>>,
}

/// A scene and the stages layers added to it.
#[derive(Default)]
pub struct Halo3Scene {
    pub scene: crate::render::render_scene::Scene,
    pub stages: Vec<(Halo3Slot, StageDesc)>,
    pub shaders: Vec<ShaderStage>,
    /// Layer names, in the order added.
    pub layers: Vec<&'static str>,
    /// Where each layer's instances and meshes sit in the scene, in the
    /// order added (the level names and picks them by it).
    pub spans: Vec<LayerSpan>,
}

/// A layer's instances and meshes in the scene.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LayerSpan {
    pub name: &'static str,
    pub instances: std::ops::Range<u32>,
    pub meshes: std::ops::Range<u32>,
}

impl Halo3Scene {
    /// Record what was pushed into the scene since `instances`/`meshes`
    /// (the counts before) as the layer `name`: for content added without
    /// [`Self::add_layer`] (the placed objects).
    pub fn record_span(&mut self, name: &'static str, instances: u32, meshes: u32) {
        let span = LayerSpan {
            name,
            instances: instances..self.scene.instances.len() as u32,
            meshes: meshes..self.scene.meshes.len() as u32,
        };
        self.spans.push(span);
        self.layers.push(name);
    }

    /// Append `layer`, its mesh and material ids moved past the scene's.
    pub fn add_layer(&mut self, layer: Halo3Layer) {
        let mesh_base = self.scene.meshes.len() as u32;
        let instance_base = self.scene.instances.len() as u32;
        let material_base = self.scene.materials.len() as u32;
        for mut mesh in layer.meshes {
            for part in &mut mesh.desc.parts {
                part.material = MaterialId(part.material.0 + material_base);
            }
            self.scene.bounds = self.scene.bounds.union(mesh.desc.bounds);
            self.scene.meshes.push(mesh);
        }
        self.scene.materials.extend(layer.materials);
        for mut instance in layer.instances {
            instance.mesh.0 += mesh_base;
            self.scene.instances.push(instance);
        }
        self.scene.moving.extend(layer.moving.into_iter().map(|(local, motion)| (instance_base + local, motion)));
        self.scene.objects.extend(layer.objects);
        self.stages.extend(layer.stages);
        self.shaders.extend(layer.shaders);
        self.record_span(layer.name, instance_base, mesh_base);
    }
}

impl From<crate::render::render::Layer> for Halo3Layer {
    /// B-8's layers (water, decals, decorators, patchy fog), their stages at
    /// the slots B-8 names.
    fn from(layer: crate::render::render::Layer) -> Self {
        use crate::render::render::FrameSlot;
        let slot = |s: FrameSlot| match s {
            FrameSlot::AlbedoFirst => Halo3Slot::AlbedoFirst,
            FrameSlot::AlbedoDecals => Halo3Slot::Albedo,
            FrameSlot::StaticLightingDecals => Halo3Slot::StaticLighting,
            FrameSlot::Water => Halo3Slot::Water,
            FrameSlot::Transparents => Halo3Slot::Transparents,
        };
        Halo3Layer {
            name: layer.name,
            meshes: layer.scene.meshes,
            materials: layer.scene.materials,
            instances: layer.scene.instances,
            objects: layer.scene.objects,
            stages: layer.stages.into_iter().map(|s| (slot(s.slot), s.stage)).collect(),
            shaders: layer.shaders,
            moving: layer.scene.moving,
        }
    }
}

/// The frame's targets as B-8's layers use them.
pub fn layer_targets() -> crate::render::render::LayerTargets {
    crate::render::render::LayerTargets {
        albedo: vec![ALBEDO_TARGET, NORMAL_TARGET],
        lit: vec![TargetRef::Hdr, DARK_TARGET],
        depth: TargetRef::Depth,
        scene_copy: SCENE_COPY,
    }
}

// ---------------------------------------------------------------------------
// The frame

/// The frame's own targets: albedo `Rgba8UnormSrgb` (surface 21 of the table
/// at halo3_sapien `0x141610F20`, 17 at ODST Sapien `0x1416F7790`; the
/// surface is made sRGB, `0x1408104E0`, so its shaders write and read
/// linear values and its blends mix them) and normal `Rgb10a2Unorm`
/// (1-h3 C.1.1), dark `Rgba8UnormSrgb` (surface 16 of the same table; ODST's
/// is `Rgb10a2Unorm`), the bloom
/// source `Rgba32Float` (HDR range), bloom a and b `Rgba16Float` (the bloom
/// levels hold HDR values, which an 8-bit target would clamp at 1; they are
/// also the SSAO's and the lightshafts' scratch, where float is fine), the
/// scene copy `Rgba16Float` here and the main target's format once a stage
/// copies it (a copy needs equal formats: `FrameDesc::targets_for_output`).
/// Targets of one format and size are kept apart by their ordinal
/// (`FrameDesc::target_ordinals`).
fn frame_targets() -> Vec<TargetDesc> {
    use wgpu::TextureFormat as F;
    let target = |name, format| TargetDesc { name, format, size: None };
    vec![
        target("halo3 albedo", F::Rgba8UnormSrgb),
        target("halo3 normal", F::Rgb10a2Unorm),
        target("halo3 dark", F::Rgba8UnormSrgb),
        target("halo3 bloom source", F::Rgba32Float),
        target("halo3 bloom a", F::Rgba16Float),
        target("halo3 bloom b", F::Rgba16Float),
        target("halo3 scene copy", F::Rgba16Float),
        TargetDesc { name: EXPOSURE_TARGET_NAME, format: F::Rgba16Float, size: Some([1, 1]) },
        TargetDesc::divided_up("halo3 aux small", F::Rgba16Float, 4),
        TargetDesc::divided_up("halo3 aux small2", F::Rgba16Float, 4),
        TargetDesc::divided_up("halo3 aux small source", F::Rgba32Float, 4),
        TargetDesc::divided_up("halo3 aux tiny", F::Rgba16Float, 16),
        TargetDesc::divided_up("halo3 aux tiny2", F::Rgba16Float, 16),
        TargetDesc::divided_up("halo3 aux mini", F::Rgba16Float, 64),
        TargetDesc::divided_up("halo3 aux mini2", F::Rgba16Float, 64),
    ]
}

fn draw_stage(name: &'static str, color: Vec<TargetRef>, pass: PassFilter, entry: EntryName, order: DrawOrder) -> StageDesc {
    StageDesc {
        name,
        kind: StageKind::Draw,
        targets: TargetSet { color, depth: Some(TargetRef::Depth), inputs: Vec::new() },
        clear: None,
        select: Select { tags: SCENE_DRAWABLES, pass },
        entry,
        order,
        state_override: None,
        stencil_reference: 0,
        depth_read_only: false,
        view: None,
        blend_constant: None,
        scissor: None,
    }
}

/// The name of [`object_albedo_decals_stage`].
pub const OBJECT_ALBEDO_DECALS_STAGE: &str = "halo3 object albedo decals";

/// `render_albedo_decals`' objects (`c_player_view::render_albedo`, MCC
/// halo3_sapien `0x1407EB7E0` → `c_object_renderer::render_albedo_decals`
/// `0x14085D870`: entry `default`, mesh parts flagged decal; Ares
/// `render_player_view.cpp:1229`): after the objects', structure's and
/// sky's albedo and before the structure's post-albedo decals, depth read,
/// over the albedo and normal targets, each part's pre-lighting decal pass
/// ([`super::materials::DECAL`], its own blend and write mask).
fn object_albedo_decals_stage() -> StageDesc {
    let mut stage = draw_stage(OBJECT_ALBEDO_DECALS_STAGE, vec![ALBEDO_TARGET, NORMAL_TARGET], PassFilter::All, crate::render_methods::render_method_submit::DECAL, DrawOrder::StateSorted);
    stage.select.tags = DrawableTags::OBJECT;
    StageDesc { depth_read_only: true, ..stage }
}

/// A post stage ([`PostShader`]): full screen, with its constants.
fn post_screen(name: &'static str, shader: &PostShader, color: TargetRef, inputs: Vec<TargetRef>) -> StageDesc {
    StageDesc { kind: shader.kind(), ..full_screen(name, shader.id(), color, inputs) }
}

fn full_screen(name: &'static str, shader: ShaderId, color: TargetRef, inputs: Vec<TargetRef>) -> StageDesc {
    StageDesc {
        name,
        kind: StageKind::FullScreen(shader),
        targets: TargetSet { color: vec![color], depth: None, inputs },
        clear: None,
        select: Select { tags: DrawableTags(0), pass: PassFilter::All },
        entry: EntryName("halo3_post"),
        order: DrawOrder::StateSorted,
        state_override: None,
        stencil_reference: 0,
        depth_read_only: false,
        view: None,
        blend_constant: None,
        scissor: None,
    }
}

/// The stage [`albedo_copy_shader`] draws.
pub const ALBEDO_COPY: &str = "halo3 albedo copy";

/// `setup_targets_static_lighting`'s PC copy (`copy_albedo_pc`, Ares
/// `rasterizer_states.cpp:2054`, MCC `0x180670DB0`; called with it set by
/// `static_lighting_setup_internals`, `0x18068A4F0`, at the start of
/// `render_static_lighting`): `c_screen_postprocess::copy` with
/// `_shader_copy` of the albedo surface into the lit target, point sampled,
/// clamped, scale 1, depth off. It is how the decorators reach the picture:
/// they draw in the albedo stage, writing their lit colour into the albedo
/// target (`decorators.hlsl`'s `convert_to_albedo_target(color, ..)`), and
/// no lit pass draws over them (F8-FOLIAGE: without it every decorator
/// pixel kept the lit target's clear, black). Every opaque lit pass then
/// overwrites its own pixels.
pub fn albedo_copy_shader() -> ShaderStage {
    const SOURCE: &str = r#"
@group(0) @binding(0) var input0: texture_2d<f32>;
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(input0));
    return textureLoad(input0, clamp(vec2<i32>(frag.xy), vec2<i32>(0), size - vec2<i32>(1)), 0);
}
"#;
    ShaderStage { label: ALBEDO_COPY, source: StageSource::Wgsl(Arc::from(SOURCE)), entry: "fs_main".to_owned() }
}

/// `_alpha_blend_multiply`: source × destination.
pub fn multiply_blend() -> BlendKey {
    let multiply = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Dst, dst_factor: wgpu::BlendFactor::Zero, operation: wgpu::BlendOperation::Add };
    BlendKey::new(Some(wgpu::BlendState { color: multiply, alpha: multiply }))
}

/// The level frame: the stage table above with `layers`' stages at their
/// slots and `post`'s chain at the end, which writes the LDR target.
pub fn halo3_frame(post: &PostChain, layers: &[(Halo3Slot, StageDesc)], layer_shaders: &[ShaderStage]) -> FrameDesc {
    let at = |slot: Halo3Slot| layers.iter().filter(move |(s, _)| *s == slot).map(|(_, stage)| stage.clone());
    let lit = vec![TargetRef::Hdr, DARK_TARGET];
    let mut stages = vec![StageDesc {
        name: "halo3 clear",
        kind: StageKind::Clear,
        targets: TargetSet {
            color: vec![TargetRef::Hdr, ALBEDO_TARGET, NORMAL_TARGET, DARK_TARGET],
            depth: Some(TargetRef::Depth),
            inputs: Vec::new(),
        },
        clear: Some(ClearValues { color: Some([0.0, 0.0, 0.0, 0.0]), depth: Some(DEPTH_CLEAR), stencil: Some(0) }),
        select: Select { tags: DrawableTags(0), pass: PassFilter::All },
        entry: ALBEDO,
        order: DrawOrder::StateSorted,
        state_override: None,
        stencil_reference: 0,
        depth_read_only: false,
        view: None,
        blend_constant: None,
        scissor: None,
    }];
    stages.extend(at(Halo3Slot::AlbedoFirst));
    stages.push(draw_stage("halo3 albedo", vec![ALBEDO_TARGET, NORMAL_TARGET], PassFilter::Opaque, ALBEDO, DrawOrder::FrontToBack));
    stages.push(object_albedo_decals_stage());
    stages.extend(at(Halo3Slot::Albedo));
    // `render_ssao`, right after `render_albedo` (`c_player_view::render`):
    // into the bloom source, blurred into bloom b, blurred again multiplied
    // into the albedo target (`_alpha_blend_multiply`).
    if let Some(ssao) = &post.ssao {
        stages.extend([
            post_screen("halo3 ssao", &ssao.ssao, BLOOM_SOURCE, vec![TargetRef::Depth, NORMAL_TARGET]),
            post_screen("halo3 ssao blur", &ssao.blur, BLOOM_B, vec![TargetRef::Depth, BLOOM_SOURCE]),
            StageDesc {
                state_override: Some(PassState { cull: CullKey::NONE, ..PassState::blended(multiply_blend()) }),
                ..post_screen("halo3 ssao apply", &ssao.blur, ALBEDO_TARGET, vec![TargetRef::Depth, BLOOM_B])
            },
        ]);
    }
    // `render_static_lighting` opens with the PC's albedo copy into the lit
    // target ([`albedo_copy_shader`]), after the SSAO's multiply.
    let copy = albedo_copy_shader();
    stages.push(full_screen(ALBEDO_COPY, copy.id(), TargetRef::Hdr, vec![ALBEDO_TARGET]));
    // MCC renders structure with z-mode 1 (read) at 0x18027FFC4.
    // Objects and sky also use read mode when sampling the albedo target,
    // as they do here. Keep the depth/stencil laid down by albedo.
    stages.push(StageDesc {
        depth_read_only: true,
        ..draw_stage("halo3 static lighting", lit.clone(), PassFilter::Opaque, STATIC_LIGHTING, DrawOrder::StateSorted)
    });
    stages.extend(at(Halo3Slot::StaticLighting));
    stages.extend(at(Halo3Slot::Shadows));
    stages.extend(at(Halo3Slot::Lights));
    stages.extend(at(Halo3Slot::Water));
    // The sky's transparents, their own sort, before the slot's effects and
    // the scene's sort (`render_transparents`: [`SKY_TRANSPARENT`]).
    stages.push(StageDesc {
        depth_read_only: true,
        ..draw_stage(SKY_TRANSPARENTS_STAGE, lit.clone(), PassFilter::Transparent, SKY_TRANSPARENT, DrawOrder::BackToFront)
    });
    stages.extend(at(Halo3Slot::Transparents));
    // Depth read-only: patchy fog, drawn in this sort, samples the depth it
    // is tested against (1-h3 D.5); no transparent writes depth. The level's
    // effects (particles, beams, light volumes, contrails) sort here too
    // ([`TRANSPARENTS_SELECT`]).
    let mut transparents = draw_stage(TRANSPARENTS_STAGE, lit, PassFilter::Transparent, TRANSPARENT, DrawOrder::BackToFront);
    transparents.select.tags = TRANSPARENTS_SELECT;
    stages.push(StageDesc { depth_read_only: true, ..transparents });
    stages.extend(at(Halo3Slot::AfterTransparents));
    // The bloom (`camera_fx::BloomChain`), each level block-constant in a
    // full-size target: the scene copy is free after the transparents.
    let b = &post.bloom;
    // Each level in its own size's targets (`aux_small` …), else the old
    // full-size form, each level block-constant ([`BloomChain::small`]).
    let [source, tiny, tiny2, mini, mini2, small, small2] = if b.small {
        [AUX_SMALL_SOURCE, AUX_TINY, AUX_TINY2, AUX_MINI, AUX_MINI2, AUX_SMALL, AUX_SMALL2]
    } else {
        [BLOOM_SOURCE, SCENE_COPY, BLOOM_B, BLOOM_A, BLOOM_B, BLOOM_A, SCENE_COPY]
    };
    // The dark target's threshold, free until the small level is drawn.
    let dark_small = if b.small { AUX_SMALL } else { BLOOM_A };
    stages.extend([
        post_screen("halo3 bloom threshold", &post.threshold, dark_small, vec![DARK_TARGET]),
        post_screen("halo3 bloom threshold LDR", &post.threshold_ldr, source, vec![dark_small, TargetRef::Hdr]),
        post_screen("halo3 bloom tiny", &b.tiny, tiny, vec![source]),
        post_screen("halo3 bloom mini", &b.mini, mini, vec![tiny]),
        // The exposure surface from the unblurred mini level
        // (`downsample_generate`), before the blur reuses it.
        post_screen("halo3 exposure", &post.exposure, EXPOSURE_TARGET, vec![mini]),
        post_screen("halo3 bloom mini across", &b.mini_across, mini2, vec![mini]),
        post_screen("halo3 bloom mini down", &b.mini_down, mini, vec![mini2]),
        post_screen("halo3 bloom tiny add", &b.tiny_add, tiny2, vec![tiny, mini]),
        post_screen("halo3 bloom tiny across", &b.tiny_across, tiny, vec![tiny2]),
        post_screen("halo3 bloom tiny down", &b.tiny_down, tiny2, vec![tiny]),
        post_screen("halo3 bloom small add", &b.small_add, small, vec![source, tiny2]),
        post_screen("halo3 bloom small across", &b.small_across, small2, vec![small]),
        post_screen("halo3 bloom small down", &b.small_down, small, vec![small2]),
    ]);
    match &post.lightshafts {
        None => stages.push(post_screen("halo3 composite", &post.composite, TargetRef::Ldr, vec![TargetRef::Hdr, small])),
        // `postprocess_player_view` with lightshafts on: the composite into
        // the albedo surface, `render_lightshafts` (albedo → albedo), then
        // the copy to the screen (here the add stage, which encodes).
        Some(shafts) => stages.extend([
            post_screen("halo3 composite", &post.composite, ALBEDO_TARGET, vec![TargetRef::Hdr, small]),
            post_screen("halo3 lightshafts", &shafts.mask, BLOOM_SOURCE, vec![ALBEDO_TARGET, TargetRef::Depth]),
            post_screen("halo3 lightshafts downsample", &shafts.downsample, small_or(shafts.small, AUX_SMALL, BLOOM_A), vec![BLOOM_SOURCE]),
            post_screen("halo3 lightshafts radial blur", &shafts.blurs[0], small_or(shafts.small, AUX_SMALL2, SCENE_COPY), vec![small_or(shafts.small, AUX_SMALL, BLOOM_A)]),
            post_screen("halo3 lightshafts radial blur 2", &shafts.blurs[1], small_or(shafts.small, AUX_SMALL, BLOOM_SOURCE), vec![small_or(shafts.small, AUX_SMALL2, SCENE_COPY)]),
            post_screen("halo3 lightshafts add", &shafts.add, TargetRef::Ldr, vec![ALBEDO_TARGET, small_or(shafts.small, AUX_SMALL, BLOOM_SOURCE)]),
        ]),
    }
    let mut shaders = post.stages();
    shaders.push(copy);
    shaders.extend(layer_shaders.iter().cloned());
    FrameDesc { targets: frame_targets(), stages, shaders }
}

// ---------------------------------------------------------------------------
// Per-draw blocks

/// A uniform's value: rows of four floats (a vector is one row, an array
/// one row an element, a matrix one row a column), or an integer (also
/// what a `bool` takes).
#[derive(Debug, Clone, PartialEq)]
pub enum BlockValue {
    Floats(Vec<[f32; 4]>),
    Int(i32),
}

impl BlockValue {
    pub fn vec4(v: [f32; 4]) -> Self {
        Self::Floats(vec![v])
    }

    pub fn mat4(m: &Mat4) -> Self {
        Self::Floats(m.to_vec())
    }
}

/// `(columns, components a column, integer)` of a std140 member type.
fn shape(ty: ValueType) -> (usize, usize, bool) {
    match ty {
        ValueType::Float => (1, 1, false),
        ValueType::Vec2 => (1, 2, false),
        ValueType::Vec3 => (1, 3, false),
        ValueType::Vec4 => (1, 4, false),
        ValueType::Int | ValueType::UInt => (1, 1, true),
        ValueType::IVec2 | ValueType::UVec2 => (1, 2, true),
        ValueType::IVec3 | ValueType::UVec3 => (1, 3, true),
        ValueType::IVec4 | ValueType::UVec4 => (1, 4, true),
        ValueType::Mat3 => (3, 3, false),
        ValueType::Mat4 => (4, 4, false),
        ValueType::Mat4x3 => (4, 3, false),
    }
}

fn put(bytes: &mut [u8], at: usize, value: [u8; 4]) {
    if let Some(slot) = bytes.get_mut(at..at + 4) {
        slot.copy_from_slice(&value);
    }
}

fn write_member(bytes: &mut [u8], member: &UniformMember, value: &BlockValue) {
    match value {
        BlockValue::Floats(rows) => write_rows(bytes, member, rows),
        BlockValue::Int(v) => {
            let (_, _, int) = shape(member.ty);
            let bits = if int { v.to_le_bytes() } else { (*v as f32).to_le_bytes() };
            put(bytes, member.offset as usize, bits);
        }
    }
}

fn write_rows(bytes: &mut [u8], member: &UniformMember, rows: &[[f32; 4]]) {
    let (columns, components, int) = shape(member.ty);
    let stride = member.stride as usize;
    let encode = |x: f32| if int { (x as i32).to_le_bytes() } else { x.to_le_bytes() };
    for element in 0..member.count.max(1) as usize {
        for column in 0..columns {
            let Some(row) = rows.get(element * columns + column) else { return };
            let at = member.offset as usize + element * stride + column * 16;
            for (k, x) in row.iter().take(components).enumerate() {
                put(bytes, at + k * 4, encode(*x));
            }
        }
    }
}

/// `interface`'s uniform block, every member `lookup` knows filled by name
/// (std140, as the interface lays it out); the rest zero.
pub fn write_block(interface: &WgpuInterface, lookup: impl Fn(&str) -> Option<BlockValue>) -> Vec<u8> {
    let Some(block) = &interface.block else { return Vec::new() };
    let mut bytes = vec![0u8; block.size.max(16) as usize];
    for member in &block.members {
        if let Some(value) = lookup(&member.name) {
            write_member(&mut bytes, member, &value);
        }
    }
    bytes
}

/// A `real_matrix4x3` scene transform (column major, `[x y z t]`) as the
/// three rows `Nodes[0..3]` hold for a rigid draw (`render_mesh_submit_rigid_matrix`).
pub fn node_rows(t: &[f32; 12]) -> [[f32; 4]; 3] {
    std::array::from_fn(|r| [t[r], t[3 + r], t[6 + r], t[9 + r]])
}

/// The view-projection a translated Halo 3 pass multiplies by: the
/// camera's, clip y turned over as B-2's shaders turn it, and the GL z
/// fix-up folded in only for a view written in the GL form.
pub fn halo3_view_projection(view: &View) -> Mat4 {
    let mut m = view.view_projection();
    for column in &mut m {
        column[1] = -column[1];
        if view.depth == DepthConvention::GlFixup {
            column[2] = (column[2] + column[3]) * 0.5;
        }
    }
    m
}

/// The frame's per-view values every lit pass reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo3ViewGlobals {
    pub camera_fx: CameraFxValues,
    /// `v_atmosphere_constant_0..5`, `_extra`.
    pub atmosphere: AtmosphereConstants,
    /// What parts without a lightmap draw with (the visible sky's probe).
    pub default_lighting: ProbeLighting,
    /// `(intensity, direction toward the sun)`.
    pub sun: ([f32; 3], [f32; 3]),
    /// The frame's `skies[0]`.
    pub sky: Option<u16>,
    /// The camera's cluster.
    pub cluster: Option<ClusterReference>,
    /// `g_exposure` / `g_alt_exposure` by Reach's rule (`2^S / 8`,
    /// `stops_exposure`) rather than Halo 3's: Reach's layers (runtime
    /// decals, water, underwater fog) borrow this state for their globals.
    pub reach_exposure: bool,
    /// The view's simple lights (`simple_light_count`, `simple_lights`):
    /// the rig's pick of this view's lights
    /// ([`Halo3LevelState::set_simple_lights`]), which every lit pass reads.
    pub simple_lights: blam_sim::render::render_lights::SimpleLightRows,
}

impl Default for Halo3ViewGlobals {
    fn default() -> Self {
        Self {
            camera_fx: CameraFxValues::default(),
            atmosphere: atmosphere::DISABLED,
            default_lighting: ProbeLighting::engine_default(),
            sun: ([1.0; 3], [0.0, 0.0, -1.0]),
            sky: None,
            cluster: None,
            reach_exposure: false,
            simple_lights: blam_sim::render::render_lights::SimpleLightRows::default(),
        }
    }
}

/// An engine global by uniform name, for a draw seen from `view`.
pub fn halo3_global(name: &str, view: &View, globals: &Halo3ViewGlobals) -> Option<BlockValue> {
    let v4 = |v: [f32; 4]| Some(BlockValue::vec4(v));
    let p = view.position;
    // The camera's axes: rows of the world-to-eye matrix (right, up, back).
    let right = [view.view[0][0], view.view[1][0], view.view[2][0]];
    let up = [view.view[0][1], view.view[1][1], view.view[2][1]];
    let f = view.forward;
    let [w, h] = view.size.map(|s| s.max(1) as f32);
    if let Some(suffix) = name.strip_prefix("v_atmosphere_constant_") {
        let index = atmosphere_index(suffix)?;
        return globals.atmosphere.get(index).copied().and_then(v4);
    }
    match name {
        "View_Projection" => Some(BlockValue::mat4(&halo3_view_projection(view))),
        // `view_matrix`: forward, left, up and the eye in its columns, rowed
        // for HLSL (the GL preview's upload, byte for byte).
        "View" => Some(BlockValue::Floats(vec![
            [f[0], -right[0], up[0], p[0]],
            [f[1], -right[1], up[1], p[1]],
            [f[2], -right[2], up[2], p[2]],
            [0.0, 0.0, 0.0, 1.0],
        ])),
        // Reach's `Camera_To_World` (`hlsl_constant_global_list`: right, up,
        // backward and the eye in its columns, rowed for HLSL), which Reach's
        // shaders read `Camera_Position` out of (`._m03_m13_m23`); the Reach
        // passes drawn on this layer path (water) read it. Halo 3 declares
        // no such constant.
        "Camera_To_World" => Some(BlockValue::Floats(vec![
            [right[0], up[0], -f[0], p[0]],
            [right[1], up[1], -f[1], p[1]],
            [right[2], up[2], -f[2], p[2]],
            [0.0, 0.0, 0.0, 1.0],
        ])),
        "Camera_Position" | "Camera_Position_PS" => v4([p[0], p[1], p[2], 0.0]),
        "Camera_Forward" => v4([f[0], f[1], f[2], 0.0]),
        "Camera_Left" => v4([-right[0], -right[1], -right[2], 0.0]),
        "Camera_Up" => v4([up[0], up[1], up[2], 0.0]),
        "Position_Compression_Scale" => v4([1.0; 4]),
        "Position_Compression_Offset" => v4([0.0; 4]),
        "UV_Compression_Scale_Offset" | "screenspace_xform" => v4([1.0, 1.0, 0.0, 0.0]),
        "g_exposure" | "v_exposure" if globals.reach_exposure => v4(blam_sim::render::render_exposure::stops_exposure(globals.camera_fx.stops())),
        "g_alt_exposure" | "v_alt_exposure" if globals.reach_exposure => {
            v4(blam_sim::render::render_exposure::stops_alt_exposure(globals.camera_fx.stops()))
        }
        "g_exposure" | "v_exposure" => v4(globals.camera_fx.g_exposure()),
        "g_alt_exposure" | "v_alt_exposure" => v4(globals.camera_fx.g_alt_exposure()),
        "v_always_true" | "actually_calc_albedo" | "p_shader_pc_specular_enabled" | "pixel_kill_enabled" => {
            Some(BlockValue::Int(1))
        }
        // `simple_lights.fx`: the view's simple lights (the rig's pick).
        "simple_light_count" => Some(BlockValue::Int(globals.simple_lights.count as i32)),
        "simple_lights" => Some(BlockValue::Floats(globals.simple_lights.rows.to_vec())),
        // The decorators' vertex lights: `render_albedo` submits the view's
        // simple light draw list to them before `render_decorators`
        // (`submit_simple_light_draw_list_to_vertex_shader`, Ares
        // `render_lights.cpp:776`: the count as `(n, 0, 5, 0)`, then 40 rows).
        "v_simple_light_count" => v4([globals.simple_lights.count as f32, 0.0, 5.0, 0.0]),
        "v_simple_lights" => Some(BlockValue::Floats(globals.simple_lights.rows.to_vec())),
        "dynamic_light_shadowing" | "LDR_gamma2" | "HDR_gamma2" => Some(BlockValue::Int(0)),
        "dynamic_environment_blend" => v4([1.0, 0.0, 0.0, 0.0]),
        "fade" => v4([1.0; 4]),
        "sprite" => v4([0.0, 0.0, 1.0, 1.0]),
        "ps_global_viewport_res" | "ps_global_render_resolution" | "texture_size" => v4([w, h, 0.0, 0.0]),
        "ps_global_render_pixel_size" => v4([1.0 / w, 1.0 / h, 0.0, 0.0]),
        "ps_global_viewport_res_multipliers" => v4([1.0, 1.0, 0.0, 0.0]),
        "ps_global_viewport_bounds_uv" => v4([0.0, 0.0, 1.0, 1.0]),
        "k_vs_decorators_sun_direction" => v4([globals.sun.1[0], globals.sun.1[1], globals.sun.1[2], 0.0]),
        "k_vs_decorators_sun_color" => v4([globals.sun.0[0], globals.sun.0[1], globals.sun.0[2], 0.0]),
        _ => None,
    }
}

fn atmosphere_index(suffix: &str) -> Option<usize> {
    if suffix == "extra" { Some(6) } else { suffix.parse().ok() }
}

/// A probe's constants by uniform name (`p_`/`v_lighting_constant_N`,
/// `k_ps_dominant_light_*`).
pub fn probe_value(name: &str, lighting: &ProbeLighting) -> Option<BlockValue> {
    probe_row(name, lighting).copied().map(BlockValue::vec4)
}

fn probe_row<'a>(name: &str, lighting: &'a ProbeLighting) -> Option<&'a [f32; 4]> {
    if let Some(n) = name.strip_prefix("p_lighting_constant_").or_else(|| name.strip_prefix("v_lighting_constant_")) {
        return lighting.constants.get(n.parse::<usize>().ok()?);
    }
    match name {
        "k_ps_dominant_light_direction" => Some(&lighting.dominant_direction),
        "k_ps_dominant_light_intensity" => Some(&lighting.dominant_intensity),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// The level's shared state

/// The camera fx tags a level chooses among (C.2.1), each through E-F's
/// postprocess.
#[derive(Debug, Clone, Default)]
pub struct CameraFxSources {
    pub scenario: Option<CameraFxLayer>,
    pub default: Option<CameraFxLayer>,
    /// The scenario's `camera fx palette`: each entry's overrides and tag.
    pub palette: Vec<(PaletteOverride, Option<CameraFxLayer>)>,
}

/// One BSP's per-cluster selections.
#[derive(Debug, Clone, Default)]
pub struct ClusterSelections {
    pub atmosphere: Vec<Option<u16>>,
    pub camera_fx: Vec<Option<u16>>,
}

/// What every Halo 3 material of a level reads beyond itself, and the
/// frame's per-view values, which the level view updates as the camera
/// moves.
#[derive(Debug, Default)]
pub struct Halo3LevelState {
    /// Every active BSP's single probes, one table: `InstanceLighting::Probe`
    /// indexes it.
    pub probes: Vec<ProbeLighting>,
    /// Per active BSP index, where its probes start in [`Self::probes`].
    pub probe_bases: Vec<(u8, u32)>,
    /// Per active BSP index, its per-pixel lightmap.
    pub lightmaps: Vec<(u8, PerPixelLightmap)>,
    pub skies: Vec<SkyLight>,
    pub atmosphere: Option<LevelAtmosphere>,
    /// Each skya setting alone (`use custom setting`), by index.
    pub custom_fog: Vec<AtmosphereConstants>,
    pub camera_fx: CameraFxSources,
    /// Per active BSP index, per cluster: its skya setting (E-H's
    /// `get_atmosphere_setting`) and its camera fx palette entry.
    pub clusters: Vec<(u8, ClusterSelections)>,
    /// Each active BSP's cubemap bitmap (B-7's), for the dynamic cubemaps.
    pub cubemaps: Halo3Cubemaps,
    /// Where the cubemaps are read from (`None`: the default cube's
    /// stand-in, a white cube).
    pub source: Option<LevelSource>,
    view: RwLock<Halo3ViewGlobals>,
    /// The view's simple lights, kept apart from [`Self::view`]'s other
    /// values, which `update_view` replaces: the rig sets them for each view
    /// it draws ([`Self::set_simple_lights`]).
    simple_lights: RwLock<blam_sim::render::render_lights::SimpleLightRows>,
    /// The level view's last camera view.
    frame_view: RwLock<Option<View>>,
    /// The root objects the view's visibility collection keeps for the
    /// shadow pass (`shadows::halo3_shadow_collection`), set with each walk;
    /// `None`: every caster in the frustum (every cluster shown).
    shadow_collection: RwLock<Option<Arc<[u32]>>>,
    /// The level view's moment, seconds (`f32` bits): what per-view stages
    /// made from the state animate by (the expensive lights' colour
    /// functions). 0 in a still.
    frame_time: AtomicU32,
    /// `compute_cluster_weights`' fast path: a multiplayer scenario with at
    /// most one `atmosphere` palette entry weighs the camera's cluster alone.
    pub single_cluster_atmosphere: bool,
    /// The console's `ssao_enable` the view's camera fx carry (MCC: off).
    pub ssao_console: SsaoConsole,
    /// A debug switch: every render method drawn unfogged, as `don't fog
    /// me` draws ([`Self::fog_constants`]); the atmosphere gates' control.
    fog_disabled: std::sync::atomic::AtomicBool,
    /// An auto level's exposure meter (`camera_fx::ExposureMeter`), made by
    /// the first measurement or [`Self::settle_exposure`]; `None`: the view
    /// holds the starting target.
    exposure: std::sync::Mutex<Option<blam_sim::render::camera_fx_settings::ExposureMeter>>,
}

impl Halo3LevelState {
    /// The frame's per-view values.
    pub fn view(&self) -> Halo3ViewGlobals {
        let mut view = self.view.read().map(|v| *v).unwrap_or_default();
        if let Ok(simple) = self.simple_lights.read() {
            view.simple_lights = *simple;
        }
        view
    }

    /// Set the root objects the view's collection keeps for the shadow pass.
    pub fn set_shadow_collection(&self, collected: Option<Arc<[u32]>>) {
        if let Ok(mut held) = self.shadow_collection.write() {
            *held = collected;
        }
    }

    /// The root objects the view's collection keeps for the shadow pass.
    pub fn shadow_collection(&self) -> Option<Arc<[u32]>> {
        self.shadow_collection.read().ok().and_then(|held| held.clone())
    }

    /// The simple lights the view's lit passes read (`simple_light_count`,
    /// `simple_lights`): the rig's pick of the lights the view draws
    /// (`Halo3Lights::for_view`'s simple ones), set for each view.
    pub fn set_simple_lights(&self, rows: blam_sim::render::render_lights::SimpleLightRows) {
        if let Ok(mut simple) = self.simple_lights.write() {
            *simple = rows;
        }
    }

    /// The atmosphere constants a render method fogging as `fog` draws
    /// with under `globals` ([`Fog`]): the view's, none, or its custom
    /// setting alone (none past the block or without a skya).
    pub fn fog_constants(&self, fog: Fog, globals: &Halo3ViewGlobals) -> AtmosphereConstants {
        if self.fog_disabled.load(Ordering::Relaxed) {
            return atmosphere::DISABLED;
        }
        match fog {
            Fog::View => globals.atmosphere,
            Fog::Off => atmosphere::DISABLED,
            Fog::Custom(index) => usize::try_from(index).ok().and_then(|i| self.custom_fog.get(i).copied()).unwrap_or(atmosphere::DISABLED),
        }
    }

    /// The metered exposure the view holds, stops, once metered.
    pub fn metered_exposure(&self) -> Option<f32> {
        self.exposure.lock().ok().and_then(|m| m.as_ref().map(|m| m.exposure))
    }

    /// The CPU scene can survive a lost device. Its previous history
    /// and convergence flag belong to the old exposure surfaces.
    pub(super) fn reset_exposure_meter(&self) {
        if let Ok(mut meter) = self.exposure.lock() {
            *meter = None;
        }
    }

    /// Hold `stops` in the view's camera fx as the metered exposure (an
    /// auto level's only: a fixed one keeps its target).
    fn hold_metered(&self, stops: f32) {
        if let Ok(mut view) = self.view.write()
            && view.camera_fx.exposure.auto
        {
            view.camera_fx.metered = Some(stops);
        }
    }

    /// A live view's exposure update, once a frame: one meter update for
    /// each exposure surface read back since the last frame (`measured`,
    /// oldest first; `ExposureMeter::step`), none when none came back.
    /// Nothing for a fixed level.
    /// Before the view is first shown: [`ExposureMeter::snap`](blam_sim::render::camera_fx_settings::ExposureMeter::snap) instead of
    /// the game's adaptation. Returns whether the view may show (a fixed
    /// level always may).
    pub fn snap_exposure(&self, measured: &[f32]) -> bool {
        let exposure = self.view().camera_fx.exposure;
        if !exposure.auto {
            return true;
        }
        let Ok(mut meter) = self.exposure.lock() else { return true };
        let meter = meter.get_or_insert_with(Default::default);
        meter.snap(&exposure, measured);
        let (stops, settled) = (meter.exposure, meter.settled);
        self.hold_metered(stops);
        settled
    }

    pub fn meter_exposure(&self, measured: &[f32]) {
        let exposure = self.view().camera_fx.exposure;
        if !exposure.auto {
            return;
        }
        let Ok(mut meter) = self.exposure.lock() else { return };
        let meter = meter.get_or_insert_with(Default::default);
        meter.step(&exposure, measured);
        let stops = meter.exposure;
        self.hold_metered(stops);
    }

    /// Settle an auto level's exposure for a still view
    /// (`ExposureMeter::settle`): `measure(e)` draws the view at `e` stops
    /// and reads its exposure surface. Returns the settled stops; `None`
    /// for a fixed level (nothing metered).
    #[cfg(any(test, feature = "test-support"))]
    pub fn settle_exposure(&self, mut measure: impl FnMut(f32) -> Option<f32>) -> Option<f32> {
        let exposure = self.view().camera_fx.exposure;
        if !exposure.auto {
            return None;
        }
        let mut meter = self.exposure.lock().ok()?.take().unwrap_or_default();
        let settled = meter.settle(&exposure, |e| {
            self.hold_metered(e);
            measure(e)
        });
        self.hold_metered(settled);
        if let Ok(mut held) = self.exposure.lock() {
            *held = Some(meter);
        }
        Some(settled)
    }

    /// Draw every render method unfogged (`true`) or as its flags say
    /// (`false`, the game): [`Self::fog_constants`]' debug switch.
    pub fn set_fog_disabled(&self, disabled: bool) {
        self.fog_disabled.store(disabled, Ordering::Relaxed);
    }

    /// The level view's last camera view: what per-view stages (object
    /// shadows, expensive lights) are made from when the frame is built.
    pub fn frame_view(&self) -> Option<View> {
        self.frame_view.read().ok().and_then(|v| *v)
    }

    /// The level view's moment, seconds ([`Self::set_frame_time`]).
    pub fn frame_time(&self) -> f32 {
        f32::from_bits(self.frame_time.load(Ordering::Relaxed))
    }

    /// Set [`Self::frame_time`] (the level view's clock,
    /// `debug_frame::advance_level`).
    pub fn set_frame_time(&self, seconds: f32) {
        self.frame_time.store(seconds.to_bits(), Ordering::Relaxed);
    }

    /// Set [`Self::frame_view`].
    pub fn set_frame_view(&self, view: View) {
        if let Ok(mut held) = self.frame_view.write() {
            *held = Some(view);
        }
        // The SSAO and lightshaft constants follow the view (W4).
        if let Ok(mut globals) = self.view.write() {
            globals.camera_fx = globals.camera_fx.with_view(&view);
        }
    }

    /// The dynamic cubemap `instance` binds as `dynamic_environment_map_0/1`
    /// (`render_method_submit_dynamic_cubemap`, B-7's `Halo3Cubemaps::resolve`):
    /// image `instance.cubemap` of its cluster's BSP's cubemap bitmap, else
    /// the default cube. Clamp, trilinear.
    pub fn dynamic_cubemap(&self, instance: &Instance) -> MaterialTexture {
        let choice = match instance.cluster {
            Some((bsp, _)) => self.cubemaps.resolve(bsp, instance.cubemap),
            None => CubemapChoice::Default,
        };
        let Some(source) = &self.source else {
            return constant_texture(InterfaceTextureKind::Cube, [255; 4]);
        };
        MaterialTexture {
            key: crate::cubemaps::cubemap::cubemap_texture_key(&source.tags_root, &choice),
            sampler: cubemap_sampler(),
            source: Arc::new(CubemapSource {
                tags_root: source.tags_root.clone(),
                game: source.game,
                definitions_root: source.definitions_root.clone(),
                choice,
            }),
        }
    }

    /// `Self::view_for` with the eye at `eye`: the atmosphere blends the
    /// clusters around it (`compute_cluster_weights`' blended path,
    /// `atmosphere::clusters_around`), unless the fast path holds; without
    /// an eye, the camera's cluster alone.
    pub fn view_at(&self, level: &Level, camera: Option<ClusterReference>, visible: &[ClusterReference], eye: Option<[f32; 3]>) -> Halo3ViewGlobals {
        let selections = camera.and_then(|c| self.clusters.iter().find(|(bsp, _)| *bsp == c.bsp).map(|(_, s)| (s, usize::from(c.cluster))));
        let sun = camera_bsp_sun(level, &self.skies, camera.map(|c| c.bsp));
        let atmosphere = match (&self.atmosphere, camera) {
            (Some(atmosphere), Some(start)) => {
                let clusters = self.atmosphere_clusters(level, atmosphere, start, eye);
                let weights = atmosphere::cluster_weights(atmosphere, &clusters);
                if weights.iter().all(|&w| w <= 0.0) {
                    // `get_atmosphere_setting` NULL everywhere: no setting.
                    atmosphere::DISABLED
                } else {
                    atmosphere::atmosphere_constants(&atmosphere::accumulate(atmosphere, &weights, sun))
                }
            }
            _ => atmosphere::DISABLED,
        };
        let palette = selections
            .and_then(|(s, c)| s.camera_fx.get(c).copied().flatten())
            .and_then(|p| self.camera_fx.palette.get(usize::from(p)));
        let mut camera_fx = camera_fx_values(
            palette.and_then(|(_, layer)| layer.as_ref()),
            self.camera_fx.scenario.as_ref(),
            self.camera_fx.default.as_ref(),
            palette.map(|(o, _)| o),
        );
        camera_fx.ssao_console = self.ssao_console;
        if camera_fx.exposure.auto {
            camera_fx.metered = self.metered_exposure();
        }
        if let Some(view) = self.frame_view() {
            camera_fx = camera_fx.with_view(&view);
        }
        let sky = visible_sky(level, visible);
        let default_lighting =
            sky.and_then(|s| self.skies.get(usize::from(s))).map_or_else(ProbeLighting::engine_default, SkyLight::default_lighting);
        Halo3ViewGlobals {
            camera_fx,
            atmosphere,
            default_lighting,
            sun: sun.unwrap_or(([1.0; 3], [0.0, 0.0, -1.0])),
            sky,
            cluster: camera,
            reach_exposure: false,
            simple_lights: blam_sim::render::render_lights::SimpleLightRows::default(),
        }
    }

    /// Each cluster the view's atmosphere weighs, as `(its setting, its
    /// distance)`: `get_atmosphere_setting` per cluster (E-H's selections).
    fn atmosphere_clusters(&self, level: &Level, atmosphere: &LevelAtmosphere, start: ClusterReference, eye: Option<[f32; 3]>) -> Vec<(Option<usize>, f32)> {
        let setting = |c: ClusterReference| {
            self.clusters
                .iter()
                .find(|(bsp, _)| *bsp == c.bsp)
                .and_then(|(_, s)| s.atmosphere.get(usize::from(c.cluster)).copied().flatten())
                .map(usize::from)
        };
        match eye.filter(|_| !self.single_cluster_atmosphere) {
            Some(eye) => atmosphere::clusters_around(&level.portals, start, eye, atmosphere.search_radius)
                .into_iter()
                .map(|(c, d)| (setting(c), d))
                .collect(),
            None => vec![(setting(start), 0.0)],
        }
    }

    /// Replace the view's camera fx (an ODST level's, which reads the vision
    /// overlay and drops the palette's bloom override: `odst_view_camera_fx`).
    /// Answer `g_exposure` by Reach's rule ([`Halo3ViewGlobals::reach_exposure`]).
    pub fn set_reach_exposure(&self) {
        if let Ok(mut view) = self.view.write() {
            view.reach_exposure = true;
        }
    }

    pub fn set_camera_fx(&self, values: CameraFxValues) {
        if let Ok(mut view) = self.view.write() {
            view.camera_fx = values;
        }
    }

    /// Update the per-view values with the eye's position ([`Self::view_at`]).
    pub fn update_view_at(&self, level: &Level, camera: Option<ClusterReference>, visible: &[ClusterReference], eye: Option<[f32; 3]>) {
        let values = self.view_at(level, camera, visible, eye);
        if let Ok(mut view) = self.view.write() {
            *view = Halo3ViewGlobals { reach_exposure: view.reach_exposure, ..values };
        }
    }

    fn lightmap(&self, bsp: u8) -> Option<&PerPixelLightmap> {
        self.lightmaps.iter().find(|(b, _)| *b == bsp).map(|(_, l)| l)
    }
}

// ---------------------------------------------------------------------------
// Textures

/// A 1×1 texture of one colour, of any kind.
struct ConstantTexture {
    kind: TextureKind,
    rgba: [u8; 4],
}

impl TextureSource for ConstantTexture {
    fn load(&self) -> Result<OwnedTexture, String> {
        let layers = self.kind.layers() as usize;
        Ok(OwnedTexture::Raw {
            format: wgpu::TextureFormat::Rgba8Unorm,
            kind: self.kind,
            width: 1,
            height: 1,
            mips: 1,
            order: SubresourceOrder::ChainMajor,
            bytes: self.rgba.repeat(layers),
        })
    }
}

/// The renderer's kind for an interface texture kind (an array or volume
/// of one layer).
pub fn texture_kind(kind: InterfaceTextureKind) -> TextureKind {
    match kind {
        InterfaceTextureKind::D2 => TextureKind::D2,
        InterfaceTextureKind::D2Array => TextureKind::D2Array(1),
        InterfaceTextureKind::Cube => TextureKind::Cube,
        InterfaceTextureKind::D3 => TextureKind::D3(1),
    }
}

/// A 1×1 texture of `rgba` and `kind`: what a binding nothing fills takes,
/// of the kind the interface declares (a bind group of another view
/// dimension is a validation error).
pub fn constant_texture(kind: InterfaceTextureKind, rgba: [u8; 4]) -> MaterialTexture {
    let kind = texture_kind(kind);
    let name = format!("halo3:constant:{kind:?}:{:02x}{:02x}{:02x}{:02x}", rgba[0], rgba[1], rgba[2], rgba[3]);
    MaterialTexture {
        key: TextureKey::new(&name, 0),
        sampler: SamplerState::wrap(),
        source: Arc::new(ConstantTexture { kind, rgba }),
    }
}

/// Whether the hardware decodes a bitmap image's colour as sRGB
/// (`c_rasterizer_texture_ref::allocate_placement`, Ares
/// `rasterizer_textures_cache.cpp`): the xRGB and sRGB curves do, an unknown
/// curve takes the format's default, and every other curve reads linear.
/// The alpha is never sRGB. Every bitmap image takes it, a cube map (the
/// dynamic cubemaps) as much as a 2D map.
pub fn curve_reads_srgb(curve: BitmapCurve, format: blam_tags::bitmap::BitmapFormat) -> bool {
    match curve {
        BitmapCurve::Unknown => format.is_default_srgb(),
        curve => matches!(curve, BitmapCurve::XrgbGamma2 | BitmapCurve::Srgb),
    }
}

/// Every (bitmap path, its image's kind, the binding's kind) a
/// [`BitmapSource`] answered with zero ([`MISMATCH_RGBA`]), in this process.
static KIND_MISMATCHES: std::sync::Mutex<std::collections::BTreeSet<(String, String, String)>> = std::sync::Mutex::new(std::collections::BTreeSet::new());

/// One mismatch, reported the first time it is seen.
fn report_kind_mismatch(path: &str, stored: TextureKind, bound: InterfaceTextureKind) {
    let entry = (path.to_owned(), format!("{stored:?}"), format!("{bound:?}"));
    let fresh = KIND_MISMATCHES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(entry);
    if fresh {
        eprintln!("warning: bitmap {path} is a {stored:?} image bound as {bound:?}; reads zero");
    }
}

/// What a binding of a bitmap image of another kind than the shader
/// declares reads: zero in every channel (black, alpha 0). The game binds
/// the image's view unchanged: `render_method_submit_set_texture` →
/// `c_rasterizer::set_sampler_texture` stores the texture's SRV for the slot
/// with no kind check and no default substitution (MCC halo3.dll
/// 0x18028827C → 0x180278714, flushed by `PSSetShaderResources` in
/// 0x1802792EC; ODST atlas_tag_test 0x14090DF20, the SRV from
/// 0x140970B40); only a missing bitmap takes a default texture. A
/// Texture2D view in a TextureCube slot (ODST `hub_panels`'
/// `environment_map` = the 2D `d_metal_hub_detail`, `env_map_per_pixel`)
/// is a view-dimension mismatch D3D11 defines no result for (the debug
/// layer calls it invalid); it is read as an empty slot reads, 0 in every
/// component (D3D11.3 functional spec, `sample_d`: "Fetching from an input
/// slot that has nothing bound to it returns 0") [inferred: the hardware's
/// reading of a mismatched view; DXVK binds a zero view for it]. White made
/// such an environment map glow.
pub const MISMATCH_RGBA: [u8; 4] = [0; 4];

pub(crate) fn mismatched_bitmap(path: &str, stored: TextureKind, bound: InterfaceTextureKind) -> Result<OwnedTexture, String> {
    report_kind_mismatch(path, stored, bound);
    ConstantTexture { kind: texture_kind(bound), rgba: MISMATCH_RGBA }.load()
}

/// The [`BitmapSource`] kind mismatches seen so far: (path, the image's
/// kind, the binding's kind).
#[cfg(test)]
pub fn kind_mismatches() -> Vec<(String, String, String)> {
    KIND_MISMATCHES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).iter().cloned().collect()
}

/// A test's control: a 2D image bound where the shader reads an array
/// answered with white, as [`BitmapSource`] did before it went up as a
/// one-layer array (Halo 4's per-vertex AO read sun 1), on this thread only
/// (a cache without decode workers loads on its caller's thread).
pub mod bitmap_control {
    #[cfg(any(test, feature = "test-support"))]
    thread_local! {
        static WHITE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Whether this thread's 2D-as-array bindings load white.
    pub fn white_2d_as_array() -> bool {
        #[cfg(any(test, feature = "test-support"))]
        return WHITE.with(std::cell::Cell::get);
        #[cfg(not(any(test, feature = "test-support")))]
        false
    }

    /// Load (`true`) or stop loading (`false`) this thread's 2D-as-array
    /// bindings white.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_white_2d_as_array(white: bool) {
        WHITE.with(|cell| cell.set(white));
    }
}

/// An image of a bitmap tag as stored, read from `source` whenever the
/// texture cache needs it: BC formats upload as they are, sRGB by the
/// bitmap's curve (`c_rasterizer_texture_ref::allocate`: xRGB and sRGB
/// curves; an unknown curve the format's default). A 2D image bound where
/// the shader reads an array goes up as a one-layer array (the game binds
/// the resource; the shader's `Load(int4(x, y, 0, 0))` reads slice 0:
/// Halo 4's per-vertex AO bitmap); a cube image bound as 2D reads its
/// face 0 (+X, D3D's slice 0). An image of any other kind than the
/// binding's comes back as a zero texture of the binding's kind
/// ([`MISMATCH_RGBA`]), and is reported once (`kind_mismatches`).
pub struct BitmapSource {
    pub source: TagSource,
    pub path: String,
    pub image: i16,
    pub kind: InterfaceTextureKind,
}

impl BitmapSource {
    pub fn texture(self, sampler: SamplerState) -> MaterialTexture {
        // Keyed by the tags it is read from as well as its path: one cache
        // serves every kit open (Halo 3 and ODST share paths).
        let key = TextureKey::in_source(self.source.root_path(), &format!("{}:{:?}", self.path, self.kind), self.image.max(0) as u32);
        MaterialTexture { key, sampler, source: Arc::new(self) }
    }
}

impl TextureSource for BitmapSource {
    fn load(&self) -> Result<OwnedTexture, String> {
        // Read once for every image of the bitmap a burst decodes (TAG-LOAD W1).
        let tag = crate::cache::texture_cache_burst_tags::bitmap_tag(&self.source, &self.path)?;
        let bitmap = blam_tags::bitmap::Bitmap::new(&tag).map_err(|e| format!("{}: {e}", self.path))?;
        // `render_method_submit`: an index past the last image takes the last.
        let count = (0..).take_while(|i| bitmap.image(*i).is_some()).count();
        let index = (self.image.max(0) as usize).min(count.saturating_sub(1));
        let image = bitmap.image(index).ok_or_else(|| format!("{}: no image {index}", self.path))?;
        let curve = image.curve();
        let stored = blam_sim::bitmaps::bitmap_stored::stored_bitmap(&tag, index).map_err(|e| format!("{}: {e}", self.path))?;
        let kind = match stored.kind {
            BitmapType::TwoDimensional => TextureKind::D2,
            BitmapType::CubeMap => TextureKind::Cube,
            BitmapType::Array => TextureKind::D2Array(stored.depth.max(1)),
            BitmapType::ThreeDimensional => TextureKind::D3(stored.depth.max(1)),
        };
        let kind = match (self.kind, kind) {
            (InterfaceTextureKind::D2Array, TextureKind::D2) if !bitmap_control::white_2d_as_array() => TextureKind::D2Array(1),
            (_, kind) => kind,
        };
        // A cube image bound where the shader reads a 2D texture (Halo 3's
        // `env_map_from_flat_texture` `flat_environment_map` given a level's
        // cubemaps, lockout's `metal_pipes`): the game binds the cube's view
        // unchanged (`render_method_submit_set_texture` → the slot's SRV,
        // `PSSetShaderResources`, halo3.dll 0x18028827C / 0x1802792EC). D3D
        // lays a cube out as six array slices, +X first; a 2D fetch reads
        // slice 0, face +X (stored slot 0) with its mip chain [inferred:
        // the hardware's reading of a mismatched view].
        if self.kind == InterfaceTextureKind::D2 && kind == TextureKind::Cube {
            let mips = stored.mips.max(1);
            let mut face = Vec::new();
            for level in 0..mips {
                let at = blam_tags::bitmap::subresource_offset(stored.format, stored.width, stored.height, mips, 6, stored.order, 0, level) as usize;
                let size = stored.format.level_bytes(blam_tags::bitmap::format::mip_extent(stored.width, level), blam_tags::bitmap::format::mip_extent(stored.height, level)) as usize;
                face.extend_from_slice(stored.bytes.get(at..at + size).ok_or_else(|| format!("{}: cube face 0 level {level} past the data", self.path))?);
            }
            return Ok(OwnedTexture::Bitmap {
                format: stored.format,
                kind: TextureKind::D2,
                width: stored.width,
                height: stored.height,
                mips,
                srgb: curve_reads_srgb(curve, stored.format),
                order: SubresourceOrder::ChainMajor,
                bytes: face,
            });
        }
        let wanted = matches!(
            (self.kind, kind),
            (InterfaceTextureKind::D2, TextureKind::D2)
                | (InterfaceTextureKind::Cube, TextureKind::Cube)
                | (InterfaceTextureKind::D2Array, TextureKind::D2Array(_))
                | (InterfaceTextureKind::D3, TextureKind::D3(_))
        );
        if !wanted {
            // The H4 AO test's control keeps the old white answer.
            if bitmap_control::white_2d_as_array() {
                report_kind_mismatch(&self.path, kind, self.kind);
                return ConstantTexture { kind: texture_kind(self.kind), rgba: [255; 4] }.load();
            }
            return mismatched_bitmap(&self.path, kind, self.kind);
        }
        let srgb = curve_reads_srgb(curve, stored.format);
        Ok(OwnedTexture::Bitmap {
            format: stored.format,
            kind,
            width: stored.width,
            height: stored.height,
            mips: stored.mips.max(1),
            srgb,
            order: stored.order,
            bytes: stored.bytes,
        })
    }
}

fn address(mode: BitmapAddressMode) -> wgpu::AddressMode {
    match mode {
        BitmapAddressMode::Wrap => wgpu::AddressMode::Repeat,
        BitmapAddressMode::Clamp => wgpu::AddressMode::ClampToEdge,
        BitmapAddressMode::Mirror | BitmapAddressMode::MirrorOnce | BitmapAddressMode::MirrorOnceBorder => {
            wgpu::AddressMode::MirrorRepeat
        }
        BitmapAddressMode::BlackBorder => wgpu::AddressMode::ClampToBorder,
    }
}

/// A filter mode as [`mcc_sampler_filter`](blam_sim::bitmaps::bitmap_images::mcc_sampler_filter)
/// leaves it (point, bilinear, trilinear, anisotropic 2, 3 or 4), as the
/// materials' `baked_sampler` maps it.
fn filter(mode: BitmapFilterMode) -> (Filter, u16) {
    match mode {
        BitmapFilterMode::Point | BitmapFilterMode::ComparisonPoint => (Filter::Point, 1),
        BitmapFilterMode::Bilinear | BitmapFilterMode::ComparisonBilinear | BitmapFilterMode::LightprobeTextureArray => (Filter::Bilinear, 1),
        BitmapFilterMode::Anisotropic2Expensive => (Filter::Anisotropic, 2),
        BitmapFilterMode::Anisotropic3Expensive => (Filter::Anisotropic, 3),
        BitmapFilterMode::Anisotropic4Expensive => (Filter::Anisotropic, 4),
        _ => (Filter::Trilinear, 1),
    }
}

/// The bitmap the engine binds for an extern texture of a structure part
/// (`gen3_extern_bitmap`'s table; the dynamic cubemaps are B-7's to choose
/// per cluster, the default cube until then).
fn extern_bitmap(name: &str) -> Option<&'static str> {
    match name {
        "cook torrance cc0236" => Some("rasterizer\\cc0236"),
        "cook torrance dd0236" => Some("rasterizer\\dd0236"),
        "cook torrance c78d78" => Some("rasterizer\\c78d78"),
        "dynamic environment map 1" | "dynamic environment map 2" => {
            Some("shaders\\default_bitmaps\\bitmaps\\default_dynamic_cube_map")
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Vertices

/// Attribute locations by semantic (`core::hlsl::wgpu`'s table).
const POSITION: u32 = 0;
const NORMAL: u32 = 1;
const TEXCOORD0: u32 = 2;
const TANGENT: u32 = 3;
const BINORMAL: u32 = 4;
const TEXCOORD1: u32 = 8;
const TEXCOORD3: u32 = 10;

/// Bytes of a [`base_layout`] vertex.
pub const BASE_STRIDE: usize = 64;
/// Bytes of a [`per_vertex_layout`] vertex.
pub const PER_VERTEX_STRIDE: usize = 144;

fn attribute(location: u32, format: VertexFormat, offset: u32) -> VertexAttribute {
    VertexAttribute { location, format, offset }
}

/// The structure's vertex, decompressed: position, normal, texcoord,
/// tangent, binormal (the `world`/`rigid` inputs) and the lightmap texcoord
/// (`TEXCOORD1`, the per-pixel lighting stream).
pub fn base_layout() -> VertexLayout {
    VertexLayout {
        stride: BASE_STRIDE as u32,
        attributes: vec![
            attribute(POSITION, VertexFormat::Float32x3, 0),
            attribute(NORMAL, VertexFormat::Float32x3, 12),
            attribute(TEXCOORD0, VertexFormat::Float32x2, 24),
            attribute(TANGENT, VertexFormat::Float32x3, 32),
            attribute(BINORMAL, VertexFormat::Float32x3, 44),
            attribute(TEXCOORD1, VertexFormat::Float32x2, 56),
        ],
    }
}

/// [`base_layout`] and the per-vertex lighting stream (`TEXCOORD3..7`).
pub fn per_vertex_layout() -> VertexLayout {
    let mut layout = base_layout();
    layout.stride = PER_VERTEX_STRIDE as u32;
    for k in 0..5 {
        layout.attributes.push(attribute(TEXCOORD3 + k, VertexFormat::Float32x4, 64 + 16 * k));
    }
    layout
}

/// The semantics a layout feeds.
fn layout_semantics(layout: &VertexLayout) -> Vec<&'static str> {
    const NAMES: [(u32, &str); 11] = [
        (POSITION, "POSITION0"),
        (NORMAL, "NORMAL0"),
        (TEXCOORD0, "TEXCOORD0"),
        (TANGENT, "TANGENT0"),
        (BINORMAL, "BINORMAL0"),
        (TEXCOORD1, "TEXCOORD1"),
        (TEXCOORD3, "TEXCOORD3"),
        (TEXCOORD3 + 1, "TEXCOORD4"),
        (TEXCOORD3 + 2, "TEXCOORD5"),
        (TEXCOORD3 + 3, "TEXCOORD6"),
        (TEXCOORD3 + 4, "TEXCOORD7"),
    ];
    layout.attributes.iter().filter_map(|a| NAMES.iter().find(|(l, _)| *l == a.location).map(|(_, n)| *n)).collect()
}

/// A mesh's vertices as [`base_layout`] records (or [`per_vertex_layout`]
/// with `per_vertex`): the lightmap texcoords from `uvs` where given (a
/// per-pixel instance's own, `per_instance_lightmap_texcoords`), else the
/// mesh's; `per_vertex` the block and its first vertex.
pub fn vertex_records(
    mesh: &blam_sim::geometry::geometry_definitions::LevelMesh,
    uvs: Option<&[RealPoint2d]>,
    per_vertex: Option<(&PerVertexBlock, usize)>,
) -> Vec<u8> {
    let stride = if per_vertex.is_some() { PER_VERTEX_STRIDE } else { BASE_STRIDE };
    let mut bytes = Vec::with_capacity(mesh.vertices.len() * stride);
    for (i, v) in mesh.vertices.iter().enumerate() {
        let uv = uvs.and_then(|u| u.get(i)).copied().unwrap_or(v.lightmap_texcoord);
        for x in [
            v.position.x,
            v.position.y,
            v.position.z,
            v.normal.i,
            v.normal.j,
            v.normal.k,
            v.texcoord.x,
            v.texcoord.y,
            v.tangent.i,
            v.tangent.j,
            v.tangent.k,
            v.binormal.i,
            v.binormal.j,
            v.binormal.k,
            uv.x,
            uv.y,
        ] {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        if let Some((block, first)) = per_vertex {
            let values = blam_sim::render::lighting_interface::per_vertex_attributes(block, first + i).unwrap_or([[0.5, 0.5, 0.5, 0.5]; 5]);
            for x in values.iter().flatten() {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    bytes
}

// ---------------------------------------------------------------------------
// Materials

/// How a render method fogs (`render_method.shader flags`, D.3.4): before
/// every entry but `albedo` and `shadow_generate`,
/// `render_method_submit_volatile_per_shader` (Ares
/// `render_method_submit.cpp:1818-1834`; MCC `0x18028A3F0`, the same three
/// branches on `flags & 2`, `flags & 1`) sets the atmosphere constants of
/// every render method alike: structure, objects and the sky object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Fog {
    /// `restore_default_atmosphere_constants`: the view's blend.
    #[default]
    View,
    /// `don't fog me`: `disable_atmosphere`.
    Off,
    /// `use custom setting`: `set_atmosphere_constants_by_index(Custom fog
    /// setting index)`, that setting alone (riverworld's sky: setting 1,
    /// `haze_skydome`). Tested before `don't fog me`, as the game does.
    Custom(i32),
}

impl Fog {
    /// `method`'s fog from its `shader flags`.
    pub fn of(method: &RenderMethod) -> Self {
        if method.flags.contains(GlobalRenderMethodFlags::UseCustomSetting) {
            Fog::Custom(method.custom_fog_setting_index)
        } else if method.flags.contains(GlobalRenderMethodFlags::DontFogMe) {
            Fog::Off
        } else {
            Fog::View
        }
    }
}

/// One pass of a material, with what it binds.
#[derive(Debug, Clone)]
struct MaterialPass {
    pass: PassRef,
    textures: Vec<MaterialTexture>,
    block: LevelBlock,
    /// The positions in `textures` of the dynamic cubemaps, which each draw
    /// takes from its instance ([`Halo3LevelState::dynamic_cubemap`]).
    dynamic: Vec<usize>,
    /// The textures the method's image choices pick per draw.
    framed: Vec<FramedBinding>,
    fade_depth: Vec<usize>,
    stages: Vec<ShaderStage>,
}

#[derive(Debug, Clone, Copy)]
enum LevelUniform {
    Material,
    Nodes,
    Probe,
    Fog(usize),
    Global,
}

/// The method's fixed constants in the linked pass's layout. The native
/// submit separates method setup from volatile per-shader and per-node
/// constants (`render_method_submit.cpp:1818–1834` for fog,
/// `render_mesh_submit_rigid_matrix` for Nodes). Copy the baked bytes and
/// write only the slots that still need the draw's inputs.
#[derive(Debug, Clone, Default)]
struct LevelBlock {
    baked: Vec<u8>,
    live: Vec<(usize, LevelUniform)>,
}

impl LevelBlock {
    fn new(interface: &WgpuInterface, method: &Method, lightmap: Option<&PerPixelLightmap>) -> Self {
        let Some(block) = &interface.block else { return Self::default() };
        let mut plan = Self { baked: vec![0; block.size.max(16) as usize], live: Vec::new() };
        for (index, member) in block.members.iter().enumerate() {
            let name = member.name.as_str();
            #[cfg(test)]
            if let Some(value) = param_override(name) {
                write_member(&mut plan.baked, member, &value);
                continue;
            }
            let input = if name.ends_with(LOD_BIAS_SUFFIX)
                || name == crate::render_methods::render_method_submit_reach::TREE_ANIMATION_COEFF
                || method.animations.iter().any(|a| a.uniform == name)
            {
                LevelUniform::Material
            } else if let Some(value) = method.params.get(name) {
                write_member(&mut plan.baked, member, value);
                continue;
            } else if let Some(suffix) = name.strip_prefix("p_lightmap_compress_constant_") {
                if let Some(value) = lightmap_compression(suffix, lightmap) {
                    write_member(&mut plan.baked, member, &value);
                }
                continue;
            } else if name == "Nodes" {
                LevelUniform::Nodes
            } else if name.contains("lighting_constant_") || name.starts_with("k_ps_dominant_light") {
                LevelUniform::Probe
            } else if let Some(suffix) = name.strip_prefix("v_atmosphere_constant_") {
                let Some(index) = atmosphere_index(suffix) else { continue };
                LevelUniform::Fog(index)
            } else {
                LevelUniform::Global
            };
            plan.live.push((index, input));
        }
        plan
    }

    fn write(&self, interface: &WgpuInterface, values: &MethodValues<'_>, draw: &DrawContext<'_>, globals: &Halo3ViewGlobals) -> Vec<u8> {
        let mut bytes = self.baked.clone();
        let Some(block) = &interface.block else { return bytes };
        let placement = std::cell::OnceCell::new();
        let instance = || placement.get_or_init(|| draw.scene.instance_now(draw.instance)).as_deref();
        let probe = std::cell::OnceCell::new();
        let atmosphere = std::cell::OnceCell::new();
        for &(index, input) in &self.live {
            let member = &block.members[index];
            let value = match input {
                LevelUniform::Material => values.value(&member.name, None, draw.view, globals),
                LevelUniform::Nodes => {
                    let transform = instance().map_or(&blam_tags::math::matrix_math::IDENTITY_TRANSFORM, |i| &i.transform);
                    write_rows(&mut bytes, member, &node_rows(transform));
                    continue;
                }
                LevelUniform::Probe => {
                    let lighting = *probe.get_or_init(|| values.probe(instance(), globals));
                    if let Some(row) = probe_row(&member.name, lighting) {
                        write_rows(&mut bytes, member, std::slice::from_ref(row));
                    }
                    continue;
                }
                LevelUniform::Fog(index) => {
                    let fog = atmosphere.get_or_init(|| values.state.fog_constants(values.fog, globals));
                    if let Some(row) = fog.get(index) {
                        write_rows(&mut bytes, member, std::slice::from_ref(row));
                    }
                    continue;
                }
                LevelUniform::Global => match member.name.as_str() {
                    "View_Projection" => {
                        write_rows(&mut bytes, member, &halo3_view_projection(draw.view));
                        continue;
                    }
                    "simple_lights" | "v_simple_lights" => {
                        write_rows(&mut bytes, member, &globals.simple_lights.rows);
                        continue;
                    }
                    name => halo3_global(name, draw.view, globals),
                },
            };
            if let Some(value) = value {
                write_member(&mut bytes, member, &value);
            }
        }
        bytes
    }
}

/// `textures` with each dynamic cubemap (positions `dynamic`) replaced by
/// the one `draw`'s instance binds.
fn draw_cubemaps(textures: &[MaterialTexture], dynamic: &[usize], state: &Halo3LevelState, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
    let mut out = textures.to_vec();
    if let Some(instance) = draw.scene.instances.get(draw.instance as usize) {
        for &i in dynamic {
            if let Some(slot) = out.get_mut(i) {
                *slot = state.dynamic_cubemap(instance);
            }
        }
    }
    out
}

/// A structure part's material: a render method, its BSP, and the lighting
/// its parts draw with.
pub struct Halo3LevelMaterial {
    pub lighting: Halo3Lighting,
    pub bsp: u8,
    pub transparent: bool,
    vertex: VertexKind,
    passes: HashMap<(&'static str, VertexKind), MaterialPass>,
    params: Arc<HashMap<String, BlockValue>>,
    /// The method's parameters that run on the clock (`Method::animations`).
    animations: Arc<[Gen3Animation]>,
    /// Its image choices (`Method::frames`).
    frames: Arc<[MethodFrame]>,
    fog: Fog,
    sort_layer: SortLayer,
    state: Arc<Halo3LevelState>,
    plain: PlainMaterial,
    layout: crate::rasterizer::rasterizer_states::VertexLayoutId,
}

impl Halo3LevelMaterial {
    fn game_entry(&self, entry: EntryName) -> Option<&'static str> {
        match entry {
            ALBEDO => Some("albedo"),
            STATIC_LIGHTING | TRANSPARENT => Some(self.lighting.entry()),
            crate::render::render_lightmap_shadows::SHADOW_GENERATE => Some("shadow_generate"),
            _ => None,
        }
    }

    fn game_pass(&self, entry: EntryName, vertex: VertexKind) -> Option<&MaterialPass> {
        let name = self.game_entry(entry)?;
        // Opaque and transparent parts take their own stage.
        if (entry == TRANSPARENT) != self.transparent && entry != ALBEDO {
            return None;
        }
        if entry == ALBEDO && self.transparent {
            return None;
        }
        self.passes.get(&(name, vertex))
    }

    fn is_plain(entry: EntryName) -> bool {
        entry.0.starts_with("plain_")
    }

    fn values(&self, time: f32) -> MethodValues<'_> {
        MethodValues {
            params: &self.params,
            animations: &self.animations,
            time,
            fog: self.fog,
            bsp: Some(self.bsp),
            state: &self.state,
        }
    }
}

/// A Reach method's texture LOD biases as `resolve_method` stores them in
/// its params (`<uniform>_lod_bias` → `(mode, by height)`).
#[cfg_attr(not(test), allow(dead_code))]
fn params_lod_biases(params: &HashMap<String, BlockValue>) -> Vec<(String, LodBias)> {
    params
        .iter()
        .filter_map(|(name, value)| {
            let uniform = name.strip_suffix(LOD_BIAS_SUFFIX)?;
            let BlockValue::Floats(rows) = value else { return None };
            let row = rows.first()?;
            Some((uniform.to_owned(), LodBias { mode: row[0] as u8, by_height: row[1] != 0.0 }))
        })
        .collect()
}

/// What a game pass's block reads beyond the engine's globals: a render
/// method's own values and fog, the lightmap of its BSP, and the level's
/// probes.
struct MethodValues<'a> {
    params: &'a HashMap<String, BlockValue>,
    /// The parameters that run on the clock, and the draw's time (the
    /// scene's view time: the live view's clock, a still's moment).
    animations: &'a [Gen3Animation],
    time: f32,
    fog: Fog,
    bsp: Option<u8>,
    state: &'a Halo3LevelState,
}

impl MethodValues<'_> {
    fn probe<'a>(&'a self, instance: Option<&Instance>, globals: &'a Halo3ViewGlobals) -> &'a ProbeLighting {
        match instance.map(|i| i.lighting) {
            Some(InstanceLighting::Probe(k)) => self.state.probes.get(k as usize).unwrap_or(&globals.default_lighting),
            _ => &globals.default_lighting,
        }
    }

    fn value(&self, name: &str, instance: Option<&Instance>, view: &View, globals: &Halo3ViewGlobals) -> Option<BlockValue> {
        #[cfg(test)]
        if let Some(found) = param_override(name) {
            return Some(found);
        }
        // Looked up once (FRAME-PERF: twice a member a draw was a fifth of
        // the frame's CPU on s3d_reactor).
        let param = self.params.get(name);
        // A texture's sampler LOD bias, stored as `(mode, by height)`.
        if name.ends_with(LOD_BIAS_SUFFIX) {
            let bias = match param {
                Some(BlockValue::Floats(rows)) => rows.first().map_or(0.0, |row| LodBias { mode: row[0] as u8, by_height: row[1] != 0.0 }.at(view.size[1])),
                _ => 0.0,
            };
            return Some(BlockValue::vec4([bias, 0.0, 0.0, 0.0]));
        }
        // The foliage's `tree animation timer` extern, from the draw's time.
        if name == crate::render_methods::render_method_submit_reach::TREE_ANIMATION_COEFF {
            return Some(BlockValue::vec4([blam_sim::render::parameter_animation_gen3::halo3_tree_animation_timer(self.time), 0.0, 0.0, 0.0]));
        }
        if let Some(found) = animated(param, self.animations, name, self.time) {
            return Some(found);
        }
        if let Some(found) = param {
            return Some(found.clone());
        }
        if name == "Nodes" {
            let rows = instance.map_or_else(|| node_rows(&blam_tags::math::matrix_math::IDENTITY_TRANSFORM), |i| node_rows(&i.transform));
            return Some(BlockValue::Floats(rows.to_vec()));
        }
        if name.contains("lighting_constant_") || name.starts_with("k_ps_dominant_light") {
            return probe_value(name, self.probe(instance, globals));
        }
        if let Some(n) = name.strip_prefix("p_lightmap_compress_constant_") {
            let bsp = self.bsp.or_else(|| instance.and_then(|i| i.cluster).map(|(b, _)| b));
            return lightmap_compression(n, bsp.and_then(|b| self.state.lightmap(b)));
        }
        if name.starts_with("v_atmosphere_constant_") {
            let fogged = Halo3ViewGlobals { atmosphere: self.state.fog_constants(self.fog, globals), ..*globals };
            return halo3_global(name, view, &fogged);
        }
        halo3_global(name, view, globals)
    }
}

fn lightmap_compression(suffix: &str, lightmap: Option<&PerPixelLightmap>) -> Option<BlockValue> {
    if suffix == "using_dxt" {
        return Some(BlockValue::Int(i32::from(lightmap.is_none_or(|l| l.using_dxt))));
    }
    let rows = lightmap.map_or([[0.0; 4]; 3], |l| l.compress);
    rows.get(suffix.parse::<usize>().ok()?).copied().map(BlockValue::vec4)
}

/// A test-only probe: `BABOON_H3_PARAMS=<uniform>=<float>,...` sets those
/// uniforms on every structure draw (all four lanes), to weigh one term of
/// a material against a shot.
#[cfg(test)]
fn param_override(name: &str) -> Option<BlockValue> {
    static PARAMS: std::sync::OnceLock<Vec<(String, f32)>> = std::sync::OnceLock::new();
    let params = PARAMS.get_or_init(|| {
        std::env::var("BABOON_H3_PARAMS")
            .unwrap_or_default()
            .split(',')
            .filter_map(|kv| kv.split_once('='))
            .map(|(k, v)| (k.trim().to_owned(), v.trim().parse().expect("BABOON_H3_PARAMS: a float")))
            .collect()
    });
    params.iter().find(|(k, _)| k == name).map(|(_, v)| BlockValue::vec4([*v; 4]))
}

/// `name`'s value at `time` when one of `animations` writes it: its baked
/// value (zero without one) with each of those animations applied at `time`,
/// as `render_method_submit` updates a render method's animated parameters
/// every frame (the object view's `Halo3Material::value` does the same from
/// its own values). The level's structure and layers have no owning object,
/// so `unique_id` takes no shift. `None` when none writes it.
fn animated(base: Option<&BlockValue>, animations: &[Gen3Animation], name: &str, time: f32) -> Option<BlockValue> {
    let mut writes = animations.iter().filter(|animation| animation.uniform == name).peekable();
    writes.peek()?;
    let mut slot = match base {
        Some(BlockValue::Floats(rows)) => rows.first().copied().unwrap_or([0.0; 4]),
        _ => [0.0; 4],
    };
    for animation in writes {
        animation.apply(&mut slot, time, 0, None);
    }
    Some(BlockValue::vec4(slot))
}

impl MaterialPasses for Halo3LevelMaterial {
    fn animated_images(&self, visit: &mut dyn FnMut(MaterialTexture, InterfaceTextureKind)) {
        for pass in self.passes.values() {
            visit_framed(pass.pass.interface.as_deref(), &pass.framed, visit);
        }
    }

    fn lod_biases(&self) -> Vec<(String, blam_sim::bitmaps::bitmap_images::LodBias)> {
        params_lod_biases(&self.params)
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        if Self::is_plain(entry) {
            // The debug colourings, on this material's vertices.
            return self.plain.pass(entry, vertex).map(|pass| PassRef { layout: self.layout, ..pass });
        }
        self.game_pass(entry, vertex).map(|p| p.pass.clone())
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if Self::is_plain(entry) {
            return self.plain.textures(entry);
        }
        // A material draws on one vertex type.
        [VertexKind::World, VertexKind::Rigid, VertexKind::Skinned]
            .into_iter()
            .find_map(|vertex| self.game_pass(entry, vertex))
            .map(|p| p.textures.clone())
            .unwrap_or_default()
    }

    fn uniforms(&self, entry: EntryName) -> Vec<u8> {
        if Self::is_plain(entry) { self.plain.uniforms(entry) } else { Vec::new() }
    }

    fn shares_stage_bindings(&self, entry: EntryName) -> bool {
        // The pipeline is fixed by the material's entry and vertex kind.
        // The image choice's time and the soft fade's view/depth are fixed
        // within a stage; only a dynamic cubemap can vary by instance.
        !crate::render::render::frame_caches_off("campaign_level_h3")
            && self.game_pass(entry, self.vertex).is_some_and(|pass| pass.dynamic.is_empty())
    }

    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        if Self::is_plain(entry) {
            return None;
        }
        let interface = draw.pass.interface.as_deref()?;
        let globals = self.state.view();
        // `BABOON_H3_LIGHTS_DEBUG=1`: once per process, a lit pass's block
        // members that name lights, and the view's simple light count.
        #[cfg(test)]
        if std::env::var_os("BABOON_H3_LIGHTS_DEBUG").is_some() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            if entry == STATIC_LIGHTING {
                ONCE.call_once(|| {
                    let names: Vec<&str> = interface.block.iter().flat_map(|b| b.members.iter()).map(|m| m.name.as_str()).filter(|n| n.contains("light")).collect();
                    eprintln!("H3 lit pass light members {names:?}; view simple lights {}", globals.simple_lights.count);
                });
            }
        }
        let values = self.values(draw.scene.constants.view.time);
        if !crate::render::render::frame_caches_off("campaign_level_h3")
            && let Some(pass) = self.game_pass(entry, self.vertex)
            && pass.pass.interface.as_deref().is_some_and(|linked| std::ptr::eq(linked, interface))
        {
            return Some(pass.block.write(interface, &values, draw, &globals));
        }
        // A wrapper may supply its own interface; its offsets take precedence.
        Some(write_block(interface, |name| values.value(name, draw.scene.instance_now(draw.instance).as_deref(), draw.view, &globals)))
    }

    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        if Self::is_plain(entry) {
            return self.plain.textures(entry);
        }
        if !crate::render::render::frame_caches_off("campaign_level_h3") {
            let Some(pass) = self.game_pass(entry, self.vertex) else { return Vec::new() };
            let mut textures = pass.textures.clone();
            if !pass.dynamic.is_empty()
                && let Some(instance) = draw.scene.instances.get(draw.instance as usize)
            {
                // Both dynamic environment map slots select the same cube
                // on this path (`render_method_submit_dynamic_cubemap`).
                let cubemap = self.state.dynamic_cubemap(instance);
                for &slot in &pass.dynamic {
                    textures[slot].clone_from(&cubemap);
                }
            }
            draw_frames(&mut textures, &pass.framed, &self.frames, draw.scene.constants.view.time);
            if !pass.fade_depth.is_empty()
                && crate::render_methods::render_method_submit::soft_fade_reads_depth(draw.stage, draw.view)
            {
                let depth = MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp());
                for &slot in &pass.fade_depth {
                    textures[slot].clone_from(&depth);
                }
            }
            return textures;
        }
        let vertex = [VertexKind::World, VertexKind::Rigid, VertexKind::Skinned].into_iter().find_map(|v| self.game_pass(entry, v));
        vertex
            .map(|p| {
                let mut textures = draw_cubemaps(&p.textures, &p.dynamic, &self.state, draw);
                draw_frames(&mut textures, &p.framed, &self.frames, draw.scene.constants.view.time);
                soft_fade_depth(p.pass.interface.as_deref(), draw, &mut textures);
                textures
            })
            .unwrap_or_default()
    }

    fn merges_instances(&self, entry: EntryName) -> bool {
        // A game pass's block holds the instance's matrix and probe.
        Self::is_plain(entry)
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.passes.values().flat_map(|p| p.stages.iter()).find(|s| s.id() == id).cloned()
    }

    fn sort_layer(&self) -> SortLayer {
        self.sort_layer
    }
}

/// A material a scene build asks for.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MaterialKey {
    bsp: u8,
    material: u16,
    lighting: Halo3Lighting,
    per_vertex_layout: bool,
    /// World and rigid passes are kept apart: a material's textures are its
    /// entry's, whichever vertex stage the pass links.
    vertex: VertexKind,
}

/// The state a structure or instanced-geometry pass draws under, as
/// `c_structure_renderer` sets it: `render_albedo` (depth written) and
/// `render_static_lighting` (depth read) cull clockwise faces
/// (`_cull_mode_cw`, the back faces: [`CullKey::BACK`], as the objects'
/// `gen3_set_cull`); a blended part (`blend` given) draws among the
/// transparents, which cull the same faces: `c_transparency_renderer::render`
/// (MCC `0x1802A92EC`) sets the cull bits to `D3D11_CULL_FRONT`, the
/// `_cull_mode_cw` of `render_debug_transparent_cull`, true and compiled in
/// (Ares `render_transparents.cpp:686`). Two-sided glass carries both faces
/// in its mesh (riverworld's `glass_wall*` parts: every triangle twice, one
/// per side), so drawing both would put the back copy's saturated fresnel
/// (alpha 1) over the front one. Without the
/// cull, a back face lying on another instance's front face (cyberdyne's
/// `modpiece_nobraces_01` against `modpiece_cables_corner01`) fights it.
fn structure_pass_state(game: Option<GameId>, entry: &str, blend: Option<BlendKey>) -> PassState {
    // Tests' before/after shots: `BABOON_STRUCTURE_CULL_OFF=1` draws both
    // faces as before the fix.
    #[cfg(test)]
    if std::env::var_os("BABOON_STRUCTURE_CULL_OFF").is_some_and(|v| v == "1") {
        let mut state = structure_pass_state_game(game, entry, blend);
        state.cull = CullKey::NONE;
        return state;
    }
    structure_pass_state_game(game, entry, blend)
}

/// The structure's albedo state in Halo 3: opaque, back faces culled, under
/// the stencil `structure_stencil` gives.
pub fn structure_albedo_state() -> PassState {
    structure_pass_state_game(Some(GameId::Halo3), "albedo", None)
}

/// The stencil `game` draws every cluster and instance part under, in each
/// of its passes.
///
/// Halo 3's `c_structure_renderer::render_cluster_parts` (MCC halo3.dll
/// `0x1802801F8`) and `render_instance_mesh_part` (`0x180280A4A`) set mode
/// 16 with the value `0x1F` (a cluster) or `alpha_byte >> 3` (an instance),
/// the fade against the view's dither. Where the structure passes depth it
/// rewrites bits 5–7 with its value's, which are 0. That clears the
/// decorators' bit 32 (`_stencil_mode_decorators`, drawn first in
/// `render_albedo`) wherever the floor covers a decorator, and the decals'
/// `NOT_EQUAL 32` test passes there again. Objects write 32 to keep decals
/// off themselves ([`ObjectEntries`]).
///
/// ODST lays no dither: a part draws in mode 23, which tests nothing and
/// writes the same bits, and its faded opaque parts go through
/// `rasterizer_stipple_odst`.
fn structure_stencil(game: Option<GameId>) -> StencilKey {
    use crate::rasterizer::rasterizer_stipple_odst::{OdstStencilMode, stencil_mode};
    match game {
        Some(GameId::Halo3Odst) => stencil_mode(OdstStencilMode::ObjectNoStipple),
        _ => object_rendering_stencil(),
    }
}

fn structure_pass_state_game(game: Option<GameId>, entry: &str, blend: Option<BlendKey>) -> PassState {
    let state = match blend {
        _ if entry == "albedo" => PassState::opaque(),
        Some(blend) => PassState::blended(blend),
        None => PassState { depth_write: false, ..PassState::opaque() },
    };
    PassState { cull: CullKey::BACK, stencil: structure_stencil(game), ..state }
}

/// The render-method entry a caster's shadow map draws (entry 10).
const SHADOW_GENERATE_ENTRY: &str = "shadow_generate";

/// The entries a level material is built with: its lit entry, after
/// `albedo` for an opaque method; and an opaque method's own
/// `shadow_generate` where it alpha-tests, which
/// `c_structure_renderer::render_shadows_generate` (halo3.dll 0x180280054;
/// ODST atlas_tag_test 0x140940AA0) draws every cluster and instance part
/// of a dynamic light's shadow map with (a method that does not
/// alpha-test draws the same depth through the rig's shared caster,
/// `shadows::ShadowGenerateMaterial`).
fn level_entries(definition: &RenderMethodDefinition, options: &[usize], transparent: bool, lighting: Halo3Lighting) -> Vec<&'static str> {
    if transparent {
        return vec![lighting.entry()];
    }
    let mut entries = vec!["albedo", lighting.entry()];
    if definition.entry_points.iter().any(|e| e == SHADOW_GENERATE_ENTRY) && crate::render::render_lightmap_shadows::alpha_tested(definition, options) {
        entries.push(SHADOW_GENERATE_ENTRY);
    }
    entries
}

/// What a material is built from.
#[derive(Debug, Clone)]
struct MaterialRequest {
    key: MaterialKey,
    method: Option<TagReference>,
    colour: [f32; 4],
    vertices: Vec<VertexKind>,
}

/// What a scene build asks a material for: `bsp`'s material `material`
/// (render method `method`) lit by `lighting`, drawn on `vertex` vertices in
/// the per-vertex layout or the base one; `colour` its debug colour.
#[derive(Debug, Clone, Copy)]
pub struct MaterialAsk<'a> {
    pub bsp: u8,
    pub material: u16,
    pub method: Option<&'a TagReference>,
    pub lighting: Halo3Lighting,
    pub vertex: VertexKind,
    pub per_vertex_layout: bool,
    pub colour: [f32; 4],
}

/// `UserParameterTexture_<name>` → (bitmap, image, sampler).
type MethodBitmaps = HashMap<String, (String, i16, SamplerState)>;

/// A render method's `FrameIndex` animation: which of its bitmap's `count`
/// images binds at a draw's time.
struct MethodFrame {
    animation: Gen3Animation,
    count: usize,
}

/// A pass's texture an image choice binds: its position among the pass's
/// textures, the choice (an index into the method's frames) and every image
/// of its bitmap as a texture of its own (a key per image).
#[derive(Debug, Clone)]
struct FramedBinding {
    position: usize,
    frame: usize,
    images: Vec<MaterialTexture>,
}

/// `interface`'s textures that one of `method`'s image choices binds, each
/// with every image of its bitmap ready to bind (`BitmapSource`: the image
/// it names, the binding's kind and the parameter's sampler).
fn framed_bindings(interface: &WgpuInterface, method: &Method, source: &TagSource) -> Vec<FramedBinding> {
    interface
        .textures
        .iter()
        .enumerate()
        .filter_map(|(position, texture)| {
            let frame = method.frames.iter().position(|f| f.animation.uniform == texture.name)?;
            let (path, _, sampler) = method.bitmaps.get(&texture.name)?;
            let images = (0..method.frames[frame].count)
                .map(|image| {
                    let image = i16::try_from(image).unwrap_or(i16::MAX);
                    BitmapSource { source: source.clone(), path: path.clone(), image, kind: texture.kind }.texture(*sampler)
                })
                .collect();
            Some(FramedBinding { position, frame, images })
        })
        .collect()
}

/// `textures` with each image choice's texture swapped for the image it picks
/// at `time` (`render_method_submit_volatile_per_node`: `floor(fmod(f(t),
/// count))`, `Gen3Animation::frame` as the object view's
/// `Halo3Material::animated_frame` picks). The level has no owning object:
/// owner 0, no object functions.
fn draw_frames(textures: &mut [MaterialTexture], framed: &[FramedBinding], frames: &[MethodFrame], time: f32) {
    for binding in framed {
        let Some(frame) = frames.get(binding.frame) else { continue };
        let image = frame.animation.frame(binding.images.len(), time, 0, None);
        if let (Some(slot), Some(texture)) = (textures.get_mut(binding.position), binding.images.get(image)) {
            slot.clone_from(texture);
        }
    }
}

/// [`MaterialPasses::animated_images`] of a pass's `framed` bindings.
fn visit_framed(interface: Option<&WgpuInterface>, framed: &[FramedBinding], visit: &mut dyn FnMut(MaterialTexture, InterfaceTextureKind)) {
    for binding in framed {
        let Some(texture) = interface.and_then(|interface| interface.textures.get(binding.position)) else { continue };
        for image in &binding.images {
            visit(image.clone(), texture.kind);
        }
    }
}

/// A render method read and resolved.
struct Method {
    definition: Arc<RenderMethodDefinition>,
    options: Vec<usize>,
    params: HashMap<String, BlockValue>,
    /// The animated parameters that run on the clock (`Gen3Animation::moves`;
    /// image choices left out), applied over `params` per draw at the
    /// scene's time. The rest stay as `params` holds them (their time-0
    /// value: `xform`).
    animations: Arc<[Gen3Animation]>,
    /// The image choices that run on the clock (`FrameIndex` animations),
    /// each with its bitmap's image count.
    frames: Arc<[MethodFrame]>,
    bitmaps: MethodBitmaps,
    /// `UserParameterTexture_<name>` of each dynamic cubemap extern.
    dynamic: Vec<String>,
    fog: Fog,
    sort_layer: SortLayer,
}

/// What a level build made, for the panel and the tests.
#[derive(Debug, Clone, Default)]
pub struct Halo3BuildStats {
    pub materials: usize,
    pub passes: usize,
    /// Each refused pass or unread method, once.
    pub failures: Vec<String>,
}

impl Halo3BuildStats {
    fn fail(&mut self, why: String) {
        if !self.failures.contains(&why) {
            self.failures.push(why);
        }
    }
}

/// Builds a level's Halo 3 materials: requests first (as the scene build
/// walks parts and instances), then every requested pass translated at
/// once, on the load's worker.
pub struct Halo3MaterialBuilder {
    source: TagSource,
    reader: TagLoader,
    shaders: Halo3Shaders,
    names: blam_tags::text::TagNameIndex,
    state: Arc<Halo3LevelState>,
    requests: Vec<MaterialRequest>,
    index: HashMap<MaterialKey, u32>,
    methods: HashMap<String, Option<Arc<Method>>>,
    pub stats: Halo3BuildStats,
}

impl Halo3MaterialBuilder {
    pub fn new(host: &crate::host::Host, source: &TagSource, definitions_root: &Path, state: Arc<Halo3LevelState>) -> Self {
        let game = source.game().map_or("halo3", |g| g.as_str());
        Self {
            source: source.clone(),
            reader: crate::host::loader(host, source),
            shaders: Halo3Shaders::new(host, source),
            names: blam_tags::text::TagNameIndex::load_game_folder(definitions_root, game).unwrap_or_default(),
            state,
            requests: Vec::new(),
            index: HashMap::new(),
            methods: HashMap::new(),
            stats: Halo3BuildStats::default(),
        }
    }

    /// The material `ask` names: its index into the builder's materials,
    /// in request order.
    pub fn request(&mut self, ask: MaterialAsk<'_>) -> u32 {
        let key = MaterialKey {
            bsp: ask.bsp,
            material: ask.material,
            lighting: ask.lighting,
            per_vertex_layout: ask.per_vertex_layout,
            vertex: ask.vertex,
        };
        if let Some(&found) = self.index.get(&key) {
            let request = &mut self.requests[found as usize];
            if !request.vertices.contains(&ask.vertex) {
                request.vertices.push(ask.vertex);
            }
            return found;
        }
        let at = self.requests.len() as u32;
        self.requests.push(MaterialRequest { key: key.clone(), method: ask.method.cloned(), colour: ask.colour, vertices: vec![ask.vertex] });
        self.index.insert(key, at);
        at
    }

    /// `(bsp, material)` of each requested material, in order.
    pub fn origins(&self) -> Vec<(u8, u16)> {
        self.requests.iter().map(|r| (r.key.bsp, r.key.material)).collect()
    }

    fn method(&mut self, reference: &TagReference) -> Option<Arc<Method>> {
        let key = format!("{}.{}", reference.path, blam_sim::tag_files::reference_group_name(reference)).to_ascii_lowercase();
        if let Some(found) = self.methods.get(&key) {
            return found.clone();
        }
        let made = self.read_method(reference).map_err(|why| self.stats.fail(why)).ok().map(Arc::new);
        self.methods.insert(key, made.clone());
        made
    }

    /// Every pass `requests` will ask for, translated ahead on several
    /// threads into the load's memo (LOAD-PERF F): the same entries and
    /// vertices [`Self::finish_with_methods`] asks for, so its own asks find
    /// them. Changes nothing it gets; outside a load's memo, nothing runs.
    fn prewarm(&mut self, requests: &[MaterialRequest]) {
        if blam_shade::hlsl::program_memo::current().is_none() {
            return;
        }
        let mut passes = Vec::new();
        for request in requests {
            let Some(method) = request.method.as_ref().and_then(|m| self.method(m)) else { continue };
            let transparent = method.definition.blend(&method.options) != AlphaBlendMode::Opaque;
            let entries = level_entries(&method.definition, &method.options, transparent, request.key.lighting);
            for entry in entries {
                for &vertex in &request.vertices {
                    passes.extend(Halo3Shaders::prewarm_pass(&method.definition, &method.options, entry, Halo3Vertex::from(vertex), &[]));
                }
            }
        }
        crate::rasterizer::rasterizer_shader_definitions_gen3::prewarm_passes(crate::host::RenderLoader::host(&self.reader), &self.source, &passes);
    }

    fn read_method(&mut self, reference: &TagReference) -> Result<Method, String> {
        let group = self
            .names
            .name_for(reference.group.unwrap_or_default())
            .and(reference.group)
            .ok_or_else(|| format!("{}: unknown group {}", reference.path, blam_sim::tag_files::reference_group_name(reference)))?;
        let tag = self.reader.load(&reference.path, blam_sim::tag_files::reference_group_name(reference), group.to_be_bytes()).map_err(|e| format!("{}: {e}", reference.path))?;
        let method = RenderMethod::from_tag(&tag).map_err(|e| format!("{}: {e}", reference.path))?;
        resolve_method(&self.reader, &mut self.shaders, &reference.path, &method)
    }

    /// One pass of `method` translated and its textures chosen, or why not.
    fn pass(&mut self, method: &Method, entry: &str, vertex: VertexKind, request: &MaterialRequest, layout: &VertexLayout) -> Result<MaterialPass, String> {
        let made = self.shaders.method_pass(&method.definition, &method.options, entry, Halo3Vertex::from(vertex), &[])?;
        let interface = made.interface.clone().ok_or("a pass without an interface")?;
        let fed = layout_semantics(layout);
        if let Some(missing) = interface.attributes.iter().find(|a| !fed.contains(&a.semantic.as_str())) {
            return Err(format!("{} {entry}: reads {} the level's vertices lack", method.definition.path, missing.semantic));
        }
        let mut stages = Vec::new();
        let mut register = |id: ShaderId| -> Result<ShaderId, String> {
            let stage = self.shaders.stage(id).ok_or("a pass naming a stage not kept")?;
            #[allow(unused_mut)]
            let mut source = stage.source.clone();
            // H3-RECT diagnostics: `BABOON_H3_GLSL_DUMP=<dir>` writes each
            // level pass stage; `BABOON_H3_GLSL_SUB=<from>=><to>` (with
            // `BABOON_H3_GLSL_SUB_IN=<definition path part>`) edits the
            // text of the matching definitions' stages.
            #[cfg(test)]
            {
                let fragment = stage.stage == Stage::Pixel;
                if let Ok(dir) = std::env::var("BABOON_H3_GLSL_DUMP") {
                    let name = format!("{}-{entry}-{:?}-{}.glsl", method.definition.path.replace(['\\', '/'], "_"), vertex, if fragment { "ps" } else { "vs" });
                    let _ = std::fs::write(std::path::Path::new(&dir).join(name), source.as_bytes());
                }
                if let (Ok(sub), Ok(within)) = (std::env::var("BABOON_H3_GLSL_SUB"), std::env::var("BABOON_H3_GLSL_SUB_IN"))
                    && method.definition.path.contains(within.as_str())
                    && let Some((from, to)) = sub.split_once("=>")
                {
                    source = Arc::from(source.replace(from, to));
                }
            }
            let cached = ShaderStage {
                label: "halo3 pass",
                source: StageSource::Glsl { source, fragment: stage.stage == Stage::Pixel },
                entry: "main".to_owned(),
            };
            let id = cached.id();
            stages.push(cached);
            Ok(id)
        };
        let vertex_id = register(made.vertex)?;
        let fragment_id = made.fragment.map(&mut register).transpose()?;
        let textures = interface.textures.iter().map(|t| self.texture(method, request, &t.name, t.kind)).collect();
        let block = LevelBlock::new(&interface, method, self.state.lightmap(request.key.bsp));
        let dynamic = dynamic_positions(&interface, &method.dynamic);
        let framed = framed_bindings(&interface, method, &self.source);
        let fade_depth = interface.textures.iter().enumerate().filter_map(|(slot, binding)| {
            (binding.name == blam_shade::shader_compiler::shader_include_gen3::SOFT_FADE_DEPTH && binding.kind == InterfaceTextureKind::D2).then_some(slot)
        }).collect();
        let transparent = method.definition.blend(&method.options) != AlphaBlendMode::Opaque;
        let state = if entry == SHADOW_GENERATE_ENTRY {
            crate::render::render_lightmap_shadows::shadow_generate_state()
        } else {
            structure_pass_state(self.source.game(), entry, transparent.then(|| blend_key(method.definition.blend(&method.options))))
        };
        Ok(MaterialPass {
            pass: PassRef { vertex: vertex_id, fragment: fragment_id, layout: layout.id(), interface: Some(interface), state },
            textures,
            block,
            dynamic,
            framed,
            fade_depth,
            stages,
        })
    }

    /// The texture a pass binds for `name`.
    fn texture(&self, method: &Method, request: &MaterialRequest, name: &str, kind: InterfaceTextureKind) -> MaterialTexture {
        if let Some((path, image, sampler)) = method.bitmaps.get(name) {
            let source = BitmapSource { source: self.source.clone(), path: path.clone(), image: *image, kind };
            return source.texture(*sampler);
        }
        if let Some(frame) = albedo_stage_texture(name, kind) {
            return frame;
        }
        let name = name.strip_prefix("GlobalTexture_").unwrap_or(name);
        let lightmap = self.state.lightmap(request.key.bsp);
        let clamp = SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Bilinear, anisotropy: 1, border: None, lod: [None; 2] };
        let wrap = SamplerState { filter: Filter::Bilinear, ..SamplerState::wrap() };
        match (name, lightmap) {
            ("lightprobe_texture_array", Some(l)) => {
                BitmapSource { source: self.source.clone(), path: l.lightprobe.clone(), image: 0, kind }.texture(clamp)
            }
            ("dominant_light_intensity_map", Some(l)) => {
                BitmapSource { source: self.source.clone(), path: l.intensity.clone(), image: 0, kind }.texture(wrap)
            }
            ("lightprobe_texture_array" | "dominant_light_intensity_map", None) => constant_texture(kind, [0, 0, 0, 255]),
            _ => constant_texture(kind, [255; 4]),
        }
    }

    /// `Self::finish`, with each material's render method as built (its
    /// definition, options, vertex types and layout), `None` where its
    /// method did not read: what ODST's fade pre-pass is translated from
    /// (`odst::stipple::stipple_passes`).
    pub fn finish_with_methods(mut self) -> (Vec<MaterialEntry>, Vec<ShaderStage>, Halo3BuildStats, Vec<Option<BuiltMethod>>) {
        let requests = std::mem::take(&mut self.requests);
        self.prewarm(&requests);
        let mut materials = Vec::with_capacity(requests.len());
        let mut built = Vec::with_capacity(requests.len());
        let mut stages: Vec<ShaderStage> = Vec::new();
        // The ids already in `stages`: each stage hashed once, not against
        // every stage kept (LOAD-PERF D: 7.8 % of s3d_turf's load).
        let mut kept: std::collections::HashSet<ShaderId> = std::collections::HashSet::new();
        for request in &requests {
            let layout = if request.key.per_vertex_layout { per_vertex_layout() } else { base_layout() };
            let method = request.method.as_ref().and_then(|m| self.method(m));
            let mut passes = HashMap::new();
            let mut transparent = false;
            let (mut fog, mut sort_layer, mut params) = (Fog::View, SortLayer::NORMAL, HashMap::new());
            let mut animations: Arc<[Gen3Animation]> = Arc::from(Vec::new());
            let mut frames: Arc<[MethodFrame]> = Arc::from(Vec::new());
            if let Some(method) = &method {
                transparent = method.definition.blend(&method.options) != AlphaBlendMode::Opaque;
                fog = method.fog;
                sort_layer = method.sort_layer;
                params.clone_from(&method.params);
                animations = Arc::clone(&method.animations);
                frames = Arc::clone(&method.frames);
                let entries = level_entries(&method.definition, &method.options, transparent, request.key.lighting);
                for entry in entries {
                    if !method.definition.entry_points.iter().any(|e| e == entry) {
                        self.stats.fail(format!("{} has no entry {entry}", method.definition.path));
                        continue;
                    }
                    for &vertex in &request.vertices {
                        match self.pass(method, entry, vertex, request, &layout) {
                            Ok(pass) => {
                                self.stats.passes += 1;
                                for stage in &pass.stages {
                                    if kept.insert(stage.id()) {
                                        stages.push(stage.clone());
                                    }
                                }
                                passes.insert((entry, vertex), pass);
                            }
                            Err(why) => self.stats.fail(why),
                        }
                    }
                }
            }
            built.push(method.as_ref().map(|m| BuiltMethod {
                definition: Arc::clone(&m.definition),
                options: m.options.clone(),
                vertices: request.vertices.clone(),
                layout: layout.id(),
                transparent,
            }));
            materials.push(MaterialEntry {
                passes: Arc::new(Halo3LevelMaterial {
                    lighting: request.key.lighting,
                    bsp: request.key.bsp,
                    transparent,
                    vertex: request.key.vertex,
                    passes,
                    params: Arc::new(params),
                    animations,
                    frames,
                    fog,
                    sort_layer,
                    state: Arc::clone(&self.state),
                    plain: PlainMaterial::new(request.colour),
                    layout: layout.id(),
                }),
            });
        }
        self.stats.materials = materials.len();
        (materials, stages, self.stats, built)
    }
}

/// A level material's render method as the builder built it.
#[derive(Clone)]
pub struct BuiltMethod {
    pub definition: Arc<RenderMethodDefinition>,
    pub options: Vec<usize>,
    /// The vertex types its instances draw on.
    pub vertices: Vec<VertexKind>,
    pub layout: crate::rasterizer::rasterizer_states::VertexLayoutId,
    /// Blended: not an opaque pass ODST's fade wraps.
    pub transparent: bool,
}

/// The sampler groups a level layer pass of `method` binds with
/// ([`method_sampler_groups`] of [`method_parameters`]' bitmaps), for the
/// sampler sweep (`harness::sampler_sweep`).
#[cfg(any(test, feature = "test-support"))]
pub fn level_sampler_groups(method: &RenderMethod, resolved: &ResolvedRenderMethod, game: Option<blam_tags::game::GameId>) -> Vec<(String, u32)> {
    method_sampler_groups(&method_parameters(method, resolved, game).1)
}

/// `bitmaps`' textures named with a sampler state id, equal states one id
/// (names sorted, so a method's pass key is stable).
fn method_sampler_groups(bitmaps: &MethodBitmaps) -> Vec<(String, u32)> {
    exact_sampler_groups(bitmaps.iter().map(|(name, (_, _, sampler))| (name.clone(), *sampler)))
}

fn exact_sampler_groups(bindings: impl Iterator<Item = (String, SamplerState)>) -> Vec<(String, u32)> {
    let mut bindings: Vec<_> = bindings.collect();
    bindings.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
    let mut states: Vec<SamplerState> = Vec::new();
    bindings
        .into_iter()
        .map(|(name, state)| {
            let id = states.iter().position(|known| *known == state).unwrap_or_else(|| {
                states.push(state);
                states.len() - 1
            });
            (name, id as u32)
        })
        .collect()
}

const REACH_WATER_BILINEAR_INPUTS: [&str; 4] = [
    "scene_ldr_texture",
    "tex_ripple_buffer_slope_height",
    "ps_tex_ripple_buffer_slope_height",
    "vs_tex_ripple_buffer_slope_height",
];

/// A linked water pass declares both stages' inputs. Its scene copy and
/// ripple-slope reads are filterable frame textures with the same bilinear
/// clamp state. Keep depth and other engine bindings in their own slots.
fn reach_water_sampler_groups(reader: &TagLoader, method: &Method) -> Vec<(String, u32)> {
    let mut filterable = HashMap::new();
    let bitmaps = method.bitmaps.iter().filter_map(|(name, (path, _, sampler))| {
        if method.dynamic.contains(name) || !*filterable.entry(path).or_insert_with(|| water_bitmap_filters(reader, path)) {
            return None;
        }
        // The translator applies Reach's mip bias per texture sample, so it
        // stays independent even when two textures use the same sampler.
        Some((name.clone(), *sampler))
    });
    let frame = REACH_WATER_BILINEAR_INPUTS.into_iter().flat_map(|name| {
        [name.to_owned(), format!("GlobalTexture_{name}")].map(|name| (name, SamplerState::bilinear_clamp()))
    });
    exact_sampler_groups(bitmaps.chain(frame))
}

fn water_bitmap_filters(reader: &TagLoader, path: &str) -> bool {
    use blam_tags::bitmap::{Bitmap, BitmapFormat};
    let Ok(tag) = reader.load_once(path, "bitmap", *b"bitm") else { return false };
    let Ok(bitmap) = Bitmap::new(&tag) else { return false };
    // The bitmap upload's RGBA32F path can be unfilterable. Consider all
    // images because the texture can change image with its animation.
    bitmap.image(0).is_some() && (0..).map_while(|i| bitmap.image(i)).all(|image| {
        image.format().is_ok_and(|format| format != BitmapFormat::Abgrfp32)
    })
}

/// `method` resolved (`what` names it in errors): its definition's shader
/// source, options, parameters as uniforms and textures, fog and sort layer.
fn resolve_method(reader: &TagLoader, shaders: &mut Halo3Shaders, what: &str, method: &RenderMethod) -> Result<Method, String> {
    let rmdf = reader
        .render_method_definition(&method.definition_path)
        .ok_or_else(|| format!("{what}: {} did not read", method.definition_path))?;
    let definition = shaders
        .definition(&method.definition_path)
        .ok_or_else(|| format!("{what}: {} has no shader source", method.definition_path))?;
    let resolved = ResolvedRenderMethod::resolve(method, &rmdf, |path| reader.render_method_option(path).map(|o| (*o).clone()));
    let (mut params, mut bitmaps, dynamic) = method_parameters(method, &resolved, reader.source().game());
    for (uniform, (path, image, _)) in &mut bitmaps {
        if let Some(selected) = crate::render_methods::render_method_submit::constant_frame_index(reader, method, uniform, path) {
            *image = selected;
        }
    }
    // Reach's samplers' LOD bias for each parameter's own bitmap, as
    // `(mode, by height)`: `MethodValues::value` takes it at the view's height.
    if reader.render_rules().sim.render_method_dialect == blam_tags::render_method::dialect::RenderMethodDialect::Reach {
        // Every bitmap parameter, an extern's too: the bake gives each
        // postprocess texture a mode and the submit sets it before binding
        // the bitmap or the extern (haloreach.dll 0x1802637F4).
        let parameters = resolved.parameters.iter().filter(|parameter| parameter.parameter_type == blam_tags::render_method::RenderMethodParameterType::Bitmap);
        for parameter in parameters {
            let uniform = format!("UserParameterTexture_{}", parameter.name);
            let path = bitmaps.get(&uniform).map(|(path, _, _)| path.as_str()).unwrap_or_default();
            let bias = crate::render_methods::render_method_submit::reach_lod_bias(reader, method, &parameter.name, path);
            params.insert(format!("{uniform}{LOD_BIAS_SUFFIX}"), BlockValue::vec4([f32::from(bias.mode), f32::from(u8::from(bias.by_height)), 0.0, 0.0]));
        }
    }
    // What runs on the clock is written per draw at the scene's time
    // (`MethodValues::value`); an image choice is not a block value.
    let (frames, animations): (Vec<Gen3Animation>, Vec<Gen3Animation>) = parameter_animations(method, reader.render_rules().gen3.clock)
        .into_iter()
        .filter(Gen3Animation::moves)
        .partition(|animation| animation.writes == Gen3Animated::Frame);
    let animations = animations.into();
    // An image choice binds one of the bitmap's images per draw
    // (`render_method_submit_volatile_per_node`: `bitmaps.count` of the
    // bitmap the texture names); one with a single image has nothing to pick.
    let frames = frames
        .into_iter()
        .filter_map(|animation| {
            let (path, _, _) = bitmaps.get(&animation.uniform)?;
            let count = reader
                .load(path, "bitmap", *b"bitm")
                .map_or(0, |tag| blam_sim::tag_files::tag_fields::elements(tag.root(), "bitmaps*").len());
            (count > 1).then_some(MethodFrame { animation, count })
        })
        .collect();
    let fog = Fog::of(method);
    let sort_layer = match method.sort_layer.get() {
        GlobalSortLayer::PrePass => SortLayer::PRE,
        GlobalSortLayer::PostPass => SortLayer::POST,
        _ => SortLayer::NORMAL,
    };
    let options = method.options.iter().map(|o| (*o).max(0) as usize).collect();
    Ok(Method { definition, options, params, animations, frames, bitmaps, dynamic, fog, sort_layer })
}

// ---------------------------------------------------------------------------
// B-8's layer materials

/// The entry a layer method material answers (B-8's `LayerMaterial` asks
/// its inner material for it).
pub const LAYER_METHOD: EntryName = EntryName("halo3_layer_method");

/// A structure or layer method's `textures` (one per its interface's
/// textures, in that order) with the soft fade's `depth_map` on the scene
/// depth where `draw`'s stage may sample it, as the objects' draws bind it
/// ([`materials::bind_soft_fade_depth`]): `shader` and `halogram` both
/// carry the `soft_fade` category (s3d_lockout's lava streams).
///
/// [`materials::bind_soft_fade_depth`]: super::materials::bind_soft_fade_depth
fn soft_fade_depth(interface: Option<&WgpuInterface>, draw: &DrawContext<'_>, textures: &mut [MaterialTexture]) {
    if let Some(interface) = interface
        && crate::render_methods::render_method_submit::soft_fade_reads_depth(draw.stage, draw.view)
    {
        crate::render_methods::render_method_submit::bind_soft_fade_depth(&interface.textures, &[], textures);
    }
}

/// A frame target a pass samples by name: the scene copy water refracts
/// (`scene_ldr_texture`), the depth (`depth_buffer`, `tex_scene_depth`),
/// the albedo stage's targets.
pub fn frame_texture_named(name: &str) -> Option<MaterialTexture> {
    let name = name.strip_prefix("GlobalTexture_").unwrap_or(name);
    let target = match name {
        "scene_ldr_texture" => SCENE_COPY,
        "depth_buffer" | "tex_scene_depth" | "scene_depth_texture" => TargetRef::Depth,
        "albedo_texture" => ALBEDO_TARGET,
        "normal_texture" => NORMAL_TARGET,
        _ => return None,
    };
    Some(MaterialTexture::frame(target, SamplerState::point_clamp()))
}

/// The albedo stage's targets as the structure's lit passes read them back.
/// An opaque method compiles without `maybe_calc_albedo` (`sub_140C587A0`),
/// so `get_albedo_and_normal` (`entry_points.fx`) takes `albedo =
/// albedo_texture.Load(vpos)` and `bump_normal = normal_texture.Load(vpos) ×
/// 2 − 1`: the targets the albedo stage and the post-albedo decals wrote
/// (`hlsl_constant_persist.fx` declares both with `PIXEL_TEXTURE`, unprefixed).
/// A blended method's `else` branch names them too. Only these two: the
/// structure draws in stages that hold the depth and the scene copy as
/// attachments or not at all.
pub fn albedo_stage_texture(name: &str, kind: InterfaceTextureKind) -> Option<MaterialTexture> {
    let name = name.strip_prefix("GlobalTexture_").unwrap_or(name);
    if kind != InterfaceTextureKind::D2 || !matches!(name, "albedo_texture" | "normal_texture") {
        return None;
    }
    frame_texture_named(name)
}

/// One render-method pass a B-8 layer draws (water's `static_per_vertex`,
/// a decal's `default`): its block is the shader's own, written per draw
/// ([`MaterialPasses::draw_block`], forwarded by B-8's `LayerMaterial`)
/// from the draw's view and instance, as the structure's passes are.
pub struct Halo3LayerMethodMaterial {
    pass: PassRef,
    textures: Vec<MaterialTexture>,
    dynamic: Vec<usize>,
    /// The textures its image choices pick per draw, and the choices.
    framed: Vec<FramedBinding>,
    frames: Arc<[MethodFrame]>,
    params: HashMap<String, BlockValue>,
    /// The method's parameters that run on the clock (`Method::animations`).
    animations: Arc<[Gen3Animation]>,
    fog: Fog,
    sort_layer: SortLayer,
    state: Arc<Halo3LevelState>,
    stages: Vec<ShaderStage>,
}

impl Halo3LayerMethodMaterial {
    /// The pass's block for a draw of `instance` from `view` at `time` (the
    /// scene's view time).
    fn block(&self, instance: Option<&Instance>, view: &View, time: f32) -> Vec<u8> {
        let Some(interface) = self.pass.interface.as_deref() else { return Vec::new() };
        let globals = self.state.view();
        let values = MethodValues { params: &self.params, animations: &self.animations, time, fog: self.fog, bsp: None, state: &self.state };
        write_block(interface, |name| values.value(name, instance, view, &globals))
    }

    /// The stages its pass names.
    pub fn stages(&self) -> &[ShaderStage] {
        &self.stages
    }
}

impl MaterialPasses for Halo3LayerMethodMaterial {
    fn animated_images(&self, visit: &mut dyn FnMut(MaterialTexture, InterfaceTextureKind)) {
        visit_framed(self.pass.interface.as_deref(), &self.framed, visit);
    }

    fn lod_biases(&self) -> Vec<(String, blam_sim::bitmaps::bitmap_images::LodBias)> {
        params_lod_biases(&self.params)
    }

    fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        (entry == LAYER_METHOD).then(|| self.pass.clone())
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if entry == LAYER_METHOD { self.textures.clone() } else { Vec::new() }
    }

    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        if entry != LAYER_METHOD {
            return Vec::new();
        }
        let mut textures = draw_cubemaps(&self.textures, &self.dynamic, &self.state, draw);
        draw_frames(&mut textures, &self.framed, &self.frames, draw.scene.constants.view.time);
        soft_fade_depth(self.pass.interface.as_deref(), draw, &mut textures);
        textures
    }

    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        (entry == LAYER_METHOD).then(|| self.block(draw.scene.instance_now(draw.instance).as_deref(), draw.view, draw.scene.constants.view.time))
    }

    fn merges_instances(&self, entry: EntryName) -> bool {
        // The block holds the instance's nodes and probe.
        entry != LAYER_METHOD
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.stages.iter().find(|s| s.id() == id).cloned()
    }

    fn sort_layer(&self) -> SortLayer {
        self.sort_layer
    }
}

/// B-8's `LayerMaterials` over the level's render methods, bitmaps and frame
/// targets. Materials are made at once (a layer builds its meshes around
/// them); their stages are kept for the frame's list ([`Self::stages`]).
pub struct Halo3LayerMaterials {
    source: TagSource,
    reader: TagLoader,
    shaders: Halo3Shaders,
    names: blam_tags::text::TagNameIndex,
    state: Arc<Halo3LevelState>,
    made: HashMap<(String, String, Halo3Vertex), Option<Arc<Halo3LayerMethodMaterial>>>,
    /// Every stage the materials made name, once.
    pub stages: Vec<ShaderStage>,
    /// What could not be made, once each.
    pub failures: Vec<String>,
}

impl Halo3LayerMaterials {
    pub fn new(host: &crate::host::Host, source: &TagSource, definitions_root: &Path, state: Arc<Halo3LevelState>) -> Self {
        let game = source.game().map_or("halo3", |g| g.as_str());
        Self {
            source: source.clone(),
            reader: crate::host::loader(host, source),
            shaders: Halo3Shaders::new(host, source),
            names: blam_tags::text::TagNameIndex::load_game_folder(definitions_root, game).unwrap_or_default(),
            state,
            made: HashMap::new(),
            stages: Vec::new(),
            failures: Vec::new(),
        }
    }

    fn fail(&mut self, why: String) {
        if !self.failures.contains(&why) {
            self.failures.push(why);
        }
    }

    /// The render method `method` names, read.
    fn read(&mut self, method: &crate::render::render::MethodRef<'_>) -> Result<(String, RenderMethod), String> {
        use crate::render::render::MethodRef;
        match *method {
            MethodRef::Tag { group, path } => {
                let tag_group = self.names.group_tag_for(group).ok_or_else(|| format!("{path}: unknown group {group}"))?;
                if group == "shader_water" && self.source.game() == Some(blam_tags::game::GameId::HaloReach) {
                    let found = blam_sim::tag_files::tag_loader::reach_read_method(&self.reader, path, group, tag_group)?;
                    return Ok((path.to_owned(), found));
                }
                let tag = self.reader.load(path, group, tag_group.to_be_bytes()).map_err(|e| format!("{path}: {e}"))?;
                let found = RenderMethod::from_tag(&tag).map_err(|e| format!("{path}: {e}"))?;
                Ok((path.to_owned(), found))
            }
            MethodRef::Decal { system, decal } => {
                let what = format!("{system}#{decal}");
                let tag = self.reader.load(system, "decal_system", *b"decs").map_err(|e| format!("{system}: {e}"))?;
                let decals = blam_sim::tag_files::tag_fields::elements(tag.root(), "decals");
                let element = decals.get(usize::from(decal)).ok_or_else(|| format!("{what}: no such decal"))?;
                // The layout names it `actual shader?`; the `?` is part of the name.
                let shader = element
                    .field("actual shader?")
                    .or_else(|| element.field("actual shader"))
                    .and_then(|f| f.as_struct())
                    .ok_or_else(|| format!("{what}: no embedded render method"))?;
                let found = RenderMethod::from_struct(&shader).map_err(|e| format!("{what}: {e}"))?;
                Ok((what, found))
            }
        }
    }

    fn make(&mut self, method: &crate::render::render::MethodRef<'_>, vertex: Halo3Vertex, entry: &str) -> Result<Halo3LayerMethodMaterial, String> {
        let (what, method) = self.read(method)?;
        let mut resolved = resolve_method(&self.reader, &mut self.shaders, &what, &method)?;
        let reach_water = resolved.definition.name == "water" && resolved.definition.dialect == blam_tags::render_method::dialect::RenderMethodDialect::Reach;
        if reach_water {
            for (name, value) in crate::render::render_water_reach::reach_water_category_values(&resolved.definition, &resolved.options) {
                resolved.params.insert(name.to_owned(), value);
            }
        }
        let groups = if reach_water { reach_water_sampler_groups(&self.reader, &resolved) } else { method_sampler_groups(&resolved.bitmaps) };
        let states: Vec<(&str, u32)> = groups.iter().map(|(name, id)| (name.as_str(), *id)).collect();
        let made = self.shaders.method_pass(&resolved.definition, &resolved.options, entry, vertex, &states)?;
        let interface = made.interface.clone().ok_or_else(|| format!("{what} {entry}: a pass without an interface"))?;
        let mut stages = Vec::new();
        let mut stage_of = |id: ShaderId, shaders: &Halo3Shaders| -> Result<ShaderId, String> {
            let kept = shaders.stage(id).ok_or_else(|| format!("{what} {entry}: a stage not kept"))?;
            let stage = ShaderStage {
                label: "halo3 layer pass",
                source: StageSource::Glsl { source: kept.source.clone(), fragment: kept.stage == Stage::Pixel },
                entry: "main".to_owned(),
            };
            let id = stage.id();
            stages.push(stage);
            Ok(id)
        };
        let vertex_id = stage_of(made.vertex, &self.shaders)?;
        let fragment_id = made.fragment.map(|id| stage_of(id, &self.shaders)).transpose()?;
        let textures = interface.textures.iter().map(|t| {
            use blam_shade::interface::{TextureOrigin, texture_binding_name};
            let mut texture = self.texture(&resolved, &t.name, t.kind);
            let (origin, bare) = texture_binding_name(&t.name);
            if reach_water && matches!(origin, TextureOrigin::Bare | TextureOrigin::Global) && REACH_WATER_BILINEAR_INPUTS.contains(&bare) {
                // Also cover the ripple stand-in when no slope target exists.
                texture.sampler = SamplerState::bilinear_clamp();
            }
            texture
        }).collect();
        let dynamic = dynamic_positions(&interface, &resolved.dynamic);
        let framed = framed_bindings(&interface, &resolved, &self.source);
        Ok(Halo3LayerMethodMaterial {
            pass: PassRef { vertex: vertex_id, fragment: fragment_id, layout: made.layout, interface: Some(interface), state: made.state },
            textures,
            dynamic,
            framed,
            frames: resolved.frames,
            params: resolved.params,
            animations: resolved.animations,
            fog: resolved.fog,
            sort_layer: resolved.sort_layer,
            state: Arc::clone(&self.state),
            stages,
        })
    }

    fn texture(&self, method: &Method, name: &str, kind: InterfaceTextureKind) -> MaterialTexture {
        if let Some((path, image, sampler)) = method.bitmaps.get(name) {
            return BitmapSource { source: self.source.clone(), path: path.clone(), image: *image, kind }.texture(*sampler);
        }
        if let Some(frame) = frame_texture_named(name).filter(|_| kind == InterfaceTextureKind::D2) {
            return frame;
        }
        constant_texture(kind, [255; 4])
    }
}

impl crate::render::render::LayerMaterials for Halo3LayerMaterials {
    fn method(&mut self, method: &crate::render::render::MethodRef<'_>, vertex: Halo3Vertex, entry: &str) -> Option<(Arc<dyn MaterialPasses>, EntryName)> {
        use crate::render::render::MethodRef;
        let key = match *method {
            MethodRef::Tag { group, path } => (format!("{group}:{path}").to_ascii_lowercase(), entry.to_owned(), vertex),
            MethodRef::Decal { system, decal } => (format!("decal:{system}#{decal}").to_ascii_lowercase(), entry.to_owned(), vertex),
        };
        if let Some(found) = self.made.get(&key) {
            return found.clone().map(|m| (m as Arc<dyn MaterialPasses>, LAYER_METHOD));
        }
        let made = match self.make(method, vertex, entry) {
            Ok(material) => {
                for stage in material.stages() {
                    if !self.stages.iter().any(|s| s.id() == stage.id()) {
                        self.stages.push(stage.clone());
                    }
                }
                Some(Arc::new(material))
            }
            Err(why) => {
                self.fail(why);
                None
            }
        };
        self.made.insert(key, made.clone());
        made.map(|m| (m as Arc<dyn MaterialPasses>, LAYER_METHOD))
    }

    fn bitmap(&mut self, path: &str, sampler: SamplerState) -> Option<MaterialTexture> {
        Some(BitmapSource { source: self.source.clone(), path: path.to_owned(), image: 0, kind: InterfaceTextureKind::D2 }.texture(sampler))
    }

    fn frame_texture(&mut self, name: &str) -> Option<MaterialTexture> {
        frame_texture_named(name)
    }
}

/// `set_alpha_blend_mode_no_cache` per post-process blend mode (the GL
/// preview's `gen3_blend_state`).
pub fn blend_key(blend: AlphaBlendMode) -> BlendKey {
    use wgpu::{BlendComponent, BlendFactor as F, BlendOperation as Op, BlendState};
    let component = |src, dst, operation| BlendComponent { src_factor: src, dst_factor: dst, operation };
    let state = |c: (F, F), a: (F, F), operation| BlendState { color: component(c.0, c.1, operation), alpha: component(a.0, a.1, operation) };
    let add = Op::Add;
    let s = match blend {
        // Halo 4's own modes: no gen3 post-process bakes one.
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
        | AlphaBlendMode::AlphaBlendAdditiveTransparent => return BlendKey::NONE,
        AlphaBlendMode::Additive => state((F::One, F::One), (F::One, F::One), add),
        AlphaBlendMode::Multiply => state((F::Dst, F::Zero), (F::DstAlpha, F::Zero), add),
        AlphaBlendMode::AlphaBlend => state((F::SrcAlpha, F::OneMinusSrcAlpha), (F::SrcAlpha, F::OneMinusSrcAlpha), add),
        AlphaBlendMode::InvAlphaBlend => state((F::OneMinusSrcAlpha, F::SrcAlpha), (F::OneMinusSrcAlpha, F::SrcAlpha), add),
        AlphaBlendMode::DoubleMultiply => state((F::Dst, F::Src), (F::DstAlpha, F::SrcAlpha), add),
        AlphaBlendMode::PreMultipliedAlpha | AlphaBlendMode::MultiplyAdd => state((F::One, F::OneMinusSrcAlpha), (F::One, F::OneMinusSrcAlpha), add),
        AlphaBlendMode::Maximum => state((F::One, F::One), (F::One, F::One), Op::Max),
        AlphaBlendMode::AddSrcTimesDstAlpha => state((F::DstAlpha, F::One), (F::DstAlpha, F::One), add),
        AlphaBlendMode::AddSrcTimesSrcAlpha | AlphaBlendMode::AddSrcTimesSrcAlphaAccumAlpha => state((F::SrcAlpha, F::One), (F::SrcAlpha, F::One), add),
    };
    BlendKey::new(Some(s))
}

/// A render method's parameters as uniforms and textures, by the names the
/// translated stages give them (`UserParameter_<name>`,
/// `UserParameter_<name>_xform`, `UserParameterTexture_<name>`; the GL
/// preview's `bind_pass_values` / `bind_pass_textures`).
/// `game` decides how a stored filter mode samples ([`mcc_sampler_filter`](blam_sim::bitmaps::bitmap_images::mcc_sampler_filter)).
fn method_parameters(method: &RenderMethod, resolved: &ResolvedRenderMethod, game: Option<blam_tags::game::GameId>) -> (HashMap<String, BlockValue>, MethodBitmaps, Vec<String>) {
    let mut values = HashMap::new();
    let mut bitmaps = HashMap::new();
    let mut dynamic = Vec::new();
    for parameter in &resolved.parameters {
        let name = &parameter.name;
        match &parameter.source {
            ParameterSource::Inline(ResolvedValue::Real(v)) => {
                values.insert(format!("UserParameter_{name}"), BlockValue::vec4([*v; 4]));
            }
            ParameterSource::Inline(ResolvedValue::Color(slot)) => {
                values.insert(format!("UserParameter_{name}"), BlockValue::vec4(*slot));
            }
            ParameterSource::Inline(ResolvedValue::Int(v)) => {
                values.insert(format!("UserParameter_{name}"), BlockValue::Int(*v));
            }
            ParameterSource::Inline(ResolvedValue::Bool(v)) => {
                values.insert(format!("UserParameter_{name}"), BlockValue::Int(i32::from(*v)));
            }
            ParameterSource::Inline(ResolvedValue::Bitmap(binding)) => {
                let (filter, anisotropy) = filter(blam_sim::bitmaps::bitmap_images::mcc_sampler_filter(game, binding.filter_mode));
                let sampler = SamplerState {
                    address: [address(binding.address_mode_x), address(binding.address_mode_y), wgpu::AddressMode::Repeat],
                    filter,
                    anisotropy,
                    border: matches!(binding.address_mode_x, BitmapAddressMode::BlackBorder).then_some([0.0, 0.0, 0.0, 0.0]),
                    lod: [None; 2],
                };
                bitmaps.insert(format!("UserParameterTexture_{name}"), (binding.bitmap_path.clone(), binding.bitmap_index, sampler));
                values.insert(format!("UserParameter_{name}_xform"), BlockValue::vec4(xform(method, name)));
            }
            ParameterSource::Extern(source) => {
                let source: &'static str = source.into();
                if source.starts_with("dynamic environment map") {
                    dynamic.push(format!("UserParameterTexture_{name}"));
                }
                if let Some(path) = extern_bitmap(source) {
                    bitmaps.insert(format!("UserParameterTexture_{name}"), (path.to_owned(), 0, SamplerState::wrap()));
                    values.insert(format!("UserParameter_{name}_xform"), BlockValue::vec4([1.0, 1.0, 0.0, 0.0]));
                } else if source == "debug tint" {
                    values.insert(format!("UserParameter_{name}"), BlockValue::vec4([1.0, 1.0, 1.0, 0.0]));
                }
            }
        }
    }
    (values, bitmaps, dynamic)
}

/// The positions among `interface`'s textures of the cube bindings named
/// in `dynamic`.
fn dynamic_positions(interface: &WgpuInterface, dynamic: &[String]) -> Vec<usize> {
    interface
        .textures
        .iter()
        .enumerate()
        .filter(|(_, t)| t.kind == InterfaceTextureKind::Cube && dynamic.contains(&t.name))
        .map(|(i, _)| i)
        .collect()
}

/// A map's `_xform`: identity, then the shader's own animators at time 0
/// (`render_method_update_real_parameter`; the GL preview's `gen3_xform`).
fn xform(method: &RenderMethod, parameter: &str) -> [f32; 4] {
    let mut xform = [1.0, 1.0, 0.0, 0.0];
    let Some(found) = method.parameters.iter().find(|p| p.parameter_name == parameter) else {
        return xform;
    };
    for animated in &found.animated_parameters {
        let (Some(kind), Some(function)) = (animated.parameter_type, animated.function.as_ref()) else {
            continue;
        };
        let value = function.evaluate(0.0, 0.0);
        match kind.get() {
            RenderMethodAnimatedParameterType::ScaleUniform => xform[..2].fill(value),
            RenderMethodAnimatedParameterType::ScaleX => xform[0] = value,
            RenderMethodAnimatedParameterType::ScaleY => xform[1] = value,
            RenderMethodAnimatedParameterType::TranslationX => xform[2] = value,
            RenderMethodAnimatedParameterType::TranslationY => xform[3] = value,
            _ => {}
        }
    }
    xform
}

// ---------------------------------------------------------------------------
// The level's camera fx, atmosphere and selections

/// Where a level's tags are read from.
#[derive(Debug, Clone)]
pub struct LevelSource {
    pub tags_root: PathBuf,
    pub game: blam_tags::game::GameId,
    pub definitions_root: PathBuf,
    /// The editing kit's root folder as the kit names it (where Halo CE's
    /// Game Shaders find `shaders\fx`, Halo 2 its DXBC library). `None`:
    /// the tags folder's parent, as a kit is laid out by default.
    pub kit_root: Option<PathBuf>,
    /// The host the level is read and drawn for.
    pub host: crate::host::Host,
}

impl LevelSource {
    /// The level's tags as the level readers read them (the host's open
    /// documents in place of their files).
    pub fn tags(&self) -> blam_sim::tag_files::BackendTags {
        self.host.loose_tags(&self.tags_root, self.game, &self.definitions_root)
    }

    pub fn tag_source(&self) -> TagSource {
        TagSource::LooseFolder { root: self.tags_root.clone(), game: Some(self.game), definitions_root: self.definitions_root.clone() }
    }

    /// A reader of the level's tags that knows the kit's root
    /// ([`RenderLoader::kit_root`](crate::host::RenderLoader::kit_root)).
    pub fn reader(&self) -> blam_sim::tag_files::tag_loader::TagLoader {
        let mut loader = crate::host::loader(&self.host, &self.tag_source());
        crate::host::set_kit_root(&mut loader, self.kit_root.clone());
        loader
    }

    /// The kit's root folder: the one it names, else the tags folder's parent.
    pub fn kit_root(&self) -> Option<PathBuf> {
        self.kit_root.clone().or_else(|| self.tags_root.parent().map(std::path::Path::to_path_buf))
    }
}

/// The level state of `level`: probes and lightmaps from its BSPs; the
/// atmosphere, camera fx and per-cluster selections from E-H's assembly
/// (each tag through tool's postprocess, the palettes of the layer that owns
/// the cluster data); the skies' light read through `source`. What does not
/// read leaves a warning and its engine fallback.
pub fn halo3_level_state(level: &Level, assembly: &Halo3LevelAssembly, source: &LevelSource, warnings: &mut Vec<String>) -> Halo3LevelState {
    halo3_level_state_through(level, assembly, &source.tags(), warnings)
}

pub(crate) fn halo3_level_state_through(
    level: &Level,
    assembly: &Halo3LevelAssembly,
    provider: &blam_sim::tag_files::BackendTags,
    warnings: &mut Vec<String>,
) -> Halo3LevelState {
    let mut state = Halo3LevelState::default();
    for bsp in &level.bsps {
        let Some(lightmap) = &bsp.lightmap else { continue };
        if let Some(per_pixel) = blam_sim::render::lighting_interface::per_pixel_lightmap(lightmap) {
            state.lightmaps.push((bsp.index, per_pixel));
        }
        state.probe_bases.push((bsp.index, state.probes.len() as u32));
        state.probes.extend(blam_sim::render::lighting_interface::lightmap_probes(lightmap));
    }
    for bsp in &assembly.bsps {
        state.clusters.push((bsp.index, ClusterSelections { atmosphere: bsp.atmosphere_settings.clone(), camera_fx: bsp.camera_fx.clone() }));
    }
    state.atmosphere = assembly.atmosphere.as_ref().map(|a| LevelAtmosphere::from_tag(&a.parameters));
    let layers: Vec<CameraFxLayer> = assembly.camera_fx.tags.iter().map(|t| CameraFxLayer::from_tag(&t.settings)).collect();
    let layer = |i: Option<usize>| i.and_then(|i| layers.get(i)).copied();
    state.camera_fx.scenario = layer(assembly.camera_fx.scenario);
    state.camera_fx.default = layer(assembly.camera_fx.default);
    state.camera_fx.palette = assembly
        .camera_fx
        .palette
        .iter()
        .map(|entry| {
            let bits = u32::from(entry.force_exposure)
                | u32::from(entry.force_auto_exposure) << 1
                | u32::from(entry.override_exposure_bounds) << 2
                | u32::from(entry.bloom_override_applies(assembly.game)) << 3;
            let overrides = PaletteOverride::from_bits(bits, entry.forced_exposure, entry.exposure_bounds, entry.inherent_bloom, entry.bloom_intensity);
            (overrides, layer(entry.settings))
        })
        .collect();
    // `game_is_multiplayer() && atmosphere_palette.count <= 1` (Ares
    // `atmosphere.cpp:540`): the preview plays a scenario as its `type`.
    let multiplayer = match provider.read_tag_shared("scenario", &level.scenario.path) {
        Ok(tag) => tag.root().read_enum_name("type").is_some_and(|t| t.eq_ignore_ascii_case("multiplayer")),
        Err(error) => {
            warnings.push(format!("{}: the scenario's type: {error:?}", level.scenario.path));
            false
        }
    };
    state.single_cluster_atmosphere = multiplayer && assembly.atmosphere_palette.len() <= 1;
    state.skies = sky_lights(level, provider, warnings);
    if let Some(atmosphere) = &state.atmosphere {
        // A custom setting's sun is the camera BSP's sky's; the first BSP's
        // stands in (the custom sets are made once).
        let sun = camera_bsp_sun(level, &state.skies, level.bsps.first().map(|b| b.index));
        state.custom_fog = (0..atmosphere.settings.len() as i32).map(|i| atmosphere::custom_constants(atmosphere, i, sun)).collect();
    }
    state
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reach_m10_050_river_links_with_exact_sampler_groups() {
        use blam_shade::interface::{MAX_SAMPLERS, texture_binding_name};
        use blam_sim::tag_files::test_kits::kit_source;

        let Some(source) = kit_source(blam_tags::game::GameId::HaloReach) else { return };
        let host = crate::host::test_host();
        let definitions = blam_tags::test_kits::definitions_root();
        let mut materials = Halo3LayerMaterials::new(&host, &source, &definitions, Arc::default());
        let method = crate::render::render::MethodRef::Tag {
            group: "shader_water",
            path: r"levels\solo\m10\shaders\water\m10_050_river_fast",
        };
        let material = materials.make(&method, Halo3Vertex::World, "single_pass_per_pixel").expect("the river's linked water pass fits the sampler limit");
        let interface = material.pass.interface.as_deref().expect("linked interface");
        assert!(interface.samplers.len() as u32 <= MAX_SAMPLERS);
        assert!(interface.samplers.len() < interface.textures.len(), "the linked pass shares sampler slots");

        let binding = |name| interface.textures.iter().position(|texture| texture_binding_name(&texture.name).1 == name).expect("water texture");
        let scene = binding("scene_ldr_texture");
        let slope = binding("ps_tex_ripple_buffer_slope_height");
        let depth = binding("depth_buffer");
        assert_eq!(interface.textures[scene].sampler_slot, interface.textures[slope].sampler_slot);
        assert_eq!(material.textures[scene].sampler, SamplerState::bilinear_clamp());
        assert_eq!(material.textures[slope].sampler, SamplerState::bilinear_clamp());
        assert_eq!(material.textures[depth].sampler, SamplerState::point_clamp());
        let depth_slot = interface.textures[depth].sampler_slot;
        assert_eq!(interface.textures.iter().filter(|binding| binding.sampler_slot == depth_slot).count(), 1);

        let mut states = HashMap::new();
        for (binding, texture) in interface.textures.iter().zip(&material.textures) {
            if let Some(previous) = states.insert(binding.sampler_slot, texture.sampler) {
                assert_eq!(previous, texture.sampler, "{} shares an incompatible sampler", binding.name);
            }
        }
    }

    /// With the ODST kit: `hub_panels` (h100, sc100-sc150, l300; the
    /// `env_map_per_pixel` template `_0_2_0_1_7_1_0_0_0_0`) gives its
    /// `environment_map`, a cube sampler, the 2D `d_metal_hub_detail`.
    /// MCC binds that 2D view unchanged, which reads zero: the binding is a
    /// 1 × 1 cube of zeros in all six faces, reported, not white (an
    /// environment map of white made the panels glow). The control: the
    /// same image bound as 2D (its `detail_map`) is the stored image.
    #[test]
    fn odst_hub_panels_2d_environment_map_reads_zero() {
        use blam_sim::tag_files::test_kits::kit_source;
        let Some(source) = kit_source(blam_tags::game::GameId::Halo3Odst) else {
            eprintln!("odst_hub_panels_2d_environment_map_reads_zero: kit skipped (no ODST kit)");
            return;
        };
        let path = "levels\\atlas\\shared\\default\\bitmaps\\d_metal_hub_detail";
        let bound = |kind| BitmapSource { source: source.clone(), path: path.to_owned(), image: 0, kind }.load().expect("the detail map loads");
        let OwnedTexture::Raw { kind, width, height, bytes, .. } = bound(InterfaceTextureKind::Cube) else { panic!("bound as a cube: the zero stand-in") };
        assert_eq!((kind, width, height), (TextureKind::Cube, 1, 1));
        assert_eq!(bytes, vec![0u8; 24], "six faces of zero");
        assert!(kind_mismatches().iter().any(|(p, stored, b)| p == path && stored == "D2" && b == "Cube"), "the mismatch is reported");
        let OwnedTexture::Bitmap { kind, width, height, .. } = bound(InterfaceTextureKind::D2) else { panic!("the control: bound as 2D it is the stored image") };
        assert_eq!(kind, TextureKind::D2);
        assert!(width > 1 && height > 1, "the control: {width}x{height}");
    }

    /// With the Halo 3 kit: lockout's `metal_pipes` binds the level's
    /// cubemaps (`lockout_lockout_cubemaps`, a 128² DXT5 cube) as
    /// `flat_environment_map`, a 2D sampler (`env_map_from_flat_texture`).
    /// It goes up as face 0 with its mip chain: a 2D image whose bytes are
    /// the stored cube's slot 0 at each level, not the white stand-in. The
    /// control: bound as a cube it stays a cube of all six faces, and as a
    /// 3D texture it is the reported zero stand-in.
    #[test]
    fn lockout_cubemap_bound_as_2d_reads_face_0() {
        use blam_sim::tag_files::test_kits::kit_source;
        let Some(source) = kit_source(blam_tags::game::GameId::Halo3) else {
            eprintln!("lockout_cubemap_bound_as_2d_reads_face_0: kit skipped (no Halo 3 kit)");
            return;
        };
        let path = "levels\\dlc\\lockout\\lockout_lockout_cubemaps";
        let bound = |kind| BitmapSource { source: source.clone(), path: path.to_owned(), image: 0, kind }.load().expect("the cubemap loads");
        let OwnedTexture::Bitmap { kind, width, height, mips, bytes: face, order, format, .. } = bound(InterfaceTextureKind::D2) else { panic!("bound as 2D: a stand-in") };
        assert_eq!((kind, width, height, order), (TextureKind::D2, 128, 128, SubresourceOrder::ChainMajor));
        let OwnedTexture::Bitmap { kind: cube_kind, bytes: cube, order: cube_order, .. } = bound(InterfaceTextureKind::Cube) else { panic!("bound as a cube: a stand-in") };
        assert_eq!(cube_kind, TextureKind::Cube);
        let mut expected = Vec::new();
        for level in 0..mips {
            let at = blam_tags::bitmap::subresource_offset(format, 128, 128, mips, 6, cube_order, 0, level) as usize;
            let size = format.level_bytes(blam_tags::bitmap::format::mip_extent(128, level), blam_tags::bitmap::format::mip_extent(128, level)) as usize;
            expected.extend_from_slice(&cube[at..at + size]);
        }
        assert_eq!(face, expected, "face 0's chain");
        assert!(cube.len() >= 6 * face.len(), "the control: the cube keeps its six faces");
        assert!(matches!(bound(InterfaceTextureKind::D3), OwnedTexture::Raw { width: 1, height: 1, .. }), "the control: a 3D binding is the zero stand-in");
        assert!(kind_mismatches().iter().any(|(p, _, b)| p == path && b == "D3"), "the control's mismatch is reported");
    }

    /// The lit passes read the view's simple lights through the per-view
    /// globals (`simple_lights.fx`'s `simple_light_count` and
    /// `simple_lights`), kept across `update_view`, which replaces the rest.
    /// Control: with none set they read none.
    #[test]
    fn the_view_globals_carry_the_simple_lights() {
        use blam_sim::render::render_lights::SimpleLightRows;
        let view = blam_sim::camera::flying_camera::FlyingCamera::default().view([64, 64]);
        let state = Halo3LevelState::default();
        assert_eq!(halo3_global("simple_light_count", &view, &state.view()), Some(BlockValue::Int(0)), "control: none set");
        let mut rows = SimpleLightRows { count: 1, ..SimpleLightRows::default() };
        rows.rows[0] = [1.0, 2.0, 3.0, 0.5];
        state.set_simple_lights(rows);
        let globals = state.view();
        assert_eq!(halo3_global("simple_light_count", &view, &globals), Some(BlockValue::Int(1)));
        let Some(BlockValue::Floats(read)) = halo3_global("simple_lights", &view, &globals) else { panic!("the rows") };
        assert_eq!((read.len(), read[0]), (40, [1.0, 2.0, 3.0, 0.5]));
        // The decorators' vertex lights take the same list, the count as
        // `submit_simple_light_draw_list_to_vertex_shader` writes it.
        assert_eq!(halo3_global("v_simple_light_count", &view, &globals), Some(BlockValue::vec4([1.0, 0.0, 5.0, 0.0])));
        let Some(BlockValue::Floats(decorator)) = halo3_global("v_simple_lights", &view, &globals) else { panic!("the decorators' rows") };
        assert_eq!(decorator[0], [1.0, 2.0, 3.0, 0.5]);
        state.set_simple_lights(SimpleLightRows::default());
        assert_eq!(halo3_global("v_simple_light_count", &view, &state.view()), Some(BlockValue::vec4([0.0, 0.0, 5.0, 0.0])), "control: none");
    }
    use blam_shade::interface::UniformBlock;

    /// Structure and instanced geometry cull their back faces in the albedo
    /// and static-lighting passes (`c_structure_renderer`'s `_cull_mode_cw`;
    /// they drew both, and cyberdyne's back-to-back modular pieces fought
    /// black), with depth written then read as before; a blended part culls
    /// them too (`c_transparency_renderer::render`, MCC `0x1802A92EC`).
    #[test]
    fn structure_passes_and_transparents_cull_back_faces() {
        use crate::rasterizer::rasterizer_stipple_halo3::tests_fade;
        for (game, dithers) in [(GameId::Halo3, true), (GameId::Halo3Odst, false)] {
            let state = |entry, blend| structure_pass_state(Some(game), entry, blend);
            let albedo = state("albedo", None);
            assert_eq!((albedo.cull, albedo.depth_write), (CullKey::BACK, true));
            let lit = state("static_per_pixel", None);
            assert_eq!((lit.cull, lit.depth_write), (CullKey::BACK, false));
            let blend = blend_key(AlphaBlendMode::AlphaBlend);
            let blended = state("static_per_pixel", Some(blend));
            assert_eq!((blended.cull, blended.depth_write, blended.blend[0]), (CullKey::BACK, false, blend));
            // Every pass of a Halo 3 part tests its fade byte, blended ones
            // too; ODST's plain passes test nothing. Both write bits 5-7.
            for pass in [albedo, lit, blended] {
                assert_eq!(tests_fade(pass.stencil), dithers, "{game:?}");
                assert_eq!(pass.stencil.state().write_mask, 0xE0);
            }
        }
        assert_eq!(structure_albedo_state(), structure_pass_state(Some(GameId::Halo3), "albedo", None));
    }

    /// Halo 3's foliage draws from behind with back faces culled: the game
    /// culls every opaque structure and instance part (`render_mesh_part`
    /// sets no cull of its own, halo3.dll), so its leaf cards carry their
    /// back faces as triangles of their own. Riverworld's tree leaf cards
    /// (`riverworld_tree_leafa/b/c`, `rmfl`) are wound both ways: every
    /// triangle has a twin on the same corners wound the other way (the bark,
    /// a closed trunk, has none). Control: cyberdyne's
    /// `modpiece_nobraces_01` brace (instance 19) is one-sided, and its
    /// back face lay on instance 4's front face and fought it.
    #[test]
    fn foliage_is_wound_both_ways_and_the_brace_is_not() {
        use crate::main::main_game::LevelRequest;
        use crate::main::main_game::load_level;
        use crate::render::render_structure::InstanceOrigin;
        use crate::render::render_structure::LevelScene;
        use crate::render::render_structure::mesh_vertex_position;
        use crate::render::render_instance::DrawableTags;
        use crate::render::render_mesh::PartKind;
        use blam_tags::game::GameId;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
        let file = tags.join("levels/multi/riverworld/riverworld.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let load = |name: &str| {
            load_level(LevelRequest { host: crate::host::test_host(),
                tags_root: tags.clone(),
                kit_root: None,
                game: GameId::Halo3,
                definitions_root: blam_tags::test_kits::definitions_root(),
                scenario: format!("levels\\multi\\{name}\\{name}"),
                document: None,
                selection: None,
            })
            .expect("the level loads")
        };
        // Per material path: (triangles, triangles with a reversed twin).
        fn survey(loaded: &LevelScene, level: &blam_sim::scenario::scenario_zone_state::Level, only: Option<u16>) -> HashMap<String, (usize, usize)> {
            let scene = &loaded.scene;
            let halo3 = loaded.halo3.as_ref().expect("a Halo 3 level");
            let mut out: HashMap<String, (usize, usize)> = HashMap::new();
            for (i, instance) in scene.instances.iter().enumerate() {
                if !instance.tags.intersects(DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE)) {
                    continue;
                }
                if let Some(index) = only
                    && !matches!(loaded.origins.get(i), Some(InstanceOrigin::Instance { index: at, .. }) if *at == index) {
                        continue;
                    }
                let desc = &scene.meshes[instance.mesh.0 as usize].desc;
                let key = |v: usize| mesh_vertex_position(desc, v).map(|c| (c * 1000.0).round() as i32);
                let mut wound: std::collections::HashSet<[[i32; 3]; 3]> = std::collections::HashSet::new();
                for tri in desc.indices.as_chunks::<3>().0 {
                    wound.insert([key(tri[0] as usize), key(tri[1] as usize), key(tri[2] as usize)]);
                }
                for part in desc.parts.iter().filter(|p| p.kind == PartKind::Opaque) {
                    let Some(path) = halo3.material_origin.get(part.material.0 as usize).and_then(|&(bsp, local)| {
                        level.bsps.iter().find(|b| b.index == bsp).and_then(|b| b.structure.materials.get(usize::from(local))).map(|m| m.path.to_ascii_lowercase())
                    }) else {
                        continue;
                    };
                    let start = part.index_start as usize;
                    let end = (start + part.index_count as usize).min(desc.indices.len());
                    let entry = out.entry(path).or_default();
                    for tri in desc.indices[start..end].as_chunks::<3>().0 {
                        let [a, b, c] = [key(tri[0] as usize), key(tri[1] as usize), key(tri[2] as usize)];
                        entry.0 += 1;
                        if [[a, c, b], [c, b, a], [b, a, c]].iter().any(|t| wound.contains(t)) {
                            entry.1 += 1;
                        }
                    }
                }
            }
            out
        }
        let riverworld = load("riverworld");
        let foliage = survey(&riverworld.scene, &riverworld.level, None);
        let leafy: Vec<_> = foliage.iter().filter(|(path, _)| path.contains("leaf")).collect();
        for (path, (all, twinned)) in &leafy {
            println!("riverworld {path}: {twinned} of {all} triangles have a reversed twin");
        }
        assert!(!leafy.is_empty(), "riverworld's structure names its tree leaf materials");
        for (path, (all, twinned)) in &leafy {
            assert!(*twinned * 10 >= *all * 9, "{path}: {twinned} of {all} triangles wound both ways");
        }
        let cyberdyne = load("cyberdyne");
        let brace = survey(&cyberdyne.scene, &cyberdyne.level, Some(19));
        let (all, twinned) = brace.get("levels\\multi\\cyberdyne\\shaders\\cyberdyne_modular_piece_brace").copied().expect("instance 19's brace");
        assert_eq!(cyberdyne.level.bsps.len(), 1, "cyberdyne is one BSP: instance 19 is BSP 0's");
        println!("cyberdyne instance 19 brace: {twinned} of {all} triangles have a reversed twin");
        assert!(all > 0 && twinned == 0, "the brace is one-sided: {twinned} of {all}");
    }

    /// A level method's parameter that runs on the clock takes the draw's
    /// time over its baked value (the live view's water and scrolling maps:
    /// they held their time-0 value); a name no animation writes is left to
    /// the baked value (control), and one with no baked value starts at
    /// zero as the object view's does.
    #[test]
    fn a_methods_clocked_parameter_follows_the_draws_time() {
        use blam_sim::render::parameter_animation_gen3::Gen3Clock;
        // Identity mapped through [0, 1]: the output is the input.
        let mut bytes = [0u8; 32];
        bytes[8..12].copy_from_slice(&1.0f32.to_le_bytes());
        let scroll = Gen3Animation {
            uniform: "UserParameter_base_map_xform".to_owned(),
            writes: Gen3Animated::Third,
            function: blam_tags::TagFunction::parse(&bytes).expect("a 32-byte identity"),
            input: String::new(),
            range: String::new(),
            period: 4.0,
            clock: Gen3Clock::IndexShift,
        };
        assert!(scroll.moves(), "no input names: it runs on the clock");
        let animations = [scroll];
        let base = BlockValue::vec4([2.0, 3.0, 0.0, 0.5]);
        let at = |base: Option<&BlockValue>, t: f32| -> [f32; 4] {
            let Some(BlockValue::Floats(rows)) = animated(base, &animations, "UserParameter_base_map_xform", t) else { panic!("an animated value") };
            rows[0]
        };
        let early = at(Some(&base), 1.0);
        let late = at(Some(&base), 2.0);
        assert!((early[2] - 0.25).abs() < 1e-6 && (late[2] - 0.5).abs() < 1e-6, "{early:?} {late:?}");
        assert_eq!([early[0], early[1], early[3]], [2.0, 3.0, 0.5], "only the translation it writes moves");
        assert_eq!([late[0], late[1], late[3]], [2.0, 3.0, 0.5]);
        assert!(animated(Some(&base), &animations, "UserParameter_other_map_xform", 1.0).is_none(), "nothing writes it");
        let unbaked = at(None, 1.0);
        assert_eq!([unbaked[0], unbaked[1], unbaked[3]], [0.0, 0.0, 0.0]);
    }

    #[test]
    fn level_block_patches_current_draw_values_over_baked_constants() {
        use blam_shade::interface::UniformBlock;
        use crate::render::render_mesh::MeshId;
        use crate::render::render_scene::InstanceMotion;
        use std::sync::atomic::AtomicUsize;

        #[derive(Default)]
        struct Moving(AtomicUsize);
        impl InstanceMotion for Moving {
            fn transform_at(&self, time: f32) -> Option<[f32; 12]> {
                self.0.fetch_add(1, Ordering::Relaxed);
                (time > 0.0).then(|| blam_tags::math::matrix_math::scale_translation(1.0, [time, 2.0, 3.0]))
            }
        }

        let member = |name: &str, offset, count| UniformMember { name: name.into(), ty: ValueType::Vec4, offset, stride: 16, count };
        let interface = Arc::new(WgpuInterface {
            block: Some(UniformBlock {
                size: 144,
                members: vec![
                    member("Nodes", 0, 3),
                    member("p_lighting_constant_0", 48, 1),
                    member("p_lightmap_compress_constant_1", 64, 1),
                    member("v_atmosphere_constant_extra", 80, 1),
                    member("Camera_Position", 96, 1),
                    member("ps_global_viewport_res", 112, 1),
                    member(crate::render_methods::render_method_submit_reach::TREE_ANIMATION_COEFF, 128, 1),
                ],
            }),
            ..Default::default()
        });
        let method = Method {
            definition: Arc::default(), options: Vec::new(),
            params: [("Camera_Position".to_owned(), BlockValue::vec4([42.0; 4]))].into(),
            animations: Arc::from([]), frames: Arc::from([]), bitmaps: HashMap::new(),
            dynamic: Vec::new(), fog: Fog::View, sort_layer: SortLayer::NORMAL,
        };
        let mut state = Halo3LevelState::default();
        state.probes.push(ProbeLighting { constants: [[6.0; 4]; 10], ..ProbeLighting::engine_default() });
        state.lightmaps.push((1, PerPixelLightmap {
            lightprobe: String::new(), intensity: String::new(), compress: [[12.0; 4]; 3], using_dxt: false,
        }));
        let plan = LevelBlock::new(&interface, &method, state.lightmap(1));
        assert_eq!(&plan.baked[64..68], &12.0f32.to_le_bytes());
        assert_eq!(&plan.baked[96..100], &42.0f32.to_le_bytes());
        let motion = Arc::new(Moving::default());
        let mut scene = crate::render::render_scene::Scene::default();
        scene.instances.push(Instance {
            mesh: MeshId(0), transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
            lighting: InstanceLighting::Probe(0), cubemap: None, fade: Default::default(),
            cluster: Some((0, 0)), tags: DrawableTags::INSTANCE, pick: crate::render::render_instance::PickId(0),
        });
        scene.moving.insert(0, motion.clone());
        let pass = PassRef { vertex: ShaderId(0), fragment: None, layout: base_layout().id(), interface: Some(interface.clone()), state: PassState::opaque() };
        let mut check = |time: f32, width: u32| {
            scene.constants.view.time = time;
            let view = View { size: [width, 180], ..View::default() };
            let draw = DrawContext { stage: "test", view: &view, scene: &scene, instance: 0, instances: &[0], mesh: MeshId(0), part: 0, pass: &pass };
            let values = MethodValues { params: &method.params, animations: &method.animations, time, fog: method.fog, bsp: Some(1), state: &state };
            let globals = Halo3ViewGlobals { atmosphere: [[time; 4]; 7], ..Halo3ViewGlobals::default() };
            let before = motion.0.load(Ordering::Relaxed);
            let actual = plan.write(&interface, &values, &draw, &globals);
            assert_eq!(motion.0.load(Ordering::Relaxed), before + 1, "Nodes and probe share the current instance lookup");
            let instance = scene.instance_now(0);
            assert_eq!(actual, write_block(&interface, |name| values.value(name, instance.as_deref(), &view, &globals)));
            actual
        };
        let absent = check(0.0, 320);
        let present = check(2.0, 640);
        assert_ne!(&absent[..64], &present[..64], "current placement and probe");
        assert_ne!(&absent[80..96], &present[80..96], "current fog");
        assert_ne!(&absent[112..144], &present[112..144], "current viewport and tree timer");
    }

    /// A level method's image choice binds the image its frame animation
    /// picks at the draw's time (`render_method_submit_volatile_per_node`):
    /// identity over [0, 4] on a 4 s period among 4 images is image ⌊t⌋ mod 4,
    /// each image its own texture key. Controls: the texture no choice binds
    /// stays as built, a choice the material does not have changes nothing,
    /// and a choice reading an object function does not run on the clock (the
    /// level keeps the tag's image for it).
    #[test]
    fn a_methods_image_choice_follows_the_draws_time() {
        use blam_sim::render::parameter_animation_gen3::Gen3Clock;
        let mut bytes = [0u8; 32];
        bytes[8..12].copy_from_slice(&4.0f32.to_le_bytes());
        let choice = |input: &str| Gen3Animation {
            uniform: "UserParameterTexture_base_map".to_owned(),
            writes: Gen3Animated::Frame,
            function: blam_tags::TagFunction::parse(&bytes).expect("a 32-byte identity"),
            input: input.to_owned(),
            range: String::new(),
            period: 4.0,
            clock: Gen3Clock::IndexShift,
        };
        assert!(choice("").moves(), "no input names: it runs on the clock");
        assert!(!choice("variant").moves(), "an object function: not the clock's");
        let frames = [MethodFrame { animation: choice(""), count: 4 }];
        let images: Vec<MaterialTexture> = (0..4u8).map(|i| constant_texture(InterfaceTextureKind::D2, [i, 0, 0, 255])).collect();
        let still = constant_texture(InterfaceTextureKind::D2, [9, 9, 9, 255]);
        let framed = [FramedBinding { position: 1, frame: 0, images: images.clone() }];
        let at = |t: f32| -> Vec<MaterialTexture> {
            let mut textures = vec![still.clone(), images[0].clone()];
            draw_frames(&mut textures, &framed, &frames, t);
            textures
        };
        for (t, want) in [(0.0, 0), (1.0, 1), (2.5, 2), (3.0, 3), (5.0, 1)] {
            let drawn = at(t);
            assert_eq!(drawn[1].key, images[want].key, "t = {t}");
            assert_eq!(drawn[0].key, still.key, "the unchosen texture stays (t = {t})");
        }
        assert_ne!(at(1.0)[1].key, at(2.0)[1].key, "a key per image");
        let mut textures = vec![still.clone(), images[0].clone()];
        draw_frames(&mut textures, &[FramedBinding { position: 1, frame: 3, images: images.clone() }], &frames, 1.0);
        assert_eq!(textures[1].key, at(0.0)[1].key, "a choice it does not have");
    }

    #[test]
    fn halo3_level_warmup_visits_every_linked_frame_index_image() {
        use blam_shade::interface::TextureBinding;

        let image = |kind, index| constant_texture(kind, [index, 0, 0, 255]);
        let make_pass = |kind, first| {
            let interface = WgpuInterface {
                textures: vec![
                    TextureBinding { name: "stationary".into(), kind: InterfaceTextureKind::D2, binding: 0, sampler_slot: 0 },
                    TextureBinding { name: "animated".into(), kind, binding: 1, sampler_slot: 1 },
                ],
                ..Default::default()
            };
            MaterialPass {
                pass: PassRef { vertex: ShaderId(0), fragment: None, layout: base_layout().id(), interface: Some(Arc::new(interface)), state: PassState::opaque() },
                textures: vec![image(InterfaceTextureKind::D2, 255), image(kind, first)],
                block: LevelBlock::default(),
                dynamic: Vec::new(),
                framed: vec![FramedBinding { position: 1, frame: 0, images: vec![image(kind, first), image(kind, first + 1)] }],
                fade_depth: Vec::new(),
                stages: Vec::new(),
            }
        };
        let material = Halo3LevelMaterial {
            lighting: Halo3Lighting::Probe, bsp: 0, transparent: false, vertex: VertexKind::World,
            passes: [
                (("albedo", VertexKind::World), make_pass(InterfaceTextureKind::D2, 0)),
                (("static_sh", VertexKind::World), make_pass(InterfaceTextureKind::Cube, 2)),
            ].into(),
            params: Arc::default(), animations: Arc::from([]), frames: Arc::from([]),
            fog: Fog::View, sort_layer: SortLayer::NORMAL, state: Arc::default(),
            plain: PlainMaterial::new([0.0; 4]), layout: base_layout().id(),
        };
        let mut visited = 0;
        material.animated_images(&mut |texture, kind| {
            let (first, end) = match kind {
                InterfaceTextureKind::D2 => (0, 2),
                InterfaceTextureKind::Cube => (2, 4),
                _ => panic!("unexpected linked texture kind"),
            };
            let index = (first..end).find(|&i| texture.key == image(kind, i).key).expect("a linked animation image");
            assert_eq!(visited & (1 << index), 0);
            visited |= 1 << index;
        });
        assert_eq!(visited, 0b1111);
    }

    #[test]
    fn halo3_bunkerworld_monitor_shaders_select_their_authored_images() {
        let Some(source) = blam_sim::tag_files::test_kits::kit_source(blam_tags::game::GameId::Halo3) else { return };
        let host = crate::host::test_host();
        let reader = crate::host::loader(&host, &source);
        let mut shaders = Halo3Shaders::new(&host, &source);
        for (image, suffix) in ['a', 'b', 'c', 'd', 'e', 'f'].into_iter().enumerate() {
            let path = format!(r"levels\dlc\bunkerworld\shaders\bunker_tech_screen_{suffix}");
            let tag = reader.load(&path, "shader", *b"rmsh").expect("stock bunkerworld monitor shader");
            let method = RenderMethod::from_tag(&tag).unwrap();
            let resolved = resolve_method(&reader, &mut shaders, &path, &method).unwrap();
            let name = "UserParameterTexture_base_map";
            let (bitmap, selected, _) = resolved.bitmaps.get(name).expect("the monitor's base map");
            assert_eq!(bitmap, r"objects\levels\solo\020_base\bitmaps\monitor_screens");
            assert_eq!(*selected, image as i16, "{path}");
            assert!(!resolved.frames.iter().any(|frame| frame.animation.uniform == name), "constant choices do not need per-draw swaps");
        }
    }

    fn member(name: &str, ty: ValueType, offset: u32, stride: u32, count: u32) -> UniformMember {
        UniformMember { name: name.to_owned(), ty, offset, stride, count }
    }

    fn floats(bytes: &[u8], at: usize, n: usize) -> Vec<f32> {
        (0..n).map(|k| f32::from_le_bytes(bytes[at + 4 * k..at + 4 * k + 4].try_into().unwrap())).collect()
    }

    /// The block writer puts each value where std140 does: vectors,
    /// widened scalar arrays (stride 16), matrices by column, bools as
    /// integers, and leaves what the lookup does not know zero.
    #[test]
    fn blocks_are_written_by_name_in_std140() {
        let interface = WgpuInterface {
            block: Some(UniformBlock {
                size: 192,
                members: vec![
                    member("View_Projection", ValueType::Mat4, 0, 0, 1),
                    member("g_exposure", ValueType::Vec4, 64, 0, 1),
                    member("scales", ValueType::Float, 80, 16, 3),
                    member("v_always_true", ValueType::UInt, 128, 0, 1),
                    member("unknown", ValueType::Vec4, 144, 0, 1),
                    member("count", ValueType::Float, 160, 0, 1),
                ],
            }),
            ..Default::default()
        };
        let m: Mat4 = std::array::from_fn(|c| std::array::from_fn(|r| (c * 4 + r) as f32));
        let bytes = write_block(&interface, |name| match name {
            "View_Projection" => Some(BlockValue::mat4(&m)),
            "g_exposure" => Some(BlockValue::vec4([1.0, 2.0, 3.0, 4.0])),
            "scales" => Some(BlockValue::Floats(vec![[5.0; 4], [6.0; 4], [7.0; 4]])),
            "v_always_true" => Some(BlockValue::Int(1)),
            "count" => Some(BlockValue::Int(3)),
            _ => None,
        });
        assert_eq!(bytes.len(), 192);
        assert_eq!(floats(&bytes, 0, 4), [0.0, 1.0, 2.0, 3.0], "column 0");
        assert_eq!(floats(&bytes, 48, 4), [12.0, 13.0, 14.0, 15.0], "column 3");
        assert_eq!(floats(&bytes, 64, 4), [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(floats(&bytes, 80, 1), [5.0]);
        assert_eq!(floats(&bytes, 96, 1), [6.0], "a widened array strides 16");
        assert_eq!(floats(&bytes, 84, 1), [0.0], "only the first component of a scalar element");
        assert_eq!(u32::from_le_bytes(bytes[128..132].try_into().unwrap()), 1);
        assert_eq!(floats(&bytes, 144, 4), [0.0; 4]);
        assert_eq!(floats(&bytes, 160, 1), [3.0], "an integer into a float member converts");
    }

    /// Node 0 is the instance's matrix as rows: a point through the rows is
    /// the transform's point.
    #[test]
    fn node_rows_transform_like_the_instance() {
        let t = blam_tags::math::matrix_math::scale_translation(2.0, [10.0, 20.0, 30.0]);
        let rows = node_rows(&t);
        let p = [1.0f32, 2.0, 3.0, 1.0];
        let moved: Vec<f32> = rows.iter().map(|r| r.iter().zip(p).map(|(a, b)| a * b).sum()).collect();
        assert_eq!(moved, blam_tags::math::matrix_math::transform_point(&t, [1.0, 2.0, 3.0]).to_vec());
    }

    /// The pass's view-projection is the camera's with clip y turned over
    /// (as B-2's plain vertex stage turns it), and no GL fix-up under direct
    /// depth; in the GL form z becomes `(z + w)/2`.
    #[test]
    fn the_view_projection_turns_y_and_fixes_z_only_for_gl() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::render::render_view::mat_vec;
        let camera = FlyingCamera { position: blam_tags::math::RealPoint3d { x: 1.0, y: 2.0, z: 3.0 }, yaw: 0.4, pitch: -0.2, fov_y: 1.0, speed: 1.0 };
        let view = camera.view([320, 200]);
        assert_eq!(view.depth, DepthConvention::Direct);
        let p = [20.0, 9.0, -1.0, 1.0];
        let plain = mat_vec(&view.view_projection(), p);
        let ours = mat_vec(&halo3_view_projection(&view), p);
        assert_eq!([ours[0], ours[2], ours[3]], [plain[0], plain[2], plain[3]]);
        assert_eq!(ours[1], -plain[1]);
        let gl = View { depth: DepthConvention::GlFixup, ..view };
        let fixed = mat_vec(&halo3_view_projection(&gl), p);
        assert!((fixed[2] - (plain[2] + plain[3]) * 0.5).abs() < 1e-4);
    }

    #[test]
    fn globals_answer_by_name() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        let view = FlyingCamera { position: blam_tags::math::RealPoint3d { x: 1.0, y: 2.0, z: 3.0 }, yaw: 0.0, pitch: 0.0, fov_y: 1.0, speed: 1.0 }.view([640, 480]);
        let g = Halo3ViewGlobals::default();
        assert_eq!(halo3_global("Camera_Position", &view, &g), Some(BlockValue::vec4([1.0, 2.0, 3.0, 0.0])));
        // Yaw 0 looks down +x; left is +y.
        let Some(BlockValue::Floats(left)) = halo3_global("Camera_Left", &view, &g) else { panic!() };
        assert!((left[0][1] - 1.0).abs() < 1e-5, "{left:?}");
        assert_eq!(halo3_global("g_exposure", &view, &g), Some(BlockValue::vec4(CameraFxValues::default().g_exposure())));
        assert_eq!(halo3_global("v_atmosphere_constant_1", &view, &g), Some(BlockValue::vec4([-1.0; 4])), "disabled by default");
        assert_eq!(halo3_global("v_atmosphere_constant_extra", &view, &g), Some(BlockValue::vec4([0.0; 4])));
        assert_eq!(halo3_global("actually_calc_albedo", &view, &g), Some(BlockValue::Int(1)));
        assert_eq!(halo3_global("no_such_uniform", &view, &g), None);
    }

    /// F17 R-MAT: a state Reach's layers borrow (runtime decals, water,
    /// underwater fog) answers `g_exposure` by Reach's rule (`2^S / 8`), and
    /// keeps it through a view update; Halo 3's own state does not (control).
    #[test]
    fn reachs_layer_state_answers_reachs_exposure() {
        use blam_sim::render::render_exposure::stops_alt_exposure;
        use blam_sim::render::render_exposure::stops_exposure;
        use blam_sim::camera::flying_camera::FlyingCamera;
        let view = FlyingCamera { position: blam_tags::math::RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, yaw: 0.0, pitch: 0.0, fov_y: 1.0, speed: 1.0 }.view([640, 480]);
        let state = Halo3LevelState::default();
        let halo3 = halo3_global("g_exposure", &view, &state.view());
        state.set_reach_exposure();
        let stops = state.view().camera_fx.stops();
        assert_eq!(halo3_global("g_exposure", &view, &state.view()), Some(BlockValue::vec4(stops_exposure(stops))));
        assert_eq!(halo3_global("g_alt_exposure", &view, &state.view()), Some(BlockValue::vec4(stops_alt_exposure(stops))));
        assert_ne!(halo3, Some(BlockValue::vec4(stops_exposure(stops))), "Halo 3's rule differs");
        state.set_camera_fx(CameraFxValues::default());
        assert!(state.view().reach_exposure, "the rule outlives a camera-fx update");
    }

    /// F10-SKYATM: a render method's fog (`render_method_submit_volatile_per_shader`):
    /// the view's constants, none for `don't fog me`, its custom setting
    /// alone for `use custom setting` (none past the block); the debug
    /// switch unfogs them all. The view's set and the custom set differ, so
    /// each branch is seen.
    #[test]
    fn fog_constants_follow_the_method_flags() {
        let setting = |rayleigh: f32| atmosphere::AtmosphereValues {
            enabled: true,
            override_sun: true,
            pitch: 45.0,
            intensity: 5.0,
            color: [1.0; 3],
            rayleigh_height: 150.0,
            mie_height: 5.0,
            max_fog_thickness: 65536.0,
            beta_m: [rayleigh; 3],
            beta_p: [0.002; 3],
            beta_m_theta: [rayleigh * 0.06; 3],
            beta_p_theta: [0.0005; 3],
            ..Default::default()
        };
        let level = LevelAtmosphere { search_radius: 25.0, falloff_start: 5.0, falloff_power: 2.0, settings: vec![setting(0.0007), setting(0.0015)], ..Default::default() };
        let state = Halo3LevelState {
            custom_fog: (0..2).map(|i| atmosphere::custom_constants(&level, i, None)).collect(),
            atmosphere: Some(level.clone()),
            ..Default::default()
        };
        let globals = Halo3ViewGlobals { atmosphere: atmosphere::view_constants(&level, Some(0), None), ..Halo3ViewGlobals::default() };
        assert_eq!(state.fog_constants(Fog::View, &globals), globals.atmosphere);
        assert_eq!(state.fog_constants(Fog::Off, &globals), atmosphere::DISABLED);
        assert_eq!(state.fog_constants(Fog::Custom(1), &globals), state.custom_fog[1]);
        assert_ne!(state.custom_fog[1], globals.atmosphere, "the custom setting is not the view's");
        assert_eq!(state.fog_constants(Fog::Custom(2), &globals), atmosphere::DISABLED, "past the block");
        assert_eq!(state.fog_constants(Fog::Custom(-1), &globals), atmosphere::DISABLED);
        state.set_fog_disabled(true);
        for fog in [Fog::View, Fog::Custom(1)] {
            assert_eq!(state.fog_constants(fog, &globals), atmosphere::DISABLED, "{fog:?} under the switch");
        }
        state.set_fog_disabled(false);
        assert_eq!(state.fog_constants(Fog::Custom(1), &globals), state.custom_fog[1]);
    }

    /// The vertex layouts sit at the emitter's fixed locations, and records
    /// are as long as their layout's stride.
    #[test]
    fn layouts_follow_the_semantic_table() {
        for (location, semantic) in [
            (POSITION, "POSITION0"),
            (NORMAL, "NORMAL0"),
            (TEXCOORD0, "TEXCOORD0"),
            (TANGENT, "TANGENT0"),
            (BINORMAL, "BINORMAL0"),
            (TEXCOORD1, "TEXCOORD1"),
            (TEXCOORD3, "TEXCOORD3"),
            (TEXCOORD3 + 4, "TEXCOORD7"),
        ] {
            assert_eq!(blam_shade::hlsl::wgpu_layout::attribute_location(semantic), Some(location), "{semantic}");
        }
        let base = base_layout();
        assert_eq!(base.attributes.iter().map(|a| a.format.size()).sum::<u32>(), base.stride);
        let pv = per_vertex_layout();
        assert_eq!(pv.attributes.iter().map(|a| a.format.size()).sum::<u32>(), pv.stride);
        assert_ne!(base.id(), pv.id());
        // B-2's plain shader reads position, normal and a texcoord at 0, 1, 2.
        let plain = VertexLayout::plain();
        for a in &plain.attributes {
            assert!(base.attributes.iter().any(|b| b.location == a.location && b.format == a.format));
        }
        let mesh = crate::render::render_structure::test_triangle(
            blam_sim::geometry::geometry_definitions::MeshOwner::Cluster(0),
            0,
            0.0,
            blam_tags::render_model::GeometryPartType::OpaqueNonShadowing,
        );
        assert_eq!(vertex_records(&mesh, None, None).len(), 3 * BASE_STRIDE);
        let block = PerVertexBlock { halves: vec![0; 45], stride: 15, ..Default::default() };
        assert_eq!(vertex_records(&mesh, None, Some((&block, 0))).len(), 3 * PER_VERTEX_STRIDE);
        // A per-pixel instance's own texcoords replace the mesh's.
        let uvs = [RealPoint2d { x: 0.5, y: 0.25 }; 3];
        let records = vertex_records(&mesh, Some(&uvs), None);
        assert_eq!(floats(&records, 56, 2), [0.5, 0.25]);
    }

    #[test]
    fn layers_are_moved_past_the_scene() {
        use crate::render::render::tests::cube;
        use crate::render::render::tests::material;
        use crate::render::render::tests::place;
        let mut scene = Halo3Scene::default();
        scene.scene.meshes.push(cube(MaterialId(0), crate::render::render_mesh::PartKind::Opaque, 1.0));
        scene.scene.materials.push(material([1.0; 4]));
        scene.scene.instances.push(place(0, blam_tags::math::matrix_math::IDENTITY_TRANSFORM, 0));
        let layer = Halo3Layer {
            name: "test",
            meshes: vec![cube(MaterialId(0), crate::render::render_mesh::PartKind::Opaque, 2.0)],
            materials: vec![material([0.0, 1.0, 0.0, 1.0])],
            instances: vec![place(0, blam_tags::math::matrix_math::IDENTITY_TRANSFORM, 9)],
            stages: vec![(Halo3Slot::Water, draw_stage("water", vec![TargetRef::Hdr], PassFilter::All, EntryName("water"), DrawOrder::StateSorted))],
            ..Default::default()
        };
        scene.add_layer(layer);
        assert_eq!(scene.scene.instances[1].mesh.0, 1, "the layer's mesh 0 is the scene's 1");
        assert_eq!(scene.scene.meshes[1].desc.parts[0].material, MaterialId(1));
        let frame = halo3_frame(&CameraFxValues::default().post_chain(), &scene.stages, &scene.shaders);
        let names: Vec<&str> = frame.stages.iter().map(|s| s.name).collect();
        let water = names.iter().position(|n| *n == "water").unwrap();
        let lit = names.iter().position(|n| *n == "halo3 static lighting").unwrap();
        let transparents = names.iter().position(|n| *n == "halo3 transparents").unwrap();
        assert!(lit < water && water < transparents, "{names:?}");
        assert_eq!(frame.stages.last().unwrap().targets.color, vec![TargetRef::Ldr], "the composite writes LDR");
        // The post chain's fourteen (the threshold's two, the bloom's ten, the
        // exposure surface's meter and the composite) and the albedo copy.
        assert_eq!(frame.shaders.len(), 15);
        // `copy_albedo_pc`: the albedo copy into the lit target opens the
        // static lighting, after the albedo stage and every layer of it
        // (the decorators); the control, the layer's water, comes after.
        let copy = names.iter().position(|n| *n == ALBEDO_COPY).unwrap_or_else(|| panic!("{names:?}"));
        let albedo = names.iter().position(|n| *n == "halo3 albedo").unwrap();
        assert!(albedo < copy && copy + 1 == lit && copy < water, "{names:?}");
        // `render_albedo_decals`: the objects' decals right after the
        // albedo, ahead of every albedo layer (the structure's decals).
        assert_eq!(names.get(albedo + 1), Some(&OBJECT_ALBEDO_DECALS_STAGE), "{names:?}");
        let decals = &frame.stages[albedo + 1];
        assert!(decals.depth_read_only && decals.select.tags == DrawableTags::OBJECT && decals.entry == crate::render_methods::render_method_submit::DECAL);
        assert_eq!(frame.stages[copy].targets.color, vec![TargetRef::Hdr]);
        assert_eq!(frame.stages[copy].targets.inputs, vec![ALBEDO_TARGET]);
        // No two targets share a name; targets of one format and size are
        // told apart by ordinal: the dark target is 8-bit sRGB as the albedo
        // is (ordinals 0 and 1), the bloom source is f32, bloom a, bloom b
        // and the scene copy are 16F (ordinals 0, 1, 2); then the 1 × 1
        // exposure surface and the game's own-size levels (Ares
        // `rasterizer_render_targets.cpp`): `aux_small`/`aux_small2` 16F at a
        // quarter (0, 1), the threshold's small source f32 (0),
        // `aux_tiny`/`aux_tiny2` (0, 1), `aux_mini`/`aux_mini2` (0, 1).
        let names_of: std::collections::HashSet<_> = frame.targets.iter().map(|t| t.name).collect();
        assert_eq!(names_of.len(), frame.targets.len(), "two frame targets of one name");
        assert_eq!(frame.target_ordinals([1280, 720]), vec![0, 0, 1, 0, 0, 1, 2, 0, 0, 1, 0, 0, 1, 0, 1]);
        // Every full-screen stage's shader is in the frame's list.
        for stage in &frame.stages {
            if let Some(id) = stage.kind.full_screen_shader() {
                assert!(frame.shaders.iter().any(|s| s.id() == id), "{}", stage.name);
                assert!(stage.targets.inputs.iter().all(|i| !stage.targets.color.contains(i)), "{} reads what it writes", stage.name);
            }
        }
    }

    /// Frame textures by the names the passes give them; a bitmap's name is
    /// not one.
    #[test]
    fn frame_textures_are_named_as_the_passes_name_them() {
        assert_eq!(frame_texture_named("scene_ldr_texture").and_then(|t| t.frame_target()), Some(SCENE_COPY));
        assert_eq!(frame_texture_named("GlobalTexture_depth_buffer").and_then(|t| t.frame_target()), Some(TargetRef::Depth));
        assert_eq!(frame_texture_named("tex_scene_depth").and_then(|t| t.frame_target()), Some(TargetRef::Depth));
        assert_eq!(frame_texture_named("normal_texture").and_then(|t| t.frame_target()), Some(NORMAL_TARGET));
        assert!(frame_texture_named("UserParameterTexture_base_map").is_none());
    }

    /// The structure's lit passes read the albedo stage's two targets back;
    /// the frame's other targets (depth, the scene copy), a bitmap and a
    /// binding of another kind are not answered here.
    #[test]
    fn structure_lit_passes_read_the_albedo_stage_targets() {
        let target = |name: &str, kind| albedo_stage_texture(name, kind).and_then(|t| t.frame_target());
        assert_eq!(target("albedo_texture", InterfaceTextureKind::D2), Some(ALBEDO_TARGET));
        assert_eq!(target("normal_texture", InterfaceTextureKind::D2), Some(NORMAL_TARGET));
        assert_eq!(target("GlobalTexture_albedo_texture", InterfaceTextureKind::D2), Some(ALBEDO_TARGET));
        for name in ["depth_buffer", "scene_ldr_texture", "UserParameterTexture_base_map", "lightprobe_texture_array"] {
            assert!(albedo_stage_texture(name, InterfaceTextureKind::D2).is_none(), "{name}");
        }
        assert!(albedo_stage_texture("albedo_texture", InterfaceTextureKind::Cube).is_none());
    }

    /// Albedo writes camera depth. Static lighting and both transparency
    /// sorts consume that depth without writing it again. The sky's
    /// transparency sort draws first, with the sky's own entry.
    #[test]
    fn halo3_static_lighting_and_transparents_keep_albedo_depth() {
        let frame = halo3_frame(&CameraFxValues::default().post_chain(), &[], &[]);
        let stage = |name: &str| frame.stages.iter().find(|s| s.name == name).unwrap_or_else(|| panic!("{name}"));
        assert!(stage("halo3 transparents").depth_read_only);
        assert!(stage(SKY_TRANSPARENTS_STAGE).depth_read_only);
        assert_eq!(stage(SKY_TRANSPARENTS_STAGE).entry, SKY_TRANSPARENT);
        let at = |name: &str| frame.stages.iter().position(|s| s.name == name).unwrap();
        assert!(at(SKY_TRANSPARENTS_STAGE) < at("halo3 transparents"), "the sky's sort draws before the scene's");
        assert!(!stage("halo3 albedo").depth_read_only, "the albedo stage lays depth");
        assert!(stage("halo3 static lighting").depth_read_only);
        assert!(at("halo3 albedo") < at("halo3 static lighting"));
    }

    /// Both games' albedo surface is sRGB, and only Halo 3 lays its fades'
    /// dither in the stencil, before anything of the view draws.
    #[test]
    fn halo3_and_odst_frames_have_their_albedo_format_and_fade_dither() {
        use crate::rasterizer::rasterizer_stipple_halo3::{PATTERN_STAGE, insert_pattern};
        use crate::render::views::render_player_view_odst::{OdstFrameExtras, odst_frame};

        let post = CameraFxValues::default().post_chain();
        let mut halo3 = halo3_frame(&post, &[], &[]);
        insert_pattern(&mut halo3);
        let odst = odst_frame(&post, &[], &[], &OdstFrameExtras::default()).0;
        for (game, frame, passes) in [("Halo 3", &halo3, 6), ("ODST", &odst, 0)] {
            let TargetRef::Frame(albedo) = ALBEDO_TARGET else { panic!("a frame target") };
            assert_eq!(frame.targets[albedo as usize].format, wgpu::TextureFormat::Rgba8UnormSrgb, "{game}");
            let pattern: Vec<usize> = (0..frame.stages.len()).filter(|&at| frame.stages[at].name == PATTERN_STAGE).collect();
            assert_eq!(pattern, (1..=passes).collect::<Vec<_>>(), "{game}: right after the clear");
            assert!(frame.stages[0].clear.is_some(), "{game}");
        }
    }

    /// Both games light two targets, the main and the dark one, and their
    /// bloom and exposure start from both (`postprocess_player_view`): the
    /// dark one's threshold, then the main one's with it.
    #[test]
    fn halo3_and_odst_light_and_meter_both_targets() {
        use crate::render::views::render_player_view_odst::{OdstFrameExtras, odst_frame};

        let post = CameraFxValues::default().post_chain();
        let frames = [("Halo 3", halo3_frame(&post, &[], &[])), ("ODST", odst_frame(&post, &[], &[], &OdstFrameExtras::default()).0)];
        for (game, frame) in &frames {
            let targets = |name: &str| &frame.stages.iter().find(|s| s.name == name).unwrap_or_else(|| panic!("{game}: {name}")).targets;
            for lit in ["halo3 static lighting", SKY_TRANSPARENTS_STAGE, TRANSPARENTS_STAGE] {
                assert_eq!(targets(lit).color, layer_targets().lit, "{game}: {lit}");
            }
            let (dark, main) = (targets("halo3 bloom threshold"), targets("halo3 bloom threshold LDR"));
            assert_eq!(dark.inputs, [DARK_TARGET], "{game}");
            assert_eq!(main.inputs, [dark.color[0], TargetRef::Hdr], "{game}");
            assert_eq!(targets("halo3 bloom tiny").inputs, main.color, "{game}: the levels follow both");
            assert_eq!(targets("halo3 exposure").inputs, targets("halo3 bloom mini").color, "{game}: and the meter the levels");
        }
    }

    /// An instance's dynamic cubemap is its index of its cluster's BSP's
    /// bitmap; past the image count, without a cluster or a bitmap, the
    /// default cube (B-7's resolve).
    /// One texture cache serves every kit open: a bitmap of one path read
    /// from two kits' tags (Halo 3 and ODST, or a kit and its mod) is two
    /// textures, and so is a cubemap of one path. The control: the same
    /// path, image and kind from the same tags is one texture.
    #[test]
    fn bitmaps_of_one_path_in_two_kits_are_two_textures() {
        use blam_tags::tag_file_backends::TagSource;
        let kit = |root: &str| TagSource::LooseFolder { root: PathBuf::from(root), game: Some(blam_tags::game::GameId::Halo3), definitions_root: PathBuf::from("/defs") };
        let key = |root: &str| BitmapSource { source: kit(root), path: "shaders\\default_bitmaps\\bitmaps\\default_detail".to_owned(), image: 0, kind: InterfaceTextureKind::D2 }.texture(SamplerState::wrap()).key;
        assert_ne!(key("/halo3/tags"), key("/halo3odst/tags"), "two kits' tags of one path are two textures");
        assert_eq!(key("/halo3/tags"), key("/halo3/tags"), "control: the same tags are one texture");
        let choice = blam_sim::cubemaps::cubemap::CubemapChoice::Bitmap { path: "levels\\a\\cubes".into(), image: 1 };
        let cube = |root: &str| crate::cubemaps::cubemap::cubemap_texture_key(std::path::Path::new(root), &choice);
        assert_ne!(cube("/halo3/tags"), cube("/halo3odst/tags"), "a cubemap of one path in two kits");
        assert_eq!(cube("/halo3/tags"), cube("/halo3/tags"), "control: one kit, one cubemap");
    }

    #[test]
    fn dynamic_cubemaps_follow_the_instance() {
        use blam_sim::cubemaps::cubemap::{BspCubemaps, DEFAULT_DYNAMIC_CUBE_MAP};
        use blam_sim::visibility::visibility_collection::FadeRange;
        use crate::render::render_mesh::MeshId;
        use crate::render::render_instance::PickId;
        let state = Halo3LevelState {
            cubemaps: Halo3Cubemaps {
                bsps: vec![BspCubemaps { bsp: 0, bitmap: Some(TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: "a\\cubes".into() }), images: Some(3) }],
            },
            source: Some(LevelSource { host: crate::host::test_host(), tags_root: PathBuf::from("/nowhere"), game: blam_tags::game::GameId::Halo3, definitions_root: PathBuf::from("/nowhere"), kit_root: None }),
            ..Default::default()
        };
        let instance = |cluster: Option<(u8, u16)>, cubemap: Option<u16>| Instance {
            mesh: MeshId(0),
            transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap,
            fade: FadeRange::default(),
            cluster,
            tags: DrawableTags::STRUCTURE,
            pick: PickId(0),
        };
        let key = |i: &Instance| state.dynamic_cubemap(i).key;
        let two = key(&instance(Some((0, 4)), Some(2)));
        assert_eq!((two.tag.as_ref(), two.image), ("a\\cubes", 2));
        assert_eq!(key(&instance(Some((0, 4)), Some(3))).tag.as_ref(), DEFAULT_DYNAMIC_CUBE_MAP, "past the image count");
        assert_eq!(key(&instance(None, Some(1))).tag.as_ref(), DEFAULT_DYNAMIC_CUBE_MAP, "no cluster");
        assert_ne!(key(&instance(Some((0, 4)), Some(1))), two, "another index, another image");
    }

    #[test]
    fn blend_modes_map_to_their_factors() {
        assert_eq!(blend_key(AlphaBlendMode::Opaque), BlendKey::NONE);
        assert_eq!(blend_key(AlphaBlendMode::Additive), BlendKey::additive());
        let alpha = blend_key(AlphaBlendMode::AlphaBlend).state().expect("blends");
        assert_eq!(alpha.color.src_factor, wgpu::BlendFactor::SrcAlpha);
        // The game blends alpha by source alpha too, unlike wgpu's ALPHA_BLENDING.
        assert_eq!(alpha.alpha.src_factor, wgpu::BlendFactor::SrcAlpha);
        assert_ne!(blend_key(AlphaBlendMode::Multiply), blend_key(AlphaBlendMode::DoubleMultiply));
    }

    /// W4's passes in the frame: SSAO between the albedo and static
    /// lighting stages, its last blur multiplied into the albedo target; with
    /// lightshafts the composite writes the albedo target and the add stage
    /// ends the frame on the screen; every new stage's shader is registered.
    /// The control: the default values (no view, SSAO console off,
    /// lightshafts off) give the old frame, the composite on the screen.
    #[test]
    fn ssao_and_lightshafts_take_their_places_in_the_frame() {
        use blam_sim::render::camera_fx_settings::{Lightshafts, SsaoConsole};
        let camera = blam_sim::camera::flying_camera::FlyingCamera {
            position: blam_tags::math::RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
            yaw: 0.0,
            pitch: 0.0,
            fov_y: 1.2,
            speed: 1.0,
        };
        let view = camera.view([320, 180]);
        let plain = halo3_frame(&CameraFxValues::default().post_chain(), &[], &[]);
        let names = |f: &FrameDesc| f.stages.iter().map(|s| s.name).collect::<Vec<_>>();
        assert!(!names(&plain).iter().any(|n| n.contains("ssao") || n.contains("lightshafts")));
        assert_eq!(plain.stages.last().map(|s| (s.name, s.targets.color.clone())), Some(("halo3 composite", vec![TargetRef::Ldr])));
        let values = CameraFxValues { ssao_console: SsaoConsole::Tag, lightshafts: Lightshafts::defaults(true), ..CameraFxValues::default() }.with_view(&view);
        let post = values.post_chain();
        let frame = halo3_frame(&post, &[], &[]);
        let all = names(&frame);
        let at = |n: &str| all.iter().position(|x| *x == n).unwrap_or_else(|| panic!("{n} in {all:?}"));
        assert!(at("halo3 albedo") < at("halo3 ssao") && at("halo3 ssao apply") < at("halo3 static lighting"));
        let apply = &frame.stages[at("halo3 ssao apply")];
        assert_eq!(apply.targets.color, vec![ALBEDO_TARGET]);
        assert_eq!(apply.state_override.as_ref().map(|s| s.blend[0]), Some(multiply_blend()));
        assert_eq!(frame.stages[at("halo3 composite")].targets.color, vec![ALBEDO_TARGET]);
        assert_eq!(frame.stages[at("halo3 lightshafts")].targets.inputs, vec![ALBEDO_TARGET, TargetRef::Depth]);
        let last = frame.stages.last().expect("stages");
        assert_eq!((last.name, last.targets.color.clone()), ("halo3 lightshafts add", vec![TargetRef::Ldr]));
        for stage in &frame.stages {
            if let Some(id) = stage.kind.full_screen_shader() {
                assert!(frame.shaders.iter().any(|s| s.id() == id), "{} has its shader", stage.name);
            }
        }
    }
}

// ---- from Baboon app/model_preview/next/level/halo3_compose.rs

// A Halo 3 level's layers composed into its scene, on the load's worker,
// and their per-frame values. Owned by B-10.
//
// After the structure (`scene_build::dress_halo3`), in the frame's order
// (`c_player_view::render`, MCC `0x180285378`; digest §2):
//
// 1. B-7's placed objects (`halo3_level_objects`, lit by E-H's `Sh9Light`,
//    their cubemaps from E-H's cluster lists), meshed and shaded by B-5's
//    `Halo3ObjectMeshes`. They draw in the frame's own albedo, static
//    lighting and sorted transparents stages (tag `OBJECT`); B-5's lit entry
//    answers both [`STATIC_LIGHTING`] and [`TRANSPARENT`] through
//    [`ObjectEntries`], so blended object parts sort with the structure's.
// 2. B-8's layers through [`Halo3LayerMaterials`]: water (stage 5),
//    runtime decals (albedo pass 0, static lighting pass 1), decorators
//    (the albedo stage's first draw), patchy fog (in the transparents'
//    sort).
// 3. B-7's lighting rig ([`Halo3LightingRig`]) over everything above:
//    caster mirrors, shadow boxes, expensive-light volumes and flare quads
//    as a layer, and per view ([`Halo3Frame::per_view`]) its stages: per
//    caster a shadow map and its apply (`c_lightmap_shadows_view::render`,
//    Ares `render/render_lightmap_shadows.cpp`), per expensive light its
//    shadow map and volume (`c_lights_view`, `render/render_lights.cpp`),
//    and the flares' occlusion resolve and draw; the rig's three targets
//    after the frame's own ([`Halo3Frame::targets`]). The lights' scale is
//    `m_light_intensity_scale = illum_render_scale × g_render_light_intensity
//    (1) × scripted (1)` (Ares `render_view.inl:143`, set from
//    `get_illum_render_scale` in `render_player_view.cpp:1109`).
//
//    W4: the flocks' settled boids join the placed objects before they are
//    meshed (`effects::flocks`, [`Halo3Frame::flocks`]), so they mesh, light,
//    cast shadows and fade as objects do.
//
// 4. FX's particles ([`compose_effects`]): every created object's
//    attached systems that start at rest ([`HALO3_EFFECT_OBJECTS`]: effect
//    scenery, and scenery such as riverworld's man cannons) (as the object preview loads them, lit by
//    the object's `Sh9Light` through `ravi_constants`) and the skya's
//    weather effects (`effect_new_weather`, at the camera), each run to
//    `STILL_TIME`; drawn by a per-view particle stage at
//    [`Halo3Slot::Transparents`] with its own visible set: the scenery
//    always, a weather effect while the camera's cluster names its setting
//    (`change_pvs` takes every PVS cluster's; the view globals keep only
//    the camera's cluster, so the camera's alone is read).
//
//    W3's distortion: when the particles hold distortion systems, the
//    per-view closure adds the half-size accumulate before the particle
//    stage and the copy + apply after the transparents; the distortion
//    target sits after the rig's three.
//
// W4's level gates (tests `w4::*`): decals, decorators, water, patchy fog
// and the lighting rig each change a kit level's pixels, flocks are placed
// and drawn on guardian, colour grading changes s3d_reactor.
//
// The host draws an immutable `Arc<LevelScene>`, so what changes each
// frame changes through interior mutability: the level state's view
// globals and last view (every Halo 3 material reads them per draw), and
// patchy fog's sheets ([`Halo3Frame::update`]), from
// `debug_frame::visible_level`.

use std::sync::Mutex;

use blam_sim::cubemaps::cubemap::ClusterCubemaps;
use blam_sim::decorators::decorator_bake::decorator_draw_inputs_load;
use blam_sim::geometry::geometry_sampling::Sh9Light;
use blam_sim::structures::structure_runtime_decals::runtime_decal_inputs_load;

use crate::decorators::decorators::decorator_models_load;
use crate::decorators::decorators::decorator_sun;
use crate::decorators::decorators::halo3_decorators_layer;
use crate::effects::decals::level_decals_layer;

use crate::render_methods::render_method_submit::Halo3LevelObjectState;
use crate::render_methods::render_method_submit::LIT;
use crate::render::views::object_view::Halo3ObjectMeshes;
use crate::render::render_objects::PlacedObjects;
use crate::render::render_objects::halo3_level_objects;
use crate::render::render_objects::halo3_place_object_meshes_except;
use blam_sim::objects::object_placement::Halo3ObjectInputs;
use blam_sim::objects::object_definitions::Halo3ObjectModel;
use crate::render::render_lens_flares::halo3_flare_sources;
use blam_sim::render::render_lens_flares::Halo3Flares;
use blam_sim::render::render_lights::LightCaps;
use blam_sim::objects::lights::{Halo3Lights, halo3_level_lights, structure_marker_light_palettes_load};
use crate::render::render_objects::Halo3LevelObjects;
use crate::render::render_lightmap_shadows::{BuiltObjects, CasterListing, Halo3LightingRig};
use blam_sim::objects::light_locations::level_object_clusters;
use blam_sim::objects::object_edits::ObjectEdits;
use crate::render::render_lightmap_shadows::RigFrame;
use crate::render::render_scene_followers::EditSlot;
use crate::render::render_lightmap_shadows::RigTargets;
use blam_sim::render::render_lightmap_shadows::ShadowSettings;
use crate::render::render_sky;
use crate::render::render::Layer;
use crate::render::render_patchy_fog::PATCHY_FOG_WORLD;
use crate::render::render_patchy_fog::PatchyFog;
use crate::render::render_patchy_fog::PatchyFogGlobals;
use crate::render::render_patchy_fog::PatchyFogSetting;
use crate::render::render_patchy_fog::PatchyFogWeighted;
use crate::render::render_patchy_fog::patchy_fog_constants;
use crate::render::render_patchy_fog::patchy_fog_layer;
use crate::render::render_patchy_fog::patchy_fog_world_transform;
use crate::render::render_water::WaterSetup;
use crate::render::render_water::halo3_water_layer_with;
use crate::render::render_water::water_inputs_load;
use blam_sim::physics::water_physics::water_volumes_load;
use blam_sim::effects::ripples::Halo3Ripples;
use crate::render::render_objects::RegionMask;
use crate::render::render_scene::Scene;
use crate::render::render_mesh::MeshId;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_visibility_publish::ObjectStandIns;
use blam_sim::visibility::hidden_objects::HiddenObjects;
use crate::effects::effects::EffectsLayer;
use crate::effects::effects::LayerCounts as EffectCounts;
use crate::effects::effects::SetFeed;
use crate::effects::particle_emitter::PARTICLE_ENTRY;
use crate::render::render_transparents::SortedEntry;
use crate::render::render_transparents::ViewSorted;
use crate::render::render_transparents::sort_effects;
use crate::effects::effect_scenery::EffectSceneryLoader;
use blam_sim::effects::effect_scenery::SceneryObjects;
use crate::effects::particle_system::ParticleSet;
use blam_sim::game::game_time::STILL_TIME;
use blam_sim::sky_atm::atmosphere::halo3_weather;
use crate::effects::weather_particle_systems::weather_set;
use blam_sim::sky_atm::atmosphere::skya_weather_effects;
use crate::render::render_distortions::DistortionResolution;
use crate::render::render_distortions::DistortionTargets;
use crate::render::render_distortions::apply_stages;
use crate::render::render_distortions::distortion_shaders;
use crate::render::render_distortions::distortion_target;
use crate::render::render_distortions::half_distortion_stage;
use blam_sim::ai::ai_flocks::level_flock_creatures;

use blam_sim::render::render_objects_static_lighting::ravi_constants;
#[cfg(any(test, feature = "test-support"))]

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// ODST-PURPLE's control: the decorators get the sky's sun as
    /// `sky::SkyLight::sun` stores it, `(intensity, direction)`, the order
    /// they were given before the fix (its direction as their sun colour).
    /// Per thread, so other tests loading levels at once keep the fix.
    pub static DECORATOR_SUN_AS_STORED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The flocks' generator seed: the same level shows the same flocks.
pub const FLOCK_SEED: u64 = 0x0F10_C4B0_1D5E_ED00;

/// Drawables of each kind in a scene (instances by tag).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg(any(test, feature = "test-support"))]
pub struct LayerCounts {
    pub objects: usize,
    pub decals: usize,
    pub decorators: usize,
    pub water: usize,
    pub patchy_fog: usize,
}

#[cfg(any(test, feature = "test-support"))]
impl LayerCounts {
    /// The instances of `scene` whose tags are each kind's (`instances`:
    /// which to count; all when `None`).
    #[cfg(any(test, feature = "test-support"))]
    pub fn of(scene: &Scene, instances: Option<&[u32]>) -> Self {
        let mut out = Self::default();
        let mut count = |tags: DrawableTags| {
            out.objects += usize::from(tags.intersects(DrawableTags::OBJECT));
            out.decals += usize::from(tags.intersects(DrawableTags::DECAL.union(DrawableTags::DECAL_LIT)));
            out.decorators += usize::from(tags.intersects(DrawableTags::DECORATOR));
            out.water += usize::from(tags.intersects(DrawableTags::WATER));
            out.patchy_fog += usize::from(tags.intersects(DrawableTags::PATCHY_FOG));
        };
        match instances {
            Some(list) => list.iter().filter_map(|&i| scene.instances.get(i as usize)).for_each(|i| count(i.tags)),
            None => scene.instances.iter().for_each(|i| count(i.tags)),
        }
        out
    }
}

/// How a level's game stipples its objects' fades.
#[derive(Clone)]
pub enum ObjectFadeStipple {
    /// Halo 3: every draw tests the object's byte against the dither the
    /// view laid in the stencil (`rasterizer_stipple_halo3`).
    Dither,
    /// ODST: a faded object's opaque parts follow the `stipple` pre-pass
    /// (`rasterizer_stipple_odst`), which reads this dither. A kit that has
    /// none draws them whole.
    Prepass(Option<MaterialTexture>),
}

impl ObjectFadeStipple {
    /// What `source`'s game draws its objects' fades with.
    pub(crate) fn of(source: &LevelSource) -> Self {
        if source.game == blam_tags::game::GameId::Halo3Odst {
            // The structure's wrap (`odst_wrap`) reports a kit without one.
            Self::Prepass(rasterizer_stipple_odst::level_dither(source).ok())
        } else {
            Self::Dither
        }
    }

    /// The stencil an object's `entry` draws in: Halo 3's mode 16
    /// (halo3_sapien `0x14085DD90`, transparents `0x14085E7A0`), ODST's 22
    /// after a pre-pass and 23 otherwise (ODST Sapien `0x1408E4CB0`). `None`
    /// for the entries that draw elsewhere (shadow maps).
    fn stencil(&self, entry: EntryName) -> Option<StencilKey> {
        use crate::rasterizer::rasterizer_stipple_odst::{OdstStencilMode, stencil_mode};
        use crate::render_methods::render_method_submit::DECAL;
        match (self, entry) {
            (Self::Dither, ALBEDO | DECAL | STATIC_LIGHTING | TRANSPARENT | SKY_TRANSPARENT) => Some(object_rendering_stencil()),
            (Self::Prepass(_), ALBEDO_FADED | STATIC_LIGHTING_FADED) => Some(stencil_mode(OdstStencilMode::ObjectStipple)),
            (Self::Prepass(_), ALBEDO | DECAL | STATIC_LIGHTING | TRANSPARENT | SKY_TRANSPARENT) => Some(stencil_mode(OdstStencilMode::ObjectNoStipple)),
            _ => None,
        }
    }
}

/// B-5's object materials as the level frame asks for them: its lit entry
/// ([`LIT`]) answers the frame's [`STATIC_LIGHTING`] (opaque parts) and
/// [`TRANSPARENT`] (blended parts, in the shared sort); every per-draw
/// answer is the inner material's, under the game's fade stencil.
pub struct ObjectEntries {
    pub inner: Arc<dyn MaterialPasses>,
    pub fade: ObjectFadeStipple,
    /// A sky object's material: its blended parts answer [`SKY_TRANSPARENT`]
    /// (the sky's own sort, first in the transparents), not [`TRANSPARENT`].
    pub sky: bool,
}

/// An entry no material answers.
const NO_ENTRY: EntryName = EntryName("");

impl ObjectEntries {
    fn map_for(sky: bool, entry: EntryName) -> EntryName {
        let transparent = if sky { SKY_TRANSPARENT } else { TRANSPARENT };
        if entry == ALBEDO_FADED {
            ALBEDO
        } else if entry == STATIC_LIGHTING || entry == STATIC_LIGHTING_FADED || entry == transparent {
            LIT
        } else if entry == TRANSPARENT || entry == SKY_TRANSPARENT {
            NO_ENTRY
        } else {
            entry
        }
    }

    fn map(&self, entry: EntryName) -> EntryName {
        Self::map_for(self.sky, entry)
    }
}

impl MaterialPasses for ObjectEntries {
    fn animated_images(&self, visit: &mut dyn FnMut(MaterialTexture, InterfaceTextureKind)) {
        self.inner.animated_images(visit);
    }

    fn lod_biases(&self) -> Vec<(String, blam_sim::bitmaps::bitmap_images::LodBias)> {
        self.inner.lod_biases()
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        if entry == STIPPLE && !matches!(self.fade, ObjectFadeStipple::Prepass(Some(_))) {
            return None;
        }
        let pass = self.inner.pass(self.map(entry), vertex)?;
        Some(match self.fade.stencil(entry) {
            Some(stencil) => PassRef { state: PassState { stencil, ..pass.state }, ..pass },
            None => pass,
        })
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        self.inner.textures(self.map(entry))
    }

    fn uniforms(&self, entry: EntryName) -> Vec<u8> {
        self.inner.uniforms(self.map(entry))
    }

    fn merges_instances(&self, entry: EntryName) -> bool {
        self.inner.merges_instances(self.map(entry))
    }

    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        self.inner.draw_block(self.map(entry), draw)
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.inner.stage(id)
    }

    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        let mut textures = self.inner.draw_textures(self.map(entry), draw);
        if entry == STIPPLE
            && let ObjectFadeStipple::Prepass(Some(dither)) = &self.fade
            && let Some(interface) = draw.pass.interface.as_deref()
        {
            // The inner material lists its textures in binding order.
            let mut bindings: Vec<_> = interface.textures.iter().collect();
            bindings.sort_by_key(|binding| binding.binding);
            for (texture, binding) in textures.iter_mut().zip(bindings) {
                if rasterizer_stipple_odst::is_dither(&binding.name) {
                    *texture = dither.clone();
                }
            }
        }
        textures
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        self.inner.draw_uniforms(self.map(entry), draw)
    }

    fn sort_layer(&self) -> SortLayer {
        self.inner.sort_layer()
    }

    fn sort_offset(&self) -> f32 {
        self.inner.sort_offset()
    }

    fn blend_constant(&self, entry: EntryName) -> Option<[f64; 4]> {
        self.inner.blend_constant(self.map(entry))
    }

    /// The object's stencil value
    /// ([`OBJECT_ALBEDO_STENCIL_VALUE`](crate::render_methods::render_method_submit::OBJECT_ALBEDO_STENCIL_VALUE)):
    /// Halo 3's keeps the low bits for the fade, which the executor fills in
    /// from each draw's; ODST's modes take the flags alone (ODST Sapien
    /// `0x1408E4CB0`), bit 0 being the pre-pass's.
    fn stencil_reference(&self, entry: EntryName) -> Option<u32> {
        use crate::rasterizer::rasterizer_stipple_halo3::FLAG_BITS;
        use crate::render_methods::render_method_submit::OBJECT_ALBEDO_STENCIL_VALUE;
        let own = self.inner.stencil_reference(self.map(entry));
        if self.fade.stencil(entry).is_none() {
            return own;
        }
        let value = own.unwrap_or(OBJECT_ALBEDO_STENCIL_VALUE);
        Some(match self.fade {
            ObjectFadeStipple::Dither => value,
            ObjectFadeStipple::Prepass(_) => value & FLAG_BITS,
        })
    }
}

/// Patchy fog's per-frame state. Its quad was built for `built` (the scene
/// is immutable once built): each frame draws it with
/// [`patchy_fog_view_projection`] and its vertex stage takes `world_space`
/// through [`patchy_fog_world_transform`], so it is this view's own quad.
/// Where the translation could not be patched, `world_space` stays the
/// built quad's and the eye terms are written against `built`
/// ([`built_eye_constants`]): the view ray is then `built`'s ray through
/// the pixel, a known difference while the camera has turned since the
/// load (a move alone is exact).
pub struct PatchyFogDraw {
    pub fog: PatchyFog,
    pub settings: Vec<PatchyFogSetting>,
    pub built: View,
    /// The quad's material in the scene, which moves its sort point to each
    /// view's own ([`ViewSorted::follow`], each [`Halo3Frame::update_at`]).
    pub sort: Arc<ViewSorted>,
}

/// Put patchy fog's quad material (`layer`'s one) under a
/// [`ViewSorted`] sorting `distance` ahead of each view, following
/// `built` until the first update. The engine queues the quad every frame
/// at the render camera's `position + forward × Transparent sort distance`
/// (`c_player_view::queue_patchy_fog`, MCC `0x18068BFB0`, Ares
/// `render_player_view.cpp:936`); the scene's quad is built once, for the
/// starting camera, whose sort point from another view could put the fog
/// after nearer transparents.
fn view_sorted_fog(layer: &mut Layer, distance: f32, built: &View) -> Arc<ViewSorted> {
    let point = layer.scene.meshes.first().and_then(|mesh| mesh.desc.parts.first()).and_then(|part| part.sort).map_or(built.position, |sort| sort.position);
    let entry = &mut layer.scene.materials[0];
    // Queued with its plane (`ViewSorted::plane`): the plane split orders
    // it against the structure's planes and the points about it.
    let mut sorted = ViewSorted::new(Arc::clone(&entry.passes), point, distance);
    sorted.plane = true;
    let sort = Arc::new(sorted);
    sort.follow(built);
    entry.passes = sort.clone();
    sort
}

/// Put the materials of `scene`'s particle instances from `first` on
/// (the effects just composed) into the shared transparent sort
/// ([`crate::render::render_transparents`]): they answer
/// [`TRANSPARENT`] with their particle pass, which writes both of the lit
/// pass's targets, as the games' do (`convert_to_render_target`).
fn sort_effects_with_the_scene(scene: &mut Scene, first: u32) {
    let lit = layer_targets().lit.len();
    sort_effects(scene, first, SortedEntry { sorted: TRANSPARENT, own: PARTICLE_ENTRY }, lit, |_, tags| tags.intersects(DrawableTags::PARTICLES));
}

/// What a Halo 3 level updates each frame (the decorators and every
/// explicit material read the view's globals per draw from the level state;
/// patchy fog's sheets move with the camera).
#[derive(Default)]
pub struct Halo3Frame {
    pub patchy_fog: Option<Mutex<PatchyFogDraw>>,
    /// Stages made per view (object shadows: a stage per caster with its
    /// own view; expensive lights), added to the frame at their slots by
    /// `LevelScene::frame` from the level view's last view.
    pub per_view: Vec<PerViewStages>,
    /// Targets the per-view stages draw into, appended to the frame's own
    /// when it has exactly the count given (the rig's: object shadow, light
    /// shadow, flare occlusion after `halo3_frame`'s seven).
    pub targets: Option<(u32, Vec<TargetDesc>)>,
    /// FX's particles, also captured by `per_view`.
    pub effects: Option<Arc<Halo3Effects>>,
    /// ODST placements whose effects are wired into the loaded frame.
    pub(crate) placement_frame_effects: std::collections::HashSet<u32>,
    /// The flocks' boids placed as creatures with the objects (W4).
    pub flocks: Option<FlockPlacement>,
    /// The sky objects' instances, by sky index (F8-SKY): the view keeps
    /// only its `skies[0]`'s ([`Self::keep_visible_sky`]).
    pub skies: render_sky::SkyInstances,
    /// The effects' water ripples (H3-RIPPLE), run with the level's clock.
    pub ripples: Option<Arc<Halo3Ripples>>,
}

/// The level's particles (module doc, step 4).
pub struct Halo3Effects {
    /// Each effect scenery set's place and scene instances.
    pub scenery: Vec<([f32; 3], Vec<u32>)>,
    /// ODST particle instances by scenario placement, including projectile sets.
    pub(crate) placement_particles: HashMap<u32, Vec<u32>>,
    /// Each weather effect's skya setting and scene instances.
    pub weather: Vec<(u16, Vec<u32>)>,
    pub feeds: Vec<Arc<SetFeed>>,
    pub counts: EffectCounts,
    /// The started attachments' light volumes and beams (FX-AUDIT:
    /// `event_generate_part`'s `ltvl` and `beam` parts), drawn in every view.
    pub volumes: Option<crate::gpu_particle::light_volume_gpu::Halo3LevelVolumes>,
    /// The started attachments' area screen effects (H3-SCREENFX: `sefc`
    /// parts), sampled each view into its camera fx.
    pub screen: Option<blam_sim::effects::screen_effect::Halo3LevelScreen>,
    /// Each instance by its object, for [`Self::shown`].
    stand_ins: ObjectStandIns,
}

impl Halo3Effects {
    /// Leave the effects of the objects `hidden` holds out of
    /// [`Self::shown`] and of the screen effects, as it stands when they are
    /// read. `scene` holds the instances.
    fn follow(&mut self, hidden: &HiddenObjects, scene: &Scene) {
        if let Some(screen) = &mut self.screen {
            screen.follow(hidden);
        }
        let mut stand_ins = ObjectStandIns::default();
        stand_ins.follow(hidden);
        for instance in self.instances() {
            stand_ins.stand_in(instance, scene.instances[instance as usize].pick);
        }
        self.stand_ins = stand_ins;
    }

    /// [`Self::drawn`] without the hidden objects' effects, for a stage with
    /// a visible set of its own (the frame's loses them as it is published).
    fn shown(&self, setting: Option<u16>) -> Vec<(u32, f32)> {
        let drawn: Vec<u32> = self.drawn(setting).into_iter().map(|(instance, _)| instance).collect();
        self.stand_ins.shown(&drawn)
    }

    /// The instances drawn while the camera's cluster has skya setting
    /// `setting`: every effect scenery set's, and the weather of that setting.
    pub fn drawn(&self, setting: Option<u16>) -> Vec<(u32, f32)> {
        let scenery = self.scenery.iter().flat_map(|(_, list)| list.iter());
        let weather = self.weather.iter().filter(|(at, _)| Some(*at) == setting).flat_map(|(_, list)| list.iter());
        let volumes = self.volumes.iter().flat_map(|volumes| volumes.instances.iter());
        scenery.chain(weather).chain(volumes).map(|&instance| (instance, 1.0)).collect()
    }

    /// Every instance [`Self::drawn`] lists under some setting.
    pub(crate) fn instances(&self) -> impl Iterator<Item = u32> + '_ {
        let scenery = self.scenery.iter().flat_map(|(_, list)| list);
        let weather = self.weather.iter().flat_map(|(_, list)| list);
        let volumes = self.volumes.iter().flat_map(|volumes| &volumes.instances);
        scenery.chain(weather).chain(volumes).copied()
    }
}

/// The skya setting of the camera's cluster (E-H's `get_atmosphere_setting`).
fn camera_setting(state: &Halo3LevelState) -> Option<u16> {
    let cluster = state.view().cluster?;
    let (_, selections) = state.clusters.iter().find(|(bsp, _)| *bsp == cluster.bsp)?;
    selections.atmosphere.get(usize::from(cluster.cluster)).copied().flatten()
}

/// The lighting rig and what its stages are made from each view.
pub struct LevelRig {
    pub rig: Halo3LightingRig,
    pub objects: Halo3LevelObjects,
    pub lights: Halo3Lights,
    pub flares: Halo3Flares,
    /// The scene index of the rig layer's first instance.
    pub base: u32,
    /// The level clock the lights' fades last ticked at (`None`: a still).
    /// An edit's copy shares it, as it does the fades.
    pub ticked: Arc<Mutex<Option<f32>>>,
    /// Where an edit put each caster it moved or built again: the object's
    /// attached sphere and the clusters that list it. The walk's own lists
    /// hold the loaded places.
    pub casters: HashMap<u32, CasterListing>,
    /// The rig as an edit leaves it, while the view shows one.
    pub shown: EditSlot<LevelRig>,
}

/// The objects an edit built again in a Halo 3 level, and what each brings.
pub struct RigRebuild {
    /// The level's objects with the families built again in them.
    pub objects: Halo3LevelObjects,
    /// Every object of those families, by its index in the table.
    pub families: Vec<u32>,
    /// Their lights and flares alone (a light's flare by its place in
    /// `lights`).
    pub lights: Halo3Lights,
    pub flares: Halo3Flares,
    /// Their instances in the edited scene, a run per build.
    pub instances: Vec<std::ops::Range<u32>>,
    /// The turning devices among them, by object index.
    pub devices: Vec<Option<Arc<blam_sim::devices::devices::DeviceAnimation>>>,
    /// Reads the flares' bitmaps.
    pub source: TagSource,
}

impl LevelRig {
    /// This rig after an edit of `level`'s objects: every table with
    /// `edits` in it, and with the objects `built` again in place of the
    /// loaded ones (gone, in `edits`). What `scene`, the edited scene, holds
    /// of the rig is set to match; new parts go at its end.
    pub fn edited(&self, level: &Level, scene: &mut Scene, edits: &ObjectEdits, built: Option<&RigRebuild>) -> LevelRig {
        let mut objects = self.objects.clone();
        objects.follow(edits);
        let (mut lights, mut changed) = self.lights.edited(edits);
        let mut flares = self.flares.edited(edits, &self.lights);
        let (first_light, first_flare) = (lights.lights.len(), flares.sources.len());
        if let Some(built) = built {
            objects.take_family(&built.objects, &built.families);
            changed.extend(lights.append(&built.lights));
            flares.append(&built.flares, first_light as u32);
        }
        lights.reconnect(level, &objects, &changed);
        let mut rig = self.rig.edited(scene, self.base, edits, &objects, &lights, &flares);
        if let Some(built) = built {
            let devices = crate::render::render_objects::DeviceAnimations::from(built.devices.clone());
            let built = BuiltObjects { objects: &built.families, instances: &built.instances, devices: &devices, first_light, first_flare, source: &built.source };
            rig.add_built(scene, self.base, &built, &objects, &lights, &flares);
        }
        let mut casters = self.casters.clone();
        for root in objects.edited_roots(edits) {
            if let Some(owner) = objects.light_owner(root as usize) {
                casters.insert(root, (owner.sphere, level_object_clusters(level, &owner)));
            }
        }
        LevelRig { rig, objects, lights, flares, base: self.base, ticked: Arc::clone(&self.ticked), casters, shown: EditSlot::default() }
    }

    /// The lights' fades for the view's moment: a still (time 0) draws
    /// every pick at full fade; a moving clock ticks
    /// `fade_and_process_highest_priority_visible_lights` once per frame
    /// (each new time), so lights entering and leaving the pick fade as the
    /// game's do.
    fn tick_light_fades(&self, view: &View, caps: &LightCaps, time: f32) {
        let mut ticked = self.ticked.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if time <= 0.0 {
            if ticked.take().is_some() {
                self.lights.reset_fades();
            }
            return;
        }
        if *ticked != Some(time) {
            self.lights.tick_fades(view, caps);
            *ticked = Some(time);
        }
    }

    /// This view's rig stages: shadows (default throttles), expensive
    /// lights at the view's light scale, flares.
    pub fn stages(&self, view: &View, state: &Halo3LevelState) -> Vec<(Halo3Slot, StageDesc)> {
        let caps = LightCaps { intensity_scale: state.view().camera_fx.illum_scale(), time: state.frame_time(), ..LightCaps::default() };
        self.tick_light_fades(view, &caps, caps.time);
        // The simple lights every lit pass of this view reads
        // (`simple_lights.fx`), the expensive ones drawn by the rig below.
        state.set_simple_lights(view_simple_lights(&self.lights, view, &caps));
        // The shadows: the casters the walk's collection keeps, and the
        // view's fog for the apply's inscatter.
        let shadows = ShadowSettings { collected: state.shadow_collection(), ..ShadowSettings::default() };
        let globals = state.view();
        let fog = state.fog_constants(crate::render::views::render_player_view::Fog::View, &globals);
        self.rig.set_view_fog(fog, globals.camera_fx.g_exposure());
        // The flares' `ILLUM_EXPOSURE`, `g_alt_exposure.y` as every lit pass
        // of the view reads it.
        if let Some(BlockValue::Floats(alt)) = halo3_global("g_alt_exposure", view, &globals)
            && let Some(alt) = alt.first()
        {
            self.rig.flare_exposure.set(alt[1]);
        }
        let frame = RigFrame { objects: &self.objects, lights: &self.lights, view, shadows: &shadows, caps: &caps, flares: true, sky: globals.sky };
        self.rig.frame_stages(self.base, &frame)
    }
}

/// The simple lights `view` draws of `lights` (`Halo3Lights::for_view`'s
/// pick, ordered and capped as `fade_and_process_highest_priority_visible_lights`),
/// as the lit passes read them.
pub fn view_simple_lights(lights: &Halo3Lights, view: &View, caps: &LightCaps) -> blam_sim::render::render_lights::SimpleLightRows {
    lights.for_view(view, caps).simple_rows()
}

/// A source of per-view stages (see [`Halo3Frame::per_view`]).
pub type PerViewStages = Box<dyn Fn(&View) -> Vec<(Halo3Slot, StageDesc)> + Send + Sync>;

fn flat(m: &[[f32; 4]; 4]) -> Vec<f32> {
    m.iter().flatten().copied().collect()
}

impl Halo3Frame {
    /// Keep in `visible` only the sky object of the view's `skies[0]`
    /// (`state.view().sky`, after `state.update_view`): `expand_sky_object`
    /// draws that one sky; with no visible cluster seeing a sky, none.
    pub fn keep_visible_sky(&self, visible: &mut VisibleSet, state: &Halo3LevelState) {
        render_sky::keep_visible_sky(visible, &self.skies, state.view().sky);
    }

    /// Add to `visible` the effects the view draws (`state.view()`'s camera
    /// cluster's skya setting, after `state.update_view`): every effect
    /// scenery set and that setting's weather. They draw in the shared
    /// transparent sort from the frame's visible set
    /// (`sort_effects_with_the_scene`); the layer filter hides them as it hides the rest.
    pub fn add_effects(&self, visible: &mut VisibleSet, state: &Halo3LevelState) {
        let Some(effects) = &self.effects else { return };
        let drawn = effects.drawn(camera_setting(state));
        let known: std::collections::HashSet<u32> = visible.instances.iter().map(|&(i, _)| i).collect();
        visible.instances.extend(drawn.into_iter().filter(|(i, _)| !known.contains(i)));
    }

    /// The area screen effects `view` stands in, into the view's camera fx
    /// (`screen_effect_sample`, then `setup_camera_fx_parameters`' boost and
    /// `postprocess_player_view`'s colouring), on the level's clock. The
    /// last step of the visible set runs it, once the hidden objects are
    /// known; running it again replaces what it gave.
    pub(crate) fn sample_screen_effects(&self, state: &Halo3LevelState, view: &View) {
        let Some(screen) = self.effects.as_ref().and_then(|effects| effects.screen.as_ref()) else { return };
        let fx = state.view().camera_fx;
        state.set_camera_fx(screen.apply(fx, view, STILL_TIME + state.frame_time()));
    }

    /// This frame's values for `view` (the level view's camera at its
    /// size), after `state.update_view`, the moment held: [`Self::update_at`]
    /// with no step.
    pub fn update(&self, state: &Halo3LevelState, view: &View) {
        self.update_at(state, view, 0.0);
    }

    /// [`Self::update`] with the wind drifting the sheets for `dt` seconds:
    /// the live view's step between its frames (`debug_frame::advance_level`).
    /// A still view holds one moment (the preview's rule for every animated
    /// layer, never the wall clock: that made two draws of one frame differ
    /// by 30,000 px on guardian), so a still passes 0 and only the camera's
    /// own movement moves the sheets.
    pub fn update_at(&self, state: &Halo3LevelState, view: &View, dt: f32) {
        let Some(fog) = &self.patchy_fog else { return };
        let Ok(mut fog) = fog.lock() else { return };
        fog.sort.follow(view);
        let weights = setting_weights(state, fog.settings.len());
        let weighted = PatchyFogWeighted::accumulate(&fog.settings, &weights);
        let draws = weighted.draws(&fog.fog.globals);
        let spacing = fog.fog.globals.distance_between_sheets;
        fog.fog.state.advance(view, weighted.wind_direction, spacing, dt);
        let shown = if draws { weighted } else { PatchyFogWeighted { density: 0.0, ..weighted } };
        let mut constants = patchy_fog_constants(view, &fog.fog.globals, &shown, &fog.fog.state);
        let world = patchy_fog_world_transform(&fog.built, view);
        if fog.fog.material.pass.interface.as_ref().and_then(|i| i.block.as_ref()).is_some_and(|b| b.members.iter().any(|m| m.name == PATCHY_FOG_WORLD)) {
            // The vertex stage takes `world_space` through the transform:
            // every pixel's view ray is this view's own.
            constants.push((PATCHY_FOG_WORLD.into(), flat(&world)));
        } else {
            built_eye_constants(&mut constants, &fog.built, view);
        }
        constants.push(("View_Projection".into(), flat(&patchy_fog_view_projection(&fog.built, view))));
        let borrowed: Vec<(&str, &[f32])> = constants.iter().map(|(n, v)| (n.as_str(), v.as_slice())).collect();
        fog.fog.material.set_values(&borrowed);
    }
}

/// The `View_Projection` patchy fog's quad, built for `built`, draws with
/// from `view`: `view`'s own times [`patchy_fog_world_transform`], which
/// takes the built quad to `view`'s own (the engine un-projects each view's
/// screen corners, `render_patchy_fog.cpp`). The quad's corners land on
/// this view's screen corners at view depth 1 and each pixel's texcoord is
/// its own place on the screen (the depth read's `0.5 + 0.5 · texcoord`,
/// [`PATCHY_FOG_WINDOW_BOUNDS`]). The quad was once drawn with `built`'s
/// view under `view`'s projection: at another aspect or field of view than
/// the built 1280 × 720 camera's (a Retina viewport) it ran past or short
/// of the screen's edges and the depth was read from a point scaled about
/// the centre: fog cut-outs displaced from every silhouette (guardian at
/// 2460 × 1568).
///
/// [`PATCHY_FOG_WINDOW_BOUNDS`]: crate::render::render_patchy_fog::PATCHY_FOG_WINDOW_BOUNDS
pub fn patchy_fog_view_projection(built: &View, view: &View) -> blam_sim::render::render_view::Mat4 {
    blam_sim::render::render_view::mat_mul(&halo3_view_projection(view), &patchy_fog_world_transform(built, view))
}

/// Patchy fog's eye terms for a quad built at `built` and drawn from `view`.
/// The pixel stage takes its view ray as `normalize(world_space −
/// eye_position)`, and `world_space` is the built quad's corner (the
/// vertex stage passes the vertex through). With this view's eye that ray
/// points from wherever the camera now stands toward the built camera's
/// quad, a direction unrelated to the pixel once the camera has moved (from
/// guardian's clusters the starting camera's quad sits ~95 units off and
/// 23 up, so every sheet's height fade read heights above the fog). So
/// `eye_position` stays the built eye, which makes the ray the built
/// camera's ray through the pixel (this view's own while the camera has not
/// turned since the load), and the height fade's base moves to this eye:
/// the shader's height is `ray.z · d + eye_position.z`, so `attenuation_data.x`
/// (the full-intensity height) takes `built.z − view.z`, which gives
/// `exp(k · (full − (ray.z · d + view.z)))`, the engine's height at this eye
/// (`render_patchy_fog.cpp`'s constants, D.5.4).
pub fn built_eye_constants(constants: &mut [(String, Vec<f32>)], built: &View, view: &View) {
    let lift = built.position[2] - view.position[2];
    for (name, value) in constants.iter_mut() {
        match name.as_str() {
            "eye_position" => *value = vec![built.position[0], built.position[1], built.position[2], 1.0],
            "attenuation_data" => {
                if let Some(full) = value.first_mut() {
                    *full += lift;
                }
            }
            _ => {}
        }
    }
}

/// The view's cluster weights by skya setting: the camera cluster's setting
/// alone (as the level frame's atmosphere weighs it).
fn setting_weights(state: &Halo3LevelState, count: usize) -> Vec<f32> {
    let mut weights = vec![0.0; count];
    let globals = state.view();
    let setting = globals.cluster.and_then(|c| {
        let (_, selections) = state.clusters.iter().find(|(bsp, _)| *bsp == c.bsp)?;
        selections.atmosphere.get(usize::from(c.cluster)).copied().flatten()
    });
    if let Some(slot) = setting.and_then(|s| weights.get_mut(usize::from(s))) {
        *slot = 1.0;
    }
    weights
}

/// What composing added.
#[derive(Default)]
pub struct Halo3Composed {
    pub placed: PlacedObjects,
    pub frame: Halo3Frame,
    /// Stages the layer materials name (registered with the frame).
    pub shaders: Vec<ShaderStage>,
    /// What was left out, and why.
    pub notes: Vec<String>,
    /// The lighting rig, also captured by `frame.per_view`.
    pub rig: Option<Arc<LevelRig>>,
    /// Wall time per step.
    pub timings: Vec<(&'static str, std::time::Duration)>,
    /// `(cluster, instance)` listings of instances a visible cluster draws
    /// whole: the decal systems in every cluster they reach.
    pub whole: Vec<((u8, u16), u32)>,
}

fn add(scene: &mut Halo3Scene, layer: Layer, notes: &mut Vec<String>) {
    notes.extend(layer.notes.iter().cloned());
    scene.add_layer(layer.into());
}

/// Compose `level`'s objects and B-8's layers into `scene` (module doc).
pub fn compose_halo3_layers(
    level: &Level,
    assembly: &Halo3LevelAssembly,
    source: &LevelSource,
    state: &Arc<Halo3LevelState>,
    scene: &mut Halo3Scene,
) -> Halo3Composed {
    compose_halo3_layers_through(level, assembly, source, state, scene, &source.tags())
}

pub(crate) fn compose_halo3_layers_through(
    level: &Level,
    assembly: &Halo3LevelAssembly,
    source: &LevelSource,
    state: &Arc<Halo3LevelState>,
    scene: &mut Halo3Scene,
    provider: &blam_sim::tag_files::BackendTags,
) -> Halo3Composed {
    let mut out = Halo3Composed::default();
    let mut timings = crate::render::render_structure::Timings::start();
    let tag_source = source.tag_source();

    // 1. Objects (B-7 placed, B-5 meshed and shaded).
    let lighting: Vec<Sh9Light> = assembly.object_lights.iter().map(|l| l.light).collect();
    let cubemaps: Vec<Option<ClusterCubemaps>> = assembly.bsps.iter().map(|b| b.cubemaps.clone()).collect();
    let mut objects = halo3_level_objects(level, &Halo3ObjectInputs { lighting: &lighting, cubemaps: &cubemaps }, provider);
    out.notes.extend(objects.warnings.iter().cloned());
    // A placed-dead biped with no stored pose freezes in its idle frame 0
    // (`objects::halo3_dead_rest_clip`).
    crate::render::render_objects::halo3_dead_rest_poses(&source.host, &tag_source, source.game, &level.scenario, &mut objects, &mut out.notes);
    // The flocks' settled boids, creatures beside the placed objects
    // (`effects::flocks`), so they mesh, light, cast and fade as objects do.
    match provider.read_tag_shared("scenario", &level.scenario.path) {
        Ok(tag) => {
            let instances = blam_sim::ai::ai_flocks::flock_instances_read(&tag.root());
            drop(tag);
            let mut warnings = Vec::new();
            let creatures = level_flock_creatures(level, &instances, provider, FLOCK_SEED, &mut warnings);
            let mut placed = append_flock_creatures(&mut objects, &creatures, level, &cubemaps, provider);
            placed.warnings.extend(warnings);
            out.notes.extend(placed.warnings.iter().cloned());
            out.frame.flocks = Some(placed);
        }
        Err(error) => out.notes.push(format!("flocks: {}: {error:?}", level.scenario.path)),
    }
    // The objects hanging from a sky draw with it (`scenario_sky::sky_children`).
    let sky_children = blam_sim::scenario::scenario_sky::sky_children(level, &objects);
    let first_material = scene.scene.materials.len();
    let (first_instance, first_mesh) = (scene.scene.instances.len() as u32, scene.scene.meshes.len() as u32);
    let mut shaders = Halo3Shaders::new(&source.host, &tag_source);
    // Devices at their position (built into their meshes), and the gear
    // machines turning on the clock (the cyberdyne jump fans).
    let device_animations = crate::render::render_objects::halo3_device_poses(&source.host, &tag_source, provider, &mut objects, &mut out.notes);
    let fade = ObjectFadeStipple::of(source);
    {
        // Each object's change colours, sphere, device values and turning
        // pose reach its draws through its instance's pick id (B-5's shared
        // materials).
        let mut meshes = Halo3ObjectMeshes::new(&source.host, &tag_source, &mut shaders, DepthConvention::Direct, Some(Arc::from(objects.lights.clone())))
            .with_tag_provider(provider)
            .with_objects(Halo3LevelObjectState::of_animated(&objects, &device_animations))
            // Placed objects fog and expose as the level's view does, as the
            // sky does (every render method's fog, `render_method_submit`).
            .with_level(Arc::clone(state))
            .with_fade(&fade);
        let mut build = |s: &mut Scene, m: &Halo3ObjectModel, r: &RegionMask, pose: Option<&[[f32; 4]]>| -> Vec<(MeshId, [f32; 12])> { meshes.build_posed(s, m, r, pose) };
        out.placed = halo3_place_object_meshes_except(&mut scene.scene, &objects, &sky_children.iter().map(|&(o, _)| o).collect::<Vec<_>>(), &mut build);
        crate::render::render_objects::sort_turning_devices(&mut scene.scene, out.placed.instances.clone(), &device_animations, meshes.sort_nodes());
        out.notes.extend(meshes.notes.iter().cloned());
    }
    for entry in &mut scene.scene.materials[first_material..] {
        entry.passes = Arc::new(ObjectEntries { inner: Arc::clone(&entry.passes), fade: fade.clone(), sky: false });
    }
    scene.record_span("halo3 objects", first_instance, first_mesh);
    timings.step("objects (placed, meshed, shaded)");

    // 1b. The sky objects (`create_sky_objects`; `sky` module doc), after
    // the placed objects, meshed apart so their materials are their own and
    // their transparents take the sky's sort offset.
    let mut sky_warnings = Vec::new();
    let skies = render_sky::append_sky_objects(&mut objects, level, &state.skies, provider, &mut sky_warnings);
    out.notes.extend(sky_warnings);
    let first_material = scene.scene.materials.len();
    let (first_instance, first_mesh) = (scene.scene.instances.len() as u32, scene.scene.meshes.len() as u32);
    {
        // The sky's render methods fog as their flags say with the view's
        // atmosphere and draw at the view's exposure, as every render
        // method does (`render_method_submit_volatile_per_shader`):
        // riverworld's dome takes `haze_skydome` (setting 1), its blue
        // (F10-SKYATM).
        let mut meshes = Halo3ObjectMeshes::new(&source.host, &tag_source, &mut shaders, DepthConvention::Direct, Some(Arc::from(objects.lights.clone())))
            .with_tag_provider(provider)
            .with_objects(Halo3LevelObjectState::of(&objects))
            .with_level(Arc::clone(state));
        let mut build = |s: &mut Scene, m: &Halo3ObjectModel, r: &RegionMask, pose: Option<&[[f32; 4]]>| -> Vec<(MeshId, [f32; 12])> { meshes.build_posed(s, m, r, pose) };
        out.frame.skies = render_sky::place_sky_objects(&mut scene.scene, &objects, &skies, &sky_children, &mut build);
        out.notes.extend(meshes.notes.iter().map(|n| format!("sky: {n}")));
    }
    for entry in &mut scene.scene.materials[first_material..] {
        entry.passes = Arc::new(ObjectEntries { inner: Arc::clone(&entry.passes), fade: fade.clone(), sky: true });
    }
    scene.record_span("halo3 sky", first_instance, first_mesh);
    timings.step("sky objects");

    // 2. B-8's layers.
    let targets = layer_targets();
    let mut materials = Halo3LayerMaterials::new(&source.host, &tag_source, &source.definitions_root, Arc::clone(state));
    let mut explicit = Halo3Shaders::new(&source.host, &tag_source);
    let water = water_inputs_load(provider, level);
    // W5: the tessellated patch, under-water fog and the cull flip.
    let mut water_setup = WaterSetup { volumes: water_volumes_load(provider, level), state: Some(Arc::clone(state)), ..WaterSetup::default() };
    // H3-RIPPLE: the started attachments' `rwrd` parts over the water feed
    // the ripple ring; its two surfaces follow W3's distortion target.
    // FX-AUDIT G.2: colliders that `collide with media` meet this water.
    // And placed objects, for colliders that `collide with scenery`,
    // `vehicles` or `bipeds` (CE-FX-AUDIT, `next::effects::object_collision`).
    // The assembly's, when its object lighting placed them.
    let placed_objects: Arc<dyn blam_sim::physics::collisions::ObjectColliders> =
        match &assembly.object_colliders {
            Some(objects) => Arc::clone(objects),
            None => {
                let built = blam_sim::physics::collision_models::ObjectCollision::build(level, &tag_source, source.game);
                out.notes.push(format!("effect scenery: {} object collision BSPs placed", built.len()));
                Arc::new(built)
            }
        };
    let mut effect_loader = EffectSceneryLoader::new(&source.host, &tag_source, source.game)
        .with_objects(HALO3_EFFECT_OBJECTS)
        .with_live(&objects.live)
        .with_water(Arc::new(water_setup.volumes.clone()))
        .with_object_collision(placed_objects);
    let ripple_parts = effect_loader.ripple_parts(level, STILL_TIME);
    if source.game == blam_tags::game::GameId::Halo3Odst {
        out.frame.placement_frame_effects.extend(ripple_parts.iter().filter_map(|(index, ..)| level.objects.get(*index).map(|object| object.placement)));
    }
    let mut ripples = Halo3Ripples::load_with(ripple_parts, provider, &water_setup.volumes, &mut out.notes, blam_sim::effects::ripples::RippleRules::Halo3);
    if let Some(ripples) = &mut ripples {
        ripples.follow(&objects.hidden);
        let first = RigTargets::halo3().base + RigTargets::descs().len() as u32 + 1;
        crate::render::render_water::wire_ripples(ripples, &mut water_setup, provider, &tag_source, TargetRef::Frame(first), TargetRef::Frame(first + 1));
    }
    out.frame.ripples = ripples.map(Arc::new);
    add(scene, halo3_water_layer_with(level, &water, &mut materials, &targets, water_setup, Some(&mut explicit)), &mut out.notes);
    timings.step("water");
    let systems = runtime_decal_inputs_load(provider, level);
    let base = scene.scene.instances.len() as u32;
    let decals = level_decals_layer(&level.portals, &assembly.decals, &systems, &mut materials, &targets, |local, _, clusters| {
        out.whole.extend(clusters.iter().map(|&cluster| (cluster, base + local)));
    });
    add(scene, decals, &mut out.notes);
    timings.step("decals");
    let decorator_inputs = decorator_draw_inputs_load(provider, level);
    out.notes.extend(decorator_inputs.warnings.iter().cloned());
    let models = decorator_models_load(provider, &decorator_inputs);
    out.notes.extend(models.warnings.iter().cloned());
    // ODST-PURPLE: each cluster's decorators take the sun of the cluster's
    // zone-set visible sky as `(direction, colour)` (`decorator_sun`, as
    // `render_decorators` binds it). The sky's sun is stored `(intensity,
    // direction)` (`sky::SkyLight::sun`); passed as it was, the sun's
    // direction became its colour: sc110's (−0.39, −0.59, 0.71) drew the
    // `still + sun light only` decorators (tire, kelp, rocks) violet.
    #[cfg(any(test, feature = "test-support"))]
    let as_stored = DECORATOR_SUN_AS_STORED.get();
    #[cfg(not(any(test, feature = "test-support")))]
    let as_stored = false;
    let sun = |bsp: u8, cluster: u16| {
        let sky = level.portals.visible_sky(blam_sim::structures::structure_bsp_constants::ClusterReference { bsp, cluster });
        let sun = decorator_sun(sky, &state.skies);
        if as_stored { sun.map(|(direction, colour)| (colour, direction)) } else { sun }
    };
    // The level's winds by Halo 3's rule (`games::halo3::decorators`, "Wind").
    let decorator_wind = {
        use crate::decorators::decorators_halo4::H4DecoratorWind;
        use blam_sim::scenario::wind_halo4::WindRule;
        use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
        use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
        use crate::render::render::LayerMaterials as _;
        let bilinear = SamplerState { filter: Filter::Bilinear, ..SamplerState::wrap() };
        let mut texture = |path: &str| materials.bitmap(path, bilinear);
        Arc::new(H4DecoratorWind::read_gen3(provider, &level.scenario.path, WindRule::Halo3, &mut texture))
    };
    let layer = halo3_decorators_layer(
        &assembly.decorators,
        &decorator_inputs,
        &models,
        &mut explicit,
        &mut materials,
        &targets,
        &Some(Arc::clone(state)),
        &sun,
        source.game == blam_tags::game::GameId::Halo3Odst,
        Some(&decorator_wind),
    );
    add(scene, layer, &mut out.notes);
    timings.step("decorators");
    // ODST's level throttle can turn patchy fog off (`disable patchy fog`,
    // ODST Sapien 0x1408746C0); Halo 3's has no such flag.
    if let Some(skya) = &assembly.atmosphere
        && blam_sim::render::rasterizer_performance_throttles::level_patchy_fog_enabled(&crate::host::loader(&source.host, &tag_source), &level.scenario.path)
    {
        match provider.read_reference_shared(&skya.tag) {
            Ok(tag) => {
                let root = tag.root();
                let globals = PatchyFogGlobals::read(&root);
                let settings = PatchyFogSetting::read_all(&root);
                let built = crate::render::render_structure::starting_camera(&scene.scene).view([1280, 720]);
                let first_mesh = scene.scene.meshes.len() as u32;
                let distance = globals.transparent_sort_distance;
                if let Some((mut layer, mut fog)) = patchy_fog_layer(&mut explicit, &mut materials, &targets, Some(Arc::clone(state)), globals, &built, &mut out.notes) {
                    fog.mesh = MeshId(fog.mesh.0 + first_mesh);
                    let sort = view_sorted_fog(&mut layer, distance, &built);
                    add(scene, layer, &mut out.notes);
                    out.frame.patchy_fog = Some(Mutex::new(PatchyFogDraw { fog, settings, built, sort }));
                }
            }
            Err(error) => out.notes.push(format!("patchy fog: {}: {error:?}", skya.tag.path)),
        }
    }
    out.notes.extend(materials.failures.iter().cloned());
    out.shaders = std::mem::take(&mut materials.stages);
    timings.step("patchy fog");

    // 4. FX's particles (before the rig, which takes no particle as a caster).
    let first_fx = (scene.scene.instances.len() as u32, scene.scene.meshes.len() as u32);
    let effects = compose_effects(level, assembly, source, provider, &mut scene.scene, &mut out.notes, (&mut effect_loader, &mut out.frame.placement_frame_effects));
    scene.record_span("effects", first_fx.0, first_fx.1);
    sort_effects_with_the_scene(&mut scene.scene, first_fx.0);
    // W3's distortion target sits after the rig's targets.
    let distortion = TargetRef::Frame(RigTargets::halo3().base + RigTargets::descs().len() as u32);
    if let Some(mut effects) = effects {
        effects.follow(&objects.hidden, &scene.scene);
        let effects = Arc::new(effects);
        let bends = effects.counts.distortions > 0;
        if bends {
            scene.shaders.extend(distortion_shaders());
        }
        let (lit, fx_state, made) = (targets.lit[0], Arc::clone(state), Arc::clone(&effects));
        out.frame.per_view.push(Box::new(move |view: &View| {
            let instances = made.shown(camera_setting(&fx_state));
            if instances.is_empty() {
                return Vec::new();
            }
            // The fogging particles' `v_atmosphere_constant_*`: the view's
            // (`restore_default_atmosphere_constants`), as its lit passes have.
            // and the view's exposure (`v_exposure`, `v_alt_exposure`), as
            // the level's own materials are exposed at.
            let globals = fx_state.view();
            let fog = fx_state.fog_constants(crate::render::views::render_player_view::Fog::View, &globals);
            let exposure = [globals.camera_fx.g_exposure()[0], globals.camera_fx.g_alt_exposure()[1]];
            for feed in &made.feeds {
                feed.set_view_terms(Some(fog), Some(exposure));
            }
            if let Some(volumes) = &made.volumes {
                volumes.feed.set_view_terms(Some(fog), Some(exposure));
            }
            // The particles draw in the shared transparent sort, from the
            // frame's visible set ([`Halo3Frame::add_effects`]).
            let visible = VisibleSet { instances, objects: Vec::new() };
            let mut stages = Vec::new();
            if bends {
                // W3: `submit_distortions` at the game's half size, before the transparents.
                stages.push((Halo3Slot::Transparents, half_distortion_stage(distortion, view, Some(visible))));
            }
            if bends {
                // `apply_distortions`: after the transparents and patchy fog,
                // before the rig's flares (this closure is pushed before the rig's).
                let targets = DistortionTargets { color: lit, copy: SCENE_COPY, distortion };
                stages.extend(apply_stages(&targets, DistortionResolution::Half).into_iter().map(|s| (Halo3Slot::AfterTransparents, s)));
            }
            stages
        }));
        out.frame.effects = Some(effects);
    }
    timings.step("effects (scenery and weather particles)");

    // 3. B-7's lighting rig, over every caster above.
    let (palettes, palette_warnings) = structure_marker_light_palettes_load(level, provider);
    out.notes.extend(palette_warnings);
    let lights = halo3_level_lights(level, &palettes, Some(&objects), provider);
    out.notes.extend(lights.warnings.iter().cloned());
    let mut flares = halo3_flare_sources(level, &objects, &lights, 0.0, provider);
    // PROJ: the flares of projectiles' own effects, which ride their flights.
    let projectile_flares = effect_loader.projectile_flares(level, blam_sim::game::game_time::STILL_TIME);
    if source.game == blam_tags::game::GameId::Halo3Odst {
        out.frame.placement_frame_effects.extend(projectile_flares.iter().filter_map(|flare| level.objects.get(flare.object as usize).map(|object| object.placement)));
    }
    let moving_flares = crate::render::render_lens_flares::add_projectile_flares(&mut flares, &projectile_flares, provider);
    out.notes.extend(flares.warnings.iter().cloned());
    let targets = RigTargets::halo3();
    let base_targets = targets.base;
    // The turning gears' casters turn with them (`PosedShadowGenerate`).
    let devices: Option<crate::render::render_objects::DeviceAnimations> =
        device_animations.iter().any(Option::is_some).then(|| device_animations.into());
    let mut rig = Halo3LightingRig::with_devices(&scene.scene, &objects, devices.as_ref(), &lights, &flares, &tag_source, targets);
    let base = scene.scene.instances.len() as u32;
    scene.add_layer(rig.take_layer());
    hang_moving_flares(&mut scene.scene, base, moving_flares);
    let rig = Arc::new(LevelRig { rig, objects, lights, flares, base, ticked: Arc::default(), casters: HashMap::new(), shown: EditSlot::default() });
    let mut descs = RigTargets::descs();
    descs.push(distortion_target());
    if out.frame.ripples.is_some() {
        // H3-RIPPLE: the ripple passes' height and slope, named in the water's setup.
        descs.extend(crate::render::render_water::ripple_target_descs());
    }
    out.frame.targets = Some((base_targets, descs));
    let (made, state) = (Arc::clone(&rig), Arc::clone(state));
    out.frame.per_view.push(Box::new(move |view: &View| made.shown.or(&made).stages(view, &state)));
    out.rig = Some(rig);
    timings.step("lights, flares and the lighting rig");
    out.timings = timings.done();
    out
}

/// Hang each moving flare's motion on its quad ([`Scene::moving`]): the
/// rig layer from `base` picks its quads by their source's index
/// (`add_flare_quads`' `PickId::new(10, source)`).
fn hang_moving_flares(scene: &mut Scene, base: u32, moving: Vec<(u32, Arc<dyn crate::render::render_scene::InstanceMotion>)>) {
    for (source, motion) in moving {
        let pick = crate::render::render_instance::PickId::new(10, source);
        let quad = scene.instances.iter().enumerate().skip(base as usize).find(|(_, instance)| instance.pick == pick && instance.tags.intersects(DrawableTags::FLARE));
        if let Some((index, _)) = quad {
            scene.moving.insert(index as u32, motion);
        }
    }
}

/// Which created objects start their attached effects in a Halo 3 or ODST
/// level: every one. `object_new` runs `attachments_new` for every object
/// (Ares `objects.cpp:2268`), which runs `attachments_update` for all but
/// effect scenery (`objects.cpp:10430`); it starts each `effect` attachment
/// looping whose `primary scale` is unset or active (`objects.cpp:10586`).
/// Riverworld's man cannons are plain scenery (`man_cannon.scenery` under
/// `levels\multi\riverworld\fx`, a null model attaching the effect);
/// FX's effect-scenery-only rule (`SceneryObjects::of_game`) left them
/// dark. Objects whose effects all name a scale (vehicles' engines, weapons'
/// charge) start none.
pub const HALO3_EFFECT_OBJECTS: SceneryObjects = SceneryObjects::Attached;

/// FX's particle sets of `level` attached to `scene` (module doc, step 4),
/// or `None` with nothing to draw.
fn compose_effects(
    level: &Level,
    assembly: &Halo3LevelAssembly,
    source: &LevelSource,
    provider: &blam_sim::tag_files::BackendTags,
    scene: &mut Scene,
    notes: &mut Vec<String>,
    (loader, frame_effects): (&mut EffectSceneryLoader<'_>, &mut std::collections::HashSet<u32>),
) -> Option<Halo3Effects> {
    let tag_source = source.tag_source();
    let read_throttle = || blam_sim::render::rasterizer_performance_throttles::level_particle_throttle(
        &crate::host::loader(&source.host, &tag_source), &level.scenario.path, source.game,
    );
    let odst_throttle = if source.game == blam_tags::game::GameId::Halo3Odst { Some(read_throttle()) } else { None };
    // Pre-roll from the set's still eye. ODST uses the level's throttle
    // on that first advance because submit reads the saved location LOD.
    // Read the attachments of every created object (F11-OBJECTS).
    let mut sets: Vec<ParticleSet> = if let Some(throttle) = odst_throttle {
        loader.sets_with_throttle(level, STILL_TIME, None, throttle)
    } else {
        loader.sets(level, STILL_TIME, None)
    };
    notes.extend(loader.notes.iter().cloned());
    for set in &mut sets {
        if let Some(light) = set.object.and_then(|object| assembly.object_lights.get(object as usize)) {
            set.lighting = ravi_constants(&light.light, 1.0);
            set.diffuse = light.diffuse;
        }
    }
    let scenery_sets = sets.len();
    let built = crate::render::render_structure::starting_camera(scene).view([1280, 720]);
    let mut weather_settings = Vec::new();
    if let Some(skya) = &assembly.atmosphere {
        match provider.read_reference_shared(&skya.tag) {
            Ok(tag) => {
                let effects = skya_weather_effects(&tag.root());
                // Every cluster's setting: which draws is picked per view.
                let clusters: Vec<(usize, u16)> = assembly
                    .bsps
                    .iter()
                    .enumerate()
                    .flat_map(|(slot, bsp)| (0..bsp.atmosphere_settings.len() as u16).map(move |cluster| (slot, cluster)))
                    .collect();
                let reader = crate::host::loader(&source.host, &tag_source);
                // The structure the `gpu occlusion` weather hides under, read
                // once from the scene's structure (H3-WEATHER).
                let mut shelter: Option<Arc<blam_sim::effects::weather_particle_systems::WeatherShelter>> = None;
                for weather in halo3_weather(assembly, &effects, &clusters) {
                    match weather_set(&reader, &source.definitions_root, source.game, &weather.effect.path, built.position) {
                        Ok(mut set) => {
                            if set.systems().iter().any(|system| system.weather_occluded()) {
                                let shared = shelter.get_or_insert_with(|| Arc::new(crate::effects::weather_particle_systems::weather_shelter_from_scene(scene)));
                                set.shelter = Some(Arc::clone(shared));
                            }
                            if let Some(throttle) = odst_throttle {
                                set.pre_roll(STILL_TIME, None, throttle);
                            } else {
                                set.advance_still(STILL_TIME);
                            }
                            weather_settings.push(weather.setting);
                            sets.push(set);
                        }
                        Err(why) => notes.push(why),
                    }
                }
            }
            Err(error) => notes.push(format!("weather: {}: {error:?}", skya.tag.path)),
        }
    }
    // FX-AUDIT: the same started attachments' light volumes and beams
    // (`event_generate_part`, halo3.dll 0x180154288), lit beams by the
    // object's probe as its sets are.
    use crate::gpu_particle::light_volume_gpu::Halo3LevelVolumes;
    use crate::gpu_particle::light_volume_gpu::LevelPart;
    let notes_read = loader.notes.len();
    let parts: Vec<(usize, LevelPart)> = loader
        .effect_parts(level, STILL_TIME)
        .into_iter()
        .map(|(object, mut part)| {
            if odst_throttle.is_some() && let Some(owner) = level.objects.get(object) {
                frame_effects.insert(owner.placement);
            }
            if let (LevelPart::Beam(beam), Some(light)) = (&mut part, assembly.object_lights.get(object)) {
                beam.lighting = ravi_constants(&light.light, 1.0);
            }
            (object, part)
        })
        .collect();
    // H3-SCREENFX: and their area screen effects.
    if odst_throttle.is_some() {
        frame_effects.extend(loader.screen_effect_owners(level, STILL_TIME).into_iter().filter_map(|index| level.objects.get(index).map(|object| object.placement)));
    }
    let screen = blam_sim::effects::screen_effect::Halo3LevelScreen::read(loader.screen_effects(level, STILL_TIME), &crate::host::loader(&source.host, &tag_source), &level.scenario.path);
    notes.extend(loader.notes.iter().skip(notes_read).cloned());
    if sets.is_empty() && parts.is_empty() && screen.is_none() {
        return None;
    }
    if odst_throttle.is_none() {
        let throttle = read_throttle();
        for set in &mut sets {
            set.set_throttle(throttle);
        }
    }
    let origins: Vec<[f32; 3]> = sets.iter().map(ParticleSet::origin).collect();
    let owners: Vec<_> = if odst_throttle.is_some() { sets[..scenery_sets].iter().map(|set| set.object).collect() } else { Vec::new() };
    let layer = EffectsLayer::attach(sets, scene, &built, Some(layer_targets().depth));
    notes.extend(layer.notes.iter().cloned());
    let scenery = (0..scenery_sets).map(|set| (origins[set], layer.instances_of(set).to_vec())).collect();
    let mut placement_particles = HashMap::<u32, Vec<u32>>::new();
    for (set, owner) in owners.into_iter().enumerate() {
        if let Some(owner) = owner.and_then(|index| level.objects.get(index as usize)) {
            placement_particles.entry(owner.placement).or_default().extend_from_slice(layer.instances_of(set));
        }
    }
    let weather = weather_settings.iter().enumerate().map(|(k, &setting)| (setting, layer.instances_of(scenery_sets + k).to_vec())).collect();
    let volumes = Halo3LevelVolumes::attach(parts, scene, Some(layer_targets().depth));
    if let Some(volumes) = &volumes {
        notes.extend(volumes.notes.iter().cloned());
    }
    Some(Halo3Effects { scenery, placement_particles, weather, feeds: layer.feeds.clone(), counts: layer.counts, volumes, screen, stand_ins: ObjectStandIns::default() })
}

#[cfg(test)]
mod tests_halo3_compose {
    use super::*;
    use crate::render::render::tests::cube;
    use crate::render::render::tests::material;
    use crate::render::render::tests::place;
    use crate::render::render_mesh::PartKind;
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

    /// F11-OBJECTS: riverworld's man cannons (plain scenery attaching an
    /// unscaled effect) get particle sets under the compose's rule
    /// ([`HALO3_EFFECT_OBJECTS`]); control: FX's effect-scenery-only rule
    /// gives them none. No parked vehicle starts an effect (every vehicle
    /// effect names a scale: engines on `driver_seat_power`, boost). Prints
    /// the counts.
    #[test]
    fn riverworld_man_cannons_start_their_effects() {
        use blam_sim::game::game_time::STILL_TIME;
        use blam_sim::objects::object_placement::{CreationOptions, ObjectType};
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_tags::game::GameId;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
        let file = tags.join("levels/multi/riverworld/riverworld.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = blam_sim::tag_files::BackendTags::kit_folder(GameId::Halo3, &tags, &definitions);
        let level = level_load(&provider, "levels\\multi\\riverworld\\riverworld", None, &CreationOptions::default()).expect("riverworld loads");
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, GameId::Halo3);
        let names = |objects: SceneryObjects| -> Vec<String> {
            let mut loader = EffectSceneryLoader::new(&crate::host::test_host(), &source, GameId::Halo3).with_objects(objects);
            let sets = loader.sets(&level, STILL_TIME, None);
            println!("riverworld {objects:?}: {} sets; notes {:?}; names {:?}", sets.len(), loader.notes, sets.iter().map(|s| s.name.clone()).collect::<Vec<_>>());
            sets.into_iter().map(|s| s.name.to_ascii_lowercase()).collect()
        };
        let placed_cannons = level
            .objects
            .iter()
            .filter(|o| level.scenario.placements[o.placement as usize].definition.as_ref().is_some_and(|d| d.path.to_ascii_lowercase().contains("man_cannon\\")))
            .count();
        let ours = names(HALO3_EFFECT_OBJECTS);
        let cannons = ours.iter().filter(|n| n.contains("man_cannon")).count();
        let vehicles = level
            .objects
            .iter()
            .enumerate()
            .filter(|(_, o)| level.scenario.placements[o.placement as usize].kind == ObjectType::Vehicle)
            .filter(|(i, _)| ours.iter().any(|n| n.ends_with(&format!("(object {i})"))))
            .count();
        println!("riverworld: {placed_cannons} man cannon objects created, {cannons} man cannon sets, {vehicles} vehicle sets");
        assert!(placed_cannons > 0, "riverworld creates its man cannons");
        assert!(cannons > 0, "the man cannons' effects start");
        assert_eq!(vehicles, 0, "a parked vehicle's effects all name a scale");
        let fx = names(SceneryObjects::EffectScenery);
        assert!(!fx.iter().any(|n| n.contains("man_cannon")), "control: the effect-scenery rule leaves the man cannons dark");
    }

    /// The object alias hands the frame's lit entries to B-5's lit entry,
    /// and nothing else: albedo stays albedo, an unknown entry is unknown.
    #[test]
    fn object_entries_map_the_frame_entries_to_the_lit_one() {
        assert_eq!(ObjectEntries::map_for(false, STATIC_LIGHTING), LIT);
        assert_eq!(ObjectEntries::map_for(false, TRANSPARENT), LIT);
        let albedo = crate::render::views::render_player_view::ALBEDO;
        assert_eq!(ObjectEntries::map_for(false, albedo), albedo);
        assert_ne!(ObjectEntries::map_for(false, EntryName("water")), LIT);
        // A placed object's blended parts are in the scene's sort, not the
        // sky's; the sky's are in its own sort, not the scene's.
        assert_ne!(ObjectEntries::map_for(false, SKY_TRANSPARENT), LIT);
        assert_eq!(ObjectEntries::map_for(true, SKY_TRANSPARENT), LIT);
        assert_ne!(ObjectEntries::map_for(true, TRANSPARENT), LIT);
        assert_eq!((ObjectEntries::map_for(true, STATIC_LIGHTING), ObjectEntries::map_for(true, albedo)), (LIT, albedo));
        // ODST's faded draws are the same passes.
        assert_eq!((ObjectEntries::map_for(false, ALBEDO_FADED), ObjectEntries::map_for(false, STATIC_LIGHTING_FADED)), (albedo, LIT));
        assert_eq!(ObjectEntries::map_for(false, STIPPLE), STIPPLE);
    }

    /// Each game's fade on the entries drawn into the view: Halo 3 tests the
    /// view's dither under the object's value; ODST draws whole parts in
    /// mode 23 and faded ones in 22, after a pre-pass, with the flags alone.
    /// A shadow map's entry keeps the material's own state.
    #[test]
    fn object_entries_draw_in_their_games_fade_stencil() {
        use crate::rasterizer::rasterizer_stipple_odst::{OdstStencilMode, stencil_mode};
        use crate::render::render_lightmap_shadows::SHADOW_GENERATE;
        use crate::render_methods::render_method_submit::{DECAL, OBJECT_ALBEDO_STENCIL_VALUE};

        /// Answers every entry with the plain pass.
        struct Every;
        impl MaterialPasses for Every {
            fn pass(&self, _: EntryName, vertex: VertexKind) -> Option<PassRef> {
                PlainMaterial::new([1.0; 4]).pass(crate::render::render_plain::MATERIAL, vertex)
            }
        }

        let own = Every.pass(ALBEDO, VertexKind::Skinned).unwrap().state.stencil;
        let dither = constant_texture(InterfaceTextureKind::D2, [0; 4]);
        let (mode_16, whole) = (object_rendering_stencil(), stencil_mode(OdstStencilMode::ObjectNoStipple));
        for (fade, main, reference, prepass) in [
            (ObjectFadeStipple::Dither, mode_16, OBJECT_ALBEDO_STENCIL_VALUE, false),
            (ObjectFadeStipple::Prepass(Some(dither)), whole, 0x20, true),
            (ObjectFadeStipple::Prepass(None), whole, 0x20, false),
        ] {
            let odst = matches!(fade, ObjectFadeStipple::Prepass(_));
            let entries = ObjectEntries { inner: Arc::new(Every), fade, sky: false };
            let stencil = |entry| entries.pass(entry, VertexKind::Skinned).map(|pass| pass.state.stencil);
            for entry in [ALBEDO, DECAL, STATIC_LIGHTING, TRANSPARENT] {
                assert_eq!(stencil(entry), Some(main), "{entry:?}");
                assert_eq!(entries.stencil_reference(entry), Some(reference), "{entry:?}");
            }
            if odst {
                for entry in [ALBEDO_FADED, STATIC_LIGHTING_FADED] {
                    assert_eq!(stencil(entry), Some(stencil_mode(OdstStencilMode::ObjectStipple)), "{entry:?}");
                    assert_eq!(entries.stencil_reference(entry), Some(0x20), "mode 22 passes where bit 0 is set: the reference leaves it clear");
                }
            }
            assert_eq!(stencil(STIPPLE).is_some(), prepass, "only a kit with a dither draws the pre-pass");
            assert_eq!(stencil(SHADOW_GENERATE), Some(own));
            assert_eq!(entries.stencil_reference(SHADOW_GENERATE), None);
        }
    }

    /// Counts follow the tags, and a list counts only what it names.
    #[test]
    fn layer_counts_follow_the_tags() {
        let mut scene = Scene::default();
        scene.meshes.push(cube(crate::render_methods::render_method_submit::MaterialId(0), PartKind::Opaque, 1.0));
        scene.materials.push(material([1.0; 4]));
        for tags in [DrawableTags::OBJECT, DrawableTags::DECAL, DrawableTags::DECAL_LIT, DrawableTags::DECORATOR, DrawableTags::STRUCTURE] {
            let mut instance = place(0, IDENTITY_TRANSFORM, 0);
            instance.tags = tags;
            scene.instances.push(instance);
        }
        let all = LayerCounts::of(&scene, None);
        assert_eq!(all, LayerCounts { objects: 1, decals: 2, decorators: 1, water: 0, patchy_fog: 0 });
        let some = LayerCounts::of(&scene, Some(&[0, 4]));
        assert_eq!(some, LayerCounts { objects: 1, ..Default::default() });
    }

    /// A material answering `entry` alone, with the plain pass.
    struct Answers(EntryName);

    impl MaterialPasses for Answers {
        fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
            use crate::render::render_plain::MATERIAL;
            use crate::render::render_plain::PlainMaterial;
            (entry == self.0).then(|| PlainMaterial::new([1.0; 4]).pass(MATERIAL, vertex)).flatten()
        }
    }

    /// The level's effects sort with patchy fog and the scene's
    /// transparents, as the engine's one `c_transparency_renderer` holds
    /// them: from the user's guardian camera, a particle 150 units ahead
    /// draws before the fog (sorted 100 ahead) and the man cannon's beam,
    /// 45 ahead, after it, all in the shared sort, and a particle writes
    /// both of the lit pass's targets. The control, the old frame (a
    /// particle stage of its own before the sort), draws both particles
    /// first and the fog over the beam.
    #[test]
    fn effects_sort_with_patchy_fog_in_the_shared_transparent_sort() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use crate::effects::effects::particle_stage;
        use blam_sim::render::camera_fx_settings::CameraFxValues;
        use crate::render::views::render_player_view::SCENE_DRAWABLES;
        use crate::render::views::render_player_view::TRANSPARENTS_STAGE;
        use crate::render::views::render_player_view::halo3_frame;
        use blam_tags::math::matrix_math::translation;
        use crate::render_methods::render_method_submit::MaterialEntry;
        use crate::render_methods::render_method_submit::MaterialId;
        use crate::render::render_stages::TargetFormats;
        use crate::render::render::plan_frame;
        use crate::render::render_stages::FrameDesc;
        use crate::render::render_stages::TargetRef;
        use blam_tags::math::RealPoint3d;
        let view = FlyingCamera { position: RealPoint3d { x: -0.14, y: 0.19, z: 17.29 }, yaw: 3.15, pitch: -0.32, fov_y: 1.2, speed: 1.0 }.view([2460, 1568]);
        let ahead = |d: f32| -> [f32; 3] { std::array::from_fn(|k| view.position[k] + view.forward[k] * d) };
        let mut scene = Scene::default();
        scene.materials.push(MaterialEntry { passes: Arc::new(Answers(TRANSPARENT)) });
        let particle: Arc<dyn MaterialPasses> = Arc::new(Answers(PARTICLE_ENTRY));
        scene.materials.push(MaterialEntry { passes: Arc::clone(&particle) });
        scene.meshes.push(cube(MaterialId(0), PartKind::Transparent, 1.0));
        scene.meshes.push(cube(MaterialId(1), PartKind::Transparent, 1.0));
        // 0: the fog, 1: the beam, 2: a far particle.
        for (mesh, tags, d) in [(0, DrawableTags::PATCHY_FOG.union(DrawableTags::SKY), 100.0), (1, DrawableTags::PARTICLES, 45.0), (1, DrawableTags::PARTICLES, 150.0)] {
            let mut instance = place(mesh, translation(ahead(d)), 0);
            instance.tags = tags;
            instance.cluster = None;
            scene.instances.push(instance);
        }
        let visible = VisibleSet { instances: vec![(0, 1.0), (1, 1.0), (2, 1.0)], objects: Vec::new() };
        let post = CameraFxValues::default().post_chain();
        // The draws' instances, stage by stage, in order.
        let drawn = |frame: &FrameDesc, scene: &Scene| -> Vec<u32> {
            let plan = plan_frame(frame, scene, &visible, &view, &TargetFormats::scene(frame));
            // Per record (a batch draws `count` records, merged instances).
            plan.stages.iter().flat_map(|stage| stage.batches.iter()).flat_map(|b| plan.record_instances[b.first as usize..(b.first + b.count) as usize].to_vec()).collect()
        };
        // Control: the old frame, the particles in their own stage.
        let mut old = halo3_frame(&post, &[(Halo3Slot::Transparents, particle_stage(TargetRef::Hdr, TargetRef::Depth))], &[]);
        old.stages.iter_mut().filter(|s| s.name == TRANSPARENTS_STAGE).for_each(|s| s.select.tags = SCENE_DRAWABLES);
        assert_eq!(drawn(&old, &scene), vec![2, 1, 0], "the control draws the fog last, over the beam");
        // The shared sort.
        sort_effects_with_the_scene(&mut scene, 0);
        let frame = halo3_frame(&post, &[], &[]);
        assert_eq!(drawn(&frame, &scene), vec![2, 0, 1], "far particle, fog, beam");
        let pass = scene.materials[1].passes.pass(TRANSPARENT, VertexKind::World).expect("the particle answers the sort");
        let own = particle.pass(PARTICLE_ENTRY, VertexKind::World).expect("its own pass");
        assert_eq!(pass.state.write_mask[..2], own.state.write_mask[..2]);
        assert!(pass.state.write_mask[1] != 0 && pass.state.write_mask[2..].iter().all(|&m| m == 0), "{:?}", pass.state.write_mask);
        assert!(scene.materials[0].passes.pass(PARTICLE_ENTRY, VertexKind::World).is_none(), "the fog is not wrapped");
    }

    /// Patchy fog sorts `Transparent sort distance` ahead of the view that
    /// draws it (`queue_patchy_fog`), not of the camera its quad was built
    /// for. A guardian case: the quad built for a starting camera that looks
    /// away, drawn from the user's camera over the man cannon with the beam
    /// 45 units ahead and a sort distance of 100. The fog must draw first
    /// (farther), its key exactly −100. The control, the built material
    /// with no correction (the old sort), puts the fog after the beam,
    /// which it then covered wherever the scene behind was far.
    #[test]
    fn patchy_fog_sorts_its_distance_ahead_of_each_view() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use crate::render::render_patchy_fog::patchy_fog_quad;
        use crate::render::render_sort::SortKey;
        use crate::render::render_sort::back_to_front;
        use blam_tags::math::RealPoint3d;
        let built = FlyingCamera { position: RealPoint3d { x: -40.0, y: -6.0, z: 2.0 }, yaw: 0.2, pitch: 0.1, fov_y: 1.2, speed: 1.0 }.view([1280, 720]);
        let view = FlyingCamera { position: RealPoint3d { x: -0.18, y: 0.45, z: 17.29 }, yaw: 3.30, pitch: -0.25, fov_y: 1.2, speed: 1.0 }.view([2460, 1568]);
        let distance = 100.0;
        let quad = patchy_fog_quad(&built, distance);
        let point = quad.parts[0].sort.expect("the quad has a sort point").position;
        let beam: [f32; 3] = std::array::from_fn(|k| view.position[k] + view.forward[k] * 45.0);
        let plain = material([1.0; 4]).passes;
        let key = |passes: &dyn MaterialPasses, at: [f32; 3]| SortKey::new(&view, passes.sort_layer(), at, passes.sort_offset());
        // Control: the built point, no correction. 0 is the beam, 1 the fog.
        let old = [key(plain.as_ref(), beam), key(plain.as_ref(), point)];
        println!("old fog key {} beam key {}", old[1].z_sort, old[0].z_sort);
        assert_eq!(back_to_front(&old), vec![0, 1], "the control draws the fog after the beam");
        let sorted = ViewSorted::new(Arc::clone(&plain), point, distance);
        sorted.follow(&view);
        let new = [key(plain.as_ref(), beam), key(&sorted, point)];
        assert_eq!(back_to_front(&new), vec![1, 0], "the fog draws before the beam");
        assert!((new[1].z_sort + distance).abs() < 1e-3, "the fog sorts its distance ahead: {}", new[1].z_sort);
        // From the built camera itself, no correction is needed.
        sorted.follow(&built);
        assert!(sorted.sort_offset().abs() < 1e-3, "{}", sorted.sort_offset());
    }

    /// Patchy fog reads the depth at `0.5 + 0.5 · texcoord`, so each
    /// pixel's texcoord must be its own place on the screen. The quad built
    /// for the 1280 × 720 starting camera (fov 1.2), drawn from a camera of
    /// another place, turn, field of view (0.9) and size (2460 × 1568, a
    /// Retina viewport), lands every texcoord on its own pixel, at the
    /// corners and at off-centre points, within 0.1 px (f32). The control, the
    /// built view under this view's projection (the old draw), misses by
    /// tens of pixels at the edges.
    #[test]
    fn patchy_fog_texcoords_land_on_their_own_pixels_at_any_view_size() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::render::render_view::mat_vec;
        use crate::render::render_patchy_fog::patchy_fog_quad;
        use blam_tags::math::RealPoint3d;
        let built = FlyingCamera { position: RealPoint3d { x: -61.0, y: -74.0, z: 40.0 }, yaw: 0.8, pitch: -0.35, fov_y: 1.2, speed: 1.0 }.view([1280, 720]);
        let size = [2460u32, 1568];
        let view = FlyingCamera { position: RealPoint3d { x: 7.62, y: -3.20, z: 19.14 }, yaw: 2.1, pitch: 0.2, fov_y: 0.9, speed: 1.0 }.view(size);
        let quad = patchy_fog_quad(&built, 100.0);
        let corner = |i: usize| -> [f32; 3] { std::array::from_fn(|k| f32::from_le_bytes(quad.vertices[i * 24 + k * 4..i * 24 + k * 4 + 4].try_into().expect("four bytes"))) };
        let texcoord = |i: usize| -> [f32; 2] { std::array::from_fn(|k| f32::from_le_bytes(quad.vertices[i * 24 + 16 + k * 4..i * 24 + 20 + k * 4].try_into().expect("four bytes"))) };
        // Corners 0..4 are (−1, 1), (−1, −1), (1, −1), (1, 1): a point of the
        // planar quad at texcoord t is the bilinear blend.
        let at = |t: [f32; 2]| -> ([f32; 3], [f32; 2]) {
            let (u, v) = ((t[0] + 1.0) / 2.0, (t[1] + 1.0) / 2.0);
            use blam_tags::math::real_math::lerp_points as lerp;
            let bottom = lerp(corner(1), corner(2), u);
            let top = lerp(corner(0), corner(3), u);
            (lerp(bottom, top, v), t)
        };
        let [w, h] = size.map(|n| n as f32);
        // The pixel a point draws at (stored clip, y turned: row 0 at clip
        // y +1) against the pixel whose depth it reads.
        let miss = |m: &blam_sim::render::render_view::Mat4, (p, t): ([f32; 3], [f32; 2])| -> f32 {
            let clip = mat_vec(m, [p[0], p[1], p[2], 1.0]);
            let drawn = [(clip[0] / clip[3] + 1.0) / 2.0 * w, (1.0 - clip[1] / clip[3]) / 2.0 * h];
            let read = [(0.5 + 0.5 * t[0]) * w, (0.5 + 0.5 * t[1]) * h];
            ((drawn[0] - read[0]).powi(2) + (drawn[1] - read[1]).powi(2)).sqrt()
        };
        let mut points: Vec<([f32; 3], [f32; 2])> = (0..4).map(|i| (corner(i), texcoord(i))).collect();
        points.extend([[0.6, -0.3], [-0.9, 0.85], [0.95, 0.95], [-0.2, -0.97]].map(at));
        let ours = patchy_fog_view_projection(&built, &view);
        let old = halo3_view_projection(&View { view: built.view, ..view });
        let worst = |m| points.iter().map(|&p| miss(m, p)).fold(0.0f32, f32::max);
        let (ours_worst, old_worst) = (worst(&ours), worst(&old));
        println!("the farthest a texcoord lands from its own pixel: ours {ours_worst} px, the view's own projection {old_worst} px");
        // f32 through an inverted frame 60 units off: 0.02 px measured.
        assert!(ours_worst < 0.1, "every texcoord on its own pixel: {ours_worst} px");
        assert!(old_worst > 40.0, "the control misses at the edges: {old_worst} px");
        // Drawn from the built camera itself, the transform is the identity.
        let unmoved = patchy_fog_world_transform(&built, &built);
        let identity = blam_sim::render::render_view::MAT4_IDENTITY;
        assert!((0..4).all(|c| (0..4).all(|r| (unmoved[c][r] - identity[c][r]).abs() < 1e-4)), "{unmoved:?}");
    }

    /// The pass's view ray, `normalize(world_space − eye_position)` with
    /// `world_space` the patched vertex stage's (the built quad's corner
    /// through [`patchy_fog_world_transform`]) and `eye_position` this view's,
    /// is the engine's: the ray through the same texcoord of this view's own
    /// quad (`render_patchy_fog.cpp` un-projects each view's corners), for a
    /// view of another place, turn, field of view and size than the built
    /// one, at the corners and off-centre. The control, the built quad's
    /// point from the built eye (the old terms), turns away by degrees.
    #[test]
    fn patchy_fog_view_rays_are_the_views_own() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::render::render_view::mat_vec;
        use crate::render::render_patchy_fog::patchy_fog_quad;
        use blam_tags::math::RealPoint3d;
        let built = FlyingCamera { position: RealPoint3d { x: -61.0, y: -74.0, z: 40.0 }, yaw: 0.8, pitch: -0.35, fov_y: 1.2, speed: 1.0 }.view([1280, 720]);
        let view = FlyingCamera { position: RealPoint3d { x: 7.62, y: -3.20, z: 19.14 }, yaw: 2.1, pitch: 0.2, fov_y: 0.9, speed: 1.0 }.view([2460, 1568]);
        let point = |quad: &crate::render::render_mesh::MeshDesc, t: [f32; 2]| -> [f32; 3] {
            let corner = |i: usize| -> [f32; 3] { std::array::from_fn(|k| f32::from_le_bytes(quad.vertices[i * 24 + k * 4..i * 24 + k * 4 + 4].try_into().expect("four bytes"))) };
            let (u, v) = ((t[0] + 1.0) / 2.0, (t[1] + 1.0) / 2.0);
            use blam_tags::math::real_math::lerp_points as lerp;
            lerp(lerp(corner(1), corner(2), u), lerp(corner(0), corner(3), u), v)
        };
        let ray = |p: [f32; 3], eye: [f32; 3]| -> [f32; 3] {
            let d: [f32; 3] = std::array::from_fn(|k| p[k] - eye[k]);
            let l = d.iter().map(|x| x * x).sum::<f32>().sqrt();
            d.map(|x| x / l)
        };
        let angle = |a: [f32; 3], b: [f32; 3]| (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0).acos().to_degrees();
        let (built_quad, own_quad) = (patchy_fog_quad(&built, 100.0), patchy_fog_quad(&view, 100.0));
        let world = patchy_fog_world_transform(&built, &view);
        let (mut ours_worst, mut old_worst) = (0.0f32, f32::INFINITY);
        for t in [[-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [0.6, -0.3], [-0.9, 0.85]] {
            let engine = ray(point(&own_quad, t), view.position);
            let b = point(&built_quad, t);
            let moved = mat_vec(&world, [b[0], b[1], b[2], 1.0]);
            let ours = ray([moved[0] / moved[3], moved[1] / moved[3], moved[2] / moved[3]], view.position);
            let old = ray(b, built.position);
            ours_worst = ours_worst.max(angle(ours, engine));
            old_worst = old_worst.min(angle(old, engine));
        }
        println!("the view ray against the engine's: ours at most {ours_worst}°, the built terms at least {old_worst}°");
        // f32 through an inverted frame 60 units off: 0.02° measured.
        assert!(ours_worst < 0.1, "every ray the engine's: {ours_worst}°");
        assert!(old_worst > 1.0, "the control turns away: {old_worst}°");
    }

    /// Patchy fog's eye terms: the pixel stage's height for sheet distance
    /// `d` is `ray.z · d + eye_position.z` with `ray = normalize(world_space
    /// − eye_position)` and `world_space` the built quad's corner, faded by
    /// `exp(k · (attenuation_data.x − height))`. Drawn from a camera moved
    /// (not turned) from the built one, the written constants give the
    /// engine's fade at the new eye: the ray through the corner from there,
    /// the height above the new eye. The control, this view's own eye and
    /// height, reads a ray toward the far quad and another fade.
    #[test]
    fn patchy_fog_eye_terms_follow_a_moved_camera() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use crate::render::render_patchy_fog::patchy_fog_quad;
        use blam_tags::math::RealPoint3d;
        let camera = |x: f32, y: f32, z: f32| FlyingCamera { position: RealPoint3d { x, y, z }, yaw: 0.8, pitch: -0.35, fov_y: 1.2, speed: 1.0 }.view([480, 270]);
        let (built, view) = (camera(-61.0, -74.0, 40.0), camera(8.0, -10.0, 17.0));
        let quad = patchy_fog_quad(&built, 100.0);
        // The bottom-left corner (vertex 1, 24 bytes each): its ray looks
        // down, while the ray from the moved eye to it climbs toward the
        // built camera.
        let corner: [f32; 3] = std::array::from_fn(|k| f32::from_le_bytes(quad.vertices[24 + k * 4..24 + k * 4 + 4].try_into().expect("four bytes")));
        let (full, k) = (8.5_f32, 0.55_f32);
        let globals = PatchyFogGlobals { distance_between_sheets: 2.0, ..PatchyFogGlobals::default() };
        let weighted = PatchyFogWeighted { full_intensity_height: full, half_intensity_height: full + std::f32::consts::LN_2 / k, density: 1.0, ..PatchyFogWeighted::default() };
        let state = crate::render::render_patchy_fog::PatchyFogState::default();
        let shader_fade = |constants: &[(String, Vec<f32>)], d: f32| {
            let get = |name: &str| constants.iter().find(|(n, _)| n == name).map(|(_, v)| v.clone()).expect(name);
            let (eye, attenuation) = (get("eye_position"), get("attenuation_data"));
            let ray: [f32; 3] = std::array::from_fn(|i| corner[i] - eye[i]);
            let length = ray.iter().map(|v| v * v).sum::<f32>().sqrt();
            (attenuation[1] * (attenuation[0] - (ray[2] / length * d + eye[2]))).exp().min(1.0)
        };
        // The engine's: the pixel's ray from this eye (the same turn as the
        // built camera's, so the built ray through the corner).
        let ray: [f32; 3] = std::array::from_fn(|i| corner[i] - built.position[i]);
        let length = ray.iter().map(|v| v * v).sum::<f32>().sqrt();
        let engine = |d: f32| (k * (full - (ray[2] / length * d + view.position[2]))).exp().min(1.0);
        let own = patchy_fog_constants(&view, &globals, &weighted, &state);
        let mut written = own.clone();
        built_eye_constants(&mut written, &built, &view);
        for d in [2.0_f32, 8.0, 16.0] {
            let (want, got, control) = (engine(d), shader_fade(&written, d), shader_fade(&own, d));
            println!("d {d}: engine {want:e}, written {got:e}, this eye's own {control:e}");
            assert!((got - want).abs() <= want * 1e-3 + 1e-12, "the written terms give the engine's fade ({got} vs {want})");
            // At d 2 the own terms read 0.007 against 0.018; at 16, 0.001 against 1.
            assert!((control - want).abs() > want * 0.3, "the control must disagree ({control} vs {want})");
        }
        // Unmoved, the terms are this view's own.
        let mut same = patchy_fog_constants(&built, &globals, &weighted, &state);
        let before = same.clone();
        built_eye_constants(&mut same, &built, &built);
        assert_eq!(same, before);
    }

    /// FX's level gate: spacecamp's effect scenery (guardian places none) drawn through the Halo 3
    /// frame's shared transparent sort changes the picture, and the control
    /// (the particles visible but not selected by the sort) draws exactly
    /// the frame without them in the visible set. Cameras sit a few units back from each of the
    /// first effect scenery sets, looking at it; the gate needs one that
    /// shows its particles. Prints the counts.
    #[test]
    fn spacecamp_particles_change_the_level_picture() {
        use crate::cache::cache_budget::Budget;
        use crate::cache::ResourceCaches;
        use blam_sim::camera::flying_camera::FlyingCamera;
        use crate::rasterizer::rasterizer_render_targets::SceneTargets;
        use crate::harness::device;
        use crate::harness::shot::shoot_into;
        use crate::render::render_debug_structure::DebugColour;
        use blam_sim::structures::cluster_partitions::engine_point;
        use crate::render::render_visibility::visible_level;
        use crate::main::main_game::LevelRequest;
        use crate::main::main_game::load_level;
        use crate::render::render_stages::FrameDesc;
        use crate::render::render::run_frame;
        use blam_tags::game::GameId;
        const SIZE: [u32; 2] = [640, 360];
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
        let file = tags.join("levels/dlc/spacecamp/spacecamp.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let Some(gpu) = device::gpu_for("spacecamp_particles_change_the_level_picture") else {
            return;
        };
        let request = LevelRequest { host: crate::host::test_host(),
            tags_root: tags,
            kit_root: None,
            game: GameId::Halo3,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: "levels\\dlc\\spacecamp\\spacecamp".to_owned(),
            document: None,
            selection: None,
        };
        let loaded = load_level(request).expect("spacecamp loads");
        let halo3 = loaded.scene.halo3.as_ref().expect("a Halo 3 level has its game frame");
        let effects = halo3.frame.effects.as_ref().expect("spacecamp composes its effect scenery's particles");
        println!("spacecamp effects: {:?}, {} scenery sets, {} weather", effects.counts, effects.scenery.len(), effects.weather.len());
        assert!(effects.counts.drawn > 0, "spacecamp's effect scenery draws particles");
        let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
        // The frame drawn from `camera`, the particles as `keep` says: 0 out
        // of the visible set, 1 drawn, 2 visible but not selected by the
        // shared transparent sort that draws them.
        let mut draw = |camera: FlyingCamera, keep: u8| -> Vec<u8> {
            use crate::render::views::render_player_view::SCENE_DRAWABLES;
            use crate::render::views::render_player_view::TRANSPARENTS_SELECT;
            use crate::render::views::render_player_view::TRANSPARENTS_STAGE;
            let mut walk = blam_sim::visibility::visibility_collection::CameraClusterState::default();
            let mut visible = visible_level(&loaded.level, &loaded.scene, &camera, SIZE, true, &mut walk);
            let mut frame: FrameDesc = loaded.scene.frame(DebugColour::Game);
            assert!(!frame.stages.iter().any(|stage| stage.name == "particles"), "no particle stage of their own");
            let sort = frame.stages.iter_mut().find(|stage| stage.name == TRANSPARENTS_STAGE).expect("the shared transparent sort");
            assert_eq!(sort.select.tags, TRANSPARENTS_SELECT, "the shared sort selects the particles");
            match keep {
                0 => visible.visible.instances.retain(|&(i, _)| !loaded.scene.scene.instances[i as usize].tags.intersects(DrawableTags::PARTICLES)),
                2 => sort.select.tags = SCENE_DRAWABLES,
                _ => {}
            }
            let targets = SceneTargets::for_frame(gpu, SIZE, &frame);
            let view = camera.view(SIZE);
            let mut last = Vec::new();
            for _ in 0..12 {
                let shot = shoot_into(gpu, &targets, |encoder| run_frame(gpu, &frame, &loaded.scene.scene, &visible.visible, &mut caches, &view, encoder, &targets));
                let settled = shot.stats.draws_waiting == 0 && caches.pipelines.pending() == 0;
                if keep == 1 && !shot.stats.errors.is_empty() {
                    println!("  errors {:?}", shot.stats.errors);
                }
                last = shot.ldr;
                if settled {
                    break;
                }
                caches.pipelines.wait_idle();
            }
            last
        };
        let differing = |a: &[u8], b: &[u8]| a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()).filter(|(x, y)| x != y).count();
        let mut best = 0;
        for (place, _) in effects.scenery.iter().filter(|(_, list)| !list.is_empty()).take(6) {
            let camera = FlyingCamera { position: engine_point([place[0] - 6.0, place[1], place[2] + 1.5]), yaw: 0.0, pitch: -0.2, fov_y: 1.2, speed: 1.0 };
            let with = draw(camera, 1);
            let without = draw(camera, 0);
            let empty = draw(camera, 2);
            let changed = differing(&with, &without);
            let control = differing(&empty, &without);
            println!("  at {place:?}: particles change {changed} px; the empty control {control} px");
            assert!(control <= 4, "the sort without the particles must draw nothing of them ({control} px differ)");
            best = best.max(changed);
        }
        assert!(best >= 200, "no camera saw the particles change the picture (best {best} px)");
    }

    // -----------------------------------------------------------------
    // W4's level gates: each layer's pixels, the lighting rig, flocks and
    // colour grading on kit levels, each with a control that must disagree.

    mod w4 {
        use crate::render::views::render_player_view::tests_halo3_compose::*;
        use blam_tags::math::real_math::Aabb;
        use crate::cache::cache_budget::Budget;
        use crate::cache::ResourceCaches;
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::render::render_view::View;
        use blam_sim::ai::ai_flocks::flock_instances_read;
        use blam_sim::render::camera_fx_settings::{CameraFxValues, camera_fx_values};
        use blam_sim::render::color_grading::ColorGrading;
        use crate::render::views::render_player_view::LayerCounts;
        use crate::render::render_instance::DrawableTags;
        use std::sync::Arc;
        use crate::render::views::render_player_view::halo3_frame;
        use crate::rasterizer::rasterizer::Gpu;
        use crate::rasterizer::rasterizer_render_targets::SceneTargets;
        use crate::harness::device;
        use crate::harness::shot::shoot_into;
        use crate::render::render_debug_structure::DebugColour;
        use blam_sim::structures::cluster_partitions::engine_point;
        use crate::render::render_visibility::visible_level;
        use crate::main::main_game::LevelRequest;
        use crate::main::main_game::LoadedLevel;
        use crate::main::main_game::load_level;
        use crate::render::render_instance::PickId;
        use crate::render::render_stages::FrameDesc;
        use crate::render::render::run_frame;
        use blam_tags::game::GameId;

        const SIZE: [u32; 2] = [480, 270];

        /// The Halo 3 kit level `scenario` and a GPU, or `None` (printed) when either is missing.
        fn kit_level(scenario: &str, test: &str) -> Option<(Arc<LoadedLevel>, &'static Gpu)> {
            let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
            let file = tags.join(format!("{}.scenario", scenario.replace('\\', "/")));
            if !file.exists() {
                blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
                return None;
            }
            let gpu = device::gpu_for(test)?;
            let request = LevelRequest { host: crate::host::test_host(),
                tags_root: tags,
                kit_root: None,
                game: GameId::Halo3,
                definitions_root: blam_tags::test_kits::definitions_root(),
                scenario: scenario.to_owned(),
                document: None,
                selection: None,
            };
            Some((load_level(request).unwrap_or_else(|e| panic!("{scenario} loads: {e}")), gpu))
        }

        /// The level's frame from `camera` (after the view update), drawn with
        /// the visible instances `keep` keeps; `frame_of` builds the frame
        /// (the level's own when `None`).
        fn shoot(
            loaded: &LoadedLevel,
            gpu: &'static Gpu,
            caches: &mut ResourceCaches,
            camera: FlyingCamera,
            frame_of: Option<&dyn Fn(&View) -> FrameDesc>,
            keep: &dyn Fn(u32) -> bool,
        ) -> Vec<u8> {
            shoot_counted(loaded, gpu, caches, camera, frame_of, keep).0
        }

        /// [`shoot`], with the last frame's stats.
        fn shoot_counted(
            loaded: &LoadedLevel,
            gpu: &'static Gpu,
            caches: &mut ResourceCaches,
            camera: FlyingCamera,
            frame_of: Option<&dyn Fn(&View) -> FrameDesc>,
            keep: &dyn Fn(u32) -> bool,
        ) -> (Vec<u8>, crate::render::render::FrameStats) {
            let mut walk = blam_sim::visibility::visibility_collection::CameraClusterState::default();
            let visible = visible_level(&loaded.level, &loaded.scene, &camera, SIZE, true, &mut walk);
            let view = camera.view(SIZE);
            let frame = match frame_of {
                Some(make) => make(&view),
                None => loaded.scene.frame(DebugColour::Game),
            };
            let mut set = visible.visible;
            set.instances.retain(|(i, _)| keep(*i));
            let targets = SceneTargets::for_frame(gpu, SIZE, &frame);
            let mut last = (Vec::new(), Default::default());
            for _ in 0..12 {
                let shot = shoot_into(gpu, &targets, |encoder| run_frame(gpu, &frame, &loaded.scene.scene, &set, caches, &view, encoder, &targets));
                if !shot.stats.errors.is_empty() {
                    println!("  errors {:?}", shot.stats.errors);
                }
                let settled = shot.stats.draws_waiting == 0 && caches.pipelines.pending() == 0;
                last = (shot.ldr, shot.stats);
                if settled {
                    break;
                }
                caches.pipelines.wait_idle();
            }
            last
        }

        fn differing(a: &[u8], b: &[u8]) -> usize {
            a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()).filter(|(x, y)| x != y).count()
        }

        /// Pixels differing by more than `tolerance` in some channel.
        fn differing_by(a: &[u8], b: &[u8], tolerance: u8) -> usize {
            a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()).filter(|(x, y)| (0..3).any(|k| x[k].abs_diff(y[k]) > tolerance)).count()
        }

        /// A camera `back` units behind `at` (along −x), `up` above, looking at it.
        fn camera_at(at: [f32; 3], back: f32, up: f32) -> FlyingCamera {
            let pitch = -(up / back).atan();
            FlyingCamera { position: engine_point([at[0] - back, at[1], at[2] + up]), yaw: 0.0, pitch, fov_y: 1.2, speed: 1.0 }
        }

        /// Up to `n` scene instances tagged `tags`, and where each stands:
        /// its mesh's bounds placed by its transform, centred. Decals,
        /// decorators and patchy fog keep world-space vertices under the
        /// identity transform, so the transform alone puts every one at the
        /// origin.
        fn tagged(loaded: &LoadedLevel, tags: DrawableTags, n: usize) -> Vec<(u32, [f32; 3])> {
            let scene = &loaded.scene.scene;
            scene
                .instances
                .iter()
                .enumerate()
                .filter(|(_, i)| i.tags.intersects(tags))
                .map(|(k, i)| (k as u32, scene.meshes[i.mesh.0 as usize].desc.bounds.transformed(&i.transform).center()))
                .step_by(7)
                .take(n)
                .collect()
        }

        /// A camera `back` units off `at` along `side` (a unit vector in the
        /// ground plane), `up` above, aimed at it.
        fn camera_toward(at: [f32; 3], side: [f32; 2], back: f32, up: f32) -> FlyingCamera {
            let yaw = (-side[1]).atan2(-side[0]);
            let pitch = -(up / back).atan();
            FlyingCamera { position: engine_point([at[0] + side[0] * back, at[1] + side[1] * back, at[2] + up]), yaw, pitch, fov_y: 1.2, speed: 1.0 }
        }

        /// No cameras beyond the layer's own.
        fn no_cameras(_: &LoadedLevel) -> Vec<FlyingCamera> {
            Vec::new()
        }

        /// Cameras square on to the largest decals: 2.5 units out along the
        /// decal's normal (its first vertex's, `decal_layout`'s `NORMAL0` at
        /// byte 20), looking back at its centre, the pitch kept off the
        /// vertical. The layer's own cameras stand 4 units off on four
        /// sides and 2.5 up, which leaves a wall decal behind its wall from
        /// three of them and a floor decal at a grazing 32°; guardian's
        /// stains are 0.4 to 1.2 units across. Prints each decal's size and
        /// pass.
        fn decal_cameras(loaded: &LoadedLevel) -> Vec<FlyingCamera> {
            let scene = &loaded.scene.scene;
            let tags = DrawableTags::DECAL.union(DrawableTags::DECAL_LIT);
            let mut decals: Vec<(f32, u32)> = scene
                .instances
                .iter()
                .enumerate()
                .filter(|(_, i)| i.tags.intersects(tags))
                .map(|(k, i)| (scene.meshes[i.mesh.0 as usize].desc.bounds.radius(), k as u32))
                .collect();
            decals.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut cameras = Vec::new();
            for &(radius, index) in decals.iter().take(6) {
                let instance = &scene.instances[index as usize];
                let desc = &scene.meshes[instance.mesh.0 as usize].desc;
                let float = |at: usize| desc.vertices.get(at..at + 4).map_or(0.0, |b| f32::from_le_bytes(b.try_into().expect("four bytes")));
                let normal = [float(20), float(24), float(28)];
                let length = normal.iter().map(|v| v * v).sum::<f32>().sqrt();
                if length < 1e-3 {
                    continue;
                }
                let toward = normal.map(|v| -v / length);
                let pitch = toward[2].clamp(-1.0, 1.0).asin().clamp(-1.4, 1.4);
                let yaw = if toward[0].abs() + toward[1].abs() > 1e-3 { toward[1].atan2(toward[0]) } else { 0.0 };
                let look = [yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin()];
                let centre = desc.bounds.transformed(&instance.transform).center();
                let position: [f32; 3] = std::array::from_fn(|k| centre[k] - look[k] * 2.5);
                println!("  decal {index}: radius {radius}, tags {:?}, at {centre:?}, normal {normal:?}", instance.tags);
                cameras.push(FlyingCamera { position: engine_point(position), yaw, pitch, fov_y: 1.2, speed: 1.0 });
            }
            cameras
        }

        /// Cameras inside the clusters whose atmosphere setting draws patchy
        /// fog (`Patchy Fog` set, sheet density above 0.001: the callback's
        /// test, `render_patchy_fog.cpp:221-224`). Patchy fog draws for the
        /// camera's cluster's setting alone (`setting_weights`), so a camera
        /// outside them sees none. Each camera takes the starting camera's
        /// turn (the quad's: its view ray is the built camera's,
        /// [`built_eye_constants`]), and stands over the middle of the
        /// cluster's placed instances, as low as the cluster allows toward
        /// the setting's full-intensity height (`sea level` + `full intensity
        /// height`: the height fade halves every `half − full` above it, so
        /// a camera far above sees nothing), then at the middle. The lowest
        /// over the fog come first, at most 10.
        fn patchy_fog_cameras(loaded: &LoadedLevel) -> Vec<FlyingCamera> {
            let Some(halo3) = loaded.scene.halo3.as_ref() else { return Vec::new() };
            let Some(settings) = halo3.frame.patchy_fog.as_ref().and_then(|fog| fog.lock().ok().map(|fog| fog.settings.clone())) else { return Vec::new() };
            // The pass reads the scene depth and the fog bitmap: a missing
            // one binds white, and a white depth (the near plane) leaves
            // every sheet behind the scene (`explicit_sampler_name`).
            if let Some(fog) = halo3.frame.patchy_fog.as_ref().and_then(|fog| fog.lock().ok()) {
                let textures = &fog.fog.material.textures;
                let keys: Vec<String> = textures.iter().map(|t| format!("{}#{}", t.key.tag, t.key.image)).collect();
                println!("  patchy fog binds {keys:?}");
                let depth = crate::render::render_stages::TargetRef::Depth;
                assert!(textures.iter().any(|t| t.frame_target() == Some(depth)), "patchy fog does not bind the scene depth: {keys:?}");
                assert!(!textures.iter().any(|t| t.key.tag.starts_with("<frame:")), "patchy fog binds a missing texture: {keys:?}");
            }
            let fogged =|setting: u16| settings.get(usize::from(setting)).filter(|s| s.enabled && s.patchy && s.sheet_density > 0.001);
            let start = crate::render::render_structure::starting_camera(&loaded.scene.scene);
            let scene = &loaded.scene.scene;
            let mut cameras: Vec<(f32, FlyingCamera)> = Vec::new();
            for (bsp, selections) in &halo3.state.clusters {
                for (cluster, setting) in selections.atmosphere.iter().enumerate() {
                    let Some(fog) = setting.and_then(fogged) else { continue };
                    let Some(listed) = loaded.scene.bucket_instances.get(&(*bsp, cluster as u16)) else { continue };
                    let bounds = listed.iter().filter_map(|&i| scene.instances.get(i as usize)).fold(Aabb::EMPTY, |all, i| {
                        all.union(scene.meshes[i.mesh.0 as usize].desc.bounds.transformed(&i.transform))
                    });
                    if bounds.is_empty() {
                        continue;
                    }
                    let top = fog.sea_level + fog.full_intensity_height;
                    let centre = bounds.center();
                    let low = (top + 1.5).clamp(bounds.min[2] + 1.0, centre[2].max(bounds.min[2] + 1.0));
                    println!(
                        "  patchy fog cluster {bsp}:{cluster} (setting {setting:?}, density {}, full intensity at z {top}) about {centre:?}, z {}..{}",
                        fog.sheet_density, bounds.min[2], bounds.max[2]
                    );
                    for z in [low, centre[2]] {
                        let camera = FlyingCamera { position: engine_point([centre[0], centre[1], z]), ..start };
                        if !cameras.iter().any(|(_, c)| *c == camera) {
                            cameras.push(((z - top).max(0.0), camera));
                        }
                    }
                }
            }
            cameras.sort_by(|a, b| a.0.total_cmp(&b.0));
            cameras.into_iter().take(10).map(|(_, camera)| camera).collect()
        }

        /// One layer's pixel control: from cameras at some of its instances
        /// (from four sides each), and those `extra` gives, the frame with the
        /// layer's instances drawn changes at least `bar` pixels against the
        /// frame without them; the control, the same frame drawn twice,
        /// changes at most 4. Prints what it saw.
        fn layer_changes_the_picture(levels: &[&str], tags: DrawableTags, what: &str, bar: usize, test: &str, extra: &dyn Fn(&LoadedLevel) -> Vec<FlyingCamera>) {
            let mut seen = None::<usize>;
            for scenario in levels {
                let Some((loaded, gpu)) = kit_level(scenario, test) else { return };
                let counts = LayerCounts::of(&loaded.scene.scene, None);
                println!("{scenario}: {counts:?}");
                let layer: Vec<u32> = (0..loaded.scene.scene.instances.len() as u32).filter(|&i| loaded.scene.scene.instances[i as usize].tags.intersects(tags)).collect();
                if layer.is_empty() {
                    continue;
                }
                let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
                // The transform's place first (what water's gate was seen from),
                // then each instance's bounds from four sides, the starting
                // camera and the layer's own.
                let placed: Vec<(u32, [f32; 3])> = tagged(&loaded, tags, 4);
                let mut cameras: Vec<FlyingCamera> = Vec::new();
                for (i, _) in &placed {
                    let t = loaded.scene.scene.instances[*i as usize].transform;
                    let camera = camera_at([t[9], t[10], t[11]], 6.0, 1.5);
                    if !cameras.contains(&camera) {
                        cameras.push(camera);
                    }
                }
                for (_, at) in &placed {
                    for side in [[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]] {
                        cameras.push(camera_toward(*at, side, 4.0, 2.5));
                    }
                }
                cameras.push(crate::render::render_structure::starting_camera(&loaded.scene.scene));
                cameras.extend(extra(loaded.as_ref()));
                let mut best = 0;
                for camera in cameras {
                    let (with, drawn) = shoot_counted(&loaded, gpu, &mut caches, camera, None, &|_| true);
                    let again = shoot(&loaded, gpu, &mut caches, camera, None, &|_| true);
                    let (without, left) = shoot_counted(&loaded, gpu, &mut caches, camera, None, &|i| !layer.contains(&i));
                    let (changed, control) = (differing(&with, &without), differing(&with, &again));
                    let cluster = loaded.scene.halo3.as_ref().and_then(|h| h.state.view().cluster);
                    // Whether the layer drew at all: its draws and instances
                    // are the difference the two frames record.
                    println!(
                        "  {what} at {:?} (cluster {cluster:?}): {changed} px; the redrawn control {control} px; the layer's draws {}, instances {}, triangles {} (without pass {}, layout mismatches {}, missing textures {}, failed pipelines {})",
                        camera.position,
                        i64::from(drawn.draws) - i64::from(left.draws),
                        drawn.instances as i64 - left.instances as i64,
                        drawn.triangles as i64 - left.triangles as i64,
                        drawn.parts_without_pass,
                        drawn.layout_mismatches,
                        drawn.missing_textures,
                        drawn.pipelines_failed,
                    );
                    assert!(control <= 4, "the same frame twice must agree ({control} px)");
                    best = best.max(changed);
                    if best >= bar {
                        break;
                    }
                }
                seen = Some(seen.unwrap_or(0).max(best));
                if best >= bar {
                    break;
                }
            }
            let Some(best) = seen else { panic!("no level of {levels:?} draws any {what}") };
            assert!(best >= bar, "{what}: no camera saw them change the picture (best {best} px, bar {bar})");
        }

        #[test]
        fn halo3_decals_change_the_level_picture() {
            let tags = DrawableTags::DECAL.union(DrawableTags::DECAL_LIT);
            layer_changes_the_picture(&["levels\\multi\\guardian\\guardian", "levels\\multi\\riverworld\\riverworld"], tags, "decals", 30, "halo3_decals_change_the_level_picture", &decal_cameras);
        }

        /// What lets the post-albedo decals show: the structure's opaque lit
        /// passes read the albedo stage's target back (`albedo_texture.Load`,
        /// `get_albedo_and_normal`), as the game's do. Counts the structure
        /// materials whose static lighting binds the albedo target; the
        /// control, their albedo entry, must bind it nowhere (it writes it).
        #[test]
        fn halo3_structure_lit_passes_read_the_albedo_target() {
            use crate::render::views::render_player_view::ALBEDO;
            use crate::render::views::render_player_view::ALBEDO_TARGET;
            use crate::render_methods::render_method_submit::MaterialId;
            let Some((loaded, _gpu)) = kit_level("levels\\multi\\guardian\\guardian", "halo3_structure_lit_passes_read_the_albedo_target") else { return };
            let scene = &loaded.scene.scene;
            let mut materials: Vec<MaterialId> = scene
                .instances
                .iter()
                .filter(|i| i.tags.intersects(DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE)))
                .flat_map(|i| scene.meshes[i.mesh.0 as usize].desc.parts.iter().map(|p| p.material))
                .collect();
            materials.sort_by_key(|m| m.0);
            materials.dedup();
            let reads = |entry: EntryName| {
                materials
                    .iter()
                    .filter(|m| scene.materials[m.0 as usize].passes.textures(entry).iter().any(|t| t.frame_target() == Some(ALBEDO_TARGET)))
                    .count()
            };
            let (lit, albedo) = (reads(STATIC_LIGHTING), reads(ALBEDO));
            println!("guardian: {} structure materials; static lighting reads the albedo target in {lit}, the albedo entry in {albedo}", materials.len());
            assert!(lit > 0, "no structure lit pass reads the albedo target");
            assert_eq!(albedo, 0, "the albedo entry writes the target it would read");
        }

        #[test]
        fn halo3_decorators_change_the_level_picture() {
            layer_changes_the_picture(
                &["levels\\multi\\guardian\\guardian", "levels\\multi\\riverworld\\riverworld"],
                DrawableTags::DECORATOR,
                "decorators",
                100,
                "halo3_decorators_change_the_level_picture",
                &no_cameras,
            );
        }

        #[test]
        fn halo3_water_changes_the_level_picture() {
            layer_changes_the_picture(&["levels\\multi\\riverworld\\riverworld", "levels\\multi\\zanzibar\\zanzibar"], DrawableTags::WATER, "water", 200, "halo3_water_changes_the_level_picture", &no_cameras);
        }

        #[test]
        fn halo3_patchy_fog_changes_the_level_picture() {
            layer_changes_the_picture(
                &[
                    "levels\\multi\\guardian\\guardian",
                    // Narrows: one setting, density 100, full intensity
                    // below z 55 (sea -10 + 65), so the whole level is in it.
                    "levels\\multi\\chill\\chill",
                    "levels\\multi\\snowbound\\snowbound",
                    "levels\\multi\\isolation\\isolation",
                    "levels\\multi\\construct\\construct",
                    "levels\\multi\\deadlock\\deadlock",
                    "levels\\solo\\010_jungle\\010_jungle",
                ],
                DrawableTags::PATCHY_FOG,
                "patchy fog",
                200,
                "halo3_patchy_fog_changes_the_level_picture",
                &patchy_fog_cameras,
            );
        }

        /// The level's frame built by hand: its per-view stages but the last
        /// `drop_last` closures (the rig is pushed last), with `post`.
        fn frame_with(loaded: &LoadedLevel, view: &View, post: &crate::render::screen_postprocess::PostChain, drop_last: usize) -> FrameDesc {
            let halo3 = loaded.scene.halo3.as_ref().expect("a Halo 3 frame");
            let mut stages = halo3.stages.clone();
            let keep = halo3.frame.per_view.len().saturating_sub(drop_last);
            for made in &halo3.frame.per_view[..keep] {
                stages.extend(made(view));
            }
            let mut frame = halo3_frame(post, &stages, &halo3.shaders);
            if halo3.odst.is_none() {
                use crate::rasterizer::rasterizer_stipple_halo3::{clear_under_shadow_volumes, insert_pattern};
                insert_pattern(&mut frame);
                clear_under_shadow_volumes(&mut frame);
            }
            if let Some((base, targets)) = &halo3.frame.targets
                && frame.targets.len() == *base as usize
            {
                frame.targets.extend(targets.iter().cloned());
            }
            frame
        }

        /// The lighting rig (object shadows, expensive lights, flares) on
        /// guardian changes the picture: the frame with the rig's per-view
        /// stages and layer against the frame without them; the control, the
        /// hand-built frame with the rig kept, draws exactly the level's own.
        #[test]
        fn halo3_lighting_rig_changes_the_level_picture() {
            let Some((loaded, gpu)) = kit_level("levels\\multi\\guardian\\guardian", "halo3_lighting_rig_changes_the_level_picture") else { return };
            let halo3 = loaded.scene.halo3.as_ref().expect("a Halo 3 frame");
            let rig = halo3.rig.as_ref().expect("guardian composes its rig");
            println!("guardian rig: {} objects, rig layer from instance {}", rig.objects.objects.len(), rig.base);
            let base = rig.base;
            let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
            let casters: Vec<[f32; 3]> = rig.objects.objects.iter().filter(|o| o.casts_shadow).map(|o| o.sphere.center).step_by(5).take(5).collect();
            let mut cameras: Vec<FlyingCamera> = casters.iter().map(|at| camera_at(*at, 5.0, 3.0)).collect();
            cameras.push(crate::render::render_structure::starting_camera(&loaded.scene.scene));
            let mut best = 0;
            for camera in cameras {
                let own = shoot(&loaded, gpu, &mut caches, camera, None, &|_| true);
                let kept = shoot(&loaded, gpu, &mut caches, camera, Some(&|v: &View| frame_with(&loaded, v, &halo3.state.view().camera_fx.post_chain(), 0)), &|_| true);
                let without = shoot(&loaded, gpu, &mut caches, camera, Some(&|v: &View| frame_with(&loaded, v, &halo3.state.view().camera_fx.post_chain(), 1)), &|i| i < base);
                let (changed, control) = (differing(&own, &without), differing(&own, &kept));
                println!("  rig at {:?}: {changed} px; the hand-built control {control} px", camera.position);
                assert!(control <= 4, "the hand-built frame must be the level's own ({control} px)");
                best = best.max(changed);
            }
            assert!(best >= 50, "the rig changed no camera's picture (best {best} px)");
        }

        /// Guardian's flocks are placed as creatures: as many boids as the
        /// engine's rules give (every placed flock's `boid count` maximum,
        /// computed here from the tag), each drawn; from a camera at a boid,
        /// the picture with them against without them changes; the control,
        /// removing no instance, changes nothing.
        #[test]
        fn guardian_flocks_are_placed_and_drawn() {
            let Some((loaded, gpu)) = kit_level("levels\\multi\\guardian\\guardian", "guardian_flocks_are_placed_and_drawn") else { return };
            let halo3 = loaded.scene.halo3.as_ref().expect("a Halo 3 frame");
            let flocks = halo3.frame.flocks.as_ref().expect("composing reads the flocks");
            let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
            let provider = blam_sim::tag_files::BackendTags::kit_folder(GameId::Halo3, &tags, blam_tags::test_kits::definitions_root());
            let tag = provider.read_tag("scenario", &loaded.level.scenario.path).expect("the scenario reads");
            let instances = flock_instances_read(&tag.root());
            let expected: usize = instances
                .iter()
                .filter(|f| f.has_definition && f.creature.is_some() && !f.not_initially_created && !f.sources.is_empty() && f.bsp.is_some_and(|b| loaded.level.active.contains(b)))
                .map(|f| usize::try_from(f.boid_count.1).unwrap_or(0))
                .sum();
            println!("guardian flocks: {} read, placement {flocks:?}, expected {expected} boids", instances.len());
            assert!(expected > 0, "guardian places flocks");
            assert_eq!(flocks.objects as usize, expected);
            assert_eq!(flocks.drawn, flocks.objects, "every boid creature has a model");
            let rig = halo3.rig.as_ref().expect("rig");
            let boids: Vec<PickId> = (flocks.first_object..flocks.first_object + flocks.objects).map(PickId::object).collect();
            let drawn: Vec<u32> = (0..loaded.scene.scene.instances.len() as u32).filter(|&i| boids.contains(&loaded.scene.scene.instances[i as usize].pick)).collect();
            assert!(!drawn.is_empty(), "the boids' meshes are in the scene");
            let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
            let mut best = 0;
            for object in rig.objects.objects[flocks.first_object as usize..].iter().step_by(4).take(5) {
                let camera = camera_at(object.sphere.center, 2.5, 0.5);
                let with = shoot(&loaded, gpu, &mut caches, camera, None, &|_| true);
                let without = shoot(&loaded, gpu, &mut caches, camera, None, &|i| !drawn.contains(&i));
                let control = shoot(&loaded, gpu, &mut caches, camera, None, &|_| true);
                let (changed, same) = (differing(&with, &without), differing(&with, &control));
                println!("  boid at {:?}: {changed} px; control {same} px", object.sphere.center);
                assert!(same <= 4);
                best = best.max(changed);
            }
            assert!(best >= 20, "no camera saw a boid (best {best} px)");
        }

        /// Colour grading on s3d_reactor (the kit's grading tags are MCC's
        /// s3d levels): the level's grading layer through the composite
        /// changes the picture against the identity LUT; the control, grading
        /// enabled with no block, differs by at most a byte or two per channel.
        #[test]
        fn s3d_reactor_color_grading_changes_the_picture() {
            let Some((loaded, gpu)) = kit_level("levels\\multi\\s3d_reactor\\s3d_reactor", "s3d_reactor_color_grading_changes_the_picture") else { return };
            let halo3 = loaded.scene.halo3.as_ref().expect("a Halo 3 frame");
            let state = &halo3.state;
            let layers: Vec<_> = state.camera_fx.scenario.iter().chain(state.camera_fx.palette.iter().filter_map(|(_, l)| l.as_ref())).collect();
            let graded = layers.iter().find(|l| l.grading.value.enabled).copied().copied().expect("s3d_reactor names a grading tag");
            println!("s3d_reactor grading: {:?}", graded.grading.value);
            let values = camera_fx_values(Some(&graded), state.camera_fx.scenario.as_ref(), state.camera_fx.default.as_ref(), None);
            assert!(values.grading.enabled);
            let identity = CameraFxValues { grading: ColorGrading::OFF, ..values };
            let plain = CameraFxValues { grading: ColorGrading { enabled: true, ..ColorGrading::OFF }, ..values };
            let camera = crate::render::render_structure::starting_camera(&loaded.scene.scene);
            let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
            let level: &LoadedLevel = &loaded;
            let mut draw = |v: CameraFxValues| shoot(level, gpu, &mut caches, camera, Some(&move |view: &View| frame_with(level, view, &v.post_chain(), 0)), &|_| true);
            let (with, without, control) = (draw(values), draw(identity), draw(plain));
            let changed = differing_by(&with, &without, 2);
            let same = differing_by(&control, &without, 2);
            println!("  grading changes {changed} px; the no-block control {same} px");
            assert!(same <= (SIZE[0] * SIZE[1] / 100) as usize, "an enabled grading with no block is about the identity ({same} px)");
            assert!(changed >= 1000, "grading changed {changed} px");
        }

        /// F8-SKY's gate: riverworld from its first player spawn (where the
        /// frame's clear showed through) draws its sky object. The frame
        /// with the sky object's instances differs from the frame without
        /// them on many pixels; the control, the same frame twice, agrees.
        /// The view's visible set holds only its `skies[0]`'s instances.
        #[test]
        fn riverworld_sky_draws_from_the_spawn() {
            let Some((loaded, gpu)) = kit_level("levels\\multi\\riverworld\\riverworld", "riverworld_sky_draws_from_the_spawn") else { return };
            let halo3 = loaded.scene.halo3.as_ref().expect("a Halo 3 level");
            let skies = halo3.frame.skies.clone();
            let camera = loaded.start_camera();
            let mut walk = blam_sim::visibility::visibility_collection::CameraClusterState::default();
            let visible = visible_level(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut walk);
            let sky = halo3.state.view().sky;
            let in_sky = |i: u32| skies.iter().any(|(_, r)| r.contains(&i));
            let of_visible_sky = |i: u32| skies.iter().any(|(s, r)| Some(*s) == sky && r.contains(&i));
            let seen: Vec<u32> = visible.visible.instances.iter().map(|(i, _)| *i).filter(|&i| in_sky(i)).collect();
            println!(
                "riverworld: sky objects {skies:?}, the view's sky {sky:?}, {} sky instances visible, camera {:?}",
                seen.len(),
                camera.position
            );
            assert!(!skies.is_empty(), "riverworld's sky is made an object");
            assert!(sky.is_some(), "the spawn's clusters see a sky");
            assert!(!seen.is_empty(), "the view draws its sky");
            assert!(seen.iter().all(|&i| of_visible_sky(i)), "only the view's skies[0] draws");
            let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
            let with = shoot(&loaded, gpu, &mut caches, camera, None, &|_| true);
            let again = shoot(&loaded, gpu, &mut caches, camera, None, &|_| true);
            let without = shoot(&loaded, gpu, &mut caches, camera, None, &|i| !in_sky(i));
            let (changed, control) = (differing(&with, &without), differing(&with, &again));
            println!("riverworld: the sky changes {changed} px of {}; the same frame twice {control} px", SIZE[0] * SIZE[1]);
            assert!(control <= 4, "the same frame twice must agree ({control} px)");
            assert!(changed * 20 >= (SIZE[0] * SIZE[1]) as usize, "the sky must cover the open sky above the spawn ({changed} px)");
        }

        /// F10-SKYATM's gate: riverworld's sky, drawn alone from the spawn
        /// looking up (the lead's level shot camera), is the game's blue day
        /// sky: its dome fogs with its custom setting (`haze_skydome`), whose
        /// inscatter at sky distance outshines the dome's dark constant
        /// colour and its stars. Over the pixels the sky covers, the mean
        /// blue clears the floor and leads red; the control, the same frame
        /// with every render method unfogged (`set_fog_disabled`), is the
        /// dark navy night sky below the floor.
        #[test]
        fn riverworld_sky_fogs_blue_with_its_custom_setting() {
            const BLUE_FLOOR: f32 = 110.0;
            let Some((loaded, gpu)) = kit_level("levels\\multi\\riverworld\\riverworld", "riverworld_sky_fogs_blue_with_its_custom_setting") else { return };
            let halo3 = loaded.scene.halo3.as_ref().expect("a Halo 3 level");
            let skies = halo3.frame.skies.clone();
            let in_sky = |i: u32| skies.iter().any(|(_, r)| r.contains(&i));
            let mut camera = loaded.start_camera();
            (camera.position.x, camera.position.y, camera.position.z) = (78.09, -56.76, 2.8);
            (camera.yaw, camera.pitch) = (-1.32, 0.45);
            let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
            let empty = shoot(&loaded, gpu, &mut caches, camera, None, &|_| false);
            let fogged = shoot(&loaded, gpu, &mut caches, camera, None, &in_sky);
            halo3.state.set_fog_disabled(true);
            let unfogged = shoot(&loaded, gpu, &mut caches, camera, None, &in_sky);
            halo3.state.set_fog_disabled(false);
            let covered: Vec<usize> = fogged
                .as_chunks::<4>()
                .0
                .iter()
                .zip(empty.as_chunks::<4>().0)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .map(|(i, _)| i)
                .collect();
            let mean = |shot: &[u8]| -> [f32; 3] {
                let pixels = shot.as_chunks::<4>().0;
                let mut sum = [0.0f32; 3];
                for &i in &covered {
                    for (s, c) in sum.iter_mut().zip(pixels[i]) {
                        *s += f32::from(c);
                    }
                }
                sum.map(|s| s / covered.len().max(1) as f32)
            };
            let (with, without) = (mean(&fogged), mean(&unfogged));
            println!(
                "riverworld sky: {} px covered of {}; mean rgb fogged {with:?}, unfogged {without:?} (floor {BLUE_FLOOR})",
                covered.len(),
                SIZE[0] * SIZE[1]
            );
            assert!(covered.len() * 4 >= (SIZE[0] * SIZE[1]) as usize, "looking up, the sky fills the picture ({} px)", covered.len());
            assert!(with[2] >= BLUE_FLOOR && with[2] > with[0], "the fogged sky is bright blue: {with:?}");
            assert!(without[2] < BLUE_FLOOR, "the control: unfogged, the dome is the dark night sky: {without:?}");
        }

        /// H3-TOWERSHADOW: riverworld's antennae mast (a crate placed at
        /// (55.22, −93.37), lightmap shadow mode `always`) casts its shadow
        /// on the ground from the user's camera: ground points along its
        /// shadow darken against the control without the rig's stages
        /// (Shadows off). `BABOON_TOWER_OUT=<dir>` writes both pictures.
        #[test]
        fn riverworld_antennae_mast_casts_its_shadow() {
            use blam_sim::render::render_lightmap_shadows::ShadowSettings;
            use crate::render::render_lightmap_shadows::halo3_shadow_casters;
            let Some((loaded, gpu)) = kit_level("levels\\multi\\riverworld\\riverworld", "riverworld_antennae_mast_casts_its_shadow") else { return };
            let halo3 = loaded.scene.halo3.as_ref().expect("a Halo 3 frame");
            let rig = halo3.rig.as_ref().expect("riverworld composes its rig");
            let camera = FlyingCamera { position: engine_point([56.72, -88.14, 8.78]), yaw: -1.5, pitch: -0.7, fov_y: 1.2, speed: 1.0 };
            let view = camera.view(SIZE);
            let objects = &rig.objects;
            const MAST: [f32; 2] = [55.22, -93.37];
            let mut mast = None;
            for (i, o) in objects.objects.iter().enumerate() {
                let c = o.sphere.center;
                if (c[0] - 55.3).hypot(c[1] + 93.8) > 4.0 {
                    continue;
                }
                let def = o.definition.and_then(|d| objects.definitions.get(d as usize));
                let light = &objects.lights[o.light as usize];
                let path = def.map(|d| format!("{:?}", d.tag)).unwrap_or_default();
                println!(
                    "object {i} {path} kind {:?} parent {:?} casts {} centre {c:?} r {} reduce {:?} mode {:?} contrast {} direction {:?} at {:?}",
                    o.kind,
                    o.parent,
                    o.casts_shadow,
                    o.sphere.radius,
                    def.map(|d| d.reduce_to_l1),
                    def.map(|d| d.lightmap_shadow_mode),
                    light.sample.contrast,
                    light.shadow_direction,
                    &o.transform[9..12]
                );
                if path.contains("antennae_mast") && o.parent.is_none() && (o.transform[9] - MAST[0]).hypot(o.transform[10] - MAST[1]) < 0.1 {
                    mast = Some(i);
                }
            }
            let mast = mast.expect("the antennae mast is placed at (55.22, -93.37)");
            let frame = halo3_shadow_casters(objects, &view, &ShadowSettings::default());
            println!("fade scale {}", frame.fade_scale);
            for c in &frame.casters {
                println!("  caster {} alpha {} side {} box {:?}", c.object, c.alpha, c.map_side, c.bounds);
            }
            let o = &objects.objects[mast];
            let direction = objects.lights[o.light as usize].shadow_direction;
            let base = [o.transform[9], o.transform[10], o.transform[11]];
            let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
            let with = shoot(&loaded, gpu, &mut caches, camera, None, &|_| true);
            let without = shoot(&loaded, gpu, &mut caches, camera, Some(&|v: &View| frame_with(&loaded, v, &halo3.state.view().camera_fx.post_chain(), 1)), &|i| i < rig.base);
            let control = shoot(&loaded, gpu, &mut caches, camera, Some(&|v: &View| frame_with(&loaded, v, &halo3.state.view().camera_fx.post_chain(), 1)), &|i| i < rig.base);
            if let Ok(dir) = std::env::var("BABOON_TOWER_OUT") {
                for (name, shot) in [("with", &with), ("without", &without)] {
                    image::save_buffer(format!("{dir}/{name}.png"), shot, SIZE[0], SIZE[1], image::ExtendedColorType::Rgba8).expect("writes");
                }
            }
            // Ground points the mast's upper half throws along its shadow
            // direction (down to its base's height), each a 3×3 mean.
            let luma = |shot: &[u8], p: [f32; 2]| -> f32 {
                let pixels = shot.as_chunks::<4>().0;
                let mut sum = 0.0;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let x = (p[0] as i32 + dx).clamp(0, SIZE[0] as i32 - 1) as usize;
                        let y = (p[1] as i32 + dy).clamp(0, SIZE[1] as i32 - 1) as usize;
                        let c = pixels[y * SIZE[0] as usize + x];
                        sum += 0.299 * f32::from(c[0]) + 0.587 * f32::from(c[1]) + 0.114 * f32::from(c[2]);
                    }
                }
                sum / 9.0
            };
            let top = o.sphere.radius * 1.6;
            let (mut samples, mut darker, mut ratio_sum) = (0, 0, 0.0);
            for k in 0..16 {
                let t = top * (0.4 + 0.6 * k as f32 / 15.0);
                let s = t / -direction[2];
                let ground = [base[0] + direction[0] * s, base[1] + direction[1] * s, base[2]];
                let Some((pixel, _)) = crate::render::render_lens_flares::project(&view, ground) else { continue };
                if !(1.0..SIZE[0] as f32 - 1.0).contains(&pixel[0]) || !(1.0..SIZE[1] as f32 - 1.0).contains(&pixel[1]) {
                    continue;
                }
                let (a, b) = (luma(&with, pixel), luma(&without, pixel));
                samples += 1;
                ratio_sum += a / b.max(1.0);
                darker += usize::from(a < b * 0.9);
                println!("  ground {ground:?} at {pixel:?}: with {a:.1}, without {b:.1}");
            }
            let changed_control = differing(&without, &control);
            println!("mast {mast}: {darker} of {samples} ground points darker by 10%+, mean ratio {:.3}; control {changed_control} px", ratio_sum / samples.max(1) as f32);
            assert!(changed_control <= 4, "the control frame is repeatable ({changed_control} px)");
            assert!(frame.casters.iter().any(|c| c.object as usize == mast), "the mast is a caster this frame");
            assert!(samples >= 8, "the shadow's ground points are on screen ({samples})");
            assert!(darker * 2 >= samples, "the mast's shadow darkens the ground along its direction: {darker} of {samples}");
        }

        /// F16 issue 13, the user's case: deadlock's territory stand
        /// (`objects\multi\territories\territory_static`, crates[69])
        /// (radius 1.1) on the grate floor of cluster 9 threw its X-shaped
        /// shadow through that floor onto the concrete 1.8 m below, seen from
        /// cluster 25. The game finds casters only through the clusters the
        /// camera's walk reaches that list them
        /// (`collect_objects_and_lights_from_regions`): from below the stand is
        /// not collected, from the grate floor it is. The control, the frustum
        /// rule alone (no collection), casts it from below. From above, that
        /// rule takes every caster in view, clusters the walk never reaches
        /// included, and more casters than the throttle's cap push the fade
        /// scale up (`settle_fade_scale`) until the stand fades out: there the
        /// control must show a larger fade scale than the collection's.
        #[test]
        fn deadlock_flag_stand_casts_no_shadow_into_the_room_below() {
            use blam_sim::render::render_lightmap_shadows::{ShadowFrame, ShadowSettings};
            use crate::render::render_lightmap_shadows::halo3_shadow_casters;
            let Some((loaded, _gpu)) = kit_level("levels\\multi\\deadlock\\deadlock", "deadlock_flag_stand_casts_no_shadow_into_the_room_below") else { return };
            let halo3 = loaded.scene.halo3.as_ref().expect("a Halo 3 frame");
            let objects = &halo3.rig.as_ref().expect("deadlock composes its rig").objects;
            let stand = objects
                .objects
                .iter()
                .enumerate()
                .filter(|(i, o)| o.parent.is_none() && format!("{:?}", objects.definition_of(*i).map(|d| &d.tag)).contains("territory_static"))
                .find(|(_, o)| (o.transform[9] + 12.87).hypot(o.transform[10] - 7.84) < 0.5)
                .map(|(i, o)| (i as u32, o.sphere))
                .expect("the X-shaped stand stands on the grate at (-12.87, 7.84)");
            let tag = objects.definition_of(stand.0 as usize).map(|d| format!("{:?}", d.tag)).unwrap_or_default();
            println!("stand: object {} {tag} sphere {:?}", stand.0, stand.1);
            // Per rule (the walk's collection, then the frustum alone): whether
            // the stand casts, and the settled fade scale.
            let casts_from = |camera: FlyingCamera| -> [(bool, f32); 2] {
                let mut walk = blam_sim::visibility::visibility_collection::CameraClusterState::default();
                let visible = visible_level(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut walk);
                let collected = halo3.state.shadow_collection();
                let view = camera.view(SIZE);
                println!("from {:?}: start {:?}, clusters {:?}, collected {:?}", camera.position, visible.start, visible.clusters, collected);
                let rules = [ShadowSettings { collected, ..ShadowSettings::default() }, ShadowSettings::default()];
                rules.map(|settings| {
                    let frame: ShadowFrame = halo3_shadow_casters(objects, &view, &settings);
                    let casts = frame.casters.iter().any(|c| c.object == stand.0);
                    let listed: Vec<u32> = frame.casters.iter().map(|c| c.object).collect();
                    println!("  collection {}: fade scale {}, casters {listed:?}, stand casts {casts}", settings.collected.is_some(), frame.fade_scale);
                    (casts, frame.fade_scale)
                })
            };
            let below = FlyingCamera { position: engine_point([-15.17, 7.43, 12.54]), yaw: 0.35, pitch: -0.45, fov_y: 1.2, speed: 1.0 };
            let above = FlyingCamera { position: engine_point([-15.5, 7.5, 14.9]), yaw: 0.0, pitch: -0.6, fov_y: 1.2, speed: 1.0 };
            let [walked, frustum] = casts_from(below);
            assert!(!walked.0, "from the room below the walk does not collect the stand");
            assert!(frustum.0, "the control: the frustum rule alone casts it from below");
            let [walked, frustum] = casts_from(above);
            assert!(walked.0, "from the grate floor it stands on, it casts");
            assert!(frustum.0 || frustum.1 > walked.1, "the frustum rule drops it only by a larger fade scale: {frustum:?} vs {walked:?}");
        }

        /// F16 issue 10, the user's case: isolation's ghost in the thick green
        /// fog showed hard black regions and speckles where its shadow fell.
        /// The target holds `pixel·extinction + inscatter`; `shadow_apply.hlsl`
        /// writes the box's inscatter with `darken` as alpha, so the blend
        /// leaves `pixel·darken·extinction + inscatter` and a shadow in fog
        /// keeps the fog's colour. Pixels round the ghost darkened below 40%
        /// of the shadowless frame: few with the inscatter, many in the
        /// control (the same rig, the apply's fog cleared: no inscatter).
        #[test]
        fn isolation_ghost_shadow_keeps_the_fog_colour() {
            let Some((loaded, gpu)) = kit_level("levels\\multi\\isolation\\isolation", "isolation_ghost_shadow_keeps_the_fog_colour") else { return };
            let halo3 = loaded.scene.halo3.as_ref().expect("a Halo 3 frame");
            let rig = halo3.rig.as_ref().expect("isolation composes its rig");
            let camera = FlyingCamera { position: engine_point([4.74, -7.44, -9.80]), yaw: 3.27, pitch: -0.3, fov_y: 1.2, speed: 1.0 };
            let view = camera.view(SIZE);
            let ghost = rig
                .objects
                .objects
                .iter()
                .enumerate()
                .filter(|(i, o)| o.parent.is_none() && format!("{:?}", rig.objects.definition_of(*i).map(|d| &d.tag)).contains("ghost"))
                .map(|(_, o)| o.sphere)
                .min_by(|a, b| (a.center[0] + 1.35).hypot(a.center[1] + 1.95).total_cmp(&(b.center[0] + 1.35).hypot(b.center[1] + 1.95)))
                .expect("isolation places a ghost");
            let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
            let post = halo3.state.view().camera_fx.post_chain();
            let with = shoot(&loaded, gpu, &mut caches, camera, None, &|_| true);
            let cleared = |v: &View| {
                let frame = frame_with(&loaded, v, &post, 0);
                rig.rig.set_view_fog(blam_sim::sky_atm::atmosphere::DISABLED, [1.0; 4]);
                frame
            };
            let control = shoot(&loaded, gpu, &mut caches, camera, Some(&cleared), &|_| true);
            let without = shoot(&loaded, gpu, &mut caches, camera, Some(&|v: &View| frame_with(&loaded, v, &post, 1)), &|i| i < rig.base);
            if let Ok(dir) = std::env::var("BABOON_GHOST_OUT") {
                for (name, shot) in [("with", &with), ("control", &control), ("without", &without)] {
                    image::save_buffer(format!("{dir}/{name}.png"), shot, SIZE[0], SIZE[1], image::ExtendedColorType::Rgba8).expect("writes");
                }
            }
            // The ghost's sphere on screen, doubled (its shadow lies round it).
            let (centre, _) = crate::render::render_lens_flares::project(&view, ghost.center).expect("the ghost is ahead");
            let reach = view.sphere_pixels(&ghost).max(8.0);
            let luma = |c: &[u8; 4]| 0.299 * f32::from(c[0]) + 0.587 * f32::from(c[1]) + 0.114 * f32::from(c[2]);
            let blackened = |shot: &[u8]| -> usize {
                let (a, b) = (shot.as_chunks::<4>().0, without.as_chunks::<4>().0);
                let mut n = 0;
                for y in 0..SIZE[1] as usize {
                    for x in 0..SIZE[0] as usize {
                        if (x as f32 - centre[0]).hypot(y as f32 - centre[1]) <= reach {
                            let k = y * SIZE[0] as usize + x;
                            n += usize::from(luma(&a[k]) < 0.4 * luma(&b[k]) && luma(&b[k]) > 8.0);
                        }
                    }
                }
                n
            };
            let (fixed, old) = (blackened(&with), blackened(&control));
            println!("ghost at {centre:?} reach {reach}: blackened pixels with inscatter {fixed}, control {old}");
            assert!(old >= 50, "the control reproduces the black shadow in the fog ({old} px)");
            assert!(fixed * 5 <= old, "the inscatter keeps the fog's colour over the shadow: {fixed} vs {old} px");
        }
    }

    /// H3-SPLASH, the user's case: 010_jungle (BSP 010_bsp_030), from
    /// `-6.42, 4.74, -7.85` looking down at the waterfall's pool, the
    /// splash's particles were cut along straight lines: the pool's sheet
    /// (`waterfall_030`, alpha blended, its cluster parts each with a
    /// `part sorting position` plane) drew part by part in the shared
    /// transparent sort, and the parts sorted nearer than the splash's
    /// emitters by distance drew over them. The engine's plane split
    /// (`sort_plane_and_point`) orders a point by the side of the plane it
    /// is on. Asserted: every waterfall part drawn carries its record's
    /// plane, the splash's emitters sort as points, and fewer pool parts
    /// that the splash lies above draw after it than by distance alone
    /// (the control, the order before the split).
    #[test]
    fn jungle_waterfall_pool_sorts_under_its_splash() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use crate::render::views::render_player_view::TRANSPARENTS_STAGE;
        use crate::render::render_debug_structure::DebugColour;
        use crate::render::render::LevelMoment;
        use crate::render::render::advance_level;
        use blam_sim::structures::cluster_partitions::engine_point;
        use crate::render::render_visibility::visible_level;
        use crate::main::main_game::LevelRequest;
        use crate::main::main_game::load_level;
        use blam_tags::math::real_math::dot;
        use blam_tags::math::real_math::length;
        use blam_tags::math::real_math::plane_distance;
        use blam_tags::math::real_math::minus;
        use blam_tags::math::matrix_math::transform_point;
        use crate::render::render_stages::TargetFormats;
        use crate::render::render::plan_frame;
        use crate::render::render_sort::SortKey;
        use blam_tags::game::GameId;
        const SIZE: [u32; 2] = [1280, 720];
        const SPLASH: [f32; 3] = [-7.5, 5.9, -10.0];
        let scenario = "levels\\solo\\010_jungle\\010_jungle";
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
        let file = tags.join(format!("{}.scenario", scenario.replace('\\', "/")));
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let request = LevelRequest { host: crate::host::test_host(),
            tags_root: tags,
            kit_root: None,
            game: GameId::Halo3,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: scenario.to_owned(),
            document: None,
            selection: Some(blam_sim::scenario::scenario_zone_sets::BspSelection::SingleBsp(5)),
        };
        let loaded = load_level(request).expect("010_jungle loads");
        assert!(loaded.level.bsps.iter().any(|b| b.structure.materials.iter().any(|m| m.path.to_string().ends_with("waterfall_030"))), "BSP 5 is 010_bsp_030, with the waterfall");
        let halo3 = loaded.scene.halo3.as_ref().expect("a Halo 3 level");
        let scene = &loaded.scene.scene;
        let waterfall = |material: u32| {
            halo3.material_origin.get(material as usize).and_then(|&(bsp, local)| loaded.level.bsps.iter().find(|b| b.index == bsp)?.structure.materials.get(usize::from(local))).is_some_and(|m| m.path.to_string().ends_with("waterfall_030"))
        };
        let camera = FlyingCamera { position: engine_point([-6.42, 4.74, -7.85]), yaw: 2.3, pitch: -0.7, ..loaded.start_camera() };
        let mut walk = blam_sim::visibility::visibility_collection::CameraClusterState::default();
        let visible = visible_level(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut walk);
        advance_level(&loaded.scene, &camera, SIZE, LevelMoment::still(3.0));
        let frame = loaded.scene.frame(DebugColour::Game);
        let view = camera.view(SIZE);
        let plan = plan_frame(&frame, scene, &visible.visible, &view, &TargetFormats::scene(&frame));
        let stage = frame.stages.iter().position(|s| s.name == TRANSPARENTS_STAGE).expect("the shared transparent sort");
        // (instance, mesh part) of each record of the shared sort, in order.
        let drawn: Vec<(u32, u32, u32)> = plan.stages[stage]
            .batches
            .iter()
            .flat_map(|b| plan.record_instances[b.first as usize..(b.first + b.count) as usize].iter().map(move |&i| (i, b.mesh.0, b.part)))
            .collect();
        let part_of = |&(_, mesh, part): &(u32, u32, u32)| scene.meshes[mesh as usize].desc.parts[part as usize].clone();
        let sort_point = |entry: &(u32, u32, u32)| transform_point(&scene.instances[entry.0 as usize].transform, part_of(entry).sort.map_or([0.0; 3], |s| s.position));
        let sheet: Vec<usize> = (0..drawn.len()).filter(|&k| waterfall(part_of(&drawn[k]).material.0)).collect();
        let splash: Vec<usize> = (0..drawn.len())
            .filter(|&k| scene.instances[drawn[k].0 as usize].tags.intersects(DrawableTags::PARTICLES) && length(minus(sort_point(&drawn[k]), SPLASH)) < 2.5)
            .collect();
        println!("shared sort: {} records, {} of the waterfall, {} of the splash", drawn.len(), sheet.len(), splash.len());
        assert!(!sheet.is_empty() && !splash.is_empty(), "the pool and its splash are in the shared sort");
        for &k in &sheet {
            let plane = part_of(&drawn[k]).sort.and_then(|s| s.plane).expect("a waterfall part carries its sorting record's plane");
            assert!(plane.radius > 1e-4, "with a radius: the engine sorts it as a plane");
        }
        assert!(splash.iter().all(|&k| part_of(&drawn[k]).sort.is_some_and(|s| s.plane.is_none())), "an emitter sorts as a point");
        // Pool parts (planes facing up) with the splash's emitter above
        // them: drawn after it, the part covers the splash.
        let key = |entry: &(u32, u32, u32)| {
            let passes = &scene.materials[part_of(entry).material.0 as usize].passes;
            SortKey::new(&view, passes.sort_layer(), sort_point(entry), passes.sort_offset())
        };
        let (mut split, mut by_distance, mut pairs) = (0, 0, 0);
        for &p in &sheet {
            let plane = part_of(&drawn[p]).sort.and_then(|s| s.plane).expect("checked above").plane;
            let n = [plane[0], plane[1], plane[2]];
            if dot(n, [0.0, 0.0, 1.0]).abs() < 0.7 * length(n) {
                continue;
            }
            for &e in &splash {
                let above = |q: [f32; 3]| plane_distance(&plane, q) >= 0.0;
                if above(sort_point(&drawn[e])) != above(view.position) || key(&drawn[p]).layer != key(&drawn[e]).layer {
                    continue;
                }
                pairs += 1;
                split += usize::from(p > e);
                by_distance += usize::from(key(&drawn[p]).z_sort > key(&drawn[e]).z_sort);
            }
        }
        println!("pool part / emitter pairs {pairs}: the part draws over the emitter in {split} with the split, {by_distance} by distance");
        assert!(by_distance > 0, "the control: by distance some pool parts drew over the splash");
        assert!(split < by_distance, "the plane split draws the splash over the pool it lies above");
    }
}

// ---- from Baboon app/model_preview/next/games/halo3/object_distortion.rs

// Halo 3's (and ODST's) object distortion on the wgpu renderer (OF-H3):
// the GL preview's `begin_transparents` (`submit_distortions`) and
// `apply_distortions` (`gen3/pipeline/stages.rs`, `finish.rs`), through the
// shared distortion stages ([`crate::render::render_distortions`]).
//
// - **Accumulate.** When the frame draws its object's sprites and any of
//   its particle systems bends the scene (`look.shader.distortion`), the GL
//   clears its `RG16F` distortion target (the frame's size) and draws those
//   systems into it (`SpriteStage::Distortions`), before the camo and the
//   blended parts. Here: the effects layer's distortion materials (which
//   answer `DISTORTION_ENTRY`, so the particle stage skips them) added
//   into the shared distortion target at the frame's size
//   ([`distortion_stage`]), placed before the first blended stage.
// - **Apply.** After the last of the sprites drawn among the blended parts
//   (`FartherThan(−∞)`), with the camo's light first when the camo drew
//   with bloom (it leans as the scene does, so the bloom takes it out
//   where it now lies), then the accumulation: the colour copied, then
//   each pixel the distortions leaned reading the copy from where they
//   leaned it (`distortion.frag`: `texelFetch` of the full-size target,
//   so [`DistortionResolution::Full`]: the apply's bilinear read at a
//   pixel's centre is that texel). Both clear to the half-float rest
//   (`setup_targets_distortion`'s `0x00808000`) and subtract it, so a push
//   rounds in the target as the game's does, and both read the copy
//   bilinear and clamped (`draw_full_window_displacement`'s samplers). Until
//   F7-DIST the GL cleared to 0 and read the copy nearest and repeating.
// - **Place.** The wgpu frame draws its particle stage after the
//   transparents and the shield impact (the featured frame's module doc),
//   so the apply follows the particle stage: a shield impact under a
//   distortion is bent here and not in the GL (the GL applies before
//   `shield_impact`). Both on at once is the only case that differs.

use crate::render::render::ModelGpuFrame;
use crate::render::render_distortions::apply_shader;
use crate::render::render_distortions::distortion_stage;
use crate::rasterizer::rasterizer_render_targets::HDR_FORMAT;

/// The copy the apply reads (`scene_copy`): the accumulation's format.
const COPY_NAME: &str = "distortion scene copy";

/// Whether `frame` draws a distortion (`begin_transparents`): any of its
/// particle systems bends the scene. The frame must draw its sprites too
/// (`draws_object_sprites`, Game Shaders on), which the featured frame's
/// particles feature already says.
#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
pub fn halo3_object_distorts(frame: &ModelGpuFrame) -> bool {
    frame.preview.particles.iter().any(|system| system.look.shader.distortion.is_some())
}

/// Where in `frame`'s stages the first stage named any of `names` is.
fn first_of(frame: &FrameDesc, names: &[&str]) -> Option<usize> {
    frame.stages.iter().position(|stage| names.contains(&stage.name))
}

/// The distortion's targets, stages and apply program into `frame` (module
/// doc), the camo's light bent too where the frame has one (the featured
/// frame's "camo light", when the camo draws with bloom). The targets go
/// after the frame's own, so call it after every other target is added
/// (the bloom's included).
pub fn add_halo3_distortion(frame: &mut FrameDesc) {
    let camo_light = frame.target_named("camo light");
    let distortion = TargetRef::Frame(frame.targets.len() as u32);
    frame.targets.push(distortion_target());
    let copy = TargetRef::Frame(frame.targets.len() as u32);
    frame.targets.push(TargetDesc { name: COPY_NAME, format: HDR_FORMAT, size: None });
    // `submit_distortions`: before the camo and the blended parts.
    let accumulate = first_of(frame, &["transparents behind camo", "camo behind", "transparents"]).unwrap_or(frame.stages.len());
    frame.stages.insert(accumulate, distortion_stage(distortion));
    // `apply_distortions`: after the sprites among the blended parts.
    let after = first_of(frame, &["particles"]).or_else(|| first_of(frame, &["transparents"])).map_or(frame.stages.len(), |at| at + 1);
    let mut applies: Vec<StageDesc> = Vec::new();
    if let Some(light) = camo_light {
        let [copied, applied] = apply_stages(&DistortionTargets { color: light, copy, distortion }, DistortionResolution::Full);
        applies.push(StageDesc { name: "fx distortion camo copy", ..copied });
        applies.push(StageDesc { name: "fx distortion camo apply", ..applied });
    }
    applies.extend(apply_stages(&DistortionTargets { color: TargetRef::Hdr, copy, distortion }, DistortionResolution::Full));
    for (offset, stage) in applies.into_iter().enumerate() {
        frame.stages.insert(after + offset, stage);
    }
    let shader = apply_shader(DistortionResolution::Full);
    if !frame.shaders.iter().any(|known| known.id() == shader.id()) {
        frame.shaders.push(shader);
    }
}

#[cfg(test)]
mod tests_object_distortion {
    use super::*;
    use crate::render::render_distortions::DISTORTION_ENTRY;
    use crate::render::render_distortions::DISTORTION_FORMAT;
    use crate::render::views::object_view::features::Halo3ObjectFeatures;
    use crate::render::views::object_view::features::halo3_featured_object_frame;
    use crate::render::views::object_view::CompositeSettings;
    use crate::render::render_stages::StageKind;

    const SIZE: [u32; 2] = [800, 600];

    fn names(frame: &FrameDesc) -> Vec<&'static str> {
        frame.stages.iter().map(|stage| stage.name).filter(|name| !name.starts_with("halo3 bloom ")).collect()
    }

    /// The accumulate before the blended parts, the copy and apply after
    /// the particles, before the bloom; the targets after the frame's
    /// own, the copy in the accumulation's format, the program in the
    /// frame. Control: the frame without it has none of them.
    #[test]
    fn the_distortion_takes_the_gl_places() {
        let features = Halo3ObjectFeatures { particles: true, bloom: true, ..Halo3ObjectFeatures::default() };
        let plain = halo3_featured_object_frame(&features, &CompositeSettings::default(), [0.0; 3], SIZE);
        let mut frame = plain.clone();
        add_halo3_distortion(&mut frame);
        assert_eq!(names(&frame), ["albedo", "static lighting", "fx distortion", "transparents", "particles", "fx distortion copy", "fx distortion apply", "composite"]);
        let first_bloom = frame.stages.iter().position(|stage| stage.name.starts_with("halo3 bloom ")).unwrap();
        let apply = frame.stages.iter().position(|stage| stage.name == "fx distortion apply").unwrap();
        assert!(apply < first_bloom, "the bloom takes the bent scene");
        let at = |name: &str| frame.target_named(name).unwrap();
        assert_eq!(at("fx distortion"), TargetRef::Frame(plain.targets.len() as u32));
        assert_eq!(frame.targets[plain.targets.len()].format, DISTORTION_FORMAT);
        assert_eq!(frame.targets[plain.targets.len() + 1].format, HDR_FORMAT);
        let accumulate = &frame.stages[2];
        assert_eq!(accumulate.entry, DISTORTION_ENTRY);
        let StageKind::FullScreen(id) = frame.stages[apply].kind else { panic!("full screen") };
        assert!(frame.shaders.iter().any(|shader| shader.id() == id));
        assert_eq!(frame.stages[apply].targets.color, [TargetRef::Hdr]);
        assert!(!names(&plain).iter().any(|name| name.starts_with("fx distortion")), "the control");
    }

    /// With camo and bloom the camo's light is bent first, then the scene;
    /// the accumulate goes before the camo's stages.
    #[test]
    fn the_camo_light_is_bent_before_the_scene() {
        let features = Halo3ObjectFeatures { particles: true, bloom: true, camo: true, ..Halo3ObjectFeatures::default() };
        let mut frame = halo3_featured_object_frame(&features, &CompositeSettings::default(), [0.0; 3], SIZE);
        add_halo3_distortion(&mut frame);
        let at = |name: &str| frame.stages.iter().position(|stage| stage.name == name).unwrap();
        assert!(at("fx distortion") < at("transparents behind camo"));
        assert!(at("fx distortion camo apply") < at("fx distortion apply"));
        assert_eq!(frame.stages[at("fx distortion camo apply")].targets.color, [frame.target_named("camo light").unwrap()]);
    }
}

// ---- from Baboon app/model_preview/next/games/halo3/object_picture.rs

// What Halo 3's and ODST's object view draws over its finished picture
// besides the screen shaders and the blur: ODST's motion suck and VISR, the
// GL preview's `H3Game::draw_picture_suck` and `draw_picture_vision`
// (`h3/vision_pass.rs`, `suck.frag` and `vision.frag`, gone with GL), on
// the wgpu object view.
//
// - **The suck** (`c_view::distortion_apply`'s `displacement_motion_blur`
//   default_ps): where the screen effects pull the view (the sampled
//   settings' `suck`, ODST's `motion suck` summed toward each effect,
//   `Gen3ScreenSettings::accumulate`), each pixel smeared toward where it
//   was before the world moved by that much: up to six steps, at most
//   `rasterizer_globals`' `max blur` long, weighted away from the screen's
//   centre by its `center falloff` (`H3MotionBlur`). First over the
//   finished picture, before the screen shaders and the blur (GL's
//   `before_screen_shaders` hook). The GL drew it with `FRAMEBUFFER_SRGB`
//   on, reading an sRGB copy: it averages light, so the pass decodes each
//   texel it reads and encodes what it writes, its alpha kept (GL's
//   `color_mask(.., false)`). Only an object whose screen effects suck
//   loads the globals' blur (`h3/object.rs`), as the GL drew it.
// - **VISR** (`c_hud_camera_view`, `hud_camera_nightvision`'s default_ps;
//   ODST's `vision_mode_render`, tag_test 0x14059BF10): while the vision
//   value is above 0 (a screen effect's `vision mode`, or the View menu's
//   VISR toggle, which is the player's: fully on), the depth's Laplacian
//   over the game's depth (`GAME_NEAR`, `GAME_FAR`) outlines the object in
//   its class's colours (`H3Vision`: the on-foot ping block, the class by
//   `vision_class`), the ping sweeping out from the eye from when it came
//   on (the GL slot's `vision_on_for`: zeroed each frame it is off, as
//   `vision_mode_render` zeroes its sweep), all under the vision mode's
//   `mask bitmap` over the whole picture. Last, after the blur, over the
//   encoded picture (GL's `after_blur` with `FRAMEBUFFER_SRGB` off),
//   blended `ONE, ONE_MINUS_SRC_ALPHA` (`_alpha_blend_multiply_add`,
//   `odst::visr::visr_blend`). The mask goes into a frame target of its
//   own size, written by [`VisrMaskPass`] before the stage, and is read
//   bilinear (each texel decoded first when it is sRGB, as GL's sRGB
//   texture filters light) with the bitmap's wrap; its top level only (a
//   view smaller than the mask, which GL's trilinear read would minify,
//   reads the top level here).
//
// A snapshot's tile places both by its window of the whole picture
// (`held_bloom::hold_window`, GL's `bloom_window`): the suck's centre and
// the mask are the picture's, not the tile's.
//
// Depth is the object view's (`DepthConvention::GlFixup`, reversed, 0
// where nothing drew): positions come back through the inverse of the
// view's own matrix, so the GL's depth (1 where nothing drew) reads as its
// complement here.

use std::sync::PoisonError;

use blam_sim::bitmaps::bitmap_images::Image;
use blam_sim::bitmaps::bitmap_images::ImageTexels;
use blam_sim::render::render_view::camera_view_frame;
use blam_sim::effects::screen_effect::Gen3ScreenSettings;
use blam_sim::render::render_hud_camera_view_odst::{GAME_FAR, GAME_NEAR, H3MotionBlur, H3Vision, H3VisionConstants, inverted};
use crate::main::screenshot_bloom::hold_window;
use crate::render::vision_mode_odst::visr_blend;
use crate::render::views::render_object_view::FramePass;
use crate::render::views::render_object_view::FramePassCx;

/// The suck's stages and its copy of the picture.
pub const SUCK_COPY: &str = "picture suck copy";
pub const SUCK: &str = "picture suck";
/// VISR's stage and its mask's target.
pub const VISR: &str = "object visr";
pub const VISR_MASK: &str = "object visr mask";

/// Rows of constants each pass reads.
const SUCK_ROWS: usize = 11;
const VISR_ROWS: usize = 11;

const SUCK_WGSL: &str = r#"
@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var depth: texture_2d<f32>;
struct SuckConstants {
    rows: array<vec4<f32>, 11>,
};
@group(0) @binding(2) var<uniform> k: SuckConstants;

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

@fragment
fn fs_halo3_picture_suck(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let size_i = vec2<i32>(textureDimensions(picture));
    let size = vec2<f32>(size_i);
    let at = vec2<i32>(frag.xy);
    let here = textureLoad(picture, at, 0);
    let center = decode(here.rgb);
    let window = k.rows[10];
    let whole = frag.xy / size * window.zw + window.xy;
    let from_center = (whole - vec2<f32>(0.5)) * sqrt(k.rows[9].yz);
    let weight = clamp(clamp(dot(from_center, from_center), 0.0, 1.0) - 0.1, 0.0, 1.0);
    var light = center;
    if (weight > 0.0) {
        let raw = textureLoad(depth, at, 0).r;
        let to_world = mat4x4<f32>(k.rows[0], k.rows[1], k.rows[2], k.rows[3]);
        let to_screen = mat4x4<f32>(k.rows[4], k.rows[5], k.rows[6], k.rows[7]);
        let place = to_world * vec4<f32>(frag.xy / size * 2.0 - vec2<f32>(1.0), raw * 2.0 - 1.0, 1.0);
        let before = to_screen * vec4<f32>(place.xyz / place.w + k.rows[8].xyz, 1.0);
        let delta = frag.xy - (before.xy / before.w * 0.5 + vec2<f32>(0.5)) * size;
        // Still and with no blur allowed is 0 / 0, which would poison the steps.
        let scale = clamp(k.rows[8].w / max(length(delta), 1e-6), 0.0, 1.0);
        let step_by = delta * k.rows[9].x * scale * weight;
        var sum = center;
        for (var i = 1; i <= 6; i++) {
            let there = clamp(vec2<i32>(frag.xy + step_by * f32(i)), vec2<i32>(0), size_i - vec2<i32>(1));
            sum += decode(textureLoad(picture, there, 0).rgb);
        }
        light = sum / 7.0;
    }
    return vec4<f32>(encode(light), here.a);
}
"#;

const VISR_WGSL: &str = r#"
@group(0) @binding(0) var depth: texture_2d<f32>;
@group(0) @binding(1) var mask: texture_2d<f32>;
struct VisrConstants {
    rows: array<vec4<f32>, 11>,
};
@group(0) @binding(2) var<uniform> k: VisrConstants;

fn raw_at(at: vec2<i32>) -> f32 {
    let size = vec2<i32>(textureDimensions(depth));
    return textureLoad(depth, clamp(at, vec2<i32>(0), size - vec2<i32>(1)), 0).r;
}

fn world_at(at: vec2<i32>, raw: f32) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(depth));
    let to_world = mat4x4<f32>(k.rows[0], k.rows[1], k.rows[2], k.rows[3]);
    let place = to_world * vec4<f32>((vec2<f32>(at) + vec2<f32>(0.5)) / size * 2.0 - vec2<f32>(1.0), raw * 2.0 - 1.0, 1.0);
    return place.xyz / place.w;
}

// The game's depth, which runs far to near (`vision.frag`'s `game_depth`):
// 0 where nothing drew.
fn game_depth(at: vec2<i32>) -> f32 {
    let raw = raw_at(at);
    if (raw <= 0.0) {
        return 0.0;
    }
    let along = dot(world_at(at, raw) - k.rows[4].xyz, k.rows[5].xyz);
    let near = k.rows[4].w;
    let far = k.rows[5].w;
    return near * (far - along) / (along * (far - near));
}

fn decode(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn wrapped(i: i32, n: i32, repeat: bool) -> i32 {
    if (repeat) {
        return ((i % n) + n) % n;
    }
    return clamp(i, 0, n - 1);
}

fn mask_texel(at: vec2<i32>, size: vec2<i32>) -> f32 {
    let p = vec2<i32>(wrapped(at.x, size.x, k.rows[10].y > 0.5), wrapped(at.y, size.y, k.rows[10].z > 0.5));
    let red = textureLoad(mask, p, 0).r;
    return select(red, decode(red), k.rows[10].x > 0.5);
}

// GL's LINEAR read of the mask's top level.
fn mask_at(uv: vec2<f32>) -> f32 {
    let size = vec2<i32>(textureDimensions(mask));
    let q = uv * vec2<f32>(size) - vec2<f32>(0.5);
    let base = floor(q);
    let f = q - base;
    let i = vec2<i32>(base);
    let a = mask_texel(i, size);
    let b = mask_texel(i + vec2<i32>(1, 0), size);
    let c = mask_texel(i + vec2<i32>(0, 1), size);
    let d = mask_texel(i + vec2<i32>(1, 1), size);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

@fragment
fn fs_odst_object_visr(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<i32>(frag.xy);
    let size = vec2<f32>(textureDimensions(depth));
    let raw = raw_at(at);
    let window = k.rows[9];
    let place = frag.xy / size * window.zw + window.xy;
    var cover = mask_at(vec2<f32>(place.x, 1.0 - place.y));
    if (raw <= 0.0 || cover <= 0.0) {
        discard;
    }
    let middle = game_depth(at);
    let laplacian = vec2<f32>(
        game_depth(at + vec2<i32>(1, 0)) + game_depth(at - vec2<i32>(1, 0)) - 2.0 * middle,
        game_depth(at + vec2<i32>(0, 1)) + game_depth(at - vec2<i32>(0, 1)) - 2.0 * middle);
    var gradient = clamp(length(laplacian) / middle, 0.0, 1.0);
    if (gradient <= 1.0 / 255.0) {
        discard;
    }
    let default_color = k.rows[7];
    let ping_color = k.rows[8];
    if (laplacian.x + laplacian.y > 0.0) {
        gradient = gradient * ping_color.a;
    }
    let ping = k.rows[6].yzw;
    let distance_away = length(world_at(at, raw) - k.rows[4].xyz);
    cover = cover * exp2(-pow(distance_away * k.rows[6].x, 8.0));
    let after = ping.x - distance_away;
    let boost = pow(clamp(1.0 + ping.z * after, 0.0, 1.0), 4.0) * step(distance_away, ping.x);
    cover = cover * step(distance_away, ping.y);
    return vec4<f32>(gradient * (default_color.rgb + ping_color.rgb * boost), default_color.a) * cover;
}
"#;

/// The suck's program (its values are constants, so one program).
pub fn suck_shader() -> ShaderStage {
    ShaderStage { label: "halo3 picture suck", source: StageSource::Wgsl(Arc::from(SUCK_WGSL)), entry: "fs_halo3_picture_suck".to_owned() }
}

/// VISR's program.
pub fn visr_shader() -> ShaderStage {
    ShaderStage { label: "odst object visr", source: StageSource::Wgsl(Arc::from(VISR_WGSL)), entry: "fs_odst_object_visr".to_owned() }
}

/// `matrix`'s columns as rows of a constant block.
fn columns(matrix: &[f32; 16]) -> [[f32; 4]; 4] {
    std::array::from_fn(|column| std::array::from_fn(|row| matrix[column * 4 + row]))
}

/// The view's matrix and its inverse, flattened column major; none for a
/// singular one.
fn matrices(view: &View) -> Option<([f32; 16], [f32; 16])> {
    let matrix: [f32; 16] = *view.view_projection().as_flattened().first_chunk()?;
    Some((matrix, inverted(&matrix)?))
}

/// The suck's constants: the view's way back to the world and out again,
/// what moved the view, the globals' blur and the picture's window.
pub fn suck_constants(view: &View, blur: &H3MotionBlur, moved: [f32; 3], window: [f32; 4]) -> Option<Vec<[f32; 4]>> {
    let (matrix, to_world) = matrices(view)?;
    let mut rows = Vec::with_capacity(SUCK_ROWS);
    rows.extend(columns(&to_world));
    rows.extend(columns(&matrix));
    rows.push([moved[0], moved[1], moved[2], blur.most_pixels]);
    rows.push([blur.step, blur.center_falloff[0], blur.center_falloff[1], 0.0]);
    rows.push(window);
    Some(rows)
}

/// VISR's constants: the view's way back to the world, the eye and the
/// game's planes, the ping and colours (`H3Vision::constants`), the
/// picture's window and how to read the mask.
pub fn visr_constants(view: &View, eye: [f32; 3], forward: [f32; 3], constants: &H3VisionConstants, window: [f32; 4], mask: MaskRead) -> Option<Vec<[f32; 4]>> {
    let (_, to_world) = matrices(view)?;
    let flag = |on: bool| if on { 1.0 } else { 0.0 };
    let mut rows = Vec::with_capacity(VISR_ROWS);
    rows.extend(columns(&to_world));
    rows.push([eye[0], eye[1], eye[2], GAME_NEAR]);
    rows.push([forward[0], forward[1], forward[2], GAME_FAR]);
    rows.push([constants.falloff, constants.ping[0], constants.ping[1], constants.ping[2]]);
    rows.push(constants.color);
    rows.push(constants.ping_color);
    rows.push(window);
    rows.push([flag(mask.srgb), flag(mask.repeat[0]), flag(mask.repeat[1]), 0.0]);
    Some(rows)
}

/// How the mask's texels read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MaskRead {
    pub srgb: bool,
    pub repeat: [bool; 2],
}

/// The vision mode's mask, as its frame target takes it: RGBA8, a row
/// after another from its top.
#[derive(Clone)]
pub struct VisrMask {
    pub size: [u32; 2],
    pub rgba: Arc<[u8]>,
    pub read: MaskRead,
}

impl VisrMask {
    /// `vision`'s mask bitmap, flat and whole; none otherwise (GL drew no
    /// VISR without its mask).
    pub fn of(vision: &H3Vision) -> Option<Self> {
        let (image, texels, _) = vision.mask()?;
        let Image::Flat(flat) = &**image else { return None };
        if !image.whole() || flat.width == 0 || flat.height == 0 {
            return None;
        }
        let rgba: &Vec<u8> = &flat.rgba;
        Some(Self {
            size: [flat.width as u32, flat.height as u32],
            rgba: Arc::from(&rgba[..flat.width * flat.height * 4]),
            read: MaskRead { srgb: *texels == ImageTexels::Srgb, repeat: [flat.repeat_x, flat.repeat_y] },
        })
    }
}

/// Writes the mask into its frame target, before the VISR stage reads it.
pub struct VisrMaskPass {
    pub target: TargetRef,
    pub mask: VisrMask,
}

impl FramePass for VisrMaskPass {
    fn encode(&self, cx: &mut FramePassCx<'_>) -> Result<(), String> {
        let texture = cx.texture(self.target).ok_or("the VISR mask's target is missing")?;
        let [width, height] = self.mask.size;
        if texture.width() != width || texture.height() != height {
            return Err(format!("the VISR mask's target is {}×{}, not the mask's {width}×{height}", texture.width(), texture.height()));
        }
        cx.gpu.queue.write_texture(
            texture.as_image_copy(),
            &self.mask.rgba,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 4), rows_per_image: Some(height) },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        Ok(())
    }
}

/// What a bake decided to draw over the picture.
#[derive(Clone, Default)]
pub struct PicturePlan {
    /// The suck's constants.
    pub suck: Option<Arc<[[f32; 4]]>>,
    /// VISR's constants and mask.
    pub visr: Option<(Arc<[[f32; 4]]>, VisrMask)>,
}

/// The vision clock: when VISR was last seen on, and for how long it had
/// been (the GL slot's `vision_clock`).
#[derive(Default)]
struct Clock(Option<(f32, f32)>);

impl Clock {
    /// How long VISR has been on as of `time`, the clock kept running while
    /// time goes on and started over when it goes back.
    fn on_for(&mut self, time: f32) -> f32 {
        let on_for = match self.0 {
            Some((last, seconds)) if time >= last => seconds + (time - last),
            _ => 0.0,
        };
        self.0 = Some((time, on_for));
        on_for
    }
}

/// The object's picture effects, decided at each bake (module doc).
#[derive(Default)]
pub struct Halo3PictureEffects {
    state: Mutex<(Clock, PicturePlan)>,
}

/// The vision value a frame draws VISR at: the screen effects', or fully on
/// with the View menu's toggle.
pub fn vision_amount(frame: &ModelGpuFrame, screen: &Gen3ScreenSettings) -> f32 {
    if frame.visr { screen.vision().max(1.0) } else { screen.vision() }
}

impl Halo3PictureEffects {
    /// Decide what `frame` draws over its picture, at `size`, from the
    /// screen effects' sampled `screen`.
    pub fn bake(&self, frame: &ModelGpuFrame, screen: &Gen3ScreenSettings, size: [u32; 2]) {
        let view = View::of_orbit(&frame.camera, size);
        let window = hold_window();
        let h3 = &frame.preview.h3;
        let suck = h3.motion_blur.zip(screen.suck()).and_then(|(blur, moved)| suck_constants(&view, &blur, moved, window)).map(Arc::from);
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let amount = vision_amount(frame, screen);
        let visr = if amount > 0.0 && let Some(vision) = h3.vision.as_deref() {
            let on_for = state.0.on_for(frame.time);
            let looking = camera_view_frame(&frame.camera);
            VisrMask::of(vision).and_then(|mask| {
                let constants = vision.constants(amount, on_for);
                visr_constants(&view, looking.eye, looking.forward, &constants, window, mask.read).map(|rows| (Arc::from(rows), mask))
            })
        } else {
            // `vision_mode_render` zeroes its sweep on every frame VISR is
            // off, so the first sweep comes up from nothing again.
            state.0 = Clock::default();
            None
        };
        state.1 = PicturePlan { suck, visr };
    }

    /// What the last bake decided.
    pub fn plan(&self) -> PicturePlan {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).1.clone()
    }
}

/// `plan` into `desc` (module doc): the suck right after the composite
/// (before the screen shaders' slots and the blur), VISR last, reading its
/// mask's target ([`picture_mask_pass`] writes it).
pub fn add_picture_stages(desc: &mut FrameDesc, plan: &PicturePlan) {
    if let Some(constants) = &plan.suck {
        let copy = TargetRef::Frame(desc.targets.len() as u32);
        desc.targets.push(TargetDesc { name: SUCK_COPY, format: wgpu::TextureFormat::Rgba8Unorm, size: None });
        let shader = suck_shader();
        let at = desc.stages.iter().position(|stage| stage.name == "composite").map_or(desc.stages.len(), |at| at + 1);
        let stages = [
            StageDesc { name: SUCK_COPY, kind: StageKind::Copy { from: TargetRef::Ldr.index(), to: copy.index() }, ..StageDesc::default() },
            StageDesc {
                name: SUCK,
                kind: StageKind::FullScreenWith { fragment: shader.id(), constants: Arc::clone(constants) },
                targets: TargetSet { color: vec![TargetRef::Ldr], depth: None, inputs: vec![copy, TargetRef::Depth] },
                ..StageDesc::default()
            },
        ];
        for (offset, stage) in stages.into_iter().enumerate() {
            desc.stages.insert(at + offset, stage);
        }
        desc.shaders.push(shader);
    }
    if let Some((constants, mask)) = &plan.visr {
        let target = TargetRef::Frame(desc.targets.len() as u32);
        desc.targets.push(TargetDesc { name: VISR_MASK, format: wgpu::TextureFormat::Rgba8Unorm, size: Some(mask.size) });
        let shader = visr_shader();
        desc.stages.push(StageDesc {
            name: VISR,
            kind: StageKind::FullScreenWith { fragment: shader.id(), constants: Arc::clone(constants) },
            targets: TargetSet { color: vec![TargetRef::Ldr], depth: None, inputs: vec![TargetRef::Depth, target] },
            state_override: Some(PassState::blended(visr_blend())),
            ..StageDesc::default()
        });
        desc.shaders.push(shader);
    }
}

/// The pass that writes VISR's mask into its target, just before the VISR
/// stage of `desc` (which [`add_picture_stages`] made from `plan`).
pub fn picture_mask_pass(desc: &FrameDesc, plan: &PicturePlan) -> Option<(usize, Arc<dyn FramePass>)> {
    let (_, mask) = plan.visr.as_ref()?;
    let at = desc.stages.iter().position(|stage| stage.name == VISR)?;
    let target = desc.target_named(VISR_MASK)?;
    Some((at, Arc::new(VisrMaskPass { target, mask: mask.clone() })))
}

#[cfg(test)]
mod tests_object_picture {
    use super::*;
    use blam_sim::camera::orbiting_camera::OrbitProjection;
    use blam_sim::render::render_view::mat_vec;
    use crate::render::views::object_view::features::Halo3ObjectFeatures;
    use crate::render::views::object_view::features::halo3_featured_object_frame;
    use crate::render::views::object_view::CompositeSettings;
    use crate::render::screen_postprocess::SCREEN_BLUR;
    use crate::render::screen_postprocess::add_screen_stages;

    fn validates(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}\n{source}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("{e:?}"));
    }

    /// Both programs are valid WGSL.
    #[test]
    fn the_programs_validate() {
        validates(SUCK_WGSL);
        validates(VISR_WGSL);
    }

    fn camera() -> OrbitProjection {
        OrbitProjection { center: [1.0, -2.0, 0.5], scale: 1.7, yaw: 0.6, pitch: -0.3, clip_scale: [0.4, 0.7], clip_offset: [0.0, 0.0], depth_scale: 0.02, depth_map: [0.9, -0.1], perspective: 0.08 }
    }

    /// The shaders' way back to the world (`to_world` over the pixel's
    /// place and its stored depth, `* 2 - 1` each) undoes the object view's
    /// own projection, reversed depth and all: a point drawn at a pixel and
    /// depth comes back where it was. The control: reading the depth the
    /// GL's way round (its complement) lands elsewhere.
    #[test]
    fn the_way_back_undoes_the_object_view() {
        let size = [320, 240];
        let view = View::of_orbit(&camera(), size);
        let (_, to_world) = matrices(&view).expect("an invertible view");
        let to_world = columns(&to_world);
        let back = |pixel: [f32; 2], raw: f32| {
            let ndc = [pixel[0] / size[0] as f32 * 2.0 - 1.0, pixel[1] / size[1] as f32 * 2.0 - 1.0, raw * 2.0 - 1.0, 1.0];
            let p = mat_vec(&to_world, ndc);
            [p[0] / p[3], p[1] / p[3], p[2] / p[3]]
        };
        for point in [[1.0, -2.0, 0.5], [1.5, -1.0, 0.0], [0.2, -2.5, 1.0]] {
            let (pixel, raw) = crate::render::render_lens_flares::project(&view, point).expect("in front of the eye");
            assert!(raw > 0.0 && raw < 1.0, "{raw}");
            let again = back(pixel, raw);
            let off: f32 = (0..3).map(|k| (again[k] - point[k]).abs()).sum();
            assert!(off < 1e-3, "{point:?} came back at {again:?}");
            let wrong = back(pixel, 1.0 - raw);
            let off: f32 = (0..3).map(|k| (wrong[k] - point[k]).abs()).sum();
            assert!(off > 1e-2, "the GL's depth reads back the same: {wrong:?}");
        }
    }

    fn mask() -> VisrMask {
        VisrMask { size: [4, 2], rgba: Arc::from(vec![255u8; 32]), read: MaskRead::default() }
    }

    /// The suck goes right after the composite, ahead of the blur, reading
    /// its copy of the picture and the depth; VISR goes last, blended
    /// `ONE, ONE_MINUS_SRC_ALPHA`, reading the depth and its mask's target,
    /// which its pass writes just before it. The control: an empty plan
    /// adds nothing, and no pass.
    #[test]
    fn the_suck_follows_the_composite_and_visr_goes_last() {
        let plain = halo3_featured_object_frame(&Halo3ObjectFeatures::default(), &CompositeSettings::default(), [0.0; 3], [64, 64]);
        let mut frame = plain.clone();
        add_screen_stages(&mut frame, Some(([0.5, 0.5], 1.0)));
        let view = View::of_orbit(&camera(), [64, 64]);
        let blur = H3MotionBlur { most_pixels: 4.0, step: 0.5, center_falloff: [7.0, 7.0] };
        let suck = suck_constants(&view, &blur, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]).unwrap();
        assert_eq!(suck.len(), SUCK_ROWS);
        let constants = H3VisionConstants { falloff: 0.1, ping: [1.0, 2.0, -0.5], color: [1.0; 4], ping_color: [0.5; 4] };
        let visr = visr_constants(&view, [0.0; 3], [0.0, 1.0, 0.0], &constants, [0.0, 0.0, 1.0, 1.0], MaskRead::default()).unwrap();
        assert_eq!(visr.len(), VISR_ROWS);
        let plan = PicturePlan { suck: Some(Arc::from(suck)), visr: Some((Arc::from(visr), mask())) };
        add_picture_stages(&mut frame, &plan);
        let names: Vec<_> = frame.stages.iter().map(|stage| stage.name).collect();
        let at = |name: &str| names.iter().position(|n| *n == name).unwrap_or_else(|| panic!("no {name} in {names:?}"));
        assert_eq!(at(SUCK_COPY), at("composite") + 1);
        assert_eq!(at(SUCK), at(SUCK_COPY) + 1);
        assert!(at(SUCK) < at(SCREEN_BLUR));
        assert_eq!(at(VISR), names.len() - 1);
        let copy = frame.target_named(SUCK_COPY).unwrap();
        assert_eq!(frame.stages[at(SUCK)].targets.inputs, [copy, TargetRef::Depth]);
        let mask_target = frame.target_named(VISR_MASK).unwrap();
        assert_eq!(frame.stages[at(VISR)].targets.inputs, [TargetRef::Depth, mask_target]);
        assert_eq!(frame.targets[mask_target.index() as usize - 3].size, Some([4, 2]));
        let blend = frame.stages[at(VISR)].state_override.as_ref().unwrap().blend[0].state().unwrap();
        assert_eq!((blend.color.src_factor, blend.color.dst_factor), (wgpu::BlendFactor::One, wgpu::BlendFactor::OneMinusSrcAlpha));
        let (pass_at, _) = picture_mask_pass(&frame, &plan).expect("the mask's pass");
        assert_eq!(pass_at, at(VISR));
        for stage in [SUCK, VISR] {
            let StageKind::FullScreenWith { fragment, .. } = &frame.stages[at(stage)].kind else { panic!("{stage}: full screen with constants") };
            assert!(frame.shaders.iter().any(|shader| shader.id() == *fragment));
        }
        let mut unchanged = plain.clone();
        add_picture_stages(&mut unchanged, &PicturePlan::default());
        assert_eq!(unchanged.stages.len(), plain.stages.len());
        assert_eq!(unchanged.targets.len(), plain.targets.len());
        assert!(picture_mask_pass(&unchanged, &PicturePlan::default()).is_none());
    }

    /// The vision clock runs on while time does and starts over when it
    /// goes back (the GL slot's `vision_on_for`).
    #[test]
    fn the_vision_clock_runs_on_and_starts_over() {
        let mut clock = Clock::default();
        assert_eq!(clock.on_for(5.0), 0.0, "it comes on");
        assert_eq!(clock.on_for(5.5), 0.5);
        assert_eq!(clock.on_for(7.0), 2.0);
        assert_eq!(clock.on_for(1.0), 0.0, "time went back");
        assert_eq!(clock.on_for(1.25), 0.25);
    }

}

use blam_sim::objects::object_placement::ObjectType;
use blam_sim::tag_files::BackendTags;
use blam_sim::objects::object_placement::LevelObject;
use blam_sim::render::render_objects_static_lighting::{Halo3ObjectLight, casts_lightmap_shadow};
use blam_sim::cubemaps::cubemap::{cluster_at, nearest_cluster_cubemap, ObjectCubemap};
use blam_sim::objects::object_definitions::halo3_object_definition;
use blam_tags::math::real_math::BoundingSphere;
use blam_tags::math::matrix_math::max_axis_scale;
use blam_tags::math::matrix_math::transform_point;
use blam_sim::render::render_objects::ObjectFade;
use blam_sim::ai::ai_flocks::FlockCreature;

/// What [`append_flock_creatures`] added.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FlockPlacement {
    /// The `Halo3LevelObjects::objects` index of the first boid.
    pub first_object: u32,
    /// Boids appended (those whose creature read).
    pub objects: u32,
    /// Of them, with a model to draw.
    pub drawn: u32,
    pub warnings: Vec<String>,
}

/// Append `creatures` to `objects` as root creature objects, each with its
/// definition's default variant, initial change colours, fade, cluster and
/// cubemap, lit by one shared default sample (module doc), so
/// `halo3_place_object_meshes` places them with the level's own objects.
pub fn append_flock_creatures(
    objects: &mut Halo3LevelObjects,
    creatures: &[FlockCreature],
    level: &Level,
    cubemaps: &[Option<ClusterCubemaps>],
    p: &BackendTags,
) -> FlockPlacement {
    let mut out = FlockPlacement { first_object: objects.objects.len() as u32, ..FlockPlacement::default() };
    if creatures.is_empty() {
        return out;
    }
    // Definition and model indices per creature tag, read once each.
    let mut tables: HashMap<TagReference, Option<(u32, Option<u32>)>> = HashMap::new();
    let light = objects.lights.len() as u32;
    objects.lights.push(Halo3ObjectLight::new(Sh9Light::default_sample()));
    for creature in creatures {
        let entry = *tables.entry(creature.creature.clone()).or_insert_with(|| {
            let (mut definition, model) = halo3_object_definition(p, &creature.creature, &mut out.warnings)?;
            let model = model.map(|m| {
                objects.models.push(m);
                (objects.models.len() - 1) as u32
            });
            definition.model = model;
            objects.definitions.push(definition);
            Some(((objects.definitions.len() - 1) as u32, model))
        });
        let Some((definition, model)) = entry else { continue };
        let def = &objects.definitions[definition as usize];
        let variant = def.variant("");
        let permutations = model.and_then(|m| objects.models.get(m as usize)).map(|m| m.region_permutations(variant)).unwrap_or_default();
        // `object_change_colors` without a placement: each change colour's
        // first initial permutation fitting the default variant, its lower
        // bound.
        let mut change_colors = [[1.0; 3]; 4];
        for (slot, permutations) in change_colors.iter_mut().zip(&def.change_colors) {
            if let Some(fit) = permutations.iter().find(|e| e.variant.is_empty() || e.variant == def.variant_name("")) {
                *slot = fit.lower;
            }
        }
        let t = creature.transform;
        let sphere = BoundingSphere { center: transform_point(&t, def.bounding_offset), radius: def.bounding_radius * max_axis_scale(&t) };
        let index = objects.objects.len() as u32;
        let mut object = LevelObject {
            created: u32::MAX,
            placement: u32::MAX,
            kind: ObjectType::Creature,
            definition: Some(definition),
            model,
            name: Some(format!("flock {} boid", creature.flock)),
            variant: def.default_variant.clone(),
            permutations,
            change_colors,
            transform: t,
            sphere,
            parent: None,
            root: index,
            bsps: level.active,
            cluster: None,
            device: None,
            light,
            casts_shadow: casts_lightmap_shadow(ObjectType::Creature, def.lightmap_shadow_mode, def.does_not_cast_shadow),
            cubemap: None,
            fade: ObjectFade::Halo3 { root: sphere, begin: def.fade.0, disappear: def.fade.1 },
            pose: None,
        };
        if let Some((bsp, cluster)) = cluster_at(level, sphere.center) {
            object.cluster = Some((bsp, cluster));
            let lists = level.bsps.iter().position(|b| b.index == bsp).and_then(|i| cubemaps.get(i)).and_then(Option::as_ref);
            if let Some((bitmap_index, scenario_cubemap)) = lists.and_then(|l| nearest_cluster_cubemap(l, cluster, sphere.center)) {
                object.cubemap = Some(ObjectCubemap { bsp, cluster, bitmap_index, scenario_cubemap });
            }
        }
        if model.is_some() {
            out.drawn += 1;
        }
        objects.push_object(object);
        out.objects += 1;
    }
    out
}
