//! Halo 4's scenario decals on the wgpu renderer (package W1c): the engine's
//! meshes (`blam_sim::structures::structure_runtime_decals_halo4`, projected
//! at load) drawn by `DecalManager::RenderDecals` (M `0x14025EC50`, X
//! `0x82A46458`) in its two calls.
//!
//! - **Pass.** `RenderDecals(false)` in the albedo stage (stage 6, after the
//!   structure, objects and sky: [`H4Slot::Albedo`]) into the albedo and the
//!   normal; `RenderDecals(true)` after the lighting, before the water
//!   ([`H4Slot::PostLighting`]), into the accumulation. A decal draws in the
//!   call matching its definition's flag bit 0, `render in transparents
//!   pass` (`DecalSystem::Render` M `0x14025E860`).
//! - **Material.** The decal definition's embedded `actual material?`,
//!   resolved as an effect's (`resolve_h4_effect_material`), its shader's one
//!   technique `_default` (`techniques_decals.fxh`), entry 0, pass 8. The
//!   vertex type is `world` when the definition needs a tangent frame, else
//!   `flat_world` (`4 * ((flags & 2) == 0)`, M `0x14025E860`; the flag set by
//!   `c_decal_definition::postprocess_block_proc` X `0x831D1DF8` when the
//!   material's second postprocess bitmap exists: here, when the resolve
//!   bound a second map \[inferred\]). On PC both read `s_world_vertex`
//!   (`core_vertex_types.fxh`: the two names one struct), fed from
//!   [`h4_level_layout`].
//! - **State** (`RenderDecals`): z mode 6, depth tested and not written, its
//!   slope bias −0.5 turned for the reversed depth (+0.5); the constant
//!   −1e−5 has no float-depth equivalent, so the decal takes Halo 3's and
//!   Reach's measured [`DECAL_FLOAT_BIAS`] (the engine-clipped triangles are
//!   not bit-coplanar with the instance and cluster meshes they lie on:
//!   `ca_warhouse`'s drawn floors sit up to 5 mm nearer the camera than the
//!   CPU's, 1 mm being the decal's own lift); cull mode
//!   none; the material's `alpha blend mode`; colour writes RGB on target 0
//!   and RG on target 1 (`set_color_write_enable(0, 7)`, `(1, 3)`); stencil
//!   mode 10 (`set_stencil_mode` M `0x140857E90`: `NOT_EQUAL` against 0x20,
//!   read mask 0x20, no write): a decal skips pixels a decorator, an
//!   imposter or an object's queued part stamped (mode 9 writes bit 5; the
//!   queued parts, [`part_stencil_reference`]); the albedo draws' mode 16
//!   clears it.
//! - **Visibility.** None: every decal of the level draws, whatever clusters
//!   the view reaches ([`draw_every_decal`]).
//! - **Constants.** `vsCurrentTimeLifetime.x` the system's `material shader
//!   fade time` (at least 1e−4, M `0x14025E860`); the vertex's
//!   `position.w`, its creation time, is 0 and `vs_time` 0, so the vertex
//!   stage's `1 − clamp(lifetime)` tint is 1: a placed decal at its creation
//!   [inferred: the engine's static decals' creation time not traced]. The
//!   vertex stage reads the w as the creation time and sets it to 1 itself
//!   before the view projection (`entrypoints/decals.fxh`,
//!   `default_world_vs`: `creationTime = input.position.w; input.position.w
//!   = 1.0f`), so the w never places the decal.
//!
//! Not drawn as the engine does: the per-decal stipple and fade (static
//! decals have none read), the separate alpha blend mode 5 (both targets'
//! alpha writes are off, so it changes nothing).
//!
//! [`part_stencil_reference`]: crate::render_methods::render_method_submit_halo4::part_stencil_reference

use std::collections::HashMap;
use std::sync::Arc;

use blam_sim::structures::structure_runtime_decals_halo4::{Halo4DecalInputs, Halo4DecalMesh, Halo4Decals};

use crate::decorators::decorators_halo4::share_slot_samplers;
use crate::render_methods::render_method_submit::ALBEDO_TARGET;
use crate::render::views::render_player_view_halo4::H4Exposure;
use crate::render::views::render_player_view_halo4::H4Slot;
use crate::render_methods::render_method_submit::NORMAL_TARGET;
use crate::render::views::render_player_view_halo4::h4_level_frame_value;
use crate::render_methods::render_method_submit_halo4::LIT;
use crate::render_methods::render_method_submit_halo4::h4_level_layout;
use crate::render_methods::render_method_submit_halo4::normal_axis;
use crate::render_methods::render_method_submit_halo4::write_mat3;
use crate::rasterizer::rasterizer_shader_definitions_halo4::H4Shaders;
use blam_tags::render_method::AlphaBlendMode;
use crate::render_methods::render_method_submit::Gen3Material;
use blam_sim::render_methods::render_method_types::Gen3MaterialDialect;
use blam_sim::render_methods::render_method_types::Gen3Value;
use blam_sim::render_methods::render_method_types::Gen3Values;
use blam_sim::render_methods::material_submit_halo4::DrawnObject;
use blam_sim::render_methods::material_submit_halo4::H4Draw;
use blam_sim::render_methods::material_submit_halo4::blend_constant;
use blam_sim::render_methods::material_halo4::h4_blend;
use crate::render_methods::render_method_submit_halo4::resolve_h4_effect_material;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::effects::decals::DECAL_FLOAT_BIAS;
use crate::render::views::render_player_view::constant_texture;
use crate::render_methods::render_method_submit::MemberValue;
use crate::render_methods::render_method_submit::camera_matrices;
use crate::render_methods::render_method_submit::material_texture;
use crate::render_methods::render_method_submit::pass_state;
use crate::render_methods::render_method_submit::sampler_groups;
use crate::render_methods::render_method_submit::write_member;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_states::DepthBiasKey;
use crate::rasterizer::rasterizer_states::StencilKey;
use blam_sim::render::render_view::View;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_states::ShaderId;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_instance::PickId;
use crate::render::render_scene::Scene;
use crate::render::render_visibility::VisibleSet;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::TargetSet;
use blam_shade::interface::WgpuInterface;
use blam_tags::tag_file_backends::TagSource;

/// The two calls' entries.
pub const H4_DECAL_ALBEDO: EntryName = EntryName("halo4_decal_albedo");
pub const H4_DECAL_LIT: EntryName = EntryName("halo4_decal_post_lighting");

/// The model world matrix `RenderDecals` binds for every decal (M
/// `0x14025EC50`: `xmmword_141966510`, `…530`, `…540` into
/// `EngineSkinningVS` by `sub_1408CDCB0`): the identity rotation, each row's
/// w 1. The decal stage's projection reads the untransformed position, so
/// the w moves only the floating-shadow position, which no static decal
/// reads.
pub const DECAL_MODEL_WORLD: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]];

/// A test's control: the block as it was before [`DECAL_MODEL_WORLD`] was
/// bound (the matrix left zero), on this thread only.
pub mod control {
    #[cfg(any(test, feature = "test-support"))]
    thread_local! {
        static ZEROED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Whether this thread's decal blocks leave the model world matrix zero.
    pub fn model_world_zeroed() -> bool {
        #[cfg(any(test, feature = "test-support"))]
        return ZEROED.with(std::cell::Cell::get);
        #[cfg(not(any(test, feature = "test-support")))]
        false
    }

    /// Leave (`true`) or bind (`false`) the matrix on this thread's draws.
    #[cfg(any(test, feature = "test-support"))]
    pub fn zero_model_world(zeroed: bool) {
        ZEROED.with(|cell| cell.set(zeroed));
    }
}

/// Stencil mode 10's reference and read mask: decorator and imposter pixels
/// (bit 5) are skipped.
pub const DECAL_STENCIL_REFERENCE: u32 = 0x20;
pub const DECAL_STENCIL_READ_MASK: u32 = 0x20;

/// Stencil mode 10 (module doc).
pub fn h4_decal_stencil() -> StencilKey {
    let face = wgpu::StencilFaceState {
        compare: wgpu::CompareFunction::NotEqual,
        fail_op: wgpu::StencilOperation::Keep,
        depth_fail_op: wgpu::StencilOperation::Keep,
        pass_op: wgpu::StencilOperation::Keep,
    };
    StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask: DECAL_STENCIL_READ_MASK, write_mask: 0 })
}

/// Whether mode 10 draws over a pixel whose stencil is `value`.
#[cfg(test)]
pub fn decal_stencil_passes(value: u32) -> bool {
    value & DECAL_STENCIL_READ_MASK != DECAL_STENCIL_REFERENCE & DECAL_STENCIL_READ_MASK
}

/// `RenderDecals`' state for a material of `blend` (module doc); the lit
/// call writes the accumulation's RGB alone.
pub fn h4_decal_state(blend: AlphaBlendMode, post_lighting: bool) -> PassState {
    let key = if blend == AlphaBlendMode::Opaque { BlendKey::NONE } else { pass_state(LIT, blend, true).blend[0] };
    let rgb = wgpu::ColorWrites::COLOR.bits() as u8;
    let rg = (wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN).bits() as u8;
    PassState {
        blend: [key; 4],
        depth_write: false,
        stencil: h4_decal_stencil(),
        cull: CullKey::NONE,
        bias: DepthBiasKey::new(DECAL_FLOAT_BIAS, 0.5),
        write_mask: if post_lighting { [rgb, 0, 0, 0] } else { [rgb, rg, 0, 0] },
        ..PassState::default()
    }
}

/// A call's stage: the albedo targets or the accumulation, depth tested,
/// mode 10's reference.
pub fn h4_decal_stage(post_lighting: bool) -> StageDesc {
    let (name, color, tags, entry) = if post_lighting {
        ("decals post lighting", vec![TargetRef::Hdr], DrawableTags::DECAL_LIT, H4_DECAL_LIT)
    } else {
        ("decals", vec![ALBEDO_TARGET, NORMAL_TARGET], DrawableTags::DECAL, H4_DECAL_ALBEDO)
    };
    StageDesc {
        name,
        kind: StageKind::Draw,
        targets: TargetSet { color, depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags, pass: PassFilter::All },
        entry,
        stencil_reference: DECAL_STENCIL_REFERENCE,
        ..StageDesc::default()
    }
}

/// The vertex pass a decal draws on (module doc).
pub fn decal_vertex_pass(tangent_frame_required: bool) -> &'static str {
    if tangent_frame_required { "world" } else { "flat_world" }
}

/// One decal mesh's vertices as [`h4_level_layout`] records: the position
/// with w 0 (the creation time, module doc: the vertex stage sets w to 1
/// before it projects), the normal (w 1), the UV, a zero second UV, the
/// tangent (w 0, as `BuildTangentFrame`'s DEC4N), a zero lightmap UV.
pub fn decal_vertices(mesh: &Halo4DecalMesh) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(mesh.vertices.len() * 72);
    for v in &mesh.vertices {
        let [x, y, z] = v.position;
        let [nx, ny, nz] = v.normal;
        let [tx, ty, tz] = v.tangent;
        for value in [x, y, z, 0.0, nx, ny, nz, 1.0, v.texcoord[0], v.texcoord[1], 0.0, 0.0, tx, ty, tz, 0.0, 0.0, 0.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}

/// One decal definition's material, made once: resolved, translated, in
/// its call's state.
pub struct DecalDefinition {
    gen3: Arc<Gen3Material>,
    blend_mode: blam_tags::render_method::AlphaBlendMode,
    entry: EntryName,
    pass: PassRef,
    pub interface: Arc<WgpuInterface>,
    stages: Arc<[ShaderStage]>,
    fade_time: f32,
}

/// The material of `decal` of the system at `path` (module doc).
pub fn read_definition(shaders: &mut H4Shaders, source: &TagSource, path: &str, decal: usize, post_lighting: bool, fade_time: f32) -> Result<DecalDefinition, String> {
    let reader = crate::host::loader(shaders.host(), source);
    let tag = reader.load(path, "decal_system", *b"decs").map_err(|e| format!("{path}: {e}"))?;
    let root = tag.root();
    let element = root.field("decals").and_then(|f| f.as_block()).and_then(|b| b.element(decal)).ok_or_else(|| format!("{path}: no decal {decal}"))?;
    let material = blam_tags::material::Material::from_struct(&element.descend("actual material?").ok_or("no actual material")?);
    // The GL resolve on the flat pass first: its bound maps say whether the
    // definition needs the tangent frame (module doc).
    let flat = resolve_h4_effect_material(&reader, &material, decal_vertex_pass(false))?;
    let tangent = flat.textures.len() > 1;
    let vertex_pass = decal_vertex_pass(tangent);
    let effect = if tangent { resolve_h4_effect_material(&reader, &material, vertex_pass)? } else { flat };
    let blend_mode = effect.blend_mode;
    let blend = h4_blend(blend_mode);
    let gen3 = Gen3Material {
        dialect: Gen3MaterialDialect::Halo4(Arc::new(effect.submit)),
        albedo: None,
        lit: effect.pass,
        fringe: None,
        screen_maps: Vec::new(),
        decal: true,
        decal_modulates_specular: false,
        after_lighting: post_lighting,
        sort_layer: blam_sim::render::render_quads::GlobalSortLayer::Invalid,
        prt: [None, None, None],
        camo: None,
        shadow_generate: None,
        dynamic_light: None,
        blend,
        values: effect.values,
        textures: effect.textures,
        change_colors: Vec::new(),
        animations: Vec::new(),
        shield: None,
        decorator: false,
    };
    // The material's maps by their sampler states, the engine's constant
    // textures one more.
    let groups = sampler_groups(&gen3);
    let base = groups.iter().map(|(_, id)| id + 1).max().unwrap_or(0);
    let group = |name: &str| -> u32 { groups.iter().find(|(known, _)| known == name).map_or(base, |(_, id)| *id) };
    // A decal's material submits its textures with their LOD bias
    // (`DecalSystem` H2AMP sapien 0x14050A050 → `material_submit`), read
    // from the effect material's values (`insert_lod_biases`).
    let (stages, vertex, fragment, interface) = crate::decorators::decorators_halo4::translated_material_pass_by(shaders, &material.shader, &material.shader, crate::decorators::decorators_halo4::TechniqueRef::Named("_default"), (vertex_pass, "_default"), &[], &group, "halo4 decal")?;
    let pass = PassRef { vertex, fragment: Some(fragment), layout: h4_level_layout().id(), interface: Some(interface.clone()), state: h4_decal_state(blend, post_lighting) };
    let entry = if post_lighting { H4_DECAL_LIT } else { H4_DECAL_ALBEDO };
    Ok(DecalDefinition { gen3: Arc::new(gen3), blend_mode, entry, pass, interface, stages: Arc::from(stages), fade_time })
}

/// One decal definition as a material: every mesh of it shares it.
pub struct H4DecalMaterial {
    pub definition: Arc<DecalDefinition>,
    /// The view's exposure (the level's camera fx per cluster).
    pub exposure: Arc<H4Exposure>,
}

impl H4DecalMaterial {

    fn block(&self, draw: &DrawContext<'_>) -> Vec<u8> {
        self.block_at(draw.view, draw.scene.constants.view.time)
    }

    /// The block for `view` at the clock's `time`.
    pub fn block_at(&self, view: &View, time: f32) -> Vec<u8> {
        let Some(block) = self.definition.interface.block.as_ref() else { return Vec::new() };
        let mut bytes = vec![0u8; block.size as usize];
        let vp = view.view_projection();
        let row = |r: usize| [view.view[0][r], view.view[1][r], view.view[2][r]];
        let (_, camera_to_world) = camera_matrices(view.forward, row(1), view.position);
        let mode = self.definition.blend_mode;
        let drawn = self.definition.gen3.h4().map_or_else(Gen3Values::new, |submit| {
            let object = DrawnObject { values: None, time, owner: 0 };
            submit.draw_values(H4Draw::Lit, &object, [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
        });
        let floats = |v: [f32; 4]| MemberValue::Value(Gen3Value::Floats(v));
        for member in &block.members {
            let value = match member.name.as_str() {
                // `EncodeWorldspaceNormal` (`core_functions.fxh`, the
                // `DECAL_OUTPUT_NORMAL` target 1) turns the decal's normal
                // by it before it normalizes: left zero, the normal is NaN
                // and the lit pixel black (F18 Valhalla's cracks).
                "ps_worldspace_normal_axis" => {
                    write_mat3(&mut bytes, member, &normal_axis(&camera_to_world));
                    continue;
                }
                // `RenderDecals` uploads these three rows to `EngineSkinningVS`
                // (cbuffer 10, `vs_model_world_matrix`) before the systems
                // draw (`sub_1408CDCB0`, from `xmmword_141966510/530/540`).
                // The world vertex's `deform_flat_world` turns the normal and
                // tangent by them: left zero, both normalize to NaN, the
                // normal target (`Rgb10a2Unorm`) stores the NaN as 0, and
                // the lit pass decodes a normal facing away (Valhalla's
                // black cracks and cliff bandages, f15-2129).
                "vs_model_skinning_matrices" if !control::model_world_zeroed() => Some(MemberValue::Value(Gen3Value::FloatArray(DECAL_MODEL_WORLD.to_vec()))),
                "vs_view_view_projection_matrix" => Some(MemberValue::Matrix(std::array::from_fn(|i| vp[i / 4][i % 4]))),
                "vs_view_camera_to_world_matrix" | "ps_camera_to_world_matrix" => Some(MemberValue::Matrix(camera_to_world)),
                "vs_view_camera_position" | "ps_camera_position" => Some(floats([view.position[0], view.position[1], view.position[2], 0.0])),
                "vs_view_camera_backward" => Some(floats([-view.forward[0], -view.forward[1], -view.forward[2], 0.0])),
                // `DecalSystem::Render`'s fade time; the vertex's creation
                // time and the clock both 0 (module doc).
                "vsCurrentTimeLifetime" => Some(floats([self.definition.fade_time, 0.0, 0.0, 0.0])),
                "vsNaN" => Some(floats([f32::NAN; 4])),
                "vs_time" => Some(floats([0.0; 4])),
                // The world vertex is uncompressed: `RenderDecals`' identity
                // compression (VS c12–c14).
                name if name.ends_with("position_compression_scale") => Some(floats([1.0; 4])),
                name if name.ends_with("position_compression_offset") => Some(floats([0.0; 4])),
                name if name.ends_with("uv_compression_scale_offset") => Some(floats([1.0, 1.0, 0.0, 0.0])),
                "vs_material_blend_constant" | "ps_material_blend_constant" => Some(floats(blend_constant(mode))),
                "vs_alpha_blend_mode" | "ps_alpha_blend_mode" => Some(floats([f32::from(mode as u8), 0.0, 0.0, 0.0])),
                "ps_tiling_vpos_offset" => Some(floats([0.0; 4])),
                name => drawn.get(name).or_else(|| self.definition.gen3.values.get(name)).cloned().or_else(|| h4_level_frame_value(&self.exposure, name)).map(MemberValue::Value),
            };
            if let Some(value) = value {
                write_member(&mut bytes, member, &value);
            }
        }
        bytes
    }
}

impl MaterialPasses for H4DecalMaterial {
    fn lod_biases(&self) -> Vec<(String, blam_sim::bitmaps::bitmap_images::LodBias)> {
        self.definition.gen3.textures.iter().map(|texture| (texture.uniform.clone(), texture.lod_bias)).collect()
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == self.definition.entry).then(|| self.definition.pass.clone())
    }

    fn merges_instances(&self, entry: EntryName) -> bool {
        let _ = entry;
        false
    }

    /// The material's maps; white for the engine's.
    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        let _ = (entry, draw);
        let mut bindings: Vec<_> = self.definition.interface.textures.iter().collect();
        bindings.sort_by_key(|binding| binding.binding);
        let textures = bindings
            .iter()
            .map(|binding| {
                if self.definition.gen3.textures.iter().any(|t| t.uniform == binding.name) {
                    let (key, source, sampler) = material_texture(&self.definition.gen3, &binding.name, binding.kind, None);
                    return MaterialTexture { key, sampler, source };
                }
                constant_texture(binding.kind, [255; 4])
            })
            .collect();
        share_slot_samplers(&bindings, textures)
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let _ = entry;
        self.block(draw)
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.definition.stages.iter().find(|stage| stage.id() == id).cloned()
    }
}

/// What [`h4_decals_layer`] added.
#[derive(Debug, Clone, Default)]
pub struct H4DecalsBuilt {
    /// Decal meshes placed (one instance each), in each call.
    pub decals: usize,
    pub albedo: usize,
    pub post_lighting: usize,
    pub triangles: usize,
    /// Distinct decal materials built, and meshes left out (their material
    /// did not build).
    pub materials: usize,
    pub left_out: usize,
    pub notes: Vec<String>,
}

impl H4DecalsBuilt {
    /// The stages its decals need, at their slots: none for a call with no
    /// decal.
    pub fn stages(&self) -> Vec<(H4Slot, StageDesc)> {
        let mut out = Vec::new();
        if self.albedo > 0 {
            out.push((H4Slot::Albedo, h4_decal_stage(false)));
        }
        if self.post_lighting > 0 {
            out.push((H4Slot::PostLighting, h4_decal_stage(true)));
        }
        out
    }
}

/// Every decal mesh of `decals` into `scene` (module doc): one material per
/// decal definition, a mesh and an instance per decal, tagged
/// [`DrawableTags::DECAL`] or [`DrawableTags::DECAL_LIT`] by its call, in
/// the cluster its hit lies in.
pub fn h4_decals_layer(scene: &mut Scene, decals: &Halo4Decals, inputs: &Halo4DecalInputs, source: &TagSource, shaders: &mut H4Shaders, exposure: &Arc<H4Exposure>) -> H4DecalsBuilt {
    let mut built = H4DecalsBuilt::default();
    let layout = h4_level_layout();
    let mut made: HashMap<(String, u16), Option<MaterialId>> = HashMap::new();
    for mesh in decals.meshes.iter().filter(|m| !m.vertices.is_empty()) {
        let key = (mesh.definition.path.to_ascii_lowercase(), mesh.decal_index);
        let material = *made.entry(key).or_insert_with(|| {
            let fade_time = inputs.system(&mesh.definition).map_or(0.000_1, |s| s.shader_fade_time);
            match read_definition(shaders, source, &mesh.definition.path, usize::from(mesh.decal_index), mesh.post_lighting, fade_time) {
                Ok(definition) => {
                    let id = MaterialId(scene.materials.len() as u32);
                    scene.materials.push(MaterialEntry { passes: Arc::new(H4DecalMaterial { definition: Arc::new(definition), exposure: exposure.clone() }) });
                    built.materials += 1;
                    Some(id)
                }
                Err(why) => {
                    built.notes.push(format!("decal {} [{}]: {why}", mesh.definition.path, mesh.decal_index));
                    None
                }
            }
        });
        let Some(material) = material else {
            built.left_out += 1;
            continue;
        };
        let count = mesh.vertices.len() as u32;
        let id = MeshId(scene.meshes.len() as u32);
        scene.meshes.push(MeshEntry {
            desc: MeshDesc {
                layout: layout.clone(),
                vertices: Arc::from(decal_vertices(mesh)),
                indices: Arc::from((0..count).collect::<Vec<u32>>()),
                parts: vec![MeshPart { index_start: 0, index_count: count, material, kind: PartKind::Opaque, sort: None }],
                streams: Vec::new(),
                bounds: Aabb::from_points(mesh.vertices.iter().map(|v| v.position)),
            },
        });
        scene.instances.push(Instance {
            mesh: id,
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: mesh.hit_cluster,
            tags: if mesh.post_lighting { DrawableTags::DECAL_LIT } else { DrawableTags::DECAL },
            pick: PickId::new(crate::render::render::pick_kind::DECAL, mesh.scenario_decal),
        });
        built.decals += 1;
        built.triangles += count as usize / 3;
        if mesh.post_lighting {
            built.post_lighting += 1;
        } else {
            built.albedo += 1;
        }
    }
    if decals.counts.no_hit > 0 {
        built.notes.push(format!("decals: {} placements hit nothing within the ray", decals.counts.no_hit));
    }
    built
}

/// The view draws each of `decals`, the scene instances of the level's
/// decals, in their list's order: `RenderDecals` walks its lists testing only
/// the definition's flag bit 0, with no cluster, volume or frustum test
/// (Halo 4 Sapien 0x14050BEC0, H2AMP Sapien 0x14050A050).
pub fn draw_every_decal(visible: &mut VisibleSet, decals: std::ops::Range<u32>) {
    if decals.is_empty() {
        return;
    }
    visible.instances.retain(|(instance, _)| !decals.contains(instance));
    visible.instances.extend(decals.map(|instance| (instance, 1.0)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::render::lighting_interface_halo4::DEFAULT_LIT_CLEAR;
    use crate::render::views::render_player_view_halo4::h4_level_frame;
    use blam_sim::structures::structure_runtime_decals_halo4::Halo4DecalVertex;

    /// `RenderDecals`' state: depth tested not written, toward the camera,
    /// no culling, RGB and RG written in the albedo call and RGB alone after
    /// the lighting; a blended material blends, an opaque one does not.
    /// Mode 10 draws over the structure's albedo (mode 16 left bits 4–7
    /// clear) and not over a decorator's (0xAF), the control.
    #[test]
    fn the_state_is_render_decals() {
        let albedo = h4_decal_state(AlphaBlendMode::AlphaBlend, false);
        assert!(!albedo.depth_write && albedo.cull == CullKey::NONE && albedo.bias.state().slope_scale > 0.0);
        assert_eq!(albedo.bias.state().constant, DECAL_FLOAT_BIAS, "toward the camera by Halo 3's measured constant");
        assert_eq!(albedo.write_mask[..2], [wgpu::ColorWrites::COLOR.bits() as u8, 0b0011]);
        assert_eq!(h4_decal_state(AlphaBlendMode::AlphaBlend, true).write_mask, [wgpu::ColorWrites::COLOR.bits() as u8, 0, 0, 0]);
        assert!(albedo.blend[0].state().is_some());
        assert!(h4_decal_state(AlphaBlendMode::Opaque, false).blend[0].state().is_none());
        assert_ne!(albedo.blend[0], h4_decal_state(AlphaBlendMode::Multiply, false).blend[0]);
        let stencil = albedo.stencil.state();
        assert_eq!((stencil.front.compare, stencil.read_mask, stencil.write_mask), (wgpu::CompareFunction::NotEqual, 0x20, 0));
        assert!(decal_stencil_passes(0x0F) && decal_stencil_passes(0x00));
        assert!(!decal_stencil_passes(0xAF) && !decal_stencil_passes(0xA0), "a decorator's or imposter's pixel is skipped");
        assert!(!decal_stencil_passes(0x2F), "an object's queued part is skipped");
    }

    /// A decal draws whether or not the walk reached its cluster; what is no
    /// decal keeps what the walk gave it, and a level without decals changes
    /// nothing (the controls).
    #[test]
    fn every_decal_draws_whatever_the_walk_reached() {
        let walked = VisibleSet { instances: vec![(3, 0.5), (6, 1.0), (9, 1.0)], ..VisibleSet::default() };
        let mut visible = walked.clone();
        draw_every_decal(&mut visible, 5..8);
        assert_eq!(visible.instances, [(3, 0.5), (9, 1.0), (5, 1.0), (6, 1.0), (7, 1.0)]);
        let mut none = walked.clone();
        draw_every_decal(&mut none, std::ops::Range::default());
        assert_eq!(none.instances, walked.instances);
    }

    /// The stages sit at their slots: the albedo call after the albedo and
    /// before the shadow mask, the lit call after the lights and before the
    /// fog and transparents; a call with no decal adds no stage (the
    /// control).
    #[test]
    fn decal_stages_sit_at_their_slots() {
        let built = H4DecalsBuilt { decals: 2, albedo: 1, post_lighting: 1, ..H4DecalsBuilt::default() };
        let frame = h4_level_frame(0, DEFAULT_LIT_CLEAR, built.stages());
        let names: Vec<&str> = frame.stages.iter().map(|s| s.name).collect();
        let at = |n: &str| names.iter().position(|k| *k == n).unwrap_or_else(|| panic!("no {n} in {names:?}"));
        assert!(at("albedo") < at("decals") && at("decals") < at("shadow mask"));
        assert!(at("static lighting") < at("decals post lighting") && at("decals post lighting") < at("transparents"));
        let decal = &frame.stages[at("decals")];
        assert_eq!((decal.targets.color.clone(), decal.stencil_reference, decal.select.tags), (vec![ALBEDO_TARGET, NORMAL_TARGET], 0x20, DrawableTags::DECAL));
        assert_eq!(frame.stages[at("decals post lighting")].targets.color, vec![TargetRef::Hdr]);
        let none = H4DecalsBuilt { decals: 1, albedo: 1, ..H4DecalsBuilt::default() };
        assert_eq!(none.stages().len(), 1);
        assert!(H4DecalsBuilt::default().stages().is_empty());
    }

    /// The vertex records are the level layout's: 72 bytes, the creation
    /// time 0 in the position's w, the UV at 32, the tangent at 48.
    #[test]
    fn decal_vertices_follow_the_level_layout() {
        let mesh = Halo4DecalMesh {
            vertices: vec![Halo4DecalVertex { position: [1.0, 2.0, 3.0], texcoord: [0.25, 0.75], normal: [0.0, 0.0, 1.0], tangent: [0.0, -1.0, 0.0] }; 3],
            ..Halo4DecalMesh::default()
        };
        let bytes = decal_vertices(&mesh);
        assert_eq!(bytes.len(), 3 * h4_level_layout().stride as usize);
        let f = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        assert_eq!((f(0), f(12), f(28)), (1.0, 0.0, 1.0), "position w 0 (the creation time), normal w 1");
        assert_eq!((f(32), f(36)), (0.25, 0.75));
        assert_eq!((f(48), f(52), f(60)), (0.0, -1.0, 0.0));
        assert_eq!(decal_vertex_pass(true), "world");
        assert_eq!(decal_vertex_pass(false), "flat_world");
    }

}
