//! Halo 4's object imposters on the wgpu renderer (G-H4g; 2-h4-placed §12):
//! the low `imposter_model` an object's `.model` names, drawn in its
//! model's place past the imposter render distance, the hand-over between
//! the two a 16-level stencil stipple.
//!
//! # The rules (engine `blam_sim::objects::object_lod_halo4`)
//!
//! `model_postprocess_lod` (M `0x1401E0A80`) fills the `.model`'s unset
//! distances from the runtime radius (half the diagonal of the render
//! model's `compression info[0]` position bounds) and clears the `imposter
//! model` unless the `impo` has a mesh with vertices and indices and its
//! regions, permutations and mesh indices equal the render model's
//! ([`impo_matches`]). `compute_lod_and_alpha` (M `0x140657DB0`) gives each
//! object per view a model and an imposter alpha from its LOD distance
//! `max(0, |centre − camera| − radius) × S`.
//!
//! # The draw (`c_imposter_renderer::render` M `0x1408A2900`, read this round)
//!
//! Pass 7 (stage 5, after the instance imposters, "object imposters"): cull
//! mode 2 (back), colour write 15, z mode 0 (tested and written), stencil
//! mode 9, explicit 116 (`explicit_shaders\imposters\render_imposter`)
//! vertex type 27 (`s_object_imposter_vertex`) entry 0 (`_default`'s
//! `object_imposter` pass; entry 1, `albedo`, only for pass 2). Per object
//! (`s_render_type_imposter::render_object` M `0x1408F54E0`, drawn when the
//! imposter byte ≠ 0; `sub_1408F5620`):
//! `setup_per_object_render_state(.., imposter 1, value 160)` (the object's
//! lighting, and `rasterizer_stipple_set_fade_byte`: mode 20 at `0xA0 | (255
//! − imposter byte) >> 4`, [`imposter_reference`]), `0x5E0000` = `1 −
//! byte/255` (`k_ps_imposter_blend_alpha`, read only by `albedo`),
//! `0x5E0001` = (`impo.brightness adjustment` + 1, 0, 0, 0)
//! (`k_ps_imposter_adjustment_constants`: `sub_1408A3560`); then per region
//! with a mesh count, the `impo` mesh at the region's mesh index, part 0,
//! rigid when the `impo` has at most one node map. The pixel stage writes
//! `PackRGBk` of the lit colour into the albedo and the normal into the
//! normal target, and mode 9's 0xA0 sets bit 7, so stage 12's composite
//! moves it into the light (as the instance imposters, `crate::structures::structure_instance_imposters_halo4`).
//!
//! # The vertex
//!
//! Position (model space, decompressed here: the compression constants are
//! the identity; `w` the node index ÷ 255), normal, and the `raw imposter
//! data` BRDF: diffuse (TEXCOORD1), ambient (2), specular and shininess (3),
//! the change colour tints of the diffuse and the specular (4, 5). The
//! game packs the BRDF into five UNORM byte dwords
//! ([`ObjectImposterPacking`]: M `0x1404E1450`, H2AMP A `0x1404DDF10`):
//! every colour as its square root (the vertex stage squares it back), the
//! shininess as `clamp(s / 100, 0.01, 1)` (the pixel stage multiplies it by
//! 100), the tints in the tag's `(a, r, g, b)` order. Here the bytes go up
//! as the floats UNORM reads them. H2AMP's packing is byte-reversed and its
//! DX11 shader reads every member as `float4` and swizzles it back.
//!
//! # Here
//!
//! - The model's alpha becomes each model instance's [`FadeRange`]
//!   ([`model_fade`]), the culled set's weight: 0 is not drawn, and the rest
//!   stipples the model (`render::render::h4_object_byte`). The imposter
//!   takes the complement, its own reference per view (one material each).
//! - Both measure the object's own bounding sphere. A carried object
//!   measures its own too, not its root's: the collector hands every object
//!   of a hierarchy a distance of −1, for which it computes one (Halo 4
//!   Sapien 0x140ADF560 under 0x140B47310, H2AMP Sapien 0x140ADDC90 under
//!   0x140B4BA10).
//! - Policy `never` is drawn as no imposter: the model whole to its begin
//!   fade distance.
//! - The object's pose is its bind pose (as the model's): every node is the
//!   object's transform, so skinned and rigid imposters draw alike.
//!
//! # Which objects reach the imposter pass
//!
//! `c_object_renderer::render_imposters` (X `0x82B71078`) draws through
//! `render_visible_objects<s_render_type_imposter>` (X `0x83B242C8`): the
//! view's visible object hierarchies, those with the visible flag (bit 0),
//! each drawn by `s_render_type_imposter::render_object` (X `0x82AA57C0`)
//! only when its imposter byte (`+271`) is not 0. The byte is
//! `compute_lod_and_alpha`'s (X `0x839D7378`, M `0x140657DB0`), whose one
//! caller `visibility_render_objects_setup_render_info` (X `0x839D4868`, M
//! `0x140658D20`) runs from `object_add_to_items` (X `0x82AA2C30`, M
//! `0x1407807D0`) under `add_root_object` (X `0x8385E2A0`, M
//! `0x14077FED0`). For the player view an object gets there only from
//! `collect_objects_and_lights_from_regions` (X `0x82B139C8`, M
//! `0x140780080`, A `0x140777210`): per cluster of the view's region,
//! `collision_hierarchy_cluster_test_frustum` (X `0x82B13D50`; M
//! `0x140510560`, A `0x14050CF10`) tests the cluster's object partition and
//! `root_object_try_and_add_to_collection` (X `0x82A90828`, M
//! `0x140780E40`) adds a root whose sphere is seen through that cluster's
//! portals (`sphere_visible_through_portals`). (`add_root_object`'s other
//! callers are the camera BSP's sky object, the kill cam, and other views'
//! own collections through `render_visibility_add_object_to_items`, X
//! `0x83AC5AD8`: first person, texture camera, shadows, vision modes, HUD
//! camera, particleize, cinematic lighting.) So an object's
//! imposter draws, as its model does, only when the walk reached a cluster
//! whose partition lists it: here [`H4ObjectImposters::link_partition`]
//! gives each imposter the clusters the level's object partition lists its
//! model in (its location cluster first), and
//! [`H4ObjectImposters::visible_in`] leaves out those none of whose clusters
//! the walk reached (Reach's rule, [`imposter_reached`]). The frustum
//! stands in for the clusters' portal volumes.
//!
//! A still view holds one moment: nothing here reads time.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use blam_sim::geometry::geometry_sampling::object_struct;
use blam_sim::objects::object_lod_halo4::{EPSILON, Halo4ImposterPolicy, Halo4ModelLod, Halo4ModelLodFields, halo4_lod_distance, impo_matches, read_model_lod, region_meshes};
use blam_tags::{TagFieldData, TagFile};

use crate::decorators::decorators_halo4::h4_stencil_mode;
use crate::decorators::decorators_halo4::share_slot_samplers;
use crate::decorators::decorators_halo4::translated_pass;
use crate::render_methods::render_method_submit_halo4::ALBEDO_TARGET;
use crate::render_methods::render_method_submit_halo4::NORMAL_TARGET;
use crate::render_methods::render_method_submit_halo4::H4LevelGlobals;
use crate::rasterizer::rasterizer_shader_definitions_halo4::H4Shaders;
use blam_sim::tag_files::tag_fields::elements;
use blam_sim::render_methods::render_method_types::Gen3Value;
use crate::render::lighting_interface_halo4::h4_frame_value;
use blam_shade::shader_compiler::material_shader_halo4::ExplicitStage;
use crate::rasterizer::rasterizer_shader_definitions_halo4::h4_explicit_path;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use blam_sim::render::render_view::View;
use crate::render::views::render_player_view::constant_texture;
use crate::render_methods::render_method_submit::MemberValue;
use crate::render_methods::render_method_submit::node_rows;
use crate::render_methods::render_method_submit::write_member;
use crate::structures::structure_instance_imposters_reach::IMPOSTER_SELECT;
use crate::structures::structure_instance_imposters_reach::IMPOSTER_STENCIL_REFERENCE;
use crate::structures::structure_instance_imposters_reach::IMPOSTER_TAGS;
use crate::structures::structure_instance_imposters_reach::imposter_reached;
use blam_sim::structures::cluster_partitions::ObjectPartition;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_stipple_reach::fade_byte;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::real_math::BoundingSphere;
use blam_tags::math::real_math::SphereTest;
use blam_tags::math::real_math::sphere_test;
use blam_sim::visibility::visibility_collection::DistanceFade;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::rasterizer::rasterizer_vertex_definitions::VertexAttribute;
use crate::rasterizer::rasterizer_vertex_definitions::VertexFormat;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::hidden_objects::HiddenObjects;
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
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::StageView;
use crate::render::render_stages::TargetSet;
use blam_shade::interface::WgpuInterface;
use blam_tags::tag_file_backends::TagSource;

/// The object imposter stage's entry.
pub const H4_OBJECT_IMPOSTER: EntryName = EntryName("halo4_object_imposter");

/// `render_imposter`'s place in `rasterizer_globals.explicit shaders`.
pub const OBJECT_IMPOSTER_EXPLICIT: usize = 116;

/// The pass every `render_imposter` technique draws on.
pub const OBJECT_IMPOSTER_PASS: &str = "object_imposter";

/// The stage's name in the frame.
pub const OBJECT_IMPOSTER_STAGE: &str = "object imposters";

/// `s_object_imposter_vertex` as uploaded for Halo 4: semantic, format,
/// offset. Its DX11 shader reads diffuse and ambient as `float3`.
pub const OBJECT_IMPOSTER_ATTRIBUTES: [(&str, VertexFormat, u32); 7] = [
    ("POSITION0", VertexFormat::Float32x4, 0),
    ("NORMAL0", VertexFormat::Float32x3, 16),
    ("TEXCOORD1", VertexFormat::Float32x3, 28),
    ("TEXCOORD2", VertexFormat::Float32x3, 40),
    ("TEXCOORD3", VertexFormat::Float32x4, 52),
    ("TEXCOORD4", VertexFormat::Float32x4, 68),
    ("TEXCOORD5", VertexFormat::Float32x4, 84),
];

/// Bytes of one Halo 4 [`ObjectImposterVertex`] record.
pub const OBJECT_IMPOSTER_STRIDE: u32 = 100;

/// `s_object_imposter_vertex` as uploaded for Halo 2 Anniversary
/// Multiplayer: its DX11 shader declares all five BRDF members `float4`
/// (and swizzles them, [`ObjectImposterPacking::Halo2Amp`]).
pub const H2AMP_OBJECT_IMPOSTER_ATTRIBUTES: [(&str, VertexFormat, u32); 7] = [
    ("POSITION0", VertexFormat::Float32x4, 0),
    ("NORMAL0", VertexFormat::Float32x3, 16),
    ("TEXCOORD1", VertexFormat::Float32x4, 28),
    ("TEXCOORD2", VertexFormat::Float32x4, 44),
    ("TEXCOORD3", VertexFormat::Float32x4, 60),
    ("TEXCOORD4", VertexFormat::Float32x4, 76),
    ("TEXCOORD5", VertexFormat::Float32x4, 92),
];

/// Bytes of one Halo 2 Anniversary Multiplayer record.
pub const H2AMP_OBJECT_IMPOSTER_STRIDE: u32 = 108;

/// How a game packs the `raw imposter data` BRDF into the vertex's five
/// `byte_vector4d_normalized` dwords (`R8G8B8A8_UNORM`, read as `float4`
/// of the bytes 0..3 ÷ 255). Each colour channel is `√max(0, c)` and every
/// byte `(int)(clamp(x, 0, 1) · 255 + 0.5)`; the shininess byte is
/// `clamp(shininess / 100, 0.01, 1)`, which the pixel stage multiplies by
/// 100 again.
/// - Halo 4 (`halo4_tag_test` M `0x1404E1450`; a flag picks byte 0 or byte
///   3 for the first value, and byte 0 is taken as the PC's `[inferred]`:
///   Halo 4's DX11 shader reads `.rgb` with no swizzle): diffuse and ambient
///   `(r, g, b, 0)`, specular `(r, g, b, shininess)`, the change colour
///   tints in the tag's `(a, r, g, b)` order.
/// - Halo 2 Anniversary Multiplayer (`halo2a_tag_test` A `0x1404DDF10`, one
///   order only: the first value in byte 3): diffuse and ambient `(0, b, g,
///   r)`, specular `(shininess, b, g, r)`, the tints `(b, g, r, a)`. Its
///   shader undoes it (`.abgr`; the specular `.agb`, so its green and blue
///   cross, as in the game).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectImposterPacking {
    Halo4,
    Halo2Amp,
}

impl ObjectImposterPacking {
    /// The packing of `game`'s kit (Halo 4's for any but H2AMP).
    pub fn of(game: Option<blam_tags::game::GameId>) -> Self {
        if game == Some(blam_tags::game::GameId::Halo2Amp) { Self::Halo2Amp } else { Self::Halo4 }
    }

    fn attributes(self) -> &'static [(&'static str, VertexFormat, u32); 7] {
        match self {
            Self::Halo4 => &OBJECT_IMPOSTER_ATTRIBUTES,
            Self::Halo2Amp => &H2AMP_OBJECT_IMPOSTER_ATTRIBUTES,
        }
    }

    /// Bytes of one record.
    pub fn stride(self) -> u32 {
        match self {
            Self::Halo4 => OBJECT_IMPOSTER_STRIDE,
            Self::Halo2Amp => H2AMP_OBJECT_IMPOSTER_STRIDE,
        }
    }

    /// The five BRDF dwords of `v` as the shader reads them (bytes 0..3 ÷
    /// 255).
    pub fn brdf(self, v: &ObjectImposterVertex) -> [[f32; 4]; 5] {
        let rgb = |c: [f32; 3]| c.map(|x| unorm(root(x)));
        let shininess = unorm((v.shininess / 100.0).clamp(0.01, 1.0));
        let [d, a, s] = [rgb(v.diffuse), rgb(v.ambient), rgb(v.specular)];
        // The tints as the tag holds them: alpha first.
        let argb = |[r, g, b, alpha]: [f32; 4]| [alpha, r, g, b].map(|x| unorm(root(x)));
        let [cd, cs] = [argb(v.change_diffuse), argb(v.change_specular)];
        match self {
            Self::Halo4 => [[d[0], d[1], d[2], 0.0], [a[0], a[1], a[2], 0.0], [s[0], s[1], s[2], shininess], cd, cs],
            Self::Halo2Amp => {
                let reversed = |x: [f32; 4]| [x[3], x[2], x[1], x[0]];
                [[0.0, d[2], d[1], d[0]], [0.0, a[2], a[1], a[0]], [shininess, s[2], s[1], s[0]], reversed(cd), reversed(cs)]
            }
        }
    }
}

/// A `[0, 1]` value as the byte the game writes, read back as UNORM.
fn unorm(x: f32) -> f32 {
    (x.clamp(0.0, 1.0) * 255.0 + 0.5).floor() / 255.0
}

/// The object imposter vertex layout for Halo 4, at the translator's
/// locations; why not when a semantic has none.
#[cfg(any(test, feature = "test-support"))]
pub fn object_imposter_layout() -> Result<VertexLayout, String> {
    object_imposter_layout_for(ObjectImposterPacking::Halo4)
}

/// The object imposter vertex layout for `packing`'s game.
pub fn object_imposter_layout_for(packing: ObjectImposterPacking) -> Result<VertexLayout, String> {
    let mut attributes = Vec::with_capacity(7);
    for &(semantic, format, offset) in packing.attributes() {
        let location = blam_shade::hlsl::wgpu_layout::attribute_location(semantic).ok_or_else(|| format!("the object imposter vertex's {semantic} is not in the translator's attribute table"))?;
        attributes.push(VertexAttribute { location, format, offset });
    }
    Ok(VertexLayout { stride: packing.stride(), attributes })
}

/// One object imposter vertex as the tag holds it (module doc).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ObjectImposterVertex {
    pub position: [f32; 3],
    pub node: u8,
    pub normal: [f32; 3],
    pub diffuse: [f32; 3],
    pub ambient: [f32; 3],
    pub specular: [f32; 3],
    pub shininess: f32,
    /// `(red, green, blue, alpha)` of `change color tint of diffuse`.
    pub change_diffuse: [f32; 4],
    pub change_specular: [f32; 4],
}

/// The square root the vertex stage squares back (module doc).
fn root(v: f32) -> f32 {
    v.max(0.0).sqrt()
}

/// `vertices` in `packing`'s records: position (`w` the node ÷ 255),
/// normal, then the BRDF ([`ObjectImposterPacking::brdf`]); Halo 4's
/// diffuse and ambient keep their first three.
pub fn object_imposter_vertices_for(vertices: &[ObjectImposterVertex], packing: ObjectImposterPacking) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vertices.len() * packing.stride() as usize);
    for v in vertices {
        let mut put = |x: f32| bytes.extend_from_slice(&x.to_le_bytes());
        let [x, y, z] = v.position;
        for value in [x, y, z, f32::from(v.node) / 255.0] {
            put(value);
        }
        v.normal.iter().for_each(|&c| put(c));
        for (slot, values) in packing.brdf(v).iter().enumerate() {
            let three = packing == ObjectImposterPacking::Halo4 && slot < 2;
            values[..if three { 3 } else { 4 }].iter().for_each(|&c| put(c));
        }
    }
    bytes
}

/// The mode 20 reference an imposter draws at for its alpha
/// (`rasterizer_stipple_set_fade_byte(255 − byte, 160, 1)`: `0xA0 | α >>
/// 4`, the byte `α × 255` truncated). A pixel is kept where the reference's
/// low nibble is at most its stipple value: a whole imposter (byte 255)
/// passes everywhere.
pub fn imposter_reference(alpha: f32) -> u32 {
    IMPOSTER_STENCIL_REFERENCE | (u32::from(255 - fade_byte(alpha)) >> 4)
}

/// The state the object imposters draw in: back faces culled, depth
/// tested and written, stencil mode 20 (the stipple; its write mask still
/// stamps bits 4–7 with 0xA, so bit 7 marks the composite as mode 9's
/// does), both targets written.
pub fn object_imposter_state() -> PassState {
    PassState {
        depth_write: true,
        cull: CullKey::BACK,
        stencil: h4_stencil_mode(20),
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8, wgpu::ColorWrites::ALL.bits() as u8, 0, 0],
        ..PassState::default()
    }
}

/// The fade of every model instance of the object bounded by `object` (its
/// alpha the model's of `compute_lod_and_alpha` at the throttle's `object
/// fade modifier` `s`, over the LOD distance of that sphere: `max(0, d −
/// radius)` times the view's collection LOD, [`DistanceFade::SphereLod`]):
/// past the imposter render distance when `imposter` (the imposter is
/// drawn), else from begin to disappear; never for policy `always` with an
/// imposter.
pub fn model_fade(lod: &Halo4ModelLod, object: BoundingSphere, imposter: bool, s: f32) -> FadeRange {
    let swaps = imposter && lod.has_imposter && lod.policy != Halo4ImposterPolicy::Never;
    let fade = |distance: DistanceFade| FadeRange { distance: Some(distance), root: Some(object), ..FadeRange::default() };
    let linear = |begin: f32, disappear: f32| fade(DistanceFade::SphereLod { begin, disappear });
    if swaps && lod.policy == Halo4ImposterPolicy::Always {
        // `d ≥ disappear` everywhere: the model is never drawn.
        return fade(DistanceFade::Linear { begin: -1.0, disappear: 0.0 });
    }
    if swaps {
        // fade(dd, imposter render, 1, 2, s): end = D·s, w = min(end, 2) + ε,
        // 0 from end; past begin·s the model is 0 whatever the fade.
        let end = lod.imposter_render * s;
        let w = end.min(2.0) + EPSILON;
        let begin = lod.begin_fade * s;
        if begin < end {
            let cut = begin.max(0.0);
            return linear(cut.min(end - w).min(cut - 1e-3), cut);
        }
        return linear(end - w, end);
    }
    // fade(dd, disappear, (D − B)/D, D − B, s): end = D·s, w = min((D − B)·s, D − B) + ε.
    let end = lod.disappear * s;
    let band = lod.disappear - lod.begin_fade;
    let w = (band * s).min(band) + EPSILON;
    linear(end - w, end)
}

/// An `impo`'s geometry as the imposter draws it: one record list, and per
/// region per permutation the index span of its mesh's part 0 (`None`
/// where the permutation has no mesh).
#[derive(Debug, Clone)]
pub struct ImposterGeometry {
    pub vertices: Arc<[u8]>,
    pub indices: Arc<[u32]>,
    pub spans: Vec<Vec<Option<(u32, u32)>>>,
    /// Per `impo` mesh, its part 0's span (Reach indexes the imposter's
    /// meshes by its render model's mesh index: `render_objects_reach::imposters`).
    pub mesh_spans: Vec<Option<(u32, u32)>>,
    pub bounds: Aabb,
    /// At most one node map: `vs_render_rigid_imposter`.
    pub rigid: bool,
    /// `brightness adjustment` + 1.
    pub brightness: f32,
}

fn color(element: &blam_tags::TagStruct<'_>, name: &str) -> [f32; 3] {
    match element.field(name).and_then(|f| f.value()) {
        Some(TagFieldData::RealRgbColor(c)) => [c.red, c.green, c.blue],
        _ => [0.0; 3],
    }
}

fn argb(element: &blam_tags::TagStruct<'_>, name: &str) -> [f32; 4] {
    match element.field(name).and_then(|f| f.value()) {
        Some(TagFieldData::RealArgbColor(c)) => [c.red, c.green, c.blue, c.alpha],
        _ => [0.0; 4],
    }
}

/// `impo`'s geometry (module doc): each mesh's vertices with its `raw
/// imposter data`, each permutation's mesh's part 0. Why not when no
/// permutation has a mesh with vertices and indices (the postprocess's
/// "all vertex or index buffers … are empty").
#[cfg(any(test, feature = "test-support"))]
pub fn read_imposter_geometry(impo: &TagFile) -> Result<ImposterGeometry, String> {
    read_imposter_geometry_for(impo, ObjectImposterPacking::Halo4)
}

/// `read_imposter_geometry` in `packing`'s records.
pub fn read_imposter_geometry_for(impo: &TagFile, packing: ObjectImposterPacking) -> Result<ImposterGeometry, String> {
    let root = impo.root();
    let meshes = blam_tags::render_model::extract_render_geometry_meshes_at(&root, "geometry").map_err(|error| error.to_string())?;
    let raw = blam_sim::tag_files::tag_fields::elements_at(root, "geometry/per mesh temporary");
    let mut records: Vec<ObjectImposterVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    // Per mesh: its part 0's span in `indices`.
    let mut mesh_spans: Vec<Option<(u32, u32)>> = Vec::with_capacity(meshes.len());
    let mut bounds = Aabb::EMPTY;
    for (index, mesh) in meshes.iter().enumerate() {
        let part = mesh.parts.first();
        let brdf = raw.get(index).map(|m| elements(*m, "raw imposter data")).unwrap_or_default();
        let (Some(part), false) = (part, mesh.vertices.is_empty()) else {
            mesh_spans.push(None);
            continue;
        };
        let base = records.len() as u32;
        for (v, vertex) in mesh.vertices.iter().enumerate() {
            let position = [vertex.position.x, vertex.position.y, vertex.position.z];
            bounds = bounds.union(Aabb { min: position, max: position });
            let mut record = ObjectImposterVertex { position, node: vertex.node_indices[0], normal: [vertex.normal.i, vertex.normal.j, vertex.normal.k], ..ObjectImposterVertex::default() };
            if let Some(b) = brdf.get(v) {
                record.diffuse = color(b, "diffuse");
                record.ambient = color(b, "ambient");
                record.specular = color(b, "specular");
                record.shininess = b.read_real("shininess").unwrap_or(0.0);
                record.change_diffuse = argb(b, "change color tint of diffuse");
                record.change_specular = argb(b, "change color tint of specular");
            }
            records.push(record);
        }
        let start = indices.len() as u32;
        let range = (part.index_start as usize).min(mesh.indices.len())..((part.index_start + part.index_count) as usize).min(mesh.indices.len());
        let count = mesh.vertices.len() as u32;
        for triangle in mesh.indices[range].as_chunks::<3>().0 {
            if triangle.iter().all(|&i| i < count) && triangle[0] != triangle[1] && triangle[1] != triangle[2] && triangle[0] != triangle[2] {
                indices.extend(triangle.iter().map(|&i| base + i));
            }
        }
        let added = indices.len() as u32 - start;
        mesh_spans.push((added > 0).then_some((start, added)));
    }
    let spans: Vec<Vec<Option<(u32, u32)>>> = region_meshes(impo)
        .into_iter()
        .map(|permutations| {
            permutations
                .into_iter()
                .map(|(mesh, count)| if count > 0 { usize::try_from(mesh).ok().and_then(|m| mesh_spans.get(m).copied().flatten()) } else { None })
                .collect()
        })
        .collect();
    if !spans.iter().flatten().any(Option::is_some) {
        return Err("all vertex or index buffers are empty".to_owned());
    }
    Ok(ImposterGeometry {
        vertices: Arc::from(object_imposter_vertices_for(&records, packing)),
        indices: Arc::from(indices),
        spans,
        mesh_spans,
        bounds,
        rigid: elements(root, "node maps").len() <= 1,
        brightness: root.read_real("brightness adjustment").unwrap_or(0.0) + 1.0,
    })
}

/// One object's imposter material: the pass, its brightness, change
/// colours and node rule, the lighting of its object's draws, and its
/// stipple reference (set per view).
pub struct H4ObjectImposterMaterial {
    pass: PassRef,
    interface: Arc<WgpuInterface>,
    stages: Arc<[ShaderStage]>,
    brightness: f32,
    rigid: bool,
    change_colors: [[f32; 3]; 4],
    lighting: Arc<dyn H4LevelGlobals>,
    reference: Arc<AtomicU32>,
}

impl H4ObjectImposterMaterial {
    fn value(&self, name: &str, view: &View, instance: Option<&Instance>, count: usize) -> Option<MemberValue> {
        let floats = |v: [f32; 4]| Some(MemberValue::Value(Gen3Value::Floats(v)));
        match name {
            "vs_view_view_projection_matrix" => {
                let vp = view.view_projection();
                return Some(MemberValue::Matrix(std::array::from_fn(|i| vp[i / 4][i % 4])));
            }
            "vs_view_camera_position" | "ps_camera_position" => {
                let [x, y, z] = view.position;
                return floats([x, y, z, 0.0]);
            }
            "vs_view_camera_backward" => {
                let [x, y, z] = view.forward;
                return floats([-x, -y, -z, 0.0]);
            }
            "vs_mesh_position_compression_scale" => return floats([1.0, 1.0, 1.0, 0.0]),
            "vs_mesh_position_compression_offset" => return floats([0.0; 4]),
            "vs_model_skinning_matrices" => return Some(MemberValue::Value(Gen3Value::FloatArray(node_rows(count, &[], instance.map(|i| &i.transform))))),
            "vs_render_rigid_imposter" => return Some(MemberValue::Value(Gen3Value::Integer(i32::from(self.rigid)))),
            "ps_material_object_parameters" => return Some(MemberValue::Value(Gen3Value::FloatArray(self.change_colors.iter().map(|c| [c[0], c[1], c[2], 1.0]).collect()))),
            name if name.contains("imposter_adjustment_constants") => return floats([self.brightness, 0.0, 0.0, 0.0]),
            _ => {}
        }
        self.lighting.global(name, view, instance).or_else(|| h4_frame_value(name)).map(MemberValue::Value)
    }
}

impl MaterialPasses for H4ObjectImposterMaterial {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == H4_OBJECT_IMPOSTER).then(|| self.pass.clone())
    }

    fn merges_instances(&self, entry: EntryName) -> bool {
        let _ = entry;
        false
    }

    /// The level's textures where it has them (the shadow mask), white for
    /// the rest (`k_ps_texture_vmf_diffuse`, `k_ps_texture_cloud`).
    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        let _ = entry;
        let instance = draw.scene.instances.get(draw.instance as usize);
        let mut bindings: Vec<_> = self.interface.textures.iter().collect();
        bindings.sort_by_key(|binding| binding.binding);
        let textures = bindings.iter().map(|binding| self.lighting.texture(&binding.name, instance).unwrap_or_else(|| constant_texture(binding.kind, [255; 4]))).collect();
        share_slot_samplers(&bindings, textures)
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let _ = entry;
        let Some(block) = self.interface.block.as_ref() else { return Vec::new() };
        let instance = draw.scene.instance_now(draw.instance);
        let mut bytes = vec![0u8; block.size as usize];
        for member in &block.members {
            if let Some(value) = self.value(&member.name, draw.view, instance.as_deref(), member.count as usize) {
                write_member(&mut bytes, member, &value);
            }
        }
        bytes
    }

    fn stencil_reference(&self, entry: EntryName) -> Option<u32> {
        (entry == H4_OBJECT_IMPOSTER).then(|| self.reference.load(Ordering::Relaxed))
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.stages.iter().find(|stage| stage.id() == id).cloned()
    }
}

/// Explicit 116's `technique` on its `object_imposter` pass, translated and
/// patched, on the object imposter layout in the imposter state; the
/// vertex stage's path (so a gate can name the file).
pub fn h4_object_imposter_pass(shaders: &mut H4Shaders, source: &TagSource, technique: &str) -> Result<(PassRef, Arc<WgpuInterface>, Vec<ShaderStage>, String), String> {
    let layout = object_imposter_layout_for(ObjectImposterPacking::of(source.game()))?;
    let reader = crate::host::loader(shaders.host(), source);
    let vertex_path = h4_explicit_path(&reader, OBJECT_IMPOSTER_EXPLICIT, ExplicitStage::Vertex)?;
    let pixel_path = h4_explicit_path(&reader, OBJECT_IMPOSTER_EXPLICIT, ExplicitStage::Pixel)?;
    let (stages, vertex, fragment, interface) =
        translated_pass(shaders, &vertex_path, &pixel_path, technique, (OBJECT_IMPOSTER_PASS, OBJECT_IMPOSTER_PASS), &[], &|_| 0, "halo4 object imposter")?;
    let pass = PassRef { vertex, fragment: Some(fragment), layout: layout.id(), interface: Some(interface.clone()), state: object_imposter_state() };
    Ok((pass, interface, stages, vertex_path))
}

/// One object with an imposter drawn.
#[derive(Debug, Clone)]
pub struct H4ObjectImposterEntry {
    /// `Halo3LevelObjects::objects` index.
    pub object: u32,
    /// The imposter's scene instance.
    pub scene: u32,
    /// The model's scene instances.
    pub model_instances: Vec<u32>,
    /// The object's own bounding sphere (the LOD distance's).
    pub sphere: BoundingSphere,
    pub lod: Halo4ModelLod,
    /// The throttle's `object fade modifier` (`compute_lod_and_alpha`'s `s`).
    pub object_fade: f32,
    /// The object's own cluster (its model instances'), the walk's gate
    /// until the partition is linked ([`H4ObjectImposters::link_partition`]).
    pub cluster: Option<(u8, u16)>,
    reference: Arc<AtomicU32>,
}

impl H4ObjectImposterEntry {
    /// The model's and the imposter's alpha from `view`: the LOD distance
    /// at the view's collection LOD (`collection_lod_scale`), the
    /// throttle's object fade modifier.
    pub fn alphas(&self, view: &View) -> (f32, f32) {
        let scale = blam_sim::visibility::visibility_collection::collection_lod_scale(view);
        self.lod.alphas(halo4_lod_distance(self.sphere.center, self.sphere.radius, view.position, scale), self.object_fade)
    }

    /// Its stipple reference now.
    #[cfg(test)]
    pub fn reference(&self) -> u32 {
        self.reference.load(Ordering::Relaxed)
    }
}

/// The level's object imposters, chosen per view.
#[derive(Debug, Clone, Default)]
pub struct H4ObjectImposters {
    pub entries: Vec<H4ObjectImposterEntry>,
    /// Per entry, the clusters whose object partition lists its model (its
    /// own cluster first), set at the first walk ([`Self::link_partition`]).
    pub listed: OnceLock<Vec<Vec<(u8, u16)>>>,
    /// The level's hidden objects, whose imposters do not draw.
    pub hidden: HiddenObjects,
}

impl H4ObjectImposters {
    /// Each imposter given the clusters `partition` (the level's object
    /// partition, `LevelWalk::objects`) lists its model instances in, after
    /// its own: the clusters through which the game's collection reaches the
    /// object (module doc). Once: the still scene's objects do not move.
    pub fn link_partition(&self, partition: &ObjectPartition) {
        self.listed.get_or_init(|| {
            let mut by_instance: HashMap<u32, Vec<(u8, u16)>> = HashMap::new();
            for (&key, instances) in &partition.clusters {
                for &i in instances {
                    by_instance.entry(i).or_default().push(key);
                }
            }
            self.entries
                .iter()
                .map(|entry| {
                    let mut listed: Vec<(u8, u16)> = entry.cluster.into_iter().collect();
                    for key in entry.model_instances.iter().flat_map(|i| by_instance.get(i).into_iter().flatten()) {
                        if !listed.contains(key) {
                            listed.push(*key);
                        }
                    }
                    listed
                })
                .collect()
        });
    }

    /// Whether a walk that reached `clusters` (`None`: every cluster)
    /// reaches entry `index`'s object: any of its listed clusters
    /// ([`Self::link_partition`]; its own cluster before), by Reach's
    /// [`imposter_reached`] (an object listed nowhere follows any walk that
    /// reached something).
    pub fn reached(&self, index: usize, clusters: Option<&[(u8, u16)]>) -> bool {
        let Some(entry) = self.entries.get(index) else { return false };
        match self.listed.get().and_then(|listed| listed.get(index)).filter(|listed| !listed.is_empty()) {
            Some(listed) => listed.iter().any(|&cluster| imposter_reached(clusters, Some(cluster))),
            None => imposter_reached(clusters, entry.cluster),
        }
    }

    /// The imposters `view` draws whatever the walk (nonzero imposter byte,
    /// in the frustum), each with its alpha; their references set for the frame.
    pub fn visible(&self, view: &View) -> Vec<(u32, f32)> {
        self.visible_in(view, None)
    }

    /// [`Self::visible`] for a view whose portal walk reached `clusters`
    /// (`None`: every cluster): an object the walk does not reach draws
    /// neither its model nor its imposter (module doc), nor does a hidden
    /// one.
    pub fn visible_in(&self, view: &View, clusters: Option<&[(u8, u16)]>) -> Vec<(u32, f32)> {
        let frustum = view.frustum();
        let hidden = self.hidden.current();
        let mut out = Vec::new();
        for (index, entry) in self.entries.iter().enumerate() {
            if hidden.contains(&entry.object) {
                continue;
            }
            let (_, imposter) = entry.alphas(view);
            entry.reference.store(imposter_reference(imposter), Ordering::Relaxed);
            // H2AMP Tag Test 0x1408F0AE0 gates the player-view draw on the
            // packed byte (+279 in render info). Mode 20 would otherwise
            // still pass pattern level 15 at a byte of zero.
            if fade_byte(imposter) != 0 && self.reached(index, clusters) && sphere_test(&frustum, &entry.sphere) != SphereTest::Outside {
                out.push((entry.scene, imposter));
            }
        }
        out
    }

    /// `view`'s stage (into the albedo and the normal, depth tested) for a
    /// view whose walk reached `clusters` (`None`: every cluster), none when
    /// no imposter shows.
    pub fn stage_in(&self, view: &View, clusters: Option<&[(u8, u16)]>) -> Option<StageDesc> {
        let visible = self.visible_in(view, clusters);
        (!visible.is_empty()).then(|| object_imposter_stage(view, visible.into_iter().map(|(i, _)| (i, 1.0)).collect()))
    }

    /// Built imposters on the private preload frame. A stencil reference
    /// is draw data, not a pipeline variant: do not write the live refs.
    pub(crate) fn preload_stage(&self, view: &View) -> Option<StageDesc> {
        let visible: Vec<_> = self.entries.iter().map(|entry| (entry.scene, 1.0)).collect();
        (!visible.is_empty()).then(|| object_imposter_stage(view, visible))
    }
}

/// The object imposter stage from `view` over `visible`.
pub fn object_imposter_stage(view: &View, visible: Vec<(u32, f32)>) -> StageDesc {
    StageDesc {
        name: OBJECT_IMPOSTER_STAGE,
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![ALBEDO_TARGET, NORMAL_TARGET], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: IMPOSTER_SELECT, pass: PassFilter::All },
        entry: H4_OBJECT_IMPOSTER,
        stencil_reference: IMPOSTER_STENCIL_REFERENCE,
        view: Some(Arc::new(StageView { view: *view, visible: Some(VisibleSet { instances: visible, objects: Vec::new() }), viewport: None })),
        ..StageDesc::default()
    }
}

/// What [`h4_object_imposters_layer`] made.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct H4ObjectImpostersBuilt {
    /// Objects whose model names an imposter, those drawn with one, and
    /// those whose imposter the postprocess cleared or did not load.
    pub named: usize,
    pub drawn: usize,
    pub cleared: usize,
    /// Model instances given the Halo 4 fade.
    pub faded: usize,
}

/// One object of the level as the layer reads it.
#[derive(Debug, Clone)]
pub struct H4ObjectToImpose {
    /// `Halo3LevelObjects::objects` index.
    pub object: u32,
    /// Its own bounding sphere, which its model and its imposter fade by.
    pub sphere: BoundingSphere,
    /// Its object definition (group name, path) and render model path.
    pub definition: Option<(String, String)>,
    pub render_model: String,
    /// Each render-model region's chosen permutation index (`None`: not
    /// drawn).
    pub permutations: Vec<Option<usize>>,
    pub change_colors: [[f32; 3]; 4],
    pub pick: PickId,
    /// Its probe (`InstanceLighting::Probe`).
    pub light: u32,
}

/// The four-character group of a Halo 4 object definition's group name
/// (Halo 4's `object_type_definitions`, `blam_sim::objects::object_types`).
fn object_group_tag(group: &str) -> Option<[u8; 4]> {
    blam_sim::objects::object_types::object_group_tag(blam_tags::game::GameId::Halo4, group)
}

type MadePass = Result<(PassRef, Arc<WgpuInterface>, Arc<[ShaderStage]>), String>;

/// Every object of `objects` whose `.model` keeps its imposter after the
/// postprocess: an imposter instance (its own mesh and material, tagged as
/// the instance imposters, a RIG bit, so only its stage draws it), and the
/// Halo 4 fade on its model's instances (`model_instances` by pick). An
/// object whose imposter does not draw takes the no-imposter fade.
#[allow(clippy::too_many_arguments, reason = "the call takes each of these as the engine does")]
pub fn h4_object_imposters_layer(
    scene: &mut Scene,
    objects: &[H4ObjectToImpose],
    model_instances: &HashMap<PickId, Vec<u32>>,
    source: &TagSource,
    shaders: &mut H4Shaders,
    lighting: &Arc<dyn H4LevelGlobals>,
    object_fade: f32,
    notes: &mut Vec<String>,
) -> (H4ObjectImposters, H4ObjectImpostersBuilt) {
    let mut built = H4ObjectImpostersBuilt::default();
    let mut out = H4ObjectImposters::default();
    let reader = crate::host::loader(shaders.host(), source);
    let packing = ObjectImposterPacking::of(source.game());
    let layout = match object_imposter_layout_for(packing) {
        Ok(layout) => Some(layout),
        Err(why) => {
            notes.push(format!("object imposters left out: {why}"));
            None
        }
    };
    let mut pass: Option<MadePass> = None;
    // Per `.model`: its LOD and its imposter's geometry (or why none).
    let mut models: HashMap<String, (Halo4ModelLod, Option<Arc<ImposterGeometry>>)> = HashMap::new();
    for object in objects {
        let Some(instances) = model_instances.get(&object.pick).filter(|i| !i.is_empty()) else { continue };
        let Some((group, path)) = &object.definition else { continue };
        let Some(group_tag) = object_group_tag(group) else { continue };
        // `model` is the embedded object struct's (`scenery` → `object`), not
        // the root's: Halo 4's definitions nest it (`object_struct`, as
        // `halo3_level_objects` reads it).
        let Some(model_path) = reader
            .load(path, group, group_tag)
            .ok()
            .and_then(|tag| object_struct(tag.root(), 0).and_then(|object| object.read_tag_ref_with_group("model")).map(|(_, p)| p.trim().to_owned()))
            .filter(|p| !p.is_empty())
        else {
            continue;
        };
        let (lod, geometry) = models
            .entry(model_path.clone())
            .or_insert_with(|| {
                let Ok(model) = reader.load(&model_path, "model", *b"hlmt") else { return (Halo4ModelLod::postprocess(&Halo4ModelLodFields::default(), 0.0, false, Halo4ImposterPolicy::Default), None) };
                let render = reader.load(&object.render_model, "render_model", *b"mode").ok();
                let read = read_model_lod(&model, render.as_deref());
                let geometry = read.imposter.as_ref().and_then(|impo_path| {
                    let impo = reader.load(impo_path, "imposter_model", *b"impo").map_err(|e| notes.push(format!("{model_path}: imposter {impo_path}: {e}"))).ok()?;
                    let matches = render.as_ref().is_some_and(|render| impo_matches(&region_meshes(render), &region_meshes(&impo)));
                    if !matches {
                        notes.push(format!("{model_path}: imposter {impo_path} is out of step with its render model (cleared)"));
                        return None;
                    }
                    read_imposter_geometry_for(&impo, packing).map_err(|e| notes.push(format!("{model_path}: imposter {impo_path}: {e} (cleared)"))).ok().map(Arc::new)
                });
                (Halo4ModelLod::postprocess(&read.fields, read.radius, geometry.is_some(), read.policy), geometry)
            })
            .clone();
        let names_one = reader.load(&model_path, "model", *b"hlmt").ok().is_some_and(|m| m.root().read_tag_ref_with_group("imposter model").is_some_and(|(_, p)| !p.trim().is_empty()));
        built.named += usize::from(names_one);
        built.cleared += usize::from(names_one && geometry.is_none());
        // The imposter, when its geometry and pass are there.
        let mut drawn = false;
        if let (Some(geometry), Some(layout)) = (&geometry, &layout) {
            let made = pass.get_or_insert_with(|| h4_object_imposter_pass(shaders, source, "_default").map(|(pass, interface, stages, _)| (pass, interface, Arc::from(stages))));
            match made {
                Ok((pass, interface, stages)) => {
                    let parts: Vec<(u32, u32)> = geometry.spans.iter().zip(&object.permutations).filter_map(|(spans, chosen)| chosen.and_then(|c| spans.get(c).copied().flatten())).collect();
                    let first = scene.instances[instances[0] as usize].clone();
                    if !parts.is_empty() {
                        let reference = Arc::new(AtomicU32::new(IMPOSTER_STENCIL_REFERENCE));
                        let material = MaterialId(scene.materials.len() as u32);
                        scene.materials.push(MaterialEntry {
                            passes: Arc::new(H4ObjectImposterMaterial {
                                pass: pass.clone(),
                                interface: Arc::clone(interface),
                                stages: Arc::clone(stages),
                                brightness: geometry.brightness,
                                rigid: geometry.rigid,
                                change_colors: object.change_colors,
                                lighting: Arc::clone(lighting),
                                reference: reference.clone(),
                            }),
                        });
                        let mesh = MeshId(scene.meshes.len() as u32);
                        scene.meshes.push(MeshEntry {
                            desc: MeshDesc {
                                layout: layout.clone(),
                                vertices: Arc::clone(&geometry.vertices),
                                indices: Arc::clone(&geometry.indices),
                                parts: parts.into_iter().map(|(index_start, index_count)| MeshPart { index_start, index_count, material, kind: PartKind::Opaque, sort: None }).collect(),
                                streams: Vec::new(),
                                bounds: geometry.bounds,
                            },
                        });
                        let at = scene.instances.len() as u32;
                        scene.instances.push(Instance {
                            mesh,
                            transform: first.transform,
                            lighting: InstanceLighting::Probe(object.light),
                            cubemap: None,
                            fade: FadeRange::default(),
                            cluster: first.cluster,
                            tags: IMPOSTER_TAGS,
                            pick: object.pick,
                        });
                        out.entries.push(H4ObjectImposterEntry { object: object.object, scene: at, model_instances: instances.clone(), sphere: object.sphere, lod, object_fade, cluster: first.cluster, reference });
                        drawn = true;
                        built.drawn += 1;
                    }
                }
                Err(why) => {
                    if !why.is_empty() {
                        notes.push(format!("object imposters (explicit {OBJECT_IMPOSTER_EXPLICIT}): {why}"));
                        why.clear();
                    }
                }
            }
        }
        for &i in instances {
            if let Some(instance) = scene.instances.get_mut(i as usize) {
                instance.fade = model_fade(&lod, object.sphere, drawn, object_fade);
                built.faded += 1;
            }
        }
    }
    (out, built)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::render::render_visibility_publish::HidingProbe;

    fn lod(imposter: bool, policy: Halo4ImposterPolicy) -> Halo4ModelLod {
        // R 0.5: begin 40, disappear 50, imposter render 12.5.
        Halo4ModelLod::postprocess(&Halo4ModelLodFields::default(), 0.5, imposter, policy)
    }

    /// A view at `eye` looking down +x.
    fn view_at(eye: [f32; 3]) -> View {
        blam_sim::camera::flying_camera::FlyingCamera { position: blam_tags::math::RealPoint3d { x: eye[0], y: eye[1], z: eye[2] }, yaw: 0.0, pitch: 0.0, fov_y: 1.2, speed: 1.0 }.view([640, 360])
    }

    /// The records lie as the attributes say (position, node in `w`, then
    /// the BRDF bytes as UNORM reads them: square roots the vertex stage
    /// squares back, the shininess ÷ 100, the tints alpha first); the
    /// control: the tag's colour and shininess themselves are not what is
    /// stored.
    #[test]
    fn imposter_records_follow_the_vertex() {
        let v = ObjectImposterVertex {
            position: [1.0, 2.0, 3.0],
            node: 51,
            normal: [0.0, 0.0, 1.0],
            diffuse: [0.25, 0.04, 0.0],
            ambient: [0.01, 0.0, 0.0],
            specular: [0.09, 0.0, 0.0],
            shininess: 50.0,
            change_diffuse: [0.16, 0.0, 0.0, 1.0],
            change_specular: [0.0; 4],
        };
        let near = |a: f32, b: f32| (a - b).abs() < 1.0 / 255.0;
        for packing in [ObjectImposterPacking::Halo4, ObjectImposterPacking::Halo2Amp] {
            let bytes = object_imposter_vertices_for(&[v], packing);
            assert_eq!(bytes.len(), packing.stride() as usize);
            let f = |at: u32| f32::from_le_bytes(bytes[at as usize..at as usize + 4].try_into().unwrap());
            let at = |semantic: &str| packing.attributes().iter().find(|a| a.0 == semantic).unwrap().2;
            assert_eq!((f(0), f(4), f(8)), (1.0, 2.0, 3.0));
            assert!((f(12) * 255.0 - 51.0).abs() < 1e-3, "the node in w");
            assert_eq!(f(at("NORMAL0") + 8), 1.0);
            // Every value is a byte ÷ 255.
            for k in (at("TEXCOORD1")..packing.stride()).step_by(4) {
                assert!((f(k) * 255.0 - (f(k) * 255.0).round()).abs() < 1e-3, "{packing:?} +{k}: {}", f(k));
            }
            let d = at("TEXCOORD1");
            let s = at("TEXCOORD3");
            let c = at("TEXCOORD4");
            match packing {
                ObjectImposterPacking::Halo4 => {
                    assert!(near(f(d), 0.5) && near(f(d + 4), 0.2) && f(d + 8) == 0.0, "√diffuse (r, g, b)");
                    assert!(near(f(s), 0.3) && near(f(s + 12), 0.5), "√specular, shininess ÷ 100");
                    assert!(near(f(c), 1.0) && near(f(c + 4), 0.4), "tints alpha first");
                }
                ObjectImposterPacking::Halo2Amp => {
                    assert!(f(d) == 0.0 && near(f(d + 8), 0.2) && near(f(d + 12), 0.5), "√diffuse (0, b, g, r)");
                    assert!(near(f(s), 0.5) && near(f(s + 12), 0.3), "shininess ÷ 100, √specular reversed");
                    assert!(near(f(c + 12), 1.0) && near(f(c + 8), 0.4), "tints reversed: (b, g, r, a)");
                }
            }
            assert_ne!(f(d), 0.25, "the control: not stored as is");
            assert!(object_imposter_layout_for(packing).is_ok(), "every semantic has a location");
            for &(_, format, offset) in packing.attributes() {
                let size = if matches!(format, VertexFormat::Float32x3) { 12 } else { 16 };
                assert!(offset + size <= packing.stride(), "every attribute ends inside the record");
            }
        }
    }

    /// What each game's vertex stage makes of its own packing is the same
    /// lit material: Halo 4 squares `.rgb`, H2AMP squares `.abgr` (and
    /// `.agb` for the specular, whose green and blue cross as in the game)
    /// and reads the shininess from `.r`. The control: H2AMP's swizzle over
    /// Halo 4's records (the bug: the plasma grenade's imposter drew red)
    /// is not the material.
    #[test]
    fn h2amp_swizzle_undoes_its_packing() {
        let v = ObjectImposterVertex {
            diffuse: [0.36, 0.09, 0.01],
            ambient: [0.04, 0.16, 0.25],
            specular: [0.49, 0.0, 0.81],
            shininess: 64.0,
            change_diffuse: [0.25, 0.5, 0.0, 1.0],
            ..ObjectImposterVertex::default()
        };
        let sq = |x: f32| x * x;
        // Halo 4's DX11 stage over its record.
        let h4 = ObjectImposterPacking::Halo4.brdf(&v);
        let h4_diffuse = [sq(h4[0][0]), sq(h4[0][1]), sq(h4[0][2])];
        let h4_specular = [sq(h4[2][0]), sq(h4[2][1]), sq(h4[2][2])];
        let h4_change = h4[3].map(sq);
        // H2AMP's: `.abgr` (`.agb`, `.r`).
        let h2a_stage = |r: [[f32; 4]; 5]| {
            let abgr = |x: [f32; 4]| [x[3], x[2], x[1], x[0]].map(sq);
            let diffuse = abgr(r[0]);
            ([diffuse[0], diffuse[1], diffuse[2]], [sq(r[2][3]), sq(r[2][1]), sq(r[2][2])], r[2][0], abgr(r[3]))
        };
        let (diffuse, specular, shininess, change) = h2a_stage(ObjectImposterPacking::Halo2Amp.brdf(&v));
        let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6);
        assert!(close(&diffuse, &h4_diffuse), "{diffuse:?} vs {h4_diffuse:?}");
        assert!(close(&change, &h4_change), "{change:?} vs {h4_change:?}");
        assert!((shininess - h4[2][3]).abs() < 1e-6 && (shininess * 100.0 - 64.0).abs() < 0.5);
        // The specular's green and blue cross in H2AMP's stage.
        assert!(close(&specular, &[h4_specular[0], h4_specular[2], h4_specular[1]]), "{specular:?} vs {h4_specular:?}");
        assert!(h4_diffuse[0] > 0.35 && h4_diffuse[2] < 0.02, "the diffuse is the tag's (squared back)");
        // The control: H2AMP's stage over Halo 4's records (its old upload).
        let (wrong, ..) = h2a_stage(h4);
        assert!(!close(&wrong, &h4_diffuse), "{wrong:?}");
    }

    /// The reference keeps the complement of the model's stipple: whole at
    /// alpha 1 (nibble 0: passes over any pattern value), nothing kept but
    /// the top value at alpha 0's edge (nibble 15), bit 7 always stamped.
    #[test]
    fn imposter_references_complement_the_model() {
        assert_eq!(imposter_reference(1.0), 0xA0);
        assert_eq!(imposter_reference(0.0), 0xAF);
        assert_eq!(imposter_reference(0.5), 0xA0 | ((255 - 127) >> 4));
        let mode = h4_stencil_mode(20).state();
        assert_eq!((mode.read_mask, mode.write_mask), (0x0F, 0xF0));
        assert_eq!(object_imposter_state().stencil, h4_stencil_mode(20));
        assert_ne!(object_imposter_state().stencil, h4_stencil_mode(9), "the control: not the instance imposters' whole stamp");
    }

    /// The model instance's fade is the model alpha of `compute_lod_and_alpha`
    /// at every LOD distance (with an imposter drawn: gone past the imposter
    /// render distance; without: begin to disappear), under the throttle's
    /// object fade modifier (1 and the DLC throttle's 1.1), the LOD distance
    /// being the distance less the radius times the view's collection LOD
    /// (1.2/0.86 at this 1.2-radian view). The sphere is the object's, so a
    /// model of several instances keeps one byte, which its imposter
    /// complements. The controls: the Halo 3 rule from the same distances
    /// disagrees with the imposter case, and the world distance alone (no
    /// LOD scale) puts the hand-over elsewhere.
    #[test]
    fn model_fades_follow_the_alphas() {
        let radius = 0.7;
        let view = view_at([10.0, 0.0, 0.0]);
        let scale = blam_sim::visibility::visibility_collection::collection_lod_scale(&view);
        assert!((scale - 1.2 / 0.86).abs() < 1e-4);
        let sphere_at = |dd: f32| BoundingSphere { center: [dd / scale + radius + 10.0, 0.0, 0.0], radius };
        // Two meshes of the object, at either end of it.
        let meshes = [-6.0, 6.0].map(|x| BoundingSphere { center: [x, 0.0, 0.0], radius: 0.1 });
        let alpha = |l: &Halo4ModelLod, object: BoundingSphere, imposter: bool, object_fade: f32| {
            let fade = model_fade(l, object, imposter, object_fade);
            let [first, second] = meshes.map(|mesh| fade.alpha(&view, &mesh));
            assert_eq!(first, second, "every mesh measures the object");
            first
        };
        let policies = [
            (true, Halo4ImposterPolicy::Default),
            (false, Halo4ImposterPolicy::Default),
            (true, Halo4ImposterPolicy::Always),
            (true, Halo4ImposterPolicy::Never),
        ];
        for object_fade in [1.0, 1.1] {
            for (imposter, policy) in policies {
                let l = lod(imposter, policy);
                for k in 0..120 {
                    let dd = k as f32 * 0.5;
                    let want = l.alphas(dd, object_fade).0;
                    let got = alpha(&l, sphere_at(dd), true, object_fade);
                    assert!((want - got).abs() < 2e-3, "{imposter} {policy:?} ×{object_fade} at {dd}: {want} vs {got}");
                }
            }
        }
        // An imposter that does not draw leaves the model to its far fade.
        let l = lod(true, Halo4ImposterPolicy::Default);
        assert_eq!(alpha(&l, sphere_at(20.0), false, 1.0), 1.0);
        let h3 = FadeRange::halo3_object(l.begin_fade, l.disappear);
        assert_ne!(h3.alpha(&view, &sphere_at(20.0)), alpha(&l, sphere_at(20.0), true, 1.0), "the control: the Halo 3 rule keeps the model");
        // The control: just short of the imposter distance in world units
        // the LOD distance is past it, so the model is gone.
        let world = BoundingSphere { center: [l.imposter_render - 0.1 + radius + 10.0, 0.0, 0.0], radius };
        assert_eq!(alpha(&l, world, true, 1.0), 0.0, "the control: world distance alone would keep the model");
    }

    /// Objects 0's and 1's imposters, both far enough to draw.
    pub(crate) fn hiding_probe(hidden: &HiddenObjects) -> HidingProbe {
        let sphere = BoundingSphere { center: [0.0; 3], radius: 0.5 };
        let entries = [0, 1].map(|object| H4ObjectImposterEntry {
            object,
            scene: object,
            model_instances: Vec::new(),
            sphere,
            lod: lod(true, Halo4ImposterPolicy::Default),
            object_fade: 1.0,
            cluster: None,
            reference: Arc::new(AtomicU32::new(0)),
        });
        let imposters = H4ObjectImposters { entries: entries.to_vec(), hidden: hidden.clone(), ..H4ObjectImposters::default() };
        HidingProbe::new("imposters", move |_| imposters.visible(&view_at([-20.0, 0.0, 0.0])).iter().map(|&(scene, _)| scene).collect())
    }

    /// The selection draws an imposter past the imposter render distance,
    /// whole, none close (the model's) or past disappear, and a stippled one
    /// in the band; out of the frustum none (the control).
    #[test]
    fn the_selection_hands_over_in_the_band() {
        let l = lod(true, Halo4ImposterPolicy::Default);
        let sphere = BoundingSphere { center: [0.0; 3], radius: 0.5 };
        let entry = H4ObjectImposterEntry { object: 0, scene: 7, model_instances: vec![3], sphere, lod: l, object_fade: 1.0, cluster: None, reference: Arc::new(AtomicU32::new(0)) };
        let imposters = H4ObjectImposters { entries: vec![entry], ..H4ObjectImposters::default() };
        // `dd` is the LOD distance: the world distance less the radius times
        // the collection LOD of the 1.2-radian view.
        let scale = 1.2 / blam_sim::visibility::visibility_collection::COLLECTION_FOV_DIVISOR;
        let at = |dd: f32| view_at([-(dd / scale + 0.5), 0.0, 0.0]);
        assert!(imposters.visible(&at(5.0)).is_empty(), "near: the model");
        let band_start = l.imposter_render - (2.0 + EPSILON);
        let before_first_byte = at(band_start + 0.5 * (2.0 + EPSILON) / 255.0);
        assert!(imposters.entries[0].alphas(&before_first_byte).1 > 0.0);
        assert!(imposters.stage_in(&before_first_byte, None).is_none(), "a positive alpha below one byte must not draw");
        let first_byte = at(band_start + 1.5 * (2.0 + EPSILON) / 255.0);
        assert_eq!(imposters.visible(&first_byte).len(), 1);
        assert_eq!(imposters.entries[0].reference(), 0xAF, "byte one can draw the top stipple level");
        assert_eq!(imposters.visible(&at(20.0)), vec![(7, 1.0)]);
        assert_eq!(imposters.entries[0].reference(), 0xA0);
        imposters.hidden.set(std::collections::HashSet::from([0]));
        assert!(imposters.visible(&at(20.0)).is_empty(), "a hidden object has no imposter");
        imposters.hidden.set(std::collections::HashSet::new());
        let band = imposters.visible(&at(11.6));
        assert!(band.len() == 1 && band[0].1 > 0.0 && band[0].1 < 1.0, "{band:?}");
        assert!(imposters.entries[0].reference() > 0xA0 && imposters.entries[0].reference() < 0xAF);
        assert!(imposters.visible(&at(55.0)).is_empty(), "past disappear");
        let last_band_width = l.disappear - l.begin_fade + EPSILON;
        let after_last_byte = at(l.disappear - 0.5 * last_band_width / 255.0);
        assert!(imposters.entries[0].alphas(&after_last_byte).1 > 0.0);
        assert!(imposters.visible(&after_last_byte).is_empty(), "quantized out before disappear");
        let behind = view_at([20.0 / scale + 0.5, 0.0, 0.0]);
        assert!(imposters.visible(&behind).is_empty(), "the control: out of the frustum");
        assert!(imposters.stage_in(&at(5.0), None).is_none());
        let reference = imposters.entries[0].reference();
        let preload = imposters.preload_stage(&at(5.0)).expect("preload includes the far representation");
        assert_eq!(preload.view.unwrap().visible.as_ref().unwrap().instances, [(7, 1.0)]);
        assert_eq!(imposters.entries[0].reference(), reference, "preload must not update the live stencil reference");
        assert!(imposters.stage_in(&at(20.0), None).is_some_and(|s| s.name == OBJECT_IMPOSTER_STAGE && s.targets.color == vec![ALBEDO_TARGET, NORMAL_TARGET]));
    }

    /// An object imposter follows the walk as its object does: drawn when
    /// the walk reached a cluster whose partition lists its model (the
    /// game's `collect_objects_and_lights_from_regions`, per visible
    /// cluster), not otherwise. The object stands in cluster (0, 3) and
    /// straddles into (0, 5), whose partition lists its model instance 3
    /// too. The controls: every cluster (`None`, the old rule) draws it;
    /// before the partition is linked only its own cluster reaches it; a
    /// lost walk (no cluster) draws none; another object's listing does not
    /// lend it a cluster.
    #[test]
    fn object_imposters_follow_the_walks_clusters() {
        let l = lod(true, Halo4ImposterPolicy::Default);
        let sphere = BoundingSphere { center: [0.0; 3], radius: 0.5 };
        let entry = |scene, model| H4ObjectImposterEntry { object: 0, scene, model_instances: vec![model], sphere, lod: l, object_fade: 1.0, cluster: Some((0, 3)), reference: Arc::new(AtomicU32::new(0)) };
        let imposters = H4ObjectImposters { entries: vec![entry(7, 3), entry(8, 4)], ..H4ObjectImposters::default() };
        let scale = 1.2 / blam_sim::visibility::visibility_collection::COLLECTION_FOV_DIVISOR;
        let far = view_at([-(20.0 / scale + 0.5), 0.0, 0.0]);
        let drawn = |clusters: Option<&[(u8, u16)]>| imposters.visible_in(&far, clusters).into_iter().map(|(i, _)| i).collect::<Vec<_>>();
        assert_eq!(drawn(None), [7, 8], "control: every cluster, the old rule");
        assert_eq!(drawn(Some(&[(0, 3)])), [7, 8], "their own cluster");
        assert!(drawn(Some(&[(0, 5)])).is_empty(), "control: unlinked, only their own cluster reaches them");
        let partition = ObjectPartition { clusters: HashMap::from([((0, 3), vec![3, 4]), ((0, 5), vec![3]), ((1, 0), vec![9])]), ..ObjectPartition::default() };
        imposters.link_partition(&partition);
        assert_eq!(imposters.listed.get().map(|l| l[0].clone()), Some(vec![(0, 3), (0, 5)]), "its own cluster first, then the partition's");
        assert_eq!(drawn(Some(&[(0, 5)])), [7], "through the cluster it straddles into; not object 8, listed in (0, 3) alone");
        assert!(drawn(Some(&[(0, 1), (1, 0)])).is_empty(), "the walk reached neither's clusters");
        assert!(drawn(Some(&[])).is_empty(), "control: a lost walk draws none");
        assert_eq!(drawn(None), [7, 8], "control: every cluster, linked");
        assert!(imposters.stage_in(&far, Some(&[(1, 0)])).is_none(), "no stage when the walk reaches none");
    }

    /// The postprocess's layout check: equal regions, permutations and mesh
    /// indices; the controls: a permutation more, a mesh index apart.
    #[test]
    fn impo_layouts_match_by_mesh_index() {
        let render = vec![vec![(0, 1), (1, 1)], vec![(2, 1)]];
        assert!(impo_matches(&render, &[vec![(0, 1), (1, 1)], vec![(2, 1)]]));
        assert!(!impo_matches(&render, &[vec![(0, 1)], vec![(2, 1)]]));
        assert!(!impo_matches(&render, &[vec![(0, 1), (3, 1)], vec![(2, 1)]]));
        assert_eq!(object_group_tag("crate"), Some(*b"bloc"));
        assert_eq!(object_group_tag("scenario"), None);
    }

}
