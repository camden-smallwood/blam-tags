//! Halo 4's screen atmosphere fog on the wgpu renderer (stage 15; 1-h4 §5):
//! `screen_atmospheric_fog`'s six techniques, by place (the source's own
//! order): 0–3 `FOG_TABLE_GENERATE(blendFunctions, mixedFog)` as (false,
//! true), (false, false), (true, true), (true, false), writing the 256² fog
//! table; 4–5 `FOG_TABLE_APPLY(lightFog)` over the picture, reading the table
//! and the depth. The constants are H4-A's `Halo4ScreenFogConstants`
//! (`submit_default_atmosphere` / `calculate_screen_fog_LUT_constants`) for
//! the view's camera:
//!
//! - table generation reads `s_atmosphere_constant_0..3` (the LUT) and
//!   `4..9` (sky, ground and ceiling: colour and thickness, then height,
//!   base, falloff end, distance bias: the source's `_sky_fog_*`,
//!   `_ground_fog_*`, `_ceiling_fog_*`);
//! - the apply reads the LUT and, with the fog light, `4..6` (the source's
//!   `_fog_light_1_*`: `s_atmosphere_constant_6.y` the distance falloff,
//!   `.z` 1/(nearby cutoff − 1)).
//!
//! The function-blended tables (techniques 2, 3) read
//! `atmosphereGroundFunction[64]` / `atmosphereSkyFunction[64]`, H4-A's
//! `Halo4Atmosphere::function_tables` (`GenerateShaderFunctionTables` M
//! `0x14090AE80`, ids 0x720000 / 0x720040): drawn when a weighted setting has
//! a function, else the plain table. The apply's blend (`render_screen_atm_fog`
//! M `0x140890280`, read by H4-A): blend mode 15, colour `ONE·src +
//! SRC_ALPHA·dst` (ADD), alpha the same, RGB written; the table pass blend
//! mode 0.
//!
//! Vertices: `s_screen_vertex` (position, texcoord, colour). The renderer
//! turns every stage's y over, so each corner's texcoord is the picture's
//! (v down) at its displayed place, and `ps_view_transform_inverse`
//! ([`view_inverse`]) takes `(position.xy as stored, stored depth, 1)` to the
//! world: the stored position is the view's clip, no turn. The table pass is not turned: its quad (`sub_1408C62C0`, M
//! `0x140890280`'s) maps (−1, 1) to uv (0, 0) and (1, −1) to (1, 1), the D3D
//! convention, so its rows stay where the source writes them.

use std::sync::{Arc, Mutex, PoisonError};

use blam_sim::sky_atm::atmosphere_fog_halo4::{Halo4FogFunctionTables, Halo4ScreenFogConstants};

use crate::render::views::render_player_view_halo4::BILINEAR_CLAMP;
use crate::render::views::render_player_view_halo4::FOG_TABLE_TARGET;
use crate::render::views::render_player_view_halo4::H4Exposure;
use crate::render::views::render_player_view_halo4::h4_level_frame_value;
use crate::render_methods::render_method_submit_halo4::{normal_axis, write_mat3};
use crate::rasterizer::rasterizer_shader_definitions_halo4::H4Shaders;
use blam_tags::math::matrix_math::Rows;
use blam_tags::math::matrix_math::rows4_inverse;
use blam_tags::math::matrix_math::rows_product;
use blam_sim::render_methods::render_method_types::Gen3Value;
use crate::rasterizer::rasterizer_shader_definitions::{ShaderStage, StageSource};
use blam_sim::render::render_view::View;
use crate::render::views::render_player_view::constant_texture;
use crate::render_methods::render_method_submit::{MemberValue, camera_matrices, write_member};
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey};
use crate::rasterizer::{PassState, SamplerState, ShaderId};
use blam_tags::math::real_math::Aabb;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::rasterizer::rasterizer_vertex_definitions::{VertexAttribute, VertexFormat, VertexLayout};
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render_methods::render_method_submit::PassRef;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_instance::DrawableTags;
use crate::render::render_stages::{PassFilter, Select, StageDesc, StageKind, StageView, TargetRef, TargetSet};

/// The table's entries (mixed, separate; each plain or function-blended)
/// and the apply's (plain, lit).
pub const FOG_TABLE_MIXED: EntryName = EntryName("halo4_fog_table_mixed");
pub const FOG_TABLE_SEPARATE: EntryName = EntryName("halo4_fog_table_separate");
pub const FOG_TABLE_MIXED_FUNCTIONS: EntryName = EntryName("halo4_fog_table_mixed_functions");
pub const FOG_TABLE_SEPARATE_FUNCTIONS: EntryName = EntryName("halo4_fog_table_separate_functions");
pub const FOG_APPLY: EntryName = EntryName("halo4_fog_apply");
pub const FOG_APPLY_LIT: EntryName = EntryName("halo4_fog_apply_lit");

/// The six passes, with their technique places (`FOG_TABLE_GENERATE(
/// blendFunctions, mixedFog)` in the source's order).
pub const FOG_PASSES: [(EntryName, usize); 6] = [
    (FOG_TABLE_MIXED, 0),
    (FOG_TABLE_SEPARATE, 1),
    (FOG_TABLE_MIXED_FUNCTIONS, 2),
    (FOG_TABLE_SEPARATE_FUNCTIONS, 3),
    (FOG_APPLY, 4),
    (FOG_APPLY_LIT, 5),
];

/// The entries one view draws for `constants`: none without fog
/// (`fog_type` −1), else its table (bit 0 separate; function-blended when
/// the view has `functions`) then its apply (bit 2 the fog light).
pub fn fog_entries(constants: &Halo4ScreenFogConstants, functions: bool) -> Option<(EntryName, EntryName)> {
    if constants.fog_type < 0 {
        return None;
    }
    let table = match (constants.fog_type & 1 != 0, functions) {
        (true, false) => FOG_TABLE_SEPARATE,
        (false, false) => FOG_TABLE_MIXED,
        (true, true) => FOG_TABLE_SEPARATE_FUNCTIONS,
        (false, true) => FOG_TABLE_MIXED_FUNCTIONS,
    };
    let apply = if constants.fog_type & 4 != 0 { FOG_APPLY_LIT } else { FOG_APPLY };
    Some((table, apply))
}

// Use the same comparison for the attachment and the vertex constant,
// including when a malformed or in-progress edit is unordered.
fn test_near_fog_depth(bias: f32) -> bool {
    bias < 0.0
}

/// H2AMP Sapien 0x140C2F2D0, tag_test 0x140888990; H4 tag_test 0x140890280.
/// Project the point |bias| along the upper corner ray. The quad has this
/// constant depth across the entire screen. `projection_bounds.x1/y1`
/// (+0x6C/+0x74) follow from the projection scale and offset, as in Ares
/// `render_camera_build_view_parameters` and `render_camera_build_projection`.
fn near_fog_projected_depth(view: &View, bias: f32) -> f32 {
    if !test_near_fog_depth(bias) {
        return 0.0;
    }
    let p = &view.projection;
    let x = (1.0 + p[2][0]) / p[0][0];
    let y = (1.0 + p[2][1]) / p[1][1];
    let d = -bias / (y * y + x * x + 1.0).sqrt();
    let clip = blam_sim::render::render_view::mat_vec(p, [d * x, d * y, -d, 1.0]);
    clip[2] / clip[3]
}

pub(crate) fn fog_stages(view: View, quad: u32, table: EntryName, apply: EntryName, distance_bias: f32) -> Vec<StageDesc> {
    let visible = crate::render::render_visibility::VisibleSet { instances: vec![(quad, 1.0)], objects: Vec::new() };
    let stage_view = Arc::new(StageView { view, visible: Some(visible), viewport: None });
    let stage = |name: &'static str, entry, target, test_depth: bool| StageDesc {
        name,
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![target], depth: test_depth.then_some(TargetRef::Depth), inputs: Vec::new() },
        depth_read_only: test_depth,
        select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All },
        entry,
        view: Some(stage_view.clone()),
        ..StageDesc::default()
    };
    vec![stage("fog table", table, FOG_TABLE_TARGET, false), stage("screen fog", apply, TargetRef::Hdr, test_near_fog_depth(distance_bias))]
}

/// Every table and apply [`fog_entries`] can pick, the apply on each
/// attachment the settings' `distance_biases` give it. For the loading pass:
/// a view whose cluster blends no fog draws none of them.
pub(crate) fn fog_preload_stages(view: View, quad: u32, distance_biases: impl IntoIterator<Item = f32>) -> Vec<StageDesc> {
    let mut stages: Vec<StageDesc> = Vec::new();
    for bias in distance_biases {
        for (table, apply) in [
            (FOG_TABLE_MIXED, FOG_APPLY),
            (FOG_TABLE_SEPARATE, FOG_APPLY_LIT),
            (FOG_TABLE_MIXED_FUNCTIONS, FOG_APPLY),
            (FOG_TABLE_SEPARATE_FUNCTIONS, FOG_APPLY_LIT),
        ] {
            for stage in fog_stages(view, quad, table, apply, bias) {
                if !stages.iter().any(|known| known.entry == stage.entry && known.targets == stage.targets) {
                    stages.push(stage);
                }
            }
        }
    }
    stages
}

/// `s_atmosphere_constant_0..9` for a pass of `table` (generation) or the
/// apply (see the module doc).
pub fn atmosphere_constants(constants: &Halo4ScreenFogConstants, table: bool) -> [[f32; 4]; 10] {
    let mut out = [[0.0; 4]; 10];
    out[..4].copy_from_slice(&constants.lut);
    if table {
        for (layer, rows) in constants.layers.iter().enumerate() {
            out[4 + layer * 2] = rows[0];
            out[5 + layer * 2] = rows[1];
        }
    } else if let Some(light) = constants.fog_light {
        out[4..7].copy_from_slice(&light);
    }
    out
}

/// The atmosphere `submit_default_atmosphere(…, 0)` leaves for a view's
/// transparents ([`crate::render::views::render_player_view_halo4::H4ViewAtmosphere`]): the apply's
/// `s_atmosphere_constant_0..6` and the fog light's enable (fog type bit 4);
/// `None` without fog (`fog_type` −1: the submit writes nothing).
pub fn view_atmosphere(constants: &Halo4ScreenFogConstants) -> Option<crate::render::views::render_player_view_halo4::H4ViewAtmosphere> {
    if constants.fog_type < 0 {
        return None;
    }
    let rows = atmosphere_constants(constants, false);
    Some(crate::render::views::render_player_view_halo4::H4ViewAtmosphere { constants: std::array::from_fn(|k| rows[k]), fog_light: constants.fog_type & 4 != 0 })
}

/// Bytes of one [`fog_layout`] vertex.
const FOG_STRIDE: u32 = 32;

/// `s_screen_vertex`: position (2), texcoord (2), colour (4).
pub fn fog_layout() -> VertexLayout {
    let at = crate::rasterizer::rasterizer_vertex_definitions::location;
    VertexLayout {
        stride: FOG_STRIDE,
        attributes: vec![
            VertexAttribute { location: at("POSITION0"), format: VertexFormat::Float32x2, offset: 0 },
            VertexAttribute { location: at("TEXCOORD0"), format: VertexFormat::Float32x2, offset: 8 },
            VertexAttribute { location: at("COLOR0"), format: VertexFormat::Float32x4, offset: 16 },
        ],
    }
}

/// The full-screen quad in [`fog_layout`], one part per material in
/// `materials`: corners at ±1, each texcoord the picture's at the corner's
/// displayed place (`v = (1 + y) / 2` once y is turned over), white.
pub fn fog_quad(materials: &[MaterialId]) -> MeshDesc {
    let corners: [[f32; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]];
    let mut bytes = Vec::with_capacity(4 * FOG_STRIDE as usize);
    for [x, y] in corners {
        for value in [x, y, (1.0 + x) / 2.0, (1.0 + y) / 2.0, 1.0, 1.0, 1.0, 1.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    let parts = materials.iter().map(|material| MeshPart { index_start: 0, index_count: 6, material: *material, kind: PartKind::Opaque, sort: None }).collect();
    MeshDesc {
        layout: fog_layout(),
        vertices: Arc::from(bytes),
        indices: Arc::from([0u32, 1, 2, 2, 1, 3].as_slice()),
        parts,
        streams: Vec::new(),
        bounds: Aabb { min: [-1.0, -1.0, 0.0], max: [1.0, 1.0, 0.0] },
    }
}

/// The view's clip inverse with the y turn folded in, its rows in order:
/// for a source that rebuilds y from a texcoord as `v · −2 + 1` (patchy
/// fog's `texcoord.zw`), whose sign the turn undoes.
pub fn view_transform_inverse(view_projection: &[[f32; 4]; 4]) -> Option<[f32; 16]> {
    let clip: Rows<4> = std::array::from_fn(|row| std::array::from_fn(|column| view_projection[column][row]));
    let turn: Rows<4> = [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let m = rows_product(rows4_inverse(&clip)?, turn);
    Some(std::array::from_fn(|i| m[i / 4][i % 4]))
}

/// `ps_view_transform_inverse` for `view`: the view's clip inverse, its
/// rows in order (the source's `mul(p, transpose(M))` reads M's rows as the
/// matrix's), with no turn. `AtmosphericFogApplyVS` hands the pixel shader
/// the quad's stored `position.xy`; every stage turns its clip y, so the
/// corner stored at y −1 draws on row 0, which holds the view's bottom
/// (clip y −1; the top of the view is on the last row), and the depth read
/// at its texcoord (v 0) is that row's. The stored position is the view's
/// clip as it is. MCC (`render_screen_atm_fog` 0x140890280) draws the D3D
/// quad, (−1, 1) at the top, and inverts the plain view-projection. The
/// turned matrix ([`view_transform_inverse`]) rebuilt every pixel at its
/// mirrored row (ca_gore_valley: the horizon's row showed through the sky
/// as a lighter band, `the_apply_rebuilds_its_own_row`).
pub fn view_inverse(view_projection: &[[f32; 4]; 4]) -> Option<[f32; 16]> {
    let clip: Rows<4> = std::array::from_fn(|row| std::array::from_fn(|column| view_projection[column][row]));
    let m = rows4_inverse(&clip)?;
    Some(std::array::from_fn(|i| m[i / 4][i % 4]))
}

// Both MCC builds set clamp and filter selector 2 for PS slots 1 and 3
// (tag_test: H2AMP 0x140888990, filter table 0x141B88CB0; H4 0x140890280,
// 0x141B87890). Selector 2 is D3D11_FILTER_MIN_MAG_LINEAR_MIP_POINT.
// Wgpu binds the depth aspect as an unfilterable float view; reconstruct
// the filter with mip-zero loads, keeping the shader's normalized UV.
const SCREEN_DEPTH_BILINEAR: &str = r"
vec4 hlsl_screen_fog_depth(in texture2D image_texture, vec2 uv) {
    ivec2 size = textureSize(image_texture, 0);
    vec2 texel = clamp(uv * vec2(size) - 0.5, vec2(0.0), vec2(size - 1));
    vec2 center = round(texel);
    // A full-size quad samples the stored texel center. Undo interpolation
    // roundoff within half of D3D11's minimum subtexel precision step.
    if (all(lessThanEqual(abs(texel - center), vec2(1.0 / 512.0)))) {
        return texelFetch(image_texture, ivec2(center), 0);
    }
    ivec2 lo = ivec2(floor(texel));
    ivec2 hi = min(lo + 1, size - 1);
    vec2 weight = texel - vec2(lo);
    vec4 top = mix(texelFetch(image_texture, lo, 0),
                   texelFetch(image_texture, ivec2(hi.x, lo.y), 0), weight.x);
    vec4 bottom = mix(texelFetch(image_texture, ivec2(lo.x, hi.y), 0),
                      texelFetch(image_texture, hi, 0), weight.x);
    return mix(top, bottom, weight.y);
}
";

fn linearize_screen_depth(source: &str, depth: &str) -> Result<Arc<str>, String> {
    let fetch = format!("texture(sampler2D({depth}, hlsl_s_{depth}), ");
    if source.matches(&fetch).count() != 1 {
        return Err(format!("screen fog apply: expected one DX11 depth sample of {depth}"));
    }
    let source = source.replace(&fetch, &format!("hlsl_screen_fog_depth({depth}, "));
    let directives: usize = source.split_inclusive('\n').take_while(|line| line.starts_with('#')).map(str::len).sum();
    let (header, body) = source.split_at(directives);
    Ok(Arc::from(format!("{header}{SCREEN_DEPTH_BILINEAR}{body}")))
}

/// One of the fog's passes as a material on the fog quad.
pub struct H4FogPass {
    entry: EntryName,
    table: bool,
    stages: Vec<ShaderStage>,
    pass: PassRef,
    interface: Arc<blam_shade::interface::WgpuInterface>,
    constants: Mutex<Halo4ScreenFogConstants>,
    functions: Mutex<Option<Halo4FogFunctionTables>>,
    /// The level's view exposure (the apply's `ps_view_exposure`).
    exposure: Arc<H4Exposure>,
    /// A test's control: the apply given the turned matrix
    /// ([`view_transform_inverse`]), as before [`view_inverse`].
    turned: std::sync::atomic::AtomicBool,
    /// How many blocks the control's turned matrix went into (a test
    /// asserts its switch reached the draw).
    turned_blocks: std::sync::atomic::AtomicUsize,
}

impl H4FogPass {
    /// Technique `technique` of explicit shader `index` (the level's
    /// `screen_atmospheric_fog`) for `entry`.
    pub fn new(shaders: &mut H4Shaders, source: &blam_tags::tag_file_backends::TagSource, index: usize, entry: EntryName, technique: usize) -> Result<Self, String> {
        let table = technique < 4;
        // Textures share sampler slots: the depth (unfilterable), the table
        // (bilinear, clamped), and the rest, which bind white.
        let group = |name: &str| -> u32 {
            if name.starts_with("ps_depth_sampler") {
                0
            } else if name.starts_with("ps_atmosphere_fog_table") {
                1
            } else {
                2
            }
        };
        let reader = crate::host::loader(shaders.host(), source);
        let vertex_path = crate::rasterizer::rasterizer_shader_definitions_halo4::h4_explicit_path(&reader, index, blam_shade::shader_compiler::material_shader_halo4::ExplicitStage::Vertex)?;
        let pixel_path = crate::rasterizer::rasterizer_shader_definitions_halo4::h4_explicit_path(&reader, index, blam_shade::shader_compiler::material_shader_halo4::ExplicitStage::Pixel)?;
        let (made, vertex, fragment, interface) = crate::decorators::decorators_halo4::translated_pass_by(
            shaders,
            &vertex_path,
            &pixel_path,
            crate::decorators::decorators_halo4::TechniqueRef::Place(technique),
            ("screen", "screen"),
            &[],
            &group,
            "halo4 screen fog",
        )?;
        // The table is a lookup, not the picture: its rows stay where the
        // source writes them (the quad's D3D convention, M 0x140890280).
        let mut stages = Vec::new();
        let mut keep = |id: ShaderId| -> Result<ShaderId, String> {
            let mut stage = made.iter().find(|stage| stage.id() == id).ok_or("a fog stage not kept")?.clone();
            match &mut stage.source {
                StageSource::Glsl { source, fragment: false } if table => {
                    *source = Arc::from(source.replace("    gl_Position.y = -gl_Position.y;\n", ""));
                }
                StageSource::Glsl { source, fragment: true } if !table => {
                    let depth = interface.textures.iter().find(|binding| binding.name.starts_with("ps_depth_sampler")).ok_or("screen fog apply: missing depth binding")?;
                    *source = linearize_screen_depth(source, &depth.name)?;
                }
                _ => {}
            }
            let id = stage.id();
            stages.push(stage);
            Ok(id)
        };
        let vertex = keep(vertex)?;
        let fragment = Some(keep(fragment)?);
        let state = if table {
            PassState { depth_write: false, cull: CullKey::NONE, write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4], ..PassState::default() }
        } else {
            let colour = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::SrcAlpha, operation: wgpu::BlendOperation::Add };
            let alpha = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
            PassState {
                blend: [BlendKey::new(Some(wgpu::BlendState { color: colour, alpha })); 4],
                depth_write: false,
                // Mode 1 on the reversed read-only depth surface (H2AMP
                // 0x140BFDC50). Mode 2 above has no attached depth.
                depth_compare: CompareKey::new(wgpu::CompareFunction::GreaterEqual),
                cull: CullKey::NONE,
                write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4],
                ..PassState::default()
            }
        };
        let pass = PassRef { vertex, fragment, layout: fog_layout().id(), interface: Some(interface.clone()), state };
        Ok(Self { entry, table, stages, pass, interface, constants: Mutex::new(Halo4ScreenFogConstants::default()), functions: Mutex::new(None), exposure: Arc::new(H4Exposure::preview()), turned: std::sync::atomic::AtomicBool::new(false), turned_blocks: std::sync::atomic::AtomicUsize::new(0) })
    }

    /// The pass reading the level's shared view exposure.
    #[must_use]
    pub fn with_exposure(mut self, exposure: Arc<H4Exposure>) -> Self {
        self.exposure = exposure;
        self
    }

    /// The level's shared view exposure (which carries the view's
    /// atmosphere for the transparents).
    pub fn exposure(&self) -> &Arc<H4Exposure> {
        &self.exposure
    }

    /// The control's switch: give the apply the turned matrix (`true`), or
    /// the game's (`false`, the default).
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_turned(&self, turned: bool) {
        self.turned.store(turned, std::sync::atomic::Ordering::Relaxed);
    }

    /// Blocks written with the turned matrix so far.
    #[cfg(any(test, feature = "test-support"))]
    pub fn turned_blocks(&self) -> usize {
        self.turned_blocks.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// This view's constants.
    pub fn set_constants(&self, constants: Halo4ScreenFogConstants) {
        *self.constants.lock().unwrap_or_else(PoisonError::into_inner) = constants;
    }

    /// This view's function tables (`None`: the view has none).
    pub fn set_functions(&self, functions: Option<Halo4FogFunctionTables>) {
        *self.functions.lock().unwrap_or_else(PoisonError::into_inner) = functions;
    }

    fn block(&self, view: &View) -> Vec<u8> {
        let Some(block) = self.interface.block.as_ref() else { return Vec::new() };
        let mut bytes = vec![0u8; block.size as usize];
        let constants = *self.constants.lock().unwrap_or_else(PoisonError::into_inner);
        let rows = atmosphere_constants(&constants, self.table);
        let functions = self.functions.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let vp = view.view_projection();
        let row = |r: usize| [view.view[0][r], view.view[1][r], view.view[2][r]];
        let (_, camera_to_world) = camera_matrices(view.forward, row(1), view.position);
        for member in &block.members {
            let name = member.name.as_str();
            if let Some(index) = name.strip_prefix("s_atmosphere_constant_").and_then(|i| i.parse::<usize>().ok()) {
                if let Some(value) = rows.get(index) {
                    write_member(&mut bytes, member, &MemberValue::Value(Gen3Value::Floats(*value)));
                }
                continue;
            }
            match name {
                "ps_view_transform_inverse" => {
                    let turned = self.turned.load(std::sync::atomic::Ordering::Relaxed);
                    if turned {
                        self.turned_blocks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    let matrix = if turned { view_transform_inverse(&vp) } else { view_inverse(&vp) };
                    if let Some(matrix) = matrix {
                        write_member(&mut bytes, member, &MemberValue::Matrix(matrix));
                    }
                }
                "ps_camera_to_world_matrix" | "vs_view_camera_to_world_matrix" => write_member(&mut bytes, member, &MemberValue::Matrix(camera_to_world)),
                "ps_worldspace_normal_axis" => write_mat3(&mut bytes, member, &normal_axis(&camera_to_world)),
                "vs_near_fog_projected_depth" => {
                    // The same blended distance bias is in every layer's
                    // second row, including for a ground-only atmosphere.
                    let depth = near_fog_projected_depth(view, constants.layers[0][1][3]);
                    write_member(&mut bytes, member, &MemberValue::Value(Gen3Value::Floats([depth; 4])));
                }
                "atmosphereGroundFunction" | "atmosphereSkyFunction" => {
                    if let Some(tables) = &functions {
                        let table = if name == "atmosphereSkyFunction" { &tables.sky } else { &tables.ground };
                        write_member(&mut bytes, member, &MemberValue::Value(Gen3Value::FloatArray(table.as_chunks::<4>().0.iter().map(|c| [c[0], c[1], c[2], c[3]]).collect())));
                    }
                }
                "s_atmosphere_fog_enable" => write_member(&mut bytes, member, &MemberValue::Value(Gen3Value::Integer(1))),
                "s_atmosphere_fog_light_enable" => write_member(&mut bytes, member, &MemberValue::Value(Gen3Value::Integer(i32::from(constants.fog_light.is_some())))),
                name => {
                    if let Some(value) = h4_level_frame_value(&self.exposure, name) {
                        write_member(&mut bytes, member, &MemberValue::Value(value));
                    }
                }
            }
        }
        bytes
    }
}

impl MaterialPasses for H4FogPass {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == self.entry).then(|| self.pass.clone())
    }

    /// The apply's table uses a bilinear clamp sampler. The depth slot's
    /// point sampler is a binding placeholder: the shader filters mip-zero
    /// loads itself. The unused colour copy and mask bind white.
    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        let _ = draw;
        if entry != self.entry {
            return Vec::new();
        }
        let mut bindings: Vec<_> = self.interface.textures.iter().collect();
        bindings.sort_by_key(|binding| binding.binding);
        let textures = bindings
            .iter()
            .map(|binding| match binding.name.as_str() {
                name if name.starts_with("ps_depth_sampler") => MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()),
                name if name.starts_with("ps_atmosphere_fog_table") => MaterialTexture::frame(FOG_TABLE_TARGET, BILINEAR_CLAMP),
                _ => constant_texture(binding.kind, [255; 4]),
            })
            .collect();
        crate::decorators::decorators_halo4::share_slot_samplers(&bindings, textures)
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        if entry == self.entry { self.block(draw.view) } else { Vec::new() }
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.stages.iter().find(|stage| stage.id() == id).cloned()
    }
}

#[cfg(test)]
mod gpu_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn constants(fog_type: i32, light: bool) -> Halo4ScreenFogConstants {
        let mut c = Halo4ScreenFogConstants { fog_type, ..Default::default() };
        c.lut[0] = [100.0, 0.01, -5.0, 50.0];
        c.layers[1] = [[0.1, 0.2, 0.3, 0.004], [10.0, 0.0, 500.0, 1.0]];
        if light {
            c.fog_light = Some([[1.0, 0.0, 0.0, 2.0], [3.0, 3.0, 3.0, -1.0], [4.0, 5.0, -2.0, 0.0]]);
        }
        c
    }

    /// No fog draws nothing; bit 0 picks the separate table, bit 2 the lit
    /// apply (the control: a mixed unlit fog picks neither).
    #[test]
    fn fog_type_picks_the_techniques() {
        assert_eq!(fog_entries(&constants(-1, false), false), None);
        assert_eq!(fog_entries(&constants(0, false), false), Some((FOG_TABLE_MIXED, FOG_APPLY)));
        assert_eq!(fog_entries(&constants(1 | 4, true), false), Some((FOG_TABLE_SEPARATE, FOG_APPLY_LIT)));
        // With function tables the blended twins (techniques 2, 3); the
        // control above: without, the plain ones.
        assert_eq!(fog_entries(&constants(0, false), true), Some((FOG_TABLE_MIXED_FUNCTIONS, FOG_APPLY)));
        assert_eq!(fog_entries(&constants(1, false), true), Some((FOG_TABLE_SEPARATE_FUNCTIONS, FOG_APPLY)));
        assert_eq!(FOG_PASSES.iter().map(|(_, t)| *t).collect::<Vec<_>>(), [0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn the_negative_bias_projects_the_upper_corner_ray_before_the_depth_test() {
        let mut view = blam_sim::camera::flying_camera::FlyingCamera::default().view([1230, 784]);
        // Off-axis projection with upper bounds (2,2). The point 15 units
        // along the corner ray is (10,10,-5). The tilted clip plane reads
        // all three coordinates, so projecting straight ahead also fails.
        view.projection = [
            [1.0, 0.0, 0.03125, 0.0], [0.0, 0.25, 0.015625, 0.0],
            [1.0, -0.5, 0.0625, -1.0], [0.0, 0.0, 1.5625, 0.0],
        ];
        assert_eq!(near_fog_projected_depth(&view, -15.0), 0.34375);
        assert!(near_fog_projected_depth(&view, -0.125) > 1.0, "the vertex is clipped without clamping its uploaded depth");
        for bias in [-0.0, 0.0, 15.0, f32::NAN] {
            assert_eq!(near_fog_projected_depth(&view, bias), 0.0);
        }
    }

    #[test]
    fn only_a_negative_distance_bias_depth_tests_the_screen_apply() {
        let view = blam_sim::camera::flying_camera::FlyingCamera::default().view([1230, 784]);
        for apply in [FOG_APPLY, FOG_APPLY_LIT] {
            for bias in [-15.0, -0.0, 0.0, 0.1, f32::NAN] {
                let stages = fog_stages(view, 7, FOG_TABLE_MIXED_FUNCTIONS, apply, bias);
                let [table, screen] = stages.as_slice() else { panic!("one table, one apply") };
                assert_eq!(table.targets.depth, None);
                assert!(!table.depth_read_only);
                assert_eq!(screen.entry, apply);
                assert_eq!(screen.targets.depth, (bias < 0.0).then_some(TargetRef::Depth));
                assert_eq!(screen.depth_read_only, bias < 0.0);
            }
        }
    }

    /// The loading pass asks for whatever a later view's fog draws, once
    /// each.
    #[test]
    fn the_loading_pass_asks_for_every_fog_a_view_can_draw() {
        let view = blam_sim::camera::flying_camera::FlyingCamera::default().view([1230, 784]);
        for (biases, applies) in [(vec![0.0, 0.5], 2), (vec![-15.0], 2), (vec![0.0, -15.0, -2.0], 4)] {
            let preload = fog_preload_stages(view, 7, biases.iter().copied());
            assert_eq!(preload.len(), 4 + applies, "{biases:?}");
            for (fog_type, functions, &bias) in biases.iter().flat_map(|bias| (0..8).flat_map(move |kind| [(kind, false, bias), (kind, true, bias)])) {
                let (table, apply) = fog_entries(&constants(fog_type, false), functions).expect("a fog");
                for drawn in fog_stages(view, 7, table, apply, bias) {
                    let asked = preload.iter().find(|asked| asked.entry == drawn.entry && asked.targets == drawn.targets).expect("asked for");
                    assert_eq!((asked.depth_read_only, asked.select, &asked.state_override), (drawn.depth_read_only, drawn.select, &drawn.state_override));
                }
            }
        }
        assert!(fog_preload_stages(view, 7, []).is_empty(), "a level without fog asks for none");
    }

    /// The table reads the LUT and the three layers in 4–9; the apply the
    /// LUT and the fog light in 4–6 (the control: the apply never sees the
    /// layers).
    #[test]
    fn constants_follow_the_sources_registers() {
        let c = constants(4, true);
        let table = atmosphere_constants(&c, true);
        assert_eq!(table[0], [100.0, 0.01, -5.0, 50.0]);
        assert_eq!((table[6], table[7]), ([0.1, 0.2, 0.3, 0.004], [10.0, 0.0, 500.0, 1.0]), "ground at 6, 7");
        let apply = atmosphere_constants(&c, false);
        assert_eq!(apply[0], table[0]);
        assert_eq!((apply[4][3], apply[6][1]), (2.0, 5.0), "the fog light's radius scale and distance falloff");
        assert_ne!(apply[6], table[6]);
        assert_eq!(atmosphere_constants(&constants(0, false), false)[4], [0.0; 4]);
    }

    /// The quad's corners carry the texcoord of their displayed place: the
    /// corner stored at y −1 shows at the top (texcoord v 0).
    #[test]
    fn the_fog_quad_maps_its_corners_to_the_picture() {
        let quad = fog_quad(&[MaterialId(0)]);
        let float = |at: usize| f32::from_le_bytes(quad.vertices[at..at + 4].try_into().unwrap());
        assert_eq!((float(4), float(12)), (-1.0, 0.0), "first corner: y −1, v 0");
        assert_eq!((float(3 * 32 + 4), float(3 * 32 + 12)), (1.0, 1.0));
        let sum: u32 = fog_layout().attributes.iter().map(|a| a.format.size()).sum();
        assert_eq!(sum, FOG_STRIDE);
    }

    /// The inverse takes a point's stored position (y turned) and depth
    /// back to the point (the control: without the turn it lands elsewhere).
    #[test]
    fn the_view_inverse_folds_the_y_turn() {
        let camera = blam_sim::camera::flying_camera::FlyingCamera { fov_y: 1.0, ..Default::default() };
        let view = camera.view([200, 100]);
        let vp = view.view_projection();
        let point = [view.position[0] + 3.0 * view.forward[0] + 0.5, view.position[1] + 3.0 * view.forward[1], view.position[2] + 3.0 * view.forward[2] + 0.4];
        let clip: [f32; 4] = std::array::from_fn(|r| (0..4).map(|c| vp[c][r] * [point[0], point[1], point[2], 1.0][c]).sum());
        let ndc = [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]];
        let m = view_transform_inverse(&vp).unwrap();
        let back = |stored: [f32; 4]| -> [f32; 3] {
            let out: [f32; 4] = std::array::from_fn(|r| (0..4).map(|c| m[r * 4 + c] * stored[c]).sum());
            [out[0] / out[3], out[1] / out[3], out[2] / out[3]]
        };
        let found = back([ndc[0], -ndc[1], ndc[2], 1.0]);
        assert!((0..3).all(|k| (found[k] - point[k]).abs() < 1e-2), "{found:?} {point:?}");
        let wrong = back([ndc[0], ndc[1], ndc[2], 1.0]);
        assert!((0..3).any(|k| (wrong[k] - point[k]).abs() > 1e-2));
    }

    /// The apply's matrix takes a quad corner's stored position (the
    /// view's clip: the corner at stored y lies on the row whose texcoord v
    /// is `(1 + y) / 2`, the row holding clip y `2v − 1`, B-2's convention)
    /// and the depth there back to the point, above and below the axis. The
    /// control: the turned matrix rebuilds it at the mirrored row.
    #[test]
    fn the_apply_rebuilds_its_own_row() {
        let camera = blam_sim::camera::flying_camera::FlyingCamera { fov_y: 1.0, ..Default::default() };
        let view = camera.view([200, 100]);
        let vp = view.view_projection();
        let quad = fog_quad(&[MaterialId(0)]);
        let float = |at: usize| f32::from_le_bytes(quad.vertices[at..at + 4].try_into().unwrap());
        for corner in 0..4 {
            assert_eq!(2.0 * float(corner * 32 + 12) - 1.0, float(corner * 32 + 4), "corner {corner}: the row's clip y is the stored y");
        }
        let fixed = view_inverse(&vp).unwrap();
        let turned = view_transform_inverse(&vp).unwrap();
        let back = |m: &[f32; 16], stored: [f32; 4]| -> [f32; 3] {
            let out: [f32; 4] = std::array::from_fn(|r| (0..4).map(|c| m[r * 4 + c] * stored[c]).sum());
            [out[0] / out[3], out[1] / out[3], out[2] / out[3]]
        };
        for up in [0.6f32, -0.6] {
            let p = view.position;
            let f = view.forward;
            let point = [p[0] + 4.0 * f[0] + 0.3, p[1] + 4.0 * f[1], p[2] + 4.0 * f[2] + up];
            let clip = view.clip(point);
            let stored = [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3], 1.0];
            let found = back(&fixed, stored);
            assert!((0..3).all(|k| (found[k] - point[k]).abs() < 1e-2), "{found:?} {point:?}");
            let mirrored = back(&turned, stored);
            assert!((mirrored[2] - p[2]).signum() != (point[2] - p[2]).signum(), "the control lands on the other side of the axis: {mirrored:?}");
        }
    }
}
