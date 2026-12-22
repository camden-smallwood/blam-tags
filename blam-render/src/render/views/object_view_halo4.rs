//! Halo 4's object frame on the wgpu renderer: the GL preview's gen3 pipeline
//! with Halo 4's hooks (`h4::render::H4Game`) as a [`FrameDesc`], and the
//! object preview's model built into a [`Scene`] of [`H4Material`]s, so the
//! GL preview is its pixel oracle (as B-5's Halo 3 and R-B's Reach object
//! frames).
//!
//! The stages are Halo 3's object frame (albedo, static lighting,
//! transparents) with Halo 4's entries, `opaque_alpha_blend`'s fringe after
//! the transparents [inferred order: the GL preview sorts the fringe among
//! the blended parts; a model whose fringe and blended parts overlap would
//! differ], and Halo 4's composite in place of Halo 3's:
//!
//! - **composite** (`H4Game::draw_composite`, `h4/shaders/composite.frag`,
//!   `final_composite_shared.fxh`): the accumulation × 8
//!   (`H4_DARK_MULTIPLIER`) plus the bloom (black: the gate's look has no
//!   bloom), the filmic curve at the preview's camera fx
//!   (`h4_filmic_params(H4_FILMIC_CURVE)`), `sqrt`, then the colour grading
//!   lookup (`globals\defaults\default`'s 16-cube, level 0, its texel centres
//!   by `h4_grading_scale_offset`; white where there is none, as the GL
//!   preview's `white_volume`). Alpha is 1 wherever the object laid depth,
//!   else the accumulation's. Laid premultiplied over the background. A
//!   full-screen stage binds only targets, and the lookup is a texture, so
//!   the composite is a material on the screen quad (H2-B's `screen_quad`),
//!   drawn by a stage selecting [`DrawableTags::SCREEN`].
//!
//! The GL steps past the plain look ([`H4ObjectFeatures`], SW-H4), each
//! added by [`H4ObjectScene::frame_desc`] where the GL preview runs it:
//!
//! - **self shadow** (`H4Game::self_shadow`, between the albedo and the
//!   static lighting): `crate::render::render_lightmap_shadows_halo4`, its mask read by the lit
//!   passes;
//! - **object lights** (`H4Game::screen_lights`, after the static lighting):
//!   the attached `light`s and `cheap_light`s, `crate::render::render_lights_halo4::screen`;
//! - **bloom** (`H4Game::bloom`, after everything that lights the scene):
//!   `crate::render::screen_postprocess_halo4`, added by the composite;
//! - **shield** (`H4Game::draw_shield`, after the transparents):
//!   `crate::render::render_objects_halo4::shield_impact` (SW-H4b);
//! - **particles** (the gen3 sprite steps' `Gen3Sprite::System`, after the
//!   shield): `crate::gpu_particle::particle_block_halo4` (SW-H4b);
//! - **active camo** (`H4Game::draw_camo`, after the composite): the
//!   `active_camo` entries ([`crate::render_methods::render_method_submit_halo4::CAMO`]) over a copy of the
//!   picture, `crate::render::render_objects_halo4::active_camo` (SW-H4b); fully transparent, the object
//!   itself draws nothing ([`H4ObjectScene::visible`] leaves it out).
//! - **light volumes and point-to-point tracers** (`H4Game::draw_own_sprite`'s
//!   `Gen3Sprite::Volume` and `Gen3Sprite::Tracer`): through their own
//!   materials' passes, in the particle stage among the particles,
//!   `crate::effects::tracers_halo4` (S2-H4).
//! - **trailing tracers** and **lens flares**: `crate::effects::tracers_halo4`,
//!   `crate::render::render_lens_flares_halo4` (OF-H4).
//! - **holograms** (`RenderHolograms`: `after_albedo` → `generate_holograms`
//!   right after the albedo, `blended` → `composite_holograms` among the
//!   transparents): `crate::render::render_holograms_halo4` (S4-H4). A hologram part is in
//!   the object's mesh with no sort point; only the hologram stages ask its
//!   material's entries.
//!
//! Not ported (the GL steps still missing; each named in notes-s2-h4.md):
//! gen3 cheap emitters and strips on the object; under full camo with no
//! lit base the GL preview draws the holograms as camo (`H4Game::split`),
//! which this frame does not (they are left out).

use crate::gpu_particle::light_volume_gpu_halo4::H4LightVolume as _;
use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::bitmap::SubresourceOrder;

use crate::render::screen_postprocess_halo4::H4BloomChain;
use crate::render::screen_postprocess_halo4::H4BloomSettings;
use crate::render::screen_postprocess_halo4::bloom_result;
use crate::render::screen_postprocess_halo4::bloom_targets;
use crate::render_methods::render_method_submit_halo4::ALBEDO_DECAL;
use crate::render_methods::render_method_submit_halo4::FRINGE;
use crate::render_methods::render_method_submit_halo4::H4_SKINNED_STRIDE;
use crate::render_methods::render_method_submit_halo4::H4Material;
use crate::render_methods::render_method_submit_halo4::H4ObjectValues;
use crate::render_methods::render_method_submit_halo4::LIT;
use crate::render_methods::render_method_submit_halo4::h4_skinned_layout;
use crate::render_methods::render_method_submit_halo4::tangent_sign;
use crate::render::screen_postprocess_halo4::H4BloomCurve;
use crate::render::screen_postprocess_halo4::OBJECT_BLOOM;
use crate::render::screen_postprocess_halo4::h4_object_bloom_chain;
use crate::render::render_objects_halo4::active_camo::{H4ObjectCamo, H4ObjectLevel, camo_globals, camo_target};
use crate::gpu_particle::particle_block_halo4::H4ObjectParticles;
use crate::gpu_particle::particle_block_halo4::object_particle_stage;
use crate::render::render_lens_flares_halo4::{FLARE_STAGE, H4ObjectFlares, add_flares};
use crate::render::render_holograms_halo4::{H4ObjectHolograms, hologram_targets};
use crate::render::render_lights_halo4::screen::object_view::H4ObjectLights;
use crate::render::render_lights_halo4::screen::object_view::lights_stage;
use crate::render::render_lightmap_shadows_halo4::H4SelfShadow;
use crate::render::render_lightmap_shadows_halo4::SHADOWED_LIGHTMAP_SCALE;
use crate::render::render_lightmap_shadows_halo4::self_shadow_targets;
use crate::render::render_objects_halo4::shield_impact::{H4ObjectShield, shield_stage, shows_shield};
use crate::effects::tracers_halo4::H4ObjectStrips;
use crate::effects::tracers_halo4::H4ObjectTrails;
use crate::rasterizer::rasterizer_shader_definitions_halo4::H4Shaders;
use blam_sim::bitmaps::bitmap_images::Image;
use blam_sim::models::models::RenderModelVertex;
use crate::render::render::ModelGpuFrame;
use blam_sim::effects::screen_effect::Gen3ScreenSettings;
use crate::rasterizer::hlsl_constant_mapping_gen3::HALF_LENS;
use crate::rasterizer::hlsl_constant_mapping_gen3::camera_to_world;
use crate::rasterizer::hlsl_constant_mapping_gen3::view_projection;
use blam_sim::render_methods::render_method_types::Gen3Value;
use blam_sim::render::render_active_camo_halo4::H4Camo;
use crate::render::color_grading_halo4::h4_grading_scale_offset;
use blam_sim::render::camera_fx_settings_halo4::H4_DARK_MULTIPLIER;
use blam_sim::render::camera_fx_settings_halo4::H4_FILMIC_CURVE;
use blam_sim::render::camera_fx_settings_halo4::h4_filmic_params;
use crate::render::lighting_interface_halo4::h4_frame_values;
use crate::rasterizer::hlsl_constant_mapping_halo4::h4_hologram_node;
use blam_sim::tag_files::tag_loader::TagLoader;
use crate::rasterizer::rasterizer_shader_definitions::ShaderCache;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::objects::cloth::ClothPatch;
use crate::cache::texture_cache::OwnedTexture;
use crate::cache::texture_cache::TextureKey;
use crate::cache::texture_cache::TextureSource;
use blam_sim::render::render_view::DepthConvention;
use crate::render::screen_postprocess_halo2::screen_instance;
use crate::rasterizer::rasterizer_vertex_definitions::screen_quad_layout;
use crate::render::screen_postprocess_halo2::screen_quad;
use crate::render::views::object_view::composite_state;
use crate::render::views::object_view::halo3_object_frame;
use crate::render_methods::render_method_submit_reach::NodeMaps;
use crate::render::views::object_view_reach::split_by_node_maps;
use crate::render::views::render_object_view::FramePass;
use crate::render::views::render_object_view::FrameUniforms;
use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_textures::TextureKind;
use blam_tags::math::real_math::Aabb;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::DrawContext;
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
use crate::render::render_scene::{ObjectSortPose, Scene};
use crate::render::render_mesh::SortPoint;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::ClearValues;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::FrameDesc;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::TargetSet;
use blam_shade::interface::{
    Attribute, SamplerBinding, TextureBinding, TextureKind as InterfaceTextureKind, UniformBlock, ValueType, WgpuInterface, sampler_binding,
    texture_binding,
};
use blam_tags::tag_file_backends::TagSource;

mod level_composite;
pub(crate) use level_composite::set_level_composite;

/// The node slots `vs_model_skinning_matrices` holds when no pass reads it:
/// `float4 [70][3]`.
const DEFAULT_NODE_SLOTS: usize = 70;

/// The composite's entry, drawn by the frame's last stage on the screen quad.
pub const COMPOSITE: EntryName = EntryName("halo4_composite");

/// The block the composite's vertex stage reads: one row (its depth).
const COMPOSITE_BLOCK: usize = 16;

/// What Halo 4's composite reads.
#[derive(Debug, Clone, PartialEq)]
pub struct H4CompositeSettings {
    /// `SetFilmicToneCurveParameters`' five constants.
    pub filmic: [f32; 5],
    pub dark_multiplier: f32,
    pub view_scale: f32,
    /// Where the lookup's texel centres lie (`h4_grading_scale_offset`).
    pub grading_scale: [f32; 3],
    pub grading_offset: [f32; 3],
    /// The bloom's high-resolution scale ([`crate::render::screen_postprocess_halo4::H4BloomSettings::resolution_scaled`]).
    pub bloom_resolution_scaled: bool,
}

impl H4CompositeSettings {
    /// At the preview's camera fx, `screen`'s lens, and a lookup of
    /// `grading` texels a side (`None`: no lookup, scale 1, offset 0).
    pub fn new(screen: &Gen3ScreenSettings, grading: Option<[usize; 3]>) -> Self {
        let (grading_scale, grading_offset) = grading.map_or(([1.0; 3], [0.0; 3]), h4_grading_scale_offset);
        Self {
            filmic: h4_filmic_params(H4_FILMIC_CURVE, false),
            dark_multiplier: H4_DARK_MULTIPLIER,
            view_scale: screen.view_scale(HALF_LENS),
            grading_scale,
            grading_offset,
            bloom_resolution_scaled: true,
        }
    }

    /// These settings as `game` draws them. Halo 2 Anniversary
    /// multiplayer sets one vector per lookup, `((N−1)/N, weight)`, with no
    /// half-texel offset (`SetColorGradingParameters`, H2AMP MCC Sapien
    /// 0x140C47F90, halo2a_tag_test 0x1408BAC90), and its `final_composite`
    /// samples `color · scale` alone where Halo 4's adds
    /// `ps_color_grading_half_texel_offset`; its bloom has no resolution
    /// scale.
    pub fn for_engine(self, game: blam_tags::game::GameId) -> Self {
        if game != blam_tags::game::GameId::Halo2Amp {
            return self;
        }
        Self { grading_offset: [0.0; 3], bloom_resolution_scaled: false, ..self }
    }
}

/// `value` as a WGSL float literal that reads back the same `f32`.
fn literal(value: f32) -> String {
    if value.is_finite() { format!("{value:?}") } else { "0.0".to_owned() }
}

fn vec3(values: [f32; 3]) -> String {
    format!("vec3<f32>({}, {}, {})", literal(values[0]), literal(values[1]), literal(values[2]))
}

/// The composite's vertex stage: the screen quad's corner `c` at
/// `(2c.x − 1, 1 − 2c.y)`, at the depth the block's first lane holds.
pub fn composite_vertex_stage() -> ShaderStage {
    let source = r#"
struct CompositeBlock {
    misc: vec4<f32>,
}
@group(0) @binding(0) var<uniform> block: CompositeBlock;

@vertex
fn vs_h4_composite(@location(0) corner: vec2<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(2.0 * corner.x - 1.0, 1.0 - 2.0 * corner.y, block.misc.x, 1.0);
}
"#;
    ShaderStage { label: "halo4 composite vertex", source: StageSource::Wgsl(Arc::from(source)), entry: "vs_h4_composite".to_owned() }
}

/// Halo 4's composite fragment stage for `settings` (see the module doc),
/// its constants written in, reading the accumulation and depth at the
/// texel the GL preview samples at its centre. Depth is reversed here
/// (cleared to 0), so "drawn" is depth above 0 where GL's is below 1.
#[cfg(test)]
pub fn composite_fragment_stage(settings: &H4CompositeSettings) -> ShaderStage {
    composite_fragment(settings, false)
}

/// [`composite_fragment_stage`], with the bloom (texture 3, bilinear, read
/// at the composite's coordinate: the GL preview's `texture(bloom, place)`)
/// added unscaled to the accumulation × 8 when `bloom`.
fn composite_fragment(settings: &H4CompositeSettings, bloom: bool) -> ShaderStage {
    let [f0, f1, f2, f3, f4] = settings.filmic.map(literal);
    let (bloom_bindings, bloom_term) = if bloom {
        (
            format!(
                "@group(1) @binding({}) var bloom: texture_2d<f32>;\n@group(1) @binding({}) var bloom_sampler: sampler;\n",
                texture_binding(3),
                sampler_binding(3)
            ),
            " + textureSampleLevel(bloom, bloom_sampler, place, 0.0).rgb",
        )
    } else {
        (String::new(), "")
    };
    let source = format!(
        r#"
@group(1) @binding({accumulation}) var accumulation: texture_2d<f32>;
@group(1) @binding({accumulation_sampler}) var accumulation_sampler: sampler;
@group(1) @binding({depth}) var scene_depth: texture_2d<f32>;
@group(1) @binding({depth_sampler}) var depth_sampler: sampler;
@group(1) @binding({grading}) var grading: texture_3d<f32>;
@group(1) @binding({grading_sampler}) var grading_sampler: sampler;
{bloom_bindings}
@fragment
fn fs_h4_composite(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let size = vec2<f32>(textureDimensions(accumulation));
    var place = frag.xy / size;
    place = (place - vec2<f32>(0.5)) * {view_scale} + vec2<f32>(0.5);
    let texel = clamp(vec2<i32>(floor(place * size)), vec2<i32>(0), vec2<i32>(size) - vec2<i32>(1));
    var accumulated = textureLoad(accumulation, texel, 0);
    if (place.x < 0.0 || place.x > 1.0 || place.y < 0.0 || place.y > 1.0) {{
        accumulated = vec4<f32>(0.0);
    }}
    // The object frame has no bloom (the GL preview binds black).
    var combined = max(accumulated.rgb, vec3<f32>(0.0)) * {dark}{bloom_term};
    combined = combined * (combined * {f0} + {f1}) / (combined * (combined * {f2} + {f3}) + {f4});
    let encoded = sqrt(max(combined, vec3<f32>(0.0)));
    let graded = textureSampleLevel(grading, grading_sampler, encoded * {scale} + {offset}, 0.0).rgb;
    let drawn = textureLoad(scene_depth, texel, 0).r > 0.0;
    return vec4<f32>(graded, select(accumulated.a, 1.0, drawn));
}}
"#,
        accumulation = texture_binding(0),
        accumulation_sampler = sampler_binding(0),
        depth = texture_binding(1),
        depth_sampler = sampler_binding(1),
        grading = texture_binding(2),
        grading_sampler = sampler_binding(2),
        view_scale = literal(settings.view_scale),
        dark = literal(settings.dark_multiplier),
        scale = vec3(settings.grading_scale),
        offset = vec3(settings.grading_offset),
    );
    ShaderStage { label: if bloom { "halo4 bloomed composite" } else { "halo4 composite" }, source: StageSource::Wgsl(Arc::from(source)), entry: "fs_h4_composite".to_owned() }
}

/// The composite pass's interface: the block, the three textures (the
/// accumulation, the depth, the lookup) each with its own sampler, the
/// corner at location 0.
#[cfg(test)]
fn composite_interface() -> WgpuInterface {
    composite_interface_with(false)
}

/// The interface, with the bloom as a fourth texture when `bloom`.
fn composite_interface_with(bloom: bool) -> WgpuInterface {
    let textures = [
        ("accumulation", InterfaceTextureKind::D2),
        ("scene_depth", InterfaceTextureKind::D2),
        ("grading", InterfaceTextureKind::D3),
        ("bloom", InterfaceTextureKind::D2),
    ];
    composite_draw_interface(
        UniformBlock { size: COMPOSITE_BLOCK as u32, members: Vec::new() },
        &textures[..if bloom { 4 } else { 3 }],
    )
}

fn composite_draw_interface(block: UniformBlock, textures: &[(&str, InterfaceTextureKind)]) -> WgpuInterface {
    WgpuInterface {
        block: Some(block),
        textures: textures.iter().enumerate()
            .map(|(k, &(name, kind))| TextureBinding { name: name.to_owned(), kind, binding: texture_binding(k as u32), sampler_slot: k as u32 })
            .collect(),
        samplers: (0..textures.len() as u32).map(|k| SamplerBinding { slot: k, binding: sampler_binding(k) }).collect(),
        buffers: Vec::new(),
        attributes: vec![Attribute { semantic: "POSITION0".to_owned(), location: 0, ty: ValueType::Vec2 }],
        varyings: Vec::new(),
    }
}

/// The lookup as the GL preview uploads it (`upload_image_linear`, linear
/// texels, one level read): its RGBA8 texels, or one white texel where
/// there is none (`white_volume`).
struct GradingSource {
    image: Option<Arc<Image>>,
}

impl TextureSource for GradingSource {
    fn load(&self) -> Result<OwnedTexture, String> {
        let (width, height, depth, mut bytes) = match self.image.as_deref() {
            Some(Image::Volume { width, height, depth, rgba }) => (*width as u32, *height as u32, *depth as u32, rgba.to_vec()),
            Some(_) => return Err("the colour grading lookup is not a volume".to_owned()),
            None => (1, 1, 1, vec![255; 4]),
        };
        // The bitmap's stored levels, as GL's upload takes them (the game
        // never generates a chain): level after level, each a whole volume.
        let mut mips = 1;
        if let Some(image) = self.image.as_deref()
            && let Some(levels) = crate::rasterizer::rasterizer_textures::upload_levels(image, None)
        {
            for level in levels.iter() {
                let Image::Volume { rgba, .. } = level else { break };
                bytes.extend_from_slice(rgba);
                mips += 1;
            }
        }
        Ok(OwnedTexture::Raw { format: wgpu::TextureFormat::Rgba8Unorm, kind: TextureKind::D3(depth), width, height, mips, order: SubresourceOrder::ChainMajor, bytes })
    }
}

/// The lookup's sampler: `SetColorGradingParameters`' sampler 8, bilinear,
/// clamped.
const GRADING_SAMPLER: SamplerState = SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Bilinear, anisotropy: 1, border: None, lod: [None; 2] };

/// The lookup as a texture (the composite's and the bloom curve's: one
/// cache key per image).
pub fn grading_texture(grading: Option<Arc<Image>>) -> MaterialTexture {
    let key = TextureKey::new(&format!("<halo4 grading {:x}>", grading.as_ref().map_or(0, |image| Arc::as_ptr(image) as usize)), 0);
    MaterialTexture { key, sampler: GRADING_SAMPLER, source: Arc::new(GradingSource { image: grading }) }
}

/// Halo 4's composite as a material on the screen quad.
pub struct H4Composite {
    vertex: ShaderStage,
    fragment: ShaderStage,
    pass: PassRef,
    textures: Vec<MaterialTexture>,
    block: Vec<u8>,
}

impl H4Composite {
    /// The composite for `settings`, its lookup `grading` (the preview's
    /// `H4Features::color_grading` image).
    pub fn new(settings: &H4CompositeSettings, grading: Option<Arc<Image>>) -> Self {
        Self::make(settings, grading, None)
    }

    /// The object-style composite with a bloom surface added.
    pub fn with_bloom(settings: &H4CompositeSettings, grading: Option<Arc<Image>>, bloom: TargetRef) -> Self {
        Self::make(settings, grading, Some(bloom))
    }

    fn make(settings: &H4CompositeSettings, grading: Option<Arc<Image>>, bloom: Option<TargetRef>) -> Self {
        let vertex = composite_vertex_stage();
        let fragment = composite_fragment(settings, bloom.is_some());
        let pass = PassRef {
            vertex: vertex.id(),
            fragment: Some(fragment.id()),
            layout: screen_quad_layout().id(),
            interface: Some(Arc::new(composite_interface_with(bloom.is_some()))),
            state: composite_state(),
        };
        let mut textures = vec![
            MaterialTexture::frame(TargetRef::Hdr, SamplerState::point_clamp()),
            MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()),
            grading_texture(grading),
        ];
        if let Some(bloom) = bloom {
            // The bloom surfaces are sampled linear and clamped.
            textures.push(MaterialTexture::frame(bloom, GRADING_SAMPLER));
        }
        Self { vertex, fragment, pass, textures, block: vec![0; COMPOSITE_BLOCK] }
    }

    pub fn register(&self, cache: &mut ShaderCache) {
        cache.register(self.vertex.clone());
        cache.register(self.fragment.clone());
    }
}

impl MaterialPasses for H4Composite {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == COMPOSITE).then(|| self.pass.clone())
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if entry == COMPOSITE { self.textures.clone() } else { Vec::new() }
    }

    /// The quad at the far plane (reversed depth's 0), plus any level defaults.
    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        let _ = draw;
        (entry == COMPOSITE).then(|| self.block.clone())
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.vertex, &self.fragment].into_iter().find(|stage| stage.id() == id).cloned()
    }
}

/// Halo 4's object frame: Halo 3's albedo, static lighting and transparents
/// stages with Halo 4's entries, the fringe, and the composite drawn on the
/// screen quad onto the LDR target over `background`.
pub fn h4_object_frame(background: [f32; 3]) -> FrameDesc {
    // Halo 3's composite stage is replaced below; its shader id is unused.
    let mut frame = halo3_object_frame(ShaderId(0), background);
    let mut fringe = None;
    for stage in &mut frame.stages {
        match stage.name {
            "static lighting" | "transparents" => stage.entry = LIT,
            "composite" => {
                let [r, g, b] = background.map(f64::from);
                *stage = StageDesc {
                    name: "composite",
                    kind: StageKind::Draw,
                    targets: TargetSet { color: vec![TargetRef::Ldr], depth: None, inputs: Vec::new() },
                    clear: Some(ClearValues { color: Some([r, g, b, 1.0]), depth: None, stencil: None }),
                    select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All },
                    entry: COMPOSITE,
                    order: DrawOrder::StateSorted,
                    ..StageDesc::default()
                };
            }
            _ => {}
        }
        if stage.name == "transparents" {
            fringe = Some(StageDesc { name: "fringe", entry: FRINGE, select: Select { tags: DrawableTags::OBJECT, pass: PassFilter::Opaque }, ..stage.clone() });
        }
    }
    if let (Some(fringe), Some(at)) = (fringe, frame.stages.iter().position(|stage| stage.name == "transparents")) {
        frame.stages.insert(at + 1, fringe);
    }
    insert_after(&mut frame.stages, "albedo", vec![albedo_decal_stage()]);
    frame
}

/// `c_object_renderer::render_albedo_decals` (H2AMP M `0x1408F2810`, Halo 4
/// M `0x1408F50D0`), the last thing `c_player_view::render_albedo` draws:
/// each decal part's [`ALBEDO_DECAL`] over the albedo and normal targets,
/// on the albedo pass's depth, under stencil mode 29's reference. The game
/// draws the parts in mesh order (`sub_1409123C0` walks the regions'
/// meshes and parts in order). This stage sorts them by state, so two
/// overlapping blended decals of different materials could layer the other
/// way [not seen: storm_masterchief's decals are one material].
pub const ALBEDO_DECAL_STAGE: &str = "albedo decals";

fn albedo_decal_stage() -> StageDesc {
    StageDesc {
        name: ALBEDO_DECAL_STAGE,
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Frame(0), TargetRef::Frame(1)], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: DrawableTags::OBJECT, pass: PassFilter::All },
        entry: ALBEDO_DECAL,
        order: DrawOrder::StateSorted,
        stencil_reference: crate::render_methods::render_method_submit_halo4::ALBEDO_DECAL_STENCIL_REFERENCE,
        ..StageDesc::default()
    }
}

/// The preview's vertices as [`h4_skinned_layout`] records: the tangent's w
/// the handedness ([`tangent_sign`]); a vertex with no weight rides the spare
/// node `spare`; a weighted index past it is refused. Position w 1 (see
/// [`h4_skinned_vertices_with`]).
pub fn h4_skinned_vertices(vertices: &[RenderModelVertex], spare: usize) -> Result<Vec<u8>, String> {
    h4_skinned_vertices_with(vertices, &|_| H4VertexExtra::NONE, spare)
}

/// Vertex `index`'s position w: its raw `vertex color` red, saturated
/// (`H4Features::vertex_alpha`; 1 where the preview has none). The engine's
/// `rasterizer_vertex_write` (X `0x83ACD7C0`) writes every vertex type's
/// position register as `(position, saturate(raw vertex color.r))`, and the
/// kit's `deform.fxh` `apply_transform` reads `vertexColor = float4(1, 1, 1,
/// position.w)` for rigid and skinned vertices too: a `VERT_MASK` material
/// (ca_gore_valley's sky mist, `srf_ca_color_warp_vertmask`) fades its edges
/// by it. A test's control (`level_frame::vertex_alpha_control`) builds
/// them all with w 1, as before.
pub fn h4_vertex_alpha(preview: &blam_sim::models::models::LoadedRenderModel, index: usize) -> f32 {
    if let Some(w) = crate::render::render_structure_halo4::vertex_alpha_control::forced() {
        return w;
    }
    preview.h4.vertex_alpha.get(index).copied().unwrap_or(1.0)
}

/// What a Halo 4 vertex carries beyond the preview's vertex: the position's
/// w ([`h4_vertex_alpha`]) and the second UV at `TEXCOORD5`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H4VertexExtra {
    pub alpha: f32,
    pub texcoord1: [f32; 2],
}

impl H4VertexExtra {
    /// A vertex with no raw data behind it: opaque, second UV zero.
    pub const NONE: Self = Self { alpha: 1.0, texcoord1: [0.0; 2] };
}

/// Vertex `index`'s [`H4VertexExtra`]: its alpha ([`h4_vertex_alpha`]) and
/// its raw `texcoord1` (`H4Features::texcoord1`; zero where the preview has
/// none). The engine's `rasterizer_vertex_write` writes the second UV into
/// the skinned and rigid vertices' `texcoord1` (`TEXCOORD5`,
/// `core_vertex_types.fxh`), which `albedo.fxh` passes on as `texcoord.zw`:
/// detail, grime and water maps read it (`srf_pbr_rock_base.fx` `uv2`).
pub fn h4_vertex_extra(preview: &blam_sim::models::models::LoadedRenderModel, index: usize) -> H4VertexExtra {
    let texcoord1 = if second_uv_control::zero() { [0.0; 2] } else { preview.h4.texcoord1.get(index).copied().unwrap_or([0.0; 2]) };
    H4VertexExtra { alpha: h4_vertex_alpha(preview, index), texcoord1 }
}

/// A test's control: Halo 4 vertices (objects and level) built with the
/// second UV zero, as before `texcoord1` was read, on this thread only.
pub mod second_uv_control {
    #[cfg(test)]
    thread_local! {
        static ZERO: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Whether this thread's Halo 4 vertices take a zero second UV.
    pub fn zero() -> bool {
        #[cfg(test)]
        return ZERO.with(std::cell::Cell::get);
        #[cfg(not(test))]
        false
    }

    /// Build (`true`) or stop building (`false`) this thread's Halo 4
    /// vertices with a zero second UV.
    #[cfg(test)]
    pub fn set_zero(zero: bool) {
        ZERO.with(|cell| cell.set(zero));
    }
}

/// [`h4_skinned_vertices`] with vertex `i`'s position w and second UV
/// `extra(i)`.
pub fn h4_skinned_vertices_with(vertices: &[RenderModelVertex], extra: &dyn Fn(usize) -> H4VertexExtra, spare: usize) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::with_capacity(vertices.len() * H4_SKINNED_STRIDE as usize);
    let put = |bytes: &mut Vec<u8>, value: f32| bytes.extend_from_slice(&value.to_le_bytes());
    for (index, vertex) in vertices.iter().enumerate() {
        let H4VertexExtra { alpha, texcoord1 } = extra(index);
        for value in vertex.position.into_iter().chain([alpha]).chain(vertex.normal).chain([1.0]).chain(vertex.texcoord).chain(texcoord1).chain(vertex.tangent) {
            put(&mut bytes, value);
        }
        put(&mut bytes, tangent_sign(vertex.normal, vertex.tangent, vertex.binormal));
        let weights = vertex.node_weights;
        if weights.iter().sum::<f32>() <= 0.0 {
            for value in [spare as f32; 4].into_iter().chain([1.0, 0.0, 0.0, 0.0]) {
                put(&mut bytes, value);
            }
            continue;
        }
        for (index, weight) in vertex.node_indices.iter().zip(weights) {
            let node = index.max(0.0) as usize;
            if weight > 0.0 && node >= spare {
                return Err(format!("node {node} is past the {spare} nodes Halo 4's skinning matrices hold before their spare"));
            }
            put(&mut bytes, node.min(spare) as f32);
        }
        for value in weights {
            put(&mut bytes, value);
        }
    }
    Ok(bytes)
}

/// Whether any vertex weights a node at or past `spare`.
fn names_past(vertices: &[RenderModelVertex], spare: usize) -> bool {
    vertices.iter().any(|vertex| vertex.node_indices.iter().zip(vertex.node_weights).any(|(index, weight)| weight > 0.0 && index.max(0.0) as usize >= spare))
}

/// The `material_shader` a Halo 4 `material` names.
pub fn material_shader(reader: &TagLoader, path: &str) -> Result<String, String> {
    let tag = reader.load(path, "material", *b"mat ").map_err(|error| error.to_string())?;
    let material = blam_tags::material::Material::from_tag(&tag);
    if material.shader.is_empty() { Err("the material names no material shader".to_owned()) } else { Ok(material.shader) }
}

/// The object frame's own targets (albedo, normal) before a feature's.
pub const OBJECT_FRAME_TARGETS: u32 = 2;

/// Which of the GL preview's object steps past the plain look the scene
/// draws (see the module doc).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H4ObjectFeatures {
    pub self_shadow: bool,
    pub lights: bool,
    pub bloom: bool,
    /// The full camo (SW-H4b).
    pub camo: bool,
    /// The shield impact (SW-H4b).
    pub shield: bool,
    /// The object's particle systems (SW-H4b).
    pub particles: bool,
    /// The object's Halo 4 light volumes and point-to-point tracers (S2-H4).
    pub strips: bool,
    /// The object's trailing tracers (OF-H4).
    pub trails: bool,
    /// The object's lens flares (OF-H4).
    pub flares: bool,
    /// The object's holograms (S4-H4).
    pub holograms: bool,
}

impl H4ObjectFeatures {
    /// The plain look: none of them.
    #[cfg(any(test, feature = "test-support"))]
    pub const PLAIN: Self = Self { self_shadow: false, lights: false, bloom: false, camo: false, shield: false, particles: false, strips: false, trails: false, flares: false, holograms: false };

    /// As the GL preview decides them for `frame`: the self shadow when the
    /// preview's is on and the object casts one (`H4Game::self_shadow`:
    /// not under full camo, which leaves no lit base); the lights when the
    /// object has any (each is shown or hidden per frame); the bloom when
    /// the preview's is on (`Gen3Frame::bloomed`); the camo when the
    /// preview's is on and `globals` has one (`H4Game::split`); the shield
    /// when the object has one that shows at the frame's damage
    /// (`draw_shield`); the particles when the object has systems; the
    /// strips when it has a light volume with a Halo 4 material or a
    /// point-to-point tracer (`own_sorted_sprites`, `draw_own_sprite`); the
    /// holograms when a visible batch's material draws through
    /// `RenderHolograms` (`H4Game::split`'s `draws_as_hologram`) and full
    /// camo leaves a lit base (with none, `split` hands them to the camo).
    pub fn of(frame: &ModelGpuFrame) -> Self {
        let h4 = &frame.preview.h4;
        let camo_hides_base = frame.active_camo && h4.camo.as_ref().is_some_and(|camo| !camo.draw(1.0, frame.time).has_base);
        Self {
            self_shadow: frame.self_shadow && h4.shadow_caster.is_some() && !camo_hides_base,
            lights: !h4.lights.is_empty() || !h4.cheap_lights.is_empty(),
            bloom: frame.bloom,
            camo: frame.active_camo && h4.camo.is_some(),
            shield: shows_shield(frame),
            particles: !frame.preview.particles.is_empty(),
            strips: frame.preview.gen3.light_volumes.iter().any(|at| at.h4_material().is_some()) || h4.tracers.iter().any(|at| !at.trails()),
            trails: h4.tracers.iter().any(|at| at.trails()),
            // The GL preview draws none without explicit 46.
            flares: !h4.flares.is_empty() && frame.passes.h4_flare_pass.is_some(),
            holograms: !camo_hides_base && shows_holograms(frame),
        }
    }
}

/// Whether a visible batch of `frame` draws through `RenderHolograms`.
fn shows_holograms(frame: &ModelGpuFrame) -> bool {
    let Some(textures) = frame.textures.as_ref() else { return false };
    frame.visible_batches.iter().filter_map(|&batch| frame.preview.batches.get(batch)).any(|batch| {
        textures.get(usize::from(batch.material_index)).and_then(|resolved| resolved.gen3.as_deref()).is_some_and(crate::render::render_holograms_halo4::draws_as_hologram)
    })
}

/// The object frame's bloom: its chain from frame target `base`, and the
/// graded curve's material when the preview has a lookup.
pub struct H4ObjectBloom {
    pub base: u32,
    pub chain: H4BloomChain,
    pub curve: Option<Arc<H4BloomCurve>>,
}

/// An object preview's model as a scene of Halo 4 materials, the screen
/// quad and its composite, then what the features draw.
pub struct H4ObjectScene {
    pub scene: Scene,
    /// The pose the parts' sort points follow, given each bake.
    sort_pose: Option<Arc<ObjectSortPose>>,
    /// Each object material, with the preview material it draws.
    pub materials: Vec<(usize, Arc<H4Material>)>,
    pub composite: Arc<H4Composite>,
    pub notes: Vec<String>,
    pub features: H4ObjectFeatures,
    pub lights: Option<H4ObjectLights>,
    pub shadow: Option<H4SelfShadow>,
    pub bloom: Option<H4ObjectBloom>,
    pub shield: Option<H4ObjectShield>,
    pub particles: Option<H4ObjectParticles>,
    /// The light volumes and point-to-point tracers (S2-H4).
    pub strips: Option<H4ObjectStrips>,
    /// The trailing tracers, their trail simulated in the scene (OF-H4).
    pub trails: Option<H4ObjectTrails>,
    /// The lens flares, resolved against the frame's depth (OF-H4).
    pub flares: Option<H4ObjectFlares>,
    /// The holograms, their targets after every other feature's (S4-H4).
    pub holograms: Option<H4ObjectHolograms>,
    pub camo: Option<H4ObjectCamo>,
    /// Full camo leaves no lit base: the object itself draws nothing
    /// (`H4Game::split`).
    pub hides_object: bool,
    /// The features' scene instances (past the object and the screen quad).
    extra: Vec<u32>,
    /// The object's cloth in the mesh, stepped each bake (`effects::cloth`).
    pub cloth: Option<ClothPatch>,
}

/// The model `frame` shows as one skinned mesh placed once, tagged `OBJECT`,
/// each material an [`H4Material`] built for `depth`; a batch whose material
/// does not build is left out and noted. The screen quad (instance 1) draws
/// the composite for `settings`. The features are the GL preview's for
/// `frame` ([`H4ObjectFeatures::of`]).
pub fn h4_object_scene(
    source: &TagSource,
    frame: &ModelGpuFrame,
    shaders: &mut H4Shaders,
    depth: DepthConvention,
    settings: &H4CompositeSettings,
) -> Result<H4ObjectScene, String> {
    h4_object_scene_with(source, frame, shaders, depth, settings, H4ObjectFeatures::of(frame))
}

/// [`h4_object_scene`] drawing `features` (a gate's control turns one off).
pub fn h4_object_scene_with(
    source: &TagSource,
    frame: &ModelGpuFrame,
    shaders: &mut H4Shaders,
    depth: DepthConvention,
    settings: &H4CompositeSettings,
    features: H4ObjectFeatures,
) -> Result<H4ObjectScene, String> {
    let textures = frame.textures.as_ref().ok_or("the preview's materials are not resolved")?;
    let reader = crate::host::loader(shaders.host(), source);
    let mut notes = Vec::new();
    let mut materials: Vec<(usize, Arc<H4Material>)> = Vec::new();
    let mut by_preview: HashMap<usize, MaterialId> = HashMap::new();
    // The full camo's lit-base split is fixed when building the scene.
    // Its distortion texture scroll is baked from each frame's time.
    let camo_draw = if features.camo { frame.preview.h4.camo.as_ref().map(|camo| camo.draw(1.0, 0.0)) } else { None };
    let mut camo_notes = Vec::new();
    // The preview materials built as holograms.
    let mut hologram_materials = Vec::new();
    for (index, resolved) in textures.iter().enumerate() {
        let (Some(gen3), Some(preview)) = (resolved.gen3.clone(), frame.preview.materials.get(index)) else {
            continue;
        };
        let hologram = features.holograms && crate::render::render_holograms_halo4::draws_as_hologram(&gen3);
        let built = material_shader(&reader, &preview.shader_path).and_then(|shader| {
            let material = if hologram { H4Material::hologram(shaders, &shader, gen3, depth, frame.show_backfaces) } else { H4Material::object(shaders, &shader, gen3, depth, frame.show_backfaces) };
            material.map(|material| (shader, material))
        });
        match built {
            Ok((shader, material)) => {
                // The camo's entries, where the GL preview's material has a
                // camo pass.
                // A hologram takes no camo where the camo leaves a lit base
                // (`H4Game::split` copies the batches the holograms left).
                let material = match camo_draw {
                    Some(draw) if !material.is_hologram() => {
                        let (material, why) = material.with_camo(shaders, &shader, depth, frame.show_backfaces, draw.has_base);
                        if let Some(why) = why {
                            camo_notes.push(why);
                        }
                        material
                    }
                    _ => material,
                };
                if material.is_hologram() {
                    hologram_materials.push(index);
                }
                by_preview.insert(index, MaterialId(materials.len() as u32));
                materials.push((index, Arc::new(material)));
            }
            Err(why) => notes.push(format!("{}: {why}", preview.shader_path)),
        }
    }
    let mut parts = Vec::new();
    // The node each part's sort point follows.
    let mut sort_nodes = Vec::new();
    let mut left_out = 0;
    for &batch in &frame.visible_batches {
        let Some(batch) = frame.preview.batches.get(batch) else { continue };
        let Some(&material) = by_preview.get(&usize::from(batch.material_index)) else {
            left_out += 1;
            continue;
        };
        let (blended, hologram) = (materials[material.0 as usize].1.blended(), materials[material.0 as usize].1.is_hologram());
        // A hologram part draws in the holograms' passes in its order
        // (`object_holograms::hologram_stages`).
        let place = batch.sort_position.filter(|_| !hologram);
        parts.push(MeshPart {
            index_start: batch.index_start,
            index_count: batch.index_count,
            material,
            kind: if blended { PartKind::Transparent } else { PartKind::Opaque },
            sort: place.map(|place| SortPoint::of_batch(place, None)),
        });
        sort_nodes.push(place.map(|place| place.node));
    }
    if left_out > 0 {
        notes.push(format!("{left_out} visible batches have no Halo 4 material and are left out"));
    }
    let slots = materials.iter().find_map(|(_, material)| material.node_slots()).unwrap_or(DEFAULT_NODE_SLOTS);
    let spare = slots.saturating_sub(1);
    let mut node_maps = None;
    let mut cloth_origins: Option<Vec<u32>> = None;
    let (vertices, indices, parts) = if names_past(&frame.preview.vertices, spare) {
        // The preview names the skeleton's nodes; the skinning matrices
        // hold one mesh's map at a time, so each part gets its own map.
        let split = split_by_node_maps(&frame.preview.vertices, &frame.preview.indices, parts, spare)?;
        let maps: NodeMaps = split.maps.into_iter().enumerate().map(|(part, map)| ((0, part as u32), map)).collect();
        let maps = Arc::new(maps);
        for (_, material) in &materials {
            material.set_node_maps(Some(Arc::clone(&maps)));
        }
        node_maps = Some(maps);
        notes.push(format!("{} nodes: each part skinned through its own node map", frame.preview.nodes.len()));
        cloth_origins = Some(split.origins.clone());
        let extra = |i: usize| split.origins.get(i).map_or(H4VertexExtra::NONE, |&o| h4_vertex_extra(&frame.preview, o as usize));
        (h4_skinned_vertices_with(&split.vertices, &extra, spare)?, split.indices, split.parts)
    } else {
        (h4_skinned_vertices_with(&frame.preview.vertices, &|i| h4_vertex_extra(&frame.preview, i), spare)?, frame.preview.indices.clone(), parts)
    };
    let bounds = Aabb { min: frame.preview.bounds_min, max: frame.preview.bounds_max };
    let mesh = MeshDesc { layout: h4_skinned_layout(), vertices: Arc::from(vertices), indices: Arc::from(indices), parts, streams: Vec::new(), bounds };
    let cloth = {
        let preview = Arc::clone(&frame.preview);
        let encode = move |vertices: &[RenderModelVertex], origins: &[u32]| {
            h4_skinned_vertices_with(vertices, &|i| origins.get(i).map_or(H4VertexExtra::NONE, |&o| h4_vertex_extra(&preview, o as usize)), spare)
        };
        ClothPatch::new(frame, cloth_origins.as_deref(), u64::from(H4_SKINNED_STRIDE), Box::new(encode))
    };
    let grading = frame.preview.h4.color_grading.as_ref().map(|(image, ..)| Arc::clone(image));

    // The features' frame targets follow the frame's own: the self shadow's
    // four, then the bloom's seven.
    let mut next_target = OBJECT_FRAME_TARGETS;
    let mut shadow = None;
    let caster = |id: MaterialId| H4SelfShadow::caster_of(&materials, id);
    if features.self_shadow {
        if H4SelfShadow::casts(&mesh, &caster) {
            shadow = H4SelfShadow::new(frame, next_target, &mesh.layout, slots, node_maps.clone());
        } else {
            notes.push("the self shadow has no opaque part with a shadow_generate pass to cast".to_owned());
        }
        if shadow.is_some() {
            next_target += self_shadow_targets().len() as u32;
        }
    }
    let bloom_base = features.bloom.then_some(next_target);
    if features.bloom {
        next_target += bloom_targets().len() as u32;
    }
    // The camo's copy of the picture, where some part has a camo pass.
    let hides_object = camo_draw.is_some_and(|draw| !draw.has_base);
    let camo_draw = camo_draw.filter(|_| materials.iter().any(|(_, material)| material.has_camo()));
    if features.camo && camo_draw.is_none() {
        notes.push(format!("no part has a camo pass: {camo_notes:?}"));
    }
    let camo_target_index = camo_draw.map(|_| next_target);
    let composite = Arc::new(match bloom_base {
        Some(base) => H4Composite::with_bloom(settings, grading.clone(), bloom_result(base)),
        None => H4Composite::new(settings, grading.clone()),
    });
    let composite_id = MaterialId(materials.len() as u32);
    let mut scene_materials: Vec<MaterialEntry> = materials.iter().map(|(_, material)| MaterialEntry { passes: material.clone() }).collect();
    scene_materials.push(MaterialEntry { passes: composite.clone() });
    let mut meshes = vec![MeshEntry { desc: mesh }, MeshEntry { desc: screen_quad(&[composite_id]) }];
    let mut instances = vec![
        Instance {
            mesh: MeshId(0),
            transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags: DrawableTags::OBJECT,
            pick: PickId::object(0),
        },
        screen_instance(MeshId(1)),
    ];
    let mut extra = Vec::new();

    // The self shadow: the object's mirror for the generate, the apply's
    // quad, and the mask the lit passes read.
    if let Some(shadow) = shadow.as_mut() {
        let generate = MaterialId(scene_materials.len() as u32);
        scene_materials.push(MaterialEntry { passes: shadow.generate.clone() });
        let apply = MaterialId(scene_materials.len() as u32);
        scene_materials.push(MaterialEntry { passes: shadow.apply.clone() });
        let (mirror, quad) = H4SelfShadow::meshes(&meshes[0].desc, &caster, generate, apply);
        let first_mesh = meshes.len() as u32;
        meshes.push(MeshEntry { desc: mirror });
        meshes.push(MeshEntry { desc: quad });
        let at = instances.len() as u32;
        instances.extend(H4SelfShadow::instances(MeshId(first_mesh), MeshId(first_mesh + 1)));
        shadow.place(at, at + 1);
        extra.extend([at, at + 1]);
    }

    // What the passes read beyond their material: the mask, the camo's copy.
    let level = H4ObjectLevel { mask: shadow.as_ref().map(H4SelfShadow::mask), camo_scene: camo_target_index.map(TargetRef::Frame) };
    if level.answers() {
        let level = level.shared();
        // The holograms draw before the mask is made (`after_albedo` runs
        // before `self_shadow`), and read the stand-in.
        for (_, material) in materials.iter().filter(|(_, material)| !material.is_hologram()) {
            material.set_level(Arc::clone(&level));
        }
    }

    // The object's lights: a slot each on their quad.
    let lights = if features.lights { H4ObjectLights::new(shaders, &crate::host::loader(shaders.host(), source), frame, &mut notes) } else { None };
    if let Some(lights) = &lights {
        let first = scene_materials.len() as u32;
        scene_materials.extend(lights.slots.iter().map(|slot| MaterialEntry { passes: slot.clone() }));
        let mesh = MeshId(meshes.len() as u32);
        meshes.push(MeshEntry { desc: lights.quad(first) });
        extra.push(instances.len() as u32);
        instances.push(H4ObjectLights::instance(mesh));
        notes.push(format!("{} light slots, passes {:?}", lights.slots.len(), lights.keys()));
    }

    // The bloom: its chain, and the graded curve's quad where there is a
    // lookup (the GL preview's `graded` branch).
    let bloom = bloom_base.map(|base| {
        let graded = matches!(grading.as_deref(), Some(Image::Volume { .. }));
        let object_bloom = H4BloomSettings { resolution_scaled: settings.bloom_resolution_scaled, ..OBJECT_BLOOM };
        let chain = h4_object_bloom_chain(&object_bloom, base, graded);
        let curve = graded.then(|| Arc::new(H4BloomCurve::new(&object_bloom, base, grading_texture(grading.clone()), settings.grading_scale, settings.grading_offset)));
        if let Some(curve) = &curve {
            let id = MaterialId(scene_materials.len() as u32);
            scene_materials.push(MaterialEntry { passes: curve.clone() });
            let mesh = MeshId(meshes.len() as u32);
            meshes.push(MeshEntry { desc: screen_quad(&[id]) });
            extra.push(instances.len() as u32);
            instances.push(H4BloomCurve::instance(mesh));
        }
        H4ObjectBloom { base, chain, curve }
    });

    let mut scene = Scene { meshes, instances, objects: Vec::new(), materials: scene_materials, constants: Default::default(), bounds, moving: Default::default() };
    let sort_pose = scene.pose_sort_points(0, sort_nodes, frame.bones.clone());

    // The shield: its own mesh of the parts that take it.
    let shield = if features.shield { H4ObjectShield::new(&crate::host::loader(shaders.host(), source), frame, shaders, depth, MaterialId(scene.materials.len() as u32), &mut notes) } else { None };
    if let Some(shield) = &shield {
        scene.materials.push(MaterialEntry { passes: shield.material.clone() });
        let mesh = MeshId(scene.meshes.len() as u32);
        scene.meshes.push(MeshEntry { desc: shield.mesh.clone() });
        extra.push(scene.instances.len() as u32);
        scene.instances.push(H4ObjectShield::instance(mesh));
        notes.push(format!("the shield on {} parts", shield.mesh.parts.len()));
    }

    // The particles: the layer's quads and the own-material slots.
    let particles = if features.particles { H4ObjectParticles::attach(frame, &mut scene, shaders, depth, &mut notes) } else { None };

    // The light volumes and tracers: a slot each, in the particle stage.
    let strips = if features.strips { H4ObjectStrips::attach(frame, &mut scene, shaders, depth, &mut notes) } else { None };
    let trails = if features.trails { H4ObjectTrails::attach(frame, &mut scene, shaders, depth, &mut notes) } else { None };

    // The camo: the object's mirror, its parts drawing their camo entries.
    let camo = match (camo_draw, camo_target_index) {
        (Some(draw), Some(scene_target)) => {
            let mesh = scene.meshes.len() as u32;
            scene.meshes.push(MeshEntry { desc: H4ObjectCamo::mirror_mesh(&scene.meshes[0].desc) });
            let mirror = scene.instances.len() as u32;
            scene.instances.push(H4ObjectCamo::instance(MeshId(mesh)));
            extra.push(mirror);
            // The mirror's parts take the object's node maps.
            if let Some(maps) = &node_maps {
                let mut extended: NodeMaps = (**maps).clone();
                extended.extend(maps.iter().filter(|((owner, _), _)| *owner == 0).map(|((_, part), map)| ((mesh, *part), Arc::clone(map))));
                let extended = Arc::new(extended);
                for (_, material) in &materials {
                    material.set_node_maps(Some(Arc::clone(&extended)));
                }
            }
            notes.push(format!("camo: {} parts with a camo pass, lit base {}", materials.iter().filter(|(_, material)| material.has_camo()).count(), draw.has_base));
            Some(H4ObjectCamo { draw, scene_target, mirror })
        }
        _ => None,
    };

    // The flares' resolve results: the frame target after the camo's copy.
    let flare_target = TargetRef::Frame(camo_target_index.map_or(next_target, |at| at + 1));
    let flares = if features.flares { H4ObjectFlares::attach(frame, &mut scene, flare_target, &mut notes) } else { None };

    // The holograms' targets after the flares' result.
    let hologram_base = camo_target_index.map_or(next_target, |at| at + 1) + u32::from(flares.is_some());
    let holograms = if hologram_materials.is_empty() { None } else { H4ObjectHolograms::attach(&crate::host::loader(shaders.host(), source), frame, &mut scene, shaders, hologram_base, &hologram_materials, &mut notes) };
    if let Some(holograms) = &holograms {
        extra.extend(holograms.instances);
    } else if features.holograms {
        notes.push(format!("holograms: none drawn ({} hologram materials built)", hologram_materials.len()));
    }

    Ok(H4ObjectScene { scene, sort_pose, materials, composite, notes, features, lights, shadow, bloom, shield, particles, strips, trails, flares, holograms, camo, hides_object, extra, cloth })
}

/// `new` inserted into `stages` right after the stage named `after` (at the
/// end when there is none).
fn insert_after(stages: &mut Vec<StageDesc>, after: &str, new: Vec<StageDesc>) {
    let at = stages.iter().position(|stage| stage.name == after).map_or(stages.len(), |at| at + 1);
    stages.splice(at..at, new);
}

/// `new` inserted into `stages` right before the stage named `before`.
fn insert_before(stages: &mut Vec<StageDesc>, before: &str, new: Vec<StageDesc>) {
    let at = stages.iter().position(|stage| stage.name == before).unwrap_or(stages.len());
    stages.splice(at..at, new);
}

impl H4ObjectScene {
    pub fn register(&self, cache: &mut ShaderCache) {
        for (_, material) in &self.materials {
            material.register(cache);
        }
        self.composite.register(cache);
        if let Some(lights) = &self.lights {
            lights.register(cache);
        }
        if let Some(shadow) = &self.shadow {
            shadow.register(cache);
        }
        if let Some(curve) = self.bloom.as_ref().and_then(|bloom| bloom.curve.as_ref()) {
            curve.register(cache);
        }
        if let Some(shield) = &self.shield {
            shield.material.register(cache);
        }
        if let Some(particles) = &self.particles {
            particles.register(cache);
        }
        if let Some(strips) = &self.strips {
            strips.register(cache);
        }
        if let Some(trails) = &self.trails {
            trails.register(cache);
        }
        if let Some(flares) = &self.flares {
            flares.register(cache);
        }
        if let Some(holograms) = &self.holograms {
            holograms.register(cache);
        }
    }

    /// The object (unless full camo hides it), the screen quad, and the
    /// features' instances.
    pub fn visible(&self) -> VisibleSet {
        let mut instances = if self.hides_object { vec![(1, 1.0)] } else { vec![(0, 1.0), (1, 1.0)] };
        instances.extend(self.extra.iter().map(|&at| (at, 1.0)));
        if let Some(particles) = &self.particles {
            instances.extend(particles.instances());
        }
        if let Some(strips) = &self.strips {
            instances.extend(strips.instances());
        }
        if let Some(trails) = &self.trails {
            instances.extend(trails.instances());
        }
        if let Some(flares) = &self.flares {
            instances.extend(flares.instances());
        }
        VisibleSet { instances, objects: Vec::new() }
    }

    /// The frame this scene draws over `background`: [`h4_object_frame`]
    /// with the features' stages where the GL preview runs them (the self
    /// shadow after the albedo, the lights after the static lighting, the
    /// shield then the particles after the fringe, the bloom before the
    /// composite, the camo after it) and their targets and full-screen
    /// shaders. With no feature it is [`h4_object_frame`].
    pub fn frame_desc(&self, background: [f32; 3]) -> FrameDesc {
        let mut frame = h4_object_frame(background);
        if let Some(shadow) = &self.shadow {
            debug_assert_eq!(frame.targets.len() as u32, shadow.base, "the self shadow's targets follow the frame's own");
            frame.targets.extend(self_shadow_targets());
            frame.shaders.extend(shadow.shaders());
            insert_after(&mut frame.stages, ALBEDO_DECAL_STAGE, shadow.stages());
        }
        if self.lights.is_some() {
            insert_after(&mut frame.stages, "static lighting", vec![lights_stage()]);
        }
        if let Some(bloom) = &self.bloom {
            debug_assert_eq!(frame.targets.len() as u32, bloom.base, "the bloom's targets follow the self shadow's");
            frame.targets.extend(bloom_targets());
            frame.shaders.extend(bloom.chain.shaders.iter().cloned());
            insert_before(&mut frame.stages, "composite", bloom.chain.stages.clone());
        }
        let mut late = Vec::new();
        if self.shield.is_some() {
            late.push(shield_stage());
        }
        // The trailing tracers draw in the particle stage (their material
        // answers its entry).
        if self.particles.is_some() || self.trails.is_some() {
            late.push(object_particle_stage());
        }
        // The light volumes and tracers sort among the transparent parts
        // (`object_strips`' module doc): their passes sample the depth, which
        // the stage then attaches read only (GL's blended parts write none).
        if self.strips.is_some()
            && let Some(transparents) = frame.stages.iter_mut().find(|stage| stage.name == "transparents")
        {
            transparents.depth_read_only = true;
        }
        insert_after(&mut frame.stages, "fringe", late);
        if let Some(camo) = &self.camo {
            debug_assert_eq!(frame.targets.len() as u32, camo.scene_target, "the camo's copy follows the bloom's targets");
            frame.targets.push(camo_target());
            insert_after(&mut frame.stages, "composite", camo.stages());
        }
        if let Some(flares) = &self.flares {
            add_flares(&mut frame, flares.result());
        }
        // The holograms' generate right after the albedo (and its decals:
        // `render_albedo` ends with them), ahead of the self shadow
        // (`after_albedo` runs before `self_shadow`); their composite
        // is a part of the transparents.
        if let Some(holograms) = &self.holograms {
            debug_assert_eq!(frame.targets.len() as u32, holograms.base, "the holograms' targets follow every other feature's");
            frame.targets.extend(hologram_targets());
            frame.shaders.extend(holograms.shaders());
            insert_after(&mut frame.stages, ALBEDO_DECAL_STAGE, holograms.stages());
        }
        frame
    }

    /// The flares' resolve, encoded just before their stage (FL-CORE's
    /// `ObjectDraw::frame_passes`).
    pub fn frame_passes(&self, background: [f32; 3]) -> Vec<(usize, Arc<dyn FramePass>)> {
        if self.flares.is_none() { return Vec::new(); }
        self.passes_for_frame(&self.frame_desc(background))
    }

    pub(super) fn passes_for_frame(&self, desc: &FrameDesc) -> Vec<(usize, Arc<dyn FramePass>)> {
        let Some(flares) = &self.flares else { return Vec::new() };
        let at = desc.stages.iter().position(|stage| stage.name == FLARE_STAGE).unwrap_or(desc.stages.len());
        vec![(at, flares.resolve_pass())]
    }

    /// Every material's values for `frame` drawn at `size`, as `draw_pass`
    /// resolves them for Halo 4: the engine's globals (`h4_frame_values`;
    /// under a self shadow the GL preview's `lit_values` floor), the camera's
    /// matrices, the pose, the owner's change colours and functions, the
    /// hologram rig's node, the camo's constants; then the lights, the self
    /// shadow's pose and camera, the shield's values, the particles run to
    /// the frame's time, the light volumes' and tracers' draws.
    pub fn bake(&self, frame: &ModelGpuFrame, size: [u32; 2]) {
        if let Some(pose) = &self.sort_pose {
            pose.bake(frame.bones.clone());
        }
        let pixels = size;
        let size = size.map(|side| side as i32);
        let pose = frame.bones.as_deref().cloned().unwrap_or_default();
        let node = h4_hologram_node(frame);
        let camo = self.camo.as_ref().and(frame.preview.h4.camo.as_deref())
            .map(|camo| object_camo_globals(camo, frame.time, pixels));
        let reuse = self.materials.len() > 1 && !crate::render::render::frame_caches_off("campaign_object_view");
        let camera = || (view_projection(&frame.camera), camera_to_world(frame));
        let shared_camera = reuse.then(camera);
        let mut frame_uniforms = FrameUniforms::new(reuse && frame.light_follows_camera);
        for (index, material) in &self.materials {
            let mut globals: HashMap<String, Gen3Value> = material
                .uniform_names()
                .into_iter()
                .filter_map(|name| {
                    let resolve = |name: &str| h4_frame_values(frame, name, size, 0.0);
                    let value = match name {
                        "ps_lighting_constants" => frame_uniforms.value(name, resolve),
                        _ => resolve(name),
                    };
                    value.map(|value| (name.to_owned(), value))
                })
                .collect();
            // `lit_values` sets the shadowed floor after the self shadow,
            // which the holograms draw before.
            if self.shadow.is_some() && !material.is_hologram() {
                globals.insert("ps_bsp_lightmap_scale_constants".to_owned(), Gen3Value::Floats(SHADOWED_LIGHTMAP_SCALE));
            }
            // `draw_camo`'s constants, which only the camo passes name.
            for (name, value) in camo.iter().flatten() {
                globals.insert((*name).to_owned(), value.clone());
            }
            let (view_projection, camera_to_world) = shared_camera.unwrap_or_else(camera);
            material.set_object(H4ObjectValues {
                view_projection,
                camera_to_world,
                pose: pose.clone(),
                transform: None,
                globals,
                change_colors: frame.change_colors_of(*index),
                change_color_count: frame.preview.h4.change_color_count,
                time: frame.time,
                owner: frame.preview.materials.get(*index).map_or(0, |material| material.object),
                functions: frame.function_values_of(*index).cloned(),
                hologram_node: node,
            });
        }
        if let Some(lights) = &self.lights {
            lights.bake(frame);
        }
        if let Some(shadow) = &self.shadow {
            shadow.bake(frame);
        }
        if let Some(shield) = &self.shield {
            shield.material.bake(frame, pixels);
        }
        if let Some(particles) = &self.particles {
            particles.bake(frame, pixels);
        }
        if let Some(strips) = &self.strips {
            strips.bake(frame, pixels);
        }
        if let Some(trails) = &self.trails {
            trails.bake(frame, pixels);
        }
        if let Some(flares) = &self.flares {
            flares.bake(frame, pixels);
        }
        if let Some(holograms) = &self.holograms {
            holograms.bake(frame, pixels);
        }
    }
}

fn object_camo_globals(camo: &H4Camo, time: f32, size: [u32; 2]) -> [(&'static str, Gen3Value); 4] {
    camo_globals(&camo.draw(1.0, time), size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn object_camo_globals_scroll_with_the_current_frame_time() {
        use blam_sim::tag_files::test_kits::{kit_loader, kit_source};
        use blam_tags::game::GameId;

        let Some(source) = kit_source(GameId::Halo4) else { return };
        let camo = H4Camo::read(&kit_loader(&source)).expect("globals' active camo");
        let size = [640, 480];
        let first = object_camo_globals(&camo, 0.0, size);
        let later = object_camo_globals(&camo, 100.0, size);
        let (name, Gen3Value::Floats(initial_transform)) = &first[1] else { panic!("camo texture transform") };
        let (_, Gen3Value::Floats(later_transform)) = &later[1] else { panic!("camo texture transform") };
        assert_eq!(*name, "ps_distortionTextureTransform");
        assert_eq!(&initial_transform[2..], &[0.0, 0.0]);
        assert!((later_transform[2] - 1.0).abs() < 1e-5, "{later_transform:?}");
        assert_eq!(initial_transform[..2], later_transform[..2]);
        assert_eq!((&first[..1], &first[2..]), (&later[..1], &later[2..]));
    }

    /// Halo 3's order with Halo 4's entries, the albedo decals right after
    /// the albedo (`render_albedo` ends with them), the fringe after the
    /// transparents, and the composite a draw of the screen quad onto the
    /// LDR target (the control: Halo 3's composite is a full-screen stage).
    #[test]
    fn the_h4_object_frame_composites_on_the_screen_quad() {
        let frame = h4_object_frame([0.1, 0.2, 0.3]);
        let names: Vec<_> = frame.stages.iter().map(|stage| stage.name).collect();
        assert_eq!(names, ["albedo", ALBEDO_DECAL_STAGE, "static lighting", "transparents", "fringe", "composite"]);
        assert_eq!((frame.stages[1].entry, frame.stages[2].entry, frame.stages[3].entry, frame.stages[4].entry), (ALBEDO_DECAL, LIT, LIT, FRINGE));
        assert_eq!(frame.stages[4].select.pass, PassFilter::Opaque);
        let composite = &frame.stages[5];
        assert!(matches!(composite.kind, StageKind::Draw));
        assert_eq!((composite.entry, composite.select.tags), (COMPOSITE, DrawableTags::SCREEN));
        assert_eq!(composite.targets.color, [TargetRef::Ldr]);
        let halo3 = halo3_object_frame(ShaderId(9), [0.1, 0.2, 0.3]);
        assert!(matches!(halo3.stages[3].kind, StageKind::FullScreen(_)));
    }

    /// The composite's text holds the dark multiplier, the curve and the
    /// lookup's centres; a lookup of another size is another stage; there is
    /// no sRGB encode (the lookup's output is what displays).
    #[test]
    fn the_h4_composite_grades_after_the_curve() {
        let settings = H4CompositeSettings::new(&Gen3ScreenSettings::default(), Some([16, 16, 16]));
        assert_eq!(settings.view_scale, 1.0);
        assert_eq!(settings.grading_scale, [15.0 / 16.0; 3]);
        // H2AMP: one vector per lookup, no half texel, no bloom resolution
        // scale (`H4CompositeSettings::for_engine`); Halo 4 unchanged (the
        // control).
        let h2a = settings.clone().for_engine(blam_tags::game::GameId::Halo2Amp);
        assert_eq!((h2a.grading_scale, h2a.grading_offset, h2a.bloom_resolution_scaled), ([15.0 / 16.0; 3], [0.0; 3], false));
        assert_eq!(settings.clone().for_engine(blam_tags::game::GameId::Halo4), settings, "control");
        assert_eq!(settings.grading_offset, [1.0 / 32.0; 3], "control: Halo 4's half texel");
        let stage = composite_fragment_stage(&settings);
        let StageSource::Wgsl(text) = &stage.source else { panic!("a WGSL stage") };
        assert!(text.contains("* 8.0") && text.contains("sqrt(") && text.contains("textureSampleLevel(grading"), "{text}");
        assert!(text.contains("0.03125"), "the lookup's half-texel offset: {text}");
        assert!(!text.contains("12.92"));
        let none = H4CompositeSettings::new(&Gen3ScreenSettings::default(), None);
        assert_ne!(composite_fragment_stage(&none).id(), stage.id());
        let interface = composite_interface();
        assert_eq!(interface.textures.iter().map(|t| t.kind).collect::<Vec<_>>(), [InterfaceTextureKind::D2, InterfaceTextureKind::D2, InterfaceTextureKind::D3]);
    }

    /// The level's composite adds the bloom (a fourth texture, the frame
    /// target named) and parses and validates; the object frame's has
    /// neither (the control: it stays the GL preview's black-bloom look).
    #[test]
    fn the_level_composite_adds_the_bloom() {
        let settings = H4CompositeSettings::new(&Gen3ScreenSettings::default(), Some([16, 16, 16]));
        let bloomed = H4Composite::with_bloom(&settings, None, TargetRef::Frame(9));
        let plain = H4Composite::new(&settings, None);
        assert_eq!(bloomed.textures.len(), 4);
        assert_eq!(bloomed.textures[3].frame_target(), Some(TargetRef::Frame(9)));
        assert_eq!(plain.textures.len(), 3);
        assert_ne!(bloomed.fragment.id(), plain.fragment.id());
        let StageSource::Wgsl(text) = &bloomed.fragment.source else { panic!("a WGSL stage") };
        assert!(text.contains("textureSampleLevel(bloom, bloom_sampler, place"), "{text}");
        let StageSource::Wgsl(plain_text) = &plain.fragment.source else { panic!("a WGSL stage") };
        assert!(!plain_text.contains("bloom_sampler"));
        let module = naga::front::wgsl::parse_str(text).unwrap_or_else(|e| panic!("{}", e.emit_to_string(text)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("the bloomed composite validates");
        assert_eq!(composite_interface_with(true).textures.len(), 4);
    }

    /// No lookup uploads one white texel (the GL preview's `white_volume`);
    /// a volume uploads as it is; an image of another kind is refused.
    #[test]
    fn a_missing_lookup_is_white() {
        let Ok(OwnedTexture::Raw { kind, bytes, .. }) = (GradingSource { image: None }).load() else { panic!("a raw volume") };
        assert_eq!((kind, bytes), (TextureKind::D3(1), vec![255; 4]));
        let volume = Image::volume_of(2, 2, 2, vec![7; 32]);
        let Ok(OwnedTexture::Raw { kind, width, bytes, .. }) = (GradingSource { image: Some(Arc::new(volume)) }).load() else { panic!("a raw volume") };
        assert_eq!((kind, width, bytes.len()), (TextureKind::D3(2), 2, 32));
        let cube = Image::Cube { size: 1, faces: Default::default() };
        assert!((GradingSource { image: Some(Arc::new(cube)) }).load().is_err());
    }

    /// The features' stages go where the GL preview runs them: after the
    /// stage named, or before it (the shield then the particles after the
    /// fringe, before the bloom; the camo after the composite); a missing
    /// name puts them last (the control: the plain frame keeps its order). The frame's own targets
    /// are the two the features' bases count from.
    /// The light volumes and tracers draw in the transparents stage, sorted
    /// with the object's transparent parts, as the GL preview interleaves
    /// its sprites with the blended parts (`object_strips`' module doc), and
    /// in no other stage: the particles' stage does not select them, and no
    /// other stage asks their entry of a transparent part (the control: the
    /// static lighting asks it, of opaque parts only).
    #[test]
    fn strips_sort_among_the_transparent_parts() {
        use crate::effects::tracers_halo4::STRIP_ENTRY;
        use crate::effects::tracers_halo4::STRIP_TAGS;
        let frame = h4_object_frame([0.0; 3]);
        let drawing: Vec<_> = frame
            .stages
            .iter()
            .filter(|stage| stage.select.tags.intersects(STRIP_TAGS) && stage.entry == STRIP_ENTRY && stage.select.pass.admits(PartKind::Transparent))
            .map(|stage| stage.name)
            .collect();
        assert_eq!(drawing, ["transparents"]);
        let transparents = frame.stages.iter().find(|stage| stage.name == "transparents").unwrap();
        assert_eq!(transparents.order, DrawOrder::BackToFront);
        assert!(!object_particle_stage().select.tags.intersects(STRIP_TAGS));
        let lighting = frame.stages.iter().find(|stage| stage.name == "static lighting").unwrap();
        assert_eq!(lighting.entry, STRIP_ENTRY);
        assert!(!lighting.select.pass.admits(PartKind::Transparent));
    }

    /// Each feature's stages where `frame_desc` puts them: the self shadow
    /// after the albedo decals (`render_albedo` ends with them), then the
    /// GL preview's order for the rest.
    #[test]
    fn feature_stages_go_where_the_game_runs_them() {
        let frame = h4_object_frame([0.0; 3]);
        assert_eq!(frame.targets.len() as u32, OBJECT_FRAME_TARGETS);
        let named = |name: &'static str| StageDesc { name, ..StageDesc::default() };
        let mut stages = frame.stages;
        insert_after(&mut stages, ALBEDO_DECAL_STAGE, vec![named("shadow a"), named("shadow b")]);
        insert_after(&mut stages, "static lighting", vec![named("lights")]);
        insert_before(&mut stages, "composite", vec![named("bloom")]);
        insert_after(&mut stages, "fringe", vec![shield_stage(), object_particle_stage()]);
        insert_after(&mut stages, "composite", vec![named("camo")]);
        insert_after(&mut stages, "nowhere", vec![named("last")]);
        let names: Vec<_> = stages.iter().map(|stage| stage.name).collect();
        assert_eq!(
            names,
            ["albedo", ALBEDO_DECAL_STAGE, "shadow a", "shadow b", "static lighting", "lights", "transparents", "fringe", "halo4 shield", "particles", "bloom", "composite", "camo", "last"]
        );
        assert_eq!(H4ObjectFeatures::default(), H4ObjectFeatures::PLAIN);
    }

    fn vertex(binormal: [f32; 3], indices: [f32; 4], weights: [f32; 4]) -> RenderModelVertex {
        RenderModelVertex {
            position: [1.0, 2.0, 3.0],
            normal: [0.0, 0.0, 1.0],
            texcoord: [0.5, 0.25],
            tangent: [1.0, 0.0, 0.0],
            binormal,
            node_indices: indices,
            node_weights: weights,
        }
    }

    /// 96-byte records: w 1 on the position and normal, the second UV zero,
    /// the tangent's w the handedness (−1 mirrored); a weightless vertex rides
    /// the spare; a weighted index past it is refused.
    #[test]
    fn h4_vertices_carry_handedness_in_the_tangent() {
        let bytes = h4_skinned_vertices(&[vertex([0.0, 1.0, 0.0], [3.0, 1.0, 0.0, 0.0], [0.75, 0.25, 0.0, 0.0]), vertex([0.0, -1.0, 0.0], [0.0; 4], [0.0; 4])], 69).unwrap();
        let stride = H4_SKINNED_STRIDE as usize;
        assert_eq!(bytes.len(), 2 * stride);
        let float = |bytes: &[u8], at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        assert_eq!((float(&bytes, 8), float(&bytes, 12)), (3.0, 1.0), "z, then w = 1");
        assert_eq!((float(&bytes, 24), float(&bytes, 28)), (1.0, 1.0), "normal z, then w = 1");
        assert_eq!((float(&bytes, 32), float(&bytes, 40)), (0.5, 0.0), "texcoord, then the second UV zero");
        assert_eq!(float(&bytes, 60), 1.0, "the tangent's w");
        assert_eq!((float(&bytes, 64), float(&bytes, 80)), (3.0, 0.75));
        let second = &bytes[stride..];
        assert_eq!(float(second, 60), -1.0, "mirrored");
        assert_eq!((float(second, 64), float(second, 80)), (69.0, 1.0));
        assert!(h4_skinned_vertices(&[vertex([0.0, 1.0, 0.0], [69.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])], 69).is_err());
    }

    /// An object's vertices carry each one's raw second UV
    /// (`H4Features::texcoord1`) at `TEXCOORD5`, offset 40, beside the
    /// texcoord at 32; a vertex past the side vector reads zero. The
    /// control: under `second_uv_control`, the same preview writes zero
    /// there, as before.
    #[test]
    fn h4_vertices_carry_the_raw_second_uv() {
        let mut preview = blam_sim::models::models::LoadedRenderModel {
            vertices: vec![
                vertex([0.0, 1.0, 0.0], [0.0; 4], [1.0, 0.0, 0.0, 0.0]),
                vertex([0.0, 1.0, 0.0], [0.0; 4], [1.0, 0.0, 0.0, 0.0]),
                vertex([0.0, 1.0, 0.0], [0.0; 4], [1.0, 0.0, 0.0, 0.0]),
            ],
            ..Default::default()
        };
        preview.h4.texcoord1 = vec![[0.125, 0.75], [2.5, -1.0]];
        let stride = H4_SKINNED_STRIDE as usize;
        let float = |bytes: &[u8], at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let build = || h4_skinned_vertices_with(&preview.vertices, &|i| h4_vertex_extra(&preview, i), 69).unwrap();
        let bytes = build();
        assert_eq!((float(&bytes, 32), float(&bytes, 36)), (0.5, 0.25), "the texcoord");
        assert_eq!((float(&bytes, 40), float(&bytes, 44)), (0.125, 0.75), "the raw second UV");
        assert_eq!((float(&bytes, stride + 40), float(&bytes, stride + 44)), (2.5, -1.0));
        assert_eq!((float(&bytes, 2 * stride + 40), float(&bytes, 2 * stride + 44)), (0.0, 0.0), "past the side vector");
        second_uv_control::set_zero(true);
        let control = build();
        second_uv_control::set_zero(false);
        assert_eq!((float(&control, 40), float(&control, stride + 40)), (0.0, 0.0), "control: the zero second UV");
    }
}
